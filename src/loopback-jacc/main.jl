# loopback: Monte Carlo lookback option pricing with Tausworthe RNG and a GARCH volatility path.
# Ported from loopback-omp (checked against loopback-cuda). Usage: main.jl <dump> <repeat>
# The per-thread __shared__ path buffer (LOOKBACK_MAX_T = 15 floats) lives in registers.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Base.Cartesian: @nexprs

const TAUSWORTHE_NUM_THREADS = 256
const TAUSWORTHE_NUM_BLOCKS = 4096
const TAUSWORTHE_TOTAL_NUM_THREADS = TAUSWORTHE_NUM_THREADS * TAUSWORTHE_NUM_BLOCKS
const TAUSWORTHE_NUM_SEEDS = TAUSWORTHE_TOTAL_NUM_THREADS * 4
const LOOKBACK_MAX_T = (4096 - 256) ÷ TAUSWORTHE_NUM_THREADS  # 15, unrolled below
const LOOKBACK_NUM_PARAMETER_VALUES = TAUSWORTHE_TOTAL_NUM_THREADS
const LOOKBACK_PATHS_PER_SIM = 512
const PI = 3.14159265f0

# CUDA fminf/fmaxf: a NaN operand yields the other one
@inline fminf(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))
@inline fmaxf(a, b) = isnan(a) ? b : (isnan(b) ? a : max(a, b))

@inline taus_step(z::UInt32, S1, S2, S3, M::UInt32) = ((z & M) << S3) ⊻ (((z << S1) ⊻ z) >> S2)

# returns (uniform, z1, z2, z3, z4)
@inline function taus_uniform(z1::UInt32, z2::UInt32, z3::UInt32, z4::UInt32)
    z1 = taus_step(z1, 13, 19, 12, 0xfffffffe)
    z2 = taus_step(z2, 2, 25, 4, 0xfffffff8)
    z3 = taus_step(z3, 3, 11, 17, 0xfffffff0)
    z4 = UInt32(1664525) * z4 + UInt32(1013904223)
    return 2.3283064365387f-10 * Float32(z1 ⊻ z2 ⊻ z3 ⊻ z4), z1, z2, z3, z4
end

@inline function lookback_kernel(i, num_cycles, seeds, rmean, rvar, g_VOL_0, g_EPS_0,
                                 g_A_0, g_A_1, g_A_2, g_S_0, g_MU)
    addr = i
    N = TAUSWORTHE_TOTAL_NUM_THREADS
    # run-time zero: OR-ing it into s keeps LLVM from fusing s's product into the
    # lookback subtractions (nvcc keeps them apart; fused, ~1 in 2000 means differed)
    nofma = num_cycles - UInt32(LOOKBACK_MAX_T)
    @inbounds begin
        z1 = seeds[addr]; z2 = seeds[addr + N]; z3 = seeds[addr + 2N]; z4 = seeds[addr + 3N]
        VOL_0 = g_VOL_0[addr]; EPS_0 = g_EPS_0[addr]
        A_0 = g_A_0[addr]; A_1 = g_A_1[addr]; A_2 = g_A_2[addr]
        S_0 = g_S_0[addr]; MU = g_MU[addr]
    end
    mean = 0.0f0
    variance = 0.0f0
    for k in UInt32(1):UInt32(LOOKBACK_PATHS_PER_SIM)
        vol = VOL_0
        eps = EPS_0
        s = S_0
        tmp = 0.0f0
        @nexprs 15 t -> begin
            p_t = s
            vol = Base.Math.sqrt_llvm(A_0 + A_1 * vol * vol + A_2 * eps * eps)
            if isodd(t)  # phase t-1 even: generate a pair
                u1, z1, z2, z3, z4 = taus_uniform(z1, z2, z3, z4)
                u2, z1, z2, z3, z4 = taus_uniform(z1, z2, z3, z4)
                zz = Base.Math.sqrt_llvm(-2.0f0 * log(u1))
                r = zz * sin(2.0f0 * PI * u2)
                tmp = zz * cos(2.0f0 * PI * u2)
            else
                r = tmp
            end
            eps = r * vol
            eps = fmaxf(fminf(eps, 1.0f0), -1.0f0)
            s = reinterpret(Float32, reinterpret(UInt32, s * exp(MU + eps)) | nofma)
        end
        res = 0.0f0
        @nexprs 15 t -> (res += fmaxf(p_{16 - t} - s, 0.0f0))
        delta = res - mean
        mean += delta / Float32(k)
        variance += delta * (res - mean)
    end
    @inbounds rmean[addr] = mean
    @inbounds rvar[addr] = variance / Float32(LOOKBACK_PATHS_PER_SIM - 1)
    return nothing
end

# Kiss / Rand from loopback.h (static state)
const kz = Ref{UInt32}(362436069)
const kw = Ref{UInt32}(521288629)
const kjsr = Ref{UInt32}(123456789)
const kjcong = Ref{UInt32}(380116160)
function kiss()
    kz[] = UInt32(36969) * (kz[] & UInt32(65535)) + (kz[] >> 16)
    kw[] = UInt32(18000) * (kw[] & UInt32(65535)) + (kw[] >> 16)
    mwc = (kz[] << 16) + kw[]
    j = kjsr[]
    j ⊻= j << 17
    j ⊻= j >> 13
    j ⊻= j << 5
    kjsr[] = j
    kjcong[] = UInt32(69069) * kjcong[] + UInt32(1234567)
    return (mwc ⊻ kjcong[]) + kjsr[]
end
function crand_double()
    x = UInt64(kiss())
    x = (x << 32) | UInt64(kiss())
    return Float64(x) * 5.4210108624275221703311375920553e-20
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <dump> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    dump = parse(Int, args[1])
    repeat = parse(Int, args[2])
    n = LOOKBACK_NUM_PARAMETER_VALUES
    params = [Vector{Float32}(undef, n) for _ in 1:7]  # VOL_0, A_0, A_1, A_2, S_0, EPS_0, MU
    for i in 1:n, p in params
        p[i] = Float32(crand_double())
    end
    VOL_0, A_0, A_1, A_2, S_0, EPS_0, MU = params
    g = CRand(1)
    seeds = UInt32[reinterpret(UInt32, crand(g)) + UInt32(16) for _ in 1:TAUSWORTHE_NUM_SEEDS]

    d_seeds = JACC.array(seeds)
    d = map(JACC.array, (VOL_0, EPS_0, A_0, A_1, A_2, S_0, MU))
    d_mean = JACC.array(Float32, n)
    d_var = JACC.array(Float32, n)
    num_cycles = UInt32(LOOKBACK_MAX_T)

    launch() = JACC.parallel_for(range = n, f = lookback_kernel,
                                 args = (num_cycles, d_seeds, d_mean, d_var, d...),
                                 sync = false, threads = TAUSWORTHE_NUM_THREADS, shmem_size = 0)
    launch()  # JIT warm-up; the result does not depend on the launch count
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    h_mean = Array(d_mean)
    h_var = Array(d_var)
    if dump != 0
        for i in 1:n
            @printf("%d %.3f %.3f\n", i - 1, h_mean[i], h_var[i])
        end
    end
end

main(ARGS)
