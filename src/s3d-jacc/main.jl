# s3d: chemical reaction rates of the S3D combustion code (SHOC), single and
# double precision. Ported from s3d-omp; the kernel bodies in kernels.jl are
# generated from src/s3d-omp/*.h. Problem sizes, precisions and output follow
# s3d-cuda. Usage: julia --project=../jacc-common main.jl [-s size] [-n passes]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 64
const BLOCK_SIZE2 = 2 * BLOCK_SIZE
const C_SIZE = 22
const RF_SIZE = 206
const RB_SIZE = 206
const WDOT_SIZE = 22
const RKLOW_SIZE = 21
const Y_SIZE = 22
const A_DIM = 11
const A_SIZE = A_DIM * A_DIM
const EG_SIZE = 32

# S3D.h intrinsics
@inline DIV(x::T1, y::T2) where {T1, T2} = T1(x * (T2(1.0f0) / y))  # REPLACE_DIV_WITH_RCP
@inline EXP(x) = exp(x)
@inline EXP10(x) = exp10(x)
@inline LOG(x) = log(x)
@inline LOG10(x) = log10(x)
@inline MAX(a, b) = isnan(a) ? b : isnan(b) ? a : max(a, b)  # fmax
@inline MIN(a, b) = isnan(a) ? b : isnan(b) ? a : min(a, b)  # fmin
@inline polyx(x, c0, c1, c2, c3) = (((c3 * x + c2) * x + c1) * x + c0) * x

include(joinpath(@__DIR__, "kernels.jl"))

# (kernel, threads per block) in the order of the CUDA launches
const KERNELS = (
    (ratt_kernel, BLOCK_SIZE2), (rdsmh_kernel, BLOCK_SIZE2), (gr_base_kernel, BLOCK_SIZE2),
    (ratt2_kernel, BLOCK_SIZE2), (ratt3_kernel, BLOCK_SIZE2), (ratt4_kernel, BLOCK_SIZE2),
    (ratt5_kernel, BLOCK_SIZE2), (ratt6_kernel, BLOCK_SIZE2), (ratt7_kernel, BLOCK_SIZE2),
    (ratt8_kernel, BLOCK_SIZE2), (ratt9_kernel, BLOCK_SIZE2), (ratt10_kernel, BLOCK_SIZE2),
    (ratx_kernel, BLOCK_SIZE), (ratxb_kernel, BLOCK_SIZE), (ratx2_kernel, BLOCK_SIZE2),
    (ratx4_kernel, BLOCK_SIZE2), (qssa_kernel, BLOCK_SIZE2), (qssab_kernel, BLOCK_SIZE),
    (qssa2_kernel, BLOCK_SIZE2), (rdwdot_kernel, BLOCK_SIZE2), (rdwdot2_kernel, BLOCK_SIZE2),
    (rdwdot3_kernel, BLOCK_SIZE2), (rdwdot6_kernel, BLOCK_SIZE2), (rdwdot7_kernel, BLOCK_SIZE2),
    (rdwdot8_kernel, BLOCK_SIZE2), (rdwdot9_kernel, BLOCK_SIZE2), (rdwdot10_kernel, BLOCK_SIZE2))

function run_test(::Type{real}, sizeClass::Int, passes::Int; quiet = false) where {real}
    n = sizeClass^3

    rateconv = real(1.0); tconv = real(1.0); pconv = real(1.0)
    host_p = fill(real(1.0132e6), n)
    host_t = fill(real(1000.0), n)
    host_molwt = ones(real, WDOT_SIZE)
    host_y = zeros(real, Y_SIZE * n)
    for j in 0:(Y_SIZE - 1), i in 1:n
        j == 14 && (host_y[j * n + i] = real(0.064))
        j == 3 && (host_y[j * n + i] = real(0.218))
        j == 21 && (host_y[j * n + i] = real(0.718))
    end

    T = JACC.array(host_t); P = JACC.array(host_p); Y = JACC.array(host_y)
    molwt = JACC.array(host_molwt)
    WDOT = similar(T, WDOT_SIZE * n); RF = similar(T, RF_SIZE * n); RB = similar(T, RB_SIZE * n)
    RKLOW = similar(T, RKLOW_SIZE * n); C = similar(T, C_SIZE * n); A = similar(T, A_SIZE * n)
    EG = similar(T, EG_SIZE * n)
    args = (Int32(n), T, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt, tconv, pconv, rateconv)

    t = elapsed_ns() do
        for _ in 1:passes
            for (k, threads) in KERNELS
                JACC.parallel_for(range = n, f = k, args = args, sync = false,
                                  threads = threads, shmem_size = 0)
            end
        end
    end
    quiet || @printf("\nAverage time of executing s3d kernels: %f (us)\n", (t * 1e-3) / passes)

    host_wdot = Array(WDOT)
    foreach(finalize, (T, P, Y, molwt, WDOT, RF, RB, RKLOW, C, A, EG))
    quiet && return
    for i in 0:(WDOT_SIZE - 1)
        @printf("% 23.16E ", host_wdot[i * n + 1])
        i % 3 == 2 && print("\n")
    end
    print("\n")
end

function main(args)
    size, passes = 1, 10
    k = 1
    while k <= length(args)
        a = args[k]
        if a in ("-s", "--size")
            size = parse(Int, args[k += 1])
        elseif a in ("-n", "--passes")
            passes = parse(Int, args[k += 1])
        elseif a in ("-d", "--device")
            k += 1  # one device only
        elseif !(a in ("-v", "--verbose", "-q", "--quiet"))
            println(stderr, "Usage: main.jl [-s size(1-4)] [-n passes]")
            exit(1)
        end
        k += 1
    end
    @assert 1 <= size <= 4
    probSizes_SP = (24, 32, 40, 48)
    probSizes_DP = (16, 24, 32, 40)

    # JIT warm-up: the timed region covers the whole test (allocation, copies, kernels)
    run_test(Float32, 8, 1; quiet = true)
    run_test(Float64, 8, 1; quiet = true)

    t = @elapsed run_test(Float32, probSizes_SP[size], passes)
    @printf("Total time %f secs \n", t)
    t = @elapsed run_test(Float64, probSizes_DP[size], passes)
    @printf("Total time %f secs \n", t)
end

main(ARGS)
