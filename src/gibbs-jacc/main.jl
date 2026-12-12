# gibbs: Gibbs sampler for a hierarchical gamma model; per-thread cuRAND
# XORWOW gamma draws on the device, Metropolis/gamma updates on the host.
# Ported from gibbs-cuda. Usage: julia --project=../jacc-common main.jl <data file> [trials]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const PI = 3.14159265359f0
const THREADS_PER_BLOCK = 256
const THREADS_PER_BLOCK_ADD = 256
const RAND_MAX_F = Float32(typemax(Int32))

const LIBM = "libm.so.6"
logf(x::Float32) = ccall((:logf, LIBM), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, LIBM), Float32, (Float32,), x)
sqrtf(x::Float32) = ccall((:sqrtf, LIBM), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, LIBM), Float32, (Float32, Float32), x, y)
lgammaf(x::Float32) = ccall((:lgammaf, LIBM), Float32, (Float32,), x)

# ---------------- host sampler (glibc rand() and libm) ----------------
urand(g) = Float32(crand(g)) / RAND_MAX_F

function rnorm(g)
    U1 = urand(g)
    U2 = urand(g)
    return sqrtf(-2.0f0 * logf(U1)) * cosf(2.0f0 * PI * U2)
end

function rgamma_host(g, a::Float32, b::Float32)
    if a > 1
        d = a - 1.0f0 / 3.0f0
        c = 1.0f0 / sqrtf(9.0f0 * d)
        flag = true
        V = 0.0f0
        while flag
            Z = rnorm(g)
            if Z > -1.0f0 / c
                V = powf(1.0f0 + c * Z, 3.0f0)
                U = urand(g)
                flag = logf(U) > (0.5f0 * Z * Z + d - d * V + d * logf(V))
            end
        end
        return d * V / b
    else
        x = rgamma_host(g, a + 1.0f0, b)
        return x * powf(urand(g), 1.0f0 / a)
    end
end

const SIGMA = Ref(2.0f0)  # C: static float sigma

function sample_a(g, a::Float32, b::Float32, N::Int32, log_sum::Float32)
    proposal = rnorm(g) * SIGMA[] + a
    proposal <= 0 && return a
    Nf = Float32(N)
    log_acceptance_ratio = (proposal - a) * log_sum +
        Nf * (proposal - a) * logf(b) -
        Nf * (lgammaf(proposal) - lgammaf(a))
    U = urand(g)
    if logf(U) < log_acceptance_ratio
        SIGMA[] = Float32(Float64(SIGMA[]) * 1.1)
        return proposal
    else
        SIGMA[] = Float32(Float64(SIGMA[]) / 1.1)
        return a
    end
end

sample_b(g, a::Float32, N::Int32, flat_sum::Float32) = rgamma_host(g, Float32(N) * a + 1.0f0, flat_sum)

# ---------------- cuRAND XORWOW (curandState) ----------------
struct XorwowState
    v::NTuple{5,UInt32}
    d::UInt32
    flag::Int32       # boxmuller_flag
    extra::Float32    # boxmuller_extra
end

@inline function xorwow_next(v::NTuple{5,UInt32})
    t = v[1] ⊻ (v[1] >> 2)
    return (v[2], v[3], v[4], v[5], (v[5] ⊻ (v[5] << 4)) ⊻ (t ⊻ (t << 1)))
end

# The v-part of XORWOW is linear over GF(2): a 160x160 bit matrix stored as the
# images of the 160 unit vectors. curand's precalc tables hold powers of it.
function gf2_apply(M::Vector{NTuple{5,UInt32}}, v::NTuple{5,UInt32})
    r = (0x0, 0x0, 0x0, 0x0, 0x0) .% UInt32
    for i in 0:159
        if (v[i >> 5 + 1] >> (i & 31)) & 1 != 0
            r = r .⊻ M[i + 1]
        end
    end
    return r
end
gf2_compose(A, B) = [gf2_apply(A, b) for b in B]  # A after B

const EXTRA_FLAG_NORMAL = Int32(1)

# curand_init(seed, subsequence = id, offset = 0) for id = 0..n-1
function curand_init_states(seed::UInt64, n::Int)
    s0 = (seed % UInt32) ⊻ 0xaad26b49
    s1 = ((seed >> 32) % UInt32) ⊻ 0xf7dcefdd
    t0 = UInt32(1099087573) * s0
    t1 = UInt32(2591861531) * s1
    d = UInt32(6615241) + t1 + t0
    v0 = (UInt32(123456789) + t0, UInt32(362436069) ⊻ t0, UInt32(521288629) + t1,
          UInt32(88675123) ⊻ t1, UInt32(5783321) + t0)
    # one step, then square 67 times: one subsequence = 2^67 steps
    M = [xorwow_next(ntuple(j -> j == (i >> 5) + 1 ? UInt32(1) << (i & 31) : UInt32(0), 5)) for i in 0:159]
    for _ in 1:67
        M = gf2_compose(M, M)
    end
    nbits = max(1, 64 - leading_zeros(UInt64(n)))
    P = Vector{typeof(M)}(undef, nbits)
    for k in 1:nbits
        P[k] = M
        k < nbits && (M = gf2_compose(M, M))
    end
    states = Vector{XorwowState}(undef, n)
    Threads.@threads for id in 0:n-1
        v = v0
        for k in 1:nbits
            if (id >> (k - 1)) & 1 != 0
                v = gf2_apply(P[k], v)
            end
        end
        states[id + 1] = XorwowState(v, d, Int32(0), 0.0f0)
    end
    return states
end

@inline function curand(v::NTuple{5,UInt32}, d::UInt32)
    v = xorwow_next(v)
    d += UInt32(362437)
    return v, d, v[5] + d
end

const CURAND_2POW32_INV = 2.3283064f-10
const CURAND_2POW32_INV_2PI = 2.3283064f-10 * 6.2831855f0

# _curand_uniform is contracted into an FMA by nvcc
@inline curand_uniform_of(x::UInt32) = fma(Float32(x), CURAND_2POW32_INV, CURAND_2POW32_INV / 2.0f0)

@inline function curand_normal(v, d, flag, extra)
    if flag != EXTRA_FLAG_NORMAL
        v, d, x = curand(v, d)
        v, d, y = curand(v, d)
        u = fma(Float32(x), CURAND_2POW32_INV, CURAND_2POW32_INV / 2.0f0)
        w = fma(Float32(y), CURAND_2POW32_INV_2PI, CURAND_2POW32_INV_2PI / 2.0f0)
        s = sqrt(-2.0f0 * log(u))
        sn = @fastmath sin(w)   # __sincosf
        cs = @fastmath cos(w)
        return v, d, EXTRA_FLAG_NORMAL, cs * s, sn * s
    end
    return v, d, Int32(0), extra, extra
end

# Marsaglia-Tsang gamma draw on the device (rgamma(curandState*, a, b))
@inline function rgamma_dev(v, d, flag, extra, a::Float32, b::Float32)
    dd = a - 1.0f0 / 3.0f0
    c = 1.0f0 / sqrt(9.0f0 * dd)
    V = 0.0f0
    while true
        v, d, flag, extra, Z = curand_normal(v, d, flag, extra)
        if Z > -1.0f0 / c
            V = fma(c, Z, 1.0f0)^3.0f0
            v, d, x = curand(v, d)
            U = curand_uniform_of(x)
            rhs = fma(dd, log(V), fma(-dd, V, fma(0.5f0 * Z, Z, dd)))
            log(U) > rhs || break
        end
    end
    return v, d, flag, extra, dd * V / b
end

@inline function sample_theta(i, state, theta, y, n, a::Float32, b::Float32)
    st = state[i]
    v, d, flag, extra = st.v, st.d, st.flag, st.extra
    hyperA = a + Float32(y[i])
    hyperB = b + n[i]
    if hyperA < 1.0f0
        v, d, flag, extra, g = rgamma_dev(v, d, flag, extra, hyperA + 1.0f0, hyperB)
        v, d, x = curand(v, d)
        r = g * curand_uniform_of(x)^(1.0f0 / hyperA)
    else
        v, d, flag, extra, r = rgamma_dev(v, d, flag, extra, hyperA, hyperB)
    end
    theta[i] = r
    state[i] = XorwowState(v, d, flag, extra)
    return nothing
end

# sum_blocks, part 1: lane t < 32 of each 256-wide block holds the shared-memory
# tree's value after strides 128, 64, 32 (same additions, same order)
@inline ld(theta, id, N) = id < N ? theta[id + 1] : 0.0f0
@inline ldlog(theta, id, N) = id < N ? log(theta[id + 1]) : 0.0f0

@inline tree8(f::F, theta, t, N) where {F} =
    ((f(theta, t, N) + f(theta, t + 128, N)) + (f(theta, t + 64, N) + f(theta, t + 192, N))) +
    ((f(theta, t + 32, N) + f(theta, t + 160, N)) + (f(theta, t + 96, N) + f(theta, t + 224, N)))

@inline function sum_part1(i, theta, wf, wl, N::Int32)
    blk, t = divrem((i - 1) % Int32, Int32(32))
    base = blk * Int32(THREADS_PER_BLOCK_ADD) + t
    wf[i] = tree8(ld, theta, base, N)
    wl[i] = tree8(ldlog, theta, base, N)
    return nothing
end

@inline function fold32(w, o)
    Base.Cartesian.@nexprs 32 j -> x_j = w[o + j]
    Base.Cartesian.@nexprs 16 j -> x_j = x_j + x_{j + 16}
    Base.Cartesian.@nexprs 8 j -> x_j = x_j + x_{j + 8}
    Base.Cartesian.@nexprs 4 j -> x_j = x_j + x_{j + 4}
    Base.Cartesian.@nexprs 2 j -> x_j = x_j + x_{j + 2}
    return x_1 + x_2
end

# sum_blocks, part 2: strides 16 .. 1, thread 0 writes the block sum
@inline function sum_part2(i, wf, wl, flat_sums, log_sums)
    o = (i - 1) * 32
    flat_sums[i] = fold32(wf, o)
    log_sums[i] = fold32(wl, o)
    return nothing
end

# fscanf("%d %f") on the stream: %d stops at '.', so "0.91643 5.4884" gives
# y = 0, n = .91643, then y = 5, n = .4884 from the next number
function read_data(path)
    s = read(path, String)
    N = count(==('\n'), s)  # fgets line count (lines < 128 chars)
    if !isempty(s) && s[end] != '\n'
        N += 1
    end
    y = zeros(Int32, N)
    n = zeros(Float32, N)
    pos = 1
    L = lastindex(s)
    skipws() = (while pos <= L && isspace(s[pos]); pos += 1; end)
    function scan(pred)
        st = pos
        while pos <= L && pred(s[pos], pos - st)
            pos += 1
        end
        return s[st:pos-1]
    end
    for i in 1:N
        skipws()
        tok = scan((ch, k) -> isdigit(ch) || (k == 0 && ch in "+-"))
        isempty(tok) && break
        y[i] = parse(Int32, tok)
        skipws()
        tok = scan((ch, k) -> isdigit(ch) || ch == '.' || ch in "eE" || (ch in "+-" && (k == 0 || s[pos-1] in "eE")))
        isempty(tok) && break
        n[i] = parse(Float32, tok)
    end
    return N, y, n
end

function main(args)
    seed = 123
    g = CRand(seed)

    trials = length(args) > 1 ? parse(Int, args[2]) : 1000
    if length(args) < 1
        println("Please provide input filename")
        return 1
    end
    isfile(args[1]) || (println("Cannot read file "); return 1)
    N, y, n = read_data(args[1])
    Ni = Int32(N)

    dev_y = JACC.array(y)
    dev_n = JACC.array(n)
    nSumBlocks = (N + (THREADS_PER_BLOCK_ADD - 1)) ÷ THREADS_PER_BLOCK_ADD
    dev_fpsum = JACC.array(Float32, nSumBlocks)
    dev_lpsum = JACC.array(Float32, nSumBlocks)
    dev_theta = JACC.array(Float32, N)
    wf = JACC.array(Float32, nSumBlocks * 32)  # lane partials of sum_blocks
    wl = JACC.array(Float32, nSumBlocks * 32)
    host_fpsum = zeros(Float32, nSumBlocks)
    host_lpsum = zeros(Float32, nSumBlocks)

    # setup_kernel: curand_init(seed, id, 0) computed on the host (untimed in CUDA too)
    devStates = JACC.array(curand_init_states(UInt64(seed), N))

    a = 20.0f0
    b = 1.0f0

    step(a, b) = begin
        JACC.parallel_for(range = N, f = sample_theta, args = (devStates, dev_theta, dev_y, dev_n, a, b),
                          sync = false, threads = THREADS_PER_BLOCK, shmem_size = 0)
        JACC.parallel_for(range = nSumBlocks * 32, f = sum_part1, args = (dev_theta, wf, wl, Ni),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = nSumBlocks, f = sum_part2, args = (wf, wl, dev_fpsum, dev_lpsum),
                          sync = false, shmem_size = 0)
    end

    # JIT warm-up on scratch copies of the RNG states (they advance in place)
    saved = copy(devStates)
    step(a, b); JACC.synchronize()
    copyto!(devStates, saved)

    mean_a = 0.0
    mean_b = 0.0
    total_time = 0.0
    for i in 1:trials
        total_time += let a = a, b = b
            elapsed_ns(() -> step(a, b))
        end
        copyto!(host_fpsum, dev_fpsum)
        copyto!(host_lpsum, dev_lpsum)
        flat_sum = 0.0f0
        log_sum = 0.0f0
        for j in 1:nSumBlocks
            flat_sum += host_fpsum[j]
            log_sum += host_lpsum[j]
        end
        a = sample_a(g, a, b, Ni, log_sum)
        mean_a += a
        b = sample_b(g, a, Ni, flat_sum)
        mean_b += b
    end

    @printf("Average execution time of kernels: %f (us)\n", (total_time * Float64(1.0f-3)) / trials)
    @printf("a = %lf (avg), b = %lf (avg)\n", mean_a / trials, mean_b / trials)
    return 0
end

exit(main(ARGS))
