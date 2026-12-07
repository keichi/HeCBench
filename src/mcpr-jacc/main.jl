# mcpr: Monte Carlo estimate of multinomial probit probabilities.
# Ported from mcpr-cuda. Usage: julia --project=../jacc-common main.jl <path to filename> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# std::normal_distribution<double> driven by std::mt19937 (libstdc++: Marsaglia
# polar method with generate_canonical<double, 53>, two engine draws each).
canonical_double(g::MT19937) = (s = Float64(g()); s += Float64(g()) * 4294967296.0;
                                r = s / 18446744073709551616.0; r >= 1.0 ? prevfloat(1.0) : r)
function normal_doubles(g::MT19937, count)
    out = Vector{Float64}(undef, count)
    saved, available = 0.0, false
    for i in 1:count
        if available
            available = false
            out[i] = saved
        else
            local x, y, r2
            while true
                x = 2.0 * canonical_double(g) - 1.0
                y = 2.0 * canonical_double(g) - 1.0
                r2 = x * x + y * y
                (r2 > 1.0 || r2 == 0.0) || break
            end
            mult = sqrt(-2.0 * log(r2) / r2)
            saved, available = x * mult, true
            out[i] = y * mult
        end
    end
    return out
end

# fscanf(fp, "%lf", ...) repeated: stops at the first text that is not a
# number. alphas.csv is comma separated, so the original reads only the first
# value; the rest of the malloc'ed buffer is zeros (fresh pages), used here.
function read_lf(filename, count)
    s = read(filename, String)
    a = zeros(Float64, count)
    pos = 1
    for i in 1:count
        m = match(r"\G\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", s, pos)
        m === nothing && break
        a[i] = parse(Float64, m.captures[1])
        pos = m.offset + length(m.match)
    end
    return a
end

# The CUDA kernels keep w[21] (21 = the largest K) in a per-thread array; the
# third kernel keeps it and the counts in shared memory, but only as private
# per-thread scratch. Here w is computed when compared (no array), and the
# third kernel keeps the 21 counts in registers (as Int32: exact, and FP64
# adds are slow on this GPU).
@inline function compute_probs(i, alphas, rands, probs, n::Int32, K::Int32, M::Int32)
    i = Int32(i) - Int32(1)
    M_d = Float64(M)
    @inbounds begin
        for k in Int32(0):(K - Int32(1))
            probs[i * K + k + Int32(1)] = 0.0
        end
        for m in Int32(0):(M - Int32(1))
            maxind = K - Int32(1)
            maxval = alphas[i * K + K] + rands[m * K + K]
            for k in Int32(0):(K - Int32(2))
                w = alphas[i * K + k + Int32(1)] + rands[m * K + k + Int32(1)]
                if w > maxval
                    maxind = k
                    maxval = w
                end
            end
            probs[i * K + maxind + Int32(1)] += 1.0
        end
        for k in Int32(0):(K - Int32(1))
            probs[i * K + k + Int32(1)] /= M_d
        end
    end
    return nothing
end

@inline function compute_probs_unitStrides(i, alphas, rands, probs, n::Int32, K::Int32, M::Int32)
    i = Int32(i)
    M_d = Float64(M)
    @inbounds begin
        for k in Int32(0):(K - Int32(1))
            probs[k * n + i] = 0.0
        end
        for m in Int32(0):(M - Int32(1))
            maxind = K - Int32(1)
            maxval = alphas[(K - Int32(1)) * n + i] + rands[(K - Int32(1)) * M + m + Int32(1)]
            for k in Int32(0):(K - Int32(2))
                w = alphas[k * n + i] + rands[k * M + m + Int32(1)]
                if w > maxval
                    maxind = k
                    maxval = w
                end
            end
            probs[maxind * n + i] += 1.0
        end
        for k in Int32(0):(K - Int32(1))
            probs[k * n + i] /= M_d
        end
    end
    return nothing
end

@inline function compute_probs_unitStrides_sharedMem(i, alphas, rands, probs, n::Int32, K::Int32, M::Int32)
    i = Int32(i)
    M_d = Float64(M)
    Base.Cartesian.@nexprs 21 k -> (c_k = Int32(0))
    @inbounds for m in Int32(0):(M - Int32(1))
        maxind = K - Int32(1)
        maxval = alphas[(K - Int32(1)) * n + i] + rands[(K - Int32(1)) * M + m + Int32(1)]
        for k in Int32(0):(K - Int32(2))
            w = alphas[k * n + i] + rands[k * M + m + Int32(1)]
            if w > maxval
                maxind = k
                maxval = w
            end
        end
        Base.Cartesian.@nexprs 21 k -> (c_k += (maxind == Int32(k - 1)) % Int32)
    end
    Base.Cartesian.@nexprs 21 k -> (Int32(k - 1) < K && (@inbounds probs[Int32(k - 1) * n + i] = Float64(c_k) / M_d))
    return nothing
end

function verify(probs, probs_ref, alphas_size)
    error = false
    for i in 1:alphas_size
        if abs(probs[i] - probs_ref[i]) > 1e-3
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")
end

function reference(alphas, rands, probs, n, K, M)
    Threads.@threads for i in 0:(n - 1)
        M_d = Float64(M)
        w = zeros(Float64, 21)
        for k in 0:(K - 1)
            probs[i * K + k + 1] = 0.0
        end
        for m in 0:(M - 1)
            for k in 0:(K - 1)
                w[k + 1] = alphas[i * K + k + 1] + rands[m * K + k + 1]
            end
            maxind = K - 1
            maxval = w[K]
            for k in 0:(K - 2)
                if w[k + 1] > maxval
                    maxind = k
                    maxval = w[k + 1]
                end
            end
            probs[i * K + maxind + 1] += 1.0
        end
        for k in 0:(K - 1)
            probs[i * K + k + 1] /= M_d
        end
    end
end

function reference_unitStrides(alphas, rands, probs, n, K, M)
    Threads.@threads for i in 0:(n - 1)
        M_d = Float64(M)
        w = zeros(Float64, 21)
        for k in 0:(K - 1)
            probs[k * n + i + 1] = 0.0
        end
        for m in 0:(M - 1)
            for k in 0:(K - 1)
                w[k + 1] = alphas[k * n + i + 1] + rands[k * M + m + 1]
            end
            maxind = K - 1
            maxval = w[K]
            for k in 0:(K - 2)
                if w[k + 1] > maxval
                    maxind = k
                    maxval = w[k + 1]
                end
            end
            probs[maxind * n + i + 1] += 1.0
        end
        for k in 0:(K - 1)
            probs[k * n + i + 1] /= M_d
        end
    end
end

# transpose
function t(idata, width, height)
    odata = Vector{Float64}(undef, width * height)
    for yIndex in 0:(height - 1), xIndex in 0:(width - 1)
        odata[yIndex + height * xIndex + 1] = idata[xIndex + width * yIndex + 1]
    end
    return odata
end

function timed(kernel, threads, repeat, args)
    n = args[4]
    launch = () -> JACC.parallel_for(range = Int(n), f = kernel, args = args,
                                     sync = false, threads = threads, shmem_size = 0)
    launch()  # JIT warm-up (each launch recomputes probs from scratch)
    return elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <path to filename> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    filename = args[1]
    repeat = parse(Int, args[2])

    # n and K should match the dimension of the dataset in the csv file
    n, K, M = 26280, 21, 10000

    if !isfile(filename)
        println("Error: failed to open file alphas.csv. Exit")
        exit(1)
    end
    alphas_size = n * K
    rands_size = M * K
    alphas = read_lf(filename, alphas_size)

    # normal distribution (mean: 0 and var: 1)
    rands = normal_doubles(MT19937(19937), rands_size)

    probs_ref = zeros(Float64, alphas_size)
    reference(alphas, rands, probs_ref, n, K, M)

    d_rands = JACC.array(rands)
    d_alphas = JACC.array(alphas)
    d_probs = JACC.zeros(Float64, alphas_size)
    kargs = (d_alphas, d_rands, d_probs, Int32(n), Int32(K), Int32(M))

    # kernel 1
    tm = timed(compute_probs, 192, repeat, kargs)
    @printf("Average execution time of compute_probs kernel: %f (s)\n", (tm * 1.0f-9) / repeat)
    verify(Array(d_probs), probs_ref, alphas_size)

    # kernel 2
    t_rands = t(rands, K, M)
    t_alphas = t(alphas, K, n)
    reference_unitStrides(t_alphas, t_rands, probs_ref, n, K, M)
    copyto!(d_rands, t_rands)
    copyto!(d_alphas, t_alphas)

    tm = timed(compute_probs_unitStrides, 192, repeat, kargs)
    @printf("Average execution time of compute_probs_unitStrides kernel: %f (s)\n", (tm * 1.0f-9) / repeat)
    verify(Array(d_probs), probs_ref, alphas_size)

    # kernel 3
    tm = timed(compute_probs_unitStrides_sharedMem, 96, repeat, kargs)
    @printf("Average execution time of compute_probs_unitStrides_sharedMem kernel: %f (s)\n", (tm * 1.0f-9) / repeat)
    verify(Array(d_probs), probs_ref, alphas_size)
end

main(ARGS)
