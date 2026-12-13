# sampling: kernel SHAP dataset generation (exact rows and randomly sampled
# rows scattered from a background set). Ported from sampling-omp, with
# sampling-cuda's kernel structure. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UnsafeAtomics = parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics
const xchg = UnsafeAtomics.right  # atomicrmw xchg, like atomicExch

@inline function LCG_random_double(seed::UInt64)
    m = UInt64(9223372036854775808)  # 2^63
    a = UInt64(2806196910506780709)
    c = UInt64(1)
    seed = (a * seed + c) % m
    return Float64(seed) / Float64(m), seed
end

# exact_rows_kernel: the original's block per row of X loops over columns by
# blockDim.x; here one work item per (row, column).
@inline function exact_rows_kernel(i, X, ncols::Int32, background, nrows_background::Int32, dataset, observation)
    i0 = (i - 1) % Int32
    blk, col = divrem(i0, ncols)
    row = blk * ncols
    @inbounds curr_X = unsafe_trunc(Int32, X[row + col + 1])
    for row_idx in (blk * nrows_background):(blk * nrows_background + nrows_background - Int32(1))
        if curr_X == 0
            @inbounds dataset[row_idx * ncols + col + 1] = background[(row_idx % nrows_background) * ncols + col + 1]
        else
            @inbounds dataset[row_idx * ncols + col + 1] = observation[col + 1]
        end
    end
    return nothing
end

# sampled_rows_kernel, first part (before __syncthreads): the first
# nsamples[blk] threads of each block draw distinct columns of X. Every thread
# starts from the same seed, as in the original. One work item per (block,
# thread < maxsample); a separate launch replaces the barrier.
@inline function sample_kernel(i, nsamples, X, xo::Int32, ncols::Int32, maxsample::Int32, seed::UInt64)
    i0 = (i - 1) % Int32
    blk, tid = divrem(i0, maxsample)
    @inbounds k_blk = nsamples[blk + 1]
    if tid < k_blk
        r, seed = LCG_random_double(seed)
        rand_idx = unsafe_trunc(Int32, r * ncols)
        while (@inbounds JACC.@atomic :monotonic X[xo + 2 * blk * ncols + rand_idx + 1] xchg 1.0f0).first == 1.0f0
            r, seed = LCG_random_double(seed)
            rand_idx = unsafe_trunc(Int32, r * ncols)
        end
    end
    return nothing
end

# sampled_rows_kernel, second part: one work item per (block, column).
@inline function sampled_scatter_kernel(i, X, xo::Int32, ncols::Int32, background, nrows_background::Int32, dataset, dso::Int32, observation)
    i0 = (i - 1) % Int32
    blk, col_idx = divrem(i0, ncols)
    @inbounds curr_X = unsafe_trunc(Int32, X[xo + 2 * blk * ncols + col_idx + 1])
    @inbounds X[xo + (2 * blk + 1) * ncols + col_idx + 1] = Float32(1 - curr_X)
    lo = 2 * blk * nrows_background
    for bg_row_idx in lo:(lo + nrows_background - Int32(1))
        if curr_X == 0
            @inbounds dataset[dso + bg_row_idx * ncols + col_idx + 1] = background[(bg_row_idx % nrows_background) * ncols + col_idx + 1]
        else
            @inbounds dataset[dso + bg_row_idx * ncols + col_idx + 1] = observation[col_idx + 1]
        end
    end
    lo = (2 * blk + 1) * nrows_background
    for bg_row_idx in lo:(lo + nrows_background - Int32(1))
        if curr_X == 0
            @inbounds dataset[dso + bg_row_idx * ncols + col_idx + 1] = observation[col_idx + 1]
        else
            @inbounds dataset[dso + bg_row_idx * ncols + col_idx + 1] = background[bg_row_idx % nrows_background * ncols + col_idx + 1]
        end
    end
    return nothing
end

function kernel_dataset(X, nrows_X::Int32, ncols::Int32, background, nrows_background::Int32,
                        dataset, observation, nsamples, len_samples::Int32, maxsample::Int32, seed::UInt64)
    nblks = nrows_X - len_samples
    if nblks > 0
        JACC.parallel_for(range = Int(nblks) * Int(ncols), f = exact_rows_kernel,
                          args = (X, ncols, background, nrows_background, dataset, observation),
                          sync = false, shmem_size = 0)
    end
    if len_samples > 0
        nblks = len_samples ÷ Int32(2)
        # offsets of &X[(nrows_X - len_samples) * ncols] and &dataset[...]
        xo = (nrows_X - len_samples) * ncols
        dso = (nrows_X - len_samples) * nrows_background * ncols
        JACC.parallel_for(range = Int(nblks) * Int(maxsample), f = sample_kernel,
                          args = (nsamples, X, xo, ncols, maxsample, seed), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(nblks) * Int(ncols), f = sampled_scatter_kernel,
                          args = (X, xo, ncols, background, nrows_background, dataset, dso, observation),
                          sync = false, shmem_size = 0)
    end
end

struct Dataset
    nrows_exact::Int
    nrows_sampled::Int
    ncols::Int
    nrows_background::Int
    max_samples::Int
    seed::UInt64
end

# One repetition: set up inputs, time the kernels, run the original's checks
# (which print only on failure). Returns the kernel time in ns.
function run_once(params::Dataset)
    nrows_X = params.nrows_exact + params.nrows_sampled
    ncols = params.ncols
    nbg = params.nrows_background
    background = Vector{Float32}(undef, nbg * ncols)
    observation = Vector{Float32}(undef, ncols)
    nsamples = Vector{Int32}(undef, params.nrows_sampled ÷ 2)
    X = Vector{Float32}(undef, nrows_X * ncols)
    dataset = Vector{Float32}(undef, nrows_X * nbg * ncols)

    # int arithmetic, wraps in the original (2000 * 10 * 2000 * 100 > 2^31)
    sent_value = Float32(Int32(nrows_X) * Int32(nbg) * Int32(ncols) * Int32(100))
    fill!(observation, sent_value)
    for i in 0:(nbg - 1), j in 0:(ncols - 1)
        background[i * ncols + j + 1] = (i * 2) + 1
    end
    fill!(X, 0.0f0)
    for i in 0:(params.nrows_exact - 1), j in i:(i + 1)
        X[i * ncols + j + 1] = 1.0f0
    end
    for i in 0:(params.nrows_sampled ÷ 2 - 1)
        nsamples[i + 1] = params.max_samples - i % 2
    end

    d_b = JACC.array(background)
    d_o = JACC.array(observation)
    d_n = JACC.array(isempty(nsamples) ? zeros(Int32, 1) : nsamples)
    d_X = JACC.array(X)
    d_d = JACC.array(Float32, length(dataset))

    t = elapsed_ns() do
        kernel_dataset(d_X, Int32(nrows_X), Int32(ncols), d_b, Int32(nbg), d_d, d_o, d_n,
                       Int32(params.nrows_sampled), Int32(params.max_samples), params.seed)
    end

    copyto!(X, 1, d_X, 1, length(X))
    copyto!(dataset, 1, d_d, 1, length(dataset))

    # Check the generated part of X by sampling (result unused, as in the original)
    test_sampled_X = true
    j = 0
    i = params.nrows_exact * ncols
    while i < nrows_X * ncols ÷ 2
        counter = count(k -> X[k + 1] == 1, i:(i + ncols - 1))
        test_sampled_X = test_sampled_X && counter == nsamples[j + 1]
        counter = count(k -> X[k + 1] == 1, (i + ncols):(i + 2 * ncols - 1))
        test_sampled_X = test_sampled_X && counter == ncols - nsamples[j + 1]
        j += 1
        i += 2 * ncols
    end
    if get(ENV, "SAMPLING_DEBUG", "") == "yes"
        println(stderr, "test_sampled_X = ", test_sampled_X)
    end

    rowcount(j) = count(k -> dataset[k + 1] == sent_value, j:(j + ncols - 1))

    # Check for the exact part of the generated dataset.
    test_scatter_exact = true
    for i in 0:(params.nrows_exact - 1)
        for j in (i * nbg * ncols):ncols:((i + 1) * nbg * ncols - 1)
            counter = rowcount(j)
            test_scatter_exact = test_scatter_exact && counter == 2
            if !test_scatter_exact
                @printf("test_scatter_exact counter failed with: %d", counter)
                @printf(", expected value was 2.\n")
                break
            end
        end
        test_scatter_exact || break
    end

    # Check for the sampled part of the generated dataset
    test_scatter_sampled = true
    compliment_ctr = 0
    for i in params.nrows_exact:(params.nrows_exact + params.nrows_sampled ÷ 2 - 1)
        ns = nsamples[i - params.nrows_exact + 1]
        for j in ((i + compliment_ctr) * nbg * ncols):ncols:((i + compliment_ctr + 1) * nbg * ncols - 1)
            counter = rowcount(j)
            test_scatter_sampled = test_scatter_sampled && counter == ns
            if !test_scatter_sampled
                @printf("test_scatter_sampled counter failed with: %d", counter)
                @printf(", expected value was %d.\n", ns)
                break
            end
        end
        compliment_ctr += 1
        for j in ((i + compliment_ctr) * nbg * ncols):ncols:((i + compliment_ctr + 1) * nbg * ncols - 1)
            counter = rowcount(j)
            test_scatter_sampled = test_scatter_sampled && counter == ncols - ns
            if !test_scatter_sampled
                @printf("test_scatter_sampled counter failed with: %d", counter)
                @printf(", expected value was %d.\n", ncols - ns)
                break
            end
        end
    end
    if get(ENV, "SAMPLING_DEBUG", "") == "yes"
        println(stderr, "test_scatter_exact = ", test_scatter_exact, " test_scatter_sampled = ", test_scatter_sampled)
    end
    finalize(d_d)
    return Int(t)
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    inputs = [Dataset(1000, 0, 2000, 10, 11, 1234),
              Dataset(0, 1000, 2000, 10, 11, 1234),
              Dataset(1000, 1000, 2000, 10, 11, 1234)]

    run_once(inputs[3])  # warm-up (JIT), untimed: compiles every kernel

    for params in inputs
        time = 0.0
        for r in 1:repeat
            time += run_once(params)
        end
        @printf("Average execution time of kernels: %f (us)\n", (time * 1e-3) / repeat)
    end
end

main(ARGS)
