# multinomial: draw one sample from each of many categorical distributions
# (rows of unnormalised weights). Ported from multinomial-cuda.
# Usage: julia --project=../jacc-common main.jl <number of distributions> <number of categories> <repeat>
#
# The original runs one 256-thread block per distribution: cub::BlockReduce for
# the row sum, then a shared-memory prefix scan over 256-category chunks until
# a thread finds the bucket (atomicMax on a shared foundPos). Without block
# cooperation this is two launches: (1) one item per (row, chunk of CHUNK
# categories) writes the chunk's partial sum to scratch; (2) one item per row
# adds its partials, walks the chunk prefix sums (normalised by the row sum) to
# the chunk that holds the sample, then scans that chunk's categories
# serially (continuing past it if rounding put the sample further). The
# summation order differs from the original's tree scan; the check allows
# a difference of one category, as in the original.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const CHUNK = Int32(64)

# launch 1: partial[row * nchunks + c] = sum of the chunk's weights
@inline function chunk_sum(i, partial, categories, nchunks, dist, stride_dist, stride_categories)
    row, c = divrem((i - 1) % Int32, nchunks)
    lo = c * CHUNK
    hi = min(lo + CHUNK, categories)
    s = 0.0f0
    for cat in lo:hi-Int32(1)
        @inbounds s += dist[row * stride_dist + cat * stride_categories + 1]
    end
    @inbounds partial[i] = s
    return nothing
end

# launch 2: one item per distribution
@inline function sample_row(i, dest, categories, nchunks, sampled, dist, partial,
                            stride_dist, stride_categories)
    curDist = (i - 1) % Int32
    base = curDist * nchunks
    sum = 0.0f0
    for c in Int32(1):nchunks
        @inbounds sum += partial[base + c]
    end
    if sum == 0.0f0
        @inbounds dest[i] = Int32(0)  # choose the first element
        return nothing
    end
    @inbounds sample = sampled[i]

    # chunk holding the sample (prefix sums of the normalised chunk sums)
    c = Int32(0)
    prevHighProb = 0.0f0
    @inbounds while c < nchunks - Int32(1) && sample >= prevHighProb + partial[base + c + 1] / sum
        prevHighProb += partial[base + c + 1] / sum
        c += Int32(1)
    end

    found = false
    foundPos = Int32(0)
    curBucket = prevHighProb
    cat = c * CHUNK
    while cat < categories
        @inbounds dist_val = dist[curDist * stride_dist + cat * stride_categories + 1] / sum
        prevBucket = curBucket
        curBucket = prevBucket + dist_val
        if !(sample >= curBucket) && sample >= prevBucket && dist_val > 0.0f0
            foundPos = cat
            found = true
            break
        end
        cat += Int32(1)
    end
    if found
        @inbounds dest[i] = foundPos
    else
        # the original's fallback: largest index with a nonzero weight
        cat = categories - Int32(1)
        while cat >= Int32(0)
            @inbounds if dist[curDist * stride_dist + cat * stride_categories + 1] > 0.0f0
                dest[i] = cat
                break
            end
            cat -= Int32(1)
        end
    end
    return nothing
end

function sampleMultinomialOnce(d_result, numDist, numCategories, d_sample, d_distr, d_partial, sync)
    nchunks = cld(numCategories, CHUNK)
    JACC.parallel_for(range = Int(numDist) * nchunks, f = chunk_sum,
                      args = (d_partial, numCategories, nchunks, d_distr, numCategories, Int32(1)),
                      sync = sync, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = Int(numDist), f = sample_row,
                      args = (d_result, numCategories, nchunks, d_sample, d_distr, d_partial,
                              numCategories, Int32(1)),
                      sync = sync, threads = 256, shmem_size = 0)
end

# reference.h, serially
function sampleMultinomialOnce_cpu(dest, distributions, categories, sampled, dist,
                                   stride_dist, stride_categories)
    foundPos = 0
    for curDist in 0:distributions-1
        sum = 0.0f0
        for cat in 0:categories-1
            sum += dist[curDist * stride_dist + cat * stride_categories + 1]
        end
        if sum == 0.0f0
            dest[curDist+1] = 0
            continue
        end
        sample = sampled[curDist+1]
        curBucket = 0.0f0
        found = false
        for cat in 0:categories-1
            dist_val = dist[curDist * stride_dist + cat * stride_categories + 1] / sum
            prevBucket = curBucket
            curBucket = prevBucket + dist_val
            if sample < curBucket && sample >= prevBucket && dist_val > 0.0f0
                foundPos = cat
                found = true
                break
            end
        end
        if found
            dest[curDist+1] = foundPos
        else
            for cat in categories-1:-1:0
                if dist[curDist * stride_dist + cat * stride_categories + 1] > 0.0f0
                    dest[curDist+1] = cat
                    break
                end
            end
        end
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of distributions> <number of categories> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    numDist = parse(Int32, args[1])
    numCategories = parse(Int32, args[2])
    repeat = parse(Int, args[3])

    g = MinStdRand0(123)
    sample = [uniform_float(g, 0.0f0, 1.0f0) for _ in 1:numDist]

    result_ref = zeros(Int32, numDist)
    distr = Vector{Float32}(undef, Int(numDist) * numCategories)
    r = CRand(123)
    for i in 0:numDist-1, j in 0:numCategories-1  # row-major, as the original
        distr[i * numCategories + j + 1] = crand(r) % 100 + 1
    end

    d_sample = JACC.array(sample)
    d_distr = JACC.array(distr)
    d_result = JACC.zeros(Int32, numDist)
    d_partial = JACC.array(Float32, Int(numDist) * cld(numCategories, CHUNK))

    # warmup and verify
    sampleMultinomialOnce(d_result, numDist, numCategories, d_sample, d_distr, d_partial, true)
    sampleMultinomialOnce_cpu(result_ref, numDist, numCategories, sample, distr, numCategories, 1)
    result = Array(d_result)

    error = false
    for i in 1:numDist
        if abs(result[i] - result_ref[i]) > 1
            @printf("results mismatch: %d %d %d\n", i - 1, result[i], result_ref[i])
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")

    t = elapsed_ns() do
        for _ in 1:repeat
            sampleMultinomialOnce(d_result, numDist, numCategories, d_sample, d_distr, d_partial, false)
        end
    end
    @printf("Average execution time of sampleMultinomialOnce kernel: %f (us)\n",
            Float32(t * 1.0f-3) / repeat)
end

main(ARGS)
