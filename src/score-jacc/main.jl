# score: approximate top-K selection of confidence scores per (batch, class)
# by a counting sort into 2048 bins.
# Ported from score-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
#
# The kernel keeps CUDA's block structure with JACC.shared (256 work items per
# (batch, class), shared bin histogram with shared atomics). The suffix sum
# over the bins, which CUDA computes in warp 0 with shuffles, becomes a
# block-wide scan in shared memory: each work item sums 8 consecutive bins,
# a Kogge-Stone suffix scan over the 256 chunk totals (8 barriers), then each
# work item writes its bins. The sums are integers, so the result is CUDA's.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BINS = 2048
const BLOCK_SIZE = 256
const CHUNK = BINS ÷ BLOCK_SIZE
const SHM = BINS + 2 * BLOCK_SIZE   # bins, then two scan buffers

@inline function find_topk_kernel(i, indices, count, scores, threshold::Float32,
                                  classwise_topK::Int32, num_priors::Int32, tmpl)
    sh = shared_inline(tmpl)   # zero-filled, then a barrier
    blk, t = divrem((i - 1) % Int32, Int32(BLOCK_SIZE))   # blk = b * num_classes + c
    io = blk * classwise_topK
    so = blk * num_priors

    p = t
    while p < num_priors
        @inbounds confidence = scores[so + p + Int32(1)]
        if confidence > threshold
            conf_scaled = @fastmath (confidence - threshold) / (1.0f0 - threshold)   # __fdividef
            bin_index = unsafe_trunc(Int32, conf_scaled * Float32(BINS))
            bin_index = clamp(bin_index, Int32(0), Int32(BINS - 1)) - Int32(1)   # shift left by one
            if bin_index >= Int32(0)
                @inbounds JACC.@atomic :monotonic sh[bin_index + Int32(1)] += Int32(1)
            end
        end
        p += Int32(BLOCK_SIZE)
    end
    JACC.sync_workgroup()

    # suffix sum of the bins
    base = t * Int32(CHUNK)
    v = ntuple(j -> (@inbounds sh[base + Int32(j)]), Val(CHUNK))
    suf = suffix8(v)
    src = Int32(BINS)
    dst = Int32(BINS + BLOCK_SIZE)
    @inbounds sh[src + t + Int32(1)] = suf[1]
    JACC.sync_workgroup()
    d = Int32(1)
    while d < Int32(BLOCK_SIZE)
        @inbounds s = sh[src + t + Int32(1)] + (t + d < Int32(BLOCK_SIZE) ? sh[src + t + d + Int32(1)] : Int32(0))
        @inbounds sh[dst + t + Int32(1)] = s
        JACC.sync_workgroup()
        src, dst = dst, src
        d <<= Int32(1)
    end
    @inbounds later = t + Int32(1) < Int32(BLOCK_SIZE) ? sh[src + t + Int32(2)] : Int32(0)
    for j in 1:CHUNK
        @inbounds sh[base + Int32(j)] = suf[j] + later
    end

    if t == Int32(0)
        @inbounds count[blk + Int32(1)] = Int32(0)
    end
    JACC.sync_workgroup()

    p = t
    while p < num_priors
        @inbounds confidence = scores[so + p + Int32(1)]
        if confidence > threshold
            conf_scaled = @fastmath (confidence - threshold) / (1.0f0 - threshold)
            bin_index = unsafe_trunc(Int32, conf_scaled * Float32(BINS))
            bin_index = clamp(bin_index, Int32(0), Int32(BINS - 1))
            idx = (@inbounds JACC.@atomic :monotonic sh[bin_index + Int32(1)] + Int32(1)).first
            if idx < classwise_topK
                @inbounds indices[io + idx + Int32(1)] = p
                @inbounds JACC.@atomic :monotonic count[blk + Int32(1)] += Int32(1)
            end
        end
        p += Int32(BLOCK_SIZE)
    end
    return nothing
end

# suffix sums of 8 values: s[j] = v[j] + ... + v[8]
@inline function suffix8(v::NTuple{8,Int32})
    s8 = v[8]; s7 = v[7] + s8; s6 = v[6] + s7; s5 = v[5] + s6
    s4 = v[4] + s5; s3 = v[3] + s4; s2 = v[2] + s3; s1 = v[1] + s2
    return (s1, s2, s3, s4, s5, s6, s7, s8)
end

function reference_class!(indices, count, scores, blk, threshold, classwise_topK, num_priors)
    bins = zeros(Int32, BINS)
    io = blk * classwise_topK
    so = blk * num_priors
    for i in 0:num_priors-1
        confidence = scores[so + i + 1]
        if confidence > threshold
            conf_scaled = (confidence - threshold) / (1.0f0 - threshold)
            bin_index = unsafe_trunc(Int32, conf_scaled * Float32(BINS))
            bin_index = clamp(bin_index, Int32(0), Int32(BINS - 1)) - Int32(1)
            bin_index >= 0 && (bins[bin_index + 1] += 1)
        end
    end
    for i in BINS-1:-1:1
        bins[i] += bins[i + 1]
    end
    for i in 0:num_priors-1
        confidence = scores[so + i + 1]
        if confidence > threshold
            conf_scaled = (confidence - threshold) / (1.0f0 - threshold)
            bin_index = unsafe_trunc(Int32, conf_scaled * Float32(BINS))
            bin_index = clamp(bin_index, Int32(0), Int32(BINS - 1))
            idx = bins[bin_index + 1]
            bins[bin_index + 1] += 1
            if idx < classwise_topK
                indices[io + idx + 1] = i
                count[blk + 1] += 1
            end
        end
    end
end

function reference!(indices, count, scores, threshold, classwise_topK, nblk, num_priors)
    Threads.@threads for blk in 0:nblk-1
        reference_class!(indices, count, scores, blk, threshold, classwise_topK, num_priors)
    end
end

cmemcmp(a, b, n) = ccall((:memcmp, "libc.so.6"), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), a, b, n)

function generate!(scores, batch_size, num_classes, num_priors)
    g = CRand(123)
    for b in 0:batch_size-1, c in 0:num_classes-1
        o = b * num_classes * num_priors + c * num_priors
        for p in 0:num_priors-1
            scores[o + p + 1] = Float32(p * 1.0 / num_priors)
        end
        for i in num_priors-1:-1:1
            j = crand(g) % (i + 1)
            scores[o + i + 1], scores[o + j + 1] = scores[o + j + 1], scores[o + i + 1]
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    threshold = 0.4f0
    classwise_topK = 10
    num_classes = 1000
    num_priors = 4096
    batch_size = 128
    nblk = batch_size * num_classes

    indices_size = nblk * classwise_topK
    scores = Vector{Float32}(undef, nblk * num_priors)
    count = Vector{Int32}(undef, nblk)
    count_ref = zeros(Int32, nblk)
    indices = Vector{Int32}(undef, indices_size)
    indices_ref = zeros(Int32, indices_size)   # malloc (unset) in the original

    d_indices = JACC.zeros(Int32, indices_size)
    d_count = JACC.array(Int32, nblk)

    generate!(scores, batch_size, num_classes, num_priors)
    d_scores = JACC.array(scores)

    tmpl = SharedZeros{Int32,SHM}()
    launch() = JACC.parallel_for(range = nblk * BLOCK_SIZE, f = find_topk_kernel,
        args = (d_indices, d_count, d_scores, threshold, Int32(classwise_topK), Int32(num_priors), tmpl),
        sync = false, threads = BLOCK_SIZE, shmem_size = SHM * sizeof(Int32))

    launch()   # JIT warm-up; every launch writes the same result
    t = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", Float32(t) * 1.0f-6 / repeat)

    copyto!(indices, d_indices)
    copyto!(count, d_count)

    reference!(indices_ref, count_ref, scores, threshold, classwise_topK, nblk, num_priors)

    checksum = UInt32(0)
    for blk in 0:nblk-1
        r = blk * classwise_topK + 1 : (blk + 1) * classwise_topK
        topK = sort!(indices[r])
        topK_ref = sort!(indices_ref[r])
        checksum += cmemcmp(topK, topK_ref, sizeof(Int32) * classwise_topK) % UInt32
    end
    checksum += cmemcmp(count, count_ref, sizeof(Int32) * nblk) % UInt32
    println(checksum == 0 ? "PASS" : "FAIL")
end

main(ARGS)
