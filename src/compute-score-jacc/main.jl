# compute-score: document filtering by profile score (Bloom filter + weights).
# Ported from compute-score-cuda. Usage: julia --project=../jacc-common main.jl [-n=<docs>] [-p=<repeat>]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MANUAL_VECTOR = 8
const NUM_THREADS_PER_WG = 64
const BLOOM_1 = 5
const BLOOM_2 = UInt32(0x7FFFF)
const BLOOM_SIZE = 14
const docEndingTag = 0xFFFFFFFF

const block_size = 64

mutable struct RandDesh
    m_z::UInt32
    m_w::UInt32
end
function (r::RandDesh)()
    r.m_z = UInt32(36969) * (r.m_z & UInt32(65535)) + (r.m_z >> 16)
    r.m_w = UInt32(18000) * (r.m_w & UInt32(65535)) + (r.m_w >> 16)
    return (r.m_z << 16) + r.m_w
end

function sampleNormal(g)
    u = (crand(g) / Float64(HeCBenchJACC.RAND_MAX)) * 2 - 1
    v = (crand(g) / Float64(HeCBenchJACC.RAND_MAX)) * 2 - 1
    r = u * u + v * v
    (r == 0 || r > 1) && return sampleNormal(g)
    c = sqrt(-2 * log(r) / r)
    return u * c
end

function get_doc_length(g)
    len = unsafe_trunc(Int32, sampleNormal(g) * 100 + 350)
    len < 10 && (len = Int32(10))
    return len % UInt32
end

function setupData(total_num_docs, g)
    rd = RandDesh(1, 1)
    startingDocID = Vector{UInt32}(undef, total_num_docs)
    docSizes = Vector{UInt32}(undef, total_num_docs)
    docInfo = Vector{UInt64}(undef, total_num_docs)
    total_doc_size = UInt32(0)
    total_doc_size_no_padding = UInt32(0)
    for i in 1:total_num_docs
        unpadded_size = get_doc_length(g)
        size = unpadded_size & ~UInt32(2 * block_size - 1)
        (unpadded_size & UInt32(2 * block_size - 1)) != 0 && (size += UInt32(2 * block_size))
        startingDocID[i] = total_doc_size ÷ 2
        start_line = UInt64(total_doc_size ÷ (2 * block_size))
        end_line = start_line + size ÷ (2 * block_size) - 1
        total_doc_size += size
        total_doc_size_no_padding += unpadded_size
        docSizes[i] = unpadded_size
        docInfo[i] = (start_line << 32) | end_line
    end
    hash = zeros(UInt32, 1 << BLOOM_SIZE)
    dimm1 = fill(docEndingTag, total_doc_size ÷ 2)
    dimm2 = fill(docEndingTag, total_doc_size ÷ 2)
    @printf("Creating Documents total_terms=%d (no_pad=%d)\n", total_doc_size, total_doc_size_no_padding)
    for doci in 1:total_num_docs
        start = startingDocID[doci]
        size = docSizes[doci]
        for i in 0:(size ÷ 2 - 1)
            term = rd() % UInt32((1 << 24) - 1); freq = rd() % UInt32(254) + UInt32(1)
            dimm1[start + i + 1] = (term << 8) | freq
            term = rd() % UInt32((1 << 24) - 1); freq = rd() % UInt32(254) + UInt32(1)
            dimm2[start + i + 1] = (term << 8) | freq
        end
        if size % 2 != 0
            term = rd() % UInt32((1 << 24) - 1); freq = rd() % UInt32(254) + UInt32(1)
            dimm1[start + size ÷ 2 + 1] = (term << 8) | freq
        end
    end
    print("Creating Profile\n")
    weights = zeros(UInt64, 1 << 24)
    for i in 1:16384
        entry = rd() % UInt32(1 << 24)
        weights[entry + 1] = 10
        hash1 = entry >> BLOOM_1
        hash[(hash1 >> 5) + 1] |= UInt32(1) << (hash1 & 0x1f)
        hash2 = entry & BLOOM_2
        hash[(hash2 >> 5) + 1] |= UInt32(1) << (hash2 & 0x1f)
    end
    return (; startingDocID, docSizes, docInfo, hash, dimm1, dimm2, weights,
            total_doc_size, total_doc_size_no_padding)
end

function runOnCPU(d, total_num_docs, profileScore)
    cpu = zeros(UInt64, total_num_docs)
    total = UInt32(0)
    falsies = UInt32(0)
    for doci in 1:total_num_docs
        start = d.startingDocID[doci]
        size = d.docSizes[doci]
        for (arr, n) in ((d.dimm1, size ÷ 2 + size % 2), (d.dimm2, size ÷ 2))
            for i in 0:(n - 1)
                curr_entry = arr[start + i + 1]
                frequency = curr_entry & 0x00ff
                word_id = curr_entry >> 8
                hash1 = word_id >> BLOOM_1
                inh1 = (d.hash[(hash1 >> 5) + 1] & (UInt32(1) << (hash1 & 0x1f))) != 0
                hash2 = word_id & BLOOM_2
                inh2 = (d.hash[(hash2 >> 5) + 1] & (UInt32(1) << (hash2 & 0x1f))) != 0
                if inh1 && inh2
                    total += UInt32(1)
                    d.weights[word_id + 1] == 0 && (falsies += UInt32(1))
                    cpu[doci] += d.weights[word_id + 1] * UInt64(frequency)
                end
            end
        end
    end
    @printf("total_access = %d , falsies = %d, percentage = %f hit= %g\n",
            total, falsies, total * 1.0f0 / d.total_doc_size, (total - falsies) * 1.0f0 / d.total_doc_size)
    for doci in 1:total_num_docs
        if cpu[doci] != profileScore[doci]
            @printf("FAILED\n   : doc[%d] score: CPU = %u, Device = %u\n", doci - 1, cpu[doci], profileScore[doci])
            return
        end
    end
    print("Verification: PASS\n")
end

@inline function mulfp(weight::UInt64, freq::UInt32)
    part1 = (weight & 0xFFFFF) % UInt32
    part2 = ((weight >> 24) & 0xFFFF) % UInt32
    res1 = part1 * freq
    res2 = part2 * freq
    return UInt64(res1) + (UInt64(res2) << 24)
end

@inline function score_part(dimm, weights, hash, base)
    s = UInt64(0)
    Base.Cartesian.@nexprs 8 i -> begin
        @inbounds curr_entry = dimm[base + i]
        freq = curr_entry & 0xff
        word_id = curr_entry >> 8
        hash1 = word_id >> BLOOM_1
        hash2 = word_id & BLOOM_2
        if curr_entry != docEndingTag &&
           ((@inbounds hash[(hash1 >> 5) + 1]) >> (hash1 & 0x1f)) & 0x1 != 0 &&
           ((@inbounds hash[(hash2 >> 5) + 1]) >> (hash2 & 0x1f)) & 0x1 != 0
            s += mulfp((@inbounds weights[word_id + 1]), freq)
        end
    end
    return s
end

# The CUDA compute kernel sums the 8 per-thread scores of each 8-thread block
# through shared memory and stores the block total split into high and low
# words; the reduction kernel then sums the block totals of each document.
# JACC has no block-shared memory: here compute stores each thread's score
# in a scratch array, and the reduction sums the 8 per-thread scores of each
# of the document's lines. Integer sums, so the result is identical.
@inline function compute(t, dimm1, dimm2, weights1, weights2, hash, partial)
    gid = (t - 1) % UInt32
    base = gid * UInt32(MANUAL_VECTOR)
    s = score_part(dimm1, weights1, hash, base) + score_part(dimm2, weights2, hash, base)
    @inbounds partial[t] = s
    return nothing
end

@inline function reduction(gid, docInfo, partial, result)
    @inbounds info = docInfo[gid]
    start = (info >> 32) % UInt32
    stop = (info & 0xFFFFFFFF) % UInt32
    total = UInt64(0)
    for i in start:stop
        Base.Cartesian.@nexprs 8 k -> (@inbounds total += partial[i * UInt32(8) + UInt32(k)])
    end
    @inbounds result[gid] = total
    return nothing
end

function main(args)
    total_num_docs = 256 * 1024
    repeat = 100
    for a in args
        m = match(r"^--?([^=]+)(?:=(.*))?$", a)
        m === nothing && continue
        m[1] == "n" && (total_num_docs = parse(Int, m[2]))
        m[1] == "p" && (repeat = parse(Int, m[2]))
    end
    @printf("Total number of documents: %u\n", total_num_docs)
    @printf("Kernel execution count: %u\n", repeat)

    g = CRand(2)
    @printf("RAND_MAX: %d\n", HeCBenchJACC.RAND_MAX)
    print("Allocating and setting up data\n")
    d = setupData(total_num_docs, g)

    nthreads = Int(d.total_doc_size ÷ 2 ÷ MANUAL_VECTOR ÷ 8) * 8  # global_size blocks of 8
    ndocs = (total_num_docs ÷ block_size) * block_size

    d_dimm1 = JACC.array(d.dimm1)
    d_dimm2 = JACC.array(d.dimm2)
    d_partial = JACC.zeros(UInt64, nthreads)
    d_weights1 = JACC.array(d.weights)
    d_weights2 = JACC.array(d.weights)
    d_hash = JACC.array(d.hash)
    d_docInfo = JACC.array(d.docInfo)
    d_profileScore = JACC.array(fill(typemax(UInt64), total_num_docs))

    function step()
        JACC.parallel_for(range = nthreads, f = compute,
                          args = (d_dimm1, d_dimm2, d_weights1, d_weights2, d_hash, d_partial),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = ndocs, f = reduction, args = (d_docInfo, d_partial, d_profileScore),
                          sync = false, threads = block_size, shmem_size = 0)
    end
    step()  # JIT warm-up (idempotent)

    t = elapsed_ns() do
        for i in 1:repeat
            step()
        end
    end
    kernelExecutionTime = t * 1e-9 / repeat
    print("======================================================\n")
    @printf("Kernel Time = %f ms (averaged over %d times)\n", kernelExecutionTime * 1000.0f0, repeat)
    @printf("Throughput = %f\n", d.total_doc_size_no_padding / kernelExecutionTime / 1.0f6)

    h_profileScore = Array(d_profileScore)
    print("Done\n")
    runOnCPU(d, total_num_docs, h_profileScore)
end

main(ARGS)
