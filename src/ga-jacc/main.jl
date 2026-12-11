# ga: genome alignment (coarse match of a query against batches of a target sequence).
# Ported from ga-cuda. Usage: julia --project=../jacc-common main.jl <target sequence length>
#   <query sequence length> <coarse match length> <coarse match threshold>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kBatchSize = 1024

# tid is 0-based; shared by the kernel and the CPU reference
@inline function ga_match(target, query, tid::UInt32, query_sequence_length::Int32,
                          coarse_match_length::Int32, coarse_match_threshold::Int32,
                          current_position::UInt32)
    max_length = query_sequence_length - coarse_match_length
    base = current_position + tid  # 0-based, as uint arithmetic in the original
    i = Int32(0)
    @inbounds while i <= max_length
        distance = Int32(0)
        for j in Int32(0):coarse_match_length - Int32(1)
            if target[base + j + 1] != query[i + j + 1]
                distance += Int32(1)
            end
        end
        distance < coarse_match_threshold && return true
        i += Int32(1)
    end
    return false
end

@inline function ga_kernel(i, target, query, batch_result, qlen, cml, cmt, current_position)
    if ga_match(target, query, (i - 1) % UInt32, qlen, cml, cmt, current_position)
        @inbounds batch_result[i] = 0x01
    end
    return nothing
end

function reference!(target, query, batch_result, length::UInt32, qlen, cml, cmt, current_position)
    for tid in UInt32(0):length - UInt32(1)
        if ga_match(target, query, tid, qlen, cml, cmt, current_position)
            batch_result[tid + 1] = 0x01
        end
    end
end

# The original's guard is `tid > length`, so the item tid == length also runs when the
# 256-thread grid covers it (a batch length that is not a multiple of 256).
nitems(length) = min(Int(length) + 1, cld(Int(length), 256) * 256)

launch_ga(d_target, d_query, d_res, length, qlen, cml, cmt, pos) =
    JACC.parallel_for(range = nitems(length), f = ga_kernel,
                      args = (d_target, d_query, d_res, qlen, cml, cmt, pos), sync = false,
                      threads = 256, shmem_size = 0)  # 1024 items: 4 blocks as in CUDA, not 1

function main(args)
    if Base.length(args) != 4
        @printf("Usage: main.jl <target sequence length> <query sequence length> <coarse match length> <coarse match threshold>\n")
        exit(1)
    end
    tseq_size, qseq_size, coarse_match_length, coarse_match_threshold = parse.(Int32, args)
    seq = UInt8['A', 'C', 'T', 'G']

    g = CRand(123)
    target_sequence = [seq[crand(g) % 4 + 1] for _ in 1:tseq_size]
    query_sequence = [seq[crand(g) % 4 + 1] for _ in 1:qseq_size]

    d_target = JACC.array(target_sequence)
    d_query = JACC.array(query_sequence)
    d_batch_result = JACC.zeros(UInt8, kBatchSize)

    max_searchable_length = (tseq_size - coarse_match_length) % UInt32
    current_position = UInt32(0)

    batch_result = zeros(UInt8, kBatchSize)
    batch_result_ref = zeros(UInt8, kBatchSize)

    # JIT warm-up on the first batch (the result buffer is cleared before each batch)
    if current_position < max_searchable_length
        launch_ga(d_target, d_query, d_batch_result, min(UInt32(kBatchSize), max_searchable_length),
                  qseq_size, coarse_match_length, coarse_match_threshold, current_position)
        JACC.synchronize()
    end

    total_time = 0.0f0
    error = false
    while current_position < max_searchable_length
        fill!(d_batch_result, 0x00)
        fill!(batch_result_ref, 0x00)

        end_position = current_position + UInt32(kBatchSize)
        if end_position >= max_searchable_length
            end_position = max_searchable_length
        end
        length = end_position - current_position

        t = elapsed_ns() do
            launch_ga(d_target, d_query, d_batch_result, length, qseq_size,
                      coarse_match_length, coarse_match_threshold, current_position)
        end
        total_time += t

        reference!(target_sequence, query_sequence, batch_result_ref, length, qseq_size,
                   coarse_match_length, coarse_match_threshold, current_position)

        copyto!(batch_result, d_batch_result)

        error = batch_result_ref != batch_result
        error && break

        current_position = end_position
    end
    @printf("Total kernel execution time %f (s)\n", total_time * 1.0f-9)
    @printf("%s\n", error ? "FAIL" : "PASS")
end

main(ARGS)
