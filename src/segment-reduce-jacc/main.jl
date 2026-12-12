# segment-reduce: thrust::reduce_by_key over runs of equal int keys. Ported from segment-reduce-cuda.
# Usage: julia --project=../jacc-common main.jl <multiplier> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VALUE = Int32(1)

# thrust::reduce_by_key as a generic run reduction (no use of the key layout):
#  1. per CHUNK of the input, count the run heads (key differs from the previous one)
#  2. accumulate! (generic scan) over the chunk counts gives each chunk's first run index
#  3. per chunk, walk the elements, write keys_out at each head and the run sums
#     to out: plain stores for runs that start and end inside the chunk, atomic
#     adds (into a zeroed out) for runs that cross a chunk boundary.
const CHUNK = 8
const LANES = 4

# Item -> chunk: a warp's 32 items form 8 groups of LANES adjacent chunks (one
# 128-byte line), the groups nchunks/8 chunks apart, so atomics on a long run's
# open sum contend only 4-way. Tried: all 32 adjacent (serialised atomics on long
# runs, 6-18 G/s), all 32 apart (9.6 G/s), CHUNK 4/16, LANES 2/8/16; this was best (~21 G/s).
@inline function chunk_of(i, nchunks::Int)
    W = cld(nchunks, 32)
    k = i - 1
    lane, w = k % 32, k ÷ 32
    return (lane ÷ LANES) * (W * LANES) + w * LANES + lane % LANES + 1
end

@inline is_head(keys, j) = @inbounds j == 1 || keys[j] != keys[j-1]

@inline function count_kernel(i, keys, cnt, n::Int, nchunks::Int)
    i = chunk_of(i, nchunks)
    i > nchunks && return nothing
    start = (i - 1) * CHUNK
    stop = min(start + CHUNK, n)
    c = Int32(0)
    for j in start+1:stop
        c += Int32(is_head(keys, j))
    end
    @inbounds cnt[i] = c
    return nothing
end

@inline zero_kernel(i, out) = (@inbounds out[i] = Int32(0); nothing)

@inline function reduce_kernel(i, keys, vals, scan, cnt, keys_out, out, n::Int, nchunks::Int)
    i = chunk_of(i, nchunks)
    i > nchunks && return nothing
    start = (i - 1) * CHUNK
    stop = min(start + CHUNK, n)
    @inbounds idx = scan[i] - cnt[i]  # 1-based index of the run open before this chunk
    acc = Int32(0)
    whole = false  # the open run started inside this chunk
    for j in start+1:stop
        if is_head(keys, j)
            if j > start + 1
                if whole
                    @inbounds out[idx] = acc
                else
                    JACC.@atomic :monotonic out[idx] += acc
                end
            end
            idx += Int32(1)
            @inbounds keys_out[idx] = keys[j]
            acc = Int32(0)
            whole = true
        end
        @inbounds acc += vals[j]
    end
    JACC.@atomic :monotonic out[idx] += acc
    return nothing
end

function reduce_by_key!(keys, vals, keys_out, out, cnt, scan, n, num_out)
    nchunks = cld(n, CHUNK)
    nitems = 32 * cld(nchunks, 32)
    JACC.parallel_for(range = nitems, f = count_kernel, args = (keys, cnt, n, nchunks), sync = false, shmem_size = 0)
    accumulate!(+, scan, cnt)
    JACC.parallel_for(range = num_out, f = zero_kernel, args = (out,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = nitems, f = reduce_kernel,
                      args = (keys, vals, scan, cnt, keys_out, out, n, nchunks), sync = false, shmem_size = 0)
end

function segreduce(num_elements::Int, repeat::Int)
    @printf("num_elements = %zu\n", num_elements)

    h_in = fill(VALUE, num_elements)
    h_keys = Vector{Int32}(undef, num_elements)

    d_keys = JACC.array(Int32, num_elements)
    d_in = JACC.array(h_in)
    nchunks = cld(num_elements, CHUNK)
    d_cnt = JACC.array(Int32, nchunks)
    d_scan = JACC.array(Int32, nchunks)

    segment_size = 16
    while segment_size <= 16384
        for i in 0:num_elements-1
            h_keys[i+1] = i ÷ segment_size
        end
        copyto!(d_keys, h_keys)

        num_segments = num_elements ÷ segment_size
        h_out = Vector{Int32}(undef, num_segments)
        d_keys_out = JACC.array(Int32, num_segments)
        d_out = JACC.array(Int32, num_segments)

        # JIT warm-up (not in the original)
        reduce_by_key!(d_keys, d_in, d_keys_out, d_out, d_cnt, d_scan, num_elements, num_segments)

        time = elapsed_ns() do
            for i in 1:repeat
                reduce_by_key!(d_keys, d_in, d_keys_out, d_out, d_cnt, d_scan, num_elements, num_segments)
            end
        end
        @printf("num_segments = %zu ", num_segments)
        @printf("segment_size = %zu ", segment_size)
        @printf("Throughput = %f (G/s)\n", 1.0f0 * num_elements * repeat / time)

        copyto!(h_out, d_out)

        correct_segment_sum = Int32(0)
        for i in 1:segment_size
            correct_segment_sum += h_in[i]
        end

        errors = 0
        for i in 1:num_segments
            if h_out[i] != correct_segment_sum
                errors += 1
                if errors < 10
                    @printf("segment %zu has sum %d (expected %d)\n", i - 1, h_out[i], correct_segment_sum)
                end
            end
        end
        if errors > 0
            @printf("segmented reduction does not agree with the reference! %d errors!\n", errors)
        end

        finalize(d_out)
        finalize(d_keys_out)
        segment_size *= 2
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <multiplier> <repeat>\n", PROGRAM_FILE)
        println("The total number of elements is 16384 x multiplier")
        return 1
    end
    multiplier = parse(Int, args[1])
    repeat = parse(Int, args[2])
    segreduce(16384 * multiplier, repeat)
    return 0
end

exit(main(ARGS))
