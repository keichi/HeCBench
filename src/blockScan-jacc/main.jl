# blockScan: block-wide exclusive prefix sum over a 1024-int tile (cub::BlockScan), every block scanning the same tile.
# Ported from blockScan-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <grid_size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TILE_SIZE = 1024
const CHUNK = Int32(8)                     # ints per work item (one 32-byte sector)
const NCHUNK = Int32(TILE_SIZE) ÷ CHUNK      # work items per block
const GROUP = Int32(16)                     # chunks per group
const NGROUP = NCHUNK ÷ GROUP

# JACC has no block cooperation, so each block's scan is three launches:
# chunk sums over (block, chunk) work items, sums of 16-chunk groups over
# (block, group) work items, then each (block, chunk) work item adds the sums
# of its block's earlier groups and chunks and scans its chunk serially. As in
# the original, every block reads the same tile and writes the same output,
# so the partial sums of all blocks also share one scratch array (all write
# equal values).
@inline function chunk_sum(i, d_in, csum)
    c = (i - 1) % Int32 % NCHUNK
    s = Int32(0)
    for k in Int32(0):(CHUNK - Int32(1))
        @inbounds s += d_in[c * CHUNK + k + Int32(1)]
    end
    @inbounds csum[c + Int32(1)] = s
    return nothing
end

@inline function group_sum(i, csum, gsum)
    g = (i - 1) % Int32 % NGROUP
    s = Int32(0)
    for k in Int32(0):(GROUP - Int32(1))
        @inbounds s += csum[g * GROUP + k + Int32(1)]
    end
    @inbounds gsum[g + Int32(1)] = s
    return nothing
end

@inline function chunk_scan(i, d_in, d_out, csum, gsum)
    c = (i - 1) % Int32 % NCHUNK
    g = c ÷ GROUP
    s = Int32(0)
    for k in Int32(1):g
        @inbounds s += gsum[k]
    end
    for k in (g * GROUP + Int32(1)):c
        @inbounds s += csum[k]
    end
    for k in Int32(0):(CHUNK - Int32(1))
        @inbounds v = d_in[c * CHUNK + k + Int32(1)]
        @inbounds d_out[c * CHUNK + k + Int32(1)] = s
        s += v
    end
    if c == NCHUNK - Int32(1)
        @inbounds d_out[TILE_SIZE + 1] = s   # aggregate
    end
    return nothing
end

function block_prefix_sum(grid_size, d_in, d_out, csum, gsum)
    n = grid_size * Int(NCHUNK)
    JACC.parallel_for(range = n, f = chunk_sum, args = (d_in, csum), sync = false, shmem_size = 0)
    JACC.parallel_for(range = grid_size * Int(NGROUP), f = group_sum, args = (csum, gsum), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = chunk_scan, args = (d_in, d_out, csum, gsum), sync = false, shmem_size = 0)
end

function initialize!(h_in, h_reference)
    inclusive = Int32(0)
    for i in 0:(TILE_SIZE - 1)
        h_in[i + 1] = i % 17
        h_reference[i + 1] = inclusive
        inclusive += h_in[i + 1]
    end
    return inclusive
end

# The cub algorithm and the (threads, items per thread) shape are not
# expressible in JACC: every configuration runs the same two launches.
function test(algorithm, block_threads, items_per_thread, grid_size, repeat)
    h_in = Vector{Int32}(undef, TILE_SIZE)
    h_reference = Vector{Int32}(undef, TILE_SIZE)
    h_aggregate = initialize!(h_in, h_reference)

    d_in = JACC.array(h_in)
    d_out = JACC.array(Int32, TILE_SIZE + 1)
    csum = JACC.array(Int32, Int(NCHUNK))
    gsum = JACC.array(Int32, Int(NGROUP))

    @printf("BlockScan algorithm %s on %d items (%d timing iterations, %d blocks, %d threads, %d items per thread):\n",
            algorithm, TILE_SIZE, repeat, grid_size, block_threads, items_per_thread)

    for i in 0:99
        block_prefix_sum(grid_size, d_in, d_out, csum, gsum)
        if i == 0
            h_gpu = Array(d_out)
            @printf("\tOutput items: ")
            @printf("%s\n", view(h_gpu, 1:TILE_SIZE) != h_reference ? "FAIL" : "PASS")
            @printf("\tAggregate: ")
            @printf("%s\n", h_gpu[TILE_SIZE + 1] != h_aggregate ? "FAIL" : "PASS")
        end
    end

    elapsed = elapsed_ns() do
        for _ in 1:repeat
            block_prefix_sum(grid_size, d_in, d_out, csum, gsum)
        end
    end

    avg_millis = Float32(elapsed * 1e-6 / repeat)
    avg_items_per_sec = Float32(TILE_SIZE) * Float32(grid_size) / avg_millis / 1000.0f0
    @printf("\tAverage kernel time: %.4f ms\n", avg_millis)
    @printf("\tAverage million items / sec: %.4f\n", avg_items_per_sec)
end

function main(args)
    if length(args) != 2
        print("The benchmark evaluates the impacts of the number of threads ")
        print("per block and the number of items per thread on the performance ")
        print("of block-level scans\n")
        @printf("Usage: %s <grid_size> <repeat>\n", PROGRAM_FILE)
        print("grid_size specifies the number of thread blocks")
        exit(1)
    end
    grid_size = parse(Int, args[1])
    repeat = parse(Int, args[2])

    shapes = ((1024, 1), (512, 2), (256, 4), (128, 8), (64, 16), (32, 32))
    for (k, alg) in enumerate(("BLOCK_SCAN_RAKING", "BLOCK_SCAN_RAKING_MEMOIZE", "BLOCK_SCAN_WARP_SCANS"))
        k > 1 && println("-------------")
        for (bt, ipt) in shapes
            test(alg, bt, ipt, grid_size, repeat)
        end
    end
end

main(ARGS)
