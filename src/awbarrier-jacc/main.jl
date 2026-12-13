# awbarrier: a tiled compute kernel with __syncthreads vs a double-buffered one
# that prefetches the next tile with cuda::memcpy_async and waits on a
# cuda::barrier (arrive_and_wait). Ported from awbarrier-cuda.
# Usage: julia --project=../jacc-common main.jl <number of tiles> <number of operations per work-item> <repeat>
#
# JACC has no asynchronous global->shared copy (cp.async) and no split
# arrive/wait barrier. Every thread of the block arrives on the barrier and
# waits at the same point, so each arrive_and_wait is a block barrier
# (JACC.sync_workgroup) after the copy of the current tile. The pipelined kernel
# keeps CUDA's double buffer and issues the next tile's load at the same place
# (into a register, before the barrier and the compute), storing it to the other
# shared buffer after the compute: the load overlaps the compute as CUDA's
# asynchronous copy does, but through registers.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TILE = Int32(256)   # elements per tile == threads per block

@inline function heavy(v::Float32, numOps::Int32)
    for k in Int32(1):numOps
        v = fma(v, 0.9999997f0, 0.0000013f0)
        v = fma(v, 1.0000003f0, -0.0000007f0)
    end
    return v
end

@inline function tile_sync(i, inp, out, numTiles::Int32, numOps::Int32, nblocks::Int32, tmpl)
    s = shared_inline(tmpl)
    bid, t = divrem((i - 1) % Int32, TILE)
    tile = bid
    while tile < numTiles
        gidx = tile * TILE + t + Int32(1)
        @inbounds s[t + Int32(1)] = inp[gidx]
        JACC.sync_workgroup()
        @inbounds out[gidx] = heavy(s[t + Int32(1)], numOps)
        JACC.sync_workgroup()
        tile += nblocks
    end
    return nothing
end

@inline function tile_pipelined(i, inp, out, numTiles::Int32, numOps::Int32, nblocks::Int32, tmpl)
    s = shared_inline(tmpl)   # s[2][TILE]
    bid, t = divrem((i - 1) % Int32, TILE)
    tile = bid
    if tile < numTiles
        @inbounds s[t + Int32(1)] = inp[tile * TILE + t + Int32(1)]
    end
    buf = Int32(0)
    while tile < numTiles
        next = tile + nblocks
        nbuf = buf ⊻ Int32(1)
        has_next = next < numTiles
        v = 0.0f0
        if has_next
            @inbounds v = inp[next * TILE + t + Int32(1)]   # prefetch the next tile
        end
        JACC.sync_workgroup()   # bar[buf].arrive_and_wait(): the current tile is in s[buf]
        @inbounds out[tile * TILE + t + Int32(1)] = heavy(s[buf * TILE + t + Int32(1)], numOps)
        if has_next
            @inbounds s[nbuf * TILE + t + Int32(1)] = v
        end
        buf = nbuf
        tile = next
    end
    return nothing
end

function launch(kernel, nshared, d_in, d_out, numTiles, numOps, nblocks)
    JACC.parallel_for(range = Int(nblocks) * Int(TILE), f = kernel,
                      args = (d_in, d_out, numTiles, numOps, nblocks, SharedZeros{Float32,nshared}()),
                      sync = false, threads = Int(TILE), shmem_size = nshared * sizeof(Float32))
end

function timed(kernel, nshared, iters, args...)
    work = () -> for it in 1:iters
        launch(kernel, nshared, args...)
    end
    elapsed_ns(work)   # compiles the closure; same launches as the warm-up
    return Float64(elapsed_ns(work))
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of tiles> <number of operations per work-item> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    numTiles = parse(Int32, args[1])
    numOps = parse(Int32, args[2])
    iters = parse(Int, args[3])
    size = Int(numTiles) * Int(TILE)

    # shortcut: cudaDevAttrMultiProcessorCount fixed to the RTX 3060's 28 SMs (JACC
    # exposes no SM count); set SM_COUNT for another GPU.
    smCount = parse(Int32, get(ENV, "SM_COUNT", "28"))
    numBlocks = smCount * Int32(2)

    @printf("Number of elements = %d, Number of tiles = %d, Number of operations per work-item = %d, Number of blocks = %d, iters = %d\n\n",
            size, TILE, numOps, numBlocks, iters)

    h_in = Vector{Float32}(undef, size)
    for i in 0:size-1
        h_in[i + 1] = Float32((i % 97) * 0.01f0 + 1.0f0)
    end
    d_in = JACC.array(h_in)
    d_out = JACC.array(Float32, size)
    h_outSync = Vector{Float32}(undef, size)
    h_outPipe = Vector{Float32}(undef, size)

    kargs = (d_in, d_out, numTiles, numOps, numBlocks)

    # warm-up launches as in the original (the first one also compiles)
    for it in 1:iters
        launch(tile_sync, Int(TILE), kargs...)
    end
    copyto!(h_outSync, d_out)
    syncTime = timed(tile_sync, Int(TILE), iters, kargs...) / iters

    fill!(d_out, -1.0f6)   # so the pipelined result cannot be the synchronous one left over
    for it in 1:iters
        launch(tile_pipelined, 2 * Int(TILE), kargs...)
    end
    copyto!(h_outPipe, d_out)
    pipeTime = timed(tile_pipelined, 2 * Int(TILE), iters, kargs...) / iters

    mismatches = 0
    for i in 1:size
        if abs(h_outSync[i] - h_outPipe[i]) > 1.0f-3
            if mismatches < 5
                @printf("  mismatch at %d: sync=%f pipe=%f\n", i - 1, h_outSync[i], h_outPipe[i])
            end
            mismatches += 1
        end
    end
    @printf("Correctness (sync vs pipelined): %s\n\n", mismatches == 0 ? "MATCH" : "MISMATCH")

    @printf("Average kernel time over %d iterations:\n", iters)
    @printf("  Synchronous (__syncthreads)      : %.4f ms\n", syncTime * 1e-6)
    @printf("  Pipelined (cuda::barrier + async): %.4f ms\n", pipeTime * 1e-6)
    @printf("  Speedup (sync / pipelined)       : %.3fx\n", syncTime / pipeTime)

    ok = mismatches == 0
    @printf("\n%s\n", ok ? "PASS" : "FAIL")
    exit(ok ? 0 : 1)
end

main(ARGS)
