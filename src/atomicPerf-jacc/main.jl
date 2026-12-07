# atomicPerf: throughput of atomic adds on global and shared memory with
# different address ranges (per block, per warp, single address).
# Ported from atomicPerf-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = Int32(256)

# The CUDA grid is n / BLOCK_SIZE blocks, so its grid-stride loops run one
# iteration per thread: here one work item per thread, tid = i - 1.
@inline function block_range_global(i, data)
    t = (i - 1) % Int32
    JACC.@atomic :monotonic data[t % BLOCK_SIZE + Int32(1)] += one(eltype(data))
    return nothing
end

@inline function warp_range_global(i, data)
    t = (i - 1) % Int32
    JACC.@atomic :monotonic data[(t & Int32(0x1F)) + Int32(1)] += one(eltype(data))
    return nothing
end

@inline function single_range_global(i, data, offset::Int32)
    JACC.@atomic :monotonic data[offset + Int32(1)] += one(eltype(data))
    return nothing
end

# JACC has no block-shared memory: the "shared memory" variants add into a
# per-block slice of a global scratch array (smem), which keeps the
# per-block address pattern but not the on-chip latency. As in the original,
# the write-back condition (block == number of blocks) is never true, so
# `data` is left unchanged.
@inline function block_range_shared(i, data, smem, nblocks::Int32)
    t = (i - 1) % Int32
    b, tx = divrem(t, BLOCK_SIZE)
    JACC.@atomic :monotonic smem[b * BLOCK_SIZE + tx + Int32(1)] += one(eltype(data))
    if b == nblocks
        @inbounds data[tx + Int32(1)] = smem[b * BLOCK_SIZE + tx + Int32(1)]
    end
    return nothing
end

@inline function warp_range_shared(i, data, smem, nblocks::Int32)
    t = (i - 1) % Int32
    b, tx = divrem(t, BLOCK_SIZE)
    JACC.@atomic :monotonic smem[b * BLOCK_SIZE + (t & Int32(0x1F)) + Int32(1)] += one(eltype(data))
    if b == nblocks && tx < Int32(0x1F)
        @inbounds data[tx + Int32(1)] = smem[b * BLOCK_SIZE + tx + Int32(1)]
    end
    return nothing
end

@inline function single_range_shared(i, data, smem, offset::Int32, nblocks::Int32)
    t = (i - 1) % Int32
    b, tx = divrem(t, BLOCK_SIZE)
    JACC.@atomic :monotonic smem[b * BLOCK_SIZE + offset + Int32(1)] += one(eltype(data))
    if b == nblocks && tx == Int32(0)
        @inbounds data[tx + Int32(1)] = smem[b * BLOCK_SIZE + tx + Int32(1)]
    end
    return nothing
end

function atomic_perf(::Type{T}, n, t, repeat) where {T}
    data = T[T(i % 1024 + 1) for i in 0:(t - 1)]
    nblocks = Int32(n ÷ BLOCK_SIZE)
    d_data = JACC.array(data)
    smem = JACC.zeros(T, Int(nblocks) * Int(BLOCK_SIZE))

    launch(f, args...) = JACC.parallel_for(range = n, f = f, args = args, sync = false,
                                           threads = Int(BLOCK_SIZE), shmem_size = 0)
    # JIT warm-up on scratch data (d_data is reset before each timed run)
    for f in (block_range_global, warp_range_global)
        launch(f, d_data)
    end
    launch(single_range_global, d_data, Int32(0))
    for f in (block_range_shared, warp_range_shared)
        launch(f, d_data, smem, nblocks)
    end
    launch(single_range_shared, d_data, smem, Int32(0), nblocks)
    JACC.synchronize()

    function report(ref!)
        h_data = Array(d_data)
        r_data = copy(data)
        for k in 0:(repeat - 1)
            ref!(r_data, k)
        end
        @printf("%s\n", h_data != r_data ? "FAIL" : "PASS")
    end
    function timed(name, body)
        copyto!(d_data, data)
        time = elapsed_ns(() -> for k in 0:(repeat - 1); body(k); end)
        @printf("Average execution time of %s: %f (us)\n", name, Float32(time * 1.0f-3 / repeat))
    end

    timed("BlockRangeAtomicOnGlobalMem", k -> launch(block_range_global, d_data))
    report((r, k) -> for j in 0:(n - 1); r[j % BLOCK_SIZE + 1] += one(T); end)

    timed("WarpRangeAtomicOnGlobalMem", k -> launch(warp_range_global, d_data))
    report((r, k) -> for j in 0:(n - 1); r[(j & 0x1F) + 1] += one(T); end)

    timed("SingleRangeAtomicOnGlobalMem", k -> launch(single_range_global, d_data, Int32(k % BLOCK_SIZE)))
    report((r, k) -> for j in 0:(n - 1); r[k % BLOCK_SIZE + 1] += one(T); end)

    timed("BlockRangeAtomicOnSharedMem", k -> launch(block_range_shared, d_data, smem, nblocks))
    report((r, k) -> nothing)

    timed("WarpRangeAtomicOnSharedMem", k -> launch(warp_range_shared, d_data, smem, nblocks))
    report((r, k) -> nothing)

    timed("SingleRangeAtomicOnSharedMem", k -> launch(single_range_shared, d_data, smem, Int32(k % BLOCK_SIZE), nblocks))
    report((r, k) -> nothing)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    n = 3 * 4 * 7 * 8 * 9 * 256  # number of threads
    len = 1024                   # data array length

    @printf("\nFP64 atomic add\n")
    atomic_perf(Float64, n, len, repeat)
    @printf("\nINT32 atomic add\n")
    atomic_perf(Int32, n, len, repeat)
    @printf("\nFP32 atomic add\n")
    atomic_perf(Float32, n, len, repeat)
end

main(ARGS)
