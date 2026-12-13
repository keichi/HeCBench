# threadfence: sum an array in one launch; the last block to finish (atomic
# counter after a fence) publishes the total and resets the counter.
# Ported from threadfence-cuda (-omp checks after every launch and drops the
# fence). Usage: julia --project=../jacc-common main.jl REPEAT N
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK = Int32(256)

# One work item per CUDA block sums its 256 elements in registers (the
# original adds them to a shared float atomically, in any order). Without
# block-shared memory the last block cannot fold result[] in parallel, so
# each block's partial goes atomically into acc[1] instead of result[bid];
# the seq_cst counter increment after it plays the __threadfence, and the
# work item that sees count == nblocks-1 publishes acc into result[1] and
# resets acc and count for the next launch.
@inline function sum_kernel(b, array, N::Int32, count, acc, result, nblocks::UInt32)
    base = (b - Int32(1)) * BLOCK
    s = 0.0f0
    for l in Int32(1):BLOCK
        gid = base + l
        gid <= N && (s += @inbounds array[gid])
    end
    @inbounds JACC.@atomic :monotonic acc[1] += s
    @inbounds old = (JACC.@atomic count[1] + UInt32(1)).first
    if old == nblocks - UInt32(1)
        @inbounds result[1] = JACC.@atomic :acquire acc[1]
        @inbounds JACC.@atomic :monotonic acc[1] = 0.0f0
        @inbounds JACC.@atomic :release count[1] = UInt32(0)
    end
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <repeat> <array length>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    N = parse(Int32, args[2])
    grids = (N + BLOCK - Int32(1)) ÷ BLOCK

    d_result = JACC.array(Float32, Int(grids))
    d_array = JACC.array(fill(-1.0f0, N))
    d_count = JACC.zeros(UInt32, 1)
    d_acc = JACC.zeros(Float32, 1)

    launch() = JACC.parallel_for(range = Int(grids), f = sum_kernel,
        args = (d_array, N, d_count, d_acc, d_result, UInt32(grids)), sync = false, shmem_size = 0)
    launch()  # JIT warm-up; the kernel leaves count and acc reset
    JACC.synchronize()

    time = 0.0
    for _ in 1:repeat
        time += elapsed_ns(launch)
    end

    h_sum = Array(d_result)[1]
    ok = h_sum == -1.0f0 * N

    ok && @printf("Average kernel execution time: %f (ms)\n", time * Float64(1.0f-6) / repeat)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
