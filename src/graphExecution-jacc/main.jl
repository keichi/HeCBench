# graphExecution: a two-kernel double-precision reduction (100 iterations
# plus copies) replayed as a captured CUDA graph and launched eagerly on a
# stream. Ported from graphExecution-cuda.
# Usage: julia --project=../jacc-common main.jl [repeat]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THREADS_PER_BLOCK = 256
const INNER_ITERS = 100
const DEFAULT_LAUNCH_ITERATIONS = 32
const SHMEM = THREADS_PER_BLOCK * sizeof(Float64)

# Both kernels keep CUDA's block structure: JACC.shared with 256 work items
# per block, sync_workgroup for cg::sync of the block and of the 32-tile
# (every step is reached by all work items), and the final warp's shfl_down
# tree as a shared tree with a barrier per step (same order for lane 0).
@inline function reduce_kernel(i, inputVec, outputVec, inputSize::Int32, nthreads::Int32, outputSize::Int32)
    tmp = shared_inline(SharedZeros{Float64,THREADS_PER_BLOCK}())
    tid = (i - 1) % Int32
    rank = tid % Int32(THREADS_PER_BLOCK)
    blk = tid ÷ Int32(THREADS_PER_BLOCK)
    temp_sum = 0.0
    k = tid
    while k < inputSize
        @inbounds temp_sum += Float64(inputVec[k + 1])
        k += nthreads
    end
    @inbounds tmp[rank + 1] = temp_sum
    JACC.sync_workgroup()
    beta = temp_sum
    lane = rank % Int32(32)
    s = Int32(16)
    while s > 0
        if lane < s
            @inbounds beta += tmp[rank + s + 1]
            @inbounds tmp[rank + 1] = beta
        end
        JACC.sync_workgroup()
        s >>= 1
    end
    JACC.sync_workgroup()
    if rank == 0 && blk < outputSize
        beta = 0.0
        for w in Int32(0):Int32(32):Int32(THREADS_PER_BLOCK - 1)
            @inbounds beta += tmp[w + 1]
        end
        @inbounds outputVec[blk + 1] = beta
    end
    return nothing
end

# reduceFinal: one block of 256
@inline function reduce_final(i, inputVec, result, inputSize::Int32)
    tmp = shared_inline(SharedZeros{Float64,THREADS_PER_BLOCK}())
    rank = (i - 1) % Int32
    temp_sum = 0.0
    k = rank
    while k < inputSize
        @inbounds temp_sum += inputVec[k + 1]
        k += Int32(THREADS_PER_BLOCK)
    end
    @inbounds tmp[rank + 1] = temp_sum
    JACC.sync_workgroup()
    if rank < 128
        @inbounds tmp[rank + 1] = temp_sum = temp_sum + tmp[rank + 129]
    end
    JACC.sync_workgroup()
    if rank < 64
        @inbounds tmp[rank + 1] = temp_sum = temp_sum + tmp[rank + 65]
    end
    JACC.sync_workgroup()
    if rank < 32
        @inbounds temp_sum += tmp[rank + 33]
        @inbounds tmp[rank + 1] = temp_sum
    end
    JACC.sync_workgroup()
    s = Int32(16)
    while s > 0
        if rank < s
            @inbounds temp_sum += tmp[rank + s + 1]
            @inbounds tmp[rank + 1] = temp_sum
        end
        JACC.sync_workgroup()
        s >>= 1
    end
    if rank == 0
        @inbounds result[1] = temp_sum
    end
    return nothing
end

function init_input(size)
    g = CRand(123)
    return [Float32(crand(g) & 0xFF) / Float32(HeCBenchJACC.RAND_MAX) for _ in 1:size]
end

function usingStream(inputVec_h, inputVec_d, outputVec_d, result_d, result_h, inputSize, numOfBlocks)
    copyto!(inputVec_d, inputVec_h)
    nthreads = numOfBlocks * THREADS_PER_BLOCK
    for _ in 1:INNER_ITERS
        fill!(outputVec_d, 0.0)
        JACC.parallel_for(range = nthreads, f = reduce_kernel,
                          args = (inputVec_d, outputVec_d, Int32(inputSize), Int32(nthreads), Int32(numOfBlocks)),
                          threads = THREADS_PER_BLOCK, sync = false, shmem_size = SHMEM)
        JACC.parallel_for(range = THREADS_PER_BLOCK, f = reduce_final, args = (outputVec_d, result_d, Int32(numOfBlocks)),
                          threads = THREADS_PER_BLOCK, sync = false, shmem_size = SHMEM)
    end
    copyto!(result_h, result_d)
end

function benchmark(inputVec_h, inputVec_d, outputVec_d, result_d, inputSize, numOfBlocks, repeat)
    result_r = 0.0
    for v in inputVec_h
        result_r += v
    end
    result_h = [0.0]
    run() = usingStream(inputVec_h, inputVec_d, outputVec_d, result_d, result_h, inputSize, numOfBlocks)

    # 1. Eager warmup
    run()
    JACC.synchronize()

    # 2. JACC has no graph capture: nothing is captured or instantiated.
    @printf("Capture+instantiate time: %f (us)\n", 0.0)

    # 3. "Graph" replays are eager launches of the same sequence
    run()
    JACC.synchronize()
    result_h[1] = 0.0
    fill!(result_d, 0.0)

    # 4. Timed "graph" replays
    t0 = time_ns()
    for _ in 1:repeat
        run()
        JACC.synchronize()
    end
    t1 = time_ns()
    @printf("%s\n", abs(result_h[1] - result_r) < 1e-6 ? "PASS" : "FAIL")
    @printf("Average execution time of using Graph: %f (us)\n\n", (t1 - t0) * 1e-3 / repeat)

    result_h[1] = 0.0
    fill!(result_d, 0.0)

    # 5. Timed eager
    t0 = time_ns()
    for _ in 1:repeat
        run()
        JACC.synchronize()
    end
    t1 = time_ns()
    @printf("%s\n", abs(result_h[1] - result_r) < 1e-6 ? "PASS" : "FAIL")
    @printf("Average execution time of using Stream: %f (us)\n\n", (t1 - t0) * 1e-3 / repeat)
end

function main(args)
    repeat = DEFAULT_LAUNCH_ITERATIONS
    if length(args) == 1
        repeat = something(tryparse(Int, args[1]), 0)
    elseif length(args) > 1
        @printf("Usage: %s [repeat]\n", PROGRAM_FILE)
        return 1
    end
    if repeat < 1
        @printf("repeat must be >= 1\n")
        return 1
    end
    println(stderr, "graphExecution-jacc: JACC has no CUDA graphs; the 'Graph' lines time the same eager launch sequence and capture time prints 0")

    maxBlocks = 512
    size = 512
    while size <= 1 << 27
        @printf("\n-----------------------------\n")
        @printf("%d elements\n", size)
        @printf("Threads per block  = %d\n", THREADS_PER_BLOCK)
        @printf("Launch iterations = %d\n", repeat)

        inputVec_h = init_input(size)
        inputVec_d = JACC.array(Float32, size)
        outputVec_d = JACC.array(Float64, maxBlocks)
        result_d = JACC.array(Float64, 1)

        benchmark(inputVec_h, inputVec_d, outputVec_d, result_d, size, maxBlocks, repeat)

        foreach(finalize, (inputVec_d, outputVec_d, result_d))
        size *= 512
    end
    return 0
end

exit(main(ARGS))
