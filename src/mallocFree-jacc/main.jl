# mallocFree: time of device memory allocation and deallocation for sizes from
# 64 B up to the largest that fits NUM_ITER + 1 times in the given memory size.
# Ported from mallocFree-cuda. Usage: julia --project=../jacc-common main.jl <total global memory size in bytes>
#
# Not expressible in JACC: managed memory (cudaMallocManaged) and mapped pinned
# host memory (cudaHostAlloc with cudaHostAllocMapped); those two of the three
# sections are skipped with a message on stderr. The device section times
# JACC.array(Int32, n) / finalize in place of cudaMalloc / cudaFree; with the
# CUDA backend these go through CUDA.jl's stream-ordered memory pool, so after
# the first round they reuse pooled memory rather than call cudaMalloc.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_SIZE = 19  # size up to 16M
const NUM_ITER = 500  # Total GPU memory up to 16M*500=8G

function setup(totalGlobalMem)
    size = zeros(Int, NUM_SIZE)
    num = NUM_SIZE
    for i in 0:NUM_SIZE-1
        size[i+1] = 1 << (i + 6)
        if (NUM_ITER + 1) * size[i+1] > totalGlobalMem
            num = i
            break
        end
    end
    A = fill(Int32(1), size[num] ÷ sizeof(Int32))  # valSet(A, 1, size[num - 1])
    return size, num, A
end

# host clock without device synchronization, as the original's
wall_ns(f) = (t = time_ns(); f(); time_ns() - t)

# bytes to Int32 elements, as the original's int arrays (sizes are multiples of 64)
alloc(sz) = JACC.array(Int32, sz ÷ sizeof(Int32))

function testInit(size)
    println("Initial allocation and deallocation")
    local Ad
    time = wall_ns() do
        Ad = alloc(size)
    end
    @printf("cudaMalloc(%d) takes %f us\n", size, time * 1e-3)
    time = wall_ns() do
        finalize(Ad)
    end
    @printf("cudaFree(%d) takes %f us\n", size, time * 1e-3)
    println()
end

function run_device(size, num)
    Ad = Vector{Any}(nothing, NUM_ITER)
    for i in 1:num
        time = wall_ns() do
            for j in 1:NUM_ITER
                Ad[j] = alloc(size[i])
            end
        end
        @printf("cudaMalloc(%d) takes %f us\n", size[i], time * 1e-3 / NUM_ITER)

        time = wall_ns() do
            for j in 1:NUM_ITER
                finalize(Ad[j])
                Ad[j] = nothing
            end
        end
        @printf("cudaFree(%d) takes %f us\n", size[i], time * 1e-3 / NUM_ITER)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <total global memory size in bytes>\n", PROGRAM_FILE)
        exit(1)
    end
    totalGlobalMem = parse(Int, args[1])
    size, num, A = setup(totalGlobalMem)

    # JIT warm-up of allocation, finalize and the printf formats
    redirect_stdout(devnull) do
        testInit(size[1])
        run_device(size, 1)
    end

    println("\n==== Evaluate cudaMallocManaged and cudaFree ====")
    println(stderr, "skipped: managed memory (cudaMallocManaged) is not expressible in JACC")

    println("\n==== Evaluate cudaMalloc and cudaFree ====")
    testInit(size[1])
    run_device(size, num)

    println("\n==== Evaluate cudaHostAlloc (cudaHostAllocMapped) and cudaFreeHost ====")
    println(stderr, "skipped: mapped pinned host memory (cudaHostAlloc) is not expressible in JACC")
end

main(ARGS)
