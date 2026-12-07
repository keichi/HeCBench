# layout: sum of apples per tree with array-of-structures vs structure-of-arrays layouts.
# Ported from layout-omp. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TREE_NUM = Int32(4096)
const TREE_SIZE = Int32(4096)
const GROUP_SIZE = 256

# trees[gid].apples[i]: tree-major layout
@inline function AoSKernel(i, trees, outBuf, treeSize::Int32)
    gid = (i - 1) % Int32
    res = UInt32(0)
    base = gid * treeSize
    for k in Int32(0):(treeSize - Int32(1))
        @inbounds res += trees[base + k + Int32(1)] % UInt32
    end
    @inbounds outBuf[i] = res % Int32
    return nothing
end

# applesOnTrees[i].trees[gid]: apple-major layout (coalesced)
@inline function SoAKernel(i, applesOnTrees, outBuf, treeSize::Int32, treeNumber::Int32)
    gid = (i - 1) % Int32
    res = UInt32(0)
    for k in Int32(0):(treeSize - Int32(1))
        @inbounds res += applesOnTrees[k * treeNumber + gid + Int32(1)] % UInt32
    end
    @inbounds outBuf[i] = res % Int32
    return nothing
end

aos!(inp, out; sync = false) =
    JACC.parallel_for(range = Int(TREE_NUM), f = AoSKernel, args = (inp, out, TREE_SIZE),
                      threads = GROUP_SIZE, shmem_size = 0, sync = sync)
soa!(inp, out; sync = false) =
    JACC.parallel_for(range = Int(TREE_NUM), f = SoAKernel, args = (inp, out, TREE_SIZE, TREE_NUM),
                      threads = GROUP_SIZE, shmem_size = 0, sync = sync)

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end

    iterations = parse(Int, args[1])  # Number of iterations for kernel execution
    treeSize = TREE_SIZE
    treeNumber = TREE_NUM
    fail = false

    if iterations < 1
        print("Iterations cannot be 0 or negative. Exiting..\n")
        exit(255)
    end
    if treeNumber < GROUP_SIZE
        println("treeNumber should be larger than the work group size")
        exit(255)
    end
    if treeNumber % 256 != 0
        println("treeNumber should be a multiple of 256")
        exit(255)
    end

    elements = Int(treeSize) * Int(treeNumber)

    # input data
    data = Vector{Int32}(undef, elements)

    # compute reference for verification (int arithmetic wraps)
    reference = zeros(Int32, treeNumber)
    for i in Int32(0):(treeNumber - Int32(1))
        for j in Int32(0):(treeSize - Int32(1))
            reference[i + 1] += i * treeSize + j
        end
    end

    outputBuffer = JACC.zeros(Int32, Int(treeNumber))

    # initialize aos data
    for i in Int32(0):(treeNumber - Int32(1))
        for j in Int32(0):(treeSize - Int32(1))
            data[j + i * treeSize + 1] = j + i * treeSize
        end
    end
    inputBuffer = JACC.array(data)

    # JIT warm-up (the original has none); the timed launches overwrite the output
    aos!(inputBuffer, outputBuffer; sync = true)
    t = elapsed_ns() do
        for _ in 1:iterations
            aos!(inputBuffer, outputBuffer)
        end
    end
    @printf("Average kernel execution time (AoS): %g (us)\n", (t * 1.0f-3) / iterations)

    deviceResult = Array(outputBuffer)
    for i in 1:treeNumber
        if deviceResult[i] != reference[i]
            fail = true
            break
        end
    end
    println(fail ? "FAIL" : "PASS")

    # initialize soa data
    for i in Int32(0):(treeNumber - Int32(1))
        for j in Int32(0):(treeSize - Int32(1))
            data[i + j * treeNumber + 1] = j + i * treeSize
        end
    end
    copyto!(inputBuffer, data)

    soa!(inputBuffer, outputBuffer; sync = true)
    t = elapsed_ns() do
        for _ in 1:iterations
            soa!(inputBuffer, outputBuffer)
        end
    end
    @printf("Average kernel execution time (SoA): %g (us)\n", (t * 1.0f-3) / iterations)

    deviceResult = Array(outputBuffer)
    for i in 1:treeNumber
        if deviceResult[i] != reference[i]
            fail = true
            break
        end
    end
    println(fail ? "FAIL" : "PASS")
end

main(ARGS)
