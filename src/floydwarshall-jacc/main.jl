# floydwarshall: all-pairs shortest paths, one launch per intermediate node.
# Ported from floydwarshall-omp (checked against floydwarshall-cuda).
# Usage: julia --project=../jacc-common main.jl <number of nodes> <iterations> <block size>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAXDISTANCE = 200

# Reference CPU implementation of FloydWarshall PathFinding
function floydWarshallCPUReference(pathDistanceMatrix, pathMatrix, numNodes)
    width = numNodes
    for k in 0:(numNodes - 1)
        for y in 0:(numNodes - 1)
            yXwidth = y * numNodes
            for x in 0:(numNodes - 1)
                distanceYtoX = pathDistanceMatrix[yXwidth + x + 1]
                distanceYtoK = pathDistanceMatrix[yXwidth + k + 1]
                distanceKtoX = pathDistanceMatrix[k * width + x + 1]
                indirectDistance = distanceYtoK + distanceKtoX
                if indirectDistance < distanceYtoX
                    pathDistanceMatrix[yXwidth + x + 1] = indirectDistance
                    pathMatrix[yXwidth + x + 1] = k % UInt32
                end
            end
        end
    end
end

# One pass; one work item per matrix element, row-major (consecutive items on consecutive x).
@inline function floydWarshallPass(i, pathDistanceBuffer, pathBuffer, numNodes::Int32, pass::Int32)
    yValue, xValue = divrem((i - 1) % Int32, numNodes)
    k = pass
    @inbounds oldWeight = reinterpret(Int32, pathDistanceBuffer[yValue * numNodes + xValue + Int32(1)])
    @inbounds tempWeight = reinterpret(Int32, pathDistanceBuffer[yValue * numNodes + k + Int32(1)] +
                                              pathDistanceBuffer[k * numNodes + xValue + Int32(1)])
    if tempWeight < oldWeight
        @inbounds pathDistanceBuffer[yValue * numNodes + xValue + Int32(1)] = reinterpret(UInt32, tempWeight)
        @inbounds pathBuffer[yValue * numNodes + xValue + Int32(1)] = reinterpret(UInt32, k)
    end
    return nothing
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of nodes> <iterations> <block size>")
        exit(1)
    end
    numNodes = parse(Int, args[1])
    numIterations = parse(Int, args[2])
    blockSize = parse(Int, args[3])

    # numNodes is a multiple of blockSize
    if numNodes % blockSize != 0
        numNodes = (numNodes ÷ blockSize + 1) * blockSize
    end

    pathDistanceMatrix = Vector{UInt32}(undef, numNodes * numNodes)
    pathMatrix = Vector{UInt32}(undef, numNodes * numNodes)

    g = CRand(2)
    for i in 0:(numNodes - 1), j in 0:(numNodes - 1)
        pathDistanceMatrix[i * numNodes + j + 1] = crand(g) % (MAXDISTANCE + 1)
    end
    for i in 0:(numNodes - 1)
        pathDistanceMatrix[i * numNodes + i + 1] = 0
    end

    # pathMatrix(i,j) = k means the shortest path from i to j passes through k; initially i
    for i in 0:(numNodes - 1)
        for j in 0:(i - 1)
            pathMatrix[i * numNodes + j + 1] = i
            pathMatrix[j * numNodes + i + 1] = j
        end
        pathMatrix[i * numNodes + i + 1] = i
    end

    verificationPathDistanceMatrix = copy(pathDistanceMatrix)
    verificationPathMatrix = copy(pathMatrix)

    numPasses = numNodes
    # The original's blockSize x blockSize thread blocks (capped at 16 x 16) are a launch
    # shape only; the port launches 256-item blocks of row-major elements.
    if blockSize * blockSize > 256
        blockSize = 16
    end

    pathDistanceBuffer = JACC.zeros(UInt32, numNodes * numNodes)
    pathBuffer = JACC.zeros(UInt32, numNodes * numNodes)
    n32 = Int32(numNodes)
    pass!(p) = JACC.parallel_for(range = numNodes * numNodes, f = floydWarshallPass,
                                 args = (pathDistanceBuffer, pathBuffer, n32, Int32(p)),
                                 threads = 256, shmem_size = 0, sync = false)
    pass!(0)  # JIT warm-up; the buffer is reset before every timed iteration
    JACC.synchronize()

    total_time = 0.0f0
    # copy the matrix from a host to a device "iterations" times,
    # but copy the result from a device to a host once
    for _ in 1:numIterations
        copyto!(pathDistanceBuffer, pathDistanceMatrix)
        t = elapsed_ns() do
            for p in 0:(numPasses - 1)
                pass!(p)
            end
        end
        total_time += t
    end
    @printf("Average kernel execution time %f (s)\n", (total_time * 1.0f-9) / numIterations)

    copyto!(pathDistanceMatrix, Array(pathDistanceBuffer))

    # verify
    floydWarshallCPUReference(verificationPathDistanceMatrix, verificationPathMatrix, numNodes)
    if pathDistanceMatrix == verificationPathDistanceMatrix
        println("PASS")
    else
        println("FAIL")
        if numNodes <= 8
            for i in 0:(numNodes - 1)
                for j in 0:(numNodes - 1)
                    @printf("host: %u ", verificationPathDistanceMatrix[i * numNodes + j + 1])
                end
                println()
            end
            for i in 0:(numNodes - 1)
                for j in 0:(numNodes - 1)
                    @printf("device: %u ", pathDistanceMatrix[i * numNodes + j + 1])
                end
                println()
            end
        end
    end
end

main(ARGS)
