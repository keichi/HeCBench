# eigenvalue: eigenvalues of a symmetric tridiagonal matrix by bisection (Sturm counts).
# Ported from eigenvalue-cuda (AMD APP SDK sample).
# Usage: julia --project=../jacc-common main.jl <length of the diagonal of the square matrix> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- kernels.cu ----

# Returns the count as a float, like the device function of the original.
@inline function calNumEigenValuesLessThan(x::Float32, width::UInt32, diagonal, offDiagonal)
    count = UInt32(0)

    @inbounds prev_diff = (diagonal[1] - x)
    count += (prev_diff < 0) ? UInt32(1) : UInt32(0)
    i = UInt32(1)
    while i < width
        @inbounds diff = (diagonal[i + 1] - x) - ((offDiagonal[i] * offDiagonal[i]) / prev_diff)

        count += (diff < 0) ? UInt32(1) : UInt32(0)
        prev_diff = diff
        i += UInt32(1)
    end
    return Float32(count)
end

@inline function calNumEigenValueInterval(i, numEigenIntervals, eigenIntervals, diagonal, offDiagonal, width::UInt32)
    gid = (i - 1) % UInt32
    lowerId = UInt32(2) * gid
    upperId = lowerId + UInt32(1)
    @inbounds lowerLimit = eigenIntervals[lowerId + 1]
    @inbounds upperLimit = eigenIntervals[upperId + 1]
    lower = unsafe_trunc(UInt32, calNumEigenValuesLessThan(lowerLimit, width, diagonal, offDiagonal))
    upper = unsafe_trunc(UInt32, calNumEigenValuesLessThan(upperLimit, width, diagonal, offDiagonal))
    @inbounds numEigenIntervals[gid + 1] = upper - lower
    return nothing
end

@inline function recalculateEigenIntervals(i, newEigenIntervals, eigenIntervals, numEigenIntervals,
                                           diagonal, offDiagonal, width::UInt32, tolerance::Float32)
    gid = (i - 1) % UInt32
    lowerId = UInt32(2) * gid
    upperId = lowerId + UInt32(1)
    currentIndex = gid

    index = UInt32(0)
    while currentIndex >= @inbounds numEigenIntervals[index + 1]
        @inbounds currentIndex -= numEigenIntervals[index + 1]
        index += UInt32(1)
    end

    lId = UInt32(2) * index + 1  # 1-based
    uId = lId + UInt32(1)

    @inbounds nei = numEigenIntervals[index + 1]
    @inbounds el = eigenIntervals[lId]
    @inbounds eu = eigenIntervals[uId]
    # if the number of eigenvalues in the interval is just 1
    if nei == UInt32(1)
        midValue = (eu + el) / 2
        n = calNumEigenValuesLessThan(midValue, width, diagonal, offDiagonal)
        n -= calNumEigenValuesLessThan(el, width, diagonal, offDiagonal)

        # check if the interval size is less than tolerance levels
        if eu - el < tolerance
            @inbounds newEigenIntervals[lowerId + 1] = el
            @inbounds newEigenIntervals[upperId + 1] = eu
        elseif n == 0  # if the eigenvalue lies in the right half of the interval
            @inbounds newEigenIntervals[lowerId + 1] = midValue
            @inbounds newEigenIntervals[upperId + 1] = eu
        else           # if the eigenvalue lies in the left half of the interval
            @inbounds newEigenIntervals[lowerId + 1] = el
            @inbounds newEigenIntervals[upperId + 1] = midValue
        end
    # split the intervals into equal intervals of size divisionWidth
    else  # (numEigenIntervals[index] > 1)
        divisionWidth = (eu - el) / Float32(nei)
        lo = el + divisionWidth * Float32(currentIndex)
        @inbounds newEigenIntervals[lowerId + 1] = lo
        @inbounds newEigenIntervals[upperId + 1] = lo + divisionWidth
    end
    return nothing
end

# ---- reference.cu ----

function calNumEigenValuesLessThan_ref(diagonal, offDiagonal, length::UInt32, x::Float32)
    count = UInt32(0)

    prev_diff = (diagonal[1] - x)
    count += (prev_diff < 0) ? UInt32(1) : UInt32(0)
    for i in UInt32(1):(length - UInt32(1))
        diff = (diagonal[i + 1] - x) - ((offDiagonal[i] * offDiagonal[i]) / prev_diff)

        count += (diff < 0) ? UInt32(1) : UInt32(0)
        prev_diff = diff
    end
    return count
end

function eigenValueCPUReference(diagonal, offDiagonal, length::UInt32, eigenIntervals, newEigenIntervals, tolerance::Float32)
    offset = UInt32(0)
    for i in UInt32(0):(length - UInt32(1))
        lid = 2 * i + 1  # 1-based
        uid = lid + 1

        eigenValuesLessLowerBound = calNumEigenValuesLessThan_ref(diagonal, offDiagonal, length, eigenIntervals[lid])
        eigenValuesLessUpperBound = calNumEigenValuesLessThan_ref(diagonal, offDiagonal, length, eigenIntervals[uid])

        numSubIntervals = eigenValuesLessUpperBound - eigenValuesLessLowerBound

        if numSubIntervals > 1
            avgSubIntervalWidth = (eigenIntervals[uid] - eigenIntervals[lid]) / Float32(numSubIntervals)

            for j in UInt32(0):(numSubIntervals - UInt32(1))
                newLid = 2 * (offset + j) + 1
                newUid = newLid + 1

                newEigenIntervals[newLid] = eigenIntervals[lid] + Float32(j) * avgSubIntervalWidth
                newEigenIntervals[newUid] = newEigenIntervals[newLid] + avgSubIntervalWidth
            end
        elseif numSubIntervals == 1
            lowerBound = eigenIntervals[lid]
            upperBound = eigenIntervals[uid]

            mid = (lowerBound + upperBound) / 2

            newLid = 2 * offset + 1
            newUid = newLid + 1

            if upperBound - lowerBound < tolerance
                newEigenIntervals[newLid] = lowerBound
                newEigenIntervals[newUid] = upperBound
            elseif calNumEigenValuesLessThan_ref(diagonal, offDiagonal, length, mid) == eigenValuesLessUpperBound
                newEigenIntervals[newLid] = lowerBound
                newEigenIntervals[newUid] = mid
            else
                newEigenIntervals[newLid] = mid
                newEigenIntervals[newUid] = upperBound
            end
        end
        offset += numSubIntervals
    end
    return offset
end

# Checks if the difference between lowerlimit and upperlimit of all intervals is below tolerance levels
function isComplete(eigenIntervals, length, tolerance::Float32)
    for i in 0:(length - 1)
        lid = 2 * i + 1
        uid = lid + 1
        if eigenIntervals[uid] - eigenIntervals[lid] >= tolerance
            return true
        end
    end
    return false
end

# gerschgorin interval (lowerbound and upperbound of the eigenvalues) of a tridiagonal symmetric matrix
function computeGerschgorinInterval(diagonal, offDiagonal, length)
    lowerLimit = diagonal[1] - abs(offDiagonal[1])
    upperLimit = diagonal[1] + abs(offDiagonal[1])

    for i in 1:(length - 2)
        r = abs(offDiagonal[i]) + abs(offDiagonal[i + 1])
        lowerLimit = (lowerLimit > (diagonal[i + 1] - r)) ? (diagonal[i + 1] - r) : lowerLimit
        upperLimit = (upperLimit < (diagonal[i + 1] + r)) ? (diagonal[i + 1] + r) : upperLimit
    end

    lowerLimit = (lowerLimit > (diagonal[length] - abs(offDiagonal[length - 1]))) ?
        (diagonal[length] - abs(offDiagonal[length - 1])) : lowerLimit
    upperLimit = (upperLimit < (diagonal[length] + abs(offDiagonal[length - 1]))) ?
        (diagonal[length] + abs(offDiagonal[length - 1])) : upperLimit

    return lowerLimit, upperLimit
end

# ---- utils.cu ----

# Note: returns 0 for a power of two (as the original).
isPowerOf2(val) = ((val & (-val)) - val == 0 && val != 0) ? 0 : 1

function roundToPowerOf2(val::Int32)
    val -= Int32(1)
    for i in 0:3  # sizeof(int) iterations
        val |= val >> (1 << i)
    end
    return val + Int32(1)
end

function fillRandom!(arrayPtr, width, height, rangeMin::Float32, rangeMax::Float32, seed)
    g = CRand(seed)
    range = Float64(rangeMax - rangeMin) + 1.0
    # random initialisation of input
    for i in 0:(height - 1), j in 0:(width - 1)
        index = i * width + j
        arrayPtr[index + 1] = rangeMin + Float32(range * crand(g) / (Float64(HeCBenchJACC.RAND_MAX) + 1.0))
    end
end

function compare(refData, data, length, epsilon = 1.0f-6)
    error = 0.0f0
    ref = 0.0f0
    for i in 2:length  # from index 1, as the original
        diff = refData[i] - data[i]
        error += diff * diff
        ref += refData[i] * refData[i]
    end
    normRef = sqrt(ref)
    if abs(ref) < 1.0f-7
        return false
    end
    normError = sqrt(error)
    error = normError / normRef
    return error < epsilon
end

# ---- main.cu ----

# Returns `in`, the index of the buffer holding the result.
function runKernels(diagonalBuffer, numEigenValuesIntervalBuffer, offDiagonalBuffer, eigenIntervalBuffer,
                    eigenIntervals,  # reset the eigenvalue intervals buffer
                    length, tolerance::Float32)
    for i in 1:2
        copyto!(eigenIntervalBuffer[i], eigenIntervals[i])
    end
    w = UInt32(length)

    in = 0
    while isComplete(eigenIntervals[in + 1], length, tolerance)
        JACC.parallel_for(range = length, f = calNumEigenValueInterval, threads = 256, shmem_size = 0, sync = false,
                          args = (numEigenValuesIntervalBuffer, eigenIntervalBuffer[in + 1],
                                  diagonalBuffer, offDiagonalBuffer, w))

        JACC.parallel_for(range = length, f = recalculateEigenIntervals, threads = 256, shmem_size = 0, sync = false,
                          args = (eigenIntervalBuffer[2 - in], eigenIntervalBuffer[in + 1],
                                  numEigenValuesIntervalBuffer, diagonalBuffer, offDiagonalBuffer, w, tolerance))

        in = 1 - in

        copyto!(eigenIntervals[in + 1], eigenIntervalBuffer[in + 1])
    end
    return in
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <length of the diagonal of the square matrix> <repeat>")
        exit(1)
    end

    # Length of the diagonal of the square matrix
    len = parse(Int32, args[1])
    # Number of iterations for kernel execution
    iterations = parse(Int, args[2])
    # Seed value for random number generation
    seed = UInt32(123)

    if isPowerOf2(len) != 0
        len = roundToPowerOf2(len)
    end
    if len < 256
        len = Int32(256)
    end
    n = Int(len)

    diagonal = Vector{Float32}(undef, n)
    offDiagonal = Vector{Float32}(undef, n - 1)
    # eigenvalue intervals interleaved: lower bound followed by upper bound; two for two passes
    eigenIntervals = [Vector{Float32}(undef, 2 * n) for _ in 1:2]

    # random initialisation of input using a seed
    fillRandom!(diagonal, n, 1, 0.0f0, 255.0f0, seed)
    fillRandom!(offDiagonal, n - 1, 1, 0.0f0, 255.0f0, seed + 10)

    # calculate the upperbound and the lowerbound of the eigenvalues of the matrix
    lowerLimit, upperLimit = computeGerschgorinInterval(diagonal, offDiagonal, n)

    # initialize the eigenvalue intervals
    eigenIntervals[1][1] = lowerLimit
    eigenIntervals[1][2] = upperLimit
    # the following intervals have no eigenvalues
    for i in 3:(2 * n)
        eigenIntervals[1][i] = upperLimit
    end
    # eigenIntervals[1] (the second buffer) is uninitialized in the original
    fill!(eigenIntervals[2], 0.0f0)

    tolerance = 0.001f0

    diagonalBuffer = JACC.array(diagonal)
    numEigenValuesIntervalBuffer = JACC.zeros(UInt32, n)
    offDiagonalBuffer = JACC.array(offDiagonal)
    eigenIntervalBuffer = [JACC.zeros(Float32, 2 * n) for _ in 1:2]

    in = 0
    # Warm up
    i = 0
    while i < 2 && iterations != 1
        in = runKernels(diagonalBuffer, numEigenValuesIntervalBuffer, offDiagonalBuffer, eigenIntervalBuffer,
                        eigenIntervals, n, tolerance)
        i += 1
    end

    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    time = elapsed_ns() do
        for _ in 1:iterations
            in = runKernels(diagonalBuffer, numEigenValuesIntervalBuffer, offDiagonalBuffer, eigenIntervalBuffer,
                            eigenIntervals, n, tolerance)
        end
    end
    @printf("Average kernel execution time %g (us)\n", Float32(time * 1.0f-3) / iterations)

    # Verify results
    verificationEigenIntervals = [Vector{Float32}(undef, 2 * n) for _ in 1:2]

    lowerLimit, upperLimit = computeGerschgorinInterval(diagonal, offDiagonal, n)

    verificationIn = 0
    verificationEigenIntervals[1][1] = lowerLimit
    verificationEigenIntervals[1][2] = upperLimit
    for i in 3:(2 * n)
        verificationEigenIntervals[1][i] = upperLimit
    end
    fill!(verificationEigenIntervals[2], 0.0f0)

    while isComplete(verificationEigenIntervals[verificationIn + 1], n, tolerance)
        eigenValueCPUReference(diagonal, offDiagonal, UInt32(n),
                               verificationEigenIntervals[verificationIn + 1],
                               verificationEigenIntervals[2 - verificationIn], tolerance)
        verificationIn = 1 - verificationIn
    end

    # select the buffers for comparison
    if compare(eigenIntervals[in + 1], verificationEigenIntervals[verificationIn + 1], 2 * n)
        println("PASS\n")
    else
        println("FAIL\n")
    end
end

main(ARGS)
