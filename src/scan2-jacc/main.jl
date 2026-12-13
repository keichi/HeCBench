# scan2: exclusive prefix sum of a large float array with block-wise scans, a scan of
# the block sums and block additions (AMD SDK ScanLargeArrays). Ported from scan2-omp
# (checked against scan2-cuda). Usage: main.jl <repeat> <input length> <block size>
# The shared-memory block scan (one blockSize-element block per CUDA block, Hillis-Steele
# with two elements per thread) becomes 2 launches without shared memory: each work item
# sums one 32-byte chunk, then a second launch adds the earlier chunks' sums of its block,
# scans its chunk serially and the block's last chunk writes the block sum. The single-block
# prefixSum (tempLength <= blockSize elements) runs serially in one work item. Float
# additions are associated differently from CUDA's tree within a block.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GROUP_SIZE = 256

logf(x::Float32) = ccall((:logf, "libm.so.6"), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), x, y)

@inline function chunk_sum_kernel(i, csum, input, c::Int32)
    base = ((i - 1) % Int32) * c
    s = 0.0f0
    @inbounds for k in Int32(1):c
        s += input[base + k]
    end
    @inbounds csum[i] = s
    return nothing
end

@inline function chunk_scan_kernel(i, output, input, csum, sumBuffer, c::Int32, cpb::Int32)
    ci = (i - 1) % Int32
    first = ci - ci % cpb  # first chunk of this block
    s = 0.0f0
    @inbounds for k in first:(ci - Int32(1))
        s += csum[k + Int32(1)]
    end
    base = ci * c
    @inbounds for k in Int32(1):c
        output[base + k] = s
        s += input[base + k]
    end
    # store the block sum
    ci - first == cpb - Int32(1) && @inbounds(sumBuffer[ci ÷ cpb + Int32(1)] = s)
    return nothing
end

@inline function prefix_sum_kernel(i, output, input, len::Int32)
    s = 0.0f0
    @inbounds for k in Int32(1):len
        output[k] = s
        s += input[k]
    end
    return nothing
end

@inline function block_addition_kernel(i, input, output, blockSize::Int32)
    gid = (i - 1) % Int32
    @inbounds output[gid + Int32(1)] += input[gid ÷ blockSize + Int32(1)]
    return nothing
end

function bScan(blockSize, len, inputBuffer, outputBuffer, blockSumBuffer, csum)
    c = min(8, blockSize)
    nchunks = len ÷ c
    JACC.parallel_for(range = nchunks, f = chunk_sum_kernel, args = (csum, inputBuffer, Int32(c)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = nchunks, f = chunk_scan_kernel,
                      args = (outputBuffer, inputBuffer, csum, blockSumBuffer, Int32(c), Int32(blockSize ÷ c)),
                      sync = false, shmem_size = 0)
end

pScan(blockSize, len, inputBuffer, outputBuffer) =
    JACC.parallel_for(range = 1, f = prefix_sum_kernel, args = (outputBuffer, inputBuffer, Int32(len)),
                      sync = false, shmem_size = 0)

bAddition(blockSize, len, inputBuffer, outputBuffer) =
    JACC.parallel_for(range = len, f = block_addition_kernel, args = (inputBuffer, outputBuffer, Int32(blockSize)),
                      sync = false, shmem_size = 0)

# (int)(length / std::pow((float)blockSize, (float)i))
levlen(len, blockSize, i) = unsafe_trunc(Int32, Float32(len) / powf(Float32(blockSize), Float32(i)))

function scan_all(blockSize, len, pass, tempLength, inputBuffer, outputBuffers, blockSumBuffers, tempBuffer, csum)
    # Do block-wise sum
    bScan(blockSize, len, inputBuffer, outputBuffers[1], blockSumBuffers[1], csum)
    for i in 1:pass-1
        bScan(blockSize, levlen(len, blockSize, i), blockSumBuffers[i], outputBuffers[i + 1], blockSumBuffers[i + 1], csum)
    end
    # Do scan to tempBuffer
    pScan(blockSize, tempLength, blockSumBuffers[pass], tempBuffer)
    # Do block-addition on outputBuffers
    bAddition(blockSize, levlen(len, blockSize, pass - 1), tempBuffer, outputBuffers[pass])
    for i in pass-1:-1:1
        bAddition(blockSize, levlen(len, blockSize, i - 1), outputBuffers[i + 1], outputBuffers[i])
    end
end

function scanLargeArraysCPUReference(output, input, length)
    output[1] = 0.0f0
    for i in 2:length
        output[i] = input[i - 1] + output[i - 1]
    end
end

function isPowerOf2(val)
    _val = Int64(val)
    return (_val & (-_val)) - _val == 0 && _val != 0
end

function roundToPowerOf2(val::Int32)
    val -= Int32(1)
    for i in 0:sizeof(Int32)-1  # shifts 1, 2, 4, 8 as the original
        val |= val >> (1 << i)
    end
    return val + Int32(1)
end

function fillRandom!(a, width, height, rangeMin::Float32, rangeMax::Float32, seed = 123)
    g = CRand(seed)
    range = Float64(rangeMax - rangeMin) + 1.0
    for i in 0:height-1, j in 0:width-1
        a[i * width + j + 1] = rangeMin + Float32(range * crand(g) / (2147483647 + 1.0))
    end
end

function compare(refData, data, length, epsilon::Float32)
    error = 0.0f0
    ref = 0.0f0
    for i in 2:length
        diff = refData[i] - data[i]
        error += diff * diff
        ref += refData[i] * refData[i]
    end
    normRef = sqrt(ref)
    abs(ref) < epsilon && return false
    normError = sqrt(error)
    error = normError / normRef
    return error < epsilon
end

function main(args)
    if length(args) != 3
        println("Usage: ", PROGRAM_FILE, " <repeat> <input length> <block size>")
        return 1
    end
    iterations = parse(Int32, args[1])
    len = parse(Int32, args[2])
    blockSize = parse(Int32, args[3])

    if iterations < 1
        println("Error, iterations cannot be 0 or negative. Exiting..")
        return -1
    end
    isPowerOf2(len) || (len = roundToPowerOf2(len))
    if (len ÷ blockSize > GROUP_SIZE) && ((len & (len - Int32(1))) != 0)
        println("Invalid length: ", len)
        return -1
    end

    input = Vector{Float32}(undef, len)
    output = Vector{Float32}(undef, len)
    fillRandom!(input, len, 1, 0.0f0, 255.0f0)

    blockSize = blockSize < len ÷ 2 ? blockSize : len ÷ Int32(2)

    # Calculate number of passes required
    t = logf(Float32(len)) / logf(Float32(blockSize))
    pass = unsafe_trunc(UInt32, t)
    abs(t - Float32(pass)) < 1e-7 && (pass -= UInt32(1))
    pass = Int(pass)

    lenp(i) = levlen(len, blockSize, i)

    inputBuffer = JACC.array(input)
    outputBuffers = [JACC.array(Float32, lenp(i)) for i in 0:pass-1]
    blockSumBuffers = [JACC.array(Float32, lenp(i + 1)) for i in 0:pass-1]
    tempLength = lenp(pass)
    tempBuffer = JACC.array(Float32, tempLength)
    csum = JACC.array(Float32, len ÷ min(8, blockSize))  # chunk sums, reused by every level

    bufs = (inputBuffer, outputBuffers, blockSumBuffers, tempBuffer, csum)
    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    scan_all(blockSize, len, pass, tempLength, bufs...)  # JIT warm-up (each iteration recomputes everything from the input)
    time = elapsed_ns() do
        for n in 1:iterations
            scan_all(blockSize, len, pass, tempLength, bufs...)
        end
    end
    @printf("Average execution time of scan kernels: %g (us)\n", Float32(time) * 1.0f-3 / Float32(iterations))

    copyto!(output, 1, outputBuffers[1], 1, len)

    # verification
    verificationOutput = zeros(Float32, len)
    scanLargeArraysCPUReference(verificationOutput, input, len)
    if compare(output, verificationOutput, len, 0.001f0)
        println("PASS")
    else
        println("FAIL")
    end
    return 0
end

exit(main(ARGS))
