# hwt1d: 1D Haar wavelet decomposition, up to 9 levels per device pass.
# Ported from hwt1d-cuda. Usage: julia --project=../jacc-common main.jl <signal length> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const maxLevelsOnDevice = 9
const rsqrt_two = 0.7071f0

# The CUDA kernel decomposes each 2 * groupSize-element chunk through all
# levels of a pass inside one block, keeping the averages in shared memory
# with two __syncthreads per level. JACC has no block-shared memory, so each
# level is one launch over all chunks, with the averages in a global scratch
# array: at level l, item k combines averages 2k and 2k + 1 of level l - 1
# (the input signal at level 0), which is the same pairing the block does
# within its chunk. The last level writes the chunk averages straight to
# AverageSignal (as thread 0 does).
@inline function haar_level(i, src, avg, coefs, midOutPos::UInt32, scale::Float32)
    k = (i - 1) % UInt32
    @inbounds data0 = src[UInt32(2) * k + UInt32(1)] * scale
    @inbounds data1 = src[UInt32(2) * k + UInt32(2)] * scale
    @inbounds avg[k + UInt32(1)] = (data0 + data1) * rsqrt_two
    @inbounds coefs[midOutPos + k + UInt32(1)] = (data0 - data1) * rsqrt_two
    return nothing
end

function dwt_haar_1d!(inSignal, coefsSignal, AverageSignal, scratch, tLevels, signalLength, levelsDone)
    levels = min(tLevels, maxLevelsOnDevice)
    # Divide by the square root of the signal length for normalized decomposition
    scale = levelsDone == 0 ? 1.0f0 / sqrt(Float32(signalLength)) : 1.0f0
    src = inSignal
    for l in 0:(levels - 1)
        n = (signalLength >> 1) >> l
        dst = l == levels - 1 ? AverageSignal : scratch[l % 2 + 1]
        JACC.parallel_for(range = Int(n), f = haar_level,
                          args = (src, dst, coefsSignal, UInt32(n), scale),
                          sync = false, shmem_size = 0)
        src = dst
        scale = 1.0f0
    end
end

function get_levels(length)
    for i in 0:23
        length == UInt32(1) << i && return i
    end
    return nothing
end

# The original's host logic, including its full-length copies each pass.
function run_kernel!(inData, dOutData, hOutData, dPartialOutData, signalLength,
                     inDataBuf, partialOutDataBuf, outDataBuf, scratch)
    levels = get_levels(signalLength)
    actualLevels = levels
    temp = copy(inData)
    levelsDone = 0
    while levelsDone < actualLevels
        curLevels = min(levels, maxLevelsOnDevice)
        curSignalLength = levelsDone == 0 ? signalLength : UInt32(1) << levels
        totalLevels = levels

        copyto!(inDataBuf, inData)
        dwt_haar_1d!(inDataBuf, outDataBuf, partialOutDataBuf, scratch,
                     totalLevels, curSignalLength, levelsDone)
        copyto!(dOutData, outDataBuf)
        copyto!(dPartialOutData, partialOutDataBuf)

        if levels <= maxLevelsOnDevice
            dOutData[1] = dPartialOutData[1]
            m = 1 << curLevels
            copyto!(hOutData, 1, dOutData, 1, m)
            copyto!(dOutData, m + 1, hOutData, m + 1, signalLength - m)
            break
        else
            levels -= maxLevelsOnDevice
            copyto!(hOutData, 1, dOutData, 1, curSignalLength)
            copyto!(inData, 1, dPartialOutData, 1, 1 << levels)
            levelsDone += maxLevelsOnDevice
        end
    end
    copyto!(inData, temp)
    return nothing
end

function cal_approx_final_on_host(inData, hOutData, signalLength)
    tempOutData = copy(inData)
    for i in 1:signalLength
        tempOutData[i] = tempOutData[i] / sqrt(Float32(signalLength))
    end
    len = signalLength
    while len > 1
        for i in 0:(len ÷ 2 - 1)
            data0 = tempOutData[2i + 1]
            data1 = tempOutData[2i + 2]
            hOutData[i + 1] = (data0 + data1) / sqrt(2.0f0)
            hOutData[len ÷ 2 + i + 1] = (data0 - data1) / sqrt(2.0f0)
        end
        copyto!(tempOutData, hOutData)
        len >>= 1
    end
end

function main(args)
    if length(args) != 2
        println(stderr, "Usage: ", PROGRAM_FILE, " <signal length> <repeat>")
        exit(1)
    end
    signalLength = parse(UInt32, args[1])
    iterations = parse(Int, args[2])

    # signal length must be power of 2 (roundToPowerOf2 in the original)
    v = signalLength - UInt32(1)
    for i in 0:3
        v |= v >> (1 << i)
    end
    signalLength = v + UInt32(1)

    if get_levels(signalLength) === nothing
        println(stderr, "signalLength > 2 ^ 23 not supported")
        exit(1)
    end
    n = Int(signalLength)

    g = CRand(2)
    inData = Vector{Float32}(undef, n)
    for i in 1:n
        inData[i] = Float32(crand(g) % 10)
    end
    dOutData = zeros(Float32, n)
    dPartialOutData = zeros(Float32, n)
    hOutData = zeros(Float32, n)

    inDataBuf = JACC.zeros(Float32, n)
    partialOutDataBuf = JACC.zeros(Float32, n)
    outDataBuf = JACC.zeros(Float32, n)
    scratch = (JACC.zeros(Float32, n ÷ 2), JACC.zeros(Float32, n ÷ 2))

    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    # JIT warm-up: one untimed call (it leaves the inputs unchanged)
    run_kernel!(inData, hOutData, dOutData, dPartialOutData, signalLength,
                inDataBuf, partialOutDataBuf, outDataBuf, scratch)

    # main passes hOutData as runKernel's dOutData and dOutData as its hOutData
    t = elapsed_ns() do
        for _ in 1:iterations
            run_kernel!(inData, hOutData, dOutData, dPartialOutData, signalLength,
                        inDataBuf, partialOutDataBuf, outDataBuf, scratch)
        end
    end
    println("Average device offload time ", (t * 1.0f-9) / iterations, " (s)")

    cal_approx_final_on_host(inData, hOutData, n)
    ok = true
    for i in 1:n
        if abs(dOutData[i] - hOutData[i]) > 0.1f0
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
