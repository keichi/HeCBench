# base64e: base64 encoding, timed as host->device copy + kernel + device->host
# copy, once split into 4 stream chunks ("4-Queue") and once whole ("1-Queue"),
# to measure copy/compute overlap. Ported from base64e-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl
#
# Not expressible in JACC: pinned host memory (cudaMallocHost) and asynchronous
# copies on streams (cudaMemcpyAsync), which the 4-Queue sequence overlaps with
# the kernels. Here every copy is a synchronous copyto! from pageable memory and
# the 4 chunks run one after another on the default stream, so nothing
# overlaps and the overlap percentage does not measure what the original does.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const EXPECTED_OVERLAP = 30.0f0
const PASS_FACTOR = 0.60f0
const RETRIES_ON_FAILURE = 1
const BASE_ARRAY_LENGTH = 33554432
const nStreams = 4

# "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[c + 1]
@inline b64char(c::UInt32) =
    (c < 0x0000001a ? c + 0x00000041 : c < 0x00000034 ? c + 0x00000047 :
     c < 0x0000003e ? c - 0x00000004 : c == 0x0000003e ? 0x0000002b : 0x0000002f)
const BASE64CHARS = codeunits("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")

function base64_enc(i, input, output, padCount::Int32, numBlock::Int64, offset::Int64)
    id = (i - 1) + offset
    id >= numBlock && return nothing
    last = (padCount != 0) & (id == numBlock - 1)
    @inbounds begin
        si = UInt32(input[3id+1])
        si1 = UInt32(input[3id+2])
        si2 = UInt32(input[3id+3])
    end
    eq = 0x0000003d  # '='
    x = b64char(si ÷ 0x00000004)
    y = (last && padCount == 1) ? b64char((si * 0x00000010) % 0x00000040) :
        b64char((si * 0x00000010) % 0x00000040 + si1 ÷ 0x00000010)
    z = last ? (padCount == 1 ? eq : b64char((si1 * 0x00000004) % 0x00000040)) :
        b64char((si1 * 0x00000004) % 0x00000040 + si2 ÷ 0x00000040)
    w = last ? eq : b64char(si2 % 0x00000040)
    @inbounds output[id+1] = x | (y << 8) | (z << 16) | (w << 24)
    return nothing
end

function fill_input!(input, g, numElements)
    for i in 1:numElements
        input[i] = (crand(g) % 256) % UInt8
    end
end

function num_blocks(numElements)
    padCount = numElements % 3
    return padCount, (padCount > 0 ? numElements ÷ 3 + 1 : numElements ÷ 3)
end

mutable struct State
    input::Vector{UInt8}
    output::Vector{UInt8}
    g::CRand
    szLocalWorkSize::Int
    szGlobalWorkSize::Int
end

function OneQueueSequence(s::State, d_input, d_output, d_output8, iCycles, numElements)
    fill_input!(s.input, s.g, numElements)
    padCount, numBlock = num_blocks(numElements)
    s.szLocalWorkSize = min(s.szLocalWorkSize, numBlock)
    s.szGlobalWorkSize = (numBlock + s.szLocalWorkSize - 1) ÷ s.szLocalWorkSize
    dAvgTime = floatmax(Float64)
    @printf("Run the sequence %d times\n", iCycles)
    for _ in 1:iCycles
        start = time_ns()
        copyto!(d_input, 1, s.input, 1, numBlock * 3)
        JACC.parallel_for(range = numBlock, f = base64_enc,
                          args = (d_input, d_output, Int32(padCount), Int64(numBlock), Int64(0)),
                          sync = false, threads = s.szLocalWorkSize, shmem_size = 0)
        copyto!(s.output, 1, d_output8, 1, numBlock * 4)
        dAvgTime = min(dAvgTime, (time_ns() - start) * 1e-9)
    end
    return dAvgTime
end

function MultiQueueSequence(s::State, d_input, d_output, d_output8, iCycles, numElements)
    padCount, numBlock = num_blocks(numElements)
    dAvgTime = floatmax(Float64)
    fill_input!(s.input, s.g, numElements)
    streamSize = (numBlock + nStreams - 1) ÷ nStreams
    s.szLocalWorkSize = min(s.szLocalWorkSize, streamSize)
    s.szGlobalWorkSize = (streamSize + s.szLocalWorkSize - 1) ÷ s.szLocalWorkSize
    streamBytes = streamSize * 3
    streamBytes2 = streamSize * 4

    @printf("Number of blocks = %d\n", numBlock)
    @printf("Global Size = %d\n\n", s.szGlobalWorkSize)
    @printf("Workgroup Size = %d\n\n", s.szLocalWorkSize)
    @printf("There are %d streams\n", nStreams)
    @printf("Input stream size = %d  (%d bytes)\n", streamSize, streamBytes)
    @printf("Outputput stream size = %d  (%d bytes)\n", streamSize, streamBytes2)
    @printf("Run the sequence %d times\n", iCycles)
    for _ in 1:iCycles
        start = time_ns()
        for i in 0:nStreams-1
            input_offset = i * streamBytes
            output_offset = i * streamBytes2
            # cudaMemcpyAsync on stream i -> synchronous copies (not expressible)
            copyto!(d_input, input_offset + 1, s.input, input_offset + 1, streamBytes)
            JACC.parallel_for(range = streamSize, f = base64_enc,
                              args = (d_input, d_output, Int32(padCount), Int64(numBlock),
                                      Int64(i * streamSize)),
                              sync = false, threads = s.szLocalWorkSize, shmem_size = 0)
            copyto!(s.output, output_offset + 1, d_output8, output_offset + 1, streamBytes2)
        end
        JACC.synchronize()
        dAvgTime = min(dAvgTime, (time_ns() - start) * 1e-9)
    end
    return dAvgTime
end

# "expected_output" host processing; returns (status, encSize)
function reference(data, dataLength, result, resultSize)
    resultIndex = 0
    padCount = dataLength % 3
    x = 0
    while x < dataLength
        n = UInt32(data[x+1]) << 16
        if x + 1 < dataLength
            n += UInt32(data[x+2]) << 8
        end
        if x + 2 < dataLength
            n += UInt32(data[x+3])
        end
        n0 = (n >> 18) & 0x3f
        n1 = (n >> 12) & 0x3f
        n2 = (n >> 6) & 0x3f
        n3 = n & 0x3f
        resultIndex >= resultSize && return 1, 0
        result[resultIndex+1] = BASE64CHARS[n0+1]; resultIndex += 1
        resultIndex >= resultSize && return 1, 0
        result[resultIndex+1] = BASE64CHARS[n1+1]; resultIndex += 1
        if x + 1 < dataLength
            resultIndex >= resultSize && return 1, 0
            result[resultIndex+1] = BASE64CHARS[n2+1]; resultIndex += 1
        end
        if x + 2 < dataLength
            resultIndex >= resultSize && return 1, 0
            result[resultIndex+1] = BASE64CHARS[n3+1]; resultIndex += 1
        end
        x += 3
    end
    if padCount > 0
        while padCount < 3
            resultIndex >= resultSize && return 1, 0
            result[resultIndex+1] = UInt8('='); resultIndex += 1
            padCount += 1
        end
    end
    resultIndex >= resultSize && return 1, 0
    result[resultIndex+1] = 0x00
    return 0, resultIndex
end

function main()
    iWarmupCycles = 4
    uiWorkGroup = 256
    uiSize = BASE_ARRAY_LENGTH
    iTestCycles = 100
    bTestOverlap = true
    dAvgGPUTime = [0.0, 0.0]
    dHostTime = [0.0, 0.0]
    fMinPassCriteria = [0.0f0, 0.0f0]
    uiNumElements = uiSize

    n = uiSize
    n2 = uiSize > 1 ? uiSize * 2 + 1 : 5
    padCount, numBlock = num_blocks(n)
    streamSize = (numBlock + nStreams - 1) ÷ nStreams
    streamBytes = streamSize * 3
    bytes = streamBytes * nStreams
    bytes2 = n2

    @printf("Input array sizes (without padding) = %d input elements\n", n)
    @printf("Output array sizes = %d output elements\n", n2)
    fMinPassCriteria[1] = PASS_FACTOR * EXPECTED_OVERLAP

    # cudaMallocHost -> plain (pageable) host arrays; pinned memory is not expressible
    s = State(zeros(UInt8, bytes), zeros(UInt8, bytes2), CRand(1), uiWorkGroup, 0)
    d_input = JACC.array(UInt8, bytes)
    d_output = JACC.array(UInt32, cld(bytes2, 4))  # uchar4 stores
    d_output8 = reinterpret(UInt8, d_output)
    @printf("CreateBuffer (Input and Result GPU Device, size in byte: %d %d)...\n\n", bytes, bytes2)
    println(stderr, "base64e: no pinned memory or async copies in JACC; chunks run serially " *
                    "with synchronous copies, so the overlap is not measured")

    expected_output = zeros(UInt8, bytes2)

    @printf("Warmup with %d-Queue sequence, %d cycles...\n", nStreams, iWarmupCycles)
    MultiQueueSequence(s, d_input, d_output, d_output8, iWarmupCycles, uiNumElements)

    for iRun in 0:RETRIES_ON_FAILURE-1
        println("*******************************************")
        println("Run and time with multiple command-queues")
        println("*******************************************")
        dAvgGPUTime[1] = MultiQueueSequence(s, d_input, d_output, d_output8, iTestCycles, uiNumElements)

        start = time_ns()
        _, encSize = reference(s.input, n, expected_output, n2)
        dHostTime[1] = (time_ns() - start) * 1e-9

        print("  Device vs Host Result Comparison\t: ")
        status = view(expected_output, 1:encSize) != view(s.output, 1:encSize)
        println(status ? "FAIL" : "PASS")
        bPassFlag = !status

        println("*******************************************")
        println("Run and time with 1 command queue")
        println("*******************************************")
        dAvgGPUTime[2] = OneQueueSequence(s, d_input, d_output, d_output8, iTestCycles, uiNumElements)

        start = time_ns()
        _, encSize = reference(s.input, n, expected_output, n2)
        dHostTime[2] = (time_ns() - start) * 1e-9

        print("  Device vs Host Result Comparison\t: ")
        status = view(expected_output, 1:encSize) != view(s.output, 1:encSize)
        println(status ? "FAIL" : "PASS")
        bPassFlag &= !status

        println("\nResult Summary:")
        for i in 1:2
            @printf("  Min GPU Elapsed Time for %d-Queue execution = %.5f s\n",
                    i == 1 ? nStreams : 1, dAvgGPUTime[i])
            @printf("  Max GPU Kernel Throughput for %d-Queue execution = %.2f GB/s\n",
                    i == 1 ? nStreams : 1, numBlock * 7 / dAvgGPUTime[i] / 1e9)
            @printf("  Avg Host Elapsed Time\t\t\t= %.5f s\n\n", dHostTime[i])
        end

        dAvgOverlap = 100.0 * (1.0 - dAvgGPUTime[1] / dAvgGPUTime[2])
        if bTestOverlap
            bAvgOverlapOK = dAvgOverlap >= fMinPassCriteria[2]
            if iRun == RETRIES_ON_FAILURE || bAvgOverlapOK
                @printf("  Measured and (Acceptable) Avg Overlap\t= %.1f %% (%.1f %%)  -> Measured Overlap is %s\n\n",
                        dAvgOverlap, fMinPassCriteria[2], bAvgOverlapOK ? "Acceptable" : "NOT Acceptable")
                @printf("ComputeOverlap-Avg, Throughput = %.4f OverlapPercent, Time = %.5f s, Size = %d Elements, Workgroup = %d\n",
                        dAvgOverlap, dAvgGPUTime[1], uiNumElements, s.szLocalWorkSize)
                bPassFlag &= bAvgOverlapOK
                break
            end
        end
        @printf("  Measured and (Acceptable) Avg Overlap\t= %.1f %% (%.1f %%)  -> Retry %d more time(s)...\n\n",
                dAvgOverlap, fMinPassCriteria[2], RETRIES_ON_FAILURE - iRun)
    end
    println("Starting Cleanup...\n")
    return 0
end

exit(main())
