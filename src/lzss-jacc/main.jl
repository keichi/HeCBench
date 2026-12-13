import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# LZSS (GPULZ) compression/decompression of uint32 symbols, from lzss-cuda.
# compressKernelI (one 128-thread block per 2048-byte data block, shared memory,
# thread 0 encodes serially, Blelloch scan in shared memory) is split into:
#   match_kernel:  one item per symbol, longest match in the 32-symbol window (global reads)
#   encode_kernel: one item per data block, the serial encode loop of thread 0 with the
#                  block's exclusive scan of the encoded sizes folded into it (integer sums,
#                  same result as the Blelloch scan)
#   write_kernel:  one item per symbol, encoding phase one
# cub::DeviceScan::ExclusiveSum -> accumulate!(+) into a shifted view (offset[1] stays 0).

const BLOCK_SIZE = 2048   # bytes per data block
const THREAD_SIZE = 128
const WINDOW_SIZE = 32
const T = UInt32
const BS = Int32(BLOCK_SIZE ÷ sizeof(T))  # symbols per data block

@inline function match_kernel(i, input, lengths, offsets, nblk)
  @inbounds begin
    g = Int32(i - 1)
    blk = g ÷ BS
    bufferStart = g - blk * BS
    base = blk * BS + 1
    bufferPointer = bufferStart
    windowPointer = bufferStart - Int32(WINDOW_SIZE) < 0 ? Int32(0) : bufferStart - Int32(WINDOW_SIZE)
    # Int32 locals: len and offset never exceed WINDOW_SIZE, so uint8 never wraps
    maxLen = Int32(0); maxOffset = Int32(0); len = Int32(0); offset = Int32(0)
    while windowPointer < bufferStart && bufferPointer < BS
        if input[base+bufferPointer] == input[base+windowPointer]
            if offset == Int32(0)
                offset = bufferPointer - windowPointer
            end
            len += Int32(1)
            bufferPointer += Int32(1)
        else
            if len > maxLen
                maxLen = len; maxOffset = offset
            end
            len = Int32(0); offset = Int32(0)
            bufferPointer = bufferStart
        end
        windowPointer += Int32(1)
    end
    if len > maxLen
        maxLen = len; maxOffset = offset
    end
    j = bufferStart * nblk + blk + Int32(1)
    lengths[j] = maxLen % UInt8
    offsets[j] = maxOffset % UInt8
    return nothing
  end
end

# prefix[e] = exclusive prefix of the encoded sizes (0 for symbols covered by a match)
@inline function encode_kernel(b, lengths, prefix, flagArrSize, dataSize, tmpFlagArr, minEncodeLength, nblk)
  @inbounds begin
    b = Int32(b)
    flagPosition = 0x01
    byteFlag = 0x00
    flagCount = Int32(0)
    total = UInt32(0)
    encodeIndex = Int32(0)
    while encodeIndex < BS
        l = lengths[encodeIndex*nblk+b]
        if l < minEncodeLength
            prefix[encodeIndex*nblk+b] = total
            total += UInt32(sizeof(T))
            encodeIndex += Int32(1)
        else
            prefix[encodeIndex*nblk+b] = total
            total += UInt32(2)
            for k in Int32(1):Int32(l)-Int32(1)
                prefix[(encodeIndex+k)*nblk+b] = total
            end
            encodeIndex += Int32(l)
            byteFlag |= flagPosition
        end
        if flagPosition == 0x80
            tmpFlagArr[(b-1)*(BS÷8)+flagCount+1] = byteFlag
            flagCount += Int32(1)
            flagPosition = 0x01
            byteFlag = 0x00
            continue
        end
        flagPosition <<= 1
    end
    if flagPosition != 0x01
        tmpFlagArr[(b-1)*(BS÷8)+flagCount+1] = byteFlag
        flagCount += Int32(1)
    end
    dataSize[b] = total
    flagArrSize[b] = UInt32(flagCount)
    return nothing
  end
end

@inline function write_kernel(i, input, lengths, offsets, prefix, dataSize, tmpData, minEncodeLength, nblk)
  @inbounds begin
    g = Int32(i - 1)
    blk = g ÷ BS
    tid = g - blk * BS
    j = tid * nblk + blk + Int32(1)
    p = prefix[j]
    pnext = tid == BS - Int32(1) ? dataSize[blk+1] : prefix[j+nblk]
    if pnext != p
        out = blk * BS * Int32(sizeof(T)) + Int32(p) + Int32(1)
        if lengths[j] < minEncodeLength
            v = input[i]
            for k in Int32(0):Int32(sizeof(T))-Int32(1)
                tmpData[out+k] = (v >> (8 * k)) % UInt8
            end
        else
            tmpData[out] = lengths[j]
            tmpData[out+1] = offsets[j]
        end
    end
    return nothing
  end
end

# compressKernelIII: one item per (data block, thread) with the original's strided loops
@inline function compact_kernel(i, flagOff, dataOff, tmpFlagArr, tmpData, flagArr, data)
  @inbounds begin
    g = Int32(i - 1)
    blk = g ÷ Int32(THREAD_SIZE)
    t0 = g - blk * Int32(THREAD_SIZE)
    fo = flagOff[blk+1]
    fs = Int32(flagOff[blk+2] - fo)
    tid = t0
    while tid < fs
        flagArr[fo+tid+1] = tmpFlagArr[(BS÷Int32(8))*blk+tid+1]
        tid += Int32(THREAD_SIZE)
    end
    co = dataOff[blk+1]
    cs = Int32(dataOff[blk+2] - co)
    nb = Int32(BS * sizeof(T))
    tid = t0
    while tid < cs
        data[co+tid+1] = tmpData[nb*blk+tid+1]
        tid += Int32(THREAD_SIZE)
    end
    return nothing
  end
end

@inline function decompress_kernel(t, output, numOfBlocks, flagOff, dataOff, flagArr, data)
  @inbounds begin
    tid = Int32(t - 1)
    tid < numOfBlocks || return nothing
    flagArrOffset = flagOff[tid+1]
    flagArrSize = Int32(flagOff[tid+2] - flagArrOffset)
    cOff = dataOff[tid+1]
    obase = tid * BS + Int32(1)
    dataPointsIndex = Int32(0)
    cIdx = UInt32(0)
    for f in Int32(0):flagArrSize-Int32(1)
        byteFlag = flagArr[flagArrOffset+f+1]
        for bitCount in 0:7
            if (byteFlag >> bitCount) & 0x01 == 0x01
                len = Int32(data[cOff+cIdx+1])
                off = Int32(data[cOff+cIdx+2])
                cIdx += UInt32(2)
                start = dataPointsIndex
                for k in Int32(0):len-Int32(1)
                    output[obase+dataPointsIndex] = output[obase+start-off+k]
                    dataPointsIndex += Int32(1)
                end
            else
                v = UInt32(0)
                for k in 0:sizeof(T)-1
                    v |= UInt32(data[cOff+cIdx+k+1]) << (8 * k)
                end
                output[obase+dataPointsIndex] = v
                cIdx += UInt32(sizeof(T))
                dataPointsIndex += Int32(1)
            end
            dataPointsIndex >= BS && return nothing
        end
    end
    return nothing
  end
end

function main(args)
    inputFileName = ""
    repeat = 1
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-i"
            inputFileName = args[k+1]; k += 2
        elseif a == "-n"
            repeat = parse(Int, args[k+1]); k += 2
        elseif a == "-h"
            println(" Usage for compression and decompression: ./main -i {inputfile} -n {repeat}")
            return 0
        else
            k += 1
        end
    end
    if !isfile(inputFileName)
        println(stderr, "fail to open ", inputFileName)
        exit(1)
    end

    fileSize = UInt32(filesize(inputFileName))
    paddingSize = fileSize % BLOCK_SIZE == 0 ? UInt32(0) : UInt32(BLOCK_SIZE - fileSize % BLOCK_SIZE)
    datatypeSize = Int((fileSize + paddingSize) ÷ sizeof(T))
    numOfBlocks = Int32(datatypeSize * sizeof(T) ÷ BLOCK_SIZE)
    nsym = Int(fileSize ÷ sizeof(T))

    bytes = read(inputFileName)
    hostArray = zeros(T, datatypeSize)   # device array is memset to 0, then fileSize bytes copied
    copyto!(reinterpret(UInt8, hostArray), 1, bytes, 1, length(bytes))
    hostOutput = zeros(T, datatypeSize)

    deviceArray = JACC.array(hostArray)
    deviceOutput = JACC.zeros(T, datatypeSize)
    nb1 = numOfBlocks + 1
    flagArrSizeGlobal = JACC.zeros(UInt32, nb1)
    flagArrOffsetGlobal = JACC.zeros(UInt32, nb1)
    compressedDataSizeGlobal = JACC.zeros(UInt32, nb1)
    compressedDataOffsetGlobal = JACC.zeros(UInt32, nb1)
    tmpFlagArrGlobal = JACC.zeros(UInt8, datatypeSize ÷ 8)
    tmpCompressedDataGlobal = JACC.zeros(UInt8, sizeof(T) * datatypeSize)
    flagArrGlobal = JACC.array(UInt8, datatypeSize ÷ 8)
    compressedDataGlobal = JACC.array(UInt8, sizeof(T) * datatypeSize)
    lengths = JACC.array(UInt8, datatypeSize)
    offsets = JACC.array(UInt8, datatypeSize)
    prefix = JACC.array(UInt32, datatypeSize)

    minEncodeLength = sizeof(T) == 1 ? 0x02 : 0x01

    compress = () -> begin
        JACC.parallel_for(range = Int32(datatypeSize), f = match_kernel, args = (deviceArray, lengths, offsets, numOfBlocks), threads = THREAD_SIZE,
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = numOfBlocks, f = encode_kernel,
                          args = (lengths, prefix, flagArrSizeGlobal, compressedDataSizeGlobal, tmpFlagArrGlobal, minEncodeLength, numOfBlocks),
                          sync = false, threads = THREAD_SIZE, shmem_size = 0)
        JACC.parallel_for(range = Int32(datatypeSize), f = write_kernel,
                          args = (deviceArray, lengths, offsets, prefix, compressedDataSizeGlobal, tmpCompressedDataGlobal, minEncodeLength, numOfBlocks),
                          sync = false, shmem_size = 0)
        accumulate!(+, view(flagArrOffsetGlobal, 2:nb1), view(flagArrSizeGlobal, 1:numOfBlocks))
        accumulate!(+, view(compressedDataOffsetGlobal, 2:nb1), view(compressedDataSizeGlobal, 1:numOfBlocks))
        JACC.parallel_for(range = Int(numOfBlocks) * THREAD_SIZE, f = compact_kernel,
                          args = (flagArrOffsetGlobal, compressedDataOffsetGlobal, tmpFlagArrGlobal, tmpCompressedDataGlobal,
                                  flagArrGlobal, compressedDataGlobal),
                          sync = false, threads = THREAD_SIZE, shmem_size = 0)
        JACC.synchronize()
    end
    decompress = () -> begin
        JACC.parallel_for(range = numOfBlocks, f = decompress_kernel,
                          args = (deviceOutput, numOfBlocks, flagArrOffsetGlobal, compressedDataOffsetGlobal, flagArrGlobal, compressedDataGlobal),
                          sync = false, threads = 32, shmem_size = 0)
        JACC.synchronize()
    end

    # JIT warm-up (untimed); both stages are idempotent
    compress(); decompress()

    JACC.synchronize()
    t0 = time_ns()
    for i in 1:repeat
        compress()
    end
    compTime = Float32((time_ns() - t0) * 1e-6)

    t0 = time_ns()
    for i in 1:repeat
        decompress()
    end
    decompTime = Float32((time_ns() - t0) * 1e-6)

    flagOffH = Array(flagArrOffsetGlobal)
    dataOffH = Array(compressedDataOffsetGlobal)
    copyto!(hostOutput, deviceOutput)

    for v in 1:nsym
        if hostArray[v] != hostOutput[v]
            @printf("verification failed!!! Index %d is wrong\n", v - 1)
            println("hostArray: ", hostArray[v], ", hostOutput: ", hostOutput[v])
            break
        end
    end

    originalSize = Float32(fileSize)
    compressedSize = Float32(sizeof(UInt32) * nb1 * 2 + flagOffH[nb1] + dataOffH[nb1])
    @printf("compression ratio: %g\n", originalSize / compressedSize)
    compTp = Float32(fileSize) / 1024 / 1024 / (compTime / repeat)
    decompTp = Float32(fileSize) / 1024 / 1024 / (decompTime / repeat)
    @printf("compression e2e throughput: %g GB/s\n", compTp)
    @printf("decompression e2e throughput: %g GB/s\n", decompTp)
    return 0
end

main(ARGS)
