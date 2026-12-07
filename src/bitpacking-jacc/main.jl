# bitpacking: nvcomp-style bit packing of int32 data (frame of reference +
# fixed bit width), 1000 times per size. Ported from bitpacking-cuda.
# Usage: julia --project=../jacc-common main.jl
#
# The min/max scan's block reductions in shared memory (scan kernel + one-block
# finalize kernel) become: each work item of the original grid reduces its
# strided elements in registers and folds them with native integer atomic
# min/max into 64 bins; one item reduces the bins, writes the minimum and bit
# width, and resets the bins. Integer min/max are exact, so the result equals
# the original's. The packing kernel's shared input buffer is read from global
# memory instead (one work item per output word, as in the original).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256
const BLOCK_WIDTH = 4096
const NBINS = 64

roundUpDiv(num, chunk) = (num ÷ chunk) + (num % chunk > 0)

@inline function scan_kernel(i, bmin, bmax, in, num::Int32, grid::Int32)
    b, t = divrem((i - 1) % Int32, Int32(BLOCK_SIZE))
    numBlocks = (num + Int32(BLOCK_SIZE - 1)) ÷ Int32(BLOCK_SIZE)
    lmin = typemax(Int32)
    lmax = typemin(Int32)
    block = b
    while block < numBlocks
        idx = block * Int32(BLOCK_SIZE) + t
        if idx < num
            @inbounds v = in[idx + 1]
            lmin = min(lmin, v)
            lmax = max(lmax, v)
        end
        block += grid
    end
    if lmin <= lmax  # this thread saw at least one element
        bin = (i - 1) % NBINS + 1
        JACC.@atomic :monotonic bmin[bin] min lmin
        JACC.@atomic :monotonic bmax[bin] max lmax
    end
    return nothing
end

@inline function finalize_kernel(i, bmin, bmax, numBitsPtr, outMinValPtr)
    m = typemax(Int32)
    M = typemin(Int32)
    Base.Cartesian.@nexprs 64 k -> begin
        @inbounds m = min(m, bmin[k])
        @inbounds M = max(M, bmax[k])
    end
    Base.Cartesian.@nexprs 64 k -> begin  # reset for the next call
        @inbounds bmin[k] = typemax(Int32)
        @inbounds bmax[k] = typemin(Int32)
    end
    @inbounds outMinValPtr[1] = m
    range = (M % UInt32) - (m % UInt32)
    @inbounds numBitsPtr[1] = (32 - leading_zeros(range)) % UInt8
    return nothing
end

# One work item per output word: OR in the bits of every input that overlaps it.
@inline function pack_kernel(i, numBitsPtr, valueOffsetPtr, out, in, num::UInt32)
    outputIdx = (i - 1) % UInt32
    @inbounds numBits = UInt32(numBitsPtr[1])
    @inbounds valueOffset = valueOffsetPtr[1]
    bitStart = outputIdx * UInt32(32)
    bitEnd = bitStart + UInt32(32)
    startIdx = min(bitStart ÷ numBits, num)
    startIdx < num || return nothing
    endIdx = min(roundUpDiv(bitEnd, numBits), num)
    val = UInt32(0)
    for idx in startIdx:endIdx - UInt32(1)
        @inbounds bits = (in[idx + 1] - valueOffset) % UInt32
        offset = (idx * numBits) % Int32 - bitStart % Int32
        bits = offset > 0 ? bits << offset : bits >> -offset
        val |= bits
    end
    @inbounds out[i] = val
    return nothing
end

function compress!(output, input, n, bmin, bmax, minValueDevice, numBitsDevice; iters = 1000, verbose = true)
    grid = min(BLOCK_WIDTH, roundUpDiv(n, BLOCK_SIZE))
    nwords = min(length(output), roundUpDiv(n, BLOCK_SIZE) * BLOCK_SIZE)
    JACC.synchronize()
    start = time_ns()
    for _ in 1:iters
        JACC.parallel_for(range = grid * BLOCK_SIZE, f = scan_kernel,
                          args = (bmin, bmax, input, Int32(n), Int32(grid)),
                          sync = false, threads = BLOCK_SIZE, shmem_size = 0)
        JACC.parallel_for(range = 1, f = finalize_kernel, args = (bmin, bmax, numBitsDevice, minValueDevice),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = nwords, f = pack_kernel,
                          args = (numBitsDevice, minValueDevice, output, input, UInt32(n)),
                          sync = false, threads = BLOCK_SIZE, shmem_size = 0)
    end
    JACC.synchronize()
    t = time_ns() - start
    line = @sprintf("Total kernel execution time (1000 iterations) = %f (s)\n", Float32(t * 1.0f-9))
    verbose && print(line)  # formatted in the warm-up too, so its compilation is not timed
end

function runBitPackingOnGPU(inputHost, outputHost, numBitsMax, n; iters = 1000, verbose = true)
    input = JACC.zeros(Int32, n)
    copyto!(input, 1, inputHost, 1, n)
    packedSize = (((numBitsMax * n) ÷ 64) + 1) * 8
    @assert packedSize * 8 < 2^32 "bit offsets are computed in 32 bits"
    output = JACC.zeros(UInt32, packedSize ÷ 4)  # cudaMalloc + cudaMemset
    minValueDevice = JACC.zeros(Int32, 1)
    numBitsDevice = JACC.zeros(UInt8, 1)
    bmin = JACC.array(fill(typemax(Int32), NBINS))
    bmax = JACC.array(fill(typemin(Int32), NBINS))

    compress!(output, input, n, bmin, bmax, minValueDevice, numBitsDevice; iters, verbose)

    minVal = Array(minValueDevice)[1]
    numBits = Int(Array(numBitsDevice)[1])
    nbytes = min(packedSize, n * 4)
    copyto!(outputHost, 1, output, 1, nbytes ÷ 4)
    for a in (input, output, minValueDevice, numBitsDevice, bmin, bmax)
        finalize(a)
    end
    return numBits, minVal
end

function unpackBytes(data::AbstractVector{UInt8}, numBits::UInt8, minValue::Int32, i::Int)
    numBits == 0 && return minValue
    mask = numBits < 32 ? ((UInt64(1) << numBits) - 1) % UInt32 : typemax(UInt32)
    start_byte = (i * numBits) ÷ 8
    end_byte = ((i + 1) * numBits - 1) ÷ 8
    @assert end_byte - start_byte <= 9
    bitOffset = (i * numBits) % 8
    baseValue = UInt32(0)
    for k in 0:end_byte - start_byte
        s = UInt32(data[start_byte + k + 1])
        shifted = k > 0 ? s << ((k * 8) - bitOffset) : s >> bitOffset
        baseValue |= mask & shifted
    end
    return (baseValue + (minValue % UInt32)) % Int32
end

function main()
    offset = Int32(87231)
    numBits = 13
    sizes = [2, 123, 3411, 83621, 872163, 100000001]

    source = Vector{Int32}(undef, sizes[end])
    g = CRand(0)
    for k in eachindex(source)
        source[k] = abs(crand(g)) % typemax(Int32)
    end

    inputHost = Vector{Int32}(undef, sizes[end])
    outputHost = Vector{UInt32}(undef, sizes[end])
    outputBytes = reinterpret(UInt8, outputHost)

    # JIT warm-up, untimed and silent
    for k in 1:1000
        inputHost[k] = (source[k] & Int32((1 << numBits) - 1)) + offset
    end
    runBitPackingOnGPU(inputHost, outputHost, numBits, 1000; iters = 1, verbose = false)

    for n in sizes
        for k in 1:n
            inputHost[k] = (source[k] & Int32((1 << numBits) - 1)) + offset
        end

        @printf("Size = %10d\n", n)
        start = time_ns()
        numBitsAct, minValue = runBitPackingOnGPU(inputHost, outputHost, numBits, n)
        t = time_ns() - start
        @printf("Device offload time = %f (s)\n", Float32(t * 1.0f-9))

        @assert numBitsAct <= numBits

        # verify: the original unpacks all n values and checks a sample
        ok = true
        numSamples = floor(Int, sqrt(n)) + 1
        for k in 1:numSamples
            idx = Int(reinterpret(UInt32, source[k]) % UInt64(n))
            if unpackBytes(outputBytes, UInt8(numBitsAct), minValue, idx) != inputHost[idx + 1]
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

main()
