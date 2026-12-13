# split: per-block radix sort (split by one bit at a time) of 512-key blocks.
# Ported from split-cuda. Usage: julia --project=../jacc-common main.jl <number of keys> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel sorts each block of 4*threads keys by bits
# [startbit, startbit+nbits) with nbits stable 1-bit splits (shared-memory warp
# scans). The result is a stable sort of the block by that bit field (a
# counting sort by digit). Without block cooperation this takes two launches
# over segments of SEG consecutive keys (one work item each):
#  1. count_kernel: the segment's digit histogram, 16 8-bit counters packed in
#     a UInt128 (a segment holds at most 16 keys of one digit);
#  2. scatter_kernel: from all histograms of its block, the digit totals and
#     the counts in earlier segments; then each key goes to
#     (keys of smaller digits) + (same digit in earlier segments) + (same
#     digit earlier in this segment): the stable position.
# A warp's 32 segments are one 512-key block, so the histogram loads of
# step 2 are uniform across the warp.
const SEG = Int32(16)
const EVEN = UInt128(0x00ff00ff00ff00ff00ff00ff00ff00ff)

@inline digit(key, nbits, startbit) =
    (key >> (startbit & 0x1f)) & ((UInt32(1) << (nbits & 0x1f)) - UInt32(1))

@inline function count_kernel(i, keysIn, hist, nbits::UInt32, startbit::UInt32)
    base = (i - 1) % Int32 * SEG
    c = UInt128(0)
    for k in Int32(1):SEG
        @inbounds d = digit(keysIn[base + k], nbits, startbit)
        c += UInt128(1) << ((d * 0x8) & 0x7f)
    end
    @inbounds hist[i] = c
    return nothing
end

# 16-bit field of digit d from the even/odd digit halves.
@inline field16(e, o, d) =
    (ifelse(iseven(d), e, o) >> (((d >> 0x1) * 0x10) & 0x7f)) % UInt32 & 0xffff

@inline function scatter_kernel(i, keysIn, keysOut, hist, nbits::UInt32,
                                startbit::UInt32, segs::Int32)
    s = (i - 1) % Int32
    blk, myseg = divrem(s, segs)
    totE = totO = preE = preO = UInt128(0)
    for j in Int32(0):(segs - Int32(1))
        @inbounds h = hist[blk * segs + j + Int32(1)]
        e = h & EVEN
        o = (h >> 8) & EVEN
        totE += e
        totO += o
        if j < myseg
            preE += e
            preO += o
        end
    end
    # exclusive scan of the digit totals, in 16-bit fields
    stE = stO = UInt128(0)
    run = UInt32(0)
    for d in UInt32(0):UInt32(15)
        f = UInt128(run) << (((d >> 0x1) * 0x10) & 0x7f)
        if iseven(d)
            stE |= f
        else
            stO |= f
        end
        run += field16(totE, totO, d)
    end
    loc = UInt128(0)
    base = s * SEG
    blkbase = blk * segs * SEG
    for k in Int32(1):SEG
        @inbounds key = keysIn[base + k]
        d = digit(key, nbits, startbit)
        sh = (d * 0x8) & 0x7f
        pos = blkbase + Int32(field16(stE, stO, d) + field16(preE, preO, d) +
                              ((loc >> sh) % UInt32 & 0xff))
        loc += UInt128(1) << sh
        @inbounds keysOut[pos + Int32(1)] = key
    end
    return nothing
end

function verify(sorted_keys, keys, threads, N)
    n = threads * 4  # n elements are expected to be sorted
    for i in 0:n:(N - 1), j in 0:(n - 2)
        sorted_keys[i + j + 1] > sorted_keys[i + j + 2] && return false
    end
    for i in 1:N
        sorted_keys[i] >= 16 && return false
    end
    m1 = zeros(UInt32, 16)
    m2 = zeros(UInt32, 16)
    for i in 0:n:(N - 1)
        fill!(m1, 0)
        fill!(m2, 0)
        for j in 1:n
            m1[keys[i + j] + 1] += 1
            m2[sorted_keys[i + j] + 1] += 1
        end
        m1 != m2 && return false
    end
    return true
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of keys> <repeat>")
        exit(1)
    end
    N = parse(Int, args[1])  # assume a multiple of 512
    repeat = parse(Int, args[2])

    g = CRand(512)
    keys = Vector{UInt32}(undef, N)
    for i in 1:N
        keys[i] = UInt32(crand(g) % 16)
    end

    startbit = UInt32(0)
    nbits = UInt32(4)
    threads = 128
    teams = N ÷ 4 ÷ threads

    d_keys = JACC.array(keys)
    d_tempKeys = JACC.array(UInt32, N)
    # shortcut: packed 8-bit counters hold nbits <= 4 and 16-key segments
    @assert nbits <= 4 && (4 * threads) % SEG == 0
    segs = Int32(4 * threads ÷ SEG)
    nseg = teams * Int(segs)
    d_hist = JACC.array(UInt128, nseg)
    function launch()
        JACC.parallel_for(range = nseg, f = count_kernel,
            args = (d_keys, d_hist, nbits, startbit), sync = false, shmem_size = 0)
        JACC.parallel_for(range = nseg, f = scatter_kernel,
            args = (d_keys, d_tempKeys, d_hist, nbits, startbit, segs), sync = false, shmem_size = 0)
    end

    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1e-3) / repeat)

    out = Array(d_tempKeys)
    println(verify(out, keys, threads, N) ? "PASS" : "FAIL")
end

main(ARGS)
