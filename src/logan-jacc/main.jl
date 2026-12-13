# LOGAN: GPU x-drop seed-and-extend alignment (A. Zeni, G. Guidi).
# Ported from logan-cuda. Usage: julia main.jl input_file ksize xdrop ngpus
#
# One block per alignment and direction as in CUDA; the left and right
# extensions, two kernels on two streams in CUDA, are one launch here (the
# first dim blocks extend left, the rest right). The block max over an
# antidiagonal (shared tree + warp-synchronous tail in CUDA) is a two-level
# shared max with barriers. The extended seeds, which nothing prints, are
# not computed.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BATCH_SIZE = 30000
const GPU_THREADS = 128
const MATCH = Int32(1)
const MISMATCH = Int32(-1)
const GAP_EXT = Int32(-1)
const UNDEF = Int32(-32767)
const WARP_DIM = 32
const MAX_GPUS = 8

function basecomplement(n::UInt8)
    n == UInt8('A') && return UInt8('T')
    n == UInt8('T') && return UInt8('A')
    n == UInt8('G') && return UInt8('C')
    n == UInt8('C') && return UInt8('G')
    @assert false
end

@inline rd(a, i) = @inbounds Int32(a[i + 1])
@inline wr!(a, i, v::Int32) = (@inbounds a[i + 1] = v % Int16; nothing)

@inline function xdrop_kernel(k, tmpl, nt::Int32, dim::Int32,
                              prefQ, prefT, suffQ, suffT, offLQ, offLT, offRQ, offRT,
                              antL, antR, lenL::Int32, lenR::Int32, scoreL, scoreR, scoreDropOff::Int32)
    temp = shared_inline(tmpl)
    w = (k - 1) % Int32
    blk = w ÷ nt
    tid = w - blk * nt
    left = blk < dim
    myId = left ? blk : blk - dim
    qseg = left ? prefQ : suffQ
    dseg = left ? prefT : suffT
    offQ = left ? offLQ : offRQ
    offT = left ? offLT : offRT
    ant = left ? antL : antR
    off = left ? lenL : lenR
    res = left ? scoreL : scoreR
    @inbounds begin
        qo = myId == 0 ? Int32(0) : offQ[myId]
        dbo = myId == 0 ? Int32(0) : offT[myId]
        cols = offQ[myId + 1] - qo + Int32(1)
        rows = offT[myId + 1] - dbo + Int32(1)
        (rows == 1 || cols == 1) && return nothing

        base = myId * off * Int32(3)
        d1 = base
        d2 = base + off
        d3 = base + Int32(2) * off
        a1size = a2size = a3size = Int32(0)
        minCol = Int32(1)
        maxCol = Int32(2)
        offset1 = offset2 = offset3 = Int32(0)

        # initAntiDiags
        a2size = Int32(1)
        wr!(ant, d2, Int32(0))
        a3size = Int32(2)
        wr!(ant, d3, GAP_EXT)
        wr!(ant, d3 + 1, GAP_EXT)
        antiDiagNo = Int32(1)
        best = Int32(0)

        while minCol < maxCol
            antiDiagNo += Int32(1)
            d1, d2, d3 = d2, d3, d1
            a1size, a2size, a3size = a2size, a3size, a1size
            offset1 = offset2
            offset2 = offset3
            offset3 = minCol - Int32(1)

            # initAntiDiag3
            a3size = maxCol + Int32(1) - offset3
            wr!(ant, d3, UNDEF)
            wr!(ant, d3 + maxCol - offset3, UNDEF)
            if antiDiagNo * GAP_EXT > best - scoreDropOff
                offset3 == 0 && wr!(ant, d3, antiDiagNo * GAP_EXT)
                antiDiagNo - maxCol == 0 && wr!(ant, d3 + maxCol - offset3, antiDiagNo * GAP_EXT)
            end

            # computeAntidiag
            i = Int32(0)
            while i < maxCol
                col = tid + minCol + i
                if col < maxCol
                    queryPos = col - Int32(1)
                    dbPos = col + rows - antiDiagNo - Int32(1)
                    tmp = max(rd(ant, d2 + col - offset2), rd(ant, d2 + col - offset2 - 1)) + GAP_EXT
                    score = qseg[qo + queryPos + 1] == dseg[dbo + dbPos + 1] ? MATCH : MISMATCH
                    tmp = max(rd(ant, d1 + col - offset1 - 1) + score, tmp)
                    wr!(ant, d3 + tid + 1 + i, tmp < best - scoreDropOff ? UNDEF : tmp)
                end
                i += nt
            end
            JACC.sync_workgroup()

            antiDiagBest = UNDEF
            i = Int32(0)
            while i < a3size
                size = a3size - i
                temp[tid + 1] = tid < size ? rd(ant, d3 + tid + i) : UNDEF
                JACC.sync_workgroup()
                if tid < 32
                    m = temp[tid + 1]
                    t = tid + Int32(32)
                    while t < nt
                        m = max(m, temp[t + 1])
                        t += Int32(32)
                    end
                    temp[nt + tid + 1] = m
                end
                JACC.sync_workgroup()
                m = temp[nt + 1]
                for t in Int32(1):Int32(31)
                    m = max(m, temp[nt + t + 1])
                end
                antiDiagBest = max(m, antiDiagBest)
                i += nt
            end
            best = max(best, antiDiagBest)

            while minCol - offset3 < a3size && rd(ant, d3 + minCol - offset3) == UNDEF &&
                  minCol - offset2 - 1 < a2size && rd(ant, d2 + minCol - offset2 - 1) == UNDEF
                minCol += Int32(1)
            end
            while maxCol - offset3 > 0 && rd(ant, d3 + maxCol - offset3 - 1) == UNDEF &&
                  rd(ant, d2 + maxCol - offset2 - 1) == UNDEF
                maxCol -= Int32(1)
            end
            maxCol += Int32(1)

            minCol = max(minCol, antiDiagNo + Int32(2) - rows)  # end of databaseSeg reached?
            maxCol = min(maxCol, cols)                          # end of querySeg reached?
        end

        longestExtensionCol = a3size + offset3 - Int32(2)
        longestExtensionScore = rd(ant, d3 + longestExtensionCol - offset3)
        if longestExtensionScore == UNDEF
            if rd(ant, d2 + a2size - 2) != UNDEF
                longestExtensionCol = a2size + offset2 - Int32(2)
                longestExtensionScore = rd(ant, d2 + longestExtensionCol - offset2)
            elseif a2size > 2 && rd(ant, d2 + a2size - 3) != UNDEF
                longestExtensionCol = a2size + offset2 - Int32(3)
                longestExtensionScore = rd(ant, d2 + longestExtensionCol - offset2)
            end
        end
        if longestExtensionScore == UNDEF
            for i in Int32(0):a1size - Int32(1)
                v = rd(ant, d1 + i)
                v > longestExtensionScore && (longestExtensionScore = v)
            end
        end
        tid == 0 && (res[myId + 1] = longestExtensionScore)
    end
    return nothing
end

# extendSeedL with EXTEND_BOTHL; returns the device-only time in seconds
function extend_seed(posH, posV, ksize, target, query, xdrop, ngpus, print_res::Bool)
    numAlignments = length(posH)
    if ngpus > 1  # one device here (cudaGetDeviceCount)
        @printf("Error: the maximum number of devices allowed is %d\n", min(1, MAX_GPUS))
        return
    end
    n_threads = min((xdrop ÷ WARP_DIM + 1) * WARP_DIM, 1024)  # -DADAPTABLE
    dim = numAlignments

    offLQ = Int32.(posV)
    offLT = Int32.(posH)
    offRQ = Int32[length(query[j]) - (posV[j] + ksize) for j in 1:dim]
    offRT = Int32[length(target[j]) - (posH[j] + ksize) for j in 1:dim]
    lenL = maximum(min.(offLQ, offLT))
    lenR = maximum(min.(offRQ, offRT))
    prefQ = UInt8[]; prefT = UInt8[]; suffQ = UInt8[]; suffT = UInt8[]
    for j in 1:dim
        q, t = codeunits(query[j]), codeunits(target[j])
        append!(prefQ, reverse(q[1:offLQ[j]]))
        append!(prefT, t[1:offLT[j]])
        append!(suffQ, q[posV[j] + ksize + 1:posV[j] + ksize + offRQ[j]])
        append!(suffT, reverse(t[posH[j] + ksize + 1:posH[j] + ksize + offRT[j]]))
    end
    foreach(cumsum!, (offLQ, offLT, offRQ, offRT), (offLQ, offLT, offRQ, offRT))

    antL = JACC.array(Int16, Int(lenL) * 3 * dim)
    antR = JACC.array(Int16, Int(lenR) * 3 * dim)
    d_offLQ, d_offLT, d_offRQ, d_offRT = JACC.array.((offLQ, offLT, offRQ, offRT))
    d_scoreL = JACC.zeros(Int32, dim)
    d_scoreR = JACC.zeros(Int32, dim)
    d_prefQ, d_prefT, d_suffQ, d_suffT = JACC.array.((prefQ, prefT, suffQ, suffT))
    scoreLeft = zeros(Int32, dim)
    scoreRight = zeros(Int32, dim)

    nt = Int32(n_threads)
    t = elapsed_ns() do
        JACC.parallel_for(range = 2 * dim * n_threads, f = xdrop_kernel,
                          args = (SharedZeros{Int32,n_threads + 32}(), nt, Int32(dim),
                                  d_prefQ, d_prefT, d_suffQ, d_suffT, d_offLQ, d_offLT, d_offRQ, d_offRT,
                                  antL, antR, lenL, lenR, d_scoreL, d_scoreR, Int32(xdrop)),
                          sync = false, threads = n_threads, shmem_size = (n_threads + 32) * sizeof(Int32))
        copyto!(scoreLeft, d_scoreL)
        copyto!(scoreRight, d_scoreR)
    end
    print_res || return
    @printf("Device only time [seconds]:\t%s\n", fmt_g(t * 1e-9))
    for i in 1:numAlignments
        println(scoreLeft[i] + scoreRight[i] + ksize)
    end
end

# std::cout << double (%g, 6 significant digits)
fmt_g(x) = @sprintf("%g", x)

function logan(alignments, ksize, xdrop, ngpus, print_res)
    n = length(alignments)
    posV = [parse(Int, a[2]) for a in alignments]
    posH = [parse(Int, a[4]) for a in alignments]
    seqsV = [a[1] for a in alignments]
    seqsH = [a[3] for a in alignments]
    for i in 1:n
        if alignments[i][5] == "c"  # reverse complement
            seqsH[i] = String(map(basecomplement, codeunits(seqsH[i])))
            posH[i] = length(seqsH[i]) - posH[i] - ksize
        end
    end
    i = 1
    while i <= n
        local_n = min(BATCH_SIZE * ngpus, n - i + 1)
        r = i:i + local_n - 1
        extend_seed(posH[r], posV[r], ksize, seqsH[r], seqsV[r], xdrop, ngpus, print_res)
        i += BATCH_SIZE * ngpus
    end
end

function main(args)
    text = read(args[1], String)
    ksize = parse(Int, args[2])
    xdrop = parse(Int, args[3])
    ngpus = parse(Int, args[4])
    n = count(==('\n'), text)
    alignments = [split(l, '\t'; keepempty = false) for l in split(text, '\n')[1:n]]

    logan(alignments, ksize, xdrop, ngpus, false)  # JIT warm-up, untimed
    t0 = time_ns()
    logan(alignments, ksize, xdrop, ngpus, true)
    @printf("Total execution time [seconds]:\t%s\n", fmt_g((time_ns() - t0) * 1e-9))
end

main(ARGS)
