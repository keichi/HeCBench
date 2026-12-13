# fpdc: GFC, a GPU compressor for double-precision data (64M doubles 0, 1,
# 2, ...). Ported from fpdc-cuda. Usage:
# julia --project=../jacc-common main.jl <blocks> <warps/block> <repeat> [<dimensionality>]
#
# Differences from the original: input.bin (512 MB) is not written: the
# input is generated in memory and its size is used for the compression
# ratio. output.bin (~330 MB) is written only with OUTPUT=yes; otherwise
# the ratio uses its computed size.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX = 64 * 1024 * 1024
const WARPSIZE = Int32(32)

@inline function byte_count(cur::UInt64, prev::UInt64)
    diff = cur >= prev ? cur - prev : prev - cur
    bcount = Int32(8) - ((leading_zeros(diff) % Int32) >> 3)
    bcount == Int32(2) && (bcount = Int32(3))  # encode 6 lead-zero bytes as 5
    return diff, bcount
end

# The original's warp-synchronous shared-memory prefix sum over the 32 lanes'
# byte counts is replaced by two launches: bcount_kernel stores every value's
# byte count (one work item per value), then compression_kernel, one work item
# per CUDA thread (warp, lane), reads its subchunk's 32 counts as four
# uniform 8-byte words and sums the bytes of lower lanes and of all lanes.
# Odd lanes also track the even neighbour's code, which they write.
@inline function bcount_kernel(i, dimensionality::Int32, cbuf, bc, per::Int32)
    e = (i - 1) % Int32
    base = e & ~(WARPSIZE - Int32(1))
    lane = e & (WARPSIZE - Int32(1))
    # the first subchunk of a chunk (cut[w] = min((w + 1) * per, doubles)) predicts from 0
    @inbounds prev = base % per == 0 ? UInt64(0) : cbuf[base - dimensionality + lane % dimensionality + 1]
    @inbounds _, b = byte_count(cbuf[e + 1], prev)
    @inbounds bc[e + 1] = b % UInt8
    return nothing
end

@inline bytesum(x::UInt64) = ((x * 0x0101010101010101) >> 56) % Int32  # bytes <= 8

@inline function compression_kernel(i, dimensionality::Int32, cbuf, dbuf, cut, offd, bc64)
    tid = (i - 1) % Int32
    lane = tid & Int32(31)
    warp = tid ÷ WARPSIZE
    offset = WARPSIZE - (dimensionality - lane % dimensionality) - lane
    lw = lane >> 3                      # word holding this lane's count
    lmask = (UInt64(1) << ((lane & Int32(7)) * Int32(8))) - UInt64(1)  # lower lanes in it
    nw = (lane - Int32(1)) >> 3         # word holding lane - 1 (odd lanes only)
    nsh = ((lane - Int32(1)) & Int32(7)) * Int32(8)

    start = Int32(0)
    warp > 0 && (@inbounds start = cut[warp])
    @inbounds term = cut[warp + 1]
    off = (start + Int32(1)) ÷ Int32(2) * Int32(17)

    code = Int32(0)
    code_nb = Int32(0)  # code of lane - 1
    prev = UInt64(0)
    base = start
    while base < term
        w = base >> 3
        @inbounds w0 = bc64[w + 1]
        @inbounds w1 = bc64[w + 2]
        @inbounds w2 = bc64[w + 3]
        @inbounds w3 = bc64[w + 4]
        tot = bytesum(w0) + bytesum(w1) + bytesum(w2) + bytesum(w3)
        wl = lw == 0 ? w0 : lw == 1 ? w1 : lw == 2 ? w2 : w3
        pre = bytesum(wl & lmask)
        lw >= 1 && (pre += bytesum(w0))
        lw >= 2 && (pre += bytesum(w1))
        lw >= 3 && (pre += bytesum(w2))
        wn = nw == 0 ? w0 : nw == 1 ? w1 : nw == 2 ? w2 : w3
        bc_nb = ((wn >> (nsh & 63)) & 0xff) % Int32

        idx = base + lane
        @inbounds diff, bcount = byte_count(cbuf[idx + 1], prev)

        # write out non-zero bytes of delta to compressed buffer
        beg = off + WARPSIZE ÷ Int32(2) + pre
        for b in beg:(beg + bcount - Int32(1))
            @inbounds dbuf[b + 1] = diff % UInt8
            diff >>= 8
        end

        bcount >= Int32(3) && (bcount -= Int32(1))  # adjust byte count for the dropped encoding
        bc_nb >= Int32(3) && (bc_nb -= Int32(1))
        code |= bcount
        code_nb |= bc_nb
        if (lane & Int32(1)) != 0
            @inbounds dbuf[off + (lane >> 1) + 1] = (code_nb | (code << 4)) % UInt8
        end
        off += tot + WARPSIZE ÷ Int32(2)

        @inbounds prev = cbuf[idx + offset + 1]
        base += WARPSIZE
    end
    lane == Int32(31) && (@inbounds offd[warp + 1] = off)
    return nothing
end

function compress(blocks::Int, warpsperblock::Int, repeat::Int, dimensionality::Int)
    cbuf = Vector{UInt64}(undef, MAX)
    for i in 0:(MAX - 1)
        cbuf[i + 1] = reinterpret(UInt64, Float64(i))
    end
    doubles = MAX
    input_size = 8 * MAX

    num_warps = blocks * warpsperblock
    cut = Vector{Int32}(undef, num_warps)
    off = Vector{Int32}(undef, num_warps)

    # calculate required padding for last chunk
    padding = ((doubles + WARPSIZE - 1) & -WARPSIZE) - doubles
    doubles += padding

    # determine chunk assignments per warp
    per = (doubles + num_warps - 1) ÷ num_warps
    per < WARPSIZE && (per = WARPSIZE)
    per = (per + WARPSIZE - 1) & -WARPSIZE
    curr = 0; before = 0; d = 0
    for i in 1:num_warps
        curr += per
        cut[i] = min(curr, doubles)
        cut[i] - before > 0 && (d = cut[i] - before)
        before = cut[i]
    end

    # set the pad values to ensure correct prediction
    resize!(cbuf, doubles)
    if d <= WARPSIZE
        for i in (doubles - padding):(doubles - 1)
            cbuf[i + 1] = 0
        end
    else
        for i in (doubles - padding):(doubles - 1)
            cbuf[i + 1] = cbuf[(i & -WARPSIZE) - (dimensionality - i % dimensionality) + 1]
        end
    end

    dsize = (doubles + 1) ÷ 2 * 17
    cbufl = JACC.array(cbuf)
    dbufl = JACC.array(UInt8, dsize)
    cutl = JACC.array(cut)
    offl = JACC.array(Int32, num_warps)
    dim32 = Int32(dimensionality)
    bcl = JACC.array(UInt8, doubles)
    bc64 = reinterpret(UInt64, bcl)  # doubles is a multiple of 32

    function launch()
        JACC.parallel_for(range = doubles, f = bcount_kernel, args = (dim32, cbufl, bcl, Int32(per)),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_warps * Int(WARPSIZE), f = compression_kernel,
                          args = (dim32, cbufl, dbufl, cutl, offl, bc64),
                          sync = false, shmem_size = 0, threads = Int(WARPSIZE) * warpsperblock)
    end
    launch()  # warm-up (JIT)
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf(stderr, "Average compression kernel execution time %f (s)\n", (t * 1.0f-9) / repeat)

    copyto!(off, 1, offl, 1, num_warps)

    doublecnt = Int32(doubles - padding)
    for i in 1:num_warps
        start = i > 1 ? cut[i - 1] : Int32(0)
        off[i] -= (start + Int32(1)) ÷ Int32(2) * Int32(17)
    end
    output_size = 3 + 4 + 4 * num_warps + sum(Int, off)
    if get(ENV, "OUTPUT", "") == "yes"
        dbuf = Array(dbufl)
        open("output.bin", "w") do fp
            write(fp, blocks % UInt8, warpsperblock % UInt8, dimensionality % UInt8, doublecnt)
            for i in 1:num_warps
                write(fp, off[i])  # chunk's compressed size in bytes
            end
            for i in 1:num_warps
                start = i > 1 ? Int(cut[i - 1]) : 0
                o = (start + 1) ÷ 2 * 17
                write(fp, view(dbuf, (o + 1):(o + off[i])))
            end
        end
        output_size = filesize("output.bin")
    end
    @printf(stderr, "Compression ratio = %f\n", 1.0 * input_size / output_size)
end

function main(args)
    println(stderr, "GPU FP Compressor v2.2")
    println(stderr, "Copyright 2011-2020 Texas State University")
    if length(args) == 3 || length(args) == 4
        blocks = parse(Int, args[1])
        @assert 0 < blocks < 256
        warpsperblock = parse(Int, args[2])
        @assert 0 < warpsperblock < 256
        repeat = parse(Int, args[3])
        dimensionality = length(args) == 3 ? 1 : parse(Int, args[4])
        @assert 0 < dimensionality <= WARPSIZE
        compress(blocks, warpsperblock, repeat, dimensionality)
    else
        println(stderr, "usage:")
        println(stderr, "compress: main.jl <blocks> <warps/block> <repeat> <dimensionality>")
        println(stderr, "\ninput.bin is generated by the program and the compressed output file is output.bin.")
    end
end

main(ARGS)
