# mpc: MPC lossless compressor for double arrays (delta along `dim`, 64x64
# bit transpose per group, delta of the transposed words, zero-word
# elimination with a bitmap) and its decompressor.
# Ported from mpc-cuda (no -omp version). The CUDA kernels are persistent
# blocks chained by a spin-waited global offset (goffset); here each 1024-value
# chunk is one block of 1024 work items (shared memory as in CUDA) and the
# chained offsets become a count launch, a scan (accumulate!) and a write
# launch. Ballots become per-group bitmaps built from flag bytes in shared
# memory; shuffle prefix sums become shared Hillis-Steele scans (exact: Int64).
# Usage: julia --project=../jacc-common main.jl file [dimension]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TPB = 1024
const TPB32 = Int32(TPB)
# shared layout (Int64 words): buf1[1024], buf2[1024], bitmaps[16], flag bytes[1024 / 8]
const OFF2 = Int32(TPB)
const OFFBM = Int32(2 * TPB)
const OFFFL = Int32(2 * TPB + 16)
const SHN = 2 * TPB + 16 + TPB ÷ 8
const MAGIC = Int64(0x43504d00 - 1)

@inline shbuf() = shared_inline(SharedZeros{Int64,SHN}())

# 64x64 bit transpose of a group: bit i of the result is bit `lanex` of word i of the
# group starting at shared word `base` (CUDA's `v = (v << 1) + ((sbuf[warpx + i] >> lanex) & 1)`
# for i = 63..0), reading only the 32-bit half that holds bit `lanex`
@inline function transpose_bits(sh, base::Int32, lanex::Int32)
    sh32 = reinterpret(UInt32, sh)
    h = Int32(2) * base + (lanex >> 5) + Int32(1)
    s = lanex & Int32(31)
    hi = UInt32(0)
    for i in Int32(63):Int32(-1):Int32(32)
        @inbounds hi = (hi << 1) | ((sh32[h+Int32(2)*i] >> s) & 0x00000001)
    end
    lo = UInt32(0)
    for i in Int32(31):Int32(-1):Int32(0)
        @inbounds lo = (lo << 1) | ((sh32[h+Int32(2)*i] >> s) & 0x00000001)
    end
    return reinterpret(Int64, (UInt64(hi) << 32) | lo)
end

# v2 of CUDA's MPCcompress for this work item (after the second delta), with the
# group bitmaps in sh[OFFBM+1:OFFBM+16]; returns (v2, rank among the chunk's nonzero words, count)
@inline function compress_words(sh, original, n::Int32, dim::Int32, tid::Int32, idx::Int32)
    lanex = tid & Int32(63)
    warpx = tid & Int32(0x3c0)
    v1 = Int64(0)
    if idx < n
        @inbounds v1 = original[idx+1]
        @inbounds sh[tid+1] = v1
    end
    JACC.sync_workgroup()
    if tid >= dim && idx < n
        @inbounds v1 -= sh[tid-dim+1]
    end
    @inbounds sh[OFF2+tid+1] = v1
    JACC.sync_workgroup()
    v2 = transpose_bits(sh, OFF2 + warpx, lanex)
    @inbounds sh[tid+1] = v2
    JACC.sync_workgroup()
    if tid > Int32(0)
        @inbounds v2 -= sh[tid]
    end
    fl = reinterpret(UInt8, sh)
    @inbounds fl[8*OFFFL+tid+1] = v2 != 0 ? 0x01 : 0x00
    JACC.sync_workgroup()
    if lanex == Int32(0)
        bm = UInt64(0)
        for k in Int32(0):Int32(7)
            @inbounds w = reinterpret(UInt64, sh[OFFFL+(tid>>3)+k+1])  # 8 flag bytes, little endian
            bm |= ((w * 0x0102040810204080) >> 56) << (8 * k)   # bit j of the byte j goes to bit j
        end
        @inbounds sh[OFFBM+(tid>>6)+1] = reinterpret(Int64, bm)
    end
    JACC.sync_workgroup()
    g = tid >> 6
    rank = Int32(0)
    cnt = Int32(0)
    for k in Int32(0):Int32(15)
        @inbounds c = count_ones(reinterpret(UInt64, sh[OFFBM+k+1])) % Int32
        rank += k < g ? c : Int32(0)
        cnt += c
    end
    @inbounds mybm = reinterpret(UInt64, sh[OFFBM+g+1])
    rank += count_ones(mybm & ((UInt64(1) << lanex) - UInt64(1))) % Int32
    return v2, rank, cnt
end

# compacts each chunk's nonzero words into its own 1024-word slot of `stage`
function compress_stage(i, original, compressed, stage, counts, n::Int32, dim::Int32)
    sh = shbuf()
    i0 = (i - 1) % Int32
    chunk, tid = divrem(i0, TPB32)
    idx = tid + chunk * TPB32
    v2, rank, cnt = compress_words(sh, original, n, dim, tid, idx)
    if tid & Int32(63) == Int32(0) && idx < n
        @inbounds compressed[1+(idx>>6)+1] = sh[OFFBM+(tid>>6)+1]
    end
    if v2 != 0
        @inbounds stage[chunk*TPB32+rank+1] = v2
    end
    if tid == Int32(0)
        @inbounds counts[chunk+1] = cnt
    end
    return nothing
end

# moves the staged words to their chained offsets (CUDA's goffset hand-off)
function compress_place(i, compressed, stage, counts, offs, dim::Int32, init::Int32, nchunks::Int32)
    i0 = (i - 1) % Int32
    chunk, k = divrem(i0, TPB32)
    @inbounds cnt = counts[chunk+1]
    if k < cnt
        @inbounds compressed[init+offs[chunk+1]-cnt+k+1] = stage[i0+1]
    end
    if i0 == Int32(0)
        @inbounds compressed[1] = (Int64(init + offs[nchunks]) << 32) + MAGIC + dim
    end
    return nothing
end

# number of nonzero words of each chunk, from its 16 bitmap words
function decompress_count(c, compressed, counts, ngroups::Int32)
    s = Int32(0)
    g0 = (c - 1) % Int32 * Int32(16)
    for k in Int32(0):Int32(15)
        if g0 + k < ngroups
            @inbounds s += count_ones(compressed[g0+k+2]) % Int32
        end
    end
    @inbounds counts[c] = s
    return nothing
end

# inclusive scan with stride d0 (d0, 2d0, 4d0, ...) of v over the block, in shared buffers
@inline function block_scan(sh, v::Int64, tid::Int32, d0::Int32)
    src = Int32(0)
    @inbounds sh[tid+1] = v
    JACC.sync_workgroup()
    d = d0
    while d < TPB32
        if tid >= d
            @inbounds v += sh[src+tid-d+1]
        end
        dst = OFF2 - src
        @inbounds sh[dst+tid+1] = v
        JACC.sync_workgroup()
        src = dst
        d *= Int32(2)
    end
    return v, src
end

function decompress_kernel(i, compressed, decompressed, counts, offs, n::Int32, dim::Int32, init::Int32, nru::Int32)
    sh = shbuf()
    i0 = (i - 1) % Int32
    chunk, tid = divrem(i0, TPB32)
    idx = tid + chunk * TPB32
    lanex = tid & Int32(63)
    warpx = tid & Int32(0x3c0)
    g = tid >> 6
    flag = Int64(0)
    rank = Int32(0)
    if idx <= nru
        @inbounds w = reinterpret(UInt64, compressed[1+(idx>>6)+1])
        flag = Int64((w >> lanex) & UInt64(1))
        rank = count_ones(w & ((UInt64(1) << lanex) - UInt64(1))) % Int32
        for k in Int32(0):(g-Int32(1))
            @inbounds rank += count_ones(compressed[1+chunk*Int32(16)+k+1]) % Int32
        end
    end
    @inbounds start = init + offs[chunk+1] - counts[chunk+1]  # exclusive prefix of the chunk counts
    v2 = Int64(0)
    if flag != 0
        @inbounds v2 = compressed[start+rank+1]
    end
    v2, src = block_scan(sh, v2, tid, Int32(1))
    v1 = transpose_bits(sh, src + warpx, lanex)
    JACC.sync_workgroup()  # everyone has read the transposed words
    v1, _ = block_scan(sh, v1, tid, dim)
    if idx < n
        @inbounds decompressed[idx+1] = v1
    end
    return nothing
end

function read_file(name)
    size = filesize(name)
    @assert size > 0
    @assert size <= 2082408380
    @assert size % 8 == 0
    input = Vector{Int64}(undef, size ÷ 8)
    open(io -> read!(io, input), name)
    return input
end

function write_file(name, output, outsize)
    open(name, "w") do io
        write(io, view(output, 1:outsize))
    end
end

function compress!(d_out, d_in, stage, counts, offs, insize::Int32, dim::Int32)
    chunks = cld(Int(insize), TPB)
    init = Int32(1 + (insize + 63) ÷ 64)
    JACC.parallel_for(range = chunks * TPB, f = compress_stage, args = (d_in, d_out, stage, counts, insize, dim),
                      threads = TPB, shmem_size = SHN * 8, sync = false)
    accumulate!(+, offs, counts)
    JACC.parallel_for(range = chunks * TPB, f = compress_place,
                      args = (d_out, stage, counts, offs, dim, init, Int32(chunks)), sync = false, shmem_size = 0)
end

function decompress!(d_out, d_in, counts, offs, n::Int32, dim::Int32)
    chunks = cld(Int(n), TPB)
    init = Int32(1 + (n + 63) ÷ 64)
    nru = (n - Int32(1)) | Int32(63)
    JACC.parallel_for(range = chunks, f = decompress_count, args = (d_in, counts, init - Int32(1)),
                      sync = false, shmem_size = 0)
    accumulate!(+, offs, counts)
    JACC.parallel_for(range = chunks * TPB, f = decompress_kernel,
                      args = (d_in, d_out, counts, offs, n, dim, init, nru),
                      threads = TPB, shmem_size = SHN * 8, sync = false)
end

function main(args)
    println("MPC - Massively Parallel Compression [double] (", @__FILE__, ")")
    println("Copyright 2015-2020 Texas State University\n")

    if length(args) != 2 && length(args) != 1
        println("usage: main.jl file [dimension]")
        exit(-1)
    end

    name = args[1]
    input = read_file(name)
    insize = Int32(length(input))

    if length(args) == 2
        dim = parse(Int32, args[2])
        chunks = (insize + TPB32 - Int32(1)) ÷ TPB32
        outsize = 1 + (insize + 63) ÷ 64 + chunks * TPB32
    else
        @assert ((input[1] >> 8) & 0xffffff) == 0x43504d
        dim = Int32((input[1] & 31) + 1)
        outsize = Int32(input[1] >> 32)
    end
    @assert 0 < dim
    @assert dim <= 32
    output = Vector{Int64}(undef, outsize)

    d_in = JACC.array(input)
    d_out = JACC.array(Int64, Int(outsize))
    n = length(args) == 2 ? insize : outsize
    nchunks = cld(Int(n), TPB)
    counts = JACC.array(Int32, nchunks)
    offs = JACC.array(Int32, nchunks)

    if length(args) == 2
        stage = JACC.array(Int64, nchunks * TPB)
        compress!(d_out, d_in, stage, counts, offs, insize, dim)  # JIT warm-up
        time = Int(elapsed_ns(() -> compress!(d_out, d_in, stage, counts, offs, insize, dim)))

        copyto!(output, 1, d_out, 1, 1)
        outsize = Int32(output[1] >> 32)

        @printf("compression time: %.2f ms\n", time * 1e-6)
        @printf("compression throughput: %.3f GB/s\n", 1.0 * 8 * insize / time)
        @printf("compression ratio: %.3f\n\n", 1.0 * insize / outsize)

        copyto!(output, 1, d_out, 1, Int(outsize))
        output[1] = (Int64(insize) << 32) + MAGIC + dim
        name = "compression.txt"
    else
        decompress!(d_out, d_in, counts, offs, outsize, dim)  # JIT warm-up
        time = Int(elapsed_ns(() -> decompress!(d_out, d_in, counts, offs, outsize, dim)))

        copyto!(output, 1, d_out, 1, Int(outsize))

        @printf("decompression time: %.2f ms\n", time * 1e-6)
        @printf("decompression throughput: %.3f GB/s\n\n", 1.0 * 8 * outsize / time)
        name = "decompression.txt"
    end

    write_file(name, output, outsize)
end

main(ARGS)
