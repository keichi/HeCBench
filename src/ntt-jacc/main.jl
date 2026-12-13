# ntt: last stage of a 64K-point inverse NTT modulo P = 2^64 - 2^32 + 1 (8-point
# butterflies, twiddles by shifts, CRT scaling).
# Ported from ntt-cuda (no -omp kernel differences). Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const valP = 0xffffffff00000001  # special prime number for NTT conversions
const uint32Max = 0xffffffff
const M32 = 0x00000000ffffffff   # 4294967295UL

# modP.h: the words of the C uint32 buff[] are scalars here; each reduction
# returns the two low words that the next one and _ls_modP use.
@inline function _uint96_modP(x0::UInt32, x1::UInt32, x2::UInt32)
    s = UInt64(x1) + UInt64(x2)
    b = s > M32 ? 1 : 0
    x1 = s % UInt32
    if x0 < x2
        if x1 < 1
            x1 -= 0x1
            b -= 1
        end
    end
    x0 -= x2
    if b == 1
        s = UInt64(x0) + M32
        s > M32 && (x1 += 0x1)
        x0 = s % UInt32
    end
    return x0, x1
end

@inline function _uint128_modP(x0::UInt32, x1::UInt32, x2::UInt32, x3::UInt32)
    x0, x1 = _uint96_modP(x0, x1, x2)
    b = 0
    if x0 < x3
        if x1 < 1
            x1 -= 0x1
            b = -1
        end
    end
    x0 -= x3
    if b == -1
        x0 < uint32Max && (x1 -= 0x1)
        x0 -= uint32Max
    end
    return x0, x1
end

@inline function _uint160_modP(x0::UInt32, x1::UInt32, x2::UInt32, x3::UInt32, x4::UInt32)
    x0, x1 = _uint128_modP(x0, x1, x2, x3)
    b = x1 < x4 ? -1 : 0
    x1 -= x4
    if b == -1
        x0 < uint32Max && (x1 -= 0x1)
        x0 -= uint32Max
    end
    return x0, x1
end

@inline function _uint192_modP(x0::UInt32, x1::UInt32, x2::UInt32, x3::UInt32, x4::UInt32, x5::UInt32)
    x0, x1 = _uint160_modP(x0, x1, x2, x3, x4)
    s = UInt64(x0) + UInt64(x5)
    x0 = s % UInt32
    c = s > M32 ? 1 : 0
    s = UInt64(x1) + UInt64(c)
    b = s > M32 ? 1 : 0
    x1 = s % UInt32
    x1 < x5 && (b -= 1)
    x1 -= x5
    if b == -1
        x0 < uint32Max && (x1 -= 0x1)
        x0 -= uint32Max
    end
    return x0, x1
end

@inline function _uint224_modP(x0::UInt32, x1::UInt32, x2::UInt32, x3::UInt32, x4::UInt32, x5::UInt32, x6::UInt32)
    x0, x1 = _uint192_modP(x0, x1, x2, x3, x4, x5)
    s = UInt64(x0) + UInt64(x6)
    c = s > M32 ? 1 : 0
    x0 = s % UInt32
    s = UInt64(x1) + UInt64(c)
    x1 = s % UInt32
    c = s > M32 ? 1 : 0
    if c == 1
        s = UInt64(x0) + M32
        s > M32 && (x1 += 0x1)
        x0 = s % UInt32
    end
    return x0, x1
end

# shift counts are masked as the hardware does; every l used keeps them in range
@inline shr(x::UInt64, n) = (x >> (n & 63)) % UInt32
@inline shl(x::UInt64, n) = (x << (n & 63)) % UInt32

@inline function _ls_modP(tx::UInt64, l::Int32)
    z = 0x00000000
    if l == 0
        b0, b1 = tx % UInt32, (tx >> 32) % UInt32
    elseif l in (3, 6, 9, 12, 15, 18, 21, 24, 27, 30)
        b0, b1 = _uint96_modP(shl(tx, l), shr(tx, 32 - l), shr(tx, 64 - l))
    elseif l in (36, 42, 45, 48, 54, 60, 63)
        b0, b1 = _uint128_modP(z, shl(tx, l - 32), shr(tx, 64 - l), shr(tx, 96 - l))
    elseif l in (72, 75, 84, 90)
        b0, b1 = _uint160_modP(z, z, shl(tx, l - 64), shr(tx, 96 - l), shr(tx, 128 - l))
    elseif l in (105, 108, 126)
        b0, b1 = _uint192_modP(z, z, z, shl(tx, l - 96), shr(tx, 128 - l), shr(tx, 160 - l))
    elseif l == 147
        b0, b1 = _uint224_modP(z, z, z, z, shl(tx, l - 128), shr(tx, 160 - l), shr(tx, 192 - l))
    else
        b0, b1 = z, z  # uninitialised buff in the original; never reached
    end
    buff = (UInt64(b1) << 32) | UInt64(b0)
    buff > valP && (buff -= valP)
    return buff
end

@inline function _add_modP(x::UInt64, y::UInt64)
    ret = x + y
    ret < x && (ret += uint32Max)
    ret >= valP && (ret -= valP)
    return ret
end

@inline function _sub_modP(x::UInt64, y::UInt64)
    ret = x - y
    ret > x && (ret -= uint32Max)
    return ret
end

@inline function _mul_modP(x::UInt64, y::UInt64, m::UInt64)
    r = UInt64(0)
    x >= m && (x %= m)
    y >= m && (y %= m)
    (x == 0 || y == 0 || m == 1) && return UInt64(0)
    (x | y) < uint32Max && return (x * y) % m
    if x < y
        x, y = y, x
    end
    for i in 63:-1:0
        if r > 0x7fffffffffffffff
            r = m - ((m - r) << 1)
        else
            r <<= 1
        end
        if (y >> i) & 0x1 != 0
            if r > 0xffffffffffffffff - x
                r += x - m
            else
                r += x
            end
        end
        r %= m
    end
    return r
end

# 8-point NTT
@inline function ntt8(x)
    s0 = _add_modP(x[1], x[5]); s1 = _sub_modP(x[1], x[5])
    s2 = _add_modP(x[3], x[7]); s3 = _sub_modP(x[3], x[7])
    s4 = _add_modP(x[2], x[6]); s5 = _sub_modP(x[2], x[6])
    s6 = _add_modP(x[4], x[8]); s7 = _sub_modP(x[4], x[8])
    x0 = _add_modP(s0, s2); x2 = _sub_modP(s0, s2)
    temp = _ls_modP(s3, Int32(48))
    x1 = _add_modP(s1, temp); x3 = _sub_modP(s1, temp)
    x4 = _add_modP(s4, s6); x6 = _sub_modP(s4, s6)
    temp = _ls_modP(s7, Int32(48))
    x5 = _add_modP(s5, temp); x7 = _sub_modP(s5, temp)
    s0 = _add_modP(x0, x4); s4 = _sub_modP(x0, x4)
    temp = _ls_modP(x5, Int32(24))
    s1 = _add_modP(x1, temp); s5 = _sub_modP(x1, temp)
    temp = _ls_modP(x6, Int32(48))
    s2 = _add_modP(x2, temp); s6 = _sub_modP(x2, temp)
    temp = _ls_modP(x7, Int32(72))
    s3 = _add_modP(x3, temp); s7 = _sub_modP(x3, temp)
    return (s0, s1, s2, s3, s4, s5, s6, s7)
end

# intt_3_64k_modcrt, split at its __syncthreads into two launches; the
# 512-element shared buffer of each block becomes a global scratch array.
# k is the 0-based global thread index (64 threads per block).
@inline function phase1(k::Int32, src, buffer)
    bidx, tidx = k >> 6, k & Int32(63)
    fmem = (bidx << 9) | ((tidx & 0x3E) << 3) | (tidx & 0x1)
    tbuf = (bidx << 9) | (tidx << 3)
    samples = ntt8(ntuple(i -> @inbounds(src[(fmem | ((i - 1) << 1)) + 1]), Val(8)))
    for i in Int32(0):Int32(7)
        @inbounds buffer[(tbuf | i) + 1] = _ls_modP(samples[i + 1], ((tidx & Int32(1)) << 2) * i * Int32(3))
    end
end

@inline function phase2(k::Int32, buffer, dst)
    bidx, tidx = k >> 6, k & Int32(63)
    fbuf = (bidx << 9) | ((tidx & 0x38) << 3) | (tidx & 0x7)
    tmem = (bidx << 9) | ((tidx & 0x38) << 3) | (tidx & 0x7)
    samples = ntuple(i -> @inbounds(buffer[(fbuf | ((i - 1) << 3)) + 1]), Val(8))
    s8 = ntuple(Val(8)) do i
        a, b = samples[((i - 1) & ~1) + 1], samples[((i - 1) | 1) + 1]
        isodd(i) ? _add_modP(a, b) : _sub_modP(a, b)
    end
    for i in Int32(0):Int32(7)
        t = tmem | (i << 3)
        @inbounds dst[(((t & 0xf) << 12) | (t >> 4)) + 1] =
            _mul_modP(s8[i + 1], UInt64(18446462594437939201), valP) % UInt32
    end
end

@inline k1(i, src, buffer) = phase1((i - 1) % Int32, src, buffer)
@inline k2(i, buffer, dst) = phase2((i - 1) % Int32, buffer, dst)

# reference.h: serial over blocks, both phases per block
function reference(dst, src, nttLen, blockSize, threadsPerBlock)
    buffer = Vector{UInt64}(undef, nttLen)  # per-block slices, indexed like the kernel's scratch
    for block in 0:(nttLen ÷ blockSize - 1)
        for thread in 0:(threadsPerBlock - 1)
            phase1(Int32(block * threadsPerBlock + thread), src, buffer)
        end
        for thread in 0:(threadsPerBlock - 1)
            phase2(Int32(block * threadsPerBlock + thread), buffer, dst)
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    nttLen = 64 * 1024
    blockSize = 512
    threadsPerBlock = 64
    nthreads = nttLen ÷ blockSize * threadsPerBlock

    g = CRand(123)
    ntt = Vector{UInt64}(undef, nttLen)
    for i in 1:nttLen
        hi = UInt64(crand(g))
        lo = UInt64(crand(g))
        ntt[i] = (hi << 32) | lo
    end
    res = Vector{UInt32}(undef, nttLen)
    ref = Vector{UInt32}(undef, nttLen)

    d_ntt = JACC.array(ntt)
    d_res = JACC.array(UInt32, nttLen)
    d_buf = JACC.array(UInt64, nttLen)

    function intt()
        JACC.parallel_for(range = nthreads, f = k1, args = (d_ntt, d_buf),
                          threads = threadsPerBlock, sync = false, shmem_size = 0)
        JACC.parallel_for(range = nthreads, f = k2, args = (d_buf, d_res),
                          threads = threadsPerBlock, sync = false, shmem_size = 0)
    end

    reference(ref, ntt, nttLen, blockSize, threadsPerBlock)
    intt()
    copyto!(res, 1, d_res, 1, nttLen)

    for i in 1:nttLen
        if res[i] != ref[i]
            println("FAIL")
            exit(1)
        end
    end
    println("PASS")

    t = elapsed_ns() do
        for _ in 1:repeat
            intt()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (Float32(t) * 1.0f-3) / repeat)
end

main(ARGS)
