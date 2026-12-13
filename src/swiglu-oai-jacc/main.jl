# swiglu-oai: gpt-oss SwiGLU activation with clamping over an interleaved gate/linear tensor,
# with fp32/fp16/bf16/fp8/mxfp8/fp4/mxfp4 input storage, an optional fused fp8 or mxfp4 output
# quantization and an optional fp16/bf16/fp32 bias.
# Ported from swiglu-oai-cuda (-omp has only the fp32, no-quantization path).
# Usage: julia --project=../jacc-common main.jl <rows> <dim> <repeat> [in_dtype] [out_quant] [bias_dtype]
# Low-precision formats are bit manipulation: bf16 as UInt16, fp8 E4M3 with cuda_fp8.hpp's
# software conversion (the sm_86 path; copied from f8cast-jacc), E2M1/E8M0 with main.cu's
# software codecs. The mxfp4 output's warp shuffles (amax over 32 lanes, pair exchange) become one
# work item per 32-value MX block that computes its 32 outputs in registers.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kSwigluAlpha = 1.702f0
const kSwigluLimit = 7.0f0
const MX_BLOCK = 32
const kE4M3Max = 448.0f0
const kE2M1Max = 6.0f0
const kE4M3MaxExp = 8
const kE2M1MaxExp = 2

# InDtype, OutQuant, XStore, XScale, BiasStore (reference.h enums)
const IN_FP32, IN_FP16, IN_BF16, IN_FP8, IN_MXFP8, IN_FP4, IN_MXFP4, IN_INVALID = 0:7
const OUT_NONE, OUT_FP8, OUT_MXFP4, OUT_INVALID = 0:3
const XS_F32, XS_F16, XS_BF16, XS_FP8, XS_FP4 = 0:4
const XSC_NONE, XSC_TENSOR, XSC_MX = 0:2
const BS_NONE, BS_F16, BS_BF16, BS_F32 = 0:3

const in_names = ["fp32", "fp16", "bf16", "fp8", "mxfp8", "fp4", "mxfp4", "invalid"]
const out_names = ["none", "fp8", "mxfp4", "invalid"]
parse_in_dtype(s) = (k = findfirst(==(s), in_names[1:7]); k === nothing ? IN_INVALID : k - 1)
parse_out_quant(s) = (k = findfirst(==(s), out_names[1:3]); k === nothing ? OUT_INVALID : k - 1)
parse_bias_store(s) = (k = findfirst(==(s), ["none", "fp16", "bf16", "fp32"]); k === nothing ? -1 : k - 1)
bias_store_name(b) = ("none", "fp16", "bf16", "fp32-accuracy")[b+1]
x_store_of(t) = t == IN_FP32 ? XS_F32 : t == IN_FP16 ? XS_F16 : t == IN_BF16 ? XS_BF16 :
                (t == IN_FP8 || t == IN_MXFP8) ? XS_FP8 : XS_FP4
x_scale_of(t) = (t == IN_MXFP8 || t == IN_MXFP4) ? XSC_MX : (t == IN_FP8 || t == IN_FP4) ? XSC_TENSOR : XSC_NONE
in_is_mx(t) = t == IN_MXFP8 || t == IN_MXFP4
in_elem_bits(t) = t == IN_FP32 ? 32 : (t == IN_FP16 || t == IN_BF16) ? 16 : (t == IN_FP8 || t == IN_MXFP8) ? 8 : 4
mx_blocks_per_row(rowLen) = (rowLen + MX_BLOCK - 1) ÷ MX_BLOCK
mxfp4_row_bytes(dim) = mx_blocks_per_row(dim) * (MX_BLOCK ÷ 2)

# ---------------------------------------------------------------------------
# Format codecs, shared by host packing and the kernel
# ---------------------------------------------------------------------------

@inline bf16_to_f32(h::UInt16) = reinterpret(Float32, UInt32(h) << 16)

# __float2bfloat16: round to nearest even (NaN kept quiet)
@inline function f32_to_bf16(x::Float32)
    u = reinterpret(UInt32, x)
    isnan(x) && return UInt16(((u >> 16) | 0x0040) & 0xffff)
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# cuda_fp8.hpp __nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3), the path
# __nv_cvt_float_to_fp8 takes below sm_89 (from f8cast-jacc, E4M3 only).
@inline function cvt_float_to_e4m3(x::Float32)
    xbits32 = reinterpret(UInt32, x)
    if (xbits32 & 0x7FFFFFFF) > 0x7F800000
        xbits32 = 0x7FFFFFFF  # canonical NaN
    end
    xbits = reinterpret(UInt64, Float64(reinterpret(Float32, xbits32)))
    EXP_BIAS = UInt16(7); SIG = UInt64(4); MANT_MASK = 0x07
    MINDENORM_O2 = 0x3F50000000000000; OVERFLOW = 0x407D000000000000
    MAXNORM = 0x7e; MINNORM = 0x3F90000000000000
    DP_INF_BITS = 0x7FF0000000000000
    HALF_ULP = UInt64(1) << (UInt64(53) - SIG - UInt64(1))
    sign = ((xbits >> 63) << 7) % UInt8
    exp = (((xbits >> 52) % UInt16) & 0x07FF - UInt16(1023) + EXP_BIAS) % UInt8
    mantissa = (xbits >> (UInt64(53) - SIG)) % UInt8 & MANT_MASK
    absx = xbits & 0x7FFFFFFFFFFFFFFF
    if absx <= MINDENORM_O2
        res = 0x00
    elseif absx > DP_INF_BITS
        res = 0x7f
    elseif absx > OVERFLOW
        res = MAXNORM
    elseif absx >= MINNORM
        res = (exp << ((SIG - UInt64(1)) & 7)) | mantissa
        round = xbits & ((HALF_ULP << 1) - UInt64(1))
        if round > HALF_ULP || (round == HALF_ULP && (mantissa & 0x01) != 0)
            res += 0x01
        end
    else
        shift = 0x01 - exp
        mantissa |= 0x01 << ((SIG - UInt64(1)) & 7)
        res = mantissa >> (shift & 7)
        round = (xbits | (UInt64(1) << 52)) & ((HALF_ULP << ((shift + 0x01) & 63)) - UInt64(1))
        h = HALF_ULP << (shift & 63)
        if round > h || (round == h && (res & 0x01) != 0)
            res += 0x01
        end
    end
    return res | sign
end

# E4M3 -> float (exact; what __nv_cvt_fp8x2_to_halfraw2 + __half2float give)
@inline function e4m3_to_f32(b::UInt8)
    s = UInt32(b & 0x80) << 24
    e = UInt32((b >> 3) & 0x0f)
    m = UInt32(b & 0x07)
    if e == 0x00000000
        return reinterpret(Float32, reinterpret(UInt32, Float32(m) * 0.001953125f0) | s)  # m * 2^-9
    elseif e == 0x0000000f && m == 0x00000007
        return reinterpret(Float32, 0x7fffffff | s)
    end
    return reinterpret(Float32, s | ((e + 0x00000078) << 23) | (m << 20))
end

const E2M1_LUT = (0.0f0, 0.5f0, 1.0f0, 1.5f0, 2.0f0, 3.0f0, 4.0f0, 6.0f0)

# main.cu's soft_e2m1_encode/decode (the same rounding as the native cvt and reference.h)
@inline function soft_e2m1_encode(x::Float32)
    sign = x < 0.0f0 ? 0x08 : 0x00
    a = abs(x)
    a > 5.0f0 && return sign | 0x07
    best = 0
    bestd = abs(a - E2M1_LUT[1])
    for i in 1:7
        d = abs(a - E2M1_LUT[i+1])
        if d < bestd || (d == bestd && i % 2 == 0)
            bestd = d
            best = i
        end
    end
    return sign | (best % UInt8)
end

@inline function soft_e2m1_decode(nibble::UInt8)
    m = E2M1_LUT[(nibble & 0x07) + 1]
    return (nibble & 0x08) != 0x00 ? -m : m
end

@inline fp4x2_pack(lo::Float32, hi::Float32) = soft_e2m1_encode(lo) | (soft_e2m1_encode(hi) << 4)
@inline fp4x2_unpack(byte::UInt8, hi::Bool) = soft_e2m1_decode(hi ? byte >> 4 : byte & 0x0f)

@inline function e8m0_decode(b::UInt8)
    return reinterpret(Float32, b != 0x00 ? UInt32(b) << 23 : 0x00400000)
end

# Round-toward-zero E8M0 encode of amax / 2^kE2M1MaxExp (main.cu's software path)
@inline function mxfp4_scale_byte(amax::Float32)
    !(amax > 0.0f0) && return 0x7f
    s = Int32((reinterpret(UInt32, amax) >> 23) & 0xff) - Int32(kE2M1MaxExp)
    return s < Int32(0) ? 0x00 : s > Int32(254) ? 0xfe : s % UInt8
end

# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

@inline function dev_sigmoid(x::Float32)
    if x >= 0.0f0
        return 1.0f0 / (1.0f0 + exp(-x))
    else
        ex = exp(x)
        return ex / (1.0f0 + ex)
    end
end

Base.@propagate_inbounds load_x(::Val{XS_F32}, X, i) = X[i+1]
Base.@propagate_inbounds load_x(::Val{XS_F16}, X, i) = Float32(X[i+1])
Base.@propagate_inbounds load_x(::Val{XS_BF16}, X, i) = bf16_to_f32(X[i+1])
Base.@propagate_inbounds load_x(::Val{XS_FP8}, X, i) = e4m3_to_f32(X[i+1])

# One adjacent gate/linear pair (i even), times its tensor or MX scale.
Base.@propagate_inbounds function load_x_pair(store::Val{S}, ::Val{SC}, X, xscales, xtscale::Float32,
                                              i::Int64, scaleIdx::Int64) where {S,SC}
    if S == XS_FP4
        packed = X[(i >> 1) + 1]
        px = fp4x2_unpack(packed, false)
        py = fp4x2_unpack(packed, true)
    elseif S == XS_F16 || S == XS_BF16  # X is the 16-bit storage viewed as UInt32 pairs
        w = X[(i >> 1) + 1]
        px = S == XS_F16 ? Float32(reinterpret(Float16, w % UInt16)) : bf16_to_f32(w % UInt16)
        py = S == XS_F16 ? Float32(reinterpret(Float16, (w >> 16) % UInt16)) : bf16_to_f32((w >> 16) % UInt16)
    else
        px = load_x(store, X, i)
        py = load_x(store, X, i + 1)
    end
    scale = 1.0f0
    if SC == XSC_TENSOR
        scale = xtscale
    elseif SC == XSC_MX
        scale = e8m0_decode(xscales[scaleIdx+1])
    end
    return px * scale, py * scale
end

Base.@propagate_inbounds load_bias(::Val{BS_NONE}, B, d) = 0.0f0
Base.@propagate_inbounds load_bias(::Val{BS_F16}, B, d) = Float32(B[d+1])
Base.@propagate_inbounds load_bias(::Val{BS_BF16}, B, d) = bf16_to_f32(B[d+1])
Base.@propagate_inbounds load_bias(::Val{BS_F32}, B, d) = B[d+1]

Base.@propagate_inbounds function swiglu_elem(store, scale::Val{SC}, bias, X, Xs, xScale, B,
                                              dim::Int64, xBlocksPerRow::Int64,
                                              alpha::Float32, limit::Float32,
                                              row::Int64, d::Int64) where {SC}
    index = row * dim + d
    xIndex = 2 * index
    scaleIdx = Int64(0)
    if SC == XSC_MX
        scaleIdx = dim % (MX_BLOCK ÷ 2) == 0 ? index ÷ (MX_BLOCK ÷ 2) :
                   row * xBlocksPerRow + (2 * d) ÷ MX_BLOCK
    end
    px, py = load_x_pair(store, scale, X, Xs, xScale, xIndex, scaleIdx)
    gate = px + load_bias(bias, B, 2 * d)
    linear = py + load_bias(bias, B, 2 * d + 1)
    gate = min(gate, limit)
    linear = min(max(linear, -limit), limit)
    return gate * dev_sigmoid(alpha * gate) * (linear + 1.0f0)
end

# FP32 / FP8 output: one work item per output element of CUDA's (row, 256-column tile) layout.
@inline function swiglu_kernel(i, store, scale, ::Val{OUT}, bias, X, Xs, xScale, B, Y, yScale,
                               dim::Int64, xBlocksPerRow::Int64, tilesPerRow::Int64,
                               alpha::Float32, limit::Float32) where {OUT}
    i0 = Int64(i) - 1
    tile, tx = divrem(i0, Int64(256))
    row, tc = divrem(tile, tilesPerRow)
    d = tc * 256 + tx
    if d < dim
        @inbounds y = swiglu_elem(store, scale, bias, X, Xs, xScale, B, dim, xBlocksPerRow,
                                  alpha, limit, row, d)
        if OUT == OUT_NONE
            @inbounds Y[row * dim + d + 1] = y
        else
            @inbounds Y[row * dim + d + 1] = cvt_float_to_e4m3(y / yScale)
        end
    end
    return nothing
end

# MXFP4 output: one work item per 32-value MX block (CUDA: one warp, shuffles for the amax and
# for pairing). Columns past dim contribute 0, as inactive lanes do.
@inline function swiglu_mxfp4_kernel(i, store, scale, bias, X, Xs, xScale, B, Y, Ys,
                                     dim::Int64, xBlocksPerRow::Int64, yBlocksPerRow::Int64,
                                     yRowStrideBytes::Int64, alpha::Float32, limit::Float32)
    row, blk = divrem(Int64(i) - 1, yBlocksPerRow)
    d0 = blk * MX_BLOCK
    ys = ntuple(Val(MX_BLOCK)) do k
        d = d0 + (k - 1)
        @inbounds d < dim ? swiglu_elem(store, scale, bias, X, Xs, xScale, B, dim, xBlocksPerRow,
                                         alpha, limit, row, d) : 0.0f0
    end
    amax = 0.0f0
    Base.Cartesian.@nexprs 32 k -> (amax = max(amax, abs(ys[k])))  # fmaxf; unrolled (no local-memory tuple)
    sb = mxfp4_scale_byte(amax)
    s = e8m0_decode(sb)
    @inbounds Ys[row * yBlocksPerRow + blk + 1] = sb
    Base.Cartesian.@nexprs 16 p -> begin
        dp = d0 + 2 * (p - 1)  # not `d`: that name is captured by the ntuple closure above
        if dp < dim
            @inbounds Y[row * yRowStrideBytes + (dp >> 1) + 1] = fp4x2_pack(ys[2p-1] / s, ys[2p] / s)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Host reference (reference.h)
# ---------------------------------------------------------------------------

expf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)
frexp_e(a::Float32) = frexp(a)[2]

# reference.h's round_to_fp16 is IEEE binary16 round-to-nearest-even with overflow to inf
# and inf/NaN passed through, which is what Float16(x) does.
round_to_fp16(x::Float32) = Float32(Float16(x))

function round_to_bf16(x::Float32)
    u = reinterpret(UInt32, x)
    ((u >> 23) & 0xff) == 0xff && return x
    lsb = (u >> 16) & 0x00000001
    return reinterpret(Float32, (u + 0x00007fff + lsb) & 0xffff0000)
end

function round_to_e4m3(x::Float32)
    x != x && return x
    a = abs(x)
    sign = x < 0.0f0 ? -1.0f0 : 1.0f0
    a >= kE4M3Max && return sign * kE4M3Max
    a == 0.0f0 && return x
    e = frexp_e(a) - 1
    e = max(e, -6)
    q = ldexp(1.0f0, e - 3)
    n = a / q
    fl = floor(n)
    frac = n - fl
    rn = frac > 0.5f0 ? fl + 1.0f0 : frac < 0.5f0 ? fl : (rem(fl, 2.0f0) == 0.0f0 ? fl : fl + 1.0f0)
    r = rn * q
    r > kE4M3Max && (r = kE4M3Max)
    return sign * r
end

function round_to_e2m1(x::Float32)
    a = abs(x)
    sign = x < 0.0f0 ? -1.0f0 : 1.0f0
    a > 5.0f0 && return sign * 6.0f0
    best = 0
    bestd = abs(a - E2M1_LUT[1])
    for i in 1:7
        d = abs(a - E2M1_LUT[i+1])
        if d < bestd || (d == bestd && i % 2 == 0)
            bestd = d
            best = i
        end
    end
    return sign * E2M1_LUT[best+1]
end

function e8m0_scale_byte(amax::Float32, elemMaxExp)
    !(amax > 0.0f0) && return 0x7f
    s = frexp_e(amax) - 1 - elemMaxExp + 127
    return UInt8(clamp(s, 0, 254))
end

e8m0_to_float(b::UInt8) = ldexp(1.0f0, Int(b) - 127)

function quantize_dequantize_input(dtype, inp, nelems, rowLen, out, scales)
    if dtype == IN_FP32
        copyto!(out, inp)
    elseif dtype == IN_FP16
        for i in 1:nelems; out[i] = round_to_fp16(inp[i]); end
    elseif dtype == IN_BF16
        for i in 1:nelems; out[i] = round_to_bf16(inp[i]); end
    elseif dtype == IN_FP8 || dtype == IN_FP4
        emax = dtype == IN_FP8 ? kE4M3Max : kE2M1Max
        amax = 0.0f0
        for i in 1:nelems
            a = abs(inp[i])
            a > amax && (amax = a)
        end
        s = amax > 0.0f0 ? amax / emax : 1.0f0
        for i in 1:nelems
            q = dtype == IN_FP8 ? round_to_e4m3(inp[i] / s) : round_to_e2m1(inp[i] / s)
            out[i] = q * s
        end
        return s
    elseif dtype == IN_MXFP8 || dtype == IN_MXFP4
        maxExp = dtype == IN_MXFP8 ? kE4M3MaxExp : kE2M1MaxExp
        bpr = mx_blocks_per_row(rowLen)
        nrows = rowLen > 0 ? nelems ÷ rowLen : 0
        for r in 0:nrows-1
            rowBeg = r * rowLen
            for b in 0:bpr-1
                beg = rowBeg + b * MX_BLOCK
                rowEnd = rowBeg + rowLen
                en = min(beg + MX_BLOCK, rowEnd)
                amax = 0.0f0
                for i in beg:en-1
                    a = abs(inp[i+1])
                    a > amax && (amax = a)
                end
                sb = e8m0_scale_byte(amax, maxExp)
                scales[r*bpr+b+1] = sb
                s = e8m0_to_float(sb)
                for i in beg:en-1
                    q = dtype == IN_MXFP8 ? round_to_e4m3(inp[i+1] / s) : round_to_e2m1(inp[i+1] / s)
                    out[i+1] = q * s
                end
            end
        end
    end
    return 1.0f0
end

function sigmoid(x::Float32)
    if x >= 0
        return 1.0f0 / (1.0f0 + expf(-x))
    else
        exp_x = expf(x)
        return exp_x / (1.0f0 + exp_x)
    end
end

function ComputeSwigluOAI(rows, dim, alpha, limit, Xdata, Bdata, Ydata)
    for i in 0:rows-1
        xOffset = i * 2 * dim
        yOffset = i * dim
        for d in 0:dim-1
            gate = Xdata[xOffset+2d+1] + Bdata[2d+1]
            linear = Xdata[xOffset+2d+2] + Bdata[2d+2]
            gate = min(gate, limit)
            linear = min(max(linear, -limit), limit)
            Ydata[yOffset+d+1] = gate * sigmoid(alpha * gate) * (linear + 1.0f0)
        end
    end
end

function quantize_dequantize_output(q, rows, dim, Ydata, scales)
    q == OUT_NONE && return
    if q == OUT_FP8
        n = rows * dim
        amax = 0.0f0
        for i in 1:n
            a = abs(Ydata[i])
            a > amax && (amax = a)
        end
        s = amax > 0.0f0 ? amax / kE4M3Max : 1.0f0
        for i in 1:n
            Ydata[i] = round_to_e4m3(Ydata[i] / s) * s
        end
        return
    end
    blocksPerRow = mx_blocks_per_row(dim)
    for i in 0:rows-1
        for b in 0:blocksPerRow-1
            beg = i * dim + b * MX_BLOCK
            rowEnd = i * dim + dim
            en = min(beg + MX_BLOCK, rowEnd)
            amax = 0.0f0
            for k in beg:en-1
                a = abs(Ydata[k+1])
                a > amax && (amax = a)
            end
            sb = e8m0_scale_byte(amax, kE2M1MaxExp)
            scales[i*blocksPerRow+b+1] = sb
            s = e8m0_to_float(sb)
            for k in beg:en-1
                Ydata[k+1] = round_to_e2m1(Ydata[k+1] / s) * s
            end
        end
    end
end

function allowed_error(q, ref::Float32, scale::Float32)
    q == OUT_NONE && return 0.0f0
    if q == OUT_MXFP4
        a = abs(ref / scale)
        a < 2.0f0 && return 0.5f0 * scale
        a < 4.0f0 && return 1.0f0 * scale
        return 2.0f0 * scale
    end
    a = abs(ref / scale)
    e = -6
    if a > 0.0f0
        e = max(frexp_e(a) - 1, -6)
    end
    return ldexp(1.0f0, e - 3) * scale
end

function self_test_rounding()
    cases = (("round_to_e4m3(1.0625)", round_to_e4m3(1.0625f0), 1.0f0),
             ("round_to_e4m3(1.1875)", round_to_e4m3(1.1875f0), 1.25f0),
             ("round_to_e4m3(1.09)", round_to_e4m3(1.09f0), 1.125f0),
             ("round_to_e4m3(1e30)", round_to_e4m3(1.0f30), kE4M3Max),
             ("round_to_e2m1(5.0)", round_to_e2m1(5.0f0), 4.0f0),
             ("round_to_e2m1(3.5)", round_to_e2m1(3.5f0), 4.0f0),
             ("round_to_e2m1(2.5)", round_to_e2m1(2.5f0), 2.0f0),
             ("round_to_e2m1(0.75)", round_to_e2m1(0.75f0), 1.0f0),
             ("round_to_e2m1(0.25)", round_to_e2m1(0.25f0), 0.0f0),
             ("round_to_e2m1(100)", round_to_e2m1(100.0f0), 6.0f0),
             ("round_to_e2m1(-5.0)", round_to_e2m1(-5.0f0), -4.0f0))
    for (what, got, want) in cases
        if got != want
            @printf(stderr, "reference.h self-test FAILED: %s = %g, expected %g\n", what, got, want)
            return false
        end
    end
    pinf = round_to_fp16(Inf32)
    qnan = round_to_fp16(NaN32)
    if !(pinf > 0.0f0) || !(pinf == pinf * 2.0f0) || qnan == qnan
        @printf(stderr, "reference.h self-test FAILED: round_to_fp16 inf/NaN (+inf -> %g, NaN -> %g)\n", pinf, qnan)
        return false
    end
    return true
end

const bnd = (0.25f0, 0.75f0, 1.25f0, 1.75f0, 2.5f0, 3.5f0, 5.0f0)
const bstep = (0.5f0, 0.5f0, 0.5f0, 0.5f0, 1.0f0, 1.0f0, 2.0f0)

function near_rounding_boundary(q, pre::Float32, scale::Float32)
    q == OUT_NONE && return false
    kBoundaryQuanta = 1.0f-3
    a = abs(pre / scale)
    if q == OUT_MXFP4
        for i in 1:7
            abs(a - bnd[i]) <= kBoundaryQuanta * bstep[i] && return true
        end
        return false
    end
    e = -6
    if a > 0.0f0
        e = max(frexp_e(a) - 1, -6)
    end
    qs = ldexp(1.0f0, e - 3)
    n = a / qs
    return abs(n - floor(n) - 0.5f0) <= kBoundaryQuanta
end

function values_match(dev::Float32, ref::Float32, ref_prequant::Float32, q, scale::Float32, tol::Float32)
    diff = abs(dev - ref)
    diff <= tol && return true
    q == OUT_NONE && return false
    return near_rounding_boundary(q, ref_prequant, scale) && diff <= tol + allowed_error(q, ref, scale)
end

# ---------------------------------------------------------------------------
# Host packing
# ---------------------------------------------------------------------------

function pack_input(dtype, xq, n, rowLen, scales, tscale)
    store = x_store_of(dtype)
    sc = x_scale_of(dtype)
    bpr = mx_blocks_per_row(rowLen)
    scale_at(i) = sc == XSC_MX ? e8m0_decode(scales[(i ÷ rowLen) * bpr + (i % rowLen) ÷ MX_BLOCK + 1]) : tscale
    if store == XS_FP4
        p = Vector{UInt8}(undef, (n + 1) ÷ 2)
        for j in 0:n÷2-1
            i = 2j
            s = scale_at(i)
            p[j+1] = fp4x2_pack(xq[i+1] / s, xq[i+2] / s)
        end
        return p
    elseif store == XS_F32
        return copy(xq)
    elseif store == XS_F16
        return Float16.(xq)
    elseif store == XS_BF16
        return UInt16[f32_to_bf16(v) for v in xq]
    else
        return UInt8[cvt_float_to_e4m3(xq[i+1] / scale_at(i)) for i in 0:n-1]
    end
end

# Packs the bias and replaces the values with what the device decodes.
function pack_bias(bias, values)
    if bias == BS_NONE
        fill!(values, 0.0f0)
        return zeros(Float32, 1)  # unused
    elseif bias == BS_F16
        packed = Float16.(values)
        values .= Float32.(packed)
        return packed
    elseif bias == BS_BF16
        packed = f32_to_bf16.(values)
        values .= bf16_to_f32.(packed)
        return packed
    end
    return copy(values)
end

function unpack_output(q, rows, dim, blocksPerRow, src, yscales, youtscale)
    n = rows * dim
    q == OUT_NONE && return src
    if q == OUT_FP8
        return Float32[e4m3_to_f32(src[i]) * youtscale for i in 1:n]
    end
    Y = Vector{Float32}(undef, n)
    rowBytes = mxfp4_row_bytes(dim)
    for i in 0:rows-1, b in 0:blocksPerRow-1
        s = e8m0_decode(yscales[i*blocksPerRow+b+1])
        d0 = b * MX_BLOCK
        nk = d0 + MX_BLOCK < dim ? MX_BLOCK : dim - d0
        base = i * rowBytes + b * (MX_BLOCK ÷ 2)
        for k in 0:nk-1
            Y[i*dim+d0+k+1] = fp4x2_unpack(src[base+k÷2+1], (k & 1) == 1) * s
        end
    end
    return Y
end

function usage()
    @printf("Usage: %s <number of rows> <last dimension> <repeat> [in_dtype] [out_quant] [bias_dtype]\n", PROGRAM_FILE)
    @printf("  in_dtype  : fp32 fp16 bf16 fp8 mxfp8 fp4 mxfp4 (default fp32)\n")
    @printf("  out_quant : none fp8 mxfp4 (default none)\n")
    @printf("  bias_dtype: none fp16 bf16 fp32 (default none; fp32 is accuracy-only)\n")
end

function timed(launch, repeat)
    return Int(elapsed_ns(() -> for _ in 1:repeat
                              launch()
                          end))
end

function main(args)
    if length(args) < 3 || length(args) > 6
        usage()
        exit(1)
    end
    rows = parse(Int, args[1])
    dim = parse(Int, args[2])
    repeat = parse(Int, args[3])
    if rows <= 0 || dim <= 0
        @printf(stderr, "Error: rows and dimension must be positive (got %d and %d)\n", rows, dim)
        exit(1)
    end
    if repeat <= 0
        @printf(stderr, "Error: repeat count must be positive (got %d)\n", repeat)
        exit(1)
    end
    self_test_rounding() || exit(1)

    indt = length(args) > 3 ? parse_in_dtype(args[4]) : IN_FP32
    if indt == IN_INVALID
        @printf(stderr, "Error: invalid input dtype '%s' (valid: fp32 fp16 bf16 fp8 mxfp8 fp4 mxfp4)\n", args[4])
        exit(1)
    end
    oq = length(args) > 4 ? parse_out_quant(args[5]) : OUT_NONE
    if oq == OUT_INVALID
        @printf(stderr, "Error: invalid output quantization '%s' (valid: none fp8 mxfp4)\n", args[5])
        exit(1)
    end
    bias = length(args) > 5 ? parse_bias_store(args[6]) : BS_NONE
    if bias < BS_NONE || bias > BS_F32
        @printf(stderr, "Error: invalid bias dtype '%s' (valid: none fp16 bf16 fp32)\n", args[6])
        exit(1)
    end

    @printf("Shape of input tensor: ( %d %d )  in=%s out=%s bias=%s\n",
            rows, 2 * dim, in_names[indt+1], out_names[oq+1], bias_store_name(bias))

    y_nelems = rows * dim
    x_nelems = y_nelems * 2
    b_nelems = 2 * dim
    x_rowlen = b_nelems
    x_bpr = mx_blocks_per_row(x_rowlen)
    x_nscales = in_is_mx(indt) ? rows * x_bpr : 0
    blocksPerRow = mx_blocks_per_row(dim)
    y_row_bytes = mxfp4_row_bytes(dim)
    y_nscales = oq == OUT_MXFP4 ? rows * blocksPerRow : 0

    g = MinStdRand0(123)
    X = Vector{Float32}(undef, x_nelems)
    for i in 1:x_nelems
        X[i] = uniform_float(g, -12.0f0, 12.0f0)
    end
    B = Vector{Float32}(undef, b_nelems)
    for i in 1:b_nelems
        B[i] = uniform_float(g, -12.0f0, 12.0f0)
    end
    Bp = pack_bias(bias, B)

    Xq = Vector{Float32}(undef, x_nelems)
    Xs = zeros(UInt8, max(x_nscales, 1))
    xtscale = quantize_dequantize_input(indt, X, x_nelems, x_rowlen, Xq, Xs)
    Xp = pack_input(indt, Xq, x_nelems, x_rowlen, Xs, xtscale)

    # one 32-bit load per gate/linear pair for 16-bit storage (CUDA: two 16-bit loads)
    d_X = JACC.array(eltype(Xp) <: Union{Float16,UInt16} ? reinterpret(UInt32, Xp) : Xp)
    d_B = JACC.array(Bp)
    d_Xs = JACC.array(Xs)
    d_Y = oq == OUT_NONE ? JACC.array(Float32, y_nelems) :
          oq == OUT_FP8 ? JACC.array(UInt8, y_nelems) : JACC.array(UInt8, rows * y_row_bytes)
    d_Ys = JACC.array(UInt8, max(y_nscales, 1))

    Y_ref = Vector{Float32}(undef, y_nelems)
    ComputeSwigluOAI(rows, dim, kSwigluAlpha, kSwigluLimit, Xq, B, Y_ref)

    youtscale = 1.0f0
    if oq == OUT_FP8
        amax = 0.0f0
        for i in 1:y_nelems
            a = abs(Y_ref[i])
            a > amax && (amax = a)
        end
        youtscale = amax > 0.0f0 ? amax / kE4M3Max : 1.0f0
    end

    Y_pre = copy(Y_ref)
    Ys_ref = zeros(UInt8, max(y_nscales, 1))
    quantize_dequantize_output(oq, rows, dim, Y_ref, Ys_ref)

    block_size = 256
    tilesPerRow = (dim + block_size - 1) ÷ block_size
    totalTiles = rows * tilesPerRow
    vs, vsc, vb = Val(x_store_of(indt)), Val(x_scale_of(indt)), Val(bias)
    launch = if oq == OUT_MXFP4
        () -> JACC.parallel_for(range = rows * blocksPerRow, f = swiglu_mxfp4_kernel,
                                args = (vs, vsc, vb, d_X, d_Xs, xtscale, d_B, d_Y, d_Ys,
                                        Int64(dim), Int64(x_bpr), Int64(blocksPerRow),
                                        Int64(y_row_bytes), kSwigluAlpha, kSwigluLimit),
                                sync = false, shmem_size = 0)
    else
        () -> JACC.parallel_for(range = totalTiles * block_size, f = swiglu_kernel,
                                args = (vs, vsc, Val(oq), vb, d_X, d_Xs, xtscale, d_B, d_Y, youtscale,
                                        Int64(dim), Int64(x_bpr), Int64(tilesPerRow),
                                        kSwigluAlpha, kSwigluLimit),
                                sync = false, threads = block_size, shmem_size = 0)
    end

    # check correctness before benchmarking
    launch()
    Yp = Array(d_Y)
    Ys = Array(d_Ys)
    Y = unpack_output(oq, rows, dim, blocksPerRow, Yp, Ys, youtscale)

    tol = 1.0f-3
    ok = true
    maxdiff = 0.0f0
    worst = 0
    for i in 0:y_nelems-1
        scale = youtscale
        if oq == OUT_MXFP4
            r = i ÷ dim
            b = (i - r * dim) ÷ MX_BLOCK
            scale = e8m0_to_float(Ys_ref[r*blocksPerRow+b+1])
        end
        diff = abs(Y[i+1] - Y_ref[i+1])
        if diff > maxdiff
            maxdiff = diff
            worst = i
        end
        values_match(Y[i+1], Y_ref[i+1], Y_pre[i+1], oq, scale, tol) || (ok = false)
    end
    println(ok ? "PASS" : "FAIL")
    if !ok
        scale_mismatch = count(k -> Ys[k] != Ys_ref[k], 1:y_nscales)
        @printf(stderr, "  max |device - reference| = %g at %d (device %g, reference %g, tol %g)\n",
                maxdiff, worst, Y[worst+1], Y_ref[worst+1], tol)
        y_nscales > 0 && @printf(stderr, "  mismatching e8m0 output scales: %d of %d\n", scale_mismatch, y_nscales)
    end

    if bias == BS_F32
        println("FP32 bias is accuracy-only; performance timing skipped.")
    else
        timed(launch, 0)  # compile the timed closure
        t = timed(launch, repeat)
        @printf("Average execution time of SwiGLU (OAI) kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    end
end

main(ARGS)
