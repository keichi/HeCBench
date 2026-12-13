# addBiasQKV: FP8 (E4M3) QKV tensor -> bf16 math (scale, add bias, scale) -> FP8, transposed
# from [word, 3, head, size] to [word, head, 3, size]. Ported from addBiasQKV-cuda.
# One work item per CUDA thread (4 fp8 values, loaded and stored as one UInt32).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---------------------------------------------------------------- device conversions
@inline bf16_to_f32(h::UInt16) = reinterpret(Float32, UInt32(h) << 16)

# __float2bfloat16_rn (round to nearest even; NaN kept quiet)
@inline function f32_to_bf16_rn(x::Float32)
    u = reinterpret(UInt32, x)
    (u & 0x7fffffff) > 0x7f800000 && return ((u >> 16) | 0x00000040) % UInt16
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# bf16 a + b rounded once (fma.rn.bf16x2 in __hadd2): TwoSum gives the exact error of the
# Float32 sum; round to odd into Float32, then to nearest even (24 >= 8 + 2 bits).
@inline function bf16_add_rn(a::Float32, b::Float32)
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    u = reinterpret(UInt32, s)
    if e != 0.0f0 && !isinf(s)  # Float32 overflow is bf16 overflow too
        (e < 0.0f0) != (s < 0.0f0) && (u -= 0x00000001)  # s rounded away from zero: step back
        u |= 0x00000001                                     # sticky bit
    end
    return f32_to_bf16_rn(reinterpret(Float32, u))
end

# cuda_fp8.hpp __nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3), the path the
# bf16 -> fp8 conversion takes below sm_89 (from swiglu-oai-jacc / f8cast-jacc).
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

# E4M3 -> float (exact; what (float)__nv_fp8_e4m3 gives)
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

# hmul2(hadd2(hmul2(v, in_s), bias), out_s) on one bf16 lane; then fp8 (SATFINITE)
@inline function qkv_lane(b::UInt8, bias::UInt16, ins::UInt16, outs::UInt16)
    v = e4m3_to_f32(b)  # exact in bf16, so __nv_bfloat162(float, float) is the identity here
    v = f32_to_bf16_rn(v * bf16_to_f32(ins))  # bf16 products are exact in Float32
    v = bf16_add_rn(bf16_to_f32(v), bf16_to_f32(bias))
    v = f32_to_bf16_rn(bf16_to_f32(v) * bf16_to_f32(outs))
    return UInt32(cvt_float_to_e4m3(bf16_to_f32(v)))
end

# CUDA block (size/4, head, 3), grid = words: src_id is the linear thread id t in the block.
@inline function add_qkv_bias_kernel(i, tgt, src, bias, input_scale::Float32, output_scale::Float32,
                                     ::Val{SD4}, ::Val{HN}) where {SD4, HN}
    # sizes as constants (main's fixed 768 / 12): the divisions below become multiplies
    size_div_4 = Int32(SD4)
    head_num = Int32(HN)
    hidden_div_4 = head_num * size_div_4
    bt = Int32(3) * hidden_div_4
    w, t = divrem((i - 1) % Int32, bt)
    z, r = divrem(t, hidden_div_4)
    y, x = divrem(r, size_div_4)
    src_id = t
    @inbounds s4 = src[w * bt + src_id + 1]
    @inbounds b01 = bias[src_id * Int32(2) + 1]
    @inbounds b23 = bias[src_id * Int32(2) + 2]
    ins = f32_to_bf16_rn(input_scale)
    outs = f32_to_bf16_rn(output_scale)
    o = qkv_lane(s4 % UInt8, b01 % UInt16, ins, outs) |
        (qkv_lane((s4 >> 8) % UInt8, (b01 >> 16) % UInt16, ins, outs) << 8) |
        (qkv_lane((s4 >> 16) % UInt8, b23 % UInt16, ins, outs) << 16) |
        (qkv_lane((s4 >> 24) % UInt8, (b23 >> 16) % UInt16, ins, outs) << 24)
    @inbounds tgt[w * bt + (y * Int32(3) * size_div_4 + z * size_div_4) + x + 1] = o
    return nothing
end

# ---------------------------------------------------------------- reference.h (host)
module RefImpl
h_bf16_to_f32(h::UInt16) = reinterpret(Float32, UInt32(h) << 16)
function f32_to_bf16(f::Float32)
    x = reinterpret(UInt32, f)
    if ((x >> 23) & 0xff) == 0xff && (x & 0x7fffff) != 0
        return ((x >> 16) | 0x00000040) % UInt16
    end
    rounding_bias = ((x >> 16) & 0x00000001) + 0x00007fff
    x += rounding_bias
    return (x >> 16) % UInt16
end
bf16_round(f::Float32) = h_bf16_to_f32(f32_to_bf16(f))

function fp8_e4m3_to_f32(v::UInt8, fnuz::Bool)
    bias = fnuz ? 8 : 7
    sign = (v >> 7) & 0x01
    exp = (v >> 3) & 0x0f
    mant = v & 0x07
    if fnuz
        v == 0x80 && return NaN32
    else
        (exp == 0x0f && mant == 0x07) && return NaN32
    end
    sgn = sign != 0 ? -1.0f0 : 1.0f0
    exp == 0x00 && return sgn * ldexp(Float32(mant), 1 - bias - 3)
    return sgn * ldexp(Float32(8 + mant), Int(exp) - bias - 3)
end

function round_to_even(x::Float32)
    fl = floor(x)
    diff = x - fl
    i = unsafe_trunc(UInt32, fl)
    diff < 0.5f0 && return i
    diff > 0.5f0 && return i + 0x00000001
    return (i & 0x00000001) != 0 ? i + 0x00000001 : i
end

function f32_to_fp8_e4m3(f::Float32, fnuz::Bool)
    bias = fnuz ? 8 : 7
    sign = (reinterpret(UInt32, f) >> 31) & 0x00000001
    af = abs(f)
    if isnan(f) || isinf(f)
        fnuz && return 0x80
        return ((sign << 7) | 0x0000007f) % UInt8
    end
    af == 0.0f0 && return fnuz ? 0x00 : (sign << 7) % UInt8
    max_normal = fnuz ? 240.0f0 : 448.0f0
    m, e = frexp(af)
    biased = (e - 1) + bias
    frac = m * 2.0f0
    if biased <= 0
        step = ldexp(1.0f0, 1 - bias - 3)
        q = round_to_even(af / step)
        q == 0 && return fnuz ? 0x00 : (sign << 7) % UInt8
        q >= 8 && return ((sign << 7) | (UInt32(1) << 3) | ((q - 0x00000008) & 0x00000007)) % UInt8
        return ((sign << 7) | q) % UInt8
    end
    q = round_to_even((frac - 1.0f0) * 8.0f0)
    if q == 8
        q = 0x00000000; biased += 1
    end
    if fnuz
        (biased > 15 || af > max_normal) && return ((sign << 7) | 0x0000007f) % UInt8
    else
        (biased > 15 || (biased == 15 && q >= 7) || af > max_normal) &&
            return ((sign << 7) | 0x0000007e) % UInt8
    end
    return ((sign << 7) | (UInt32(biased) << 3) | (q & 0x00000007)) % UInt8
end

function addBiasQKV_reference(out, src, bias, input_scale, output_scale,
                              valid_word_num, head_num, size_per_head, hidden_unit, fnuz)
    in_s = h_bf16_to_f32(f32_to_bf16(input_scale))
    out_s = h_bf16_to_f32(f32_to_bf16(output_scale))
    Threads.@threads for w in 0:valid_word_num-1
        for c in 0:2, h in 0:head_num-1, i in 0:size_per_head-1
            src_idx = w * 3 * hidden_unit + c * hidden_unit + h * size_per_head + i
            bias_idx = c * hidden_unit + h * size_per_head + i
            tgt_idx = w * 3 * hidden_unit + h * (3 * size_per_head) + c * size_per_head + i
            v = bf16_round(fp8_e4m3_to_f32(src[src_idx+1], fnuz))
            v = bf16_round(v * in_s)
            v = bf16_round(v + h_bf16_to_f32(bias[bias_idx+1]))
            v = bf16_round(v * out_s)
            out[tgt_idx+1] = f32_to_fp8_e4m3(v, fnuz)
        end
    end
end
end # module RefImpl

function addBias(batch_size, seq_len, hidden_units, head_num, repeat)
    m = batch_size * seq_len
    size_per_head = hidden_units ÷ head_num
    bias_size = 3 * hidden_units
    fnuz = false
    total = m * 3 * hidden_units

    h_src = Vector{UInt8}(undef, total)
    h_bias = Vector{UInt16}(undef, bias_size)
    h_out = Vector{UInt8}(undef, total)
    h_ref = Vector{UInt8}(undef, total)

    rng = MT19937(123)
    for i in 1:total
        h_src[i] = RefImpl.f32_to_fp8_e4m3(uniform_float(rng, -2.0f0, 2.0f0), fnuz)
    end
    for i in 1:bias_size
        h_bias[i] = RefImpl.f32_to_bf16(uniform_float(rng, -2.0f0, 2.0f0))
    end

    input_scale = 0.5f0
    output_scale = 1.25f0

    qkv_buf = JACC.array(collect(reinterpret(UInt32, h_src)))
    q_buf = JACC.array(UInt32, total ÷ 4)
    bias = JACC.array(collect(reinterpret(UInt32, h_bias)))

    nitems = m * (size_per_head ÷ 4) * head_num * 3
    launch() = JACC.parallel_for(range = nitems, f = add_qkv_bias_kernel,
                                 args = (q_buf, qkv_buf, bias, input_scale, output_scale,
                                         Val(size_per_head ÷ 4), Val(head_num)),
                                 sync = false, threads = (size_per_head ÷ 4) * head_num * 3,
                                 shmem_size = 0)

    # warmup
    for _ in 1:repeat
        launch()
    end

    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of the kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_out, reinterpret(UInt8, Array(q_buf)))

    RefImpl.addBiasQKV_reference(h_ref, h_src, h_bias, input_scale, output_scale,
                             m, head_num, size_per_head, hidden_units, fnuz)

    mismatches = 0
    for i in 1:total
        h_out[i] != h_ref[i] && (mismatches += 1)
    end
    println(mismatches == 0 ? "PASS" : "FAIL")
end

function main(args)
    batch_size = 8
    seq_len = 1024
    hidden_units = 768
    head_num = 12
    repeat = 1000
    addBias(batch_size, seq_len, hidden_units, head_num, repeat)
end

main(ARGS)
