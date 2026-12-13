# mxfp4: simulated quantize-dequantize of fp16 / bf16 values to MXFP4 (E2M1 values, one shared
# E8M0 scale per 32 values). Ported from mxfp4-cuda.
# CUDA's 32-lane __shfl_xor max becomes: each work item owns 8 consecutive values (one 16-byte
# vector) and reads its whole 32-value group (4 vectors, shared through L1 with the group's other
# 3 work items), so stores stay coalesced. Values are kept as raw UInt16 bits.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const V8 = NTuple{8, VecElement{UInt16}}  # 16-byte vector loads/stores

# Format parameters (common.h): mantissa bits, exponent bits, bias; FLOAT4: 1 mantissa bit, bias 1
struct Half end
struct BF16 end
mbits(::Half) = 10; ebits(::Half) = 5; ebias(::Half) = 15
mbits(::BF16) = 7;  ebits(::BF16) = 8; ebias(::BF16) = 127
val_to_add(T) = UInt16(1 << (mbits(T) - 1 - 1))
sign_exp_mask(T) = UInt16(((1 << (ebits(T) + 1)) - 1) << mbits(T))

to_f32(::Half, h::UInt16) = Float32(reinterpret(Float16, h))
to_f32(::BF16, h::UInt16) = reinterpret(Float32, UInt32(h) << 16)
from_f32(::Half, x::Float32) = reinterpret(UInt16, Float16(x))  # __float2half: round to nearest even
function from_f32(::BF16, x::Float32)                            # __float2bfloat16: same
    u = reinterpret(UInt32, x)
    (u & 0x7fffffff) > 0x7f800000 && return ((u >> 16) | 0x00000040) % UInt16
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# fp16_to_fp4_simulate on the raw bits (C promotes every uint16_t/int16_t to int; all
# intermediates are non-negative, so Int32 math with the original's truncations is exact).
@inline function fp4_simulate(T, val_view::UInt16)
    mb = Int32(mbits(T)); eb = Int32(ebits(T)); bias = Int32(ebias(T))
    v = Int32(val_view)
    exp = (v >> mb) & ((Int32(1) << eb) - Int32(1))
    sign = (v >> (mb + eb)) & Int32(1)
    mantissa_last = (v >> (mb - Int32(1))) & Int32(1)
    new_exp = (exp - bias) + Int32(1)                      # int16; |value| small, no wrap
    exp_shift = (new_exp <= 0) * (Int32(1) - new_exp)
    tail_bits = min(Int32(16), mb - Int32(1) + exp_shift)
    mantissa_plus_one = v & ((Int32(1) << (mb + Int32(1))) - Int32(1))
    half = (Int32(1) << ((tail_bits - Int32(1)) & Int32(31))) & Int32(0xffff)
    tail = mantissa_plus_one & ((Int32(1) << (tail_bits & Int32(31))) - Int32(1))
    round_close = tail < half
    round_away = tail > half
    tie = tail == half
    new_mantissa_close = (new_exp > 0) * mantissa_last
    new_exp_close = exp
    new_mantissa_away = Int32((new_exp > 0) && (mantissa_last == 0))
    new_exp_away = exp + Int32((new_exp <= 0) || (mantissa_last == 1))
    new_exp_tie = (exp > (bias - Int32(2))) * (exp + Int32(mantissa_last == 1))
    new_exp = round_away * new_exp_away + round_close * new_exp_close + tie * new_exp_tie
    new_mantissa = round_away * new_mantissa_away + round_close * new_mantissa_close
    new_mantissa = new_mantissa + (new_exp > (Int32(2) + bias)) * (new_mantissa == 0)
    new_exp = (new_exp >= (bias - Int32(2))) * max(bias - Int32(2), min(new_exp, bias + Int32(2)))
    return ((sign << 15) + (new_exp << mb) + (new_mantissa << (mb - Int32(1)))) % UInt16
end

# floor(log2(block_max)) converted with __half2int_rn / __bfloat162int_rn: block_max has a zero
# mantissa after the masking, so log2 is exact; 0 -> -inf -> INT_MIN, inf -> INT_MAX, a set sign
# bit (only through a carry from 0x7fff) gives -0 (-inf) or NaN (0).
@inline function floor_log2_int(T, b::UInt16)
    e = Int32(b >> mbits(T)) & ((Int32(1) << ebits(T)) - Int32(1))
    (b & 0x7fff) == 0x0000 && return typemin(Int32)
    (b & 0x8000) != 0x0000 && return Int32(0)
    e == (Int32(1) << ebits(T)) - Int32(1) && return typemax(Int32)
    return e - Int32(ebias(T))
end

@inline function qdq_one(T, elem::UInt16, scale::UInt16, scalef::Float32)
    q = from_f32(T, to_f32(T, elem) / scalef)  # __hdiv, correctly rounded
    q4 = fp4_simulate(T, q)
    return from_f32(T, to_f32(T, q4) * scalef)  # __hmul (the product is exact in Float32)
end

@inline function qdq_mxfp4_kernel(i, T, inp, out)
    g = ((i - 1) % Int32) >> Int32(2)   # 32-value group
    @inbounds a0 = inp[g * Int32(4) + Int32(1)]
    @inbounds a1 = inp[g * Int32(4) + Int32(2)]
    @inbounds a2 = inp[g * Int32(4) + Int32(3)]
    @inbounds a3 = inp[g * Int32(4) + Int32(4)]
    # __habs then __hmax: for non-negative halves/bf16s the max value is the max bit pattern
    m = 0x0000
    for a in (a0, a1, a2, a3), k in 1:8
        m = max(m, a[k].value & 0x7fff)
    end
    bm = (m + val_to_add(T)) & sign_exp_mask(T)
    l = floor_log2_int(T, bm) - Int32(2)        # wraps like CUDA's int arithmetic
    scale_exp = max(Int32(0), Int32(127) + min(l, Int32(127))) % UInt8
    # powf(2.f, scale_exp - 127), exact: 2^-127 is the subnormal 0x00400000
    scalef = reinterpret(Float32, scale_exp == 0x00 ? 0x00400000 : UInt32(scale_exp) << 23)
    scale = from_f32(T, scalef)
    sf = to_f32(T, scale)
    @inbounds own = inp[i]
    r = ntuple(k -> VecElement(qdq_one(T, own[k].value, scale, sf)), Val(8))
    @inbounds out[i] = r
    return nothing
end

# verify.h
function verify(T, src, dst, numel)
    ok = true
    for i in 1:numel
        s = to_f32(T, src[i]); d = to_f32(T, dst[i])
        bad = if s == 0.25f0
            d != 0.0f0
        elseif s == 0.75f0 || s == 1.25f0
            d != 1.0f0
        elseif s == 1.75f0 || s == 2.5f0
            d != 2.0f0
        elseif s == 3.5f0 || s == 5.0f0
            d != 4.0f0
        elseif s > 0.5f0 && s < 0.75f0
            d != 0.5f0
        elseif s > 0.0f0 && s < 0.25f0
            d != 0.0f0
        elseif s > 0.25f0 && s < 0.5f0
            d != 0.5f0
        elseif s > 0.75f0 && s < 1.0f0
            d != 1.0f0
        elseif s < -0.5f0 && s > -0.75f0
            d != -0.5f0
        elseif s < 0.0f0 && s > -0.25f0
            d != -0.0f0
        elseif s < -0.25f0 && s > -0.5f0
            d != -0.5f0
        elseif s < -0.75f0 && s > -1.0f0
            d != -1.0f0
        else
            abs(s - d) > 1.0f-3
        end
        if bad
            @printf("%f %f\n", s, d)
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function mxfp4(T, y, a, numel, niters)
    if numel % 128 != 0 && numel % 64 != 0
        print("Expected qdq_mxfp4 input number of elements to be a multiple of 64, but it is not!")
        return
    end
    launch() = JACC.parallel_for(range = numel ÷ 8, f = qdq_mxfp4_kernel, args = (T, a, y),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none)
    t = elapsed_ns() do
        for _ in 1:niters
            launch()
        end
    end
    us = Int64(t ÷ 1000)
    time = (us ÷ niters) / 1.0e6   # integer microseconds / niters, as the original
    size = 2.0 * 2 * numel / 1.0e9
    @printf("size(GB):%.2f, average time(sec):%f, Bandwidth (GB/sec):%f\n", size, time, size / time)
end

function mxfp4_sim(T, numel, niters)
    T isa Half ? @printf("\nSimulate conversion between FP16 and FP4\n") :
                 @printf("\nSimulate conversion between BF16 and FP4\n")
    src = Vector{UInt16}(undef, numel)
    v = Float32[0.0, 0.5, 1.0, 1.5, 2, 3, 4,
                -0.0, -0.5, -1.0, -1.5, -2, -3, -4,
                0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5,
                0.1, 0.3, 0.4, 0.6, 0.9,
                -0.1, -0.3, -0.4, -0.6, -0.9]
    vb = [from_f32(T, x) for x in v]
    six = from_f32(T, 6.0f0); msix = from_f32(T, -6.0f0)
    g = CRand(123)
    for i in 0:(numel ÷ 32 - 1)
        for j in i*32:(i+1)*32-1
            src[j+1] = vb[crand(g) % length(v) + 1]
        end
        r = crand(g) % 32
        src[i*32 + r + 1] = r < 16 ? six : msix
    end

    d_src = JACC.array(reinterpret(V8, src))
    d_dst = JACC.array(V8, numel ÷ 8)
    mxfp4(T, d_dst, d_src, numel, niters)
    dst = collect(reinterpret(UInt16, Array(d_dst)))
    verify(T, src, dst, numel)
    finalize(d_src); finalize(d_dst)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    numel = parse(Int32, args[1])
    niters = parse(Int32, args[2])
    # shortcut: 8 values per work item, so numel must be a multiple of 32 (the original's groups)
    numel % 32 == 0 || (println(stderr, "numel must be a multiple of 32"); exit(1))
    mxfp4_sim(Half(), Int(numel), Int(niters))
    mxfp4_sim(BF16(), Int(numel), Int(niters))
end

main(ARGS)
