# f8cast: float -> fp8 (E4M3, E5M2) conversion, a bit-manipulation reference
# (PyTorch) and the CUDA intrinsic __nv_cvt_float_to_fp8(x, __NV_SATFINITE, ...).
# Ported from f8cast-cuda. Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# torch/headeronly/util: fp8e5m2_from_fp32_value
@inline function fp8e5m2_from_fp32_value(f::Float32)
    fp32_inf = UInt32(255) << 23
    fp8_max = UInt32(143) << 23
    denorm_mask = UInt32(134) << 23
    f_bits = reinterpret(UInt32, f)
    sign = f_bits & 0x80000000
    f_bits ⊻= sign
    if f_bits >= fp8_max
        result = f_bits > fp32_inf ? 0x7f : 0x7c
    elseif f_bits < (UInt32(113) << 23)
        f_bits = reinterpret(UInt32, reinterpret(Float32, f_bits) + reinterpret(Float32, denorm_mask))
        result = (f_bits - denorm_mask) % UInt8
    else
        mant_odd = (f_bits >> 21) & UInt32(1)
        f_bits += ((UInt32(15) - UInt32(127)) << 23) + 0xFFFFF   # wraps as in C
        f_bits += mant_odd
        result = (f_bits >> 21) % UInt8
    end
    return result | (sign >> 24) % UInt8
end

# torch/headeronly/util: fp8e4m3fn_from_fp32_value
@inline function fp8e4m3fn_from_fp32_value(f::Float32)
    fp8_max = UInt32(1087) << 20
    denorm_mask = UInt32(141) << 23
    f_bits = reinterpret(UInt32, f)
    sign = f_bits & 0x80000000
    f_bits ⊻= sign
    if f_bits >= fp8_max
        result = 0x7f
    elseif f_bits < (UInt32(121) << 23)
        f_bits = reinterpret(UInt32, reinterpret(Float32, f_bits) + reinterpret(Float32, denorm_mask))
        result = (f_bits - denorm_mask) % UInt8
    else
        mant_odd = (f_bits >> 20) & UInt32(1)
        f_bits += ((UInt32(7) - UInt32(127)) << 23) + 0x7FFFF
        f_bits += mant_odd
        result = (f_bits >> 20) % UInt8
    end
    return result | (sign >> 24) % UInt8
end

# cuda_fp8.hpp __nv_cvt_double_to_fp8(x, __NV_SATFINITE, E4M3/E5M2), the path
# __nv_cvt_float_to_fp8 takes below sm_89 (no cvt.rn.satfinite.e4m3x2 here).
@inline function cvt_double_to_fp8_satfinite(x::Float64, ::Val{E4M3}) where {E4M3}
    xbits = reinterpret(UInt64, x)
    if E4M3
        EXP_BIAS = UInt16(7); SIG = UInt64(4); MANT_MASK = 0x07
        MINDENORM_O2 = 0x3F50000000000000; OVERFLOW = 0x407D000000000000
        MAXNORM = 0x7e; MINNORM = 0x3F90000000000000
    else
        EXP_BIAS = UInt16(15); SIG = UInt64(3); MANT_MASK = 0x03
        MINDENORM_O2 = 0x3EE0000000000000; OVERFLOW = 0x40EE000000000000 - UInt64(1)
        MAXNORM = 0x7b; MINNORM = 0x3F10000000000000
    end
    DP_INF_BITS = 0x7FF0000000000000
    HALF_ULP = UInt64(1) << (UInt64(53) - SIG - UInt64(1))
    sign = ((xbits >> 63) << 7) % UInt8
    exp = (((xbits >> 52) % UInt16) & 0x07FF - UInt16(1023) + EXP_BIAS) % UInt8
    mantissa = (xbits >> (UInt64(53) - SIG)) % UInt8 & MANT_MASK
    absx = xbits & 0x7FFFFFFFFFFFFFFF
    if absx <= MINDENORM_O2
        res = 0x00
    elseif absx > DP_INF_BITS
        res = E4M3 ? 0x7f : (0x7e | mantissa)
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

@inline function cvt_float_to_fp8_satfinite(x::Float32, e4m3::Val)
    xbits = reinterpret(UInt32, x)
    if (xbits & 0x7FFFFFFF) > 0x7F800000
        xbits = 0x7FFFFFFF  # canonical NaN
    end
    return cvt_double_to_fp8_satfinite(Float64(reinterpret(Float32, xbits)), e4m3)
end

@inline ref_fp32_cvt_e4m3(i, dst, src) = (@inbounds dst[i] = fp8e4m3fn_from_fp32_value(src[i]); nothing)
@inline ref_fp32_cvt_e5m2(i, dst, src) = (@inbounds dst[i] = fp8e5m2_from_fp32_value(src[i]); nothing)
@inline fp32_cvt_e4m3(i, dst, src) = (@inbounds dst[i] = cvt_float_to_fp8_satfinite(src[i], Val(true)); nothing)
@inline fp32_cvt_e5m2(i, dst, src) = (@inbounds dst[i] = cvt_float_to_fp8_satfinite(src[i], Val(false)); nothing)

function init!(isE4M3, src, nelems)
    gen = MT19937(19937)
    lo = isE4M3 ? -448.0f0 : -57344.0f0
    hi = isE4M3 ? 448.0f0 : 57344.0f0
    if isE4M3
        src[1] = 2.0f0^-6
        src[2] = Float32(0.875 * src[1])
        src[3] = 2.0f0^-9
        src[4] = 448
        src[5] = 449
    else
        src[1] = 2.0f0^-14
        src[2] = Float32(0.75 * src[1])
        src[3] = 2.0f0^-16
        src[4] = 57344
        src[5] = 57345
    end
    src[6] = Inf32
    src[7] = -Inf32
    src[8] = NaN32
    for i in 9:nelems
        src[i] = uniform_float(gen, lo, hi + 1.0f0)
    end
end

# the CUDA build's -DDEBUG output (Makefile DEBUG=yes), behind DEBUG=yes
const debug = get(ENV, "DEBUG", "") == "yes"
function print_first10(src, dst)
    println("Print the first 10 hex values:")
    for i in 1:10
        @printf("%f -> %x\n", src[i], dst[i])
    end
end

function convert(isE4M3, nelems, niters)
    h_src = Vector{Float32}(undef, nelems)
    h_dst = Vector{UInt8}(undef, nelems)
    r_dst = Vector{UInt8}(undef, nelems)
    init!(isE4M3, h_src, nelems)
    src = JACC.array(h_src)
    dst = JACC.array(UInt8, nelems)
    ref = isE4M3 ? ref_fp32_cvt_e4m3 : ref_fp32_cvt_e5m2
    cvt = isE4M3 ? fp32_cvt_e4m3 : fp32_cvt_e5m2
    launch(f) = JACC.parallel_for(range = nelems, f = f, args = (dst, src), sync = false, shmem_size = 0)

    for _ in 1:30
        launch(ref)
        launch(cvt)
    end
    JACC.synchronize()

    t = elapsed_ns(() -> for _ in 1:niters; launch(ref); end) * 1.0 / niters
    sz = Float64(1 + 4) * nelems
    @printf("size(GB):%.2f, average time of reference (sec):%f, BW:%f\n", sz, t * 1e-9, sz / t)
    copyto!(r_dst, dst)
    debug && print_first10(h_src, r_dst)

    t = elapsed_ns(() -> for _ in 1:niters; launch(cvt); end) * 1.0 / niters
    @printf("size(GB):%.2f, average time of intrinsic (sec):%f, BW:%f\n", sz, t * 1e-9, sz / t)
    copyto!(h_dst, dst)
    debug && print_first10(h_src, h_dst)

    ok = true
    for i in 1:nelems
        if abs(Int((Int(h_dst[i]) - Int(r_dst[i])) % Int8)) > 1
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    finalize(src); finalize(dst)
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    nelems = parse(Int32, args[1])
    niters = parse(Int32, args[2])
    println("float -> fp8 E4M3")
    convert(true, nelems, niters)
    GC.gc()
    println("float -> fp8 E5M2")
    convert(false, nelems, niters)
    return 0
end

exit(main(ARGS))
