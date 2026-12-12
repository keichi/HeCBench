# intrinsics-simd: CUDA SIMD-within-a-word intrinsics (per-halfword and
# per-byte arithmetic, compares, min/max, SAD) XORed into one checksum.
# Ported from intrinsics-simd-cuda. Usage: julia --project=../jacc-common main.jl <n> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The intrinsics are written as SWAR ("SIMD within a register") formulas on
# the whole 32-bit word, the same kind nvcc uses for them (Hacker's Delight
# style): carries are kept inside each lane, and ptxas fuses the and/or/xor
# chains into LOP3. The lane type T only selects the lane width (Int16/UInt16
# for the *2 forms, Int8/UInt8 for the *4 forms) and signedness.
const S2, U2, S4, U4 = Int16, UInt16, Int8, UInt8

@inline bits(::Type{T}) where {T} = 8 * sizeof(T)
@inline hi(::Type{T}) where {T} = sizeof(T) == 1 ? 0x80808080 : 0x80008000  # lane sign bits
@inline lo(::Type{T}) where {T} = hi(T) >> (bits(T) - 1)                     # lane low bits
# lane msb -> 1 per lane (__vset*), -> all ones per lane (__vcmp*)
@inline vset(::Type{T}, m) where {T} = (m & hi(T)) >> (bits(T) - 1)
@inline vmask(::Type{T}, m) where {T} = vset(T, m) * (sizeof(T) == 1 ? 0xff : 0xffff)
@inline sel(m, x, y) = (x & m) | (y & ~m)
@inline s32(x::UInt32) = reinterpret(Int32, x)
@inline u32(x::Int32) = reinterpret(UInt32, x)
@inline relu(x) = max(x, zero(x))

# wrapping lane add/sub: two halfwords need one carry fix-up, bytes mask the msbs
@inline vadd(::Type{T}, a, b) where {T} = sizeof(T) == 2 ?
    (s = a + b; s - ((a ⊻ b ⊻ s) & 0x00010000)) :
    ((a & ~hi(T)) + (b & ~hi(T))) ⊻ ((a ⊻ b) & hi(T))
@inline vsub(::Type{T}, a, b) where {T} = sizeof(T) == 2 ?
    (d = a - b; d + ((a ⊻ b ⊻ d) & 0x00010000)) :
    ((a | hi(T)) - (b & ~hi(T))) ⊻ (~(a ⊻ b) & hi(T))

# comparisons, result in the lane msb. Unsigned a > b: the msbs decide unless
# equal, then the carry out of low(a) + ~low(b); signed: flip the sign bits.
@inline gt(::Type{T}, a, b) where {T <: Unsigned} =
    (a & ~b) | (~(a ⊻ b) & ((a & ~hi(T)) + (~b & ~hi(T))))
@inline gt(::Type{T}, a, b) where {T <: Signed} = gt(unsigned(T), a ⊻ hi(T), b ⊻ hi(T))
@inline ge(T, a, b) = ~gt(T, b, a)
@inline lt(T, a, b) = gt(T, b, a)
@inline le(T, a, b) = ~gt(T, a, b)
@inline ne(T, a, b) = (x = a ⊻ b; ((x | hi(T)) - lo(T)) | x)
@inline eq(T, a, b) = ~ne(T, a, b)

# max/min: two halfwords use 32-bit max/min on each half (the high half of a
# 32-bit max is the max of the high halves); bytes select by a compare mask
@inline function vmax(::Type{T}, a, b) where {T}
    sizeof(T) == 1 && return sel(vmask(T, gt(T, a, b)), a, b)
    T <: Signed ? (u32(max(s32(a << 16), s32(b << 16))) >> 16) | (u32(max(s32(a), s32(b))) & 0xffff0000) :
                  max(a & 0xffff, b & 0xffff) | (max(a, b) & 0xffff0000)
end
@inline function vmin(::Type{T}, a, b) where {T}
    sizeof(T) == 1 && return sel(vmask(T, gt(T, a, b)), b, a)
    T <: Signed ? (u32(min(s32(a << 16), s32(b << 16))) >> 16) | (u32(min(s32(a), s32(b))) & 0xffff0000) :
                  min(a & 0xffff, b & 0xffff) | (min(a, b) & 0xffff0000)
end
@inline vrelu(T, a) = vmax(T, a, UInt32(0))

# __vabs*/__vneg* wrap (|-32768| = -32768); the ss forms saturate
@inline vabs(T, a) = (m = vmask(T, a); (a ⊻ m) + (m & lo(T)))
@inline vneg(T, a) = vsub(T, UInt32(0), a)
__vabs2(a) = vabs(S2, a)
__vabs4(a) = vabs(S4, a)
__vabsss2(a) = (r = vabs(S2, a); r - vset(S2, r))
__vabsss4(a) = (r = vabs(S4, a); r - vset(S4, r))
__vneg2(a) = vneg(S2, a)
__vneg4(a) = vneg(S4, a)
__vnegss2(a) = (r = vneg(S2, a); r - vset(S2, a & r))
__vnegss4(a) = (r = vneg(S4, a); r - vset(S4, a & r))

# |a - b| per lane as max - min (no borrows); signed lanes biased to unsigned
@inline vabsdiff(::Type{T}, a, b) where {T <: Unsigned} =
    (s = (a ⊻ b) & vmask(T, gt(T, a, b)); (s ⊻ b) - (s ⊻ a))
@inline vabsdiff(::Type{T}, a, b) where {T <: Signed} = vabsdiff(unsigned(T), a ⊻ hi(T), b ⊻ hi(T))
@inline function vsad(T, a, b)
    d = vabsdiff(T, a, b)
    sizeof(T) == 2 && return (d >> 16) + (d & 0xffff)
    t = (d & 0x00ff00ff) + ((d >> 8) & 0x00ff00ff)
    return (t >> 16) + (t & 0xffff)
end
__vabsdiffs2(a, b) = vabsdiff(S2, a, b)
__vabsdiffs4(a, b) = vabsdiff(S4, a, b)
__vabsdiffu2(a, b) = vabsdiff(U2, a, b)
__vabsdiffu4(a, b) = vabsdiff(U4, a, b)
__vsads2(a, b) = vsad(S2, a, b)
__vsads4(a, b) = vsad(S4, a, b)
__vsadu2(a, b) = vsad(U2, a, b)
__vsadu4(a, b) = vsad(U4, a, b)

# saturation: signed overflow when the result's sign differs from both
# operands (add) or from a where a, b differ (sub), then 0x7f..f or 0x80..0
# by a's sign; unsigned carry/borrow out of the lane msb
@inline vaddss(T, a, b) = (r = vadd(T, a, b); sel(vmask(T, (r ⊻ a) & (r ⊻ b)), vmask(T, a) ⊻ ~hi(T), r))
@inline vsubss(T, a, b) = (r = vsub(T, a, b); sel(vmask(T, (a ⊻ b) & (r ⊻ a)), vmask(T, a) ⊻ ~hi(T), r))
@inline vaddus(T, a, b) = (r = vadd(T, a, b); r | vmask(T, (a & b) | ((a | b) & ~r)))
@inline vsubus(T, a, b) = (r = vsub(T, a, b); r & ~vmask(T, (~a & b) | (~(a ⊻ b) & r)))
__vadd2(a, b) = vadd(U2, a, b)
__vadd4(a, b) = vadd(U4, a, b)
__vaddss2(a, b) = vaddss(S2, a, b)
__vaddss4(a, b) = vaddss(S4, a, b)
__vaddus2(a, b) = vaddus(U2, a, b)
__vaddus4(a, b) = vaddus(U4, a, b)
__vsub2(a, b) = vsub(U2, a, b)
__vsub4(a, b) = vsub(U4, a, b)
__vsubss2(a, b) = vsubss(S2, a, b)
__vsubss4(a, b) = vsubss(S4, a, b)
__vsubus2(a, b) = vsubus(U2, a, b)
__vsubus4(a, b) = vsubus(U4, a, b)

# averages: unsigned rounds up ((a + b + 1) >> 1), __vhaddu truncates, signed
# rounds half away from zero (checked against CUDA): the halved sum without
# its sign fix, then + 1 where the sum is odd and non-negative
@inline vavgu(T, a, b) = (a | b) - (((a ⊻ b) & ~lo(T)) >> 1)
@inline vhaddu(T, a, b) = (a & b) + (((a ⊻ b) & ~lo(T)) >> 1)
@inline function vavgs(T, a, b)
    s = a ⊻ b
    r = (((a & ~lo(T)) >> 1) + ((b & ~lo(T)) >> 1) + (a & b & lo(T))) ⊻ (s & hi(T))
    return r + (~(r >> (bits(T) - 1)) & s & lo(T))
end
__vavgs2(a, b) = vavgs(S2, a, b)
__vavgs4(a, b) = vavgs(S4, a, b)
__vavgu2(a, b) = vavgu(U2, a, b)
__vavgu4(a, b) = vavgu(U4, a, b)
__vhaddu2(a, b) = vhaddu(U2, a, b)
__vhaddu4(a, b) = vhaddu(U4, a, b)

# __vcmp*: 0xff..ff per true lane; __vset*: 1 per true lane
for op in (:eq, :ne, :ge, :gt, :le, :lt)
    forms = op in (:eq, :ne) ? (("2", U2), ("4", U4)) :  # eq/ne have no s/u forms
            (("s2", S2), ("s4", S4), ("u2", U2), ("u4", U4))
    for (sfx, T) in forms
        @eval $(Symbol("__vcmp", op, sfx))(a, b) = vmask($T, $op($T, a, b))
        @eval $(Symbol("__vset", op, sfx))(a, b) = vset($T, $op($T, a, b))
    end
end

__vmaxs2(a, b) = vmax(S2, a, b)
__vmaxs4(a, b) = vmax(S4, a, b)
__vmaxu2(a, b) = vmax(U2, a, b)
__vmaxu4(a, b) = vmax(U4, a, b)
__vmins2(a, b) = vmin(S2, a, b)
__vmins4(a, b) = vmin(S4, a, b)
__vminu2(a, b) = vmin(U2, a, b)
__vminu4(a, b) = vmin(U4, a, b)

# sm_90 integer min/max family (device_functions.hpp); additions wrap
__viaddmax_s16x2(a, b, c) = vmax(S2, vadd(S2, a, b), c)
__viaddmax_s16x2_relu(a, b, c) = vrelu(S2, vmax(S2, vadd(S2, a, b), c))
__viaddmax_s32(a, b, c) = max(a + b, c)
__viaddmax_s32_relu(a, b, c) = relu(max(a + b, c))
__viaddmax_u16x2(a, b, c) = vmax(U2, vadd(U2, a, b), c)
__viaddmax_u32(a, b, c) = max(a + b, c)
__viaddmin_s16x2(a, b, c) = vmin(S2, vadd(S2, a, b), c)
__viaddmin_s16x2_relu(a, b, c) = vrelu(S2, vmin(S2, vadd(S2, a, b), c))
__viaddmin_s32(a, b, c) = min(a + b, c)
__viaddmin_s32_relu(a, b, c) = relu(min(a + b, c))
__viaddmin_u16x2(a, b, c) = vmin(U2, vadd(U2, a, b), c)
__viaddmin_u32(a, b, c) = min(a + b, c)

# __vibmax/__vibmin also return predicates, which the benchmark discards
__vibmax_s16x2(a, b) = vmax(S2, a, b)
__vibmax_s32(a, b) = max(a, b)
__vibmax_u16x2(a, b) = vmax(U2, a, b)
__vibmax_u32(a, b) = max(a, b)
__vibmin_s16x2(a, b) = vmin(S2, a, b)
__vibmin_s32(a, b) = min(a, b)
__vibmin_u16x2(a, b) = vmin(U2, a, b)
__vibmin_u32(a, b) = min(a, b)

__vimax3_s16x2(a, b, c) = vmax(S2, vmax(S2, a, b), c)
__vimax3_s16x2_relu(a, b, c) = vrelu(S2, vmax(S2, vmax(S2, a, b), c))
__vimax3_s32(a, b, c) = max(a, b, c)
__vimax3_s32_relu(a, b, c) = relu(max(a, b, c))
__vimax3_u16x2(a, b, c) = vmax(U2, vmax(U2, a, b), c)
__vimax3_u32(a, b, c) = max(a, b, c)
__vimax_s16x2_relu(a, b) = vrelu(S2, vmax(S2, a, b))
__vimax_s32_relu(a, b) = relu(max(a, b))
__vimin3_s16x2(a, b, c) = vmin(S2, vmin(S2, a, b), c)
__vimin3_s16x2_relu(a, b, c) = vrelu(S2, vmin(S2, vmin(S2, a, b), c))
__vimin3_s32(a, b, c) = min(a, b, c)
__vimin3_s32_relu(a, b, c) = relu(min(a, b, c))
__vimin3_u16x2(a, b, c) = vmin(U2, vmin(U2, a, b), c)
__vimin3_u32(a, b, c) = min(a, b, c)
__vimin_s16x2_relu(a, b) = vrelu(S2, vmin(S2, a, b))
__vimin_s32_relu(a, b) = relu(min(a, b))


@inline function simd_intrinsics(i, n::Int32, input, output)
    idx = (i - 1) % Int32
    @inbounds a = input[i]
    b = a + (idx % Int32(2) != 0 ? UInt32(1) : typemax(UInt32))  # a + 1 or a + (unsigned)-1
    c = a ⊻ b
    sa, sb, sc = s32(a), s32(b), s32(c)  # arguments of the int (s32) intrinsics

    r = __vabs2(a)
    r ⊻= __vabs4(a)

    r ⊻= __vabsdiffs2(a, b)
    r ⊻= __vabsdiffs4(a, b)
    r ⊻= __vabsdiffu2(a, b)
    r ⊻= __vabsdiffu4(a, b)

    r ⊻= __vabsss2(a)
    r ⊻= __vabsss4(a)

    r ⊻= __vadd2(a, b)
    r ⊻= __vadd4(a, b)

    r ⊻= __vaddss2(a, b)
    r ⊻= __vaddss4(a, b)
    r ⊻= __vaddus2(a, b)
    r ⊻= __vaddus4(a, b)

    r ⊻= __vavgs2(a, b)
    r ⊻= __vavgs4(a, b)
    r ⊻= __vavgu2(a, b)
    r ⊻= __vavgu4(a, b)

    r ⊻= __vcmpeq2(a, b)
    r ⊻= __vcmpeq4(a, b)

    r ⊻= __vcmpges2(a, b)
    r ⊻= __vcmpges4(a, b)
    r ⊻= __vcmpgeu2(a, b)
    r ⊻= __vcmpgeu4(a, b)

    r ⊻= __vcmpgts2(a, b)
    r ⊻= __vcmpgts4(a, b)
    r ⊻= __vcmpgtu2(a, b)
    r ⊻= __vcmpgtu4(a, b)

    r ⊻= __vcmples2(a, b)
    r ⊻= __vcmples4(a, b)
    r ⊻= __vcmpleu2(a, b)
    r ⊻= __vcmpleu4(a, b)

    r ⊻= __vcmplts2(a, b)
    r ⊻= __vcmplts4(a, b)
    r ⊻= __vcmpltu2(a, b)
    r ⊻= __vcmpltu4(a, b)

    r ⊻= __vcmpne2(a, b)
    r ⊻= __vcmpne4(a, b)

    r ⊻= __vhaddu2(a, b)
    r ⊻= __vhaddu4(a, b)

    r ⊻= __viaddmax_s16x2(a, b, c)
    r ⊻= __viaddmax_s16x2_relu(a, b, c)
    r ⊻= u32(__viaddmax_s32(sa, sb, sc))
    r ⊻= u32(__viaddmax_s32_relu(sa, sb, sc))
    r ⊻= __viaddmax_u16x2(a, b, c)
    r ⊻= __viaddmax_u32(a, b, c)

    r ⊻= __viaddmin_s16x2(a, b, c)
    r ⊻= __viaddmin_s16x2_relu(a, b, c)
    r ⊻= u32(__viaddmin_s32(sa, sb, sc))
    r ⊻= u32(__viaddmin_s32_relu(sa, sb, sc))
    r ⊻= __viaddmin_u16x2(a, b, c)
    r ⊻= __viaddmin_u32(a, b, c)

    r ⊻= __vibmax_s16x2(a, b)
    r ⊻= u32(__vibmax_s32(sa, sb))
    r ⊻= __vibmax_u16x2(a, b)
    r ⊻= __vibmax_u32(a, b)

    r ⊻= __vibmin_s16x2(a, b)
    r ⊻= u32(__vibmin_s32(sa, sb))
    r ⊻= __vibmin_u16x2(a, b)
    r ⊻= __vibmin_u32(a, b)

    r ⊻= __vimax3_s16x2(a, b, c)
    r ⊻= __vimax3_s16x2_relu(a, b, c)
    r ⊻= u32(__vimax3_s32(sa, sb, sc))
    r ⊻= u32(__vimax3_s32_relu(sa, sb, sc))
    r ⊻= __vimax3_u16x2(a, b, c)
    r ⊻= __vimax3_u32(a, b, c)

    r ⊻= __vimax_s16x2_relu(a, b)
    r ⊻= u32(__vimax_s32_relu(sa, sb))

    r ⊻= __vimin3_s16x2(a, b, c)
    r ⊻= __vimin3_s16x2_relu(a, b, c)
    r ⊻= u32(__vimin3_s32(sa, sb, sc))
    r ⊻= u32(__vimin3_s32_relu(sa, sb, sc))
    r ⊻= __vimin3_u16x2(a, b, c)
    r ⊻= __vimin3_u32(a, b, c)

    r ⊻= __vimin_s16x2_relu(a, b)
    r ⊻= u32(__vimin_s32_relu(sa, sb))

    r ⊻= __vmaxs2(a, b)
    r ⊻= __vmaxs4(a, b)
    r ⊻= __vmaxu2(a, b)
    r ⊻= __vmaxu4(a, b)

    r ⊻= __vmins2(a, b)
    r ⊻= __vmins4(a, b)
    r ⊻= __vminu2(a, b)
    r ⊻= __vminu4(a, b)

    r ⊻= __vneg2(a)
    r ⊻= __vneg4(a)
    r ⊻= __vnegss2(a)
    r ⊻= __vnegss4(a)

    r ⊻= __vsads2(a, b)
    r ⊻= __vsads4(a, b)
    r ⊻= __vsadu2(a, b)
    r ⊻= __vsadu4(a, b)

    r ⊻= __vseteq2(a, b)
    r ⊻= __vseteq4(a, b)

    r ⊻= __vsetges2(a, b)
    r ⊻= __vsetges4(a, b)
    r ⊻= __vsetgeu2(a, b)
    r ⊻= __vsetgeu4(a, b)

    r ⊻= __vsetgts2(a, b)
    r ⊻= __vsetgts4(a, b)
    r ⊻= __vsetgtu2(a, b)
    r ⊻= __vsetgtu4(a, b)

    r ⊻= __vsetles2(a, b)
    r ⊻= __vsetles4(a, b)
    r ⊻= __vsetleu2(a, b)
    r ⊻= __vsetleu4(a, b)

    r ⊻= __vsetlts2(a, b)
    r ⊻= __vsetlts4(a, b)
    r ⊻= __vsetltu2(a, b)
    r ⊻= __vsetltu4(a, b)

    r ⊻= __vsetne2(a, b)
    r ⊻= __vsetne4(a, b)

    r ⊻= __vsub2(a, b)
    r ⊻= __vsub4(a, b)
    r ⊻= __vsubss2(a, b)
    r ⊻= __vsubss4(a, b)
    r ⊻= __vsubus2(a, b)
    r ⊻= __vsubus4(a, b)

    @inbounds output[i] = r
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    input = Vector{UInt32}(undef, n)
    for i in 0:(n - 1)
        input[i + 1] = 0x1234aba5 ⊻ ((i < n ÷ Int32(2) ? -i : i) % UInt32)
    end

    d_input = JACC.array(input)
    d_output = JACC.zeros(UInt32, Int(n))

    # JIT warm-up (the original times its first, cold launch)
    JACC.parallel_for(range = n, f = simd_intrinsics, args = (n, d_input, d_output), threads = 256, shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = simd_intrinsics, args = (n, d_input, d_output),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average execution time of the SIMD intrinsics kernel: %f (us)\n", (t * 1.0f-3) / repeat)

    output = Array(d_output)
    checksum = UInt32(0)
    for i in 1:n
        checksum ⊻= output[i]
    end
    @printf("Checksum = %x\n", checksum)
end

main(ARGS)
