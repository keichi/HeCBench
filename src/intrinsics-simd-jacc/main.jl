# intrinsics-simd: CUDA SIMD-within-a-word intrinsics (per-halfword and
# per-byte arithmetic, compares, min/max, SAD) XORed into one checksum.
# Ported from intrinsics-simd-cuda. Usage: julia --project=../jacc-common main.jl <n> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Each intrinsic is written lane by lane: lane k of a word as type T
# (Int16/UInt16 for the *2 forms, Int8/UInt8 for the *4 forms), f applied
# to the lanes of all arguments, results truncated to the lane width and repacked.
@inline lane(::Type{T}, a::UInt32, k) where {T} = (a >> ((8 * sizeof(T) * k) & 31)) % T

@inline function vmap(f, ::Type{T}, args::Vararg{UInt32, N}) where {T, N}
    W = 8 * sizeof(T)
    mask = (UInt32(1) << W) - UInt32(1)
    r = UInt32(0)
    for k in 0:(4 ÷ sizeof(T) - 1)
        v = f(map(x -> lane(T, x, k), args)...)
        r |= ((v % UInt32) & mask) << ((W * k) & 31)
    end
    return r
end

# per-lane results summed into one word (__vsad*)
@inline function vsum(f, ::Type{T}, a::UInt32, b::UInt32) where {T}
    r = UInt32(0)
    for k in 0:(4 ÷ sizeof(T) - 1)
        r += f(lane(T, a, k), lane(T, b, k)) % UInt32
    end
    return r
end

@inline wide(x) = x % Int32   # lanes are at most 16 bits: exact
@inline sat(::Type{T}, v::Int32) where {T} = clamp(v, typemin(T) % Int32, typemax(T) % Int32)
@inline mask_if(c) = -(c % Int32)   # all ones in the lane
@inline relu(x) = max(x, zero(x))
@inline s32(x::UInt32) = reinterpret(Int32, x)
@inline u32(x::Int32) = reinterpret(UInt32, x)

const S2, U2, S4, U4 = Int16, UInt16, Int8, UInt8

# __vabs*/__vneg* wrap (|-32768| = -32768); the ss forms saturate
__vabs2(a) = vmap(abs, S2, a)
__vabs4(a) = vmap(abs, S4, a)
__vabsss2(a) = vmap(x -> sat(S2, abs(wide(x))), S2, a)
__vabsss4(a) = vmap(x -> sat(S4, abs(wide(x))), S4, a)
__vneg2(a) = vmap(-, S2, a)
__vneg4(a) = vmap(-, S4, a)
__vnegss2(a) = vmap(x -> sat(S2, -wide(x)), S2, a)
__vnegss4(a) = vmap(x -> sat(S4, -wide(x)), S4, a)

__vabsdiffs2(a, b) = vmap((x, y) -> abs(wide(x) - wide(y)), S2, a, b)
__vabsdiffs4(a, b) = vmap((x, y) -> abs(wide(x) - wide(y)), S4, a, b)
__vabsdiffu2(a, b) = vmap((x, y) -> max(x, y) - min(x, y), U2, a, b)
__vabsdiffu4(a, b) = vmap((x, y) -> max(x, y) - min(x, y), U4, a, b)
__vsads2(a, b) = vsum((x, y) -> abs(wide(x) - wide(y)), S2, a, b)
__vsads4(a, b) = vsum((x, y) -> abs(wide(x) - wide(y)), S4, a, b)
__vsadu2(a, b) = vsum((x, y) -> max(x, y) - min(x, y), U2, a, b)
__vsadu4(a, b) = vsum((x, y) -> max(x, y) - min(x, y), U4, a, b)

__vadd2(a, b) = vmap(+, U2, a, b)
__vadd4(a, b) = vmap(+, U4, a, b)
__vaddss2(a, b) = vmap((x, y) -> sat(S2, wide(x) + wide(y)), S2, a, b)
__vaddss4(a, b) = vmap((x, y) -> sat(S4, wide(x) + wide(y)), S4, a, b)
__vaddus2(a, b) = vmap((x, y) -> sat(U2, wide(x) + wide(y)), U2, a, b)
__vaddus4(a, b) = vmap((x, y) -> sat(U4, wide(x) + wide(y)), U4, a, b)
__vsub2(a, b) = vmap(-, U2, a, b)
__vsub4(a, b) = vmap(-, U4, a, b)
__vsubss2(a, b) = vmap((x, y) -> sat(S2, wide(x) - wide(y)), S2, a, b)
__vsubss4(a, b) = vmap((x, y) -> sat(S4, wide(x) - wide(y)), S4, a, b)
__vsubus2(a, b) = vmap((x, y) -> sat(U2, wide(x) - wide(y)), U2, a, b)
__vsubus4(a, b) = vmap((x, y) -> sat(U4, wide(x) - wide(y)), U4, a, b)

# rounded averages: signed rounds half away from zero (checked against
# CUDA), unsigned (a + b + 1) >> 1; __vhaddu truncates
@inline avgs(x, y) = (s = wide(x) + wide(y); s >= 0 ? (s + Int32(1)) >> 1 : -((Int32(1) - s) >> 1))
__vavgs2(a, b) = vmap(avgs, S2, a, b)
__vavgs4(a, b) = vmap(avgs, S4, a, b)
__vavgu2(a, b) = vmap((x, y) -> (wide(x) + wide(y) + Int32(1)) >> 1, U2, a, b)
__vavgu4(a, b) = vmap((x, y) -> (wide(x) + wide(y) + Int32(1)) >> 1, U4, a, b)
__vhaddu2(a, b) = vmap((x, y) -> (wide(x) + wide(y)) >> 1, U2, a, b)
__vhaddu4(a, b) = vmap((x, y) -> (wide(x) + wide(y)) >> 1, U4, a, b)

# __vcmp*: 0xff..ff per true lane; __vset*: 1 per true lane
for (op, f) in ((:eq, :(==)), (:ne, :(!=)), (:ge, :(>=)), (:gt, :(>)), (:le, :(<=)), (:lt, :(<)))
    forms = op in (:eq, :ne) ? (("2", U2), ("4", U4)) :  # eq/ne have no s/u forms
            (("s2", S2), ("s4", S4), ("u2", U2), ("u4", U4))
    for (sfx, T) in forms
        @eval $(Symbol("__vcmp", op, sfx))(a, b) = vmap((x, y) -> mask_if($f(x, y)), $T, a, b)
        @eval $(Symbol("__vset", op, sfx))(a, b) = vmap((x, y) -> Int32($f(x, y)), $T, a, b)
    end
end

__vmaxs2(a, b) = vmap(max, S2, a, b)
__vmaxs4(a, b) = vmap(max, S4, a, b)
__vmaxu2(a, b) = vmap(max, U2, a, b)
__vmaxu4(a, b) = vmap(max, U4, a, b)
__vmins2(a, b) = vmap(min, S2, a, b)
__vmins4(a, b) = vmap(min, S4, a, b)
__vminu2(a, b) = vmap(min, U2, a, b)
__vminu4(a, b) = vmap(min, U4, a, b)

# sm_90 integer min/max family (device_functions.hpp); additions wrap
__viaddmax_s16x2(a, b, c) = vmap((x, y, z) -> max(x + y, z), S2, a, b, c)
__viaddmax_s16x2_relu(a, b, c) = vmap((x, y, z) -> relu(max(x + y, z)), S2, a, b, c)
__viaddmax_s32(a, b, c) = max(a + b, c)
__viaddmax_s32_relu(a, b, c) = relu(max(a + b, c))
__viaddmax_u16x2(a, b, c) = vmap((x, y, z) -> max(x + y, z), U2, a, b, c)
__viaddmax_u32(a, b, c) = max(a + b, c)
__viaddmin_s16x2(a, b, c) = vmap((x, y, z) -> min(x + y, z), S2, a, b, c)
__viaddmin_s16x2_relu(a, b, c) = vmap((x, y, z) -> relu(min(x + y, z)), S2, a, b, c)
__viaddmin_s32(a, b, c) = min(a + b, c)
__viaddmin_s32_relu(a, b, c) = relu(min(a + b, c))
__viaddmin_u16x2(a, b, c) = vmap((x, y, z) -> min(x + y, z), U2, a, b, c)
__viaddmin_u32(a, b, c) = min(a + b, c)

# __vibmax/__vibmin also return predicates, which the benchmark discards
__vibmax_s16x2(a, b) = vmap(max, S2, a, b)
__vibmax_s32(a, b) = max(a, b)
__vibmax_u16x2(a, b) = vmap(max, U2, a, b)
__vibmax_u32(a, b) = max(a, b)
__vibmin_s16x2(a, b) = vmap(min, S2, a, b)
__vibmin_s32(a, b) = min(a, b)
__vibmin_u16x2(a, b) = vmap(min, U2, a, b)
__vibmin_u32(a, b) = min(a, b)

__vimax3_s16x2(a, b, c) = vmap((x, y, z) -> max(x, y, z), S2, a, b, c)
__vimax3_s16x2_relu(a, b, c) = vmap((x, y, z) -> relu(max(x, y, z)), S2, a, b, c)
__vimax3_s32(a, b, c) = max(a, b, c)
__vimax3_s32_relu(a, b, c) = relu(max(a, b, c))
__vimax3_u16x2(a, b, c) = vmap((x, y, z) -> max(x, y, z), U2, a, b, c)
__vimax3_u32(a, b, c) = max(a, b, c)
__vimax_s16x2_relu(a, b) = vmap((x, y) -> relu(max(x, y)), S2, a, b)
__vimax_s32_relu(a, b) = relu(max(a, b))
__vimin3_s16x2(a, b, c) = vmap((x, y, z) -> min(x, y, z), S2, a, b, c)
__vimin3_s16x2_relu(a, b, c) = vmap((x, y, z) -> relu(min(x, y, z)), S2, a, b, c)
__vimin3_s32(a, b, c) = min(a, b, c)
__vimin3_s32_relu(a, b, c) = relu(min(a, b, c))
__vimin3_u16x2(a, b, c) = vmap((x, y, z) -> min(x, y, z), U2, a, b, c)
__vimin3_u32(a, b, c) = min(a, b, c)
__vimin_s16x2_relu(a, b) = vmap((x, y) -> relu(min(x, y)), S2, a, b)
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
