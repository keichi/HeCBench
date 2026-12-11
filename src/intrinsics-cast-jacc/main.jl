# intrinsics-cast: CUDA type-conversion intrinsics (directed rounding
# float <-> integer conversions, bit reinterpretations), XOR checksums.
# Ported from intrinsics-cast-cuda. Usage: julia --project=../jacc-common main.jl <n> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# PTX cvt.{rni,rmi,rpi,rzi}.<int>.<fp>: round, then saturate to T, NaN -> 0.
# The range tests run on the bit pattern (integer ops; FP64 compares are slow
# on this GPU); select drops the unsafe_trunc of an out-of-range value.
@inline function fp2int(::Type{T}, x::F, r::RoundingMode) where {T <: Integer, F <: AbstractFloat}
    U = Base.uinttype(F)
    y = round(x, r)
    b = reinterpret(U, y)
    a = b & ~Base.sign_mask(F)                      # |y| bits
    neg = b != a
    hi = reinterpret(U, ldexp(one(F), 8 * sizeof(T) - (T <: Signed ? 1 : 0)))  # 2^31, 2^32, 2^63, 2^64
    v = unsafe_trunc(T, y)
    v = ifelse(a >= hi, neg ? typemin(T) : typemax(T), v)   # also catches Inf; signed lo is -2^(bits-1)
    v = ifelse(T <: Unsigned && neg, zero(T), v)
    return ifelse(a > Base.exponent_mask(F), zero(T), v)    # NaN
end

# PTX cvt.{rn,rm,rp,rz}.<fp>.<int>: F(v) rounds to nearest even; fix the other
# modes by comparing that result with v exactly (f is an integer once |f| >= 2^24)
@inline function int2fp(::Type{F}, v::T, r::RoundingMode) where {F <: AbstractFloat, T <: Integer}
    f = F(v)
    r === RoundNearest && return f
    hi = ldexp(one(F), 8 * sizeof(T) - (T <: Signed ? 1 : 0))
    c = f >= hi ? 1 : cmp(unsafe_trunc(T, f), v)  # sign of f - v
    if r === RoundDown
        return c > 0 ? prevfloat(f) : f
    elseif r === RoundUp
        return c < 0 ? nextfloat(f) : f
    else # RoundToZero
        return (v >= zero(T) && c > 0) ? prevfloat(f) : (v < zero(T) && c < 0) ? nextfloat(f) : f
    end
end

@inline function cast1_intrinsics(i, n::Int32, input, output)
    r1 = Int32(0)
    r2 = UInt32(0)
    r3 = Int64(0)
    r4 = UInt64(0)

    @inbounds x = input[i]
    xf = Float32(x)  # the __float2* intrinsics take a float: implicit double -> float
    bits = reinterpret(UInt64, x)

    r1 ⊻= (bits >> 32) % Int32  # __double2hiint
    r1 ⊻= bits % Int32          # __double2loint

    r1 ⊻= fp2int(Int32, x, RoundDown)
    r1 ⊻= fp2int(Int32, x, RoundNearest)
    r1 ⊻= fp2int(Int32, x, RoundUp)
    r1 ⊻= fp2int(Int32, x, RoundToZero)

    r1 ⊻= fp2int(Int32, xf, RoundDown)
    r1 ⊻= fp2int(Int32, xf, RoundNearest)
    r1 ⊻= fp2int(Int32, xf, RoundUp)
    r1 ⊻= fp2int(Int32, xf, RoundToZero)

    r1 ⊻= reinterpret(Int32, xf)  # __float_as_int

    r2 ⊻= fp2int(UInt32, x, RoundDown)
    r2 ⊻= fp2int(UInt32, x, RoundNearest)
    r2 ⊻= fp2int(UInt32, x, RoundUp)
    r2 ⊻= fp2int(UInt32, x, RoundToZero)

    r2 ⊻= fp2int(UInt32, xf, RoundDown)
    r2 ⊻= fp2int(UInt32, xf, RoundNearest)
    r2 ⊻= fp2int(UInt32, xf, RoundUp)
    r2 ⊻= fp2int(UInt32, xf, RoundToZero)

    r2 ⊻= reinterpret(UInt32, xf)  # __float_as_uint

    r3 ⊻= fp2int(Int64, x, RoundDown)
    r3 ⊻= fp2int(Int64, x, RoundNearest)
    r3 ⊻= fp2int(Int64, x, RoundUp)
    r3 ⊻= fp2int(Int64, x, RoundToZero)

    r3 ⊻= fp2int(Int64, xf, RoundDown)
    r3 ⊻= fp2int(Int64, xf, RoundNearest)
    r3 ⊻= fp2int(Int64, xf, RoundUp)
    r3 ⊻= fp2int(Int64, xf, RoundToZero)

    r3 ⊻= reinterpret(Int64, x)  # __double_as_longlong

    r4 ⊻= fp2int(UInt64, x, RoundDown)
    r4 ⊻= fp2int(UInt64, x, RoundNearest)
    r4 ⊻= fp2int(UInt64, x, RoundUp)
    r4 ⊻= fp2int(UInt64, x, RoundToZero)

    r4 ⊻= fp2int(UInt64, xf, RoundDown)
    r4 ⊻= fp2int(UInt64, xf, RoundNearest)
    r4 ⊻= fp2int(UInt64, xf, RoundUp)
    r4 ⊻= fp2int(UInt64, xf, RoundToZero)

    # C: (int + unsigned) is unsigned, (long long + ull) is ull, the sum is ull
    s = UInt64(r1 % UInt32 + r2) + (r3 % UInt64 + r4)
    @inbounds output[i] = s % Int64
    return nothing
end

@inline function cast2_intrinsics(i, n::Int32, input, output)
    r1 = 0.0f0
    r2 = 0.0

    @inbounds x = input[i]
    xi = x % Int32   # implicit long long -> int
    xu = x % UInt32  # implicit long long -> unsigned
    xull = x % UInt64

    # __hiloint2double(x >> 32, x); float += double is computed in double
    r1 = Float32(Float64(r1) + reinterpret(Float64, (UInt64((x >> 32) % UInt32) << 32) | xu))

    r1 += int2fp(Float32, xi, RoundDown)
    r1 += int2fp(Float32, xi, RoundNearest)
    r1 += int2fp(Float32, xi, RoundUp)
    r1 += int2fp(Float32, xi, RoundToZero)

    r1 += int2fp(Float32, xu, RoundDown)
    r1 += int2fp(Float32, xu, RoundNearest)
    r1 += int2fp(Float32, xu, RoundUp)
    r1 += int2fp(Float32, xu, RoundToZero)

    r1 += reinterpret(Float32, xi)  # __int_as_float
    r1 += reinterpret(Float32, xu)  # __uint_as_float

    r1 += int2fp(Float32, x, RoundDown)
    r1 += int2fp(Float32, x, RoundNearest)
    r1 += int2fp(Float32, x, RoundUp)
    r1 += int2fp(Float32, x, RoundToZero)

    r1 += int2fp(Float32, xull, RoundDown)
    r1 += int2fp(Float32, xull, RoundNearest)
    r1 += int2fp(Float32, xull, RoundUp)
    r1 += int2fp(Float32, xull, RoundToZero)

    r2 += int2fp(Float64, xi, RoundNearest)
    r2 += int2fp(Float64, xu, RoundNearest)

    r2 += int2fp(Float64, x, RoundDown)
    r2 += int2fp(Float64, x, RoundNearest)
    r2 += int2fp(Float64, x, RoundUp)
    r2 += int2fp(Float64, x, RoundToZero)

    r2 += int2fp(Float64, xull, RoundDown)
    r2 += int2fp(Float64, xull, RoundNearest)
    r2 += int2fp(Float64, xull, RoundUp)
    r2 += int2fp(Float64, xull, RoundToZero)

    r2 += reinterpret(Float64, x)  # __longlong_as_double

    @inbounds output[i] = reinterpret(Int64, Float64(r1) + r2)
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    # The original fills indices 1..n (writing one past the end) and leaves
    # index 0 uninitialised (zero pages from malloc): index 0 is 0 here.
    input1 = zeros(Float64, n)
    input2 = zeros(Int64, n)
    for i in 1:(n - 1)
        input1[i + 1] = 22.44 / i
        input2[i + 1] = 0x403670A3D70A3D71
    end

    d_input1 = JACC.array(input1)
    d_input2 = JACC.array(input2)
    d_output1 = JACC.array(Int64, Int(n))
    d_output2 = JACC.array(Int64, Int(n))

    # JIT warm-up (the original times its first, cold launch)
    JACC.parallel_for(range = n, f = cast1_intrinsics, args = (n, d_input1, d_output1), threads = 256, shmem_size = 0)
    JACC.parallel_for(range = n, f = cast2_intrinsics, args = (n, d_input2, d_output2), threads = 256, shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = cast1_intrinsics, args = (n, d_input1, d_output1),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average execution time of the cast intrinsics kernel (from FP): %f (us)\n",
            (t * 1.0f-3) / repeat)

    output1 = Array(d_output1)
    checksum1 = Int64(0)
    for i in 1:n
        checksum1 ⊻= output1[i]
    end
    @printf("Checksum = %x\n", checksum1 % UInt64)

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = cast2_intrinsics, args = (n, d_input2, d_output2),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average execution time of the cast intrinsics kernel (to FP): %f (us)\n",
            (t * 1.0f-3) / repeat)

    output2 = Array(d_output2)
    checksum2 = Int64(0)
    for i in 1:n
        checksum2 ⊻= output2[i]
    end
    @printf("Checksum = %x\n", checksum2 % UInt64)
end

main(ARGS)
