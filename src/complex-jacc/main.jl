# complex: identities on single- and double-precision complex numbers (complex.h vs cuComplex.h).
# Ported from complex-cuda. Usage: julia --project=../jacc-common main.jl <problem size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# complex.h (float2/double2 with C-style helpers). The "reference" kernels of the
# original use cuComplex.h, whose cuCadd/cuCmul/cuCdiv/cuCabs are the same code,
# so both kernel sets share these helpers here.
struct Cplx{T}
    x::T
    y::T
end

@inline Creal(x::Cplx) = x.x
@inline Cimag(x::Cplx) = x.y
@inline make_Complex(r::T, i::T) where {T} = Cplx{T}(r, i)
@inline Conj(x::Cplx) = make_Complex(Creal(x), -Cimag(x))
@inline Cadd(x::Cplx, y::Cplx) = make_Complex(Creal(x) + Creal(y), Cimag(x) + Cimag(y))
@inline Csub(x::Cplx, y::Cplx) = make_Complex(Creal(x) - Creal(y), Cimag(x) - Cimag(y))
@inline Cmul(x::Cplx, y::Cplx) =
    make_Complex((Creal(x) * Creal(y)) - (Cimag(x) * Cimag(y)),
                 (Creal(x) * Cimag(y)) + (Cimag(x) * Creal(y)))

@inline function Cdiv(x::Cplx{T}, y::Cplx{T}) where {T}
    s = abs(Creal(y)) + abs(Cimag(y))
    oos = one(T) / s
    ars = Creal(x) * oos
    ais = Cimag(x) * oos
    brs = Creal(y) * oos
    bis = Cimag(y) * oos
    s = (brs * brs) + (bis * bis)
    oos = one(T) / s
    return make_Complex(((ars * brs) + (ais * bis)) * oos, ((ais * brs) - (ars * bis)) * oos)
end

@inline function Cabs(x::Cplx{T}) where {T}
    a = abs(Creal(x))
    b = abs(Cimag(x))
    if a > b
        v = a
        w = b
    else
        v = b
        w = a
    end
    t = w / v
    t = one(T) + t * t
    t = v * sqrt(t)
    if (v == zero(T)) || (v > floatmax(T)) || (w > floatmax(T))
        t = v + w
    end
    return t
end

@inline function LCG_random_double(seed::UInt64)
    m = UInt64(9223372036854775808)  # 2^63
    a = UInt64(2806196910506780709)
    c = UInt64(1)
    seed = (a * seed + c) % m
    return seed, Float64(seed) / Float64(m)
end

@inline function fast_forward_LCG(seed::UInt64, n::UInt64)
    m = UInt64(9223372036854775808)  # 2^63
    a = UInt64(2806196910506780709)
    c = UInt64(1)

    n = n % m

    a_new = UInt64(1)
    c_new = UInt64(0)

    while n > 0
        if (n & 1) != 0
            a_new *= a
            c_new = c_new * a + c
        end
        c *= (a + UInt64(1))
        a *= a

        n >>= 1
    end

    return (a_new * seed + c_new) % m
end

# Body of complex_float / complex_double (T = Float32 / Float64).
@inline function complex_body(::Type{T}, checkSum, i) where {T}
    tol = T === Float64 ? 1e-3 : 1.0f-3  # 1e-3 in the double kernel, 1e-3f in the float one
    seed = UInt64(1)
    seed = fast_forward_LCG(seed, UInt64(i - 1))
    seed, d1 = LCG_random_double(seed)
    seed, d2 = LCG_random_double(seed)
    seed, d3 = LCG_random_double(seed)
    seed, d4 = LCG_random_double(seed)
    r1, r2, r3, r4 = T(d1), T(d2), T(d3), T(d4)

    z1 = make_Complex(r1, r2)
    z2 = make_Complex(r3, r4)

    s = UInt8(abs(Cabs(Cmul(z1, z2)) - Cabs(z1) * Cabs(z2)) < tol)

    s += abs(Cabs(Cadd(z1, z2)) * Cabs(Cadd(z1, z2)) -
             Creal(Cmul(Cadd(z1, z2), Cadd(Conj(z1), Conj(z2))))) < tol

    s += abs(Cabs(Csub(z1, z2)) * Cabs(Csub(z1, z2)) -
             Creal(Cmul(Csub(z1, z2), Csub(Conj(z1), Conj(z2))))) < tol

    s += abs(Creal(Cadd(Cmul(z1, Conj(z2)), Cmul(z2, Conj(z1)))) -
             T(2) * (Creal(z1) * Creal(z2) + Cimag(z1) * Cimag(z2))) < tol

    s += abs(Cabs(Cdiv(Conj(z1), z2)) -
             Cabs(Cdiv(Conj(z1), Conj(z2)))) < tol

    @inbounds checkSum[i] = s
    return nothing
end

@inline complex_float(i, checkSum) = complex_body(Float32, checkSum, i)
@inline complex_double(i, checkSum) = complex_body(Float64, checkSum, i)
# cuComplex.h versions: the same arithmetic (see the note at the top).
@inline ref_complex_float(i, checkSum) = complex_body(Float32, checkSum, i)
@inline ref_complex_double(i, checkSum) = complex_body(Float64, checkSum, i)

function check(cs, n)
    ok = true
    for i in 1:n
        if cs[i] != 5
            ok = false
            break
        end
    end
    return ok
end

launch(f, d_cs, n) = JACC.parallel_for(range = n, f = f, args = (d_cs,), threads = 256, shmem_size = 0, sync = false)

function timed(f, d_cs, n, repeat)
    return elapsed_ns() do
        for _ in 1:repeat
            launch(f, d_cs, n)
        end
    end
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <problem size> <repeat>")
        exit(1)
    end
    n = parse(Int, args[1])
    repeat = parse(Int, args[2])

    d_cs = JACC.array(UInt8, n)

    # warmup (all four, so that JIT compilation is not timed)
    for f in (complex_float, complex_double, ref_complex_float, ref_complex_double)
        launch(f, d_cs, n)
    end
    JACC.synchronize()

    println("\nSingle-precision complex data type")
    time = timed(complex_float, d_cs, n, repeat)
    @printf("Average kernel execution time %f (s)\n", Float32(time * 1.0f-9 / repeat))
    complex_float_check = check(Array(d_cs), n)

    time = timed(ref_complex_float, d_cs, n, repeat)
    @printf("Average kernel execution time (reference) %f (s)\n", Float32(time * 1.0f-9 / repeat))
    complex_float_check &= check(Array(d_cs), n)

    println("\nDouble-precision complex data type")
    time = timed(complex_double, d_cs, n, repeat)
    @printf("Average kernel execution time %f (s)\n", Float32(time * 1.0f-9 / repeat))
    complex_double_check = check(Array(d_cs), n)

    time = timed(ref_complex_double, d_cs, n, repeat)
    @printf("Average kernel execution time (reference) %f (s)\n", Float32(time * 1.0f-9 / repeat))
    complex_double_check &= check(Array(d_cs), n)

    println((complex_float_check && complex_double_check) ? "PASS" : "FAIL")
end

main(ARGS)
