# ecdh: elliptic-curve public key generation on a toy curve, slow (repeated addition)
# and fast (double-and-add) kernels; their results must agree.
# Ported from ecdh-omp (same as ecdh-cuda). Usage: julia --project=../jacc-common main.jl <positive number of keys> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const P_x = Int32(5)
const P_y = Int32(1)
const MODULUS = UInt32(17)
const A = Int32(2)

# C int / unsigned int semantics: Int32 and UInt32 arithmetic wraps; int <op> unsigned is unsigned.

# Finds t and s such that a*t + b*s = gcd(a, b); returns (gcd, x, y)
@inline function ext_euclidian_alg(a::Int32, b::Int32)
    x = Int32(1); y = Int32(0)
    x1 = Int32(0); y1 = Int32(1); a1 = a; b1 = b
    while b1 != Int32(0)
        q = a1 ÷ b1
        s = x1; t = x - q * x1
        x = s; x1 = t
        s = y1; t = y - q * y1
        y = s; y1 = t
        s = b1; t = a1 - q * b1
        a1 = s; b1 = t
    end
    return a1, x, y
end

# positive integer congruent to a mod m (returned as int, as assigned in the callers)
@inline function make_positive(a::Int32, m::UInt32)
    while a < Int32(0)
        a = reinterpret(Int32, reinterpret(UInt32, a) + m)
    end
    return reinterpret(Int32, reinterpret(UInt32, a) % m)
end

@inline function find_inverse(a::Int32, m::UInt32)
    _, t, _ = ext_euclidian_alg(a, reinterpret(Int32, m))
    return make_positive(t, m)
end

# (x1, y1) + (x2, y2)
@inline function point_addition(m::UInt32, x1::Int32, y1::Int32, x2::Int32, y2::Int32)
    temp = make_positive(x2 - x1, m)
    slope = make_positive((y2 - y1) * find_inverse(temp, m), m)
    x3 = make_positive((slope * slope - x1 - x2), m)
    y3 = make_positive((slope * (x1 - x3) - y1), m)
    return x3, y3
end

@inline function point_doubling(m::UInt32, a::Int32, x1::Int32, y1::Int32)
    slope = (Int32(3) * x1 * x1 + a) * find_inverse(Int32(2) * y1, m)
    x3 = make_positive(slope * slope - Int32(2) * x1, m)
    y3 = make_positive(slope * (x1 - x3) - y1, m)
    return x3, y3
end

# index of first set bit starting from the left
@inline function first_set_bit(n::Int32)
    i = Int32(31)
    while i >= Int32(0)
        ((Int32(1) << i) & n) != Int32(0) && return i
        i -= Int32(1)
    end
    return Int32(0)
end

@inline function make_pk_fast(sk::Int32, P_x::Int32, P_y::Int32, m::UInt32, a::Int32)
    T_x = P_x
    T_y = P_y
    i = first_set_bit(sk) - Int32(1)
    while i >= Int32(0)
        T_x, T_y = point_doubling(m, a, T_x, T_y)
        if ((Int32(1) << i) & sk) != Int32(0)  # if the bit at index 'i' is 1 then point addition
            T_x, T_y = point_addition(m, T_x, T_y, P_x, P_y)
        end
        i -= Int32(1)
    end
    return T_x, T_y
end

@inline function make_pk_slow(sk::Int32, P_x::Int32, P_y::Int32, m::UInt32, a::Int32)
    T_x, T_y = point_doubling(m, a, P_x, P_y)
    sk -= Int32(2)
    while sk > Int32(0)
        T_x, T_y = point_addition(m, T_x, T_y, P_x, P_y)
        sk -= Int32(1)
    end
    return T_x, T_y
end

@inline function k_slow(i, sk, P_x, P_y, T_x, T_y, m, a)
    x, y = make_pk_slow(sk, P_x, P_y, m, a)
    @inbounds T_x[i] = x
    @inbounds T_y[i] = y
    return nothing
end

@inline function k_fast(i, sk, P_x, P_y, T_x, T_y, m, a)
    x, y = make_pk_fast(sk, P_x, P_y, m, a)
    @inbounds T_x[i] = x
    @inbounds T_y[i] = y
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: main.jl <positive number of keys> <repeat>\n")
        exit(1)
    end
    num_pk = parse(Int, args[1])
    repeat = parse(Int, args[2])

    d_pk_x = JACC.zeros(Int32, num_pk)
    d_pk_y = JACC.zeros(Int32, num_pk)
    launch(k) = JACC.parallel_for(range = num_pk, f = k, threads = 256, shmem_size = 0, sync = false,
                                  args = (Int32(18), P_x, P_y, d_pk_x, d_pk_y, MODULUS, A))

    launch(k_slow)  # JIT warm-up (same result every launch)
    time = elapsed_ns() do
        for _ in 1:repeat
            launch(k_slow)
        end
    end
    @printf("Average time (slow kernel): %f s\n", time * 1e-9 / repeat)
    pk_slow_x = Array(d_pk_x)
    pk_slow_y = Array(d_pk_y)

    launch(k_fast)
    time = elapsed_ns() do
        for _ in 1:repeat
            launch(k_fast)
        end
    end
    @printf("Average time (fast kernel): %f s\n", time * 1e-9 / repeat)
    pk_fast_x = Array(d_pk_x)
    pk_fast_y = Array(d_pk_y)

    fail = pk_slow_x != pk_fast_x || pk_slow_y != pk_fast_y
    @printf("%s\n", fail ? "FAIL" : "PASS")
end

main(ARGS)
