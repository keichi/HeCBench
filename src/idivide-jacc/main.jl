# idivide: fast integer division by a run-time constant (Hacker's Delight
# magic numbers, int_fastdiv) against plain division.
# Ported from idivide-cuda (the -omp version is the same). Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct IntFastDiv
    d::Int32
    M::Int32
    s::Int32
    n_add_sign::Int32
end

# update_magic_numbers (Hacker's Delight, 2nd ed., chapter 10)
function IntFastDiv(d::Int32)
    d == 1 && return IntFastDiv(d, 0, -1, 1)
    d == -1 && return IntFastDiv(d, 0, -1, -1)
    two31 = 0x80000000
    ad = d < 0 ? -d % UInt32 : d == 0 ? UInt32(1) : d % UInt32
    t = two31 + ((d % UInt32) >> 31)
    anc = t - UInt32(1) - t % ad
    p = Int32(31)
    q1 = two31 ÷ anc
    r1 = two31 - q1 * anc
    q2 = two31 ÷ ad
    r2 = two31 - q2 * ad
    while true
        p += Int32(1)
        q1 = UInt32(2) * q1
        r1 = UInt32(2) * r1
        if r1 >= anc
            q1 += UInt32(1)
            r1 -= anc
        end
        q2 = UInt32(2) * q2
        r2 = UInt32(2) * r2
        if r2 >= ad
            q2 += UInt32(1)
            r2 -= ad
        end
        delta = ad - r2
        (q1 < delta || (q1 == delta && r1 == 0)) || break
    end
    M = (q2 + UInt32(1)) % Int32
    d < 0 && (M = -M)
    s = p - Int32(32)
    n_add_sign = (d > 0 && M < 0) ? Int32(1) : (d < 0 && M > 0) ? Int32(-1) : Int32(0)
    return IntFastDiv(d, M, s, n_add_sign)
end

# C int division (truncating, no zero/overflow check, as in the original)
@inline cdiv(n::Int32, d::Int32) = Base.sdiv_int(n, d)

@inline function cdiv(n::Int32, f::IntFastDiv)
    q = (((Int64(f.M) * Int64(n)) % UInt64) >> 32) % Int32
    q += n * f.n_add_sign
    if f.s >= 0
        q >>= (f.s & Int32(31))  # arithmetic shift
        q += ((q % UInt32) >> 31) % Int32
    end
    return q
end

@inline function throughput_test(i, d1, d2, d3, dummy::Int32, buf)
    x = (i - 1) % Int32
    x1 = cdiv(x, d1)
    x2 = cdiv(x, d2)
    x3 = cdiv(x, d3)
    aggregate = x1 + x2 + x3
    (aggregate != 0 && dummy != 0) && (@inbounds buf[1] = aggregate)
    return nothing
end

@inline function latency_test(i, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, dummy::Int32, buf)
    x = (i - 1) % Int32
    x = cdiv(x, d1)
    x = cdiv(x, d2)
    x = cdiv(x, d3)
    x = cdiv(x, d4)
    x = cdiv(x, d5)
    x = cdiv(x, d6)
    x = cdiv(x, d7)
    x = cdiv(x, d8)
    x = cdiv(x, d9)
    x = cdiv(x, d10)
    (x != 0 && dummy != 0) && (@inbounds buf[1] = x)
    return nothing
end

@inline function record_error(results, divident, quotient, fast_quotient)
    @inbounds if quotient != fast_quotient
        error_id = (JACC.@atomic :monotonic results[1] += Int32(1)) - Int32(1)
        if error_id == 0
            results[2] = divident
            results[3] = quotient
            results[4] = fast_quotient
        end
    end
end

@inline function check(i, divisor::IntFastDiv, results)
    divident = (i - 1) % Int32
    record_error(results, divident, cdiv(divident, divisor.d), cdiv(divident, divisor))
    divident = -divident
    record_error(results, divident, cdiv(divident, divisor.d), cdiv(divident, divisor))
    return nothing
end

# Functional test returns 1 when it fails; otherwise it returns 0
function test()
    blocks = 256
    divisor_count = 100000
    divident_count = 1000000
    grids = cld(divident_count, blocks)

    buf = zeros(Int32, 4)
    buf_d = JACC.array(Int32, 4)

    println("Running functional test on ", divisor_count, " divisors, with ",
            grids * blocks, " dividents for each divisor")

    for d in 1:divisor_count-1
        for sign in (1, -1)
            divisor = Int32(d * sign)
            fill!(buf_d, Int32(0))
            JACC.parallel_for(range = grids * blocks, f = check, args = (IntFastDiv(divisor), buf_d),
                              sync = false, shmem_size = 0)
            copyto!(buf, buf_d)
            if buf[1] > 0
                println(buf[1], " wrong results, one of them is for divident ", buf[2],
                        ", correct quotient = ", buf[3], ", fast computed quotient = ", buf[4])
                return 1
            end
        end
    end
    return 0
end

function main(args)
    if length(args) != 1
        println(stderr, "Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    test() != 0 && exit(1)

    grids = 32 * 1024
    blocks = 256
    n = grids * blocks
    buf = JACC.array(Int32, 1)
    f3, f5, f7 = IntFastDiv.(Int32.((3, 5, 7)))
    lat_int = Int32.((1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
    lat_fast = IntFastDiv.(lat_int)
    tp_int!() = JACC.parallel_for(range = n, f = throughput_test, args = (Int32(3), Int32(5), Int32(7), Int32(0), buf),
                                  sync = false, shmem_size = 0)
    tp_fast!() = JACC.parallel_for(range = n, f = throughput_test, args = (f3, f5, f7, Int32(0), buf),
                                   sync = false, shmem_size = 0)
    lt_int!() = JACC.parallel_for(range = n, f = latency_test, args = (lat_int..., Int32(0), buf),
                                  sync = false, shmem_size = 0)
    lt_fast!() = JACC.parallel_for(range = n, f = latency_test, args = (lat_fast..., Int32(0), buf),
                                   sync = false, shmem_size = 0)

    tp_slow = () -> foreach(_ -> tp_int!(), 1:repeat)
    tp_fastw = () -> foreach(_ -> tp_fast!(), 1:repeat)
    lt_slow = () -> foreach(_ -> lt_int!(), 1:repeat)
    lt_fastw = () -> foreach(_ -> lt_fast!(), 1:repeat)

    # warmup may be needed for accurate performance measurement with chrono
    for i in 1:100
        tp_int!()
        tp_fast!()
    end
    elapsed_ns(tp_slow); elapsed_ns(tp_fastw)  # JIT warm-up of the timed closures

    println("THROUGHPUT TEST")
    print("Benchmarking plain division by constant... ")
    slow = elapsed_ns(tp_slow) * 1e-9
    @printf("%g seconds\n", slow)
    print("Benchmarking fast division by constant... ")
    fast = elapsed_ns(tp_fastw) * 1e-9
    @printf("%g seconds\n", fast)
    @printf("Speedup = %g\n", slow / fast)

    # warmup
    for i in 1:100
        lt_int!()
        lt_fast!()
    end
    elapsed_ns(lt_slow); elapsed_ns(lt_fastw)  # JIT warm-up of the timed closures

    println("LATENCY TEST")
    print("Benchmarking plain division by constant... ")
    slow = elapsed_ns(lt_slow) * 1e-9
    @printf("%g seconds\n", slow)
    print("Benchmarking fast division by constant... ")
    fast = elapsed_ns(lt_fastw) * 1e-9
    @printf("%g seconds\n", fast)
    @printf("Speedup = %g\n", slow / fast)
end

main(ARGS)
