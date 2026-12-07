# mr: Miller-Rabin primality test of 32-bit integers (straightforward and
# Montgomery versions). Ported from mr-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BENCHMARK_ITERATIONS = 100000
const BASES_CNT32 = 3
const bases32 = UInt32[2, 7, 61]
const SIZES_CNT32 = 4
const bits32 = (8, 16, 24, 32)
const mask32 = (0xFF, 0xFFFF, 0xFFFFFF, 0xFFFFFFFF) .% UInt32

# 64-bit unsigned remainder with C semantics (n is never 0 here)
@inline urem64(a::UInt64, b::UInt64) = Core.Intrinsics.urem_int(a, b)

# --- myrand.h: xorshift128 ---
mutable struct XorShift
    x::UInt32; y::UInt32; z::UInt32; w::UInt32
end
const rng = XorShift(0, 0, 0, 0)
myseed() = (rng.x = 123456789; rng.y = 362436069; rng.z = 521288629; rng.w = 88675123; nothing)
function myrand32()
    t = rng.x ⊻ (rng.x << 11)
    rng.x = rng.y; rng.y = rng.z; rng.z = rng.w
    rng.w = rng.w ⊻ (rng.w >> 19) ⊻ (t ⊻ (t >> 8))
    return rng.w
end

# --- sprp32.h ---
@inline function mont_prod32(a::UInt32, b::UInt32, n::UInt32, npi::UInt32)
    t = UInt64(a) * b
    m = (t % UInt32) * npi
    u = ((t + UInt64(m) * n) >> 32) % UInt32  # (t + m*n may overflow)
    # overflow fix
    u < (t >> 32) && return u - n
    return u >= n ? u - n : u
end

@inline mont_square32(a, n, npi) = mont_prod32(a, a, n, npi)

const inv_mask = (255,85,51,73,199,93,59,17,15,229,195,89,215,237,203,33,31,117,83,105,231,125,91,49,47,5,227,121,247,13,235,65,63,149,115,137,7,157,123,81,79,37,3,153,23,45,11,97,95,181,147,169,39,189,155,113,111,69,35,185,55,77,43,129,127,213,179,201,71,221,187,145,143,101,67,217,87,109,75,161,159,245,211,233,103,253,219,177,175,133,99,249,119,141,107,193,191,21,243,9,135,29,251,209,207,165,131,25,151,173,139,225,223,53,19,41,167,61,27,241,239,197,163,57,183,205,171,1) .% UInt8

# returns -a^-1 mod 2^32 (a must be odd)
@inline function modular_inverse32(a::UInt32)
    ret = UInt32(@inbounds inv_mask[((a >> 1) & UInt32(127)) + 1])
    ret *= UInt32(2) + a * ret
    ret *= UInt32(2) + a * ret
    return ret
end

# returns 2^32 mod n
@inline function compute_modn32(n::UInt32)
    if n <= (UInt32(1) << 31)
        res = Core.Intrinsics.urem_int(UInt32(1) << 31, n) << 1
        return res < n ? res : res - n
    else
        return -n
    end
end

@inline function efficient_mr32(bases, cnt::Int32, n::UInt32)
    npi = modular_inverse32(n)
    r = compute_modn32(n)
    u = n - UInt32(1)
    nr = n - r
    t = Int32(0)
    while u & UInt32(1) == 0  # while even
        t += Int32(1)
        u >>= 1
    end
    for j in Int32(1):cnt
        a = @inbounds bases[j]
        d = r
        u_copy = u
        A = urem64(UInt64(a) << 32, UInt64(n)) % UInt32
        A == 0 && continue  # PRIME in subtest
        # compute a^u mod n
        while true
            u_copy & UInt32(1) != 0 && (d = mont_prod32(d, A, n, npi))
            A = mont_square32(A, n, npi)
            u_copy >>= 1
            u_copy == 0 && break
        end
        (d == r || d == nr) && continue  # PRIME in subtest
        i = Int32(1)
        while i < t
            d = mont_square32(d, n, npi)
            d == r && return Int32(0)
            d == nr && break  # PRIME in subtest
            i += Int32(1)
        end
        i == t && return Int32(0)
    end
    return Int32(1)
end

# --- sprp32_sf.h ---
@inline function modular_exponentiation32(a::UInt32, b::UInt32, n::UInt32)
    d = UInt64(1)
    A = UInt64(a)
    while true
        b & UInt32(1) != 0 && (d = urem64(d * A, UInt64(n)))
        A = urem64(A * A, UInt64(n))
        b >>= 1
        b == 0 && break
    end
    return d % UInt32
end

@inline square_modulo32(a::UInt32, n::UInt32) = urem64(UInt64(a) * a, UInt64(n)) % UInt32

@inline function straightforward_mr32(bases, bases_cnt::Int32, n::UInt32)
    u = n - UInt32(1)
    t = Int32(0)
    while u % UInt32(2) == 0  # while even
        t += Int32(1)
        u >>= 1
    end
    for j in Int32(1):bases_cnt
        a = @inbounds bases[j]
        a >= n && (a = Core.Intrinsics.urem_int(a, n))
        a == 0 && continue
        x = modular_exponentiation32(a, u, n)
        (x == 1 || x == n - UInt32(1)) && continue
        i = Int32(1)
        while i < t
            x = square_modulo32(x, n)
            x == 1 && return Int32(0)
            x == n - UInt32(1) && break
            i += Int32(1)
        end
        # if we didn't break, the number is composite
        i == t && return Int32(0)
    end
    return Int32(1)
end

# The CUDA kernels do one atomicAdd per base count; the three results of a
# work item are summed first (integer sum, same total) and added once.
@inline function mr32_sf(j, bases, n32, val)
    n = @inbounds n32[j]
    s = Int32(0)
    for cnt in Int32(1):Int32(BASES_CNT32)
        s += straightforward_mr32(bases, cnt, n)
    end
    JACC.@atomic :monotonic val[1] += s
    return nothing
end

@inline function mr32_eff(j, bases, n32, val)
    n = @inbounds n32[j]
    s = Int32(0)
    for cnt in Int32(1):Int32(BASES_CNT32)
        s += efficient_mr32(bases, cnt, n)
    end
    JACC.@atomic :monotonic val[1] += s
    return nothing
end

# --- benchmark.h ---
const WHEEL_PRODUCT = 105
# wheel contains only odd numbers
const distancewheel = (0,8,6,4,2,0,0,2,0,0,2,0,4,2,0,0,4,2,0,2,0,0,2,0,4,2,0,4,2,0,0,4,2,0,2,
  0,0,4,2,0,2,0,4,2,0,6,4,2,0,2,0,0,2,0,0,2,0,6,4,2,0,4,2,0,2,0,4,2,0,0,
  2,0,4,2,0,0,4,2,0,4,2,0,2,0,0,2,0,4,2,0,0,4,2,0,2,0,0,2,0,0,8,6,4,2,0)
const wheeladvance = (10,0,0,0,0,2,4,0,2,4,0,6,0,0,2,6,0,0,4,0,2,4,0,6,0,0,6,0,0,2,6,0,0,4,0,
  2,6,0,0,4,0,6,0,0,8,0,0,0,4,0,2,4,0,2,4,0,8,0,0,0,6,0,0,4,0,6,0,0,2,4,
  0,6,0,0,2,6,0,0,6,0,0,4,0,2,4,0,6,0,0,2,6,0,0,4,0,2,4,0,2,10,0,0,0,0,2)

const n32 = [zeros(UInt32, BENCHMARK_ITERATIONS) for _ in 1:SIZES_CNT32]

function set_nprimes()
    myseed()
    for i in 1:SIZES_CNT32
        # simple PRIMEINC method - uniformity isn't important
        for j in 1:BENCHMARK_ITERATIONS
            n = (myrand32() & mask32[i]) | UInt32(1)
            n += UInt32(distancewheel[(n >> 1) % WHEEL_PRODUCT + 1])
            n < 5 && (n = UInt32(5))
            while efficient_mr32(bases32, Int32(3), n) == 0
                n += UInt32(wheeladvance[(n >> 1) % WHEEL_PRODUCT + 1])
            end
            n32[i][j] = n
        end
    end
end

function set_nintegers()
    myseed()
    for i in 1:SIZES_CNT32
        for j in 1:BENCHMARK_ITERATIONS
            n = (myrand32() & mask32[i]) | UInt32(1)
            n < 5 && (n = UInt32(5))
            n32[i][j] = n
        end
    end
end

function print_results(time_vals)
    print("         ")
    for i in 1:SIZES_CNT32
        @printf("|    %2d-bit integer   ", bits32[i])
    end
    print("\n  bases  ")
    for i in 1:SIZES_CNT32
        print("|  effcnt  |  simple  ")
    end
    println()
    for i in 1:BASES_CNT32
        @printf(" %d base%s", i, i != 1 ? "s" : " ")
        for j in 1:SIZES_CNT32
            @printf(" | %5d ns", time_vals[j, i, 1] ÷ BENCHMARK_ITERATIONS)
            @printf(" | %5d ns", time_vals[j, i, 2] ÷ BENCHMARK_ITERATIONS)
        end
        println()
    end
    println()
end

function device_time(kernel, d_bases32, d_n32, d_val, repeat)
    time = 0.0
    for _ in 1:repeat
        fill!(d_val, Int32(0))  # cudaMemset
        time += elapsed_ns() do
            JACC.parallel_for(range = BENCHMARK_ITERATIONS, f = kernel,
                              args = (d_bases32, d_n32, d_val),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    return time / repeat
end

function run_benchmark(repeat)
    time_vals = zeros(UInt64, SIZES_CNT32, BASES_CNT32, 2)
    d_bases32 = JACC.array(bases32)
    d_n32 = JACC.zeros(UInt32, BENCHMARK_ITERATIONS)
    d_val = JACC.zeros(Int32, 1)

    println("Starting benchmark...")
    ok = true
    mr32_sf_time = 0.0
    mr32_eff_time = 0.0

    # JIT warm-up of both kernels
    device_time(mr32_sf, d_bases32, d_n32, d_val, 1)
    device_time(mr32_eff, d_bases32, d_n32, d_val, 1)

    for i in 1:SIZES_CNT32
        val_ref = val_eff = 0
        copyto!(d_n32, n32[i])

        for cnt in 1:BASES_CNT32
            start = time_ns()
            for j in 1:BENCHMARK_ITERATIONS
                val_eff += efficient_mr32(bases32, Int32(cnt), n32[i][j])
            end
            time_vals[i, cnt, 1] = time_ns() - start
        end
        for cnt in 1:BASES_CNT32
            start = time_ns()
            for j in 1:BENCHMARK_ITERATIONS
                val_ref += straightforward_mr32(bases32, Int32(cnt), n32[i][j])
            end
            time_vals[i, cnt, 2] = time_ns() - start
        end

        # verify the results of simple and efficient versions on a host
        if val_ref != val_eff
            ok = false
            @printf(stderr, "Results mismatch: val_ref = %d, val_eff = %d\n", val_ref, val_eff)
            break
        end

        mr32_sf_time += device_time(mr32_sf, d_bases32, d_n32, d_val, repeat)
        val_dev = Array(d_val)[1]
        if val_ref != val_dev
            ok = false
            @printf(stderr, "Results mismatch: val_dev = %d, val_ref = %d\n", val_dev, val_ref)
            break
        end

        mr32_eff_time += device_time(mr32_eff, d_bases32, d_n32, d_val, repeat)
        val_dev = Array(d_val)[1]
        if val_ref != val_dev
            ok = false
            @printf(stderr, "Results mismatch: val_dev = %d, val_ref = %d\n", val_dev, val_ref)
            break
        end
    end

    @printf("Total kernel execution time (mr32_simple  ): %f (ms)\n", mr32_sf_time * 1e-6)
    @printf("Total kernel execution time (mr32_efficent): %f (ms)\n", mr32_eff_time * 1e-6)
    println(ok ? "PASS" : "FAIL")

    # device results are not included
    print_results(time_vals)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    repeat <= 0 && exit(1)

    println("Setting random primes...")
    set_nprimes()
    run_benchmark(repeat)

    println("Setting random odd integers...")
    set_nintegers()
    run_benchmark(repeat)
end

main(ARGS)
