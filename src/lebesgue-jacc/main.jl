# lebesgue: Lebesgue constants of nine families of interpolation points.
# Ported from lebesgue-cuda (main.cpp, utils.cpp, reference.h, kernels.cu).
# Usage: julia --project=../jacc-common main.jl <number of points in an interval> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const r8_pi = 3.141592653589793

chebyshev1(n) = [cos(r8_pi * Float64(2 * i + 1) / Float64(2 * n)) for i in 0:(n - 1)]
chebyshev2(n) = n == 1 ? [0.0] : [cos(r8_pi * Float64(n - i - 1) / Float64(n - 1)) for i in 0:(n - 1)]
chebyshev3(n) = [cos(r8_pi * Float64(2 * n - 2 * i - 1) / Float64(2 * n + 1)) for i in 0:(n - 1)]
chebyshev4(n) = [cos(r8_pi * Float64(2 * n - 2 * i) / Float64(2 * n + 1)) for i in 0:(n - 1)]
equidistant1(n) = [Float64(-n + 1 + 2 * i) / Float64(n + 1) for i in 0:(n - 1)]
equidistant2(n) = n == 1 ? [0.0] : [Float64(-n + 1 + 2 * i) / Float64(n - 1) for i in 0:(n - 1)]
equidistant3(n) = [Float64(-n + 1 + 2 * i) / Float64(n) for i in 0:(n - 1)]
fejer1(n) = [cos(r8_pi * Float64(2 * n - 1 - 2 * i) / Float64(2 * n)) for i in 0:(n - 1)]
fejer2(n) = [cos(r8_pi * Float64(n - i) / Float64(n + 1)) for i in 0:(n - 1)]

r8vec_linspace_new(n, a, b) = n == 1 ? [(a + b) / 2.0] :
    [(Float64(n - 1 - i) * a + Float64(i) * b) / Float64(n - 1) for i in 0:(n - 1)]

# t >= 0, so its Float64 bit pattern orders like an Int64: the CUDA CAS-loop
# double atomicMax becomes a native 64-bit integer atomic max.
@inline function lebesgue_kernel(j, lmax, linterp, xfun, x, n::Int32, nfun::Int32)
    t = 0.0
    @inbounds xj = xfun[j]
    for i1 in Int32(1):n
        l = 1.0  # linterp[i1*nfun+j], kept in a register and stored once
        for i2 in Int32(1):n
            if i1 != i2
                @inbounds l = l * (xj - x[i2]) / (x[i1] - x[i2])
            end
        end
        @inbounds linterp[(i1 - Int32(1)) * nfun + j] = l
        t += abs(l)
    end
    key = reinterpret(Int64, t)
    @inbounds if key > lmax[1]  # read first and skip when not larger, as the CAS loop does
        JACC.@atomic :monotonic lmax[1] max key
    end
    return nothing
end

function lebesgue_function(n, x, nfun, xfun)
    d_max = JACC.zeros(Int64, 1)  # cudaMemcpy of lmax = 0.0
    d_interp = JACC.array(Float64, n * nfun)
    d_x = JACC.array(x)
    d_xfun = JACC.array(xfun)
    JACC.parallel_for(range = nfun, f = lebesgue_kernel,
                      args = (d_max, d_interp, d_xfun, d_x, Int32(n), Int32(nfun)),
                      sync = false, shmem_size = 0)
    lmax = reinterpret(Float64, Array(d_max)[1])
    finalize(d_max); finalize(d_interp); finalize(d_x); finalize(d_xfun)
    return lmax
end

# lmax is always 1 when n = 1
lebesgue_constant(n, x, nfun, xfun) = n > 1 ? lebesgue_function(n, x, nfun, xfun) : 1.0

function timed_constant(n, x, nfun, xfun)
    r = Ref(0.0)
    t = elapsed_ns(() -> (r[] = lebesgue_constant(n, x, nfun, xfun)))
    return r[], t
end

function verify(res, n, x, nfun, xfun)
    chunks = collect(Iterators.partition(1:nfun, cld(nfun, 4 * Threads.nthreads())))
    cmax = zeros(Float64, length(chunks))
    Threads.@threads for c in eachindex(chunks)
        m = 0.0
        for j in chunks[c]
            t = 0.0
            for i1 in 1:n
                l = 1.0
                for i2 in 1:n
                    if i1 != i2
                        l = l * (xfun[j] - x[i2]) / (x[i1] - x[i2])
                    end
                end
                t += abs(l)
            end
            m = m > t ? m : t
        end
        cmax[c] = m
    end
    lmax = 0.0
    for m in cmax
        lmax = lmax > m ? lmax : m
    end
    return abs(res - lmax) <= 1e-6
end

function run_test(k, name, points, nfun)
    @printf("\n")
    @printf("LEBESGUE_TEST%02d:\n", k)
    @printf("  Analyze %s points.\n", name)
    xfun = r8vec_linspace_new(nfun, -1.0, +1.0)
    n_max = 11
    l = zeros(Float64, n_max)
    total_time = 0.0f0
    ok = true
    for n in 1:n_max
        x = points(n)
        l[n], time = timed_constant(n, x, nfun, xfun)
        total_time += time
        ok &= verify(l[n], n, x, nfun, xfun)
    end
    @printf("  Total kernel execution time %f (s)\n", total_time * 1.0f-9)
    @printf("  %s\n", ok ? "PASS" : "FAIL")
end

const MONTHS = ("January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December")

# strftime("%d %B %Y %I:%M:%S %p") in the C locale (Libc.strftime follows the user's locale)
function timestamp()
    tm = Libc.TmStruct(time())
    h12 = tm.hour % 12 == 0 ? 12 : tm.hour % 12
    @printf("%02d %s %d %02d:%02d:%02d %s\n", tm.mday, MONTHS[tm.month + 1], tm.year + 1900,
            h12, tm.min, tm.sec, tm.hour < 12 ? "AM" : "PM")
end

const TESTS = (("Chebyshev1", chebyshev1), ("Chebyshev2", chebyshev2), ("Chebyshev3", chebyshev3),
               ("Chebyshev4", chebyshev4), ("Equidistant1", equidistant1), ("Equidistant2", equidistant2),
               ("Equidistant3", equidistant3), ("Fejer1", fejer1), ("Fejer2", fejer2))

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of points in an interval> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nfun = parse(Int, args[1])
    repeat = parse(Int, args[2])

    # JIT warm-up with a small call (the timed region includes allocation and transfers)
    xw = chebyshev1(3)
    timed_constant(3, xw, 16, r8vec_linspace_new(16, -1.0, 1.0))

    @printf("\n")
    @printf("LEBESGUE_TEST\n")
    for _ in 1:repeat
        timestamp()
        for (k, (name, points)) in enumerate(TESTS)
            run_test(k, name, points, nfun)
        end
        timestamp()
    end
end

main(ARGS)
