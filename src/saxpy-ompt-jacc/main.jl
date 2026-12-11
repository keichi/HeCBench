# saxpy-ompt: y := a * x + y on the host and in six device implementations
# (OpenMP target loops with different team/thread layouts and unrolling, and
# cublasSaxpy), reported as MB/s. Ported from saxpy-ompt-cuda.
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TWO26 = 1 << 26
const NLUP = 32

wtcalc = 0.0  # walltime of the calculation kernel (seconds), < 0: not accumulated

function check1ns()
    res = zeros(Int64, 2)  # struct timespec
    if ccall((:clock_getres, "libc.so.6"), Cint, (Cint, Ptr{Int64}), 0, res) != 0
        println("error: clock_getres")
        exit(1)
    end
    @assert res[2] == 1
end

function hsaxpy(n, a::Float32, x, y)
    global wtcalc
    t0 = time_ns()
    Threads.@threads for c in 1:Threads.nthreads()
        lo = (c - 1) * n ÷ Threads.nthreads() + 1
        hi = c * n ÷ Threads.nthreads()
        @inbounds @simd for i in lo:hi
            y[i] = a * x[i] + y[i]
        end
    end
    t1 = time_ns()
    wtcalc >= 0.0 && (wtcalc += 1.0e-9 * (t1 - t0))
end

# impl 0 and 1: one item per element
@inline function saxpy_k(i, a::Float32, x, y)
    @inbounds y[i] = a * x[i] + y[i]
    return nothing
end

# impl 2 and 3: 16x unrolled, item i handles i, i + m, ..., i + 15m
@inline function saxpy16_k(i, a::Float32, m::Int32, x, y)
    Base.Cartesian.@nexprs 16 k -> begin
        j = (i - 1) % Int32 + Int32(k - 1) * m + Int32(1)
        @inbounds y[j] = a * x[j] + y[j]
    end
    return nothing
end

# impl 4: the vector as a 65536 x 1024 matrix, collapsed (j, i < 512) loop, 2x i unrolling
@inline function saxpy_mat_k(i, a::Float32, x, y)
    k = (i - 1) % Int32
    j = k >> 9
    ii = k & Int32(511)
    p = j * Int32(1024) + ii + Int32(1)
    @inbounds y[p] += a * x[p]
    @inbounds y[p + 512] += a * x[p + 512]
    return nothing
end

function asaxpy(n, a::Float32, x, y, ial)
    global wtcalc
    m = Int32(n >> 4)
    # target data map(to: x) map(tofrom: y)
    x_dev = JACC.array(x)
    y_dev = JACC.array(y)
    t = elapsed_ns() do
        if ial == 0
            JACC.parallel_for(range = n, f = saxpy_k, args = (a, x_dev, y_dev), sync = false,
                              threads = 128, shmem_size = 0)
        elseif ial == 1
            JACC.parallel_for(range = n, f = saxpy_k, args = (a, x_dev, y_dev), sync = false,
                              threads = 1024, shmem_size = 0)
        elseif ial == 2 || ial == 3
            JACC.parallel_for(range = Int(m), f = saxpy16_k, args = (a, m, x_dev, y_dev), sync = false,
                              threads = 128, shmem_size = 0)
        elseif ial == 4
            JACC.parallel_for(range = 65536 * 512, f = saxpy_mat_k, args = (a, x_dev, y_dev), sync = false,
                              threads = 512, shmem_size = 0)
        else
            # cublasSaxpy: plain JACC kernel (no vendor library)
            JACC.parallel_for(range = n, f = saxpy_k, args = (a, x_dev, y_dev), sync = false,
                              shmem_size = 0)
        end
    end
    copyto!(y, 1, y_dev, 1, n)
    finalize(x_dev)
    finalize(y_dev)
    wtcalc >= 0.0 && (wtcalc += 1.0e-9 * t)
end

function maxerr(yaccl, yhost, n)
    maxabserr = -1.0f0
    for i in 1:n
        e = abs(yaccl[i] - yhost[i])
        maxabserr = e > maxabserr ? e : maxabserr
    end
    return maxabserr
end

function main()
    global wtcalc
    check1ns()
    println("The system supports 1 ns time resolution")
    a = 2.0f0
    n = TWO26
    nbytes = sizeof(Float32) * n
    x = Vector{Float32}(undef, n)
    y = Vector{Float32}(undef, n)
    yhost = Vector{Float32}(undef, n)
    yaccl = Vector{Float32}(undef, n)
    # the original draws rand() inside an omp parallel for (order unspecified); drawn serially here
    g = CRand(1)
    for i in 1:n
        x[i] = (crand(g) % Int32(32)) / 32.0f0
        y[i] = (crand(g) % Int32(32)) / 32.0f0
        yhost[i] = a * x[i] + y[i]
        yaccl[i] = 0.0f0
    end
    @printf("total size of x and y is %9.1f MB\n", 2.0 * nbytes / (1 << 20))
    @printf("tests are averaged over %2d loops\n", NLUP)

    # saxpy on host
    copyto!(yaccl, y)
    wtcalc = -1.0
    hsaxpy(n, a, x, yaccl)  # skip 1st run for timing
    maxabserr = maxerr(yaccl, yhost, n)
    hsaxpy(n, a, x, yaccl)  # skip 2nd run for timing
    wtcalc = 0.0
    t0 = time_ns()
    for ilup in 1:1
        hsaxpy(n, a, x, yaccl)
    end
    wt = 1.0e-9 * (time_ns() - t0)
    @printf("saxpy on host: %9.1f MB/s %9.1f MB/s maxabserr = %9.1f\n",
            3.0 * nbytes / ((1 << 20) * wt), 3.0 * nbytes / ((1 << 20) * wtcalc), maxabserr)

    # saxpy on accl
    for ial in 0:5
        copyto!(yaccl, y)
        wtcalc = -1.0
        asaxpy(n, a, x, yaccl, ial)  # skip 1st run for timing (also JIT warm-up)
        maxabserr = maxerr(yaccl, yhost, n)
        asaxpy(n, a, x, yaccl, ial)  # skip 2nd run for timing
        wtcalc = 0.0
        t0 = time_ns()
        for ilup in 1:NLUP
            asaxpy(n, a, x, yaccl, ial)
        end
        wt = 1.0e-9 * (time_ns() - t0)
        @printf("saxpy on accl (impl. %d)\ntotal: %9.1f MB/s kernel: %9.1f MB/s maxabserr = %9.1f\n\n",
                ial, NLUP * 3.0 * nbytes / ((1 << 20) * wt),
                NLUP * 3.0 * nbytes / ((1 << 20) * wtcalc), maxabserr)
    end
end

main()
