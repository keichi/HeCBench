# jacobi: Jacobi relaxation on a 2D grid until the RMS update falls below a tolerance.
# Ported from jacobi-omp (pointer swap and per-iteration error copy as in jacobi-cuda).
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N = 2048
IDX(i, j) = i + j * N + 1  # 0-based (i, j) -> 1-based linear index

# The CUDA kernel reduces the error per block (shared memory + warp shuffles)
# and adds one value per block atomically. Here each work item marches along j
# over ROWS rows of one column i (neighbours in registers) and adds its partial
# error to one of SLOTS slots; the host sums the slots.
const ROWS = Int32(16)
const SLOTS = 1024

@inline function jacobi_step(w, f, f_old, err)
    n = Int32(N)
    c, i = divrem((w - 1) % Int32, n)  # consecutive work items: consecutive i
    e = 0.0f0
    if i >= Int32(1) && i <= n - Int32(2)
        j0 = c * ROWS + Int32(1)
        j1 = min(j0 + ROWS - Int32(1), n - Int32(2))
        @inbounds down = f_old[(j0 - Int32(1)) * n + i + Int32(1)]
        @inbounds mid = f_old[j0 * n + i + Int32(1)]
        for j in j0:j1
            base = j * n + i + Int32(1)
            @inbounds up = f_old[base + n]
            @inbounds t = 0.25f0 * (f_old[base + Int32(1)] + f_old[base - Int32(1)] + up + down)
            @inbounds f[base] = t
            df = t - mid
            e += df * df
            down, mid = mid, up
        end
        JACC.@atomic :monotonic err[(w - 1) % SLOTS + 1] += e
    end
    return nothing
end

@inline zero_kernel(i, a) = (@inbounds a[i] = 0.0f0; nothing)

const NCHUNK = cld(N - 2, Int(ROWS))

function step!(f, f_old, err)
    JACC.parallel_for(range = SLOTS, f = zero_kernel, args = (err,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = N * NCHUNK, f = jacobi_step, args = (f, f_old, err),
                      sync = false, threads = 256, shmem_size = 0)
end

function initialize_data(f)
    for j in 0:N-1, i in 0:N-1
        if i == 0 || i == N - 1
            f[IDX(i, j)] = sin(Float32(j * 2 * pi / (N - 1)))
        elseif j == 0 || j == N - 1
            f[IDX(i, j)] = sin(Float32(i * 2 * pi / (N - 1)))
        else
            f[IDX(i, j)] = 0.0f0
        end
    end
end

# Port of verify_solution in jacobi-cuda/reference.h.
function verify_solution(n, f, f_init, tolerance)
    errors = 0
    s = 0.0
    for j in 0:n-1, i in 0:n-1
        x = f[i + j * n + 1]
        if i == 0 || i == n - 1 || j == 0 || j == n - 1
            if x != f_init[i + j * n + 1]
                errors += 1
                errors <= 10 && @printf("Boundary (%d, %d): %f != %f\n", i, j, x, f_init[i + j * n + 1])
            end
        else
            t = 0.25f0 * (f[(i - 1) + j * n + 1] + f[(i + 1) + j * n + 1] +
                          f[i + (j - 1) * n + 1] + f[i + (j + 1) * n + 1])
            df = Float64(t) - x
            s += df * df
        end
    end
    rms = sqrt(s / (Float64(n) * n))
    if !(rms <= 1.01 * tolerance)
        @printf("Update of one more Jacobi step on the host: %e > %e\n", rms, Float64(tolerance))
        errors += 1
    end
    return errors == 0
end

function main()
    # JIT warm-up on scratch arrays, before the wall clock starts
    let a = JACC.zeros(Float32, N * N), b = JACC.zeros(Float32, N * N), e = JACC.zeros(Float32, SLOTS)
        step!(a, b, e); JACC.synchronize(); sum(Array(e))
    end

    start_time = time_ns()
    f = Vector{Float32}(undef, N * N)
    f_old = Vector{Float32}(undef, N * N)
    initialize_data(f)
    initialize_data(f_old)

    d_f = JACC.array(f)
    d_f_old = JACC.array(f_old)
    d_error = JACC.zeros(Float32, SLOTS)

    error = floatmax(Float32)
    tolerance = 1.0f-5
    max_iters = 10000
    num_iters = 0

    JACC.synchronize()
    start = time_ns()
    while error > tolerance && num_iters < max_iters
        step!(d_f, d_f_old, d_error)
        d_f, d_f_old = d_f_old, d_f
        error = sum(Array(d_error))
        error = sqrt(error / Float32(N * N))
        if num_iters % 1000 == 0
            @printf("Error after iteration %d = %g\n", num_iters, error)
        end
        num_iters += 1
    end
    JACC.synchronize()
    t = time_ns() - start
    @printf("Average execution time per iteration: %g (s)\n", (Float32(t) * 1.0f-9) / num_iters)

    # The latest solution is in d_f_old after the swap
    f = Array(d_f_old)

    if error <= tolerance && num_iters < max_iters && verify_solution(N, f, f_old, tolerance)
        println("PASS")
    else
        println("FAIL")
        exit(255)
    end

    duration = (time_ns() - start_time) * 1e-9
    @printf("Total elapsed time: %.4g seconds\n", duration)
end

main()
