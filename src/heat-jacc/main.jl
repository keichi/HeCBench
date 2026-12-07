# heat: explicit finite-difference solve of the 2D heat equation (MMS), double precision.
# Ported from heat-omp (kernels and output as in heat-cuda). Usage: julia --project=../jacc-common main.jl <n> <nsteps>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const LINE = "--------------------"  # A line for fancy output
g(x) = @sprintf("%g", x)             # std::cout << double

# Sets the mesh to an initial value, determined by the MMS scheme
@inline function initial_value(k, n::Int32, dx, length, u)
    j, i = divrem((k - 1) % Int32, n)
    y = dx * (j + 1)  # Physical y position
    x = dx * (i + 1)  # Physical x position
    @inbounds u[i + j * n + Int32(1)] = sin(acos(-1.0) * x / length) * sin(acos(-1.0) * y / length)
    return nothing
end

# Compute the next timestep, given the current timestep. nvcc contracts the
# sum into FMAs; muladd does the same here.
@inline function solve(k, n::Int32, r, r2, u, u_tmp)
    j, i = divrem((k - 1) % Int32, n)
    o = Int32(1)
    @inbounds begin
        # Boundaries are zero because the MMS solution is zero there.
        e = (i < n - o) ? u[i + o + j * n + o] : 0.0
        w = (i > 0) ? u[i - o + j * n + o] : 0.0
        s = (j < n - o) ? u[i + (j + o) * n + o] : 0.0
        nn = (j > 0) ? u[i + (j - o) * n + o] : 0.0
        u_tmp[i + j * n + o] = muladd(r, nn, muladd(r, s, muladd(r, w, muladd(r, e, r2 * u[i + j * n + o]))))
    end
    return nothing
end

# True answer given by the manufactured solution
solution(t, x, y, alpha, length) =
    exp(-2.0 * alpha * pi * pi * t / (length * length)) * sin(pi * x / length) * sin(pi * y / length)

# Computes the L2-norm of the computed grid and the MMS known solution
function l2norm(n, u, nsteps, dt, alpha, dx, length)
    time = dt * Float64(nsteps)
    l2 = 0.0
    y = dx
    for j in 0:(n - 1)
        x = dx
        for i in 0:(n - 1)
            answer = solution(time, x, y, alpha, length)
            l2 += (u[i + j * n + 1] - answer) * (u[i + j * n + 1] - answer)
            x += dx
        end
        y += dx
    end
    return sqrt(l2)
end

function main(args)
    start = time_ns()
    n = 1000
    nsteps = 10
    if length(args) == 2
        n = parse(Int, args[1])
        if n < 0
            println(stderr, "Error: n must be positive")
            exit(1)
        end
        nsteps = parse(Int, args[2])
        if nsteps < 0
            println(stderr, "Error: nsteps must be positive")
            exit(1)
        end
    end

    alpha = 0.1
    len = 1000.0
    dx = len / (n + 1)
    dt = 0.5 / nsteps
    r = alpha * dt / (dx * dx)

    print("\n MMS heat equation\n\n", LINE, "\nProblem input\n\n",
          " Grid size: ", n, " x ", n, "\n",
          " Cell width: ", g(dx), "\n",
          " Grid length: ", g(len), "x", g(len), "\n\n",
          " Alpha: ", g(alpha), "\n\n",
          " Steps: ", nsteps, "\n",
          " Total time: ", g(dt * Float64(nsteps)), "\n",
          " Time step: ", g(dt), "\n",
          " GPU device: ", JACC.backend, "\n",  # JACC does not expose the device name
          LINE, "\n")
    print("Stability\n\n", " r value: ", g(r), "\n")
    r > 0.5 && println(" Warning: unstable")
    println(LINE)

    n32 = Int32(n)
    u = JACC.zeros(Float64, n * n)
    u_tmp = JACC.zeros(Float64, n * n)
    JACC.parallel_for(range = n * n, f = initial_value, args = (n32, dx, len, u), threads = 256, shmem_size = 0)

    r2 = 1.0 - 4.0 * r
    step!(a, b) = JACC.parallel_for(range = n * n, f = solve, args = (n32, r, r2, a, b),
                                    threads = 256, shmem_size = 0, sync = false)
    step!(u, u_tmp)  # JIT warm-up; u_tmp is overwritten by the first step

    tic = time_ns()
    JACC.synchronize()
    for _ in 1:nsteps
        step!(u, u_tmp)
        u, u_tmp = u_tmp, u
    end
    JACC.synchronize()
    toc = time_ns()

    u_host = Array(u)
    norm = l2norm(n, u_host, nsteps, dt, alpha, dx, len)
    stop = time_ns()

    solve_s = (toc - tic) * 1e-9
    print("Results\n\n",
          "Error (L2norm): ", g(norm), "\n",
          "Solve time (s): ", g(solve_s), "\n",
          "Total time (s): ", g((stop - start) * 1e-9), "\n",
          "Bandwidth (GB/s): ", g(1.0e-9 * 2.0 * n * n * nsteps * sizeof(Float64) / solve_s), "\n",
          LINE, "\n")
end

main(ARGS)
