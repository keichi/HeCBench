# feynman-kac: Feynman-Kac estimate of the solution of a 2D elliptic PDE on an
# ellipse by Brownian random walks. Ported from feynman-kac-cuda (the -omp
# version indexes the grid from 0 instead of 1 and reduces instead of using
# atomics). Usage: julia --project=../jacc-common main.jl <iterations>
#
# The 16x16 2D grid becomes a 1D range with i (x) fastest; the n_inside and
# err atomicAdds are :monotonic atomics.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function i4_ceiling(x::Float64)
    value = unsafe_trunc(Int32, x)
    value < x && (value += Int32(1))
    return value
end

@inline potential(a, b, x, y) = 2.0 * ((x / a / a)^2.0 + (y / b / b)^2.0) + 1.0 / a / a + 1.0 / b / b

@inline function r8_uniform_01(seed::Int32)
    k = seed ÷ Int32(127773)
    seed = Int32(16807) * (seed - k * Int32(127773)) - k * Int32(2836)
    if seed < Int32(0)
        seed += Int32(2147483647)
    end
    return Float64(seed) * 4.656612875E-10, seed
end

@inline function fk_kernel(idx, ni::Int32, nj::Int32, seed::Int32, N::Int32, a::Float64, b::Float64,
                           h::Float64, rth::Float64, n_inside, err)
    i0 = (idx - 1) % Int32
    i = i0 % ni + Int32(1)
    j = i0 ÷ ni + Int32(1)
    x = (Float64(nj - j) * (-a) + Float64(j - Int32(1)) * a) / Float64(nj - Int32(1))
    y = (Float64(ni - i) * (-b) + Float64(i - Int32(1)) * b) / Float64(ni - Int32(1))
    chk = (x / a)^2.0 + (y / b)^2.0
    if !(1.0 < chk)
        @inbounds JACC.@atomic :monotonic n_inside[1] += Int32(1)
        w_exact = exp((x / a)^2.0 + (y / b)^2.0 - 1.0)
        wt = 0.0
        for k in Int32(1):N
            x1 = x
            x2 = y
            w = 1.0
            chk = 0.0
            while chk < 1.0
                ut, seed = r8_uniform_01(seed)
                if ut < 1.0 / 2.0
                    us, seed = r8_uniform_01(seed)
                    us -= 0.5
                    dx = us < 0.0 ? -rth : rth
                else
                    dx = 0.0
                end
                ut, seed = r8_uniform_01(seed)
                if ut < 1.0 / 2.0
                    us, seed = r8_uniform_01(seed)
                    us -= 0.5
                    dy = us < 0.0 ? -rth : rth
                else
                    dy = 0.0
                end
                vs = potential(a, b, x1, x2)
                x1 = x1 + dx
                x2 = x2 + dy
                vh = potential(a, b, x1, x2)
                we = (1.0 - h * vs) * w
                w = w - 0.5 * h * (vh * we + vs * w)
                chk = (x1 / a)^2.0 + (x2 / b)^2.0
            end
            wt += w
        end
        wt /= Float64(N)
        @inbounds JACC.@atomic :monotonic err[1] += (w_exact - wt)^2.0
    end
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    a = 2.0
    b = 1.0
    dim = 2
    h = 0.001
    N = 1000
    seed = Int32(123456789)

    @printf("\n")
    @printf("\n")
    @printf("FEYNMAN_KAC_2D:\n")
    @printf("\n")
    @printf("  Program parameters:\n")
    @printf("\n")
    @printf("  The calculation takes place inside a 2D ellipse.\n")
    @printf("  A rectangular grid of points will be defined.\n")
    @printf("  The solution will be estimated for those grid points\n")
    @printf("  that lie inside the ellipse.\n")
    @printf("\n")
    @printf("  Each solution will be estimated by computing %d trajectories\n", N)
    @printf("  from the point to the boundary.\n")
    @printf("\n")
    @printf("    (X/A)^2 + (Y/B)^2 = 1\n")
    @printf("\n")
    @printf("  The ellipse parameters A, B are set to:\n")
    @printf("\n")
    @printf("    A = %f\n", a)
    @printf("    B = %f\n", b)
    @printf("  Stepsize H = %6.4f\n", h)

    rth = sqrt(Float64(dim) * h)
    nj = Int32(128)
    ni = Int32(1) + i4_ceiling(a / b) * (nj - Int32(1))

    @printf("\n")
    @printf("  X coordinate marked by %d points\n", ni)
    @printf("  Y coordinate marked by %d points\n", nj)

    d_err = JACC.zeros(Float64, 1)
    d_n_inside = JACC.zeros(Int32, 1)
    zerr = [0.0]
    znin = Int32[0]
    launch(n) = JACC.parallel_for(range = Int(ni) * Int(nj), f = fk_kernel,
                                  args = (ni, nj, seed, Int32(n), a, b, h, rth, d_n_inside, d_err),
                                  threads = 256, sync = false, shmem_size = 0)
    # JIT warm-up with one trajectory per point (a full launch takes minutes);
    # the accumulators are reset before every timed launch
    launch(1)
    work() = launch(N)

    time = 0
    for _ in 1:repeat
        copyto!(d_err, zerr)
        copyto!(d_n_inside, znin)
        time += Int(elapsed_ns(work))
    end
    @printf("Average kernel time: %lf (s)\n", time * 1e-9 / repeat)

    err = Array(d_err)[1]
    n_inside = Array(d_n_inside)[1]

    err = sqrt(err / Float64(n_inside))
    @printf("\n")
    @printf("  RMS absolute error in solution = %e\n", err)
    @printf("\n")
    @printf("FEYNMAN_KAC_2D:\n")
    @printf("  Normal end of execution.\n")
    @printf("\n")
end

main(ARGS)
