# gabor: generate a 2D Gabor filter kernel (double precision).
# Ported from gabor-omp. Usage: julia --project=../jacc-common main.jl <height> <width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function gabor_point(y, x, center_y, center_x, ctheta, stheta, scale, sx_2, sy_2, fx)
    centered_y = Float64(y) - center_y
    centered_x = Float64(x) - center_x
    u = ctheta * centered_x - stheta * centered_y
    v = ctheta * centered_y + stheta * centered_x
    return scale * exp(-0.5 * (u * u / sx_2 + v * v / sy_2)) * cos(2.0 * pi * fx * u)
end

@inline function gabor_kernel(i, g, width::Int32, center_y, center_x, ctheta, stheta, scale, sx_2, sy_2, fx)
    y, x = divrem((i - 1) % Int32, width)
    @inbounds g[i] = gabor_point(y, x, center_y, center_x, ctheta, stheta, scale, sx_2, sy_2, fx)
    return nothing
end

function params(height, width, par_T, par_L, theta)
    sx = Float64(par_T) / (2.0 * sqrt(2.0 * log(2.0)))
    sy = par_L * sx
    sx_2 = sx * sx
    sy_2 = sy * sy
    fx = 1.0 / Float64(par_T)
    ctheta = cos(theta)
    stheta = sin(theta)
    center_y = Float64(height) / 2.0
    center_x = Float64(width) / 2.0
    scale = 1.0 / (2.0 * pi * sx * sy)
    return (center_y, center_x, ctheta, stheta, scale, sx_2, sy_2, fx)
end

function gabor_host(height, width, par_T, par_L, theta)
    p = params(height, width, par_T, par_L, theta)
    g = Vector{Float64}(undef, height * width)
    Threads.@threads for y in 0:(height - 1)
        for x in 0:(width - 1)
            g[y * width + x + 1] = gabor_point(y, x, p...)
        end
    end
    return g
end

function gabor_device(repeat, height, width, par_T, par_L, theta)
    p = params(height, width, par_T, par_L, theta)
    n = height * width
    d = JACC.zeros(Float64, n)
    w32 = Int32(width)
    JACC.parallel_for(range = n, f = gabor_kernel, args = (d, w32, p...), shmem_size = 0)  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = gabor_kernel, args = (d, w32, p...), sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (t * 1.0f-3) / repeat)
    return Array(d)
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <height> <width> <repeat>")
        exit(1)
    end
    height, width, repeat = parse.(Int, args)
    par_T = 13
    par_L = 2.65
    theta = 45.0

    h = gabor_host(height, width, par_T, par_L, theta)
    d = gabor_device(repeat, height, width, par_T, par_L, theta)
    ok = all(i -> abs(h[i] - d[i]) <= 1e-3, eachindex(h))
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
