# burger: 2D Burgers' equation, explicit finite differences (double precision).
# Ported from burger-omp (kernels as in burger-cuda). Usage: julia --project=../jacc-common main.jl <dim_x> <dim_y> <nt>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# 0-based (i, j) -> 1-based linear index, as idx(i,j) = i*x_points+j
@inline idx(i, j, x_points) = i * x_points + j + Int32(1)

# One interior point; shared by the device kernel and the CPU reference.
@inline function core_point(i::Int32, j::Int32, u_new, v_new, u, v, x_points::Int32,
                            nu, del_t, del_x, del_y)
    @inbounds begin
        uc = u[idx(i, j, x_points)]
        vc = v[idx(i, j, x_points)]
        u_new[idx(i, j, x_points)] = uc +
            (nu * del_t / (del_x * del_x)) * (u[idx(i, j + Int32(1), x_points)] + u[idx(i, j - Int32(1), x_points)] - 2 * uc) +
            (nu * del_t / (del_y * del_y)) * (u[idx(i + Int32(1), j, x_points)] + u[idx(i - Int32(1), j, x_points)] - 2 * uc) -
            (del_t / del_x) * uc * (uc - u[idx(i, j - Int32(1), x_points)]) -
            (del_t / del_y) * vc * (uc - u[idx(i - Int32(1), j, x_points)])

        v_new[idx(i, j, x_points)] = vc +
            (nu * del_t / (del_x * del_x)) * (v[idx(i, j + Int32(1), x_points)] + v[idx(i, j - Int32(1), x_points)] - 2 * vc) +
            (nu * del_t / (del_y * del_y)) * (v[idx(i + Int32(1), j, x_points)] + v[idx(i - Int32(1), j, x_points)] - 2 * vc) -
            (del_t / del_x) * uc * (vc - v[idx(i, j - Int32(1), x_points)]) -
            (del_t / del_y) * vc * (vc - v[idx(i - Int32(1), j, x_points)])
    end
    return nothing
end

# interior points, (x_points-2) consecutive work items per row
@inline function core_kernel(k, u_new, v_new, u, v, x_points::Int32, y_points::Int32, nu, del_t, del_x, del_y)
    r, c = divrem((k - 1) % Int32, x_points - Int32(2))
    core_point(r + Int32(1), c + Int32(1), u_new, v_new, u, v, x_points, nu, del_t, del_x, del_y)
end

@inline function bound_h_kernel(k, u_new, v_new, x_points::Int32, y_points::Int32)
    i = (k - 1) % Int32
    @inbounds begin
        u_new[idx(Int32(0), i, x_points)] = 1.0
        v_new[idx(Int32(0), i, x_points)] = 1.0
        u_new[idx(y_points - Int32(1), i, x_points)] = 1.0
        v_new[idx(y_points - Int32(1), i, x_points)] = 1.0
    end
    return nothing
end

@inline function bound_v_kernel(k, u_new, v_new, x_points::Int32, y_points::Int32)
    j = (k - 1) % Int32
    @inbounds begin
        u_new[idx(j, Int32(0), x_points)] = 1.0
        v_new[idx(j, Int32(0), x_points)] = 1.0
        u_new[idx(j, x_points - Int32(1), x_points)] = 1.0
        v_new[idx(j, x_points - Int32(1), x_points)] = 1.0
    end
    return nothing
end

@inline function update_kernel(i, u, v, u_new, v_new)
    @inbounds u[i] = u_new[i]
    @inbounds v[i] = v_new[i]
    return nothing
end

function step!(u_new, v_new, u, v, x_points::Int32, y_points::Int32, nu, del_t, del_x, del_y)
    JACC.parallel_for(range = (Int(x_points) - 2) * (Int(y_points) - 2), f = core_kernel,
                      args = (u_new, v_new, u, v, x_points, y_points, nu, del_t, del_x, del_y),
                      threads = 256, shmem_size = 0, sync = false)
    JACC.parallel_for(range = Int(x_points), f = bound_h_kernel, args = (u_new, v_new, x_points, y_points),
                      threads = 256, shmem_size = 0, sync = false)
    JACC.parallel_for(range = Int(y_points), f = bound_v_kernel, args = (u_new, v_new, x_points, y_points),
                      threads = 256, shmem_size = 0, sync = false)
    JACC.parallel_for(range = Int(x_points) * Int(y_points), f = update_kernel, args = (u, v, u_new, v_new),
                      threads = 256, shmem_size = 0, sync = false)
end

function init!(u, v, u_new, v_new, x, y, x_points, y_points)
    for i in 0:(y_points - 1), j in 0:(x_points - 1)
        k = i * x_points + j + 1
        val = (x[j+1] > 0.5 && x[j+1] < 1.0 && y[i+1] > 0.5 && y[i+1] < 1.0) ? 2.0 : 1.0
        u[k] = val; v[k] = val; u_new[k] = val; v_new[k] = val
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: main.jl <dim_x> <dim_y> <nt>\n")
        @printf("dim_x: number of grid points in the x axis\n")
        @printf("dim_y: number of grid points in the y axis\n")
        @printf("nt: number of time steps\n")
        exit(255)
    end
    x_points = parse(Int32, args[1])
    y_points = parse(Int32, args[2])
    num_itrs = parse(Int, args[3])
    x_len = 2.0
    y_len = 2.0
    del_x = x_len / (x_points - 1)
    del_y = y_len / (y_points - 1)
    n = Int(x_points) * Int(y_points)

    nu = 0.01
    sigma = 0.0009
    del_t = sigma * del_x * del_y / nu  # CFL criteria

    @printf("2D Burger's equation\n")
    @printf("Grid dimension: x = %d y = %d\n", x_points, y_points)
    @printf("Number of time steps: %d\n", num_itrs)

    x = [i * del_x for i in 0:(x_points - 1)]
    y = [i * del_y for i in 0:(y_points - 1)]
    u = Vector{Float64}(undef, n); v = similar(u); u_new = similar(u); v_new = similar(u)
    init!(u, v, u_new, v_new, x, y, x_points, y_points)

    d_u_new = JACC.array(u_new); d_v_new = JACC.array(v_new)
    d_u = JACC.array(u); d_v = JACC.array(v)

    # JIT warm-up on a small scratch grid (the solution depends on the step count)
    w = JACC.ones(Float64, 16)
    step!(w, copy(w), copy(w), copy(w), Int32(4), Int32(4), nu, del_t, del_x, del_y)

    t = elapsed_ns() do
        for _ in 1:num_itrs
            step!(d_u_new, d_v_new, d_u, d_v, x_points, y_points, nu, del_t, del_x, del_y)
        end
    end
    @printf("Total kernel execution time %f (s)\n", Float32(t * 1.0f-9))

    du = Array(d_u); dv = Array(d_v)

    @printf("Serial computing for verification...\n")
    init!(u, v, u_new, v_new, x, y, x_points, y_points)
    for _ in 1:num_itrs
        # rows are independent within a time step
        Threads.@threads for i in Int32(1):(y_points - Int32(2))
            for j in Int32(1):(x_points - Int32(2))
                core_point(i, j, u_new, v_new, u, v, x_points, nu, del_t, del_x, del_y)
            end
        end
        for i in 0:(x_points - 1)
            u_new[i + 1] = 1.0; v_new[i + 1] = 1.0
            u_new[(y_points - 1) * x_points + i + 1] = 1.0; v_new[(y_points - 1) * x_points + i + 1] = 1.0
        end
        for j in 0:(y_points - 1)
            u_new[j * x_points + 1] = 1.0; v_new[j * x_points + 1] = 1.0
            u_new[j * x_points + x_points] = 1.0; v_new[j * x_points + x_points] = 1.0
        end
        copyto!(u, u_new); copyto!(v, v_new)
    end

    ok = true
    for k in 1:n
        if abs(du[k] - u[k]) > 1e-6 || abs(dv[k] - v[k]) > 1e-6
            ok = false
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
