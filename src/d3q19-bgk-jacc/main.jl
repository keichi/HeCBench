# d3q19-bgk: lattice Boltzmann (D3Q19, BGK) lid-driven cavity, double populations.
# Ported from d3q19-bgk-cuda. Usage: julia --project=../jacc-common main.jl <N>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Base.Cartesian: @nexprs

# type_b
const fluid, nothing_, wall_m, wall, bounce, free_slip, neumann, zou_he, zou_he_p, corner, moving_wall, equilibre =
    Int8.(0:11)
# dir
const DIR_x, DIR_x_, DIR_y, DIR_y_, DIR_z, DIR_z_ = Int8.(0:5)

# D3Q19 velocities (dirs[] in kernels.h), C index i at tuple index i + 1
const CX = (0, -1, 0, 0, -1, -1, -1, -1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0)
const CY = (0, 0, -1, 0, -1, 1, 0, 0, -1, -1, 0, 1, 0, 1, -1, 0, 0, 1, 1)
const CZ = (0, 0, 0, -1, 0, 0, -1, 1, -1, 1, 0, 0, 1, 0, 0, 1, -1, 1, -1)
# outer_bounds_priority (C_p)
const C_p = (Int8(0), Int8(1), Int8(2), Int8(3), Int8(7), Int8(6), Int8(11), Int8(4), Int8(5), Int8(9), Int8(10), Int8(8))

srem32(a::Int32, b::Int32) = Core.Intrinsics.srem_int(a, b)
@inline IDX(x, y, z, nx, ny, nz) =
    srem32(x + nx, nx) + (srem32(y + ny, ny) + srem32(z + nz, nz) * ny) * nx
@inline IDF(x, y, z, f, nx, ny, nz) = IDX(x, y, z, nx, ny, nz) + f * nx * ny * nz
@inline IBAR(i, nbdir) = ((i + nbdir ÷ 2 - 1) % (nbdir - 1) + 1)

@inline function xyz(i, nx::Int32, ny::Int32)
    r, x = divrem((i - 1) % Int32, nx)
    z, y = divrem(r, ny)
    return x, y, z
end

# SET_FLAG macro; idx is 1-based
@inline function set_flag!(flags, bounce_val, dir, idx, maybe_flag::Int8, side::Int8)
    @inbounds begin
        if maybe_flag >= zou_he
            dir[idx] = side
        end
        f = flags[idx]
        if C_p[f + 1] < C_p[maybe_flag + 1]
            flags[idx] = maybe_flag
            if maybe_flag == bounce
                bounce_val[idx] = Int32(bounce)
            end
        elseif (maybe_flag == zou_he || f == zou_he || maybe_flag == zou_he_p || f == zou_he_p) && f != bounce
            flags[idx] = corner
        end
    end
    return nothing
end

# domain.x0 = y0 = z0 = 0; wall = (xmin, xmax, ymin, ymax, zmin, zmax)
@inline function make_flag(i, flags, bounce_val, dir, wall, nx::Int32, ny::Int32, nz::Int32)
    x, y, z = xyz(i, nx, ny)
    idx = IDX(x, y, z, nx, ny, nz) + 1
    if x == 0
        set_flag!(flags, bounce_val, dir, idx, wall[1], DIR_x)
    elseif x == nx - 1
        set_flag!(flags, bounce_val, dir, idx, wall[2], DIR_x_)
    end
    if y == 0
        set_flag!(flags, bounce_val, dir, idx, wall[3], DIR_y)
    elseif y == ny - 1
        set_flag!(flags, bounce_val, dir, idx, wall[4], DIR_y_)
    end
    if z == 0
        set_flag!(flags, bounce_val, dir, idx, wall[5], DIR_z)
    elseif z == nz - 1
        set_flag!(flags, bounce_val, dir, idx, wall[6], DIR_z_)
    end
    return nothing
end

@inline function find_wall(i, flags, dir, where_, nx::Int32, ny::Int32, nz::Int32)
    x, y, z = xyz(i, nx, ny)
    idx = IDX(x, y, z, nx, ny, nz) + 1
    @inbounds if flags[idx] < bounce
        for d in 1:18
            xx = x + Int32(CX[d + 1])
            yy = y + Int32(CY[d + 1])
            zz = z + Int32(CZ[d + 1])
            nidx = IDX(xx, yy, zz, nx, ny, nz) + 1
            if flags[nidx] == moving_wall
                flags[idx] = wall_m
                dir[idx] = dir[nidx]
                where_[idx] |= Int32(1) << IBAR(Int32(d), Int32(19))
            end
            if flags[nidx] == bounce
                if flags[idx] != wall_m
                    flags[idx] = wall
                end
                where_[idx] |= Int32(1) << IBAR(Int32(d), Int32(19))
            end
        end
    end
    return nothing
end

# EQUILIBRIUM macro for a double cu
@inline EQ(rho, t, cu, usqr) = rho * t * (1 + cu + (cu * cu) / 2.0 - usqr)

# Second-order BGK equilibrium, with the original's float/double promotions.
@inline function d_equilibrium(rho::Float64, u0::Float32, u1::Float32, u2::Float32)
    usqr = Float64(3.0f0 * (u0 * u0 + u1 * u1 + u2 * u2)) / 2.0
    rho /= 36
    f0 = rho * 12 * (1 + (0 * 0) / 2.0 - usqr)
    c1 = 3.0f0 * (-u0); f1 = rho * 2 * (Float64(1.0f0 + c1) + Float64(c1 * c1) / 2.0 - usqr)
    f10 = f1 - rho * 12 * Float64(-u0)
    c2 = 3.0f0 * (-u1); f2 = rho * 2 * (Float64(1.0f0 + c2) + Float64(c2 * c2) / 2.0 - usqr)
    f11 = f2 - rho * 12 * Float64(-u1)
    c3 = 3.0f0 * (-u2); f3 = rho * 2 * (Float64(1.0f0 + c3) + Float64(c3 * c3) / 2.0 - usqr)
    f12 = f3 - rho * 12 * Float64(-u2)
    cu = Float64(3.0f0 * (-u0 - u1)); f4 = EQ(rho, 1, cu, usqr); f13 = f4 - rho * 2 * cu
    cu = Float64(3.0f0 * (-u0 + u1)); f5 = EQ(rho, 1, cu, usqr); f14 = f5 - rho * 2 * cu
    cu = Float64(3.0f0 * (-u0 - u2)); f6 = EQ(rho, 1, cu, usqr); f15 = f6 - rho * 2 * cu
    cu = Float64(3.0f0 * (-u0 + u2)); f7 = EQ(rho, 1, cu, usqr); f16 = f7 - rho * 2 * cu
    cu = Float64(3.0f0 * (-u1 - u2)); f8 = EQ(rho, 1, cu, usqr); f17 = f8 - rho * 2 * cu
    cu = Float64(3.0f0 * (-u1 + u2)); f9 = EQ(rho, 1, cu, usqr); f18 = f9 - rho * 2 * cu
    return (f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18)
end

@inline function init_velocity_g(i, f0, f1, r, ustar, nx::Int32, ny::Int32, nz::Int32,
                                 u0::Float32, u1::Float32, u2::Float32, rho::Float64)
    x, y, z = xyz(i, nx, ny)
    nl = nx * ny * nz
    ugi = IDX(x, y, z, nx, ny, nz)
    @inbounds begin
        r[ugi + 1] = rho
        ustar[ugi + 1] = u0
        ustar[nl + ugi + 1] = u1
        ustar[2 * nl + ugi + 1] = u2
        finl = d_equilibrium(rho, u0, u1, u2)
        @nexprs 19 j -> begin
            f0[IDF(x, y, z, Int32(j - 1), nx, ny, nz) + 1] = finl[j]
            f1[IDF(x, y, z, Int32(j - 1), nx, ny, nz) + 1] = finl[j]
        end
    end
    return nothing
end

# streaming_wall2 coefficients: 2*1./18*3 (axis) and 2*1./36*3 (diagonal)
const WA = 2 * 1.0 / 18 * 3
const WD = 2 * 1.0 / 36 * 3

@inline function collide_and_stream_g(i, f0, f1, boundary_flag, boundary_values, boundary_dirs, ustar,
                                      nx::Int32, ny::Int32, nz::Int32, ulb::Float64, omega::Float64, out_u::Bool)
    x, y, z = xyz(i, nx, ny)
    idx = IDX(x, y, z, nx, ny, nz)
    @inbounds begin
        boundary = boundary_flag[idx + 1]
        (boundary == bounce || boundary == moving_wall) && return nothing
        vel_dir = boundary_dirs[idx + 1]
        ugi = idx

        # streaming
        @nexprs 19 j -> fin_{j - 1} = f0[IDF(x - Int32(CX[j]), y - Int32(CY[j]), z - Int32(CZ[j]), Int32(j - 1), nx, ny, nz) + 1]

        if boundary == wall || boundary == wall_m
            where_ = boundary_values[idx + 1]
            # streaming_bounce: fin[k] = f0[opposite of k] where bit k is set
            @nexprs 18 k -> fin_{k} = (where_ & (Int32(1) << k)) != 0 ?
                f0[IDF(x, y, z, Int32(IBAR(k, 19)), nx, ny, nz) + 1] : fin_{k}
        end

        lid_vel = Float32(ulb)

        if boundary == wall_m
            # streaming_wall2
            u0 = lid_vel; u1 = 0.0f0; u2 = 0.0f0
            d = vel_dir
            if d == 1;                    fin_1  += WA * Float64(-u0);           end
            if d == 3;                    fin_2  += WA * Float64(-u1);           end
            if d == 5;                    fin_3  += WA * Float64(-u2);           end
            if d == 1 || d == 3;          fin_4  += WD * Float64(-u0 - u1);      end
            if d == 1 || d == 2;          fin_5  += WD * Float64(-u0 + u1);      end
            if d == 1 || d == 5;          fin_6  += WD * Float64(-u0 - u2);      end
            if d == 1 || d == 4;          fin_7  += WD * Float64(-u0 + u2);      end
            if d == 3 || d == 5;          fin_8  += WD * Float64(-u1 - u2);      end
            if d == 3 || d == 4;          fin_9  += WD * Float64(-u1 + u2);      end
            if d == 0;                    fin_10 += WA * Float64(u0);            end
            if d == 2;                    fin_11 += WA * Float64(u1);            end
            if d == 4;                    fin_12 += WA * Float64(u2);            end
            if d == 0 || d == 2;          fin_13 += WD * Float64(u0 + u1);       end
            if d == 0 || d == 3;          fin_14 += WD * Float64(u0 - u1);       end
            if d == 0 || d == 4;          fin_15 += WD * Float64(u0 + u2);       end
            if d == 0 || d == 5;          fin_16 += WD * Float64(u0 - u2);       end
            if d == 2 || d == 4;          fin_17 += WD * Float64(u1 + u2);       end
            if d == 2 || d == 5;          fin_18 += WD * Float64(u1 - u2);       end
        end

        # macroscopic
        X_M1 = fin_1 + fin_4 + fin_5 + fin_6 + fin_7
        X_P1 = fin_10 + fin_13 + fin_14 + fin_15 + fin_16
        X_0 = fin_0 + fin_2 + fin_3 + fin_8 + fin_9 + fin_11 + fin_12 + fin_17 + fin_18
        Y_M1 = fin_2 + fin_4 + fin_8 + fin_9 + fin_14
        Y_P1 = fin_5 + fin_11 + fin_13 + fin_17 + fin_18
        Z_M1 = fin_3 + fin_6 + fin_8 + fin_16 + fin_18
        Z_P1 = fin_7 + fin_9 + fin_12 + fin_15 + fin_17
        rho = X_M1 + X_P1 + X_0
        one_over_rho = 1.0 / rho
        mu0 = Float32((X_P1 - X_M1) * one_over_rho)
        mu1 = Float32((Y_P1 - Y_M1) * one_over_rho)
        mu2 = Float32((Z_P1 - Z_M1) * one_over_rho)

        if boundary < bounce
            feq = d_equilibrium(rho, mu0, mu1, mu2)
            # BGK collision model
            @nexprs 19 j -> fin_{j - 1} = (1.0 - omega) * fin_{j - 1} + omega * feq[j]
        end

        if out_u && boundary < bounce
            nl = nx * ny * nz
            ustar[ugi + 1] = mu0
            ustar[nl + ugi + 1] = mu1
            ustar[2 * nl + ugi + 1] = mu2
        end

        @nexprs 19 j -> f1[IDF(x, y, z, Int32(j - 1), nx, ny, nz) + 1] = fin_{j - 1}
    end
    return nothing
end

struct Vars
    f0::Any; f1::Any; r::Any; ustar::Any; boundary_flag::Any; boundary_values::Any; boundary_dirs::Any
end

function init_and_allocate_data(N::Int32)
    nx = ny = nz = N
    nl = Int(nx) * Int(ny) * Int(nz)
    f0 = JACC.array(Float64, nl * 19)
    f1 = JACC.array(Float64, nl * 19)
    ustar = JACC.zeros(Float32, nl * 3)  # cudaMemset in lbm_u_gpu_alloc
    r = JACC.array(Float64, nl)
    boundary_flag = JACC.zeros(Int8, nl)  # cudaMemset to fluid
    # cudaMalloc'd and never cleared in the original (find_wall ORs into it): zeros
    boundary_values = JACC.zeros(Int32, nl)
    boundary_dirs = JACC.zeros(Int8, nl)

    wall = (bounce, bounce, bounce, bounce, moving_wall, bounce)
    JACC.parallel_for(range = nl, f = make_flag, args = (boundary_flag, boundary_values, boundary_dirs, wall, nx, ny, nz),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = nl, f = find_wall, args = (boundary_flag, boundary_dirs, boundary_values, nx, ny, nz),
                      sync = false, shmem_size = 0)
    JACC.synchronize()
    return Vars(f0, f1, r, ustar, boundary_flag, boundary_values, boundary_dirs)
end

function run_benchmark(N::Int32, v::Vars, h_u::Vector{Float32})
    nx = ny = nz = N
    bench_ini_iter = 1000
    bench_max_iter = 2000
    output_frame = 2000

    ulb = 0.02
    dx = 1.0 / (N - 2.0)
    dt = dx * ulb
    Re = 100.0
    nu = ulb * (N - 2.0) / Re
    omega = 1.0 / (3.0 * nu + 0.5)

    @printf("omega = %f\n", omega)

    nl = Int(nx) * Int(ny) * Int(nz)

    JACC.parallel_for(range = nl, f = init_velocity_g, args = (v.f0, v.f1, v.r, v.ustar, nx, ny, nz, 0.0f0, 0.0f0, 0.0f0, 1.0),
                      sync = false, shmem_size = 0)
    num_bench_iter = 0
    # the swap is local to this call, as d_vars is passed by value in the original
    fa = v.f0
    fb = v.f1
    start = time_ns()

    @printf("Starting %d warmup iterations\n", bench_ini_iter)
    for iter in 0:(bench_max_iter - 1)
        do_output = iter < bench_ini_iter && iter > 0 && (iter % output_frame == 0 || iter == 149)
        if iter == bench_ini_iter
            @printf("Starting %d benchmark iterations\n", bench_max_iter - bench_ini_iter)
            start = time_ns()
        end
        if iter >= bench_ini_iter
            num_bench_iter += 1
        end

        JACC.parallel_for(range = nl, f = collide_and_stream_g,
                          args = (fa, fb, v.boundary_flag, v.boundary_values, v.boundary_dirs, v.ustar,
                                  nx, ny, nz, ulb, omega, do_output),
                          threads = 64, sync = false, shmem_size = 0)
        fa, fb = fb, fa
        JACC.synchronize()

        if do_output
            copyto!(h_u, 1, v.ustar, 1, 3 * nl)
            energy = 0.0
            for k in 1:nl
                a = h_u[k]; b = h_u[nl + k]; c = h_u[2 * nl + k]
                energy += a * a + b * b + c * c
            end
            energy *= 0.5

            @printf("energy %f iteration %d \n", energy * dx * dx / (dt * dt), iter)

            if iter == 149 && N == 102
                @printf("Regression test at iteration %d: Average energy LU = %f", iter, energy)
                reference_energy = 2.09868507623
                if abs(energy - reference_energy) < 1.e-7
                    @printf(": OK\n")
                else
                    @printf(": FAILED\nExpected the value %f\n", reference_energy)
                end
            end
        end
    end
    elapsed = Int64(time_ns() - start)
    return (Float64(nl) * Float64(num_bench_iter) / Float64(Float32(elapsed) * 1.0f-9)) / 1.e6
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <N>\n", PROGRAM_FILE)
        @printf("N: domain size in each dimension\n")
        exit(255)
    end
    N = parse(Int32, args[1])
    v = init_and_allocate_data(N)
    h_u = Vector{Float32}(undef, 3 * Int(N)^3)

    mlups = [run_benchmark(N, v, h_u) for _ in 1:10]

    @printf("\nPerformance: MLUPS\n")
    for m in mlups
        @printf("%.4f\n", m)
    end
end

main(ARGS)
