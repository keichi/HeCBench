# cfd: Rodinia CFD Euler 3D solver (unstructured grid, 3-stage RK, 2000 iterations).
# Ported from cfd-cuda (cfd-omp has the same kernels). Usage: julia main.jl <data file>
# The original has no verification; OUTPUT=yes writes the solution files
# (density, momentum, density_energy) as the -DOUTPUT build of the original does.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GAMMA = 1.4f0
const ITERATIONS = 2000
const BLOCK_LENGTH = 192
const BLOCK_SIZE = 192  # BLOCK_SIZE_1..4 in util.h
const NDIM = 3
const NNB = 4
const RK = 3
const FF_MACH = 1.2f0
const DEG_ANGLE_OF_ATTACK = 0.0f0
const VAR_DENSITY = Int32(0)
const VAR_MOMENTUM = Int32(1)
const VAR_DENSITY_ENERGY = VAR_MOMENTUM + Int32(NDIM)
const NVAR = VAR_DENSITY_ENERGY + Int32(1)

# C sqrtf: NaN for negative inputs instead of a DomainError
@inline csqrt(x::Float32) = Base.sqrt_llvm(x)

@inline compute_velocity(d, mx, my, mz) = (mx / d, my / d, mz / d)
@inline compute_speed_sqd(vx, vy, vz) = vx * vx + vy * vy + vz * vz
@inline compute_pressure(d, de, s2) = (GAMMA - 1.0f0) * (de - 0.5f0 * d * s2)
@inline compute_speed_of_sound(d, p) = csqrt(GAMMA * p / d)

# Returns (fc_momentum_x, fc_momentum_y, fc_momentum_z, fc_density_energy), each (x, y, z)
@inline function compute_flux_contribution(de, mx, my, mz, p, vx, vy, vz)
    fxx = vx * mx + p
    fxy = vx * my
    fxz = vx * mz
    fyy = vy * my + p
    fyz = vy * mz
    fzz = vz * mz + p
    de_p = de + p
    return (fxx, fxy, fxz), (fxy, fyy, fyz), (fxz, fyz, fzz), (vx * de_p, vy * de_p, vz * de_p)
end

@inline function initialize_variables(i, nelr::Int32, variables, ff_variable)
    i0 = (i - 1) % Int32
    for j in Int32(0):(NVAR - Int32(1))
        @inbounds variables[i0 + j * nelr + 1] = ff_variable[j + 1]
    end
    return nothing
end

@inline initialize_buffer(i, d, val) = (@inbounds d[i] = val; nothing)

@inline function compute_step_factor(i, nelr::Int32, variables, areas, step_factors)
    i0 = (i - 1) % Int32
    @inbounds begin
        density = variables[i0 + VAR_DENSITY * nelr + 1]
        mx = variables[i0 + (VAR_MOMENTUM + Int32(0)) * nelr + 1]
        my = variables[i0 + (VAR_MOMENTUM + Int32(1)) * nelr + 1]
        mz = variables[i0 + (VAR_MOMENTUM + Int32(2)) * nelr + 1]
        density_energy = variables[i0 + VAR_DENSITY_ENERGY * nelr + 1]
        vx, vy, vz = compute_velocity(density, mx, my, mz)
        speed_sqd = compute_speed_sqd(vx, vy, vz)
        pressure = compute_pressure(density, density_energy, speed_sqd)
        speed_of_sound = compute_speed_of_sound(density, pressure)
        step_factors[i0 + 1] = 0.5f0 / (csqrt(areas[i0 + 1]) * (csqrt(speed_sqd) + speed_of_sound))
    end
    return nothing
end

@inline function compute_flux(i, nelr::Int32, ese, normals, variables, ff_variable, fluxes, ff_fc)
    i0 = (i - 1) % Int32
    smoothing_coefficient = 0.2f0
    @inbounds begin
        density_i = variables[i0 + VAR_DENSITY * nelr + 1]
        mxi = variables[i0 + (VAR_MOMENTUM + Int32(0)) * nelr + 1]
        myi = variables[i0 + (VAR_MOMENTUM + Int32(1)) * nelr + 1]
        mzi = variables[i0 + (VAR_MOMENTUM + Int32(2)) * nelr + 1]
        density_energy_i = variables[i0 + VAR_DENSITY_ENERGY * nelr + 1]
        vxi, vyi, vzi = compute_velocity(density_i, mxi, myi, mzi)
        speed_sqd_i = compute_speed_sqd(vxi, vyi, vzi)
        speed_i = csqrt(speed_sqd_i)
        pressure_i = compute_pressure(density_i, density_energy_i, speed_sqd_i)
        speed_of_sound_i = compute_speed_of_sound(density_i, pressure_i)
        fci_x, fci_y, fci_z, fci_de = compute_flux_contribution(density_energy_i, mxi, myi, mzi, pressure_i, vxi, vyi, vzi)

        flux_i_density = 0.0f0
        fmx = 0.0f0
        fmy = 0.0f0
        fmz = 0.0f0
        flux_i_density_energy = 0.0f0

        for j in Int32(0):Int32(NNB - 1)
            nb = ese[i0 + j * nelr + 1]
            nx = normals[i0 + (j + Int32(0 * NNB)) * nelr + 1]
            ny = normals[i0 + (j + Int32(1 * NNB)) * nelr + 1]
            nz = normals[i0 + (j + Int32(2 * NNB)) * nelr + 1]
            normal_len = csqrt(nx * nx + ny * ny + nz * nz)

            if nb >= 0  # a legitimate neighbor
                density_nb = variables[nb + VAR_DENSITY * nelr + 1]
                mxn = variables[nb + (VAR_MOMENTUM + Int32(0)) * nelr + 1]
                myn = variables[nb + (VAR_MOMENTUM + Int32(1)) * nelr + 1]
                mzn = variables[nb + (VAR_MOMENTUM + Int32(2)) * nelr + 1]
                density_energy_nb = variables[nb + VAR_DENSITY_ENERGY * nelr + 1]
                vxn, vyn, vzn = compute_velocity(density_nb, mxn, myn, mzn)
                speed_sqd_nb = compute_speed_sqd(vxn, vyn, vzn)
                pressure_nb = compute_pressure(density_nb, density_energy_nb, speed_sqd_nb)
                speed_of_sound_nb = compute_speed_of_sound(density_nb, pressure_nb)
                fcn_x, fcn_y, fcn_z, fcn_de = compute_flux_contribution(density_energy_nb, mxn, myn, mzn, pressure_nb, vxn, vyn, vzn)

                # artificial viscosity
                factor = -normal_len * smoothing_coefficient * 0.5f0 * (speed_i + csqrt(speed_sqd_nb) + speed_of_sound_i + speed_of_sound_nb)
                flux_i_density += factor * (density_i - density_nb)
                flux_i_density_energy += factor * (density_energy_i - density_energy_nb)
                fmx += factor * (mxi - mxn)
                fmy += factor * (myi - myn)
                fmz += factor * (mzi - mzn)

                # accumulate cell-centered fluxes
                factor = 0.5f0 * nx
                flux_i_density += factor * (mxn + mxi)
                flux_i_density_energy += factor * (fcn_de[1] + fci_de[1])
                fmx += factor * (fcn_x[1] + fci_x[1])
                fmy += factor * (fcn_y[1] + fci_y[1])
                fmz += factor * (fcn_z[1] + fci_z[1])

                factor = 0.5f0 * ny
                flux_i_density += factor * (myn + myi)
                flux_i_density_energy += factor * (fcn_de[2] + fci_de[2])
                fmx += factor * (fcn_x[2] + fci_x[2])
                fmy += factor * (fcn_y[2] + fci_y[2])
                fmz += factor * (fcn_z[2] + fci_z[2])

                factor = 0.5f0 * nz
                flux_i_density += factor * (mzn + mzi)
                flux_i_density_energy += factor * (fcn_de[3] + fci_de[3])
                fmx += factor * (fcn_x[3] + fci_x[3])
                fmy += factor * (fcn_y[3] + fci_y[3])
                fmz += factor * (fcn_z[3] + fci_z[3])
            elseif nb == -1  # a wing boundary
                fmx += nx * pressure_i
                fmy += ny * pressure_i
                fmz += nz * pressure_i
            elseif nb == -2  # a far field boundary
                # ff_fc: momentum_x (1:3), momentum_y (4:6), momentum_z (7:9), density_energy (10:12)
                factor = 0.5f0 * nx
                flux_i_density += factor * (ff_variable[VAR_MOMENTUM + 1] + mxi)
                flux_i_density_energy += factor * (ff_fc[10] + fci_de[1])
                fmx += factor * (ff_fc[1] + fci_x[1])
                fmy += factor * (ff_fc[4] + fci_y[1])
                fmz += factor * (ff_fc[7] + fci_z[1])

                factor = 0.5f0 * ny
                flux_i_density += factor * (ff_variable[VAR_MOMENTUM + 2] + myi)
                flux_i_density_energy += factor * (ff_fc[11] + fci_de[2])
                fmx += factor * (ff_fc[2] + fci_x[2])
                fmy += factor * (ff_fc[5] + fci_y[2])
                fmz += factor * (ff_fc[8] + fci_z[2])

                factor = 0.5f0 * nz
                flux_i_density += factor * (ff_variable[VAR_MOMENTUM + 3] + mzi)
                flux_i_density_energy += factor * (ff_fc[12] + fci_de[3])
                fmx += factor * (ff_fc[3] + fci_x[3])
                fmy += factor * (ff_fc[6] + fci_y[3])
                fmz += factor * (ff_fc[9] + fci_z[3])
            end
        end

        fluxes[i0 + VAR_DENSITY * nelr + 1] = flux_i_density
        fluxes[i0 + (VAR_MOMENTUM + Int32(0)) * nelr + 1] = fmx
        fluxes[i0 + (VAR_MOMENTUM + Int32(1)) * nelr + 1] = fmy
        fluxes[i0 + (VAR_MOMENTUM + Int32(2)) * nelr + 1] = fmz
        fluxes[i0 + VAR_DENSITY_ENERGY * nelr + 1] = flux_i_density_energy
    end
    return nothing
end

@inline function time_step(i, j::Int32, nelr::Int32, old_variables, variables, step_factors, fluxes)
    i0 = (i - 1) % Int32
    @inbounds begin
        factor = step_factors[i0 + 1] / Float32(Int32(RK) + Int32(1) - j)
        for v in (VAR_DENSITY, VAR_DENSITY_ENERGY, VAR_MOMENTUM, VAR_MOMENTUM + Int32(1), VAR_MOMENTUM + Int32(2))
            k = i0 + v * nelr + 1
            variables[k] = old_variables[k] + factor * fluxes[k]
        end
    end
    return nothing
end

pfor(n, f, args) = JACC.parallel_for(range = n, f = f, args = args, sync = false, threads = BLOCK_SIZE, shmem_size = 0)

# Offload as in the original's timed region: allocation, transfers, `iterations` steps, copy back.
function offload(iterations, nelr, h_ff_variable, h_ff_fc, h_areas, h_ese, h_normals)
    h_variables = Vector{Float32}(undef, nelr * NVAR)
    offload_start = time_ns()
    d_ff_variable = JACC.array(h_ff_variable)
    d_ff_fc = JACC.array(h_ff_fc)
    d_areas = JACC.array(h_areas)
    d_normals = JACC.array(h_normals)
    d_ese = JACC.array(h_ese)
    d_variables = JACC.array(Float32, nelr * NVAR)
    d_old_variables = JACC.array(Float32, nelr * NVAR)
    d_fluxes = JACC.array(Float32, nelr * NVAR)
    d_step_factors = JACC.array(Float32, nelr)
    n32 = Int32(nelr)

    kernel_time = elapsed_ns() do
        pfor(nelr, initialize_variables, (n32, d_variables, d_ff_variable))
        pfor(nelr, initialize_variables, (n32, d_old_variables, d_ff_variable))
        pfor(nelr, initialize_variables, (n32, d_fluxes, d_ff_variable))
        pfor(nelr, initialize_buffer, (d_step_factors, 0.0f0))
        for _ in 1:iterations
            copyto!(d_old_variables, d_variables)
            pfor(nelr, compute_step_factor, (n32, d_variables, d_areas, d_step_factors))
            for j in Int32(0):Int32(RK - 1)
                pfor(nelr, compute_flux, (n32, d_ese, d_normals, d_variables, d_ff_variable, d_fluxes, d_ff_fc))
                pfor(nelr, time_step, (j, n32, d_old_variables, d_variables, d_step_factors, d_fluxes))
            end
        end
    end

    copyto!(h_variables, d_variables)
    for a in (d_ff_variable, d_ff_fc, d_areas, d_normals, d_ese, d_variables, d_old_variables, d_fluxes, d_step_factors)
        finalize(a)
    end
    offload_time = time_ns() - offload_start
    return offload_time, kernel_time, h_variables
end

function dump(h_variables, nel, nelr)
    open("density", "w") do f
        println(f, nel, " ", nelr)
        for i in 0:(nel - 1)
            @printf(f, "%g\n", h_variables[i + VAR_DENSITY * nelr + 1])
        end
    end
    open("momentum", "w") do f
        println(f, nel, " ", nelr)
        for i in 0:(nel - 1)
            for j in 0:(NDIM - 1)
                @printf(f, "%g ", h_variables[i + (VAR_MOMENTUM + j) * nelr + 1])
            end
            println(f)
        end
    end
    open("density_energy", "w") do f
        println(f, nel, " ", nelr)
        for i in 0:(nel - 1)
            @printf(f, "%g\n", h_variables[i + VAR_DENSITY_ENERGY * nelr + 1])
        end
    end
end

function main(args)
    @printf("WG size of kernel:initialize = %d\nWG size of kernel:compute_step_factor = %d\nWG size of kernel:compute_flux = %d\nWG size of kernel:time_step = %d\n",
            BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
    if length(args) < 1
        println("Please specify data file name")
        return
    end
    data_file_name = args[1]
    if !isfile(data_file_name)
        println(stderr, "Failed to find/open data file. Exit")
        exit(1)
    end

    # far field conditions (host, float arithmetic as in the original)
    angle_of_attack = Float32(3.1415926535897931 / 180.0f0) * DEG_ANGLE_OF_ATTACK
    h_ff_variable = zeros(Float32, NVAR)
    h_ff_variable[VAR_DENSITY + 1] = 1.4f0
    ff_pressure = 1.0f0
    ff_speed_of_sound = sqrt(GAMMA * ff_pressure / h_ff_variable[VAR_DENSITY + 1])
    ff_speed = FF_MACH * ff_speed_of_sound
    ffvx = ff_speed * cos(angle_of_attack)
    ffvy = ff_speed * sin(angle_of_attack)
    ffvz = 0.0f0
    h_ff_variable[VAR_MOMENTUM + 1] = h_ff_variable[VAR_DENSITY + 1] * ffvx
    h_ff_variable[VAR_MOMENTUM + 2] = h_ff_variable[VAR_DENSITY + 1] * ffvy
    h_ff_variable[VAR_MOMENTUM + 3] = h_ff_variable[VAR_DENSITY + 1] * ffvz
    h_ff_variable[VAR_DENSITY_ENERGY + 1] = h_ff_variable[VAR_DENSITY + 1] * (0.5f0 * (ff_speed * ff_speed)) + (ff_pressure / (GAMMA - 1.0f0))
    fx, fy, fz, fde = compute_flux_contribution(h_ff_variable[VAR_DENSITY_ENERGY + 1],
                                                h_ff_variable[VAR_MOMENTUM + 1], h_ff_variable[VAR_MOMENTUM + 2],
                                                h_ff_variable[VAR_MOMENTUM + 3], ff_pressure, ffvx, ffvy, ffvz)
    h_ff_fc = Float32[fx..., fy..., fz..., fde...]

    tokens = split(read(data_file_name, String))
    pos = 1
    next() = (t = tokens[pos]; pos += 1; t)
    nel = parse(Int, next())
    nelr = BLOCK_LENGTH * ((nel ÷ BLOCK_LENGTH) + min(1, nel % BLOCK_LENGTH))
    println("--cambine: nel=", nel, ", nelr=", nelr)
    h_areas = zeros(Float32, nelr)
    h_ese = zeros(Int32, nelr * NNB)
    # zeros: the original's padding loop copies the last element's normals onto
    # themselves, leaving the padded elements' normals uninitialized
    h_normals = zeros(Float32, nelr * NDIM * NNB)
    for i in 0:(nel - 1)
        h_areas[i + 1] = parse(Float32, next())
        for j in 0:(NNB - 1)
            e = parse(Int32, next())
            e < 0 && (e = Int32(-1))
            h_ese[i + j * nelr + 1] = e - Int32(1)  # Fortran numbering
            for k in 0:(NDIM - 1)
                h_normals[i + (j + k * NNB) * nelr + 1] = -parse(Float32, next())
            end
        end
    end
    last = nel - 1
    for i in nel:(nelr - 1)
        h_areas[i + 1] = h_areas[last + 1]
        for j in 0:(NNB - 1)
            h_ese[i + j * nelr + 1] = h_ese[last + j * nelr + 1]
        end
    end

    offload(1, nelr, h_ff_variable, h_ff_fc, h_areas, h_ese, h_normals)  # JIT warm-up
    offload_time, kernel_time, h_variables = offload(ITERATIONS, nelr, h_ff_variable, h_ff_fc, h_areas, h_ese, h_normals)

    @printf("Device offloading time = %f(s)\n", offload_time * 1e-9)
    @printf("Total execution time of kernels = %f(s)\n", kernel_time * 1e-9)

    if get(ENV, "OUTPUT", "no") == "yes"
        println("Saving solution...")
        dump(h_variables, nel, nelr)
    end
    println("Done...")
end

main(ARGS)
