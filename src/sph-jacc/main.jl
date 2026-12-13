# sph: smoothed particle hydrodynamics of a water column in a box.
# Ported from sph-cuda (-omp has no tiled kernels; same arithmetic).
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_FLUID_PARTICLES = 2048
const BLOCK_SIZE = 256

struct D3
    x::Float64
    y::Float64
    z::Float64
end

struct BoundaryParticle
    pos::D3
    n::D3
end

# Array-of-structs layout, as in the original fluid_particle struct.
struct FluidParticle
    density::Float64
    pressure::Float64
    pos::D3
    v::D3
    v_half::D3
    a::D3
end

Base.@kwdef mutable struct Param
    rest_density::Float64 = 0.0
    mass_particle::Float64 = 0.0
    spacing_particle::Float64 = 0.0
    smoothing_radius::Float64 = 0.0
    g::Float64 = 0.0
    time_step::Float64 = 0.0
    alpha::Float64 = 0.0
    surface_tension::Float64 = 0.0
    speed_sound::Float64 = 0.0
    number_particles::Int32 = 0
    number_fluid_particles::Int32 = 0
    number_boundary_particles::Int32 = 0
    number_steps::Int32 = 0
    steps_per_frame::Int32 = 0
end

# Immutable copy passed to the kernels (the original's d_params).
struct DParam
    rest_density::Float64
    mass_particle::Float64
    smoothing_radius::Float64
    time_step::Float64
    alpha::Float64
    surface_tension::Float64
    speed_sound::Float64
    number_fluid_particles::Int32
    number_boundary_particles::Int32
end
DParam(p::Param) = DParam(p.rest_density, p.mass_particle, p.smoothing_radius, p.time_step,
                          p.alpha, p.surface_tension, p.speed_sound,
                          p.number_fluid_particles, p.number_boundary_particles)

mutable struct AABB
    min_x::Float64; max_x::Float64
    min_y::Float64; max_y::Float64
    min_z::Float64; max_z::Float64
end

cpow(x::Float64, y::Float64) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)

# ---------------------------------------------------------------------------
# Device functions

@inline dist(p::D3, q::D3) = sqrt((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) +
                                  (p.z - q.z) * (p.z - q.z))

@inline function W(p_pos::D3, q_pos::D3, h::Float64)
    r = dist(p_pos, q_pos)
    C = 1.0 / (pi * h * h * h)
    u = r / h
    val = 0.0
    if u >= 2.0
        return val
    elseif u < 1.0
        val = 1.0 - (3.0 / 2.0) * u * u + (3.0 / 4.0) * u * u * u
    elseif u >= 1.0 && u < 2.0
        val = (1.0 / 4.0) * (2.0 - u)^3.0
    end
    val *= C
    return val
end

@inline function del_W(p_pos::D3, q_pos::D3, h::Float64)
    r = dist(p_pos, q_pos)
    C = 1.0 / (pi * h * h * h)
    u = r / h
    val = 0.0
    if u >= 2.0
        return val
    elseif u < 1.0
        val = -1.0 / (h * h) * (3.0 - 9.0 / 4.0 * u)
    elseif u >= 1.0 && u < 2.0
        val = -3.0 / (4.0 * h * r) * (2.0 - u)^2.0
    end
    val *= C
    return val
end

@inline function boundary_gamma(p_pos::D3, k_pos::D3, k_n::D3, h::Float64, speed_sound::Float64)
    r = dist(p_pos, k_pos)
    y = sqrt((p_pos.x - k_pos.x) * (p_pos.x - k_pos.x) * (k_n.x * k_n.x) +
             (p_pos.y - k_pos.y) * (p_pos.y - k_pos.y) * (k_n.y * k_n.y) +
             (p_pos.z - k_pos.z) * (p_pos.z - k_pos.z) * (k_n.z * k_n.z))
    x = r - y
    u = y / h
    # original: xi = (1-x/h)?x<h:0.0  (a swapped ternary, kept)
    xi = (1 - x / h) != 0 ? Float64(x < h) : 0.0
    C = xi * 2.0 * 0.02 * speed_sound * speed_sound / y
    if u > 0.0 && u < 2.0 / 3.0
        val = 2.0 / 3.0
    elseif u < 1.0 && u > 2.0 / 3.0
        val = (2 * u - 3.0 / 2.0 * u * u)
    elseif u < 2.0 && u > 1.0
        val = 0.5 * (2.0 - u) * (2.0 - u)
    else
        val = 0.0
    end
    val *= C
    return val
end

@inline function compute_density(p_pos::D3, p_v::D3, q_pos::D3, q_v::D3, prm::DParam)
    v_x = p_v.x - q_v.x
    v_y = p_v.y - q_v.y
    v_z = p_v.z - q_v.z
    density = prm.mass_particle * del_W(p_pos, q_pos, prm.smoothing_radius)
    density_x = density * v_x * (p_pos.x - q_pos.x)
    density_y = density * v_y * (p_pos.y - q_pos.y)
    density_z = density * v_z * (p_pos.z - q_pos.z)
    return (density_x + density_y + density_z) * prm.time_step
end

@inline function compute_pressure(p_density::Float64, prm::DParam)
    gam = 7.0
    B = prm.rest_density * prm.speed_sound * prm.speed_sound / gam
    return B * ((p_density / prm.rest_density)^gam - 1.0)
end

@inline function compute_acceleration(p_pos::D3, p_v::D3, p_density, p_pressure,
                                      q_pos::D3, q_v::D3, q_density, q_pressure, prm::DParam)
    h = prm.smoothing_radius
    alpha = prm.alpha
    speed_sound = prm.speed_sound
    mass_particle = prm.mass_particle
    surface_tension = prm.surface_tension

    accel = (p_pressure / (p_density * p_density) + q_pressure / (q_density * q_density)) *
            mass_particle * del_W(p_pos, q_pos, h)
    ax = -accel * (p_pos.x - q_pos.x)
    ay = -accel * (p_pos.y - q_pos.y)
    az = -accel * (p_pos.z - q_pos.z)

    VdotR = (p_v.x - q_v.x) * (p_pos.x - q_pos.x) + (p_v.y - q_v.y) * (p_pos.y - q_pos.y) +
            (p_v.z - q_v.z) * (p_pos.z - q_pos.z)
    if VdotR < 0.0
        nu = 2.0 * alpha * h * speed_sound / (p_density + q_density)
        r2 = (p_pos.x - q_pos.x) * (p_pos.x - q_pos.x) + (p_pos.y - q_pos.y) * (p_pos.y - q_pos.y) +
             (p_pos.z - q_pos.z) * (p_pos.z - q_pos.z)
        eps = h / 10.0
        stress = nu * VdotR / (r2 + eps * h * h)
        accel = mass_particle * stress * del_W(p_pos, q_pos, h)
        ax += accel * (p_pos.x - q_pos.x)
        ay += accel * (p_pos.y - q_pos.y)
        az += accel * (p_pos.z - q_pos.z)
    end

    accel = surface_tension * W(p_pos, q_pos, h)
    ax += accel * (p_pos.x - q_pos.x)
    ay += accel * (p_pos.y - q_pos.y)
    az += accel * (p_pos.z - q_pos.z)
    return ax, ay, az
end

# ---------------------------------------------------------------------------
# Kernels: CUDA stages tiles of particles in shared memory only as a cache;
# here every work item reads them from global memory (same summation order).

@inline function update_pressures(i, fp, prm::DParam)
    n = prm.number_fluid_particles
    @inbounds p = fp[i]
    density = p.density
    for j in Int32(1):n
        @inbounds q = fp[j]
        density += compute_density(p.pos, p.v, q.pos, q.v, prm)
    end
    @inbounds fp[i] = FluidParticle(density, compute_pressure(density, prm), p.pos, p.v, p.v_half, p.a)
    return nothing
end

@inline function update_accelerations_fp(i, fp, prm::DParam)
    n = prm.number_fluid_particles
    ax = 0.0
    ay = 0.0
    az = -9.8
    @inbounds p = fp[i]
    for j in Int32(1):n
        if i != j
            @inbounds q = fp[j]
            tx, ty, tz = compute_acceleration(p.pos, p.v, p.density, p.pressure,
                                              q.pos, q.v, q.density, q.pressure, prm)
            ax += tx
            ay += ty
            az += tz
        end
    end
    @inbounds fp[i] = FluidParticle(p.density, p.pressure, p.pos, p.v, p.v_half, D3(ax, ay, az))
    return nothing
end

@inline function update_accelerations_bp(i, fp, bp, prm::DParam)
    nb = prm.number_boundary_particles
    @inbounds p = fp[i]
    ax = p.a.x; ay = p.a.y; az = p.a.z
    for j in Int32(1):nb
        @inbounds k = bp[j]
        bGamma = boundary_gamma(p.pos, k.pos, k.n, prm.smoothing_radius, prm.speed_sound)
        ax += bGamma * k.n.x
        ay += bGamma * k.n.y
        az += bGamma * k.n.z
    end
    @inbounds fp[i] = FluidParticle(p.density, p.pressure, p.pos, p.v, p.v_half, D3(ax, ay, az))
    return nothing
end

@inline function update_positions(i, fp, prm::DParam)
    dt = prm.time_step
    @inbounds p = fp[i]
    a = p.a
    vh = D3(p.v_half.x + dt * a.x, p.v_half.y + dt * a.y, p.v_half.z + dt * a.z)
    v = D3(vh.x + a.x * (dt / 2.0), vh.y + a.y * (dt / 2.0), vh.z + a.z * (dt / 2.0))
    pos = D3(p.pos.x + dt * vh.x, p.pos.y + dt * vh.y, p.pos.z + dt * vh.z)
    @inbounds fp[i] = FluidParticle(p.density, p.pressure, pos, v, vh, a)
    return nothing
end

function step!(nsteps, d_fp, d_bp, prm::DParam)
    n = Int(prm.number_fluid_particles)
    for _ in 1:nsteps
        JACC.parallel_for(range = n, f = update_pressures, args = (d_fp, prm), threads = BLOCK_SIZE,
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = update_accelerations_fp, args = (d_fp, prm),
                          threads = BLOCK_SIZE, sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = update_accelerations_bp, args = (d_fp, d_bp, prm),
                          threads = BLOCK_SIZE, sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = update_positions, args = (d_fp, prm), threads = BLOCK_SIZE,
                          sync = false, shmem_size = 0)
    end
end

# ---------------------------------------------------------------------------
# Host setup (geometry.cu, fluid.cu)

function construct_boundary_box(boundary::AABB, params::Param)
    spacing = params.spacing_particle
    num_x = Int32(ceil((boundary.max_x - boundary.min_x) / spacing))
    num_y = Int32(ceil((boundary.max_y - boundary.min_y) / spacing))
    num_z = Int32(ceil((boundary.max_z - boundary.min_z) / spacing))
    min_x = boundary.min_x
    min_y = boundary.min_y
    min_z = boundary.min_z
    max_x = min_x + (num_x - 1) * spacing
    max_y = min_y + (num_y - 1) * spacing
    max_z = min_z + (num_z - 1) * spacing
    boundary.max_x = max_x
    boundary.max_y = max_y
    boundary.max_z = max_z
    r3 = 1.0 / sqrt(3.0)
    r2 = 1.0 / sqrt(2.0)
    b = BoundaryParticle[]
    add(px, py, pz, nx, ny, nz) = push!(b, BoundaryParticle(D3(px, py, pz), D3(nx, ny, nz)))
    add(min_x, max_y, min_z, r3, -r3, r3)
    add(max_x, max_y, min_z, -r3, -r3, r3)
    add(min_x, max_y, max_z, r3, -r3, -r3)
    add(max_x, max_y, max_z, -r3, -r3, -r3)
    add(min_x, min_y, min_z, r3, r3, r3)
    add(max_x, min_y, min_z, -r3, r3, r3)
    add(min_x, min_y, max_z, r3, r3, -r3)
    add(max_x, min_y, max_z, -r3, r3, -r3)
    for nx in 0:(num_x - 3)
        x = min_x + spacing + nx * spacing
        add(x, max_y, min_z, 0.0, -r2, r2)
        add(x, max_y, max_z, 0.0, -r2, -r2)
        add(x, min_y, min_z, 0.0, r2, r2)
        add(x, min_y, max_z, 0.0, r2, -r2)
    end
    for ny in 0:(num_y - 3)
        y = min_y + spacing + ny * spacing
        add(max_x, y, min_z, -r2, 0.0, r2)
        add(max_x, y, max_z, -r2, 0.0, -r2)
        add(min_x, y, min_z, r2, 0.0, r2)
        add(min_x, y, max_z, r2, 0.0, -r2)
        for nx in 0:(num_x - 3)
            x = min_x + spacing + nx * spacing
            add(x, y, max_z, 0.0, 0.0, -1.0)
            add(x, y, min_z, 0.0, 0.0, 1.0)
        end
    end
    for nz in 0:(num_z - 3)
        z = min_z + spacing + nz * spacing
        add(min_x, max_y, z, r2, -r2, 0.0)
        add(max_x, max_y, z, -r2, -r2, 0.0)
        add(min_x, min_y, z, r2, r2, 0.0)
        add(max_x, min_y, z, -r2, r2, 0.0)
        for nx in 0:(num_x - 3)
            x = min_x + spacing + nx * spacing
            add(x, max_y, z, 0.0, -1.0, 0.0)
            add(x, min_y, z, 0.0, 1.0, 0.0)
        end
        for ny in 0:(num_y - 3)
            y = min_y + spacing + ny * spacing
            add(min_x, y, z, 1.0, 0.0, 0.0)
            add(max_x, y, z, -1.0, 0.0, 0.0)
        end
    end
    @assert length(b) <= params.number_boundary_particles  # fits the original's allocation
    params.number_boundary_particles = length(b)
    params.number_particles = params.number_fluid_particles + params.number_boundary_particles
    return b
end

function init_params(water::AABB, boundary::AABB, params::Param)
    params.number_fluid_particles = NUM_FLUID_PARTICLES
    params.rest_density = 1000.0
    params.g = 9.8
    params.alpha = 0.02
    params.surface_tension = 0.01
    params.number_steps = 500
    volume = (water.max_x - water.min_x) * (water.max_y - water.min_y) * (water.max_z - water.min_z)
    params.mass_particle = params.rest_density * (volume / params.number_fluid_particles)
    params.spacing_particle = cpow(volume / params.number_fluid_particles, 1.0 / 3.0)
    params.smoothing_radius = params.spacing_particle
    num_x = Int32(ceil((boundary.max_x - boundary.min_x) / params.spacing_particle))
    num_y = Int32(ceil((boundary.max_y - boundary.min_y) / params.spacing_particle))
    num_z = Int32(ceil((boundary.max_z - boundary.min_z) / params.spacing_particle))
    params.number_boundary_particles = (2 * num_x * num_z) + (2 * num_y * num_z) + (2 * num_y * num_z)
    params.number_particles = params.number_boundary_particles + params.number_fluid_particles
    max_height = water.max_y
    max_velocity = sqrt(2.0 * params.g * max_height)
    params.speed_sound = max_velocity / sqrt(0.01)
    params.time_step = 0.4 * params.smoothing_radius / (params.speed_sound * (1 + 0.6 * params.alpha))
    params.steps_per_frame = unsafe_trunc(Int32, 1.0 / (params.time_step * 30.0))
    @printf("Using time step: %f\n", params.time_step)
end

function init_particles(water::AABB, boundary::AABB, params::Param)
    nf = Int(params.number_fluid_particles)
    zero3 = D3(0.0, 0.0, 0.0)
    pos = fill(zero3, nf)   # malloc'd in C; every slot is written below at these sizes
    spacing = params.spacing_particle
    i = 0
    z = water.min_z
    while z <= water.max_z
        y = water.min_y
        while y <= water.max_y
            x = water.min_x
            while x <= water.max_x
                if i < nf
                    pos[i + 1] = D3(x, y, z)
                    i += 1
                end
                x += spacing
            end
            y += spacing
        end
        z += spacing
    end
    params.number_fluid_particles = i
    # eulerStart: v_half = v - g*dt/2 in z
    dt_half = params.time_step / 2.0
    fp = [FluidParticle(params.rest_density, 0.0, pos[k], zero3, D3(0.0, 0.0, 0.0 - params.g * dt_half), zero3)
          for k in 1:i]
    bp = construct_boundary_box(boundary, params)
    return fp, bp
end

function write_file(particles, params::Param)
    name = "sim-0.csv"
    io = IOBuffer()
    for k in 1:params.number_fluid_particles
        p = particles[k]
        @printf(io, "%f,%f,%f\n", p.pos.x, p.pos.y, p.pos.z)
    end
    write(name, take!(io))
    @printf("wrote file: %s\n", name)
end

function main()
    params = Param()
    water = AABB(0.1, 0.5, 0.1, 0.5, 0.08, 0.8)
    boundary = AABB(0.0, 1.1, 0.0, 1.1, 0.0, 1.1)
    init_params(water, boundary, params)
    fp, bp = init_particles(water, boundary, params)
    prm = DParam(params)

    d_fp = JACC.array(fp)
    d_bp = JACC.array(bp)

    # JIT warm-up on a scratch copy (the steps update the particles in place)
    scratch = JACC.array(fp)
    work(d, n) = () -> step!(n, d, d_bp, prm)
    elapsed_ns(work(scratch, 1))

    t = elapsed_ns(work(d_fp, Int(params.number_steps)))
    @printf("Average execution time of sph kernels: %f (ms)\n", (Float32(t) * 1.0f-6) / params.number_steps)

    write_file(Array(d_fp), params)
end

main()
