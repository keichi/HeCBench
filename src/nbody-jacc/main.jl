# nbody: all-pairs gravitational N-body simulation.
# Ported from nbody-omp. Usage: julia --project=../jacc-common main.jl [NPART [NSTEPS]]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Shared by the device step and the host reference (nbody_constants.hpp).
const kSofteningSquared = 1.0f-3
const kG = 6.67259f-11

# Array-of-structs layout, as in the original Particle struct.
struct Particle
    pos::NTuple{3, Float32}
    vel::NTuple{3, Float32}
    acc::NTuple{3, Float32}
    mass::Float32
end

# Short integrations stay in the rounding regime (see GSimulationReference.hpp).
const kFixedVerifyParticles = 2048
const kFixedVerifySteps = 10
const kRelativeTolerance = 4.0f-6

const TSTEP = 0.1f0
const SFREQ = 1

function init_particles(n)
    gen = MT19937(42)
    pos = [ntuple(_ -> uniform_float(gen, 0.0f0, 1.0f0), 3) for _ in 1:n]
    gen = MT19937(42)
    vel = [ntuple(_ -> uniform_float(gen, -1.0f0, 1.0f0) * 1.0f-3, 3) for _ in 1:n]
    gen = MT19937(42)
    nf = Float32(n)
    mass = [nf * uniform_float(gen, 0.0f0, 1.0f0) for _ in 1:n]
    return [Particle(pos[i], vel[i], (0.0f0, 0.0f0, 0.0f0), mass[i]) for i in 1:n]
end

# ---- device kernels (nbody_step.inc) ----
@inline function accelerate_particles(i, p, n)
    @inbounds pi = p[i]
    acc0, acc1, acc2 = pi.acc
    for j in 1:n
        @inbounds pj = p[j]
        dx = pj.pos[1] - pi.pos[1]
        dy = pj.pos[2] - pi.pos[2]
        dz = pj.pos[3] - pi.pos[3]
        distance_sqr = dx * dx + dy * dy + dz * dz + kSofteningSquared
        # @fastmath mirrors the CUDA version's rsqrtf; plain 1/sqrt was 1.6x slower
        distance_inv = @fastmath 1.0f0 / sqrt(distance_sqr)
        strength = kG * pj.mass * distance_inv * distance_inv * distance_inv
        acc0 += dx * strength
        acc1 += dy * strength
        acc2 += dz * strength
    end
    @inbounds p[i] = Particle(pi.pos, pi.vel, (acc0, acc1, acc2), pi.mass)
    return nothing
end

@inline function update_particles(i, p, e, dt)
    @inbounds pi = p[i]
    vel = pi.vel .+ pi.acc .* dt
    pos = pi.pos .+ vel .* dt
    @inbounds e[i] = pi.mass * (vel[1] * vel[1] + vel[2] * vel[2] + vel[3] * vel[3])
    @inbounds p[i] = Particle(pos, vel, (0.0f0, 0.0f0, 0.0f0), pi.mass)
    return nothing
end

# Serial sum on one device thread, as in the original (same summation order).
@inline function accumulate_energy(_, e, n)
    for i in 2:n
        @inbounds e[1] += e[i]
    end
    return nothing
end

function nbody_step!(p, e, n, dt)
    JACC.parallel_for(range = n, f = accelerate_particles, args = (p, n), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = update_particles, args = (p, e, dt), sync = false, shmem_size = 0)
    JACC.parallel_for(range = 1, f = accumulate_energy, args = (e, n), sync = false, shmem_size = 0)
end

energy0(e) = Array(view(e, 1:1))[1]

# ---- verification (GSimulationReference.hpp) ----
function integrate(n, steps)
    p = JACC.array(init_particles(n))
    e = JACC.zeros(Float32, n)
    for _ in 1:steps
        nbody_step!(p, e, n, TSTEP)
    end
    return 0.5f0 * energy0(e)
end

function reference_energy(n, steps)
    p = init_particles(n)
    e = zeros(Float32, n)
    for _ in 1:steps
        # host reference keeps its own association: dx * kG * m * inv^3
        p_old = copy(p)
        Threads.@threads for i in 1:n
            pi = p_old[i]
            acc0, acc1, acc2 = pi.acc
            for j in 1:n
                pj = p_old[j]
                dx = pj.pos[1] - pi.pos[1]
                dy = pj.pos[2] - pi.pos[2]
                dz = pj.pos[3] - pi.pos[3]
                distance_sqr = dx * dx + dy * dy + dz * dz + kSofteningSquared
                distance_inv = 1.0f0 / sqrt(distance_sqr)
                acc0 += dx * kG * pj.mass * distance_inv * distance_inv * distance_inv
                acc1 += dy * kG * pj.mass * distance_inv * distance_inv * distance_inv
                acc2 += dz * kG * pj.mass * distance_inv * distance_inv * distance_inv
            end
            p[i] = Particle(pi.pos, pi.vel, (acc0, acc1, acc2), pi.mass)
        end
        for i in 1:n
            update_particles(i, p, e, TSTEP)
        end
        accumulate_energy(1, e, n)
    end
    return 0.5f0 * e[1]
end

function verify(npart)
    ok = true
    for (n, steps) in ((npart, 1), (kFixedVerifyParticles, kFixedVerifySteps))
        device = integrate(n, steps)
        reference = reference_energy(n, steps)
        difference = abs(device - reference)
        finite = isfinite(device) && isfinite(reference)
        close = difference <= kRelativeTolerance * abs(reference)
        if !finite || !close
            ok = false
            msg = @sprintf("n=%d steps=%d device=%.9g reference=%.9g", n, steps, device, reference)
            if !finite
                msg *= " non-finite"
            elseif reference == 0.0f0
                msg *= " rel=inf"
            else
                msg *= @sprintf(" rel=%.3e", abs(Float64(device) - reference) / abs(Float64(reference)))
            end
            println(msg)
        end
    end
    println(ok ? "PASS" : "FAIL")
    return ok
end

# ---- timed simulation (GSimulation::Start) ----
function start(n, nsteps)
    p = JACC.array(init_particles(n))
    e = JACC.zeros(Float32, n)
    gflops = 1e-9 * ((11.0 + 10.0) * n * n + n * 19.0)
    nf = 0
    av = 0.0
    dev = 0.0
    kenergy = 0.0f0

    t0 = time_ns()
    for s in 1:nsteps
        ts0 = time_ns()
        nbody_step!(p, e, n, TSTEP)
        kenergy = 0.5f0 * energy0(e)  # device-to-host copy also synchronizes
        elapsed_seconds = (time_ns() - ts0) * 1e-9
        if s % SFREQ == 0
            nf += 1
            if nf > 2
                av += gflops * SFREQ / elapsed_seconds
                dev += gflops * SFREQ * gflops * SFREQ / (elapsed_seconds * elapsed_seconds)
            end
        end
    end
    total_time = (time_ns() - t0) * 1e-9

    av /= nf - 2
    # when nf = 3, deviation is 0 (N/A)
    dev = nf == 3 ? 0.0 : sqrt(dev / (nf - 2) - av * av)

    println()
    @printf("# Total Energy        : %g\n", kenergy)
    @printf("# Total Time (s)      : %g\n", total_time)
    @printf("# Average Performance : %g +- %g\n", av, dev)
    println("===============================")
end

function main(args)
    println("===============================")
    println(" Initialize Gravity Simulation")
    n = length(args) >= 1 ? parse(Int, args[1]) : 16000
    nsteps = 10
    if length(args) == 2
        nsteps = parse(Int, args[2])
        if nsteps < 3
            println(stderr, "The number of integration steps should be at least 3")
            exit(1)
        end
    end
    verify(n) || exit(1)  # also JIT-compiles the kernels before the timed run
    start(n, nsteps)
end

main(ARGS)
