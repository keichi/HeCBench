# sheath: 1D sheath particle-in-cell simulation.
# Ported from sheath-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# constants
const EPS_0 = 8.85418782e-12
const K = 1.38065e-23
const ME = 9.10938215e-31
const QE = 1.602176565e-19
const AMU = 1.660538921e-27
const EV_TO_K = 11604.52

# simulation parameters
const PLASMA_DEN = 1e16
const NUM_IONS = 500000
const NUM_ELECTRONS = 500000
const DX = 1e-4
const NC = 100
const NUM_TS = 1000
const DT = 1e-11
const ELECTRON_TEMP = 3.0
const ION_TEMP = 1.0

const X0 = 0
const XL = NC * DX
const XMAX = X0 + XL

const THREADS_PER_BLOCK = 256

const ni = NC + 1
const x0 = Float64(X0)
const dx = DX
const xl = XL

struct Particle
    x::Float64
    v::Float64
    alive::Bool
end

mutable struct Species
    mass::Float64
    charge::Float64
    spwt::Float64
    np::Int
    np_alloc::Int
    part::Vector{Particle}
end

const crng = CRand(123)
rnd() = crand(crng) / Float64(HeCBenchJACC.RAND_MAX)

function SampleVel(v_th)
    M = 12
    sum = 0.0
    for i in 1:M
        sum += rnd()
    end
    return sqrt(0.5) * v_th * (sum - M / 2.0) / sqrt(M / 12.0)
end

@inline XtoL(pos::Float64) = (pos - 0) / DX

# atomic scatter of a value onto the field at logical coordinate lc (as in
# the CUDA code: global atomics, no shared memory)
@inline function scatter(lc::Float64, value::Float32, field)
    i = unsafe_trunc(Int32, lc)
    di = Float32(lc - i)
    JACC.@atomic :monotonic field[i + Int32(1)] += value * (1 - di)
    JACC.@atomic :monotonic field[i + Int32(2)] += value * di
end

@inline function gather(lc::Float64, field)
    i = unsafe_trunc(Int32, lc)
    di = lc - i
    @inbounds return muladd(field[i + Int32(1)], 1 - di, field[i + Int32(2)] * di)
end

@inline function scatterParticle(p, particles, den)
    @inbounds part = particles[p]
    if part.alive
        scatter(XtoL(part.x), 1.0f0, den)
    end
    return nothing
end

@inline function pushParticle(p, particles, ef, qm::Float64)
    @inbounds part = particles[p]
    if part.alive
        lc = XtoL(part.x)
        part_ef = gather(lc, ef)
        v = muladd(DT * qm, part_ef, part.v)
        x = muladd(DT, v, part.x)
        alive = !(x < X0 || x >= XMAX)
        @inbounds particles[p] = Particle(x, v, alive)
    end
    return nothing
end

@inline function rewindParticle(p, particles, ef, qm::Float64)
    @inbounds part = particles[p]
    if part.alive
        part_ef = gather(XtoL(part.x), ef)
        @inbounds particles[p] = Particle(part.x, muladd(-(0.5 * DT * qm), part_ef, part.v), true)
    end
    return nothing
end

function ScatterSpecies(species, part_gpu, den, den_gpu)
    fill!(den_gpu, 0)
    t = elapsed_ns() do
        JACC.parallel_for(range = species.np_alloc, f = scatterParticle, args = (part_gpu, den_gpu),
                          sync = false, threads = THREADS_PER_BLOCK, shmem_size = 0)
    end
    copyto!(den, Array(den_gpu))
    for i in 1:ni
        den[i] *= species.spwt / dx
    end
    den[1] *= 2.0
    den[ni] *= 2.0
    return t
end

function AddParticle(species, x, v)
    if species.np > species.np_alloc - 1
        print("Too many particles!\n")
        exit(255)
    end
    species.part[species.np + 1] = Particle(x, v, true)
    species.np += 1
end

function ComputeRho(rho, ndi, nde, ions, electrons)
    for i in 1:ni
        rho[i] = ions.charge * ndi[i] + electrons.charge * nde[i]
    end
end

function SolvePotential(phi, rho)
    L2 = 0.0
    dx2 = dx * dx
    phi[1] = phi[ni] = 0
    for solver_it in 0:39999
        for i in 2:(ni - 1)
            g = 0.5 * (phi[i - 1] + phi[i + 1] + dx2 * rho[i] / EPS_0)
            phi[i] = phi[i] + 1.4 * (g - phi[i])
        end
        if solver_it % 25 == 0
            sum = 0.0
            for i in 2:(ni - 1)
                R = -rho[i] / EPS_0 - (phi[i - 1] - 2 * phi[i] + phi[i + 1]) / dx2
                sum += R * R
            end
            L2 = sqrt(sum) / ni
            L2 < 1e-4 && return true
        end
    end
    @printf("Gauss-Seidel solver failed to converge, L2=%.3g!\n", L2)
    return false
end

function ComputeEF(phi, ef, ef_gpu)
    for i in 2:(ni - 1)
        ef[i] = -(phi[i + 1] - phi[i - 1]) / (2 * dx)
    end
    ef[1] = -(phi[2] - phi[1]) / dx
    ef[ni] = -(phi[ni] - phi[ni - 1]) / dx
    copyto!(ef_gpu, ef)
end

function launch_species(kernel, species, part_gpu, ef_gpu)
    qm = species.charge / species.mass
    JACC.parallel_for(range = species.np_alloc, f = kernel, args = (part_gpu, ef_gpu, qm),
                      sync = false, threads = THREADS_PER_BLOCK, shmem_size = 0)
end

function WriteResults(io, ts, nde, ndi, rho, phi, ef)
    @printf(io, "ZONE I=%d T=ZONE_%06d\n", ni, ts)
    for i in 1:ni
        @printf(io, "%g %g %g %g %g %g\n", (i - 1) * dx, nde[i], ndi[i], rho[i], phi[i], ef[i])
    end
    flush(io)
end

function main()
    sp_time = 0
    phi = zeros(Float64, ni)
    rho = zeros(Float64, ni)
    ef = zeros(Float64, ni)
    nde = zeros(Float32, ni)
    ndi = zeros(Float32, ni)

    nde_gpu = JACC.zeros(Float32, ni)
    ndi_gpu = JACC.zeros(Float32, ni)
    ef_gpu = JACC.zeros(Float64, ni)

    ions = Species(16 * AMU, QE, PLASMA_DEN * xl / NUM_IONS, 0, NUM_IONS, Vector{Particle}(undef, NUM_IONS))
    electrons = Species(ME, -QE, PLASMA_DEN * xl / NUM_ELECTRONS, 0, NUM_ELECTRONS,
                        Vector{Particle}(undef, NUM_ELECTRONS))

    delta_ions = xl / NUM_IONS
    v_thi = sqrt(2 * K * ION_TEMP * EV_TO_K / ions.mass)
    for p in 0:(NUM_IONS - 1)
        AddParticle(ions, x0 + p * delta_ions, SampleVel(v_thi))
    end
    delta_electrons = xl / NUM_ELECTRONS
    v_the = sqrt(2 * K * ELECTRON_TEMP * EV_TO_K / electrons.mass)
    for p in 0:(NUM_ELECTRONS - 1)
        AddParticle(electrons, x0 + p * delta_electrons, SampleVel(v_the))
    end

    ions_part_gpu = JACC.array(ions.part)
    electrons_part_gpu = JACC.array(electrons.part)

    sp_time += ScatterSpecies(ions, ions_part_gpu, ndi, ndi_gpu)
    sp_time += ScatterSpecies(electrons, electrons_part_gpu, nde, nde_gpu)
    ComputeRho(rho, ndi, nde, ions, electrons)
    SolvePotential(phi, rho)
    ComputeEF(phi, ef, ef_gpu)
    launch_species(rewindParticle, ions, ions_part_gpu, ef_gpu)
    launch_species(rewindParticle, electrons, electrons_part_gpu, ef_gpu)

    # JIT warm-up of the push kernel on a scratch copy (the first scatter and
    # rewind launches above are the original's own, untimed)
    scratch = copy(ions_part_gpu)
    launch_species(pushParticle, ions, scratch, ef_gpu)
    JACC.synchronize()
    finalize(scratch)

    file_res = open("result.dat", "w")
    print(file_res, "VARIABLES = x nde ndi rho phi ef\n")
    WriteResults(file_res, 0, nde, ndi, rho, phi, ef)

    time = elapsed_ns() do
        for ts in 1:NUM_TS
            sp_time += ScatterSpecies(ions, ions_part_gpu, ndi, ndi_gpu)
            sp_time += ScatterSpecies(electrons, electrons_part_gpu, nde, nde_gpu)
            ComputeRho(rho, ndi, nde, ions, electrons)
            SolvePotential(phi, rho)
            ComputeEF(phi, ef, ef_gpu)
            launch_species(pushParticle, electrons, electrons_part_gpu, ef_gpu)
            launch_species(pushParticle, ions, ions_part_gpu, ef_gpu)
            if ts % 25 == 0
                max_phi = abs(phi[1])
                for i in 1:ni
                    abs(phi[i]) > max_phi && (max_phi = abs(phi[i]))
                end
                @printf("TS:%i\tnp_i:%d\tnp_e:%d\tdphi:%.3g\n", ts, ions.np, electrons.np, max_phi - phi[1])
            end
            ts % 1000 == 0 && WriteResults(file_res, ts, nde, ndi, rho, phi, ef)
        end
    end
    close(file_res)

    @printf("Total kernel execution time (scatter particles) : %.3g (s)\n", sp_time * 1.0f-9)
    @printf("Total time for %d time steps: %.3g (s)\n", NUM_TS, time * 1.0f-9)
    @printf("Time per time step: %.3g (ms)\n", (time * 1.0f-6) / NUM_TS)
end

main()
