# henry: Henry coefficient of methane in a nanoporous material by Monte Carlo insertions.
# Ported from henry-cuda. Usage: julia --project=../jacc-common main.jl <material file> <ninsertions>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUMTHREADS = 256  # number of threads per GPU block

struct StructureAtom
    x::Float64  # Cartesian position, units: A
    y::Float64
    z::Float64
    epsilon::Float64  # Lennard-Jones epsilon parameter with adsorbate, units: K
    sigma::Float64  # Lennard-Jones sigma parameter with adsorbate, units: A
end

const T = 298.0  # temperature, Kelvin
const R = 8.314  # universal gas constant, m3 - Pa / (K - mol)

@inline function LCG_random_double(seed::UInt64)
    m = 0x8000000000000000  # 2^63
    a = UInt64(2806196910506780709)
    c = 0x0000000000000001
    seed = (a * seed + c) % m
    return Float64(seed) / Float64(m), seed
end

# Boltzmann factor of methane at (x, y, z): Lennard-Jones energy over all atoms,
# nearest image (as written in the original, including its repeated tests).
@inline function compute(x::Float64, y::Float64, z::Float64, structureAtoms, natoms::Int32, L::Float64)
    E = 0.0
    for i in Int32(1):natoms
        @inbounds a = structureAtoms[i]
        dx = x - a.x
        dy = y - a.y
        dz = z - a.z

        boxupper = 0.5 * L
        boxlower = -boxupper

        dx = (dx > boxupper) ? dx - L : dx
        dx = (dx > boxupper) ? dx - L : dx
        dy = (dy > boxupper) ? dy - L : dy
        dy = (dy <= boxlower) ? dy - L : dy
        dz = (dz <= boxlower) ? dz - L : dz
        dz = (dz <= boxlower) ? dz - L : dz

        rinv = 1.0 / sqrt(muladd(dz, dz, muladd(dy, dy, dx * dx)))

        sig_ovr_r = rinv * a.sigma
        sig_ovr_r6 = sig_ovr_r^6
        sig_ovr_r12 = sig_ovr_r6 * sig_ovr_r6
        E = muladd(4.0 * a.epsilon, sig_ovr_r12 - sig_ovr_r6, E)
    end
    return exp(-E / (R * T))
end

@inline function insertions(i, boltzmannFactors, structureAtoms, natoms::Int32, L::Float64)
    seed = UInt64((i - 1) % Int32)
    r, seed = LCG_random_double(seed)
    x = L * r
    r, seed = LCG_random_double(seed)
    y = L * r
    r, seed = LCG_random_double(seed)
    z = L * r
    @inbounds boltzmannFactors[i] = compute(x, y, z, structureAtoms, natoms, L)
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: ./%s <material file> <ninsertions>\n", PROGRAM_FILE)
        exit(1)
    end
    if !isfile(args[1])
        @printf("Failed to import file %s.\n", args[1])
        exit(1)
    end
    ncycles = parse(Int32, args[2])

    epsilons = Dict("Zn" => 96.152688, "O" => 66.884614, "C" => 88.480032, "H" => 57.276566)
    sigmas = Dict("Zn" => 3.095775, "O" => 3.424075, "C" => 3.580425, "H" => 3.150565)

    lines = readlines(args[1])
    L = parse(Float64, split(lines[1])[1])
    @printf("L = %f\n", L)
    natoms = parse(Int32, split(lines[3])[1])
    @printf("%d atoms\n", natoms)

    structureAtoms = Vector{StructureAtom}(undef, natoms)
    for i in 1:natoms
        f = split(lines[4 + i])
        element = String(f[2])
        xf, yf, zf = parse.(Float64, f[3:5])
        # std::map's operator[] gives 0 for an unknown element
        structureAtoms[i] = StructureAtom(L * xf, L * yf, L * zf,
                                          get(epsilons, element, 0.0), get(sigmas, element, 0.0))
    end
    d_structureAtoms = JACC.array(structureAtoms)

    nBlocks = Int32(1024)
    insertionsPerCycle = nBlocks * Int32(NUMTHREADS)
    ninsertions = ncycles * insertionsPerCycle  # C int, wraps as in the original

    d_boltzmannFactors = JACC.array(Float64, Int(insertionsPerCycle))
    boltzmannFactors = Vector{Float64}(undef, insertionsPerCycle)

    launch() = JACC.parallel_for(range = insertionsPerCycle, f = insertions,
                                 args = (d_boltzmannFactors, d_structureAtoms, natoms, L),
                                 threads = NUMTHREADS, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original times its first, cold launch)

    total_time = 0.0
    KH = 0.0
    for _ in 1:ncycles
        total_time += elapsed_ns(launch)
        copyto!(boltzmannFactors, d_boltzmannFactors)
        for i in 1:insertionsPerCycle
            KH += boltzmannFactors[i]
        end
    end

    KH = KH / ninsertions
    KH = KH / (R * T)
    @printf("Used %d blocks with %d thread each\n", nBlocks, NUMTHREADS)
    @printf("Henry constant = %e mol/(m3 - Pa)\n", KH)
    @printf("Number of actual insertions: %d\n", ninsertions)
    @printf("Number of times we called the device kernel: %d\n", ncycles)
    @printf("Average kernel execution time %f (s)\n", (total_time * 1e-9) / ncycles)
end

main(ARGS)
