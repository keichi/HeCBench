# clenergy: direct Coulomb summation of the electrostatic potential on a 2D lattice
# (1M atoms in chunks of 4000). Ported from clenergy-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAXATOMS = 4000

const UNROLLX = Int32(8)
const UNROLLY = Int32(1)
const BLOCKSIZEX = Int32(8)
const BLOCKSIZEY = Int32(8)
const BLOCKSIZE = BLOCKSIZEX * BLOCKSIZEY

struct Float4
    x::Float32
    y::Float32
    z::Float32
    w::Float32
end

# rsqrtf
@inline rsqrt(x::Float32) = @fastmath 1.0f0 / sqrt(x)

# This kernel calculates coulombic potential at each grid point and
# stores the results in the output array. Work items are numbered block by
# block (8x8 threads, threadIdx.x fastest) over a gridDimX x gridDimY grid.
@inline function cenergy(i, numatoms::Int32, gridspacing::Float32, energygrid, atominfo, gridDimX::Int32)
    blk, t = divrem((i - 1) % Int32, BLOCKSIZE)
    by, bx = divrem(blk, gridDimX)
    ty, tx = divrem(t, BLOCKSIZEX)
    xindex = bx * BLOCKSIZEX * UNROLLX + tx
    yindex = by * BLOCKSIZEY + ty
    outaddr = gridDimX * BLOCKSIZEX * UNROLLX * yindex + xindex

    coory = gridspacing * Float32(yindex)
    coorx = gridspacing * Float32(xindex)

    energyvalx1 = 0.0f0
    energyvalx2 = 0.0f0
    energyvalx3 = 0.0f0
    energyvalx4 = 0.0f0
    energyvalx5 = 0.0f0
    energyvalx6 = 0.0f0
    energyvalx7 = 0.0f0
    energyvalx8 = 0.0f0

    gridspacing_u = gridspacing * Float32(BLOCKSIZEX)

    #
    # XXX 59/8 FLOPS per atom
    #
    for atomid in Int32(1):numatoms
        @inbounds a = atominfo[atomid]
        dy = coory - a.y
        dyz2 = muladd(dy, dy, a.z)

        dx1 = coorx - a.x
        dx2 = dx1 + gridspacing_u
        dx3 = dx2 + gridspacing_u
        dx4 = dx3 + gridspacing_u
        dx5 = dx4 + gridspacing_u
        dx6 = dx5 + gridspacing_u
        dx7 = dx6 + gridspacing_u
        dx8 = dx7 + gridspacing_u

        energyvalx1 = muladd(a.w, rsqrt(muladd(dx1, dx1, dyz2)), energyvalx1)
        energyvalx2 = muladd(a.w, rsqrt(muladd(dx2, dx2, dyz2)), energyvalx2)
        energyvalx3 = muladd(a.w, rsqrt(muladd(dx3, dx3, dyz2)), energyvalx3)
        energyvalx4 = muladd(a.w, rsqrt(muladd(dx4, dx4, dyz2)), energyvalx4)
        energyvalx5 = muladd(a.w, rsqrt(muladd(dx5, dx5, dyz2)), energyvalx5)
        energyvalx6 = muladd(a.w, rsqrt(muladd(dx6, dx6, dyz2)), energyvalx6)
        energyvalx7 = muladd(a.w, rsqrt(muladd(dx7, dx7, dyz2)), energyvalx7)
        energyvalx8 = muladd(a.w, rsqrt(muladd(dx8, dx8, dyz2)), energyvalx8)
    end

    o = outaddr + Int32(1)
    @inbounds energygrid[o] += energyvalx1
    @inbounds energygrid[o + Int32(1) * BLOCKSIZEX] += energyvalx2
    @inbounds energygrid[o + Int32(2) * BLOCKSIZEX] += energyvalx3
    @inbounds energygrid[o + Int32(3) * BLOCKSIZEX] += energyvalx4
    @inbounds energygrid[o + Int32(4) * BLOCKSIZEX] += energyvalx5
    @inbounds energygrid[o + Int32(5) * BLOCKSIZEX] += energyvalx6
    @inbounds energygrid[o + Int32(6) * BLOCKSIZEX] += energyvalx7
    @inbounds energygrid[o + Int32(7) * BLOCKSIZEX] += energyvalx8
    return nothing
end

# atoms is the flat x,y,z,q array; `first` the 0-based atom to start from
function copyatoms(atoms, first, count, zplane::Float32, atominfo)
    if count > MAXATOMS
        println("Atom count exceeds constant buffer storage capacity")
        return -1
    end

    atompre = Vector{Float4}(undef, count)
    for i in 0:(count - 1)
        a = 4 * (first + i)
        dz = zplane - atoms[a + 3]
        atompre[i + 1] = Float4(atoms[a + 1], atoms[a + 2], dz * dz, atoms[a + 4])
    end

    copyto!(atominfo, 1, atompre, 1, count)
    return 0
end

function initatoms(count, volsize, gridspacing::Float32)
    g = CRand(2)
    atoms = Vector{Float32}(undef, count * 4)

    # compute grid dimensions in angstroms
    size = (gridspacing * Float32(volsize[1]), gridspacing * Float32(volsize[2]), gridspacing * Float32(volsize[3]))

    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for i in 0:(count - 1)
        addr = i * 4
        atoms[addr + 1] = (Float32(crand(g)) / rmax) * size[1]
        atoms[addr + 2] = (Float32(crand(g)) / rmax) * size[2]
        atoms[addr + 3] = (Float32(crand(g)) / rmax) * size[3]
        atoms[addr + 4] = Float32((Float64(Float32(crand(g)) / rmax) * 2.0) - 1.0)  # charge
    end
    return atoms
end

function main(args)
    statestr = "|/-\\."
    state = 0

    println("GPU accelerated coulombic potential microbenchmark")
    println("--------------------------------------------------------")
    println("  Single-threaded single-device test run.")

    # number of atoms to simulate
    atomcount = 1000000

    # setup energy grid size
    volsize = (768, 768, 1)

    # set voxel spacing
    gridspacing = 0.1f0

    # setup grid and block sizes
    Bsz = (Int(BLOCKSIZEX), Int(BLOCKSIZEY), 1)
    Gsz = (volsize[1] ÷ (Bsz[1] * Int(UNROLLX)), volsize[2] ÷ (Bsz[2] * Int(UNROLLY)), volsize[3])
    nitems = prod(Gsz) * prod(Bsz)

    copytotal = 0.0f0
    runtotal = 0.0f0

    @printf("Grid size: %d x %d x %d\n", volsize...)
    @printf("Running kernel(atoms:%d, gridspacing %g, z %d)\n", atomcount, gridspacing, 0)

    # allocate and initialize atom coordinates and charges
    atoms = initatoms(atomcount, volsize, gridspacing)

    # allocate and initialize the GPU output array
    volmemsz = 4 * prod(volsize)
    @printf("Allocating %.2fMB of memory for output buffer...\n", volmemsz / (1024.0 * 1024.0))

    doutput = JACC.zeros(Float32, prod(volsize))
    datominfo = JACC.array(fill(Float4(0, 0, 0, 0), MAXATOMS))

    launch(runatoms, out) =
        JACC.parallel_for(range = nitems, f = cenergy, threads = prod(Bsz), shmem_size = 0, sync = false,
                          args = (Int32(runatoms), Float32(0.1), out, datominfo, Int32(Gsz[1])))

    # JIT warm-up on a scratch output buffer (not timed)
    copyatoms(atoms, 0, MAXATOMS, 0 * gridspacing, datominfo)
    launch(MAXATOMS, JACC.zeros(Float32, prod(volsize)))
    JACC.synchronize()

    println("starting run...")
    masterstart = time_ns()

    iterations = 0
    for atomstart in 0:MAXATOMS:(atomcount - 1)
        iterations += 1
        atomsremaining = atomcount - atomstart
        runatoms = atomsremaining > MAXATOMS ? MAXATOMS : atomsremaining

        @printf("%c\r", statestr[state + 1])
        flush(stdout)
        state = (state + 1) & 3

        # copy the atoms to the GPU
        t0 = time_ns()
        copyatoms(atoms, atomstart, runatoms, 0 * gridspacing, datominfo) != 0 && exit(1)
        copytotal += Float32((time_ns() - t0) * 1e-9)

        # RUN the kernel...
        runtotal += Float32(elapsed_ns(() -> launch(runatoms, doutput)) * 1e-9)
    end
    println("Done")

    mastertotal = Float32((time_ns() - masterstart) * 1e-9)

    # Copy the GPU output data back to the host and use/store it..
    t0 = time_ns()
    energy = Array(doutput)
    hostcopytotal = Float32((time_ns() - t0) * 1e-9)

    for j in 0:7
        for i in 0:7
            addr = j * volsize[1] + i
            @printf("[%d] %.1f ", addr, energy[addr + 1])
        end
        println()
    end

    @printf("Final calculation required %d iterations of %d atoms\n", iterations, MAXATOMS)
    @printf("Copy time: %f seconds, %f per iteration\n", copytotal, copytotal / Float32(iterations))
    @printf("Kernel time: %f seconds, %f per iteration\n", runtotal, runtotal / Float32(iterations))
    @printf("Total time: %f seconds\n", mastertotal)
    @printf("Kernel invocation rate: %f iterations per second\n", iterations / mastertotal)
    @printf("GPU to host copy bandwidth: %gMB/sec, %f seconds total\n",
            (volmemsz / (1024.0 * 1024.0)) / hostcopytotal, hostcopytotal)

    atomevalssec = (Float64(volsize[1]) * volsize[2] * volsize[3] * atomcount) / (mastertotal * 1000000000.0)
    @printf("Efficiency metric, %g billion atom evals per second\n", atomevalssec)

    # 59/8 FLOPS per atom eval
    @printf("FP performance: %g GFLOPS\n", atomevalssec * (59.0 / 8.0))
end

main(ARGS)
