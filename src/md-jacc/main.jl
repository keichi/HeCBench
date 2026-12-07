# md: Lennard-Jones force computation over a fixed neighbor list (SHOC MD), double precision.
# Ported from md-omp. Usage: julia --project=../jacc-common main.jl <class size> <iteration>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CMake build uses the default (double) precision: FPTYPE = double, double4 vectors.
const FPTYPE = Float64
struct Vec4
    x::FPTYPE
    y::FPTYPE
    z::FPTYPE
    w::FPTYPE
end
const zero4 = Vec4(0.0, 0.0, 0.0, 0.0)

# Problem Constants (MD.h)
const cutsq = FPTYPE(13.5)  # Square of cutoff distance
const maxNeighbors = 128    # Max number of nearest neighbors
const domainEdge = 20       # Edge length of the cubic domain
const lj1 = FPTYPE(1.5)     # LJ constants
const lj2 = FPTYPE(2.0)

# Force on one atom (0-based idx); shared by the device kernel and checkResults.
@inline function atom_force(position, neighborList, idx::Int32, nAtom::Int32, maxNeighbors::Int32,
                            lj1_t::FPTYPE, lj2_t::FPTYPE, cutsq_t::FPTYPE)
    @inbounds ipos = position[idx + Int32(1)]
    fx = fy = fz = zero(FPTYPE)
    j = Int32(0)
    while j < maxNeighbors
        @inbounds jidx = neighborList[j * nAtom + idx + Int32(1)]
        # Uncoalesced read
        @inbounds jpos = position[jidx + Int32(1)]

        # Calculate distance
        delx = ipos.x - jpos.x
        dely = ipos.y - jpos.y
        delz = ipos.z - jpos.z
        r2inv = delx * delx + dely * dely + delz * delz

        # If distance is less than cutoff, calculate force
        if r2inv > 0 && r2inv < cutsq_t
            r2inv = one(FPTYPE) / r2inv
            r6inv = r2inv * r2inv * r2inv
            forceC = r2inv * r6inv * (lj1_t * r6inv - lj2_t)
            fx += delx * forceC
            fy += dely * forceC
            fz += delz * forceC
        end
        j += Int32(1)
    end
    return Vec4(fx, fy, fz, zero(FPTYPE))
end

@inline function md_kernel(i, position, force, neighborList, nAtom, maxNeighbors, lj1_t, lj2_t, cutsq_t)
    @inbounds force[i] = atom_force(position, neighborList, (i - 1) % Int32, nAtom, maxNeighbors,
                                    lj1_t, lj2_t, cutsq_t)
    return nothing
end

md!(force, position, neighborList, nAtom; sync = false) =
    JACC.parallel_for(range = Int(nAtom), f = md_kernel, threads = 256, shmem_size = 0, sync = sync,
                      args = (position, force, neighborList, nAtom, Int32(maxNeighbors), lj1, lj2, cutsq))

distance(position, i, j) = begin
    ipos, jpos = position[i + 1], position[j + 1]
    delx = ipos.x - jpos.x
    dely = ipos.y - jpos.y
    delz = ipos.z - jpos.z
    delx * delx + dely * dely + delz * delz
end

# buildNeighborList / insertInOrder / populateNeighborList (utils.h). The
# std::list pair is a sorted array here; atoms are independent, so the outer loop is threaded.
function buildNeighborList(nAtom, position, neighborList)
    pairs = zeros(Int, nAtom)
    Threads.@threads for i in 0:(nAtom - 1)
        currList = fill(Int32(-1), maxNeighbors)
        currDist = fill(FPTYPE(floatmax(Float32)), maxNeighbors)
        for j in 0:(nAtom - 1)
            i == j && continue  # An atom cannot be its own neighbor
            distIJ = distance(position, i, j)
            distIJ > currDist[maxNeighbors] && continue
            for k in 1:maxNeighbors
                if distIJ < currDist[k]
                    # insert before k and trim the end of the list
                    for m in maxNeighbors:-1:(k + 1)
                        currDist[m] = currDist[m - 1]
                        currList[m] = currList[m - 1]
                    end
                    currDist[k] = distIJ
                    currList[k] = Int32(j)
                    break
                end
            end
        end
        validPairs = 0
        for idx in 0:(maxNeighbors - 1)
            neighborList[idx * nAtom + i + 1] = currList[idx + 1]
            currDist[idx + 1] < cutsq && (validPairs += 1)
        end
        pairs[i + 1] = validPairs
    end
    return sum(pairs)
end

function checkResults(d_force, position, neighList, nAtom)
    max_error = zero(FPTYPE)
    for i in 0:(nAtom - 1)
        f = atom_force(position, neighList, Int32(i), Int32(nAtom), Int32(maxNeighbors), lj1, lj2, cutsq)
        df = d_force[i + 1]
        # the original asserts that the device forces are not NaN
        if isnan(df.x) || isnan(df.y) || isnan(df.z)
            println(stderr, "Assertion failed: device force of atom $i is NaN")
            exit(1)
        end
        fxe = abs(f.x - df.x)
        fye = abs(f.y - df.y)
        fze = abs(f.z - df.z)
        fxe > max_error && (max_error = fxe)
        fye > max_error && (max_error = fye)
        fze > max_error && (max_error = fze)
    end
    @printf("Max error between host and device: %g\n", max_error)
    return true
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <class size> <iteration>")
        exit(1)
    end

    # Problem Parameters
    sizeClass = parse(Int, args[1])
    iteration = parse(Int, args[2])
    probSizes = (12288, 24576, 36864, 73728)
    @assert 0 <= sizeClass < 4
    @assert iteration >= 0
    nAtom = probSizes[sizeClass + 1]

    println("Initializing test problem (this can take several minutes for large problems).")

    g = CRand(123)
    position = Vector{Vec4}(undef, nAtom)
    for i in 1:nAtom
        x = FPTYPE(crand(g) % domainEdge)
        y = FPTYPE(crand(g) % domainEdge)
        z = FPTYPE(crand(g) % domainEdge)
        position[i] = Vec4(x, y, z, 0.0)  # w is uninitialized and unused in the original
    end

    println("Finished.")
    neighborList = Vector{Int32}(undef, maxNeighbors * nAtom)
    totalPairs = buildNeighborList(nAtom, position, neighborList)
    @printf("%d of %d pairs within cutoff distance = %g %%\n", totalPairs, nAtom * maxNeighbors,
            100.0 * (totalPairs / (nAtom * maxNeighbors)))

    d_position = JACC.array(position)
    d_neighborList = JACC.array(neighborList)
    d_force = JACC.array(fill(zero4, nAtom))
    n32 = Int32(nAtom)

    # warmup and result verification
    md!(d_force, d_position, d_neighborList, n32; sync = true)
    h_force = Array(d_force)

    println("Performing Correctness Check (may take several minutes)")
    checkResults(h_force, position, neighborList, nAtom)

    t = elapsed_ns() do
        for _ in 1:iteration
            md!(d_force, d_position, d_neighborList, n32)
        end
    end
    @printf("Average kernel execution time %g (s)\n", (t * 1e-9) / iteration)
    # Like the original, no PASS/FAIL verdict: checkResults only aborts when a
    # device force is NaN and reports the max error.
end

main(ARGS)
