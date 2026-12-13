# minibude: BUDE molecular docking energy evaluation mini-app.
# Ported from minibude-omp, output and launch as in minibude-cuda.
# Usage: julia --project=../jacc-common main.jl --deck DIR --wgsize N --iterations I [--numposes N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel stages the forcefield table in shared memory (a cache only):
# here it is read from global memory. One pose per work item (PPWI = 1).

const NUM_TD_PER_THREAD = 1
const DEFAULT_ITERS = 8
const DEFAULT_NPOSES = 65536
const REF_NPOSES = 65536
const DEFAULT_WGSIZE = 4
const DATA_DIR = "../data/bm1"

struct Atom
    x::Float32
    y::Float32
    z::Float32
    type::Int32
end

struct FFParams
    hbtype::Int32
    radius::Float32
    hphb::Float32
    elsc::Float32
end

const HBTYPE_F = Int32(70)
const HBTYPE_E = Int32(69)
const HARDNESS = 38.0f0
const NPNPDIST = 5.5f0
const NPPDIST = 1.0f0
const CNSTNT = 45.0f0

@inline function fasten_main(i, natlig::Int32, natpro::Int32, protein, ligand,
                             t0, t1, t2, t3, t4, t5, forcefield, etotals)
    @inbounds begin
        sx = sin(t0[i]); cx = cos(t0[i])
        sy = sin(t1[i]); cy = cos(t1[i])
        sz = sin(t2[i]); cz = cos(t2[i])
        m00 = cy * cz
        m01 = sx * sy * cz - cx * sz
        m02 = cx * sy * cz + sx * sz
        m03 = t3[i]
        m10 = cy * sz
        m11 = sx * sy * sz + cx * cz
        m12 = cx * sy * sz - sx * cz
        m13 = t4[i]
        m20 = -sy
        m21 = sx * cy
        m22 = cx * cy
        m23 = t5[i]
        etot = 0.0f0

        for il in Int32(1):natlig
            l_atom = ligand[il]
            l_params = forcefield[l_atom.type + Int32(1)]
            lhphb_ltz = l_params.hphb < 0.0f0
            lhphb_gtz = l_params.hphb > 0.0f0

            lx = m03 + l_atom.x * m00 + l_atom.y * m01 + l_atom.z * m02
            ly = m13 + l_atom.x * m10 + l_atom.y * m11 + l_atom.z * m12
            lz = m23 + l_atom.x * m20 + l_atom.y * m21 + l_atom.z * m22

            for ip in Int32(1):natpro
                p_atom = protein[ip]
                p_params = forcefield[p_atom.type + Int32(1)]

                radij = p_params.radius + l_params.radius
                r_radij = 1.0f0 / radij

                both_F = p_params.hbtype == HBTYPE_F && l_params.hbtype == HBTYPE_F
                elcdst = both_F ? 4.0f0 : 2.0f0
                elcdst1 = both_F ? 0.25f0 : 0.5f0
                type_E = p_params.hbtype == HBTYPE_E || l_params.hbtype == HBTYPE_E

                phphb_ltz = p_params.hphb < 0.0f0
                phphb_gtz = p_params.hphb > 0.0f0
                phphb_nz = p_params.hphb != 0.0f0
                p_hphb = p_params.hphb * (phphb_ltz && lhphb_gtz ? -1.0f0 : 1.0f0)
                l_hphb = l_params.hphb * (phphb_gtz && lhphb_ltz ? -1.0f0 : 1.0f0)
                distdslv = phphb_ltz ? (lhphb_ltz ? NPNPDIST : NPPDIST) :
                                       (lhphb_ltz ? NPPDIST : -floatmax(Float32))
                r_distdslv = 1.0f0 / distdslv

                chrg_init = l_params.elsc * p_params.elsc
                dslv_init = p_hphb + l_hphb

                x = lx - p_atom.x
                y = ly - p_atom.y
                z = lz - p_atom.z
                distij = sqrt(x * x + y * y + z * z)

                distbb = distij - radij
                zone1 = distbb < 0.0f0

                etot += (1.0f0 - distij * r_radij) * (zone1 ? 2 * HARDNESS : 0.0f0)

                chrg_e = chrg_init * ((zone1 ? 1.0f0 : 1.0f0 - distbb * elcdst1) *
                                      (distbb < elcdst ? 1.0f0 : 0.0f0))
                neg_chrg_e = -abs(chrg_e)
                chrg_e = type_E ? neg_chrg_e : chrg_e
                etot += chrg_e * CNSTNT

                coeff = 1.0f0 - distbb * r_distdslv
                dslv_e = dslv_init * ((distbb < distdslv && phphb_nz) ? 1.0f0 : 0.0f0)
                dslv_e *= zone1 ? 1.0f0 : coeff
                etot += dslv_e
            end
        end
        etotals[i] = etot * 0.5f0
    end
    return nothing
end

function print_timings(natlig, natpro, nposes, iterations, millis)
    ms = millis / iterations
    runtime = ms * 1e-3
    ops_per_wg = NUM_TD_PER_THREAD * 27 + natlig * (3 + NUM_TD_PER_THREAD * 18 +
        natpro * (11 + NUM_TD_PER_THREAD * 30)) + NUM_TD_PER_THREAD
    total_ops = ops_per_wg * (Float64(nposes) / NUM_TD_PER_THREAD)
    gflops = total_ops / runtime / 1e9
    interactions = Float64(nposes) * Float64(natlig) * Float64(natpro)
    @printf("- Total kernel time:    %.3f ms\n", millis)
    @printf("- Average kernel time:   %.3f ms\n", ms)
    @printf("- Interactions/s: %.3f billion\n", interactions / runtime / 1e9)
    @printf("- GFLOP/s:        %.3f\n", gflops)
end

function read_n_struct(::Type{T}, path) where {T}
    isfile(path) || throw(ArgumentError("Bad file: " * path))
    bytes = read(path)
    n = length(bytes) ÷ sizeof(T)
    return collect(reinterpret(T, bytes[1:n*sizeof(T)]))
end

function parse_count(s, name)
    v = tryparse(Int, s)
    if v === nothing
        println(stderr, "malformed value, integer required for <$name>: `$s`")
        exit(1)
    elseif v < 0
        println(stderr, "positive integer required for <$name>: `$v`")
        exit(1)
    end
    return v
end

function main(args)
    iterations = DEFAULT_ITERS
    nposes = DEFAULT_NPOSES
    wgsize = DEFAULT_WGSIZE
    deck = DATA_DIR
    i = 1
    while i <= length(args)
        arg = args[i]
        opts = arg in ("--iterations", "-i") ? 1 : arg in ("--numposes", "-n") ? 2 :
               arg in ("--wgsize", "-w") ? 3 : arg == "--deck" ? 4 : 0
        if opts > 0
            if i + 1 > length(args)
                println(stderr, "[", arg, "] specified but no value was given")
                exit(1)
            end
            i += 1
            v = args[i]
            opts == 1 && (iterations = parse_count(v, "iterations"))
            opts == 2 && (nposes = parse_count(v, "numposes"))
            opts == 3 && (wgsize = parse_count(v, "wgsize"))
            opts == 4 && (deck = v)
        else
            println("Unrecognized argument '", arg, "' (try '--help')")
            exit(1)
        end
        i += 1
    end

    ligand = read_n_struct(Atom, deck * "/ligand.in")
    protein = read_n_struct(Atom, deck * "/protein.in")
    forcefield = read_n_struct(FFParams, deck * "/forcefield.in")
    poses = read_n_struct(Float32, deck * "/poses.in")
    length(poses) ÷ 6 != nposes && throw(ArgumentError("Bad poses: $(length(poses))"))
    natlig, natpro, ntypes = length(ligand), length(protein), length(forcefield)

    println("Poses     : ", nposes)
    println("Iterations: ", iterations)
    println("Ligands   : ", natlig)
    println("Proteins  : ", natpro)
    println("Deck      : ", deck)
    println("Types     : ", ntypes)
    println("WG        : ", wgsize)

    d_protein = JACC.array(protein)
    d_ligand = JACC.array(ligand)
    d_t = ntuple(k -> JACC.array(poses[(k-1)*nposes+1:k*nposes]), 6)
    d_ff = JACC.array(forcefield)
    results = JACC.array(Float32, nposes)

    np, wg = nposes, wgsize   # the parsed options are boxed in closures
    launch() = JACC.parallel_for(range = np, f = fasten_main,
        args = (Int32(natlig), Int32(natpro), d_protein, d_ligand, d_t..., d_ff, results),
        threads = wg, sync = false, shmem_size = 0)

    launch()   # warmup (as the original)
    reps = Ref(0)
    work = () -> for k in 1:reps[]
        launch()
    end
    elapsed_ns(work)
    reps[] = iterations
    t = elapsed_ns(work)
    energies = Array(results)
    print_timings(natlig, natpro, nposes, iterations, Float64(t) * 1e-6)

    if get(ENV, "DUMP", "") == "yes"
        open("result.out", "w") do io
            @printf("\nEnergies\n")
            for k in 1:nposes
                @printf(io, "%7.2f\n", energies[k])
                k <= 16 && @printf("%7.2f\n", energies[k])
            end
        end
    end

    nRefPoses = nposes
    if nposes > REF_NPOSES
        print("Only validating the first $REF_NPOSES poses.\n")
        nRefPoses = REF_NPOSES
    end
    maxdiff = 0.0f0
    open(deck * "/ref_energies.out") do io
        for k in 1:nRefPoses
            eof(io) && throw(ErrorException("ran out of ref energies lines to verify"))
            e = parse(Float32, split(readline(io))[1])
            (abs(e) < 1.0f0 && abs(energies[k]) < 1.0f0) && continue
            diff = abs(e - energies[k]) / e
            diff > maxdiff && (maxdiff = diff)
        end
    end
    @printf("Largest difference was %.3g%%.\n\n", 100 * maxdiff)  # setprecision(3) without fixed
end

main(ARGS)
