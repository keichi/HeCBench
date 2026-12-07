# ising: 2D Ising model, checkerboard Metropolis updates. Ported from ising-omp.
# Usage: julia --project=../jacc-common main.jl [-x nx] [-y ny] [-a alpha] [-s seed] [-w nwarmup] [-n niters]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TCRIT = 2.26918531421f0
const THREADS = 128

@inline function init_spins(tid, lattice, randvals)
    @inbounds lattice[tid] = randvals[tid] < 0.5f0 ? Int8(-1) : Int8(1)
    return nothing
end

# Shared by the kernel and the reference: one site of one color.
@inline function update_site!(lattice, op_lattice, randvals, inv_temp::Float32, i::Int32, j::Int32,
                              nx::Int32, ny::Int32, is_black::Bool)
    ipp = (i + Int32(1) < nx) ? i + Int32(1) : Int32(0)
    inn = (i - Int32(1) >= 0) ? i - Int32(1) : nx - Int32(1)
    jpp = (j + Int32(1) < ny) ? j + Int32(1) : Int32(0)
    jnn = (j - Int32(1) >= 0) ? j - Int32(1) : ny - Int32(1)
    odd = (i % Int32(2)) != 0
    joff = is_black ? (odd ? jpp : jnn) : (odd ? jnn : jpp)
    @inbounds nn_sum = op_lattice[inn*ny+j+1] + op_lattice[i*ny+j+1] + op_lattice[ipp*ny+j+1] + op_lattice[i*ny+joff+1]
    @inbounds lij = lattice[i*ny+j+1]
    acceptance_ratio = exp(-2.0f0 * inv_temp * Float32(nn_sum) * Float32(lij))
    @inbounds if randvals[i*ny+j+1] < acceptance_ratio
        lattice[i*ny+j+1] = -lij
    end
    return nothing
end

@inline function update_lattice(tid, lattice, op_lattice, randvals, inv_temp, nx, ny, is_black)
    t = (tid - 1) % Int32
    i = Core.Intrinsics.sdiv_int(t, ny)
    j = Core.Intrinsics.srem_int(t, ny)
    update_site!(lattice, op_lattice, randvals, inv_temp, i, j, nx, ny, is_black)
    return nothing
end

function update(lattice_b, lattice_w, randvals, inv_temp, nx, ny)
    n = Int(nx) * Int(ny ÷ 2)
    JACC.parallel_for(range = n, f = update_lattice, args = (lattice_b, lattice_w, randvals, inv_temp, nx, ny ÷ Int32(2), true),
                      sync = false, threads = THREADS, shmem_size = 0)
    JACC.parallel_for(range = n, f = update_lattice, args = (lattice_w, lattice_b, randvals, inv_temp, nx, ny ÷ Int32(2), false),
                      sync = false, threads = THREADS, shmem_size = 0)
end

function update_ref(lattice_b, lattice_w, randvals, inv_temp, nx, ny)
    for (lat, op, black) in ((lattice_b, lattice_w, true), (lattice_w, lattice_b, false))
        Threads.@threads for i in Int32(0):nx-Int32(1)
            for j in Int32(0):ny÷Int32(2)-Int32(1)
                update_site!(lat, op, randvals, inv_temp, i, j, nx, ny ÷ Int32(2), black)
            end
        end
    end
end

function usage()
    print("Usage: main.jl [options]\noptions:\n",
          "\t-x|--lattice-n <LATTICE_N>\n\t\tnumber of lattice rows\n\n",
          "\t-y|--lattice_m <LATTICE_M>\n\t\tnumber of lattice columns\n\n",
          "\t-w|--nwarmup <NWARMUP>\n\t\tnumber of warmup iterations\n\n",
          "\t-n|--niters <NITERS>\n\t\tnumber of trial iterations\n\n",
          "\t-a|--alpha <ALPHA>\n\t\tcoefficient of critical temperature\n\n",
          "\t-s|--seed <SEED>\n\t\tseed for random number generation\n\n")
    exit(0)
end

function main(args)
    nx = 5120
    ny = 5120
    alpha = 0.1f0
    nwarmup = 100
    niters = 1000
    seed = UInt64(1234)

    # getopt_long subset; note "--alpha" maps to 'y' in the original's option table
    longopts = Dict("lattice-n" => 'x', "lattice-m" => 'y', "alpha" => 'y', "seed" => 's',
                    "nwarmup" => 'w', "niters" => 'n', "help" => 'h')
    k = 1
    while k <= length(args)
        a = args[k]
        if startswith(a, "--")
            name, val = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], nothing)
            haskey(longopts, name) || exit(1)
            ch = longopts[name]
        elseif startswith(a, "-") && length(a) >= 2
            ch = a[2]
            val = length(a) > 2 ? a[3:end] : nothing
        else
            break
        end
        ch in "xyaswnh" || exit(1)
        ch == 'h' && usage()
        if val === nothing
            k += 1
            k <= length(args) || exit(1)
            val = args[k]
        end
        ch == 'x' && (nx = parse(Int, val))
        ch == 'y' && (ny = parse(Int, val))
        ch == 'a' && (alpha = Float32(parse(Float64, val)))
        ch == 's' && (seed = parse(UInt64, val))
        ch == 'w' && (nwarmup = parse(Int, val))
        ch == 'n' && (niters = parse(Int, val))
        k += 1
    end

    if nx % 2 != 0 || ny % 2 != 0
        println(stderr, "ERROR: Lattice dimensions must be even values.")
        exit(1)
    end

    inv_temp = 1.0f0 / (alpha * TCRIT)
    half = nx * ny ÷ 2

    g = CRand(seed % UInt32)
    randvals_host = Vector{Float32}(undef, half)
    for i in 1:half
        randvals_host[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    randvals = JACC.array(randvals_host)
    lattice_b = JACC.array(Vector{Int8}(undef, half))
    lattice_w = JACC.array(Vector{Int8}(undef, half))
    nx32, ny32 = Int32(nx), Int32(ny)

    JACC.parallel_for(range = half, f = init_spins, args = (lattice_b, randvals), threads = THREADS, shmem_size = 0)
    JACC.parallel_for(range = half, f = init_spins, args = (lattice_w, randvals), threads = THREADS, shmem_size = 0)

    println("Starting warmup...")
    for _ in 1:nwarmup
        update(lattice_b, lattice_w, randvals, inv_temp, nx32, ny32)
    end
    if nwarmup == 0  # JIT warm-up on scratch copies
        update(copy(lattice_b), copy(lattice_w), randvals, inv_temp, nx32, ny32)
    end

    println("Starting trial iterations...")
    t = elapsed_ns() do
        for _ in 1:niters
            update(lattice_b, lattice_w, randvals, inv_temp, nx32, ny32)
        end
    end
    duration = Float64(t ÷ 1000)
    println("REPORT:")
    @printf("\tnGPUs: %d\n", 1)
    @printf("\ttemperature: %f * %f\n", alpha, TCRIT)
    @printf("\tseed: %d\n", seed)
    @printf("\twarmup iterations: %d\n", nwarmup)
    @printf("\ttrial iterations: %d\n", niters)
    @printf("\tlattice dimensions: %d x %d\n", nx, ny)
    @printf("\telapsed time: %f sec\n", duration * 1e-6)
    @printf("\tupdates per ns: %f\n", Float64(nx * ny) * niters / duration * 1e-3)

    lattice_b_h = Array(lattice_b)
    lattice_w_h = Array(lattice_w)

    println("Starting verification iterations ...")
    lattice_b_r = [r < 0.5f0 ? Int8(-1) : Int8(1) for r in randvals_host]
    lattice_w_r = copy(lattice_b_r)
    for _ in 1:nwarmup+niters
        update_ref(lattice_b_r, lattice_w_r, randvals_host, inv_temp, nx32, ny32)
    end

    ok = lattice_b_h == lattice_b_r && lattice_w_h == lattice_w_r
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
