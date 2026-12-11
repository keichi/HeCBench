# XSBench: macroscopic cross-section lookups (event-based), one lookup per work
# item, checked against the same lookups on the host.
# Ported from xsbench-cuda. Usage: julia --project=../jacc-common main.jl -s large -m event -r 10 [options]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UNIONIZED = 0
const NUCLIDE = 1
const HASH = 2
const HISTORY_BASED = 1
const EVENT_BASED = 2
const NONE = 0
const READ = 1
const WRITE = 2
const STARTING_SEED = UInt64(1070)

struct NuclideGridPoint
    energy::Float64
    total_xs::Float64
    elastic_xs::Float64
    absorbtion_xs::Float64
    fission_xs::Float64
    nu_fission_xs::Float64
end

mutable struct Inputs
    nthreads::Int
    n_isotopes::Int
    n_gridpoints::Int
    lookups::Int32
    HM::String
    grid_type::Int
    hash_bins::Int32
    particles::Int32
    simulation_method::Int
    binary_mode::Int
    kernel_id::Int32
    kernel_repeat::Int32
end

# ---------------------------------------------------------------- io
border_print() = print("================================================================================\n")
function center_print(s, width)
    for i in 0:((width - length(s)) ÷ 2)
        print(" ")
    end
    print(s, "\n")
end
function fancy_int(a::Int)
    if a < 1000
        @printf("%d\n", a)
    elseif a < 1000000
        @printf("%d,%03d\n", a ÷ 1000, a % 1000)
    elseif a < 1000000000
        @printf("%d,%03d,%03d\n", a ÷ 1000000, (a % 1000000) ÷ 1000, a % 1000)
    else
        @printf("%d,%03d,%03d,%03d\n", a ÷ 1000000000, (a % 1000000000) ÷ 1000000, (a % 1000000) ÷ 1000, a % 1000)
    end
end

function print_CLI_error()
    print("Usage: ./XSBench <options>\n")
    print("Options include:\n")
    print("  -m <simulation method>   Simulation method (history, event)\n")
    print("  -s <size>                Size of H-M Benchmark to run (small, large, XL, XXL)\n")
    print("  -g <gridpoints>          Number of gridpoints per nuclide (overrides -s defaults)\n")
    print("  -G <grid type>           Grid search type (unionized, nuclide, hash). Defaults to unionized.\n")
    print("  -p <particles>           Number of particle histories\n")
    print("  -l <lookups>             History Based: Number of Cross-section (XS) lookups per particle. Event Based: Total number of XS lookups.\n")
    print("  -h <hash bins>           Number of hash bins (only relevant when used with \"-G hash\")\n")
    print("  -b <binary mode>         Read or write all data structures to file. If reading, this will skip initialization phase. (read, write)\n")
    print("  -k <kernel ID>           Specifies which kernel to run. 0 is baseline, 1, 2, etc are optimized variants. (0 is default.)\n")
    print("  -r <kernel count>        Specifies the kernel execution count. (1 is default.)\n")
    print("Default is equivalent to: -m history -s large -l 34 -p 500000 -G unionized\n")
    print("See readme for full description of default run values\n")
    exit(4)
end

atol_(s) = something(tryparse(Int, match(r"^\s*[+-]?\d*", s).match), 0)
atoi(s) = atol_(s) % Int32

function read_CLI(args)
    input = Inputs(1, 355, 11303, Int32(34), "large", UNIONIZED, Int32(10000), Int32(500000),
                   HISTORY_BASED, NONE, Int32(0), Int32(1))
    user_g = false
    default_lookups = true
    default_particles = true
    i = 1
    argc = length(args)
    nextarg() = (i += 1; i <= argc ? args[i] : print_CLI_error())
    while i <= argc
        arg = args[i]
        if arg == "-g"
            user_g = true
            input.n_gridpoints = atol_(nextarg())
        elseif arg == "-m"
            sim_type = nextarg()
            if sim_type == "history"
                input.simulation_method = HISTORY_BASED
            elseif sim_type == "event"
                input.simulation_method = EVENT_BASED
                if default_lookups && default_particles
                    input.lookups = input.lookups * input.particles
                    input.particles = Int32(0)
                end
            else
                print_CLI_error()
            end
        elseif arg == "-l"
            input.lookups = atoi(nextarg()); default_lookups = false
        elseif arg == "-h"
            input.hash_bins = atoi(nextarg())
        elseif arg == "-p"
            input.particles = atoi(nextarg()); default_particles = false
        elseif arg == "-s"
            input.HM = nextarg()
        elseif arg == "-G"
            g = nextarg()
            if g == "unionized"
                input.grid_type = UNIONIZED
            elseif g == "nuclide"
                input.grid_type = NUCLIDE
            elseif g == "hash"
                input.grid_type = HASH
            else
                print_CLI_error()
            end
        elseif arg == "-b"
            b = nextarg()
            if b == "read"
                input.binary_mode = READ
            elseif b == "write"
                input.binary_mode = WRITE
            else
                print_CLI_error()
            end
        elseif arg == "-k"
            input.kernel_id = atoi(nextarg())
        elseif arg == "-r"
            input.kernel_repeat = atoi(nextarg())
        else
            print_CLI_error()
        end
        i += 1
    end
    (input.nthreads < 1 || input.n_isotopes < 1 || input.n_gridpoints < 1 || input.lookups < 1 ||
     input.hash_bins < 1) && print_CLI_error()
    hm = lowercase(input.HM)
    hm in ("small", "large", "xl", "xxl") || print_CLI_error()
    if hm == "small"
        input.n_isotopes = 68
    elseif hm == "xl" && !user_g
        input.n_gridpoints = 238847
    elseif hm == "xxl" && !user_g
        input.n_gridpoints = unsafe_trunc(Int, 238847 * 2.1)
    end
    return input
end

function estimate_mem_usage(in)
    single_nuclide_grid = in.n_gridpoints * sizeof(NuclideGridPoint)
    all_nuclide_grids = in.n_isotopes * single_nuclide_grid
    size_UEG = in.n_isotopes * in.n_gridpoints * 8 + in.n_isotopes * in.n_gridpoints * in.n_isotopes * 4
    size_hash_grid = in.hash_bins * in.n_isotopes * 4
    memtotal = in.grid_type == UNIONIZED ? all_nuclide_grids + size_UEG :
               in.grid_type == NUCLIDE ? all_nuclide_grids : all_nuclide_grids + size_hash_grid
    return unsafe_trunc(Int, ceil(memtotal / (1024.0 * 1024.0))) % Int32
end

function print_inputs(in)
    mem_tot = estimate_mem_usage(in)
    center_print("INPUT SUMMARY", 79)
    border_print()
    print(in.simulation_method == EVENT_BASED ? "Simulation Method:            Event Based\n" :
                                                "Simulation Method:            History Based\n")
    if in.grid_type == NUCLIDE
        print("Grid Type:                    Nuclide Grid\n")
    elseif in.grid_type == UNIONIZED
        print("Grid Type:                    Unionized Grid\n")
    else
        print("Grid Type:                    Hash\n")
    end
    @printf("Materials:                    %d\n", 12)
    @printf("H-M Benchmark Size:           %s\n", in.HM)
    @printf("Total Nuclides:               %d\n", in.n_isotopes)
    print("Gridpoints (per Nuclide):     "); fancy_int(in.n_gridpoints)
    if in.grid_type == HASH
        print("Hash Bins:                    "); fancy_int(Int(in.hash_bins))
    end
    if in.grid_type == UNIONIZED
        print("Unionized Energy Gridpoints:  "); fancy_int(in.n_isotopes * in.n_gridpoints)
    end
    if in.simulation_method == HISTORY_BASED
        print("Particle Histories:           "); fancy_int(Int(in.particles))
        print("XS Lookups per Particle:      "); fancy_int(Int(in.lookups))
    end
    print("Total XS Lookups:             "); fancy_int(Int(in.lookups))
    print("Est. Memory Usage (MB):       "); fancy_int(Int(mem_tot))
    print("Binary File Mode:             ")
    print(in.binary_mode == NONE ? "Off\n" : in.binary_mode == READ ? "Read\n" : "Write\n")
    border_print()
    center_print("INITIALIZATION - DO NOT PROFILE", 79)
    border_print()
end

function print_results(in, runtime, vhash, kernel_time)
    lookups = in.simulation_method == HISTORY_BASED ? in.lookups * in.particles : in.lookups
    lookups_per_sec = unsafe_trunc(Int32, lookups / runtime)
    sim_only_lookups_per_sec = unsafe_trunc(Int32, lookups / kernel_time)
    border_print()
    center_print("RESULTS", 79)
    border_print()
    print("Total Time Statistics (Device Init / JIT Compilation + Simulation Kernel)\n")
    @printf("Runtime:               %.3f seconds\n", runtime)
    print("Lookups:               "); fancy_int(Int(lookups))
    print("Lookups/s:             "); fancy_int(Int(lookups_per_sec))
    print("Simulation Kernel Only Statistics\n")
    @printf("Average kernel execution time: %.3f seconds\n", kernel_time)
    print("Lookups/s:             "); fancy_int(Int(sim_only_lookups_per_sec))
    is_invalid_result = vhash[1] != vhash[2]
    if is_invalid_result
        @printf("Verification checksum: %d != %d (WARNING - INVALID CHECKSUM!)\n", vhash[1], vhash[2])
    else
        @printf("Verification checksum: %d (Valid)\n", vhash[1])
    end
    border_print()
    return Int(is_invalid_result)
end

# ---------------------------------------------------------------- RNG
const LCG_m = 0x8000000000000000  # 2^63
const LCG_a = UInt64(2806196910506780709)
const LCG_c = UInt64(1)

@inline function LCG_random_double(seed::UInt64)
    seed = (LCG_a * seed + LCG_c) % LCG_m
    return Float64(seed) / Float64(LCG_m), seed
end

@inline function fast_forward_LCG(seed::UInt64, n::UInt64)
    a = LCG_a
    c = LCG_c
    n = n % LCG_m
    a_new = UInt64(1)
    c_new = UInt64(0)
    while n > 0
        if (n & 1) != 0
            a_new *= a
            c_new = c_new * a + c
        end
        c *= (a + 1)
        a *= a
        n >>= 1
    end
    return (a_new * seed + c_new) % LCG_m
end

# ---------------------------------------------------------------- search / XS
# binary search on a nuclide's energy grid (A is the whole grid, 0-based limits)
@inline function grid_search_nuclide(quarry::Float64, A, low::Int, high::Int)
    lowerLimit = low
    upperLimit = high
    length = upperLimit - lowerLimit
    while length > 1
        examinationPoint = lowerLimit + (length ÷ 2)
        if @inbounds(A[examinationPoint + 1].energy) > quarry
            upperLimit = examinationPoint
        else
            lowerLimit = examinationPoint
        end
        length = upperLimit - lowerLimit
    end
    return lowerLimit
end

# binary search on the unionized energy grid; returns lower index
@inline function grid_search(n::Int, quarry::Float64, A)
    lowerLimit = 0
    upperLimit = n - 1
    length = upperLimit - lowerLimit
    while length > 1
        examinationPoint = lowerLimit + (length ÷ 2)
        if @inbounds(A[examinationPoint + 1]) > quarry
            upperLimit = examinationPoint
        else
            lowerLimit = examinationPoint
        end
        length = upperLimit - lowerLimit
    end
    return lowerLimit
end

@inline function calculate_micro_xs(p_energy, nuc::Int, n_isotopes::Int, n_gridpoints::Int,
                                    index_data, nuclide_grids, idx::Int, grid_type::Int32, hash_bins::Int32)
    if grid_type == NUCLIDE
        offset = nuc * n_gridpoints
        idx = grid_search_nuclide(p_energy, nuclide_grids, offset, offset + n_gridpoints - 1)
        low_idx = idx == n_gridpoints - 1 ? idx - 1 : idx
    elseif grid_type == UNIONIZED
        @inbounds id = Int(index_data[idx * n_isotopes + nuc + 1])
        low_idx = id == n_gridpoints - 1 ? nuc * n_gridpoints + id - 1 : nuc * n_gridpoints + id
    else
        @inbounds u_low = index_data[idx * n_isotopes + nuc + 1]
        if idx == hash_bins - 1
            u_high = (n_gridpoints - 1) % Int32
        else
            @inbounds u_high = index_data[(idx + 1) * n_isotopes + nuc + 1] + Int32(1)
        end
        @inbounds e_low = nuclide_grids[nuc * n_gridpoints + u_low + 1].energy
        @inbounds e_high = nuclide_grids[nuc * n_gridpoints + u_high + 1].energy
        if p_energy <= e_low
            lower = nuc * n_gridpoints
        elseif p_energy >= e_high
            lower = nuc * n_gridpoints + n_gridpoints - 1
        else
            offset = nuc * n_gridpoints
            lower = grid_search_nuclide(p_energy, nuclide_grids, offset + u_low, offset + u_high)
        end
        low_idx = (lower % n_gridpoints) == n_gridpoints - 1 ? lower - 1 : lower
    end
    high_idx = low_idx + 1
    @inbounds low = nuclide_grids[low_idx + 1]
    @inbounds high = nuclide_grids[high_idx + 1]
    f = (high.energy - p_energy) / (high.energy - low.energy)
    return (high.total_xs - f * (high.total_xs - low.total_xs),
            high.elastic_xs - f * (high.elastic_xs - low.elastic_xs),
            high.absorbtion_xs - f * (high.absorbtion_xs - low.absorbtion_xs),
            high.fission_xs - f * (high.fission_xs - low.fission_xs),
            high.nu_fission_xs - f * (high.nu_fission_xs - low.nu_fission_xs))
end

@inline function calculate_macro_xs(p_energy, mat::Int32, n_isotopes::Int, n_gridpoints::Int, num_nucs,
                                    concs, egrid, index_data, nuclide_grids, mats, grid_type::Int32,
                                    hash_bins::Int32, max_num_nucs::Int32)
    idx = -1
    if grid_type == UNIONIZED
        idx = grid_search(n_isotopes * n_gridpoints, p_energy, egrid)
    elseif grid_type == HASH
        du = 1.0 / hash_bins
        idx = unsafe_trunc(Int, p_energy / du)
    end
    m0 = m1 = m2 = m3 = m4 = 0.0
    @inbounds nn = num_nucs[mat + 1]
    for j in Int32(0):(nn - Int32(1))
        @inbounds p_nuc = Int(mats[mat * max_num_nucs + j + 1])
        @inbounds conc = concs[mat * max_num_nucs + j + 1]
        xs = calculate_micro_xs(p_energy, p_nuc, n_isotopes, n_gridpoints, index_data,
                                nuclide_grids, idx, grid_type, hash_bins)
        m0 += xs[1] * conc
        m1 += xs[2] * conc
        m2 += xs[3] * conc
        m3 += xs[4] * conc
        m4 += xs[5] * conc
    end
    return (m0, m1, m2, m3, m4)
end

const dist = (0.140, 0.052, 0.275, 0.134, 0.154, 0.064, 0.066, 0.055, 0.008, 0.015, 0.025, 0.013)

@inline function pick_mat(seed::UInt64)
    roll, seed = LCG_random_double(seed)
    for i in 0:11
        running = 0.0
        for j in i:-1:1
            running += dist[j + 1]
        end
        roll < running && return Int32(i), seed
    end
    return Int32(0), seed
end

# one lookup (shared by the kernel and the host reference, as in the original)
@inline function lookup(i, num_nucs, concs, mats, nuclide_grid, verification, unionized_energy_array,
                        index_grid, n_isotopes::Int, n_gridpoints::Int, grid_type::Int32,
                        hash_bins::Int32, max_num_nucs::Int32)
    seed = fast_forward_LCG(STARTING_SEED, UInt64(2 * (i - 1)))
    p_energy, seed = LCG_random_double(seed)
    mat, seed = pick_mat(seed)
    m = calculate_macro_xs(p_energy, mat, n_isotopes, n_gridpoints, num_nucs, concs,
                           unionized_energy_array, index_grid, nuclide_grid, mats,
                           grid_type, hash_bins, max_num_nucs)
    mx = -1.0
    max_idx = Int32(0)
    if m[1] > mx; mx = m[1]; max_idx = Int32(0); end
    if m[2] > mx; mx = m[2]; max_idx = Int32(1); end
    if m[3] > mx; mx = m[3]; max_idx = Int32(2); end
    if m[4] > mx; mx = m[4]; max_idx = Int32(3); end
    if m[5] > mx; mx = m[5]; max_idx = Int32(4); end
    @inbounds verification[i] = max_idx + Int32(1)
    return nothing
end

# ---------------------------------------------------------------- init
struct SimulationData
    num_nucs::Vector{Int32}
    concs::Vector{Float64}
    mats::Vector{Int32}
    unionized_energy_array::Vector{Float64}
    index_grid::Vector{Int32}
    nuclide_grid::Vector{NuclideGridPoint}
    max_num_nucs::Int32
end

load_num_nucs(n_isotopes) = Int32[n_isotopes == 68 ? 34 : 321, 5, 4, 4, 27, 21, 21, 21, 21, 21, 9, 9]

function load_mats(num_nucs, n_isotopes)
    max_num_nucs = maximum(num_nucs)
    mats = zeros(Int32, 12 * max_num_nucs)
    mats0_Sml = [58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7,
                 8, 9, 10, 29, 57, 47, 48, 0, 62, 15, 33, 34, 52, 53,
                 54, 55, 56, 18, 23, 41]
    mats0_Lrg = vcat(mats0_Sml, [68 + i for i in 0:(321 - 34 - 1)])
    rest = [
        [63, 64, 65, 66, 67],
        [24, 41, 4, 5],
        [24, 41, 4, 5],
        [19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 27, 28, 29,
         30, 31, 32, 26, 49, 50, 51, 11, 12, 13, 14, 6, 16, 17],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 63, 64, 65, 66, 67],
        [24, 41, 4, 5, 63, 64, 65, 66, 67],
    ]
    m0 = n_isotopes == 68 ? mats0_Sml : mats0_Lrg
    mats[1:num_nucs[1]] .= m0[1:num_nucs[1]]
    for m in 1:11
        mats[max_num_nucs * m .+ (1:num_nucs[m + 1])] .= rest[m]
    end
    return mats, max_num_nucs
end

function load_concs(num_nucs, max_num_nucs)
    seed = STARTING_SEED * STARTING_SEED
    concs = zeros(Float64, 12 * max_num_nucs)
    for i in 0:11, j in 0:(num_nucs[i + 1] - 1)
        concs[i * max_num_nucs + j + 1], seed = LCG_random_double(seed)
    end
    return concs
end

function grid_init_do_not_profile(in)
    nbytes = 0
    seed = UInt64(42)
    print("Intializing nuclide grids...\n")
    NI, NG = in.n_isotopes, in.n_gridpoints
    length_nuclide_grid = NI * NG
    nuclide_grid = Vector{NuclideGridPoint}(undef, length_nuclide_grid)
    nbytes += length_nuclide_grid * sizeof(NuclideGridPoint)
    for i in 1:length_nuclide_grid
        e, seed = LCG_random_double(seed)
        t, seed = LCG_random_double(seed)
        el, seed = LCG_random_double(seed)
        a, seed = LCG_random_double(seed)
        f, seed = LCG_random_double(seed)
        nf, seed = LCG_random_double(seed)
        nuclide_grid[i] = NuclideGridPoint(e, t, el, a, f, nf)
    end
    # qsort by energy per nuclide (energies are distinct, so any sort agrees)
    for i in 0:(NI - 1)
        sort!(view(nuclide_grid, (i * NG + 1):((i + 1) * NG)), by = p -> p.energy)
    end

    unionized_energy_array = Float64[]
    index_grid = Int32[]
    if in.grid_type == UNIONIZED
        print("Intializing unionized grid...\n")
        L = NI * NG
        unionized_energy_array = [p.energy for p in nuclide_grid]
        nbytes += L * 8
        sort!(unionized_energy_array)
        index_grid = Vector{Int32}(undef, L * NI)
        nbytes += L * NI * 4
        idx_low = zeros(Int32, NI)
        energy_high = [nuclide_grid[i * NG + 2].energy for i in 0:(NI - 1)]
        for e in 0:(L - 1)
            unionized_energy = unionized_energy_array[e + 1]
            for i in 0:(NI - 1)
                if unionized_energy < energy_high[i + 1]
                    index_grid[e * NI + i + 1] = idx_low[i + 1]
                elseif idx_low[i + 1] == NG - 2
                    index_grid[e * NI + i + 1] = idx_low[i + 1]
                else
                    idx_low[i + 1] += Int32(1)
                    index_grid[e * NI + i + 1] = idx_low[i + 1]
                    energy_high[i + 1] = nuclide_grid[i * NG + idx_low[i + 1] + 2].energy
                end
            end
        end
    end
    if in.grid_type == HASH
        print("Intializing hash grid...\n")
        index_grid = Vector{Int32}(undef, in.hash_bins * NI)
        nbytes += length(index_grid) * 4
        du = 1.0 / in.hash_bins
        for e in 0:(in.hash_bins - 1)
            energy = e * du
            for i in 0:(NI - 1)
                index_grid[e * NI + i + 1] =
                    grid_search_nuclide(energy, view(nuclide_grid, (i * NG + 1):((i + 1) * NG)), 0, NG - 1)
            end
        end
    end

    print("Intializing material data...\n")
    num_nucs = load_num_nucs(NI)
    mats, max_num_nucs = load_mats(num_nucs, NI)
    concs = load_concs(num_nucs, max_num_nucs)
    @printf("Intialization complete. Allocated %.0f MB of data.\n", nbytes / 1024.0 / 1024.0)

    # the original substitutes 1-element buffers for empty ones
    isempty(unionized_energy_array) && (unionized_energy_array = zeros(Float64, 1))
    isempty(index_grid) && (index_grid = zeros(Int32, 1))
    return SimulationData(num_nucs, concs, mats, unionized_energy_array, index_grid, nuclide_grid, max_num_nucs)
end

# ---------------------------------------------------------------- simulation
largs(in, SD) = (Int(in.n_isotopes), Int(in.n_gridpoints), Int32(in.grid_type), in.hash_bins, SD.max_num_nucs)

function run_event_based_simulation_host(in, SD)
    print("Beginning event based simulation on the host for verification...\n")
    verification_h = Vector{Int32}(undef, in.lookups)
    a = (SD.num_nucs, SD.concs, SD.mats, SD.nuclide_grid, verification_h, SD.unionized_energy_array,
         SD.index_grid, largs(in, SD)...)
    # serial in the CUDA build (no -fopenmp); independent lookups, threaded here
    Threads.@threads for i in 1:in.lookups
        lookup(i, a...)
    end
    s = UInt64(0)
    for v in verification_h
        s += v % UInt64
    end
    return s
end

function run_event_based_simulation(in, SD)
    print("Beginning event based simulation...\n")
    @printf("Allocating an additional %.1f MB of memory for verification arrays...\n",
            in.lookups * 4 / 1024.0 / 1024.0)
    verification_h = Vector{Int32}(undef, in.lookups)
    print("Running on: JACC ($(JACC.backend) backend)\n")
    print("Initializing device buffers and JIT compiling kernel...\n")

    num_nucs_d = JACC.array(SD.num_nucs)
    concs_d = JACC.array(SD.concs)
    mats_d = JACC.array(SD.mats)
    nuclide_grid_d = JACC.array(SD.nuclide_grid)
    verification_d = JACC.array(Int32, Int(in.lookups))
    unionized_energy_array_d = JACC.array(SD.unionized_energy_array)
    index_grid_d = JACC.array(SD.index_grid)
    args = (num_nucs_d, concs_d, mats_d, nuclide_grid_d, verification_d, unionized_energy_array_d,
            index_grid_d, largs(in, SD)...)

    # JIT warm-up (one lookup, untimed); the original times its first (cold)
    # launch as one of the kernel_repeat launches.
    JACC.parallel_for(range = 1, f = lookup, args = args, threads = 256, sync = true, shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:in.kernel_repeat
            JACC.parallel_for(range = Int(in.lookups), f = lookup, args = args, threads = 256,
                              sync = false, shmem_size = 0)
        end
    end
    kernel_time = t * 1e-9 / in.kernel_repeat

    copyto!(verification_h, verification_d)
    for a in (num_nucs_d, concs_d, mats_d, nuclide_grid_d, verification_d, unionized_energy_array_d, index_grid_d)
        finalize(a)
    end
    s = UInt64(0)
    for v in verification_h
        s += v % UInt64
    end
    return s, kernel_time
end

function main(args)
    in = read_CLI(args)
    print_inputs(in)
    if in.binary_mode != NONE
        # the original writes its C structs (with pointers) to XS_data.dat
        println(stderr, "Binary file mode (-b) is not ported.")
        exit(1)
    end
    SD = grid_init_do_not_profile(in)

    print("\n")
    border_print()
    center_print("SIMULATION", 79)
    border_print()

    start = time_ns()
    if in.simulation_method == EVENT_BASED
        if in.kernel_id == 0
            v0, kernel_time = run_event_based_simulation(in, SD)
            v1 = run_event_based_simulation_host(in, SD)
        else
            @printf("Error: No kernel ID %d found!\n", in.kernel_id)
            exit(1)
        end
    else
        print("History-based simulation not implemented in CUDA. Instead,\nuse the event-based method with \"-m event\" argument.\n")
        exit(1)
    end
    print("\n")
    print("Simulation complete.\n")
    runtime = (time_ns() - start) * 1e-9
    exit(print_results(in, runtime, (v0, v1), kernel_time))
end

main(ARGS)
