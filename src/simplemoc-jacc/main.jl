# simplemoc: SimpleMOC-kernel, attenuation of neutron fluxes across track segments (method of characteristics).
# Ported from simplemoc-cuda. Usage: julia --project=../jacc-common main.jl [-t <threads>] [-s <segments>] [-e <energy groups>] [-n <kernel runs>]
# The default build has VERIFY off, so the original (and this port) prints no verdict.
# As in the original, all work items share one scratch vector set (v_acc) and the
# state flux, and update fine_flux without atomics (racy, unverified).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RAND_MAX = Float32(HeCBenchJACC.RAND_MAX)

# glibc rand_r() (local helper; not in HeCBenchJACC)
function rand_r(seed::Ref{UInt32})
    next = seed[]
    next = next * UInt32(1103515245) + UInt32(12345)
    result = (next ÷ UInt32(65536)) % UInt32(2048)
    next = next * UInt32(1103515245) + UInt32(12345)
    result <<= 10
    result ⊻= (next ÷ UInt32(65536)) % UInt32(1024)
    next = next * UInt32(1103515245) + UInt32(12345)
    result <<= 10
    result ⊻= (next ÷ UInt32(65536)) % UInt32(1024)
    seed[] = next
    return Int32(result)
end

mutable struct Input
    source_2D_regions::Int32
    source_3D_regions::Int32
    coarse_axial_intervals::Int32
    fine_axial_intervals::Int32
    decomp_assemblies_ax::Int32
    segments::Int64
    egroups::Int32
    nthreads::Int32
    repeat::Int32
    nbytes::Int64
end
set_default_input() = Input(5000, 0, 27, 5, 20, 50000000, 128, 1, 1, 0)

# ---- io.cu ------------------------------------------------------------------
border_print() = print("================================================================================\n")
function center_print(s, width)
    for i in 0:((width - length(s)) ÷ 2)
        print(" ")
    end
    print(s, "\n")
end
function logo(version)
    border_print()
    print(raw"   __           __        ___        __   __           ___  __        ___     ", "\n",
          raw"  /__` |  |\/| |__) |    |__   |\/| /  \ /  ` __ |__/ |__  |__) |\ | |__  |   ", "\n",
          raw"  .__/ |  |  | |    |___ |___  |  | \__/ \__,    |  \ |___ |  \ | \| |___ |___", "\n")
    print("\n")
    border_print()
    print("\n")
    center_print("Developed at", 79)
    center_print("The Massachusetts Institute of Technology", 79)
    center_print("and", 79)
    center_print("Argonne National Laboratory", 79)
    print("\n")
    center_print("Version: $version", 79)
    print("\n")
    border_print()
end
function fancy_int(a)
    a = a % Int32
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
function print_input_summary(I)
    center_print("INPUT SUMMARY", 79)
    border_print()
    @printf("%-25s%d\n", "Kernel execution times:", I.repeat)
    @printf("%-25s%d\n", "Energy Groups:", I.egroups)
    @printf("%-25s%d\n", "2D Source Regions:", I.source_2D_regions)
    @printf("%-25s%d\n", "Coarse Axial Intervals:", I.coarse_axial_intervals)
    @printf("%-25s%d\n", "Fine Axial Intervals:", I.fine_axial_intervals)
    @printf("%-25s%d\n", "Axial Decomposition:", I.decomp_assemblies_ax)
    @printf("%-25s%d\n", "3D Source Regions:", I.source_3D_regions)
    @printf("%-25s", "Segments:"); fancy_int(I.segments)
    @printf("%-25s%.2f\n", "Memory Estimate (MB):", I.nbytes / 1024.0 / 1024.0)
    border_print()
end
function print_CLI_error()
    print("Usage: ./SimpleMOC <options>\n")
    print("Options include:\n")
    print("  -t <threads>        Number of OpenMP threads to run\n")
    print("  -s <segments>       Number of segments to process\n")
    print("  -e <energy groups>  Number of energy groups\n")
    print("  -n <kernel runs>    Number of kernel execution on a device (GPU)\n")
    exit(1)
end
atoi(s) = (m = match(r"^\s*[+-]?\d+", s); m === nothing ? Int32(0) : parse(Int32, m.match))
function read_CLI(args, I)
    I.nthreads = 1
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("-t", "-s", "-e", "-n")
            i += 1
            i <= length(args) || print_CLI_error()
            v = atoi(args[i])
            arg == "-t" ? (I.nthreads = v) : arg == "-s" ? (I.segments = v) :
                arg == "-e" ? (I.egroups = v) : (I.repeat = v)
        else
            print_CLI_error()
        end
        i += 1
    end
    I.nthreads < 1 && print_CLI_error()
end

# ---- init.cu: sources as flat arrays (copy_sources layout) ------------------
function initialize_sources(I)
    n3, nf, ng = Int(I.source_3D_regions), Int(I.fine_axial_intervals), Int(I.egroups)
    I.nbytes = n3 * 24 + 2 * n3 * nf * ng * 4 + n3 * ng * 4  # sizeof(Source) = 3 pointers
    g = CRand(2)  # srand(seed)
    fine_source = Vector{Float32}(undef, n3 * nf * ng)
    fine_flux = Vector{Float32}(undef, n3 * nf * ng)
    sigT = Vector{Float32}(undef, n3 * ng)
    # Initialize fine source and flux to random numbers
    for i in 0:(n3 - 1), j in 0:(nf - 1), k in 0:(ng - 1)
        o = i * nf * ng + j * ng + k + 1
        fine_source[o] = Float32(crand(g)) / RAND_MAX
        fine_flux[o] = Float32(crand(g)) / RAND_MAX
    end
    # Initialize SigT Values
    for i in 0:(n3 - 1), j in 0:(ng - 1)
        sigT[i * ng + j + 1] = Float32(crand(g)) / RAND_MAX
    end
    return fine_flux, fine_source, sigT
end

# ---- kernel -----------------------------------------------------------------
@inline function att_kernel(gid, QSR_id_acc, FAI_id_acc, fine_flux_acc, fine_source_acc, sigT_acc,
                            state_flux_acc, v_acc, fine_axial_intervals::Int32, egroups::Int32)
    dz = 0.1f0
    zin = 0.3f0
    weight = 0.5f0
    mu = 0.9f0
    mu2 = 0.3f0
    ds = 0.7f0

    @inbounds QSR_id = QSR_id_acc[gid]
    @inbounds FAI_id = FAI_id_acc[gid]

    # load fine source region flux vector
    offset = QSR_id * fine_axial_intervals * egroups
    FSR_flux = offset + FAI_id * egroups + Int32(1)  # 1-based start in fine_flux_acc

    # 1-based starts of the 14 vectors in v_acc
    q0 = Int32(1); q1 = q0 + egroups; q2 = q1 + egroups; sigT = q2 + egroups
    tau = sigT + egroups; sigT2 = tau + egroups; expVal = sigT2 + egroups; reuse = expVal + egroups
    flux_integral = reuse + egroups; tally = flux_integral + egroups
    t1 = tally + egroups; t2 = t1 + egroups; t3 = t2 + egroups; t4 = t3 + egroups

    f = offset + FAI_id * egroups + Int32(1)  # f2
    if FAI_id == 0
        @inbounds for g in Int32(0):(egroups - Int32(1))
            # load neighboring sources
            y2 = fine_source_acc[f + g]
            y3 = fine_source_acc[f + egroups + g]
            # do linear "fitting"
            c0 = y2
            c1 = (y3 - y2) / dz
            # calculate q0, q1, q2
            v_acc[q0 + g] = c0 + c1 * zin
            v_acc[q1 + g] = c1
            v_acc[q2 + g] = 0.0f0
        end
    elseif FAI_id == fine_axial_intervals - Int32(1)
        @inbounds for g in Int32(0):(egroups - Int32(1))
            y1 = fine_source_acc[f - egroups + g]
            y2 = fine_source_acc[f + g]
            c0 = y2
            c1 = (y2 - y1) / dz
            v_acc[q0 + g] = c0 + c1 * zin
            v_acc[q1 + g] = c1
            v_acc[q2 + g] = 0.0f0
        end
    else
        @inbounds for g in Int32(0):(egroups - Int32(1))
            y1 = fine_source_acc[f - egroups + g]
            y2 = fine_source_acc[f + g]
            y3 = fine_source_acc[f + egroups + g]
            # do quadratic "fitting"
            c0 = y2
            c1 = (y1 - y3) / (2.0f0 * dz)
            c2 = (y1 - 2.0f0 * y2 + y3) / (2.0f0 * dz * dz)
            v_acc[q0 + g] = c0 + c1 * zin + c2 * zin * zin
            v_acc[q1 + g] = c1 + 2.0f0 * c2 * zin
            v_acc[q2 + g] = c2
        end
    end

    # cycle over energy groups
    offset = QSR_id * egroups + Int32(1)
    @inbounds for g in Int32(0):(egroups - Int32(1))
        q0g, q1g, q2g = v_acc[q0 + g], v_acc[q1 + g], v_acc[q2 + g]
        # load total cross section
        sT = sigT_acc[offset + g]
        # calculate common values for efficiency
        ta = sT * ds
        sT2 = sT * sT
        eV = 1.0f0 - exp(-ta)
        re = ta * (ta - 2.0f0) + 2.0f0 * eV / (sT * sT2)
        sf = state_flux_acc[g + 1]
        # add contribution to new source flux
        fi = (q0g * ta + (sT * sf - q0g) * eV) / sT2 + q1g * mu * re + q2g * mu2 *
             (ta * (ta * (ta - 3.0f0) + 6.0f0) - 6.0f0 * eV) / (3.0f0 * sT2 * sT2)
        tl = weight * fi
        fine_flux_acc[FSR_flux + g] += tl
        a1 = q0g * eV / sT
        a2 = q1g * mu * (ta - eV) / sT2
        a3 = q2g * mu2 * re
        a4 = sf * (1.0f0 - eV)
        v_acc[sigT + g] = sT; v_acc[tau + g] = ta; v_acc[sigT2 + g] = sT2; v_acc[expVal + g] = eV
        v_acc[reuse + g] = re; v_acc[flux_integral + g] = fi; v_acc[tally + g] = tl
        v_acc[t1 + g] = a1; v_acc[t2 + g] = a2; v_acc[t3 + g] = a3; v_acc[t4 + g] = a4
        state_flux_acc[g + 1] = a1 + a2 + a3 + a4
    end
    return nothing
end

launch_att(segments, d_QSR_id, d_FAI_id, d_fine_flux, d_fine_source, d_sigT, d_state_flux, d_simd_vecs,
           fine_axial_intervals, egroups) =
    JACC.parallel_for(range = segments, f = att_kernel,
        args = (d_QSR_id, d_FAI_id, d_fine_flux, d_fine_source, d_sigT, d_state_flux, d_simd_vecs,
                fine_axial_intervals, egroups),
        threads = 128, shmem_size = 0, sync = false)

function main(args)
    seed = Ref(UInt32(2))
    I = set_default_input()
    read_CLI(args, I)

    # Calculate Number of 3D Source Regions
    I.source_3D_regions = ceil(Int32, Float64(I.source_2D_regions) * I.coarse_axial_intervals / I.decomp_assemblies_ax)

    logo(4)  # Based on the 4th version

    # Build Source data (already in the device layout of copy_sources)
    fine_flux, fine_source, sigT = initialize_sources(I)

    print_input_summary(I)

    center_print("SIMULATION", 79)
    border_print()
    print("Attentuating fluxes across segments...\n")

    state_flux_device = Vector{Float32}(undef, I.egroups)
    QSR_id_arr = Vector{Int32}(undef, I.segments)
    FAI_id_arr = Vector{Int32}(undef, I.segments)

    # initialize the state flux
    for i in 1:I.egroups
        state_flux_device[i] = Float32(rand_r(seed)) / RAND_MAX
    end
    for i in 1:I.segments
        # Pick Random QSR
        QSR_id_arr[i] = rand_r(seed) % I.source_3D_regions
        # Pick Random Fine Axial Interval
        FAI_id_arr[i] = rand_r(seed) % I.fine_axial_intervals
    end

    fine_axial_intervals = I.fine_axial_intervals
    egroups = I.egroups
    segments = Int(I.segments)

    # JIT warm-up with one segment on scratch copies (the kernel updates its data in place)
    launch_att(1, JACC.array(QSR_id_arr[1:1]), JACC.array(FAI_id_arr[1:1]), JACC.array(fine_flux),
               JACC.array(fine_source), JACC.array(sigT), JACC.array(state_flux_device),
               JACC.zeros(Float32, egroups * 14), fine_axial_intervals, egroups)
    JACC.synchronize()

    start = time_ns()

    d_QSR_id = JACC.array(QSR_id_arr)
    d_FAI_id = JACC.array(FAI_id_arr)
    d_fine_flux = JACC.array(fine_flux)
    d_fine_source = JACC.array(fine_source)
    d_sigT = JACC.array(sigT)
    d_state_flux = JACC.array(state_flux_device)
    d_simd_vecs = JACC.zeros(Float32, egroups * 14)

    ktime = elapsed_ns() do
        for n in 1:I.repeat
            launch_att(segments, d_QSR_id, d_FAI_id, d_fine_flux, d_fine_source, d_sigT, d_state_flux,
                       d_simd_vecs, fine_axial_intervals, egroups)
        end
    end

    copyto!(state_flux_device, d_state_flux)
    copyto!(fine_flux, d_fine_flux)
    stop = time_ns()
    print("Simulation Complete.\n")

    border_print()
    center_print("RESULTS SUMMARY", 79)
    border_print()
    @printf("%-25s%.3f seconds\n", "Total kernel time:", ktime * 1e-9)
    @printf("%-25s%.3f seconds\n", "Device offload time:", (stop - start) * 1e-9)
    tpi = Float64(ktime) / I.repeat / Float64(I.segments) / Float64(I.egroups)
    @printf("%-25s%.3f ns\n", "Time per Intersection:", tpi)
    border_print()
end

main(ARGS)
