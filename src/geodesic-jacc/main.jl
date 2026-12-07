# geodesic: geodesic distances (Vincenty) between cities and six reference cities.
# Ported from geodesic-omp (checked against geodesic-cuda).
# Usage: julia --project=../jacc-common main.jl <path to city locations> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GDC_DEG_TO_RAD = Float32(3.141592654 / 180.0)  # Degrees to radians
const GDC_FLATTENING = Float32(1.0 - (6356752.31424518 / 6378137.0))
const GDC_ECCENTRICITY = Float32(6356752.31424518 / 6378137.0)
const GDC_ELLIPSOIDAL = Float32(1.0 / (6356752.31414 / 6378137.0) / (6356752.31414 / 6378137.0) - 1.0)
const GC_SEMI_MINOR = 6356752.31424518f0
const EPS = 0.5f-5

# Shared by the device kernel and the host verification (distance_host is the same code).
@inline function distance(latitude_1::Float32, longitude_1::Float32, latitude_2::Float32, longitude_2::Float32)
    if latitude_1 == latitude_2 && longitude_1 == longitude_2
        return 0.0f0
    end
    rad_longitude_1 = longitude_1 * GDC_DEG_TO_RAD
    rad_latitude_1 = latitude_1 * GDC_DEG_TO_RAD
    rad_longitude_2 = longitude_2 * GDC_DEG_TO_RAD
    rad_latitude_2 = latitude_2 * GDC_DEG_TO_RAD

    TU1 = GDC_ECCENTRICITY * sin(rad_latitude_1) / cos(rad_latitude_1)
    TU2 = GDC_ECCENTRICITY * sin(rad_latitude_2) / cos(rad_latitude_2)

    CU1 = 1.0f0 / sqrt(TU1 * TU1 + 1.0f0)
    SU1 = CU1 * TU1
    CU2 = 1.0f0 / sqrt(TU2 * TU2 + 1.0f0)
    dist = CU1 * CU2
    BAZ = dist * TU2
    FAZ = BAZ * TU1
    X = rad_longitude_2 - rad_longitude_1

    local C2A::Float32, CY::Float32, SY::Float32, CZ::Float32, E::Float32, Y::Float32
    while true
        SX = sin(X)
        CX = cos(X)
        TU1 = CU2 * SX
        TU2 = BAZ - SU1 * CU2 * CX
        SY = sqrt(TU1 * TU1 + TU2 * TU2)
        CY = dist * CX + FAZ
        Y = atan(SY, CY)
        SA = SY > 0.0f0 ? dist * SX / SY : 0.0f0
        C2A = -SA * SA + 1.0f0
        CZ = FAZ + FAZ
        if C2A > 0.0f0
            CZ = -CZ / C2A + CY
        end
        E = CZ * CZ * 2.0f0 - 1.0f0
        C = ((-3.0f0 * C2A + 4.0f0) * GDC_FLATTENING + 4.0f0) * C2A * GDC_FLATTENING / 16.0f0
        D = X
        X = ((E * CY * C + CZ) * SY * C + Y) * SA
        X = (1.0f0 - C) * X * GDC_FLATTENING + rad_longitude_2 - rad_longitude_1
        abs(D - X) > EPS || break
    end

    X = sqrt(GDC_ELLIPSOIDAL * C2A + 1.0f0) + 1.0f0
    X = (X - 2.0f0) / X
    C = 1.0f0 - X
    C = (X * X / 4.0f0 + 1.0f0) / C
    D = (0.375f0 * X * X - 1.0f0) * X
    X = E * CY
    dist = 1.0f0 - E - E
    dist = ((((SY * SY * 4.0f0 - 3.0f0) * dist * CZ * D / 6.0f0 - X) * D / 4.0f0 + CZ) * SY * D + Y) * C * GC_SEMI_MINOR
    return dist
end

@inline function kernel_distance(i, d_A, d_C)
    @inbounds a = d_A[i]
    @inbounds d_C[i] = distance(a[1].value, a[2].value, a[3].value, a[4].value)
    return nothing
end

function distance_device(VA, VC, N, iteration)
    d_VA4 = JACC.array(VA)
    # float4 loads
    d_VA = reinterpret(NTuple{4, VecElement{Float32}}, d_VA4)
    d_VC = JACC.zeros(Float32, N)
    launch(sync) = JACC.parallel_for(range = N, f = kernel_distance, args = (d_VA, d_VC),
                                     threads = 256, shmem_size = 0, sync = sync)
    launch(true)  # JIT warm-up; the output does not depend on the number of launches

    t = elapsed_ns() do
        for _ in 1:iteration
            launch(false)
        end
    end
    @printf("Average kernel execution time %f (us)\n", (t * 1.0f-3) / iteration)
    copyto!(VC, Array(d_VC))
end

function verify(size, output, expected_output)
    error_rate = 0.0f0
    nan_count = 0
    for i in 1:size
        if isnan(output[i]) || isnan(expected_output[i])
            nan_count += 1
            continue
        end
        if abs(output[i] - expected_output[i]) > error_rate
            error_rate = abs(output[i] - expected_output[i])
        end
    end
    @printf("The maximum error in distance for single precision is %f\n", error_rate)
    nan_count > 0 && @printf("Found %d NaN distances\n", nan_count)
end

function main(args)
    if length(args) != 2
        println("Usage main.jl <path to city locations> <repeat>")
        exit(1)
    end
    filename = args[1]
    iteration = parse(Int, args[2])

    @printf("Reading city locations from file %s...\n", filename)
    if !isfile(filename)
        println(stderr, "Error opening the file: No such file or directory")
        exit(-1)
    end

    num_cities = 2097152  # 2 ** 21
    num_ref_cities = 6    # bombay, melbourne, waltham, moscow, glasgow, morocco
    index_map = (436483, 1952407, 627919, 377884, 442703, 1863423)
    N = num_cities * num_ref_cities

    # input[4k+1 .. 4k+4] = (x, y, z, w) of float4 k
    input = zeros(Float32, 4 * N)
    output = Vector{Float32}(undef, N)
    expected_output = Vector{Float32}(undef, N)

    city = 0
    for line in eachline(filename)
        toks = split(line)
        input[4city + 1] = parse(Float32, toks[1])
        input[4city + 2] = parse(Float32, toks[2])
        city += 1
        city == num_cities && break
    end

    # duplicate for "num_ref_cities"
    for c in 1:(num_ref_cities - 1)
        copyto!(input, 4 * c * num_cities + 1, input, 1, 4 * num_cities)
    end
    # each reference city is compared with 'num_cities' cities
    for c in 0:(num_ref_cities - 1)
        index = index_map[c + 1] - 1
        for j in (c * num_cities):((c + 1) * num_cities - 1)
            input[4j + 3] = input[4index + 1]
            input[4j + 4] = input[4index + 2]
        end
    end

    # run on the host for verification
    Threads.@threads for i in 0:(N - 1)
        expected_output[i + 1] = distance(input[4i + 1], input[4i + 2], input[4i + 3], input[4i + 4])
    end

    distance_device(input, output, N, iteration)

    verify(N, output, expected_output)
end

main(ARGS)
