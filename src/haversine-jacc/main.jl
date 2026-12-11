# haversine: great-circle distances of 2^21 cities to each of 6 reference cities.
# Ported from haversine-cuda. Usage: julia --project=../jacc-common main.jl <file> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# DEGREE_TO_RADIAN is the macro `M_PI / 180.0`: `v * DEGREE_TO_RADIAN` is (v * pi) / 180
const EARTH_RADIUS_KM = 6371.0

# -use_fast_math does not change double-precision math; nvcc contracts the a + b * c
@inline function compute_haversine_distance(i, p, distance)
    @inbounds q = p[i]
    ay = q[1] * pi / 180.0  # a_lat
    ax = q[2] * pi / 180.0  # a_lon
    by = q[3] * pi / 180.0  # b_lat
    bx = q[4] * pi / 180.0  # b_lon

    # haversine formula
    x = (bx - ax) / 2.0
    y = (by - ay) / 2.0
    sinysqrd = sin(y) * sin(y)
    sinxsqrd = sin(x) * sin(x)
    scale = cos(ay) * cos(by)
    @inbounds distance[i] = 2.0 * EARTH_RADIUS_KM * asin(sqrt(muladd(sinxsqrd, scale, sinysqrd)))
    return nothing
end

# C's asin returns NaN out of domain where Julia's throws (rounding can push the argument past 1)
c_asin(v) = abs(v) > 1.0 ? NaN : asin(v)

function distance_device(loc, dist, n, iteration)
    d_loc = JACC.array(loc)
    d_dist = JACC.array(Float64, n)

    JACC.parallel_for(range = n, f = compute_haversine_distance, args = (d_loc, d_dist),
                      sync = true, threads = 256, shmem_size = 0)  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:iteration
            JACC.parallel_for(range = n, f = compute_haversine_distance, args = (d_loc, d_dist),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time %f (s)\n", (Float32(time) * 1.0f-9) / Float32(iteration))

    copyto!(dist, 1, d_dist, 1, n)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <file> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    filename = args[1]
    repeat = parse(Int, args[2])

    @printf("Reading city locations from file %s...\n", filename)
    isfile(filename) || (println(stderr, "Error opening the file: No such file or directory"); exit(255))

    num_cities = 2097152  # 2 ** 21
    num_ref_cities = 6  # bombay, melbourne, waltham, moscow, glasgow, morocco
    index_map = (436483, 1952407, 627919, 377884, 442703, 1863423)
    N = num_cities * num_ref_cities

    lat = zeros(Float64, num_cities)
    lon = zeros(Float64, num_cities)
    city = 0
    for line in eachline(filename)
        f = split(line)
        length(f) < 2 && continue
        city += 1
        lat[city] = parse(Float64, f[1])
        lon[city] = parse(Float64, f[2])
        city == num_cities && break
    end

    # input[j] = (x, y, z, w): city lat/lon, reference city lat/lon;
    # duplicated for "num_ref_cities", each reference city compared with 'num_cities' cities
    input = Vector{NTuple{4, Float64}}(undef, N)
    for c in 0:num_ref_cities-1
        index = index_map[c+1]  # index_map is 1-based
        for j in 1:num_cities
            input[c*num_cities+j] = (lat[j], lon[j], lat[index], lon[index])
        end
    end

    # run on the host for verification
    expected_output = Vector{Float64}(undef, N)
    for i in 1:N
        a_lat, a_lon, b_lat, b_lon = input[i]
        ax = a_lon * pi / 180.0
        ay = a_lat * pi / 180.0
        bx = b_lon * pi / 180.0
        by = b_lat * pi / 180.0

        # haversine formula
        x = (bx - ax) / 2.0
        y = (by - ay) / 2.0
        sinysqrd = sin(y) * sin(y)
        sinxsqrd = sin(x) * sin(x)
        scale = cos(ay) * cos(by)
        expected_output[i] = 2.0 * EARTH_RADIUS_KM * c_asin(sqrt(sinysqrd + sinxsqrd * scale))
    end

    output = Vector{Float64}(undef, N)
    distance_device(input, output, N, repeat)

    # verify
    error_rate = 0.0
    for i in 1:N
        if abs(output[i] - expected_output[i]) > error_rate
            error_rate = abs(output[i] - expected_output[i])
        end
    end
    @printf("The maximum error in distance is %f\n", error_rate)
end

main(ARGS)
