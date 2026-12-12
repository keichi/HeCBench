# coordinates: lon/lat to Cartesian transform (cuSpatial's to_cartesian_functor).
# Ported from coordinates-cuda, where thrust::transform applies the functor;
# here it is a plain JACC.parallel_for. Usage: main.jl <number of coordinates> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct Vec2{T}
    x::T
    y::T
end

const DEGREE_TO_RADIAN = pi / 180.0
const EARTH_CIRCUMFERENCE_KM_PER_DEGREE = 40000.0 / 360.0

# C's T * double constant promotes to double; the result converts back to T on return.
@inline lon_to_x(lon::T, lat::T) where {T} =
    T(lon * EARTH_CIRCUMFERENCE_KM_PER_DEGREE * cos(lat * DEGREE_TO_RADIAN))
@inline lat_to_y(lat::T) where {T} = T(lat * EARTH_CIRCUMFERENCE_KM_PER_DEGREE)
@inline midpoint(a::T, b::T) where {T} = (a + b) / T(2)

@inline to_cartesian(origin::Vec2{T}, loc::Vec2{T}) where {T} =
    Vec2{T}(lon_to_x(origin.x - loc.x, midpoint(loc.y, origin.y)), lat_to_y(origin.y - loc.y))

@inline function transform_kernel(i, output, input, origin)
    @inbounds output[i] = to_cartesian(origin, input[i])
    return nothing
end

close_enough(a, b) = abs(a.x - b.x) < 1e-3 && abs(a.y - b.y) < 1e-3

function coordinates_transform(::Type{T}, g, num_coords, repeat) where {T}
    origin = Vec2{T}(T(90), T(45))

    h_input = Vector{Vec2{T}}(undef, num_coords)
    for i in 1:num_coords
        x = T(crand(g) % 360 - 180)
        y = T(crand(g) % 180 - 90)
        h_input[i] = Vec2{T}(x, y)
    end
    h_ref_output = similar(h_input)

    d_input = JACC.array(h_input)
    d_output = JACC.array(Vec2{T}, num_coords)

    JACC.parallel_for(range = num_coords, f = transform_kernel, args = (d_output, d_input, origin),
                      sync = true, shmem_size = 0)  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = num_coords, f = transform_kernel,
                              args = (d_output, d_input, origin), sync = false, shmem_size = 0)
        end
    end
    @printf("Average execution time of device transform: %f (us)\n", (t * 1.0f-3) / repeat)

    h_output = Array(d_output)

    t0 = time_ns()
    for _ in 1:10
        map!(loc -> to_cartesian(origin, loc), h_ref_output, h_input)
    end
    t = time_ns() - t0
    @printf("Average execution time of host transform: %f (us)\n", (t * 1.0f-3) / 10)

    ok = all(i -> close_enough(h_output[i], h_ref_output[i]), 1:num_coords)
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of coordinates> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_coords = parse(Int, args[1])
    repeat = parse(Int, args[2])

    g = CRand(123)

    @printf("\nDouble-precision coordinates transform\n")
    coordinates_transform(Float64, g, num_coords, repeat)

    @printf("\nSingle-precision coordinates transform\n")
    coordinates_transform(Float32, g, num_coords, repeat)
end

main(ARGS)
