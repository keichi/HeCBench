# ne: normal estimation of an organized point cloud.
# Ported from ne-cuda (float3 is 12 bytes there, 16-byte aligned in -omp; rsqrtf in -cuda).
# Usage: julia --project=../jacc-common main.jl <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct F3
    x::Float32
    y::Float32
    z::Float32
end

const F4 = NTuple{4, VecElement{Float32}}  # 16-byte aligned like CUDA's float4
@inline f4(x, y, z, w) = (VecElement(x), VecElement(y), VecElement(z), VecElement(w))

@inline Base.:*(a::F3, b::Float32) = F3(a.x * b, a.y * b, a.z * b)
@inline Base.:-(a::F3, b::F3) = F3(a.x - b.x, a.y - b.y, a.z - b.z)
@inline dot(a::F3, b::F3) = a.x * b.x + a.y * b.y + a.z * b.z
@inline normalize(v::F3) = v * @fastmath(1.0f0 / sqrt(dot(v, v)))  # rsqrtf
@inline cross(a::F3, b::F3) = F3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)

# idx is 0-based as in the original
@inline function normal_estimate(points, idx::Int32, width::Int32, height::Int32)
    @inbounds begin
        query_pt = points[idx + 1]
        isnan(query_pt.z) && return f4(0.0f0, 0.0f0, 0.0f0, 0.0f0)

        yIdx, xIdx = Core.Intrinsics.sdiv_int(idx, width), Core.Intrinsics.srem_int(idx, width)

        # are we at a border? are our neighbor valid points?  (`xIdx > 1` as in the original)
        west_valid  = (xIdx > 1)          && !isnan(points[idx].z)             && abs(points[idx].z - query_pt.z) < 200.0f0
        east_valid  = (xIdx < width - 1)  && !isnan(points[idx + 2].z)         && abs(points[idx + 2].z - query_pt.z) < 200.0f0
        north_valid = (yIdx > 1)          && !isnan(points[idx + 1 - width].z) && abs(points[idx + 1 - width].z - query_pt.z) < 200.0f0
        south_valid = (yIdx < height - 1) && !isnan(points[idx + 1 + width].z) && abs(points[idx + 1 + width].z - query_pt.z) < 200.0f0

        (!west_valid & !east_valid) && return f4(0.0f0, 0.0f0, 0.0f0, 1.0f0)
        horiz = west_valid & east_valid ? points[idx + 2] - points[idx] :
                west_valid ? points[idx + 1] - points[idx] : points[idx + 2] - points[idx + 1]

        (!south_valid & !north_valid) && return f4(0.0f0, 0.0f0, 0.0f0, 1.0f0)
        vert = south_valid & north_valid ? points[idx + 1 - width] - points[idx + 1 + width] :
               south_valid ? points[idx + 1] - points[idx + 1 + width] : points[idx + 1 - width] - points[idx + 1]

        normal = cross(horiz, vert)
        # the original assigns length(normal) first, then overwrites it with this flag
        curvature = Float32(abs(horiz.z) > 0.04f0 || abs(vert.z) > 0.04f0 ||
                            !west_valid || !east_valid || !north_valid || !south_valid)

        mc = normalize(normal)
        if dot(query_pt, mc) > 0.0f0
            mc = mc * -1.0f0
        end
        return f4(mc.x, mc.y, mc.z, curvature)
    end
end

@inline function ne_kernel(i, points, normal_points, width, height)
    @inbounds normal_points[i] = normal_estimate(points, (i - 1) % Int32, width, height)
    return nothing
end

launch_ne(d_points, d_normal, width, height, numPts) =
    JACC.parallel_for(range = Int(numPts), f = ne_kernel, args = (d_points, d_normal, width, height),
                      sync = false, shmem_size = 0)

function main(args)
    if length(args) != 3
        @printf("Usage: main.jl <width> <height> <repeat>\n")
        exit(1)
    end
    width, height, repeat = parse.(Int32, args)
    numPts = width * height

    g = CRand(123)
    points = Vector{F3}(undef, numPts)
    for i in 1:numPts
        x = Float32(crand(g) % width)
        y = Float32(crand(g) % height)
        z = Float32(crand(g) % Int32(256))
        points[i] = F3(x, y, z)
    end

    d_points = JACC.array(points)
    d_normal = reinterpret(F4, JACC.zeros(Float32, 4 * Int(numPts)))  # cudaMalloc leaves it undefined

    launch_ne(d_points, d_normal, width, height, numPts)  # JIT warm-up

    t = elapsed_ns() do
        for _ in 1:repeat
            launch_ne(d_points, d_normal, width, height, numPts)
        end
    end
    @printf("Average kernel execution time: %f (s)\n", Float32(t * 1.0f-9) / repeat)

    normal_points = Array(d_normal)
    sx = sy = sz = sw = 0.0f0
    for p in normal_points
        sx += p[1].value
        sy += p[2].value
        sz += p[3].value
        sw += p[4].value
    end
    @printf("Checksum: x=%f y=%f z=%f w=%f\n", sx, sy, sz, sw)
end

main(ARGS)
