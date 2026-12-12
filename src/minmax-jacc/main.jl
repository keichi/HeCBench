import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# vec_2d<float> as (x, y); operator== compares both fields like the tuple ==.
const Vec2 = NTuple{2, Float32}

# compare<T> on the device: nvcc contracts a.x * a.x + a.y * a.y into fma(x, x, y * y) (SASS)
@inline dnorm(p::Vec2) = fma(p[1], p[1], p[2] * p[2])
# the host reference (gcc, no contraction)
@inline hnorm(p::Vec2) = p[1] * p[1] + p[2] * p[2]

function generate_rects(size::Float32)
    phi = Float32((1 + sqrt(5.0)) * 0.5)
    tlx, tly, brx, bry = 0.0f0, 0.0f0, size, size
    num_points = 0
    rects = Tuple{Int, Vec2, Vec2}[]
    while true
        c = length(rects) % 4
        if c == 0
            brx = tlx - (tlx - brx) / phi
        elseif c == 1
            bry = tly - (tly - bry) / phi
        elseif c == 2
            tlx = tlx + (brx - tlx) / phi
        else
            tly = tly + (bry - tly) / phi
        end
        ax, ay = brx - tlx, bry - tly
        n = unsafe_trunc(Int, sqrt(ax * ay * 1.0f6))
        push!(rects, (n, (tlx, tly), (brx, bry)))
        num_points += n
        (ax > 1 && ay > 1) || break
    end
    return num_points, rects
end

function generate_points(size::Float32)
    total, rects = generate_rects(size)
    g = CRand(123)
    rmax = Float32(2147483647)
    pts = Vector{Vec2}(undef, total)
    off = 0
    for (n, tl, br) in rects
        for k in 1:n
            x = tl[1] + (br[1] - tl[1]) * Float32(crand(g)) / rmax
            y = tl[2] + (br[2] - tl[2]) * Float32(crand(g)) / rmax
            pts[off+k] = (x, y)
        end
        off += n
    end
    return total, pts
end

# thrust::minmax_element: first smallest, last largest (std::minmax_element semantics).
# The norm is >= 0, so its bit pattern orders like the value: (bits << 32 | index) as one
# key makes plain min/max break ties by index, and extrema's reduction (Base._extrema_rf)
# is one that GPUArrays knows to commute (a custom tuple op takes its ordered path, 2.7x slower).
@inline mm_key(p, i) = (k = UInt64(reinterpret(UInt32, dnorm(p))) << 32 | UInt64(i); (k, k))
@inline mm_index(k) = Int(k % UInt32)

function eval_minmax(bounding_box_size::Float32, repeat::Int)
    total_points, points = generate_points(bounding_box_size)
    @printf("Total number of points: %zu\n", total_points)

    @assert total_points < 2^32  # mm_key keeps the index in 32 bits
    d_points = JACC.array(points)
    min_point = [(0.0f0, 0.0f0), (0.0f0, 0.0f0)]
    max_point = [(0.0f0, 0.0f0), (0.0f0, 0.0f0)]

    # JIT warm-up (not in the original)
    findmin(dnorm, d_points); findmax(dnorm, d_points)
    mapreduce(mm_key, Base._extrema_rf, d_points, LinearIndices(d_points))

    t = elapsed_ns() do
        for i in 1:repeat
            min_point[1] = points[findmin(dnorm, d_points)[2]]
            max_point[1] = points[findmax(dnorm, d_points)[2]]
        end
    end
    @printf("Average execution time of thrust:min() and thrust:max(): %f (us)\n",
            (t * 1.0f-3) / repeat)

    t = elapsed_ns() do
        for i in 1:repeat
            r = mapreduce(mm_key, Base._extrema_rf, d_points, LinearIndices(d_points))
            min_point[2] = points[mm_index(r[1])]
            max_point[2] = points[mm_index(r[2])]
        end
    end
    @printf("Average execution time of thrust:min_max(): %f (us)\n",
            (t * 1.0f-3) / repeat)

    # Verify: std::min_element / std::max_element (first of equal elements)
    rmin = 1; rmax = 1
    for i in 2:total_points
        hnorm(points[i]) < hnorm(points[rmin]) && (rmin = i)
        hnorm(points[rmax]) < hnorm(points[i]) && (rmax = i)
    end
    r_min_point, r_max_point = points[rmin], points[rmax]

    ok = (min_point[1] == r_min_point) && (max_point[1] == r_max_point)
    ok &= (min_point[2] == r_min_point) && (max_point[2] == r_max_point)
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <bounding-box size> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    size = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    eval_minmax(Float32(size), repeat)
    return 0
end

exit(main(ARGS))
