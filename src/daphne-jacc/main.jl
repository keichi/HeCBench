# daphne (points2image): project LiDAR point clouds onto a camera image
# (Autoware), keeping the nearest point per pixel with atomics. Ported from
# daphne-cuda (there is no -omp version).
# Usage: julia --project=../jacc-common main.jl [-p N]
# Reads ../../data/p2i_input.dat and ../../data/p2i_output.dat relative to
# the working directory, as the original does.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_EPS = 0.001
const THREADS = 256

struct PointCloud2
    height::Int32
    width::Int32
    point_step::Int32
    data::Vector{Float32}
end

struct Testcase
    cloud::PointCloud2
    extrinsic::NTuple{16,Float64}  # Mat44, row-major
    cameraMat::NTuple{9,Float64}   # Mat33, row-major
    distCoeff::NTuple{5,Float64}
    width::Int32                   # ImageSize
    height::Int32
end

struct PointsImage
    max_y::Int32
    min_y::Int32
    image_height::Int32
    image_width::Int32
end

readtuple(io, ::Val{N}) where {N} = ntuple(_ -> read(io, Float64), Val(N))

function parse_testcase(io)
    h = read(io, Int32); w = read(io, Int32); step = read(io, Int32)
    nbytes = Int(h) * Int(w) * Int(step)
    data = Vector{Float32}(undef, cld(nbytes, 4))
    read!(io, view(reinterpret(UInt8, data), 1:nbytes))
    ext = readtuple(io, Val(16)); cam = readtuple(io, Val(9)); dc = readtuple(io, Val(5))
    iw = read(io, Int32); ih = read(io, Int32)
    return Testcase(PointCloud2(h, w, step, data), ext, cam, dc, iw, ih)
end

# __int_as_float(atomicCAS(addr, 0, v)) as an Atomix op: store v only where 0
struct CasZero
    v::Int32
end
@inline (c::CasZero)(old::Int32, _) = old == Int32(0) ? c.v : old

# One work item per CUDA thread of the (height, ceil(width / THREADS)) grid,
# with the original's block barrier between the distance and intensity phases.
function compute_point_from_pointcloud(i, cp, msg_distance, msg_intensity, msg_min_height,
                                       width::Int32, nbx::Int32, point_step::Int32, w::Int32, h::Int32,
                                       invR, invT, distCoeff, cameraMat, min_y, max_y)
    i0 = Int32(i - 1)
    blk = i0 ÷ Int32(THREADS)
    y = blk ÷ nbx
    x = (blk % nbx) * Int32(THREADS) + i0 % Int32(THREADS)
    # the original returns early (before __syncthreads); here a flag keeps
    # every work item at the barrier
    valid = false
    pid = Int32(0)
    cm_point = 0.0f0
    py = Int32(0)
    intensity = 0.0f0
    if x < width
        base = (x + y * width) * (point_step ÷ Int32(4))  # point_step is a multiple of 4
        @inbounds begin
            intensity = cp[base + 5]
            p0 = Float64(cp[base + 1]); p1 = Float64(cp[base + 2]); p2 = Float64(cp[base + 3])
        end
        pt = ntuple(Val(3)) do row
            v = invT[row]
            v += p0 * invR[3 * (row - 1) + 1]
            v += p1 * invR[3 * (row - 1) + 2]
            v += p2 * invR[3 * (row - 1) + 3]
            v
        end
        if pt[3] > 2.5
            tmpx = pt[1] / pt[3]
            tmpy = pt[2] / pt[3]
            r2 = tmpx * tmpx + tmpy * tmpy
            tmpdist = 1.0 + distCoeff[1] * r2 + distCoeff[2] * r2 * r2 +
                      distCoeff[5] * r2 * r2 * r2
            ix = tmpx * tmpdist + 2.0 * distCoeff[3] * tmpx * tmpy +
                 distCoeff[4] * (r2 + 2.0 * tmpx * tmpx)
            iy = tmpy * tmpdist + distCoeff[3] * (r2 + 2.0 * tmpy * tmpy) +
                 2.0 * distCoeff[4] * tmpx * tmpy
            ix = cameraMat[1] * ix + cameraMat[3]
            iy = cameraMat[5] * iy + cameraMat[6]
            px = unsafe_trunc(Int32, ix + 0.5)
            py = unsafe_trunc(Int32, iy + 0.5)
            if Int32(0) <= px && px < w && Int32(0) <= py && py < h
                valid = true
                pid = py * w + px
                cm_point = Float32(pt[3] * 100.0)
                bits = reinterpret(Int32, cm_point)
                @inbounds JACC.@atomic :monotonic msg_distance[pid + 1] CasZero(bits) bits
                @inbounds JACC.@atomic :monotonic msg_distance[pid + 1] min bits  # atomicFloatMin
            end
        end
    end
    # synchronize required for deterministic intensity in the image
    JACC.sync_workgroup()
    if valid
        newvalue = reinterpret(Float32, @inbounds JACC.@atomic :monotonic msg_distance[pid + 1])
        if newvalue >= cm_point
            @inbounds msg_intensity[pid + 1] = intensity
            @inbounds JACC.@atomic :monotonic max_y[1] max py
            @inbounds JACC.@atomic :monotonic min_y[1] min py
        end
        @inbounds msg_min_height[pid + 1] = -1.25f0
    end
    return nothing
end

# Device image buffers (the original's managed result_buffer, 800x600x4)
struct ResultBuffer{I,F}
    distance::I     # Int32 bit patterns of the float distances
    intensity::F
    min_height::F
    max_height::F
end

function pointcloud2_to_image(tc::Testcase, buf)
    w = tc.width
    h = tc.height
    n = Int(w) * Int(h)
    fill!(view(buf.intensity, 1:n), 0.0f0)
    fill!(view(buf.distance, 1:n), Int32(0))
    fill!(view(buf.min_height, 1:n), 0.0f0)
    fill!(view(buf.max_height, 1:n), 0.0f0)

    E = tc.extrinsic
    ext(r, c) = E[4*r+c+1]
    # transposed 3x3 camera extrinsic matrix
    invR = ntuple(k -> ext((k - 1) % 3, (k - 1) ÷ 3), Val(9))
    invT = ntuple(Val(3)) do row
        v = 0.0
        for col in 0:2
            v -= invR[3*(row-1)+col+1] * ext(col, 3)
        end
        v
    end
    msg_min_y = JACC.array(Int32[h])
    msg_max_y = JACC.array(Int32[-1])

    cloud = tc.cloud
    cp = JACC.array(cloud.data)
    nbx = Int32(cld(cloud.width, THREADS))
    range = Int(cloud.height) * Int(nbx) * THREADS
    if range > 0
        JACC.parallel_for(range = range, f = compute_point_from_pointcloud, threads = THREADS,
            args = (cp, buf.distance, buf.intensity, buf.min_height, cloud.width, nbx,
                    cloud.point_step, w, h, invR, invT, tc.distCoeff, tc.cameraMat,
                    msg_min_y, msg_max_y), sync = false, shmem_size = 0)
    end
    min_y = Array(msg_min_y)[1]
    max_y = Array(msg_max_y)[1]
    finalize(msg_max_y); finalize(msg_min_y); finalize(cp)
    return PointsImage(max_y, min_y, h, w)
end

function main(args)
    usage() = print("Usage: \n", PROGRAM_FILE, " [-p N]\nOptions:\n  -p N   executes N invocations in sequence,",
                    "before taking time and check the result.\n", "         Default: N=1\n")
    pipelined = 1
    if length(args) != 0 && length(args) != 2
        usage(); exit(2)
    end
    if length(args) == 2
        args[1] != "-p" && (usage(); exit(3))
        p = tryparse(Int, args[2])
        (p === nothing || p < 1) && (usage(); exit(4))
        pipelined = p
        print("Invoking kernel ", pipelined, " time(s) per measure/checking step\n")
    end

    # init
    print("Open testcase and reference data streams\n")
    input_file = try open("../../data/p2i_input.dat") catch
        println(stderr, "Error opening the input data file"); exit(-2)
    end
    output_file = try open("../../data/p2i_output.dat") catch
        println(stderr, "Error opening the output data file"); exit(-2)
    end
    testcases = read(input_file, Int32)
    @printf("the total number of testcases = %d\n", testcases)
    print("Done\n\n")

    buf = ResultBuffer(JACC.zeros(Int32, 800 * 600), JACC.zeros(Float32, 800 * 600),
                       JACC.zeros(Float32, 800 * 600), JACC.zeros(Float32, 800 * 600))
    error_so_far = false
    max_delta = 0.0

    # JIT warm-up on one dummy point, before the clock starts
    dummy = Testcase(PointCloud2(1, 1, 32, zeros(Float32, 8)), ntuple(_ -> 0.0, 16),
                     ntuple(_ -> 0.0, 9), ntuple(_ -> 0.0, 5), 800, 600)
    pointcloud2_to_image(dummy, buf)
    JACC.synchronize()

    elapsed = 0.0
    read_testcases = 0
    ref = Vector{Float32}(undef, 4 * 800 * 600)
    res = [Vector{Float32}(undef, 800 * 600) for _ in 1:4]
    while read_testcases < testcases  # timer paused while reading and comparing
        batch = Testcase[]
        while length(batch) < pipelined && read_testcases < testcases
            push!(batch, parse_testcase(input_file))
            read_testcases += 1
        end
        t = time_ns()
        results = [pointcloud2_to_image(tc, buf) for tc in batch]
        elapsed += (time_ns() - t) * 1e-9

        # check_next_outputs; every result shares the one image buffer, as
        # the original's result_buffer
        copyto!(res[1], buf.intensity)
        copyto!(res[2], reinterpret(Float32, Array(buf.distance)))
        copyto!(res[3], buf.min_height)
        copyto!(res[4], buf.max_height)
        for r in results
            image_width = read(output_file, Int32); image_height = read(output_file, Int32)
            max_y = read(output_file, Int32); min_y = read(output_file, Int32)
            elements = Int(image_height) * Int(image_width)
            read!(output_file, view(ref, 1:4*elements))
            if r.image_height != image_height || r.image_width != image_width
                error_so_far = true
            end
            if r.min_y != min_y || r.max_y != max_y
                error_so_far = true
            end
            for pos in 1:elements, k in 1:4
                d = abs(ref[4*(pos-1)+k] - res[k][pos])
                if d > max_delta
                    max_delta = d
                end
            end
        end
    end

    @printf("Elapsed time: %g seconds, average time per testcase (#%d): %g seconds\n",
            elapsed, testcases, elapsed / testcases)
    print("checking output \n")
    close(input_file); close(output_file)
    @printf("max delta: %g\n", max_delta)
    println((max_delta > MAX_EPS || error_so_far) ? "FAIL" : "PASS")
end

main(ARGS)
