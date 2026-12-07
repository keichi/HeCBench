# overlay: blend a color into many detection boxes of an image, one launch per box.
# Ported from overlay-omp (same as overlay-cuda). Usage: julia --project=../jacc-common main.jl <width> <height>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct Float3
    x::Float32
    y::Float32
    z::Float32
end

struct Box
    width::Int32
    height::Int32
    left::Int32
    top::Int32
end

# One pixel (0-based box coordinates); shared by the kernel and the CPU reference.
@inline function overlay_px(input, output, imgWidth::Int32, imgHeight::Int32, x0::Int32, y0::Int32,
                            box_x::Int32, box_y::Int32, color::NTuple{4, Float32})
    x = box_x + x0
    y = box_y + y0
    if x < imgWidth && y < imgHeight
        @inbounds px = input[y * imgWidth + x + Int32(1)]
        alpha = color[4] / 255.0f0
        ialph = 1.0f0 - alpha
        px = Float3(alpha * color[1] + ialph * px.x,
                    alpha * color[2] + ialph * px.y,
                    alpha * color[3] + ialph * px.z)
        @inbounds output[y * imgWidth + x + Int32(1)] = px
    end
    return nothing
end

@inline function DetectionOverlayBox(i, input, output, imgWidth, imgHeight, x0, y0, boxWidth::Int32, boxHeight, color)
    box_y, box_x = divrem((i - 1) % Int32, boxWidth)
    overlay_px(input, output, imgWidth, imgHeight, x0, y0, box_x, box_y, color)
end

launch_box(input, output, width, height, b::Box, colors) =
    JACC.parallel_for(range = Int(b.width) * Int(b.height), f = DetectionOverlayBox, threads = 64, shmem_size = 0,
                      args = (input, output, width, height, b.left, b.top, b.width, b.height, colors), sync = false)

function DetectionOverlay(input, output, width::Int32, height::Int32, detections, numDetections, colors)
    (width == 0 || height == 0 || numDetections == 0) && return 1
    launch_box(input, output, width, height, detections[1], colors)  # JIT warm-up (idempotent)

    time = elapsed_ns() do
        for n in 1:numDetections
            launch_box(input, output, width, height, detections[n], colors)
        end
    end
    @printf("Total kernel execution time: %f (s)\n", Float32(time * 1.0f-9))
    return 0
end

function reference(input, output, width::Int32, height::Int32, detections, numDetections, colors)
    (width == 0 || height == 0 || numDetections == 0) && return 1
    for n in 1:numDetections
        b = detections[n]
        for box_y in Int32(0):(b.height - Int32(1)), box_x in Int32(0):(b.width - Int32(1))
            overlay_px(input, output, width, height, b.left, b.top, box_x, box_y, colors)
        end
    end
    return 0
end

function main(args)
    if length(args) != 2
        @printf("Usage: main.jl <width> <height>\n")
        exit(1)
    end
    width = parse(Int32, args[1])
    height = parse(Int32, args[2])
    img_size = width * height

    g = CRand(123)
    input = Vector{Float3}(undef, img_size)
    for i in 1:img_size
        x = Float32(crand(g) % 256)
        y = Float32(crand(g) % 256)
        z = Float32(crand(g) % 256)
        input[i] = Float3(x, y, z)
    end
    ref_output = copy(input)

    d_input = JACC.array(input)
    d_output = JACC.array(input)

    numDetections = unsafe_trunc(Int32, Float32(img_size) * 0.8f0)
    detections = Vector{Box}(undef, numDetections)
    for i in 1:numDetections
        w = Int32(64) + crand(g) % Int32(128)
        h = Int32(64) + crand(g) % Int32(128)
        l = crand(g) % (width - Int32(64))
        t = crand(g) % (height - Int32(64))
        detections[i] = Box(w, h, l, t)
    end

    colors = (255.0f0, 204.0f0, 203.0f0, 1.0f0)

    DetectionOverlay(d_input, d_output, width, height, detections, numDetections, colors)

    reference(input, ref_output, width, height, detections, numDetections, colors)

    output = Array(d_output)
    ok = true
    for i in 1:img_size
        if abs(ref_output[i].x - output[i].x) > 1.0f-3 ||
           abs(ref_output[i].y - output[i].y) > 1.0f-3 ||
           abs(ref_output[i].z - output[i].z) > 1.0f-3
            @printf("Error at index %d\n", i - 1)
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
