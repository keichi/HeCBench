# resize: nearest-neighbour and bilinear resizing of a stack of images (1, 2 and 4 byte pixels).
# Ported from resize-cuda. Usage: julia --project=../jacc-common main.jl <input image width>
#   <input image height> <output image width> <output image height> <image channels> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const CHANNELS_PER_ITER = Int32(8)

sdiv(a, b) = Core.Intrinsics.sdiv_int(a, b)  # C int division; divisors are image sizes
srem(a, b) = Core.Intrinsics.srem_int(a, b)

# C integer promotion: unsigned char/short arithmetic happens in int, unsigned int in unsigned int
promoted(::Type{UInt32}) = UInt32
promoted(::Type{<:Union{UInt8, UInt16}}) = Int32

# The CUDA grid-stride loop becomes one work item per iteration.
@inline function resize_kernel(i, output, out_height::Int32, out_width::Int32,
                               input, in_height::Int32, in_width::Int32,
                               o2i_fy::Float32, o2i_fx::Float32, round::Bool, half_pixel_centers::Bool)
    in_image_size = in_height * in_width
    out_image_size = out_height * out_width
    iter = (i - 1) % Int32

    c_start = sdiv(iter, out_image_size) * CHANNELS_PER_ITER
    y = sdiv(srem(iter, out_image_size), out_width)
    x = srem(iter, out_width)

    in_yf = half_pixel_centers ? (y + 0.5f0) * o2i_fy : y * o2i_fy
    in_y = round ? unsafe_trunc(Int32, Base.round(in_yf, RoundNearestTiesAway)) : unsafe_trunc(Int32, in_yf)

    in_xf = half_pixel_centers ? (x + 0.5f0) * o2i_fx : x * o2i_fx
    in_x = round ? unsafe_trunc(Int32, Base.round(in_xf, RoundNearestTiesAway)) : unsafe_trunc(Int32, in_xf)

    in_x = min(in_x, in_width - Int32(1))
    in_y = min(in_y, in_height - Int32(1))

    in_idx = c_start * in_image_size + in_y * in_width + in_x
    out_idx = c_start * out_image_size + y * out_width + x

    for _ in Int32(1):CHANNELS_PER_ITER
        @inbounds output[out_idx + 1] = input[in_idx + 1]
        in_idx += in_image_size
        out_idx += out_image_size
    end
    return nothing
end

@inline function resize_bilinear_kernel(i, output::AbstractVector{T}, out_height::Int32, out_width::Int32,
                                        input, in_height::Int32, in_width::Int32,
                                        o2i_fy::Float32, o2i_fx::Float32, half_pixel_centers::Bool) where {T}
    P = promoted(T)
    in_image_size = in_height * in_width
    out_image_size = out_height * out_width
    iter = (i - 1) % Int32

    c_start = sdiv(iter, out_image_size) * CHANNELS_PER_ITER
    c_end = c_start + CHANNELS_PER_ITER
    y = sdiv(srem(iter, out_image_size), out_width)
    x = srem(iter, out_width)

    in_x = half_pixel_centers ? max((x + 0.5f0) * o2i_fx - 0.5f0, 0.0f0) : x * o2i_fx
    in_y = half_pixel_centers ? max((y + 0.5f0) * o2i_fy - 0.5f0, 0.0f0) : y * o2i_fy

    in_x0 = unsafe_trunc(Int32, in_x)
    in_x1 = min(in_x0 + Int32(1), in_width - Int32(1))
    in_y0 = unsafe_trunc(Int32, in_y)
    in_y1 = min(in_y0, in_height - Int32(1))
    in_y2 = min(in_y0 + Int32(1), in_height - Int32(1))

    in_offset_r0 = c_start * in_image_size + in_y1 * in_width
    in_offset_r1 = c_start * in_image_size + in_y2 * in_width
    out_idx = c_start * out_image_size + y * out_width + x

    # T(float) and T(int) conversions of the original, widened back to the promoted type
    fy = P(unsafe_trunc(Int32, in_y - in_y0) % T)
    fx = P(unsafe_trunc(Int32, in_x - in_x0) % T)
    c = c_start
    while c < c_end
        @inbounds begin
            v_00 = P(input[in_offset_r0 + in_x0 + 1])
            v_01 = P(input[in_offset_r0 + in_x1 + 1])
            v_10 = P(input[in_offset_r1 + in_x0 + 1])
            v_11 = P(input[in_offset_r1 + in_x1 + 1])
            output[out_idx + 1] = (v_00 +
                fy * P((v_10 - v_00) % T) +
                fx * P((v_01 - v_00) % T) +
                fy * fx * P((v_11 - v_01 - v_10 + v_00) % T)) % T
        end
        in_offset_r0 += in_image_size
        in_offset_r1 += in_image_size
        out_idx += out_image_size
        c += Int32(1)
    end
    return nothing
end

function resize_image(::Type{T}, in_width::Int32, in_height::Int32, out_width::Int32, out_height::Int32,
                      num_channels::Int32, repeat::Int, bilinear::Bool = false) where {T}
    in_image_size = Int(in_height) * in_width
    in_size = Int(num_channels) * in_image_size
    in_size_bytes = sizeof(T) * in_size

    out_image_size = Int(out_height) * out_width
    out_size = Int(num_channels) * out_image_size
    out_size_bytes = sizeof(T) * out_size

    in_images_h = T[(i % 13) for i in 1:in_size]  # (i+1) % 13 with 0-based i

    in_images_d = JACC.array(in_images_h)
    out_images_d = JACC.zeros(T, out_size)

    fx = Float32(sdiv(in_width, out_width))
    fy = Float32(sdiv(in_height, out_height))

    num_effective_channels = out_size ÷ out_image_size
    iters_required = (num_effective_channels ÷ Int(CHANNELS_PER_ITER)) * out_image_size

    # the original passes (fx, fy) as (o2i_fy, o2i_fx)
    launch = if bilinear
        () -> JACC.parallel_for(range = iters_required, f = resize_bilinear_kernel,
                                args = (out_images_d, out_height, out_width, in_images_d, in_height, in_width,
                                        fx, fy, true),
                                threads = 256, sync = false, shmem_size = 0)
    else
        () -> JACC.parallel_for(range = iters_required, f = resize_kernel,
                                args = (out_images_d, out_height, out_width, in_images_d, in_height, in_width,
                                        fx, fy, true, true),
                                threads = 256, sync = false, shmem_size = 0)
    end
    iters_required > 0 && launch()  # JIT warm-up (the original has none)

    time = elapsed_ns() do
        if iters_required > 0
            for _ in 1:repeat
                launch()
            end
        end
    end
    @printf("Average kernel execution time: %f (us)    Perf: %f (GB/s)\n",
            time * 1e-3 / repeat, (in_size_bytes + out_size_bytes) * repeat * 1.0 / time)

    out_images_h = Array(out_images_d)
    return out_images_h
end

function main(args)
    if length(args) != 7 - 1
        println("Usage: main.jl <input image width> <input image height>")
        println("          <output image width> <output image height>")
        println("          <image channels> <repeat>")
        exit(1)
    end
    in_width, in_height, out_width, out_height, num_channels = parse.(Int32, args[1:5])
    repeat = parse(Int, args[6])

    @printf("Resize %d images from (%d x %d) to (%d x %d)\n",
            num_channels, in_width, in_height, out_width, out_height)

    sz = (in_width, in_height, out_width, out_height, num_channels, repeat)
    @printf("\nThe size of each pixel is 1 byte\n")
    resize_image(UInt8, sz...)
    @printf("\nBilinear resizing\n")
    resize_image(UInt8, sz..., true)

    @printf("\nThe size of each pixel is 2 bytes\n")
    resize_image(UInt16, sz...)
    @printf("\nBilinear resizing\n")
    resize_image(UInt16, sz..., true)

    @printf("\nThe size of each pixel is 4 bytes\n")
    resize_image(UInt32, sz...)
    @printf("\nBilinear resizing\n")
    resize_image(UInt32, sz..., true)
end

main(ARGS)
