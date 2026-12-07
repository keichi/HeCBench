# gamma-correction: gamma = 2 correction of a BGRA fractal image.
# Ported from gamma-correction-omp. Usage: julia --project=../jacc-common main.jl <image width> <image height> <block size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# struct to store a pixel of image (utils/ImgPixel.hpp)
struct ImgPixel
    b::UInt8
    g::UInt8
    r::UInt8
    a::UInt8
end

# Shared by the device kernel and the serial check, as the original's lambda.
@inline function gamma_f(pixel::ImgPixel)
    v = (0.3f0 * Float32(pixel.r) + 0.59f0 * Float32(pixel.g) + 0.11f0 * Float32(pixel.b)) / 255.0f0
    gamma_pixel = unsafe_trunc(UInt8, 255.0f0 * v * v)  # static_cast<std::uint8_t>
    return ImgPixel(gamma_pixel, gamma_pixel, gamma_pixel, gamma_pixel)
end

@inline function gamma_correction_kernel(i, pixel)
    @inbounds pixel[i] = gamma_f(pixel[i])
    return nothing
end

# ImgFractal (utils/ImgAlgorithm.hpp)
function fractal(x::Int32, y::Int32, width::Int32, height::Int32)
    cx, cy, magn, maxIterations = -0.7436, 0.1319, 2000000.0, 1000
    fx = (Float64(x) - Float64(width) / 2) * (1 / magn) + cx
    fy = (Float64(y) - Float64(height) / 2) * (1 / magn) + cy
    res = 0.0
    nx = 0.0
    ny = 0.0
    i = 0
    while nx * nx + ny * ny <= 4 && i < maxIterations
        val = nx * nx - ny * ny + fx
        ny = 2 * nx * ny + fy
        nx = val
        res += exp(-sqrt(nx * nx + ny * ny))
        i += 1
    end
    return res
end

# ImgFormat::BMP::fits: the image must fit a 32-bit BMP file size.
function bmp_fits(width, height)
    (width <= 0 || height <= 0) && return false
    w, h = UInt64(width), UInt64(height)
    padSize = (4 - (w * 4) % 4) % 4
    return w * h * 4 + h * padSize + 54 <= typemax(UInt32)
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <image width> <image height> <block size> <repeat>")
        exit(1)
    end
    width, height, block_size, repeat = parse.(Int32, args)
    # JACC chooses the block size itself; the argument is only validated.
    if block_size <= 0
        @printf(stderr, "Error: block size must be positive (got %d)\n", block_size)
        exit(1)
    end
    if repeat <= 0
        @printf(stderr, "Error: repeat count must be positive (got %d)\n", repeat)
        exit(1)
    end
    if !bmp_fits(width, height)
        @printf(stderr, "Error: an image of %d x %d pixels cannot be represented as a BMP file (maximum size is %d bytes)\n",
                width, height, typemax(UInt32))
        exit(1)
    end

    image_size = Int(width) * Int(height)
    # fill image with created fractal (pixel index = y * width + x); rows are independent
    image = Vector{ImgPixel}(undef, image_size)
    Threads.@threads for y in Int32(0):(height - Int32(1))
        for x in Int32(0):(width - Int32(1))
            fractal_pixel = fractal(x, y, width, height)
            fractal_pixel < 0 && (fractal_pixel = 0.0)
            fractal_pixel > 255 && (fractal_pixel = 255.0)
            p = unsafe_trunc(UInt8, fractal_pixel)
            image[Int(y) * width + x + 1] = ImgPixel(p, p, p, p)
        end
    end
    image2 = copy(image)

    # call standard serial function for correctness check
    for k in eachindex(image)
        image[k] = gamma_f(image[k])
    end

    pixel = JACC.array(image2)
    JACC.parallel_for(range = image_size, f = gamma_correction_kernel, args = (pixel,), shmem_size = 0)
    image2 = Array(pixel)

    # check correctness
    println(image == image2 ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = image_size, f = gamma_correction_kernel, args = (pixel,), sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time %f (s)\n", (t * 1.0f-9) / repeat)
end

main(ARGS)
