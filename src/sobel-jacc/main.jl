# sobel: Sobel edge filter on an RGBA (uchar4) image read from a BMP file.
# Ported from sobel-cuda. Usage: julia --project=../jacc-common main.jl <path to file> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const blockSizeX = 16
const blockSizeY = 16

# uchar4 is kept packed in a UInt32 (x in the low byte, as in memory)
@inline px(p::UInt32, k) = Float32((p >> (8 * k)) & 0xff)
@inline to_uchar(v::Float32) = unsafe_trunc(Int32, v > 255.0f0 ? 255.0f0 : (v < 0.0f0 ? 0.0f0 : v)) % UInt32

# SDKBitMap::load: 8- or 24-bit uncompressed BMP; pixel data (or the 8-bit
# palette) is read right after the two headers, as the original does.
function load_bmp(path)
    isfile(path) || (println(stderr, "Failed to load file ", path); return nothing)
    io = IOBuffer(read(path))
    length(io.data) < 54 && return nothing
    id = read(io, Int16); size = read(io, Int32); read(io, Int16); read(io, Int16); offset = read(io, Int32)
    id != 19778 && return nothing
    read(io, Int32); width = read(io, Int32); height = read(io, Int32)
    read(io, Int16); bitsPerPixel = read(io, Int16); compression = read(io, UInt32)
    for _ in 1:5; read(io, Int32); end
    compression != 0 && return nothing
    (bitsPerPixel != 8 && bitsPerPixel != 24) && return nothing
    if width > 16384 || height > 16384
        println("Image size exceeds the maximum allowed.")
        return nothing
    end
    sizeBuffer = size - offset
    if width * height * (bitsPerPixel ÷ 8) != sizeBuffer
        println("This is not a valid bitmap file.")
        return nothing
    end
    colors = bitsPerPixel == 8 ? [read(io, UInt32) for _ in 1:256] : UInt32[]
    bytesavailable(io) < sizeBuffer && return nothing
    tmp = read(io, sizeBuffer)
    pixels = fill(0xffffffff, Int(width) * Int(height))
    index = 1
    for y in 0:height-1
        for x in 0:width-1
            if bitsPerPixel == 8
                pixels[y * width + x + 1] = colors[tmp[index] + 1]
                index += 1
            else  # BGR -> z, y, x
                b, g, r = tmp[index], tmp[index+1], tmp[index+2]
                index += 3
                pixels[y * width + x + 1] = 0xff000000 | UInt32(b) << 16 | UInt32(g) << 8 | UInt32(r)
            end
        end
        index += (4 - (3 * width) % 4) % 4
    end
    return pixels, Int(width), Int(height)
end

# The CUDA grid is (width/16) x (height/16) blocks of 16x16: pixels outside it
# are not processed. Each run of 256 items covers one 16x16 block (row-major
# items over whole rows were 1.5x slower in kernel time).
@inline function sobel_filter(i, inputImage, outputImage, width::UInt32, height::UInt32, gw::UInt32)
    blk, t = divrem((i - 1) % UInt32, UInt32(blockSizeX * blockSizeY))
    by, bx = divrem(blk, gw ÷ UInt32(blockSizeX))
    ty, tx = divrem(t, UInt32(blockSizeX))
    x = bx * UInt32(blockSizeX) + tx
    y = by * UInt32(blockSizeY) + ty
    if x >= 1 && x < (width - 1) && y >= 1 && y < height - 1
        c = x + y * width + 1
        @inbounds begin
            p00 = inputImage[c - 1 - width]; p01 = inputImage[c - width]; p02 = inputImage[c + 1 - width]
            p10 = inputImage[c - 1];                                      p12 = inputImage[c + 1]
            p20 = inputImage[c - 1 + width]; p21 = inputImage[c + width]; p22 = inputImage[c + 1 + width]
        end
        r = UInt32(0)
        Base.Cartesian.@nexprs 4 k -> begin
            gx = px(p00, k - 1) + 2.0f0 * px(p10, k - 1) + px(p20, k - 1) - px(p02, k - 1) - 2.0f0 * px(p12, k - 1) - px(p22, k - 1)
            gy = px(p00, k - 1) - px(p20, k - 1) + 2.0f0 * px(p01, k - 1) - 2.0f0 * px(p21, k - 1) + px(p02, k - 1) - px(p22, k - 1)
            r |= to_uchar(sqrt(gx * gx + gy * gy) / 2.0f0) << (8 * (k - 1))
        end
        @inbounds outputImage[c] = r
    end
    return nothing
end

# reference: 3x3 convolution with integer masks, then the gradient magnitude
function reference!(out, inp, width, height)
    kx = ((1, 0, -1), (2, 0, -2), (1, 0, -1))
    ky = ((1, 2, 1), (0, 0, 0), (-1, -2, -1))
    clampu(f) = f < 0.0f0 ? UInt32(0) : f > 255.0f0 ? UInt32(255) : unsafe_trunc(UInt32, f)
    conv(k, c, ch) = Float32(sum(k[a+1][b+1] * Int32((inp[c + (b - 1) + (a - 1) * width + 1] >> (8 * ch)) & 0xff)
                                 for a in 0:2 for b in 0:2))
    for y in 0:height-1, x in 0:width-1
        if x >= 1 && x < width - 1 && y >= 1 && y < height - 1
            c = x + y * width
            r = UInt32(0)
            for ch in 0:3
                gx = conv(kx, c, ch); gy = conv(ky, c, ch)
                r |= clampu(sqrt(gx^2 + gy^2) / 2.0f0) << (8 * ch)
            end
            out[c + 1] = r
        end
    end
end

function compare(refData, data, epsilon = 1.0f-6)
    error = 0.0f0
    ref = 0.0f0
    for i in 2:length(data)
        diff = refData[i] - data[i]
        error += diff * diff
        ref += refData[i] * refData[i]
    end
    normRef = sqrt(ref)
    abs(ref) < 1.0f-7 && return false
    normError = sqrt(error)
    return normError / normRef < epsilon
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <path to file> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    iterations = parse(Int, args[2])

    bmp = load_bmp(args[1])
    if bmp === nothing
        print("Failed to load input image!")
        exit(1)
    end
    inputImageData, width, height = bmp
    @printf("Image height = %d and width = %d\n", height, width)

    inputImageBuffer = JACC.array(inputImageData)
    outputImageBuffer = JACC.zeros(UInt32, width * height)

    gw = (width ÷ blockSizeX) * blockSizeX
    gh = (height ÷ blockSizeY) * blockSizeY
    launch() = gw * gh > 0 && JACC.parallel_for(range = gw * gh, f = sobel_filter,
        args = (inputImageBuffer, outputImageBuffer, UInt32(width), UInt32(height), UInt32(gw)),
        threads = blockSizeX * blockSizeY, shmem_size = 0, sync = false)

    @printf("Executing kernel for %d iterations", iterations)
    @printf("-------------------------------------------\n")

    launch()  # JIT warm-up; the kernel is idempotent

    time = elapsed_ns() do
        for _ in 1:iterations
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (Float32(time) * 1.0f-3) / iterations)

    outputImageData = Array(outputImageBuffer)

    verificationOutput = zeros(UInt32, width * height)
    reference!(verificationOutput, inputImageData, width, height)

    bytesf(a) = Float32.(reinterpret(UInt8, a))  # x, y, z, w of each pixel in order
    println(compare(bytesf(verificationOutput), bytesf(outputImageData)) ? "PASS" : "FAIL")
end

main(ARGS)
