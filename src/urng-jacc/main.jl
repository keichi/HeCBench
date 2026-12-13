# urng: uniform noise added to an RGBA (uchar4) BMP image, Park-Miller RNG
# with a Bays-Durham shuffle table seeded by each pixel's average.
# Ported from urng-cuda. Usage: julia --project=../jacc-common main.jl <path to file> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GROUP_SIZE = 256
const FACTOR = Int32(25)
const IA = Int32(16807)
const IM = Int32(2147483647)
const AM = 1.0f0 / Float32(IM)
const IQ = Int32(127773)
const IR = Int32(2836)
const NTAB = Int32(16)
const NDIV = Int32(1) + (IM - Int32(1)) ÷ NTAB

# uchar4 is kept packed in a UInt32 (x in the low byte, as in memory)
@inline px(p::UInt32, k) = Float32((p >> (8 * k)) & 0xff)
@inline to_uchar(v::Float32) = unsafe_trunc(Int32, v > 255.0f0 ? 255.0f0 : (v < 0.0f0 ? 0.0f0 : v)) % UInt32

@inline function park_miller(idum::Int32)
    k = idum ÷ IQ
    idum = IA * (idum - k * IQ) - IR * k
    return idum < Int32(0) ? idum + IM : idum
end

# ran1: the per-thread shuffle table iv (shared memory in the original) is
# kept in registers: v_k = iv[NTAB - k], the value after the loop step for
# j = NTAB - k. The extra step the original takes after the loop does not
# affect the result.
@inline function ran1(idum::Int32)
    idum = park_miller(idum)  # j = NTAB: not stored
    Base.Cartesian.@nexprs 16 k -> (idum = park_miller(idum); v_k = idum)
    jsel = v_16 ÷ NDIV        # iy = iv[0]
    iy = v_16
    Base.Cartesian.@nexprs 15 k -> (iy = jsel == NTAB - Int32(k) ? v_k : iy)
    return AM * Float32(iy)
end

@inline function noise_uniform(pos, inputImage, outputImage, factor::Int32)
    @inbounds p = inputImage[pos]
    avg = (px(p, 0) + px(p, 1) + px(p, 2) + px(p, 3)) / 4.0f0
    dev = ran1(unsafe_trunc(Int32, -avg))
    dev = (dev - 0.55f0) * Float32(factor)
    r = UInt32(0)
    Base.Cartesian.@nexprs 4 k -> (r |= to_uchar(px(p, k - 1) + dev) << (8 * (k - 1)))
    @inbounds outputImage[pos] = r
    return nothing
end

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

function main(args)
    if length(args) != 2
        @printf("Usage: %s <path to file> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    filePath = args[1]
    iterations = parse(Int, args[2])

    bmp = load_bmp(filePath)
    if bmp === nothing
        print("Failed to load input image!")
        exit(255)
    end
    inputImageData, width, height = bmp
    size = height * width
    imageSize = size * 4
    println("Image ", filePath, " height: ", height, " width: ", width)

    factor = FACTOR
    inputImageBuffer = JACC.array(inputImageData)
    outputImageBuffer = JACC.array(UInt32, size)
    launch() = JACC.parallel_for(range = size, f = noise_uniform,
        args = (inputImageBuffer, outputImageBuffer, factor), threads = GROUP_SIZE, sync = false, shmem_size = 0)

    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:iterations
            launch()
        end
    end
    @printf("Average kernel execution time: %g (us)\n", (Float32(time) * 1.0f-3) / Float32(iterations))

    outputImageData = Array(outputImageBuffer)

    # verify
    mean = 0.0f0
    for i in 1:size
        o, p = outputImageData[i], inputImageData[i]
        for k in 0:3
            mean += Float32(Int32((o >> (8 * k)) & 0xff) - Int32((p >> (8 * k)) & 0xff))
        end
    end
    mean /= Float32(imageSize * factor)
    @printf("The averaged mean of the image: %g\n", mean)
    if abs(mean) < 1.0
        println("PASS\n")
    else
        println("FAIL\n")
    end
end

main(ARGS)
