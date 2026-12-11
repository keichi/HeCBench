# tonemapping: Pattanaik tone mapping of an RGBA float HDR image.
# Ported from tonemapping-cuda. Usage: julia --project=../jacc-common main.jl <path to image> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const numChannels = UInt32(4)

@inline luminance(r, g, b) = (0.2126f0 * r) + (0.7152f0 * g) + (0.0722f0 * b)

# luminance of pixel (x, y); a top-level helper (a closure here was not inlined)
@inline lum(input, width, yy, xx) = @inbounds luminance(
    input[width * numChannels * yy + (xx * numChannels) + 0 + 1],
    input[width * numChannels * yy + (xx * numChannels) + 1 + 1],
    input[width * numChannels * yy + (xx * numChannels) + 2 + 1])

# The CUDA grid is (width/16) x (height/16) blocks of 16x16; each run of 256
# items covers one block.
@inline function toneMapping(i, input, output, averageLuminance::Float32, gamma::Float32,
                             c::Float32, delta::Float32, width::UInt32, height::UInt32, gw::UInt32)
    blk, t = divrem((i - 1) % UInt32, UInt32(256))
    by, bx = divrem(blk, gw)
    ty, tx = divrem(t, UInt32(16))
    x = bx * UInt32(16) + tx
    y = by * UInt32(16) + ty
    nc = numChannels
    @inbounds begin
        r1 = input[width * nc * y + (x * nc + 0) + 1]
        g1 = input[width * nc * y + (x * nc + 1) + 1]
        b1 = input[width * nc * y + (x * nc + 2) + 1]
        yLuminance = luminance(r1, g1, b1)
        gcPattanaik = c * averageLuminance
        if x != 0 && y != 0 && x != width - 1 && y != height - 1
            leftUp = lum(input, width, y - 1, x - 1)
            up = lum(input, width, y - 1, x)
            rightUp = lum(input, width, y - 1, x + 1)
            left = lum(input, width, y, x - 1)
            right = lum(input, width, y, x + 1)
            leftDown = lum(input, width, y + 1, x - 1)
            down = lum(input, width, y + 1, x)
            rightDown = lum(input, width, y + 1, x + 1)
            yLPattanaik = (leftUp + up + rightUp + left + right + leftDown + down + rightDown) / 8.0f0
        else
            yLPattanaik = yLuminance
        end
        cLPattanaik = yLPattanaik * log(delta + yLPattanaik / yLuminance) + gcPattanaik
        yDPattanaik = yLuminance / (yLuminance + cLPattanaik)
        r = (r1 / yLuminance)^gamma * yDPattanaik
        g = (g1 / yLuminance)^gamma * yDPattanaik
        b = (b1 / yLuminance)^gamma * yDPattanaik
        o = width * nc * y + x * nc + 1
        output[o] = r
        output[o + 1] = g
        output[o + 2] = b
        output[o + 3] = input[o + 3]
    end
    return nothing
end

# C's log/pow return NaN out of domain; Julia's throw
clog(x::Float64) = x < 0 ? NaN : log(x)
cpow(x::Float64, y::Float64) = x < 0 ? NaN : x^y

function main(args)
    if length(args) != 2
        @printf("Usage: %s <path to image> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    inputImageName = args[1]
    iterations = parse(Int, args[2])

    println("Input file name ", inputImageName)
    if !isfile(inputImageName)
        println("not able to open the file  ", inputImageName)
        exit(1)
    end

    cPattanaik = 0.25f0
    gammaPattanaik = 0.4f0
    deltaPattanaik = 0.000002f0
    averageLuminance = 0.0f0

    tokens = split(read(inputImageName, String))
    width = parse(UInt32, tokens[1])
    height = parse(UInt32, tokens[2])
    n = Int(width) * Int(height) * Int(numChannels)
    input = Vector{Float32}(undef, n)
    for k in 1:n
        input[k] = parse(Float32, tokens[2 + k])
    end
    tokens = nothing
    println("Width of the image ", width)
    println("Height of the image ", height)

    for y in 0:height-1, x in 0:width-1
        p = y * width * numChannels + x * numChannels
        averageLuminance += luminance(input[p + 1], input[p + 2], input[p + 3])
    end
    averageLuminance = averageLuminance / Float32(width * height)
    println("Average luminance value in the image ", @sprintf("%g", averageLuminance))

    inputImageBuffer = JACC.array(Float32, n)
    outputImageBuffer = JACC.array(Float32, n)
    output = Vector{Float32}(undef, n)

    gw = width ÷ UInt32(16)
    items = Int(gw) * 16 * Int(height ÷ UInt32(16)) * 16
    function runKernels()
        copyto!(inputImageBuffer, input)
        t = elapsed_ns() do
            items > 0 && JACC.parallel_for(range = items, f = toneMapping,
                args = (inputImageBuffer, outputImageBuffer, averageLuminance, gammaPattanaik,
                        cPattanaik, deltaPattanaik, width, height, gw),
                threads = 256, shmem_size = 0, sync = false)
        end
        copyto!(output, outputImageBuffer)
        return t
    end

    runKernels()  # JIT warm-up
    for i in 1:2
        iterations != 1 && runKernels()
    end
    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    time = 0.0
    for i in 1:iterations
        time += runKernels()
    end
    @printf("Average kernel execution time: %f (us)\n", (time * Float64(1.0f-3)) / iterations)

    # reference: log and pow in double, as the original's ::log/::pow
    referenceOutput = Vector{Float32}(undef, n)
    gcPattanaik = cPattanaik * averageLuminance
    for y in 0:height-1, x in 0:width-1
        rd(yy, xx) = input[width * numChannels * yy + xx * numChannels + 1]
        gd(yy, xx) = input[width * numChannels * yy + xx * numChannels + 2]
        bd(yy, xx) = input[width * numChannels * yy + xx * numChannels + 3]
        r1 = rd(y, x); g1 = gd(y, x); b1 = bd(y, x)
        yLuminance = (0.2126f0 * r1) + (0.7152f0 * g1) + (0.0722f0 * b1)
        if x != 0 && y != 0 && x != width - 1 && y != height - 1
            l(yy, xx) = (0.2126f0 * rd(yy, xx)) + (0.7152f0 * gd(yy, xx)) + (0.0722f0 * bd(yy, xx))
            leftUp = l(y - 1, x - 1); up = l(y - 1, x); rightUp = l(y - 1, x + 1)
            left = l(y, x - 1); right = l(y, x + 1)
            leftDown = l(y + 1, x - 1); down = l(y + 1, x); rightDown = l(y + 1, x + 1)
            yLPattanaik = (leftUp + up + rightUp + left + right + leftDown + down + rightDown) / 8.0f0
        else
            yLPattanaik = yLuminance
        end
        cLPattanaik = Float32(Float64(yLPattanaik) * clog(Float64(deltaPattanaik + yLPattanaik / yLuminance)) +
                              Float64(gcPattanaik))
        yDPattanaik = yLuminance / (yLuminance + cLPattanaik)
        o = width * numChannels * y + x * numChannels + 1
        referenceOutput[o] = Float32(cpow(Float64(r1 / yLuminance), Float64(gammaPattanaik)) * yDPattanaik)
        referenceOutput[o + 1] = Float32(cpow(Float64(g1 / yLuminance), Float64(gammaPattanaik)) * yDPattanaik)
        referenceOutput[o + 2] = Float32(cpow(Float64(b1 / yLuminance), Float64(gammaPattanaik)) * yDPattanaik)
        referenceOutput[o + 3] = input[o + 3]
    end

    error = 0.0f0
    for k in 1:n
        error += referenceOutput[k] - output[k]
    end
    error = error / Float32(height * width)

    if error > 0.000001f0
        println("FAIL with normalized error: ", @sprintf("%g", error))
        exit(1)
    else
        println("PASS")
    end
end

main(ARGS)
