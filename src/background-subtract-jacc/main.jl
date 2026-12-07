# background-subtract: adaptive background subtraction over a stream of random frames.
# Ported from background-subtract-omp.
# Usage: julia --project=../jacc-common main.jl <image width> <image height> <merge> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256

# Implicit double/float -> unsigned char conversion: truncate toward zero
# (through int, as x86 does). The same function is used in the kernels and the
# CPU reference, and Julia does not contract to FMA, so both round identically.
@inline to_uchar(x) = unsafe_trunc(Int32, x) % UInt8
@inline fmaxf(a::Float32, b::Float32) = a > b ? a : (isnan(b) ? a : b)

@inline function findMovingPixels(i, Img, Img1, Img2, Tn, Mp)
    @inbounds begin
        im = Int32(Img[i])
        tn = Int32(Tn[i])
        if abs(im - Int32(Img1[i])) > tn || abs(im - Int32(Img2[i])) > tn
            Mp[i] = 0xff
        else
            Mp[i] = 0x00
        end
    end
    return nothing
end

# alpha = 0.92
@inline function updateBackground(i, Img, Mp, Bn)
    @inbounds if Mp[i] == 0x00
        Bn[i] = to_uchar(0.92 * Int32(Bn[i]) + 0.08 * Int32(Img[i]))
    end
    return nothing
end

# alpha = 0.92, c = 3
@inline function updateThreshold(i, Img, Mp, Bn, Tn)
    @inbounds if Mp[i] == 0x00
        th = Float32(0.92 * Int32(Tn[i]) + 0.24 * (Int32(Img[i]) - Int32(Bn[i])))
        Tn[i] = to_uchar(fmaxf(th, 20.0f0))
    end
    return nothing
end

# merge three kernels into a single kernel (also the CPU reference, reference.h)
@inline function merge_point(i, Img, Img1, Img2, Tn, Bn)
    @inbounds begin
        im = Int32(Img[i])
        tn = Int32(Tn[i])
        if abs(im - Int32(Img1[i])) <= tn && abs(im - Int32(Img2[i])) <= tn
            # update background
            bn = to_uchar(0.92 * Int32(Bn[i]) + 0.08 * im)
            Bn[i] = bn

            # update threshold
            th = Float32(0.92 * tn + 0.24 * (im - Int32(bn)))
            Tn[i] = to_uchar(fmaxf(th, 20.0f0))
        end
    end
    return nothing
end

merge_kernel(i, Img, Img1, Img2, Tn, Bn) = merge_point(i, Img, Img1, Img2, Tn, Bn)

function merge_ref(imgSize, Img, Img1, Img2, Tn, Bn)
    for i in 1:imgSize
        merge_point(i, Img, Img1, Img2, Tn, Bn)
    end
end

function launch(imgSize, merged, d_Img, d_Img1, d_Img2, d_Tn, d_Bn, d_Mp)
    if merged != 0
        JACC.parallel_for(range = imgSize, f = merge_kernel, args = (d_Img, d_Img1, d_Img2, d_Tn, d_Bn),
                          threads = BLOCK_SIZE, shmem_size = 0, sync = false)
    else
        JACC.parallel_for(range = imgSize, f = findMovingPixels, args = (d_Img, d_Img1, d_Img2, d_Tn, d_Mp),
                          threads = BLOCK_SIZE, shmem_size = 0, sync = false)
        JACC.parallel_for(range = imgSize, f = updateBackground, args = (d_Img, d_Mp, d_Bn),
                          threads = BLOCK_SIZE, shmem_size = 0, sync = false)
        JACC.parallel_for(range = imgSize, f = updateThreshold, args = (d_Img, d_Mp, d_Bn, d_Tn),
                          threads = BLOCK_SIZE, shmem_size = 0, sync = false)
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <image width> <image height> <merge> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end

    width = parse(Int32, args[1])
    height = parse(Int32, args[2])
    merged = parse(Int32, args[3])
    repeat = parse(Int, args[4])

    imgSize = Int(width * height)
    Img = zeros(UInt8, imgSize)
    Img1 = zeros(UInt8, imgSize)
    Img2 = zeros(UInt8, imgSize)
    Bn = Vector{UInt8}(undef, imgSize)
    Tn = Vector{UInt8}(undef, imgSize)

    d_Img = JACC.zeros(UInt8, imgSize)
    d_Img1 = JACC.zeros(UInt8, imgSize)
    d_Img2 = JACC.zeros(UInt8, imgSize)
    d_Mp = JACC.zeros(UInt8, imgSize)

    generator = MT19937(123)
    for j in 1:imgSize
        Bn[j] = uniform_int(generator, 0, 255) % UInt8
        Tn[j] = 128
    end
    Bn_ref = copy(Bn)
    Tn_ref = copy(Tn)

    d_Bn = JACC.array(Bn)
    d_Tn = JACC.array(Tn)

    # JIT warm-up of the selected kernels on scratch state (they update Tn/Bn in place)
    s_Tn = JACC.array(Tn)
    s_Bn = JACC.array(Bn)
    launch(imgSize, merged, d_Img, d_Img1, d_Img2, s_Tn, s_Bn, d_Mp)
    JACC.synchronize()
    s_Tn = s_Bn = nothing

    time = 0
    for i in 0:(repeat - 1)
        for j in 1:imgSize
            Img[j] = uniform_int(generator, 0, 255) % UInt8
        end
        copyto!(d_Img, Img)

        # Time t   : Image   | Image1   | Image2
        # Time t+1 : Image2  | Image    | Image1
        # Time t+2 : Image1  | Image2   | Image
        d_Img, d_Img1, d_Img2 = d_Img2, d_Img, d_Img1
        Img, Img1, Img2 = Img2, Img, Img1

        if i >= 2
            time += elapsed_ns() do
                launch(imgSize, merged, d_Img, d_Img1, d_Img2, d_Tn, d_Bn, d_Mp)
            end
            merge_ref(imgSize, Img, Img1, Img2, Tn_ref, Bn_ref)
        end
    end

    kernel_time = (repeat <= 2) ? 0.0f0 : (time * 1.0f-3) / (repeat - 2)
    @printf("Average kernel execution time: %f (us)\n", kernel_time)

    Tn = Array(d_Tn)
    Bn = Array(d_Bn)

    # verification
    max_error = 0
    for i in 1:imgSize
        e = abs(Int(Tn[i]) - Int(Tn_ref[i]))
        e > max_error && (max_error = e)
    end
    for i in 1:imgSize
        e = abs(Int(Bn[i]) - Int(Bn_ref[i]))
        e > max_error && (max_error = e)
    end
    @printf("Max error is %d\n", max_error)
    println(max_error != 0 ? "FAIL" : "PASS")
end

main(ARGS)
