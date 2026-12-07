# cbsfil: cubic B-spline prefilter of a 2D image (rows, then columns).
# Ported from cbsfil-omp. Usage: julia --project=../jacc-common main.jl <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const POLE = sqrt(3.0f0) - 2.0f0  # pole for cubic b-spline

# The original walks a float pointer with a byte step; here `c` is a 1-based
# element index into `img` and `step` an element stride.
@inline function InitialCausalCoefficient(img, c::Int32, DataLength::Int32, step::Int32)
    Horizon = Int32(12) < DataLength ? Int32(12) : DataLength
    # this initialization corresponds to clamping boundaries
    zn = POLE
    @inbounds Sum = img[c]
    for _ in Int32(0):(Horizon - Int32(1))
        @inbounds Sum += zn * img[c]
        zn *= POLE
        c += step
    end
    return Sum
end

@inline InitialAntiCausalCoefficient(img, c::Int32) = @inbounds (POLE / (POLE - 1.0f0)) * img[c]

# Shared by the device kernels and the CPU reference (reference.h is the same code).
@inline function ConvertToInterpolationCoefficients(img, coeffs::Int32, DataLength::Int32, step::Int32)
    # compute the overall gain
    Lambda = (1.0f0 - POLE) * (1.0f0 - 1.0f0 / POLE)

    # causal initialization
    c = coeffs
    previous_c = Lambda * InitialCausalCoefficient(img, c, DataLength, step)
    @inbounds img[c] = previous_c
    # causal recursion
    for _ in Int32(1):(DataLength - Int32(1))
        c += step
        @inbounds previous_c = Lambda * img[c] + POLE * previous_c
        @inbounds img[c] = previous_c
    end
    # anticausal initialization
    previous_c = InitialAntiCausalCoefficient(img, c)
    @inbounds img[c] = previous_c
    # anticausal recursion
    for _ in (DataLength - Int32(2)):Int32(-1):Int32(0)
        c -= step
        @inbounds previous_c = POLE * (previous_c - img[c])
        @inbounds img[c] = previous_c
    end
    return nothing
end

# process lines horizontally (one work item per row)
@inline function toCoef2DX_kernel(i, image, width::Int32, height::Int32)
    y = (i - 1) % Int32
    ConvertToInterpolationCoefficients(image, y * width + Int32(1), width, Int32(1))
end

# process lines vertically (one work item per column)
@inline function toCoef2DY_kernel(i, image, width::Int32, height::Int32)
    x = (i - 1) % Int32
    ConvertToInterpolationCoefficients(image, x + Int32(1), height, width)
end

# The original's block sizes (16 threads for 10000-pixel lines) are kept. JACC
# reserves the maximum dynamic shared memory per block by default, which with
# 16-thread blocks leaves one block per SM; shmem_size = 0 avoids that (the
# pair went from 2.05x to 0.88x of the CUDA time).
function toCoef2D!(image, numThreadsX, numThreadsY, width::Int32, height::Int32; sync = false)
    JACC.parallel_for(range = Int(height), f = toCoef2DX_kernel, args = (image, width, height),
                      threads = numThreadsX, shmem_size = 0, sync = false)
    JACC.parallel_for(range = Int(width), f = toCoef2DY_kernel, args = (image, width, height),
                      threads = numThreadsY, shmem_size = 0, sync = sync)
end

function toCoef2D_ref!(image, width::Int32, height::Int32)
    for y in Int32(0):(height - Int32(1))
        ConvertToInterpolationCoefficients(image, y * width + Int32(1), width, Int32(1))
    end
    for x in Int32(0):(width - Int32(1))
        ConvertToInterpolationCoefficients(image, x + Int32(1), height, width)
    end
end

function PowTwoDivider(n)
    n == 0 && return 0
    divider = 1
    while (n & divider) == 0
        divider <<= 1
    end
    return divider
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <width> <height> <repeat>")
        exit(1)
    end
    width = parse(Int32, args[1])
    height = parse(Int32, args[2])
    repeat = parse(Int, args[3])
    numPix = Int(width) * Int(height)

    # image with random values
    gen = MT19937(123)
    d = NormalFloat()
    image = Vector{Float32}(undef, numPix)
    for k in 1:numPix  # row-major, as the original's h/w loops
        image[k] = d(gen)
    end
    image_ref = copy(image)

    numThreadsX = min(PowTwoDivider(height), 64)
    numThreadsY = min(PowTwoDivider(width), 64)

    d_image = JACC.array(image)
    toCoef2D!(d_image, numThreadsX, numThreadsY, width, height; sync = true)
    image = Array(d_image)

    toCoef2D_ref!(image_ref, width, height)

    ok = true
    for k in 1:numPix
        if abs(image_ref[k] - image[k]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    # the verification launch above is the JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            toCoef2D!(d_image, numThreadsX, numThreadsY, width, height)
        end
    end
    @printf("Average kernel execution time %f (s)\n", t * 1e-9 / repeat)
end

main(ARGS)
