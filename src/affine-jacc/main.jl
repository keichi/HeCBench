# affine: affine transformation (rotate + scale) of a 512x512 16-bit image with
# bilinear interpolation. Ported from affine-cuda.
# Usage: julia --project=../jacc-common main.jl <input image> <output image> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const X_SIZE = Int32(512)
const Y_SIZE = Int32(512)
const PI = 3.14159265359f0
const WHITE = UInt16(1)

# The coefficients depend only on constants: nvcc folds them at compile time,
# so compute them once on the host (per-item sin/cos and divisions were 2x).
function affine_coeffs()
    lx_rot = 30.0f0
    ly_rot = 0.0f0
    lx_expan = 0.5f0
    ly_expan = 0.5f0
    lx_move = Int32(0)
    ly_move = Int32(0)

    # forward affine transformation
    a00 = lx_expan * cos(lx_rot * PI / 180.0f0)
    a01 = ly_expan * sin(ly_rot * PI / 180.0f0)
    a10 = lx_expan * sin(lx_rot * PI / 180.0f0)
    a11 = ly_expan * cos(ly_rot * PI / 180.0f0)
    beta0 = Float32(lx_move)
    beta1 = Float32(ly_move)

    # determination of inverse affine transformation
    det = (a00 * a11) - (a01 * a10)
    if det == 0.0f0
        i00, i01, i10, i11 = 1.0f0, 0.0f0, 0.0f0, 1.0f0
        ib0, ib1 = -beta0, -beta1
    else
        i00 = a11 / det
        i01 = -a01 / det
        i10 = -a10 / det
        i11 = a00 / det
        ib0 = -i00 * beta0 - i01 * beta1
        ib1 = -i10 * beta0 - i11 * beta1
    end
    return (i00, i01, i10, i11, ib0, ib1)
end
const COEFFS = affine_coeffs()

# One output pixel; shared by the kernel and the CPU reference.
@inline function affine_pixel(x::Int32, y::Int32, src)
    i00, i01, i10, i11, ib0, ib1 = COEFFS

    x_new = ib0 + i00 * (x - X_SIZE / 2.0f0) + i01 * (y - Y_SIZE / 2.0f0) + X_SIZE / 2.0f0
    y_new = ib1 + i10 * (x - X_SIZE / 2.0f0) + i11 * (y - Y_SIZE / 2.0f0) + Y_SIZE / 2.0f0

    m = unsafe_trunc(Int32, floor(x_new))
    n = unsafe_trunc(Int32, floor(y_new))

    x_frac = x_new - m
    y_frac = y_new - n

    @inbounds if (m >= 0) && (m + 1 < X_SIZE) && (n >= 0) && (n + 1 < Y_SIZE)
        gray_new = (1.0f0 - y_frac) * ((1.0f0 - x_frac) * src[n * X_SIZE + m + 1] + x_frac * src[n * X_SIZE + m + 2]) +
                   y_frac * ((1.0f0 - x_frac) * src[(n + 1) * X_SIZE + m + 1] + x_frac * src[(n + 1) * X_SIZE + m + 2])
        return unsafe_trunc(Int32, gray_new) % UInt16
    elseif ((m + 1 == X_SIZE) && (n >= 0) && (n < Y_SIZE)) || ((n + 1 == Y_SIZE) && (m >= 0) && (m < X_SIZE))
        return src[n * X_SIZE + m + 1]
    else
        return WHITE
    end
end

# Each run of 256 items covers one 16x16 block of the original's 2D grid
# (the rotated reads then hit the cache as in CUDA).
@inline function affine_kernel(i, src, dst)
    i0 = (i - 1) % Int32
    blk, t = i0 >> 8, i0 & Int32(255)
    x = (blk & Int32(X_SIZE ÷ 16 - 1)) << 4 + (t & Int32(15))
    y = (blk >> 5) << 4 + (t >> 4)
    @inbounds dst[y * X_SIZE + x + 1] = affine_pixel(x, y, src)
    return nothing
end

function affine_reference(src, dst)
    for y in Int32(0):(Y_SIZE - Int32(1)), x in Int32(0):(X_SIZE - Int32(1))
        dst[y * X_SIZE + x + 1] = affine_pixel(x, y, src)
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <input image> <output image> <iterations>\n", PROGRAM_FILE)
        exit(255)
    end
    npix = Int(X_SIZE) * Int(Y_SIZE)
    input_image = zeros(UInt16, npix)
    output_image = Vector{UInt16}(undef, npix)
    output_image_ref = Vector{UInt16}(undef, npix)

    println("Reading input image...")
    if !isfile(args[1])
        @printf("Error: Unable to open input image file %s!\n", args[1])
        exit(1)
    end
    @printf("\n")
    @printf("   Reading RAW Image\n")
    bytes = read(args[1])
    items_read = length(bytes) >= sizeof(input_image) ? 1 : 0  # fread(buf, size, 1, f)
    copyto!(input_image, reinterpret(UInt16, bytes[1:min(length(bytes), sizeof(input_image)) & ~1]))
    @printf("   Bytes read = %d\n\n", items_read * sizeof(input_image))

    iterations = parse(Int32, args[3])

    d_input_image = JACC.array(input_image)
    d_output_image = JACC.array(UInt16, npix)

    launch() = JACC.parallel_for(range = npix, f = affine_kernel, args = (d_input_image, d_output_image),
                                 threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none)

    t = elapsed_ns() do
        for _ in 1:iterations
            launch()
        end
    end
    @printf("   Average kernel execution time %s (s)\n",
            Printf.format(Printf.Format("%g"), (t * 1.0f-9) / iterations))

    copyto!(output_image, d_output_image)

    # verify
    affine_reference(input_image, output_image_ref)
    max_error = 0
    for i in 1:npix
        max_error = max(max_error, abs(Int(output_image[i]) - Int(output_image_ref[i])))
    end
    @printf("   Max output error is %d\n\n", max_error)

    @printf("   Writing RAW Image\n")
    items_written = try
        write(args[2], output_image) == sizeof(output_image) ? 1 : 0
    catch
        @printf("Error: Unable to write  image file %s!\n", args[2])
        exit(1)
    end
    @printf("   Bytes written = %d\n\n", items_written * sizeof(output_image))
end

main(ARGS)
