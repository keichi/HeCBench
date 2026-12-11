# distort: barrel distortion of an RGB image. Ported from distort-cuda.
# Usage: julia --project=../jacc-common main.jl <input image width> <input image height>
#   <coefficient of distortion> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct UChar3
    x::UInt8
    y::UInt8
    z::UInt8
end

struct Properties
    K::Float32
    centerX::Float32
    centerY::Float32
    width::Int32
    height::Int32
    thresh::Float32
    xscale::Float32
    yscale::Float32
    xshift::Float32
    yshift::Float32
end

function calc_shift(x1::Float32, x2::Float32, cx::Float32, k::Float32, thresh::Float32)
    x3 = x1 + (x2 - x1) * 0.5f0
    result1 = x1 + ((x1 - cx) * k * ((x1 - cx) * (x1 - cx)))
    result3 = x3 + ((x3 - cx) * k * ((x3 - cx) * (x3 - cx)))

    if result1 > -thresh && result1 < thresh
        return x1
    end
    if result3 < 0
        return calc_shift(x3, x2, cx, k, thresh)
    else
        return calc_shift(x1, x3, cx, k, thresh)
    end
end

# Shared by the kernel and the CPU reference (no muladd, so both round the same way)
@inline function getRadialX(x::Float32, y::Float32, prop::Properties)
    x = (x * prop.xscale + prop.xshift)
    y = (y * prop.yscale + prop.yshift)
    return x + ((x - prop.centerX) * prop.K *
                ((x - prop.centerX) * (x - prop.centerX) + (y - prop.centerY) * (y - prop.centerY)))
end

@inline function getRadialY(x::Float32, y::Float32, prop::Properties)
    x = (x * prop.xscale + prop.xshift)
    y = (y * prop.yscale + prop.yshift)
    return y + ((y - prop.centerY) * prop.K *
                ((x - prop.centerX) * (x - prop.centerX) + (y - prop.centerY) * (y - prop.centerY)))
end

@inline to_uchar(v::Float32) = unsafe_trunc(Int32, v) % UInt8

@inline function sampleImageTest(src, idx0::Float32, idx1::Float32, prop::Properties)
    # out-of-bound check
    if (idx0 < 0) || (idx1 < 0) || (idx0 > Float32(prop.height - Int32(1))) ||
       (idx1 > Float32(prop.width - Int32(1)))
        return UChar3(0x00, 0x00, 0x00)
    end

    idx0_floor = unsafe_trunc(Int32, floor(idx0))
    idx0_ceil = unsafe_trunc(Int32, ceil(idx0))
    idx1_floor = unsafe_trunc(Int32, floor(idx1))
    idx1_ceil = unsafe_trunc(Int32, ceil(idx1))

    @inbounds begin
        s1 = src[(idx0_floor * prop.width) + idx1_floor + 1]
        s2 = src[(idx0_floor * prop.width) + idx1_ceil + 1]
        s3 = src[(idx0_ceil * prop.width) + idx1_ceil + 1]
        s4 = src[(idx0_ceil * prop.width) + idx1_floor + 1]
    end

    x = idx0 - Float32(idx0_floor)
    y = idx1 - Float32(idx1_floor)

    rx = Float32(s1.x) * (1.0f0 - x) * (1.0f0 - y) + Float32(s2.x) * (1.0f0 - x) * y +
         Float32(s3.x) * x * y + Float32(s4.x) * x * (1.0f0 - y)
    ry = Float32(s1.y) * (1.0f0 - x) * (1.0f0 - y) + Float32(s2.y) * (1.0f0 - x) * y +
         Float32(s3.y) * x * y + Float32(s4.y) * x * (1.0f0 - y)
    rz = Float32(s1.z) * (1.0f0 - x) * (1.0f0 - y) + Float32(s2.z) * (1.0f0 - x) * y +
         Float32(s3.z) * x * y + Float32(s4.z) * x * (1.0f0 - y)
    return UChar3(to_uchar(rx), to_uchar(ry), to_uchar(rz))
end

@inline function distort_pixel(src, prop::Properties, h::Int32, w::Int32)
    x = getRadialX(Float32(w), Float32(h), prop)
    y = getRadialY(Float32(w), Float32(h), prop)
    return sampleImageTest(src, y, x, prop)
end

@inline function barrel_distort(i, src, dst, prop::Properties)
    h, w = divrem((i - 1) % Int32, prop.width)
    @inbounds dst[i] = distort_pixel(src, prop, h, w)
    return nothing
end

function reference(src, dst, prop::Properties)
    for h in Int32(0):prop.height - Int32(1), w in Int32(0):prop.width - Int32(1)
        dst[(h * prop.width) + w + 1] = distort_pixel(src, prop, h, w)
    end
end

function main(args)
    if length(args) != 4
        print("Usage: ", PROGRAM_FILE,
              "<input image width> <input image height> <coefficient of distortion> <repeat>\n")
        return 1
    end

    width = parse(Int32, args[1])
    height = parse(Int32, args[2])
    K = Float32(parse(Float64, args[3]))
    repeat = parse(Int, args[4])

    centerX = Float32(width ÷ Int32(2))
    centerY = Float32(height ÷ Int32(2))
    thresh = 1.0f0

    xshift = calc_shift(0.0f0, centerX - 1.0f0, centerX, K, thresh)
    newcenterX = Float32(width) - centerX
    xshift_2 = calc_shift(0.0f0, newcenterX - 1.0f0, newcenterX, K, thresh)

    yshift = calc_shift(0.0f0, centerY - 1.0f0, centerY, K, thresh)
    newcenterY = Float32(height) - centerY
    yshift_2 = calc_shift(0.0f0, newcenterY - 1.0f0, newcenterY, K, thresh)

    xscale = (Float32(width) - xshift - xshift_2) / Float32(width)
    yscale = (Float32(height) - yshift - yshift_2) / Float32(height)

    prop = Properties(K, centerX, centerY, width, height, thresh, xscale, yscale, xshift, yshift)

    imageSize = Int(height) * Int(width)

    h_src = Vector{UChar3}(undef, imageSize)
    h_dst = Vector{UChar3}(undef, imageSize)
    r_dst = Vector{UChar3}(undef, imageSize)

    g = CRand(123)
    for i in 1:imageSize
        # make_uchar3(rand() % 256, ...): nvcc evaluates the arguments right to left
        z = UInt8(crand(g) % 256)
        y = UInt8(crand(g) % 256)
        x = UInt8(crand(g) % 256)
        h_src[i] = UChar3(x, y, z)
    end

    d_src = JACC.array(h_src)
    d_dst = JACC.array(UChar3, imageSize)

    # JIT warm-up
    JACC.parallel_for(range = imageSize, f = barrel_distort, args = (d_src, d_dst, prop), shmem_size = 0)

    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = imageSize, f = barrel_distort, args = (d_src, d_dst, prop),
                              sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (time * 1.0f-6) / repeat)

    copyto!(h_dst, d_dst)

    # verify
    ex = 0; ey = 0; ez = 0
    reference(h_src, r_dst, prop)
    for i in 1:imageSize
        ex = max(abs(Int(h_dst[i].x) - Int(r_dst[i].x)), ex)
        ey = max(abs(Int(h_dst[i].y) - Int(r_dst[i].y)), ey)
        ez = max(abs(Int(h_dst[i].z) - Int(r_dst[i].z)), ez)
    end

    print("Max error of each channel: ", ex, " ", ey, " ", ez, "\n")
    return 0
end

exit(main(ARGS))
