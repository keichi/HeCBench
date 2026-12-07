# boxfilter: separable 2D box filter (radius 10) on an RGBA image: a row
# pass then a column pass with a running sum.
# Ported from boxfilter-cuda. Usage: julia --project=../jacc-common main.jl <PPM image> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RADIUS = 10                                # radius of the 2D box filter mask
const SCALE = 1.0f0 / (2.0f0 * RADIUS + 1.0f0)   # precalculated GV rescaling value

# shrLoadPPM4ub (boxfilter-sycl/shrUtils.cpp): binary P6 image, padded to
# RGBA with A = 0, returned as one UInt32 per pixel (little endian).
function load_ppm4ub(file)
    isfile(file) || (println(stderr, "loadPPM() : Failed to open file: ", file); return nothing)
    open(file, "r") do io
        if !startswith(readline(io), "P6")
            println(stderr, "shrLoadPPM4ub() : Expect 3 channels")
            return nothing
        end
        vals = UInt32[]
        while length(vals) < 3
            line = readline(io)
            startswith(line, "#") && continue
            append!(vals, parse.(UInt32, split(line)))
        end
        w, h = Int(vals[1]), Int(vals[2])
        rgb = read(io, 3 * w * h)
        img = [UInt32(rgb[3i + 1]) | UInt32(rgb[3i + 2]) << 8 | UInt32(rgb[3i + 3]) << 16 for i in 0:(w * h - 1)]
        return img, w, h
    end
end

@inline rgba_float4(c::UInt32) = (Float32(c & 0xff), Float32((c >> 8) & 0xff),
                                 Float32((c >> 16) & 0xff), Float32((c >> 24) & 0xff))

# (unsigned int)(x * fScale); the sums are small non-negative integers
@inline function rgba_uint(s, fScale::Float32)
    p = UInt32(0x000000FF) & unsafe_trunc(UInt32, s[1] * fScale)
    p |= UInt32(0x0000FF00) & (unsafe_trunc(UInt32, s[2] * fScale) << 8)
    p |= UInt32(0x00FF0000) & (unsafe_trunc(UInt32, s[3] * fScale) << 16)
    p |= 0xFF000000 & (unsafe_trunc(UInt32, s[4] * fScale) << 24)
    return p
end

@inline add4(a, b) = (a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])
@inline sub4(a, b) = (a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4])

# The CUDA row kernel loads a row segment plus aprons into __shared__ memory
# (zeros outside the image) and each thread sums 2 * radius + 1 pixels of
# it. Without block-shared memory each work item (one per pixel) sums the
# same pixels, left to right, from global memory (zero outside the image).
@inline function row_kernel(i, src, dst, w::Int32, iRadius::Int32, fScale::Float32)
    y, x = divrem((i - 1) % Int32, w)
    s = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    for k in (x - iRadius):(x + iRadius)
        c = (k >= Int32(0) && k < w) ? (@inbounds src[y * w + k + Int32(1)]) : UInt32(0)
        s = add4(s, rgba_float4(c))
    end
    @inbounds dst[i] = rgba_uint(s, fScale)
    return nothing
end

# col_kernel and the column pass of BoxFilterHost (the host also writes row 0)
@inline function col_pass(src, dst, x, w, h, iRadius, fScale, host::Bool)
    at(y) = y * w + x + 1
    @inbounds begin
        top_color = rgba_float4(src[at(0)])
        bot_color = rgba_float4(src[at(h - 1)])
        f = Float32(iRadius)
        s = (top_color[1] * f, top_color[2] * f, top_color[3] * f, top_color[4] * f)
        for y in 0:iRadius
            y < h && (s = add4(s, rgba_float4(src[at(y)])))
        end
        host && (dst[at(0)] = rgba_uint(s, fScale))
        for y in 1:iRadius
            if y + iRadius < h
                s = sub4(add4(s, rgba_float4(src[at(y + iRadius)])), top_color)
                dst[at(y)] = rgba_uint(s, fScale)
            end
        end
        for y in (iRadius + 1):(h - iRadius - 1)
            if y + iRadius < h && y - iRadius >= 0
                s = sub4(add4(s, rgba_float4(src[at(y + iRadius)])), rgba_float4(src[at(y - iRadius - 1)]))
                dst[at(y)] = rgba_uint(s, fScale)
            end
        end
        for y in (h - iRadius):(h - 1)
            if y - iRadius >= 0
                s = sub4(add4(s, bot_color), rgba_float4(src[at(y - iRadius - 1)]))
                dst[at(y)] = rgba_uint(s, fScale)
            end
        end
    end
    return nothing
end

@inline col_kernel(i, src, dst, w::Int32, h::Int32, iRadius::Int32, fScale::Float32) =
    col_pass(src, dst, (i - 1) % Int32, w, h, iRadius, fScale, false)

function box_filter_gpu(d_in, d_tmp, d_out, w, h, iRadius, fScale, iCycles)
    W, H, R = Int32(w), Int32(h), Int32(iRadius)
    time = elapsed_ns() do
        for _ in 1:iCycles
            JACC.parallel_for(range = w * h, f = row_kernel, args = (d_in, d_tmp, W, R, fScale),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = w, f = col_kernel, args = (d_tmp, d_out, W, H, R, fScale),
                              sync = false, threads = 64, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time %f (us)\n", Float32(time * 1.0f-3) / iCycles)
end

# BoxFilterHost (boxfilter-sycl/reference.cpp): the row pass, then the column pass
function box_filter_host(input, tmp, output, w, h, iRadius, fScale)
    for i in 1:(w * h)
        row_kernel(i, input, tmp, Int32(w), Int32(iRadius), fScale)
    end
    for x in 0:(w - 1)
        col_pass(tmp, output, x, w, h, iRadius, fScale, true)
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage %s <PPM image> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    uiMaxImageWidth = 1920
    uiMaxImageHeight = 1080
    loaded = load_ppm4ub(args[1])
    w, h = loaded === nothing ? (0, 0) : (loaded[2], loaded[3])
    @printf("Image Width = %u, Height = %u, bpp = %u, Mask Radius = %u\n", w, h, 32, RADIUS)
    status = loaded !== nothing
    if w > uiMaxImageWidth || h > uiMaxImageHeight
        @printf("Error: Image Dimensions exceed the maximum values")
        status = false
    end
    status || exit(1)
    uiInput = loaded[1]
    @printf("Using Local Memory for Row Processing\n\n")

    d_in = JACC.array(uiInput)
    d_tmp = JACC.zeros(UInt32, w * h)
    d_out = JACC.zeros(UInt32, w * h)
    iCycles = parse(Int, args[2])

    # JIT warm-up (the original's warm-up call below is timed and printed too)
    JACC.parallel_for(range = w * h, f = row_kernel, args = (d_in, d_tmp, Int32(w), Int32(RADIUS), SCALE), shmem_size = 0)
    JACC.parallel_for(range = w, f = col_kernel, args = (d_tmp, d_out, Int32(w), Int32(h), Int32(RADIUS), SCALE),
                      threads = 64, shmem_size = 0)
    fill!(d_tmp, 0)
    fill!(d_out, 0)

    @printf("Warmup..\n")
    box_filter_gpu(d_in, d_tmp, d_out, w, h, RADIUS, SCALE, iCycles)
    @printf("\nRunning BoxFilterGPU for %d cycles...\n\n", iCycles)
    box_filter_gpu(d_in, d_tmp, d_out, w, h, RADIUS, SCALE, iCycles)
    uiDevOutput = Array(d_out)

    uiTmp = zeros(UInt32, w * h)
    uiHostOutput = zeros(UInt32, w * h)
    box_filter_host(uiInput, uiTmp, uiHostOutput, w, h, RADIUS, SCALE)

    error = false
    start = RADIUS * w
    for i in start:(w * h - start - 1)
        if uiDevOutput[i + 1] != uiHostOutput[i + 1]
            @printf("%ld %08x %08x\n", i, uiDevOutput[i + 1], uiHostOutput[i + 1])
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
