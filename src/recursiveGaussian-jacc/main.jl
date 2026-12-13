# recursiveGaussian: recursive (IIR) Gaussian blur of an RGBA image: a column
# filter pass, a transpose, a second column pass and a transpose back.
# Ported from recursiveGaussian-omp / -cuda. Usage: main.jl <path to image> <repeat>
# The CUDA transpose stages a 16x16 tile in shared memory only as a cache:
# here each work item copies one pixel straight from global memory.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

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

cexp(x::Float32) = Float32(ccall((:exp, "libm.so.6"), Float64, (Float64,), Float64(x)))  # C exp() on a float

struct GaussParms
    a0::Float32; a1::Float32; a2::Float32; a3::Float32
    b1::Float32; b2::Float32; coefp::Float32; coefn::Float32
end

# PreProcessGaussParms for iOrder = 0 (the only order main uses)
function preprocess_gauss_parms(fSigma::Float32)
    alpha = 1.695f0 / fSigma
    ema = cexp(-alpha)
    ema2 = cexp(-2.0f0 * alpha)
    b1 = -2.0f0 * ema
    b2 = ema2
    k = (1.0f0 - ema) * (1.0f0 - ema) / (1.0f0 + (2.0f0 * alpha * ema) - ema2)
    a0 = k
    a1 = k * (alpha - 1.0f0) * ema
    a2 = k * (alpha + 1.0f0) * ema
    a3 = -k * ema2
    coefp = (a0 + a1) / (1.0f0 + b1 + b2)
    coefn = (a2 + a3) / (1.0f0 + b1 + b2)
    return GaussParms(a0, a1, a2, a3, b1, b2, coefp, coefn)
end

# ---- device ----

@inline rgba_float4(c::UInt32) = (Float32(c & 0xff), Float32((c >> 8) & 0xff),
                                 Float32((c >> 16) & 0xff), Float32((c >> 24) & 0xff))

# (unsigned int)x on the GPU saturates negative values to 0
@inline f2u(x::Float32) = x < 0.0f0 ? UInt32(0) : unsafe_trunc(UInt32, x)

@inline function rgba_uint(c)
    p = UInt32(0x000000FF) & f2u(c[1])
    p |= UInt32(0x0000FF00) & (f2u(c[2]) << 8)
    p |= UInt32(0x00FF0000) & (f2u(c[3]) << 16)
    p |= 0xFF000000 & (f2u(c[4]) << 24)
    return p
end

@inline mul4(a, s) = (a[1] * s, a[2] * s, a[3] * s, a[4] * s)
@inline add4(a, b) = (a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])
@inline sub4(a, b) = (a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4])

# RecursiveRGBA (CLAMP_TO_EDGE): one work item per image column
@inline function recursive_rgba(i, din, dout, w::Int32, h::Int32, p::GaussParms)
    X = (i - 1) % Int32 + Int32(1)
    @inbounds begin
        xp = rgba_float4(din[X])
        yb = mul4(xp, p.coefp)
        yp = yb
        for Y in Int32(0):h-Int32(1)
            xc = rgba_float4(din[Y * w + X])
            yc = sub4(sub4(add4(mul4(xc, p.a0), mul4(xp, p.a1)), mul4(yp, p.b1)), mul4(yb, p.b2))
            dout[Y * w + X] = rgba_uint(yc)
            xp = xc
            yb = yp
            yp = yc
        end
        xn = rgba_float4(din[(h - Int32(1)) * w + X])
        xa = xn
        yn = mul4(xn, p.coefn)
        ya = yn
        for Y in h-Int32(1):Int32(-1):Int32(0)
            xc = rgba_float4(din[Y * w + X])
            yc = sub4(sub4(add4(mul4(xn, p.a2), mul4(xa, p.a3)), mul4(yn, p.b1)), mul4(ya, p.b2))
            xa = xn
            xn = xc
            ya = yn
            yn = yc
            dout[Y * w + X] = rgba_uint(add4(rgba_float4(dout[Y * w + X]), yc))
        end
    end
    return nothing
end

# Transpose: in is w x h (row-major), out is h x w; one work item per output pixel
@inline function transpose_kernel(i, din, dout, w::Int32, h::Int32)
    y, x = divrem((i - 1) % Int32, h)  # out row y (< w), column x (< h)
    @inbounds dout[y * h + x + Int32(1)] = din[x * w + y + Int32(1)]
    return nothing
end

function gpu_gaussian_filter_rgba!(uiOutput, uiInput, d_in, d_tmp, d_out, w, h, p)
    copyto!(d_in, uiInput)
    W, H = Int32(w), Int32(h)
    t = elapsed_ns() do
        JACC.parallel_for(range = w, f = recursive_rgba, args = (d_in, d_tmp, W, H, p),
                          threads = 256, sync = false, shmem_size = 0)
        JACC.parallel_for(range = w * h, f = transpose_kernel, args = (d_tmp, d_out, W, H),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = h, f = recursive_rgba, args = (d_out, d_tmp, H, W, p),
                          threads = 256, sync = false, shmem_size = 0)
        JACC.parallel_for(range = w * h, f = transpose_kernel, args = (d_tmp, d_out, H, W),
                          sync = false, shmem_size = 0)
    end
    copyto!(uiOutput, d_out)
    return Float64(t)
end

# ---- host reference (RecursiveGaussianHost.cpp) ----

function host_float4(c::UInt32)
    return Float32[c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, (c >> 24) & 0xff]
end

function host_uint(rgba::Vector{Float32})
    for i in 1:4
        rgba[i] < 0.0f0 && (rgba[i] = 0.0f0)
    end
    p = 0x000000FF & unsafe_trunc(UInt32, rgba[1])
    p |= 0x0000FF00 & (unsafe_trunc(UInt32, rgba[2]) << 8)
    p |= 0x00FF0000 & (unsafe_trunc(UInt32, rgba[3]) << 16)
    p |= 0xFF000000 & (unsafe_trunc(UInt32, rgba[4]) << 24)
    return p
end

function transpose_host!(dout, din, w, h)
    for Y in 0:h-1, X in 0:w-1
        dout[X*h+Y+1] = din[Y*w+X+1]
    end
end

function recursive_host!(din, dout, w, h, p::GaussParms)
    (; a0, a1, a2, a3, b1, b2, coefp, coefn) = p
    yc = zeros(Float32, 4)
    for X in 0:w-1
        xp = host_float4(din[X+1])
        yb = [xp[i] * coefp for i in 1:4]
        yp = copy(yb)
        for Y in 0:h-1
            off = Y * w + X + 1
            xc = host_float4(din[off])
            for i in 1:4
                yc[i] = (a0 * xc[i]) + (a1 * xp[i]) - (b1 * yp[i]) - (b2 * yb[i])
            end
            dout[off] = host_uint(copy(yc))
            for i in 1:4
                xp[i] = xc[i]; yb[i] = yp[i]; yp[i] = yc[i]
            end
        end
        xn = host_float4(din[(h-1)*w+X+1])
        xa = copy(xn)
        yn = [xn[i] * coefn for i in 1:4]
        ya = copy(yn)
        for Y in h-1:-1:0
            off = Y * w + X + 1
            xc = host_float4(din[off])
            for i in 1:4
                yc[i] = (a2 * xn[i]) + (a3 * xa[i]) - (b1 * yn[i]) - (b2 * ya[i])
            end
            for i in 1:4
                xa[i] = xn[i]; xn[i] = xc[i]; ya[i] = yn[i]; yn[i] = yc[i]
            end
            fTemp = host_float4(dout[off])
            for i in 1:4
                fTemp[i] += yc[i]
            end
            dout[off] = host_uint(fTemp)
        end
    end
end

function host_recursive_gaussian_rgba!(input, tmp, output, w, h, p)
    recursive_host!(input, tmp, w, h, p)
    transpose_host!(output, tmp, w, h)
    recursive_host!(output, tmp, h, w, p)
    transpose_host!(output, tmp, h, w)
end

# shrCompareuit -> compareDataAsFloatThreshold (boxfilter-sycl/shrUtils.cpp)
function compare_uint_threshold(reference, data, epsilon::Float32, threshold::Float32)
    max_error = max(epsilon, 1.0f-3)  # MIN_EPSILON_ERROR
    error_count = 0
    for i in eachindex(reference)
        diff = abs(Float32(reference[i]) - Float32(data[i]))
        diff < max_error || (error_count += 1)
    end
    len = length(reference)
    if error_count > 0
        @printf("\n    %.2f(%%) of bytes mismatched (count=%d)\n", Float32(error_count) * 100 / Float32(len), error_count)
    end
    return len * threshold > error_count
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <path to image> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    fSigma = 10.0f0
    uiMaxImageWidth = 1920
    uiMaxImageHeight = 1080
    loaded = load_ppm4ub(args[1])
    w, h = loaded === nothing ? (0, 0) : (loaded[2], loaded[3])
    @printf("Image Width = %i, Height = %i, bpp = %lu\n\n", w, h, 32)
    status = loaded !== nothing
    if w > uiMaxImageWidth || h > uiMaxImageHeight
        @printf("Error: Image Dimensions exceed the maximum values")
        status = false
    end
    status || exit(1)
    uiInput = loaded[1]
    iCycles = parse(Int, args[2])

    szBuff = w * h
    uiTemp = zeros(UInt32, szBuff)
    uiOutput = zeros(UInt32, szBuff)
    @printf("Allocate Host Image Buffers...\n")
    d_in = JACC.array(UInt32, szBuff)
    d_tmp = JACC.array(UInt32, szBuff)
    d_out = JACC.array(UInt32, szBuff)

    GP = preprocess_gauss_parms(fSigma)

    # warm-up call (also in the original, untimed)
    gpu_gaussian_filter_rgba!(uiOutput, uiInput, d_in, d_tmp, d_out, w, h, GP)

    @printf("\nRunning GPUGaussianFilterRGBA for %d cycles...\n\n", iCycles)
    time = 0.0
    for _ in 1:iCycles
        time += gpu_gaussian_filter_rgba!(uiOutput, uiInput, d_in, d_tmp, d_out, w, h, GP)
    end
    @printf("Average execution time of kernels: %f (s)\n", (time * Float64(1.0f-9)) / iCycles)

    uiGolden = zeros(UInt32, szBuff)
    host_recursive_gaussian_rgba!(uiInput, uiTemp, uiGolden, w, h, GP)

    @printf("Comparing GPU Result to CPU Result...\n")
    bMatch = compare_uint_threshold(uiGolden, uiOutput, 1.0f0, 0.01f0)
    @printf("\nGPU Result %s CPU Result within tolerance...\n", bMatch ? "matches" : "DOESN'T match")
end

main(ARGS)
