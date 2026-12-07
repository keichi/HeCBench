# medianfilter: 3x3 RGB median filter (per-channel bisection over 256 levels).
# Ported from medianfilter-cuda. Usage: julia --project=../jacc-common main.jl <image file> <repeat>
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

# The CUDA kernel stages a (16 + 2) x (4 + 2) apron tile of the image in
# __shared__ memory (zeros outside the image) with __syncthreads. Without
# block-shared memory each work item reads its 3 x 3 neighbourhood from
# global memory (zero outside the image) and relies on the cache for reuse.
@inline function pixel(src, x::Int32, y::Int32, w::Int32, h::Int32)
    (x >= Int32(0) && x < w && y >= Int32(0) && y < h) ? (@inbounds src[y * w + x + Int32(1)]) : UInt32(0)
end

@inline function median3x3(src, x::Int32, y::Int32, w::Int32, h::Int32)
    Base.Cartesian.@nexprs 3 r -> Base.Cartesian.@nexprs 3 c -> (p_r_c = pixel(src, x + Int32(c - 2), y + Int32(r - 2), w, h))
    e0 = e1 = e2 = 128.0f0  # fMedianEstimate
    lo0 = lo1 = lo2 = 0.0f0
    hi0 = hi1 = hi2 = 255.0f0
    for _ in 1:8
        n0 = n1 = n2 = UInt32(0)
        Base.Cartesian.@nexprs 3 r -> Base.Cartesian.@nexprs 3 c -> begin
            n0 += UInt32(e0 < Float32(p_r_c & 0xff))
            n1 += UInt32(e1 < Float32((p_r_c >> 8) & 0xff))
            n2 += UInt32(e2 < Float32((p_r_c >> 16) & 0xff))
        end
        n0 > 4 ? (lo0 = e0) : (hi0 = e0)
        n1 > 4 ? (lo1 = e1) : (hi1 = e1)
        n2 > 4 ? (lo2 = e2) : (hi2 = e2)
        e0 = 0.5f0 * (hi0 + lo0)
        e1 = 0.5f0 * (hi1 + lo1)
        e2 = 0.5f0 * (hi2 + lo2)
    end
    # (unsigned int)(e + 0.5f): e is in [0, 255]
    packed = UInt32(0x000000FF) & unsafe_trunc(UInt32, e0 + 0.5f0)
    packed |= UInt32(0x0000FF00) & (unsafe_trunc(UInt32, e1 + 0.5f0) << 8)
    packed |= UInt32(0x00FF0000) & (unsafe_trunc(UInt32, e2 + 0.5f0) << 16)
    return packed
end

@inline function ck_median(i, src, dst, w::Int32, h::Int32)
    y, x = divrem((i - 1) % Int32, w)
    @inbounds dst[i] = median3x3(src, x, y, w, h)
    return nothing
end

function median_filter_gpu(uiInput, uiOutput, d_in, d_out, w, h)
    copyto!(d_in, uiInput)
    time = elapsed_ns() do
        JACC.parallel_for(range = w * h, f = ck_median, args = (d_in, d_out, Int32(w), Int32(h)),
                          sync = false, shmem_size = 0)
    end
    copyto!(uiOutput, d_out)
    return time
end

# MedianFilterHost.cpp: the same bisection, serially over the image.
function median_filter_host(input, output, w, h)
    for y in Int32(0):Int32(h - 1), x in Int32(0):Int32(w - 1)
        output[y * w + x + 1] = median3x3(input, x, y, Int32(w), Int32(h))
    end
end

# shrCompareuit -> compareDataAsFloatThreshold
function compare_uit(reference, data, epsilon, threshold)
    max_error = max(Float32(epsilon), 1.0f-3)
    error_count = 0
    for i in eachindex(reference)
        diff = abs(Float32(reference[i]) - Float32(data[i]))
        diff < max_error || (error_count += 1)
    end
    if error_count != 0
        @printf("\n    %.2f(%%) of bytes mismatched (count=%d)\n", Float32(error_count * 100) / Float32(length(reference)), error_count)
    end
    return length(reference) * threshold > error_count
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <image file> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    path = args[1]
    iCycles = parse(Int, args[2])
    uiMaxImageWidth = 3840
    uiMaxImageHeight = 2161

    loaded = load_ppm4ub(path)
    w, h = loaded === nothing ? (0, 0) : (loaded[2], loaded[3])
    @printf("Image File\t = %s\nImage Dimensions = %u w x %u h x %lu bpp\n\n", path, w, h, 32)
    loaded === nothing && exit(1)
    uiInput = loaded[1]
    if w > uiMaxImageWidth || h > uiMaxImageHeight
        @printf("Error: Image Dimensions exceed the maximum values\n")
        exit(1)
    end

    uiOutput = Vector{UInt32}(undef, w * h)
    d_in = JACC.zeros(UInt32, w * h)
    d_out = JACC.zeros(UInt32, w * h)

    # Warmup call
    median_filter_gpu(uiInput, uiOutput, d_in, d_out, w, h)

    time = 0.0
    @printf("\nRunning MedianFilterGPU for %d cycles...\n\n", iCycles)
    for _ in 1:iCycles
        time += median_filter_gpu(uiInput, uiOutput, d_in, d_out, w, h)
    end
    @printf("Average kernel execution time: %f (s)\n\n", (time * 1e-9) / iCycles)

    uiGolden = Vector{UInt32}(undef, w * h)
    median_filter_host(uiInput, uiGolden, w, h)

    # Allow variance of 1 GV in up to 0.01% of pixels
    @printf("Comparing GPU Result to CPU Result...\n")
    bMatch = compare_uit(uiGolden, uiOutput, 1.0f0, 0.0001f0)
    @printf("\nGPU Result %s CPU Result within tolerance...\n", bMatch ? "matches" : "DOESN'T match")
    println(bMatch ? "PASS" : "FAIL")
    exit(bMatch ? 0 : 1)
end

main(ARGS)
