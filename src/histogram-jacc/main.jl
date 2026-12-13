# histogram: 256-bin image histograms (1-channel uchar, 3-of-4-channel uchar4
# and float4) by two-pass privatized atomics.
# Ported from histogram-cuda. Usage: julia --project=../jacc-common main.jl [--i=<timing iterations>]
#   [--entropy=<n>] [--height=<h>] [--width=<w>] [--v]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct uchar4
    x::UInt8
    y::UInt8
    z::UInt8
    w::UInt8
end
struct float4
    x::Float32
    y::Float32
    z::Float32
    w::Float32
end

# DecodePixel / DecodePixelGold
@inline decode(p::UInt8, ::Val{1}) = (UInt32(p),)
@inline decode(p::uchar4, ::Val{3}) = (UInt32(p.x), UInt32(p.y), UInt32(p.z))
@inline decode(p::float4, ::Val{3}) =
    (unsafe_trunc(UInt32, p.x * 256.0f0), unsafe_trunc(UInt32, p.y * 256.0f0), unsafe_trunc(UInt32, p.z * 256.0f0))

const NUM_PARTS = 1024
const NUM_BINS = 256
const NUM_GROUPS = 16 * 16   # grid(16, 16)
const GROUP_SIZE = 32 * 4    # block(32, 4)

@inline function block_coords(k)
    g, t = divrem((k - 1) % Int32, Int32(GROUP_SIZE))
    by, bx = divrem(g, Int32(16))
    ty, tx = divrem(t, Int32(32))
    return g, t, bx * Int32(32) + tx, by * Int32(4) + ty
end

# Template for JACC.shared that reads no memory: the block only zeroes its bins, as CUDA does.
struct ZeroTemplate{N} <: AbstractVector{UInt32} end
Base.size(::ZeroTemplate{N}) where {N} = (N,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = UInt32(0)

# First pass, histogram_smem_atomics: 16x16 blocks of 32x4 threads stride over
# the image; each block bins into its shared histogram (channel c offset by c,
# as CUDA pads it), then stores it to its slice of the partial histograms.
@inline function histogram_smem_atomics(k, in, width::Int32, height::Int32, out, tmpl, ::Val{AC}) where {AC}
    smem = shared_inline(tmpl)  # zeroed per block, synchronised
    g, t, x, y = block_coords(k)
    nx = Int32(16 * 32)
    ny = Int32(16 * 4)
    col = x
    while col < width
        row = y
        while row < height
            @inbounds pixel = in[row * width + col + Int32(1)]
            bins = decode(pixel, Val(AC))
            Base.Cartesian.@nexprs 3 c -> if c <= AC
                @inbounds JACC.@atomic :monotonic smem[Int32((NUM_BINS + 1) * (c - 1) + 1) + bins[c] % Int32] += UInt32(1)
            end
            row += ny
        end
        col += nx
    end
    JACC.sync_workgroup()
    part = g * Int32(NUM_PARTS) + Int32(1)
    i = t
    while i < Int32(NUM_BINS)
        Base.Cartesian.@nexprs 3 c -> if c <= AC
            @inbounds out[part + i + Int32(NUM_BINS * (c - 1))] = smem[i + Int32((NUM_BINS + 1) * (c - 1) + 1)]
        end
        i += Int32(GROUP_SIZE)
    end
    return nothing
end

# First pass, histogram_gmem_atomics: as above, binning into the block's slice
# of the partial histograms in global memory. CUDA zeroes the slice in the
# kernel; here it is zeroed before the launch.
@inline function histogram_gmem_atomics(k, in, width::Int32, height::Int32, out, ::Val{AC}) where {AC}
    g, t, x, y = block_coords(k)
    nx = Int32(16 * 32)
    ny = Int32(16 * 4)
    part = g * Int32(NUM_PARTS) + Int32(1)
    col = x
    while col < width
        row = y
        while row < height
            @inbounds pixel = in[row * width + col + Int32(1)]
            bins = decode(pixel, Val(AC))
            Base.Cartesian.@nexprs 3 c -> if c <= AC
                @inbounds JACC.@atomic :monotonic out[part + Int32(NUM_BINS * (c - 1)) + bins[c] % Int32] += UInt32(1)
            end
            row += ny
        end
        col += nx
    end
    return nothing
end

# Second pass (accumulation)
@inline function histogram_accum(i, in, n::Int32, out)
    total = UInt32(0)
    for j in Int32(0):(n - Int32(1))
        @inbounds total += in[i + NUM_PARTS * j]
    end
    @inbounds out[i] = total
    return nothing
end

# run_smem_atomics / run_gmem_atomics: time of the two passes in ms
function run_atomics(d_image, width, height, d_hist, d_part_hist, ac::Val{AC}, smem::Bool) where {AC}
    t = elapsed_ns() do
        if smem
            tmpl = ZeroTemplate{AC * NUM_BINS + 3}()
            JACC.parallel_for(range = NUM_GROUPS * GROUP_SIZE, f = histogram_smem_atomics,
                              args = (d_image, Int32(width), Int32(height), d_part_hist, tmpl, ac),
                              sync = false, threads = GROUP_SIZE, shmem_size = sizeof(UInt32) * length(tmpl))
        else
            fill!(d_part_hist, UInt32(0))
            JACC.parallel_for(range = NUM_GROUPS * GROUP_SIZE, f = histogram_gmem_atomics,
                              args = (d_image, Int32(width), Int32(height), d_part_hist, ac),
                              sync = false, threads = GROUP_SIZE, shmem_size = 0)
        end
        JACC.parallel_for(range = AC * NUM_BINS, f = histogram_accum,
                          args = (d_part_hist, Int32(NUM_GROUPS), d_hist),
                          sync = false, threads = 128, shmem_size = 0)
    end
    return t * 1.0e-6
end

function HistogramGold(image, width, height, ::Val{AC}) where {AC}
    hist = zeros(UInt32, AC * NUM_BINS)
    for i in 0:(width - 1), j in 0:(height - 1)
        bins = decode(image[i + j * width + 1], Val(AC))
        for c in 1:AC
            hist[NUM_BINS * (c - 1) + bins[c] + 1] += 1
        end
    end
    return hist
end

function RunTest(timings, d_pixels, width, height, d_hist, d_part_hist, h_hist, timing_iterations,
                 long_name, short_name, ac, smem, verbose)
    @printf("%s ", long_name)
    # Run single test to verify (and code cache)
    run_atomics(d_pixels, width, height, d_hist, d_part_hist, ac, smem)
    h_data = Array(d_hist)
    if verbose
        @printf("Reference:\n")
        foreach(v -> print(v, ", "), h_hist)
        @printf("\n\nComputed:\n")
        foreach(v -> print(v, ", "), h_data)
        @printf("\n\n")
    end
    compare = 0
    for i in eachindex(h_data)
        if h_data[i] != h_hist[i]
            print("INCORRECT: [", i - 1, "]: ", h_data[i], " != ", h_hist[i])
            compare = 1
            break
        end
    end
    @printf("\t%s\n", compare != 0 ? "FAIL" : "PASS")

    elapsed_ms = 0.0
    for _ in 1:timing_iterations
        elapsed_ms += run_atomics(d_pixels, width, height, d_hist, d_part_hist, ac, smem)
    end
    avg_us = (elapsed_ms / timing_iterations) * 1000
    push!(timings, (short_name, avg_us))
    @printf("Avg time %.3f us (%d iterations)\n", avg_us, timing_iterations)

    compare != 0 && (println(stderr, "\n(", @__FILE__, ")"); exit(1))  # AssertEquals(0, compare)
end

function TestMethods(h_pixels, height, width, timing_iterations, bandwidth_GBs, ac::Val{AC}, verbose) where {AC}
    d_pixels = JACC.array(h_pixels)
    d_hist = JACC.zeros(UInt32, NUM_BINS * AC)
    d_part_hist = JACC.zeros(UInt32, NUM_GROUPS * NUM_PARTS)
    h_hist = HistogramGold(h_pixels, width, height, ac)

    timings = Tuple{String, Float64}[]
    RunTest(timings, d_pixels, width, height, d_hist, d_part_hist, h_hist, timing_iterations,
            "Shared memory atomics", "smem atomics", ac, true, verbose)
    RunTest(timings, d_pixels, width, height, d_hist, d_part_hist, h_hist, timing_iterations,
            "Global memory atomics", "gmem atomics", ac, false, verbose)

    sort!(timings, by = last)
    @printf("Timings (us):\n")
    for (name, t) in timings
        bandwidth = height * width * sizeof(eltype(h_pixels)) / t / 1000
        @printf("\t %.3f %s (%.3f GB/s, %.3f%% peak)\n", t, name, bandwidth, bandwidth / bandwidth_GBs * 100)
    end
    @printf("\n")
    finalize(d_pixels); finalize(d_hist); finalize(d_part_hist)
end

function TestGenres(uchar4_pixels, height, width, timing_iterations, bandwidth_GBs, verbose)
    @printf("1 channel uchar1 tests (256-bin):\n\n")
    # Convert to 1-channel (averaging first 3 channels)
    uchar1_pixels = UInt8[((UInt32(p.x) + UInt32(p.y) + UInt32(p.z)) ÷ UInt32(3)) % UInt8 for p in uchar4_pixels]
    TestMethods(uchar1_pixels, height, width, timing_iterations, bandwidth_GBs, Val(1), verbose)

    @printf("3/4 channel uchar4 tests (256-bin):\n\n")
    TestMethods(uchar4_pixels, height, width, timing_iterations, bandwidth_GBs, Val(3), verbose)

    @printf("3/4 channel float4 tests (256-bin):\n\n")
    # Convert to float4 with range [0.0, 1.0)
    float4_pixels = [float4(Float32(p.x) / 256, Float32(p.y) / 256, Float32(p.z) / 256, Float32(p.w) / 256)
                     for p in uchar4_pixels]
    TestMethods(float4_pixels, height, width, timing_iterations, bandwidth_GBs, Val(3), verbose)
end

# mersenne.h: MT19937 seeded by init_by_array (HeCBenchJACC's MT19937 has the
# same generator, seeded by init_genrand).
function mersenne_by_array(init_key)
    g = MT19937(19650218)
    mt = g.mt
    N = 624
    key_length = length(init_key)
    i, j = 1, 0
    for _ in 1:max(N, key_length)
        mt[i + 1] = (mt[i + 1] ⊻ ((mt[i] ⊻ (mt[i] >> 30)) * UInt32(1664525))) + init_key[j + 1] + UInt32(j)
        i += 1; j += 1
        i >= N && (mt[1] = mt[N]; i = 1)
        j >= key_length && (j = 0)
    end
    for _ in 1:(N - 1)
        mt[i + 1] = (mt[i + 1] ⊻ ((mt[i] ⊻ (mt[i] >> 30)) * UInt32(1566083941))) - UInt32(i)
        i += 1
        i >= N && (mt[1] = mt[N]; i = 1)
    end
    mt[1] = 0x80000000
    g.idx = N + 1  # regenerate on the first draw
    return g
end

# RandomBits for an unsigned char
function random_byte(g, entropy_reduction)
    entropy_reduction == -1 && return 0x00
    word = 0x000000ff
    for _ in 0:entropy_reduction
        word &= g()
    end
    return word % UInt8
end

function main(args)
    keys = Dict{String, String}()
    for a in args
        startswith(a, "--") || continue
        k, v = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], "")
        keys[k] = v
    end
    if haskey(keys, "help")
        print(PROGRAM_FILE, " [--device=<device-id>] [--v] [--i=<timing iterations>] \n\t--file=<.tga filename> \n\t",
              "--entropy=<-1 (0%), 0 (100%), 1 (81%), 2 (54%), 3 (34%), 4 (20%), ...[--height=<default: 1080>] [--width=<default: 1920>] \n")
        exit(0)
    end
    if haskey(keys, "file") || haskey(keys, "report")
        println(stderr, "error: --file (TGA input) and --report are not implemented in this port")
        exit(1)
    end
    g = mersenne_by_array(UInt32[0x123, 0x234, 0x345, 0x456])
    timing_iterations = parse(Int, get(keys, "i", "100"))
    entropy_reduction = parse(Int, get(keys, "entropy", "0"))
    height = parse(Int, get(keys, "height", "1080"))
    width = parse(Int, get(keys, "width", "1920"))
    verbose = haskey(keys, "v")
    bandwidth_GBs = 41.0

    uchar4_pixels = Vector{uchar4}(undef, width * height)
    for i in eachindex(uchar4_pixels)
        x = random_byte(g, entropy_reduction)
        y = random_byte(g, entropy_reduction)
        z = random_byte(g, entropy_reduction)
        w = random_byte(g, entropy_reduction)
        uchar4_pixels[i] = uchar4(x, y, z, w)
    end
    @printf("Random image: entropy-reduction(%d) width(%d) height(%d)\n\n", entropy_reduction, width, height)

    TestGenres(uchar4_pixels, height, width, timing_iterations, bandwidth_GBs, verbose)
    @printf("\n\n")
end

main(ARGS)
