# perlin: 2D Perlin noise image (3 octaves) split into horizontal bands, one
# kernel launch per stream, for 1..32 streams. Ported from perlin-cuda.
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WIN_WIDTH = 61440
const WIN_HEIGHT = 34560
const N_GRADIENTS = Int32(8)
const INVSQRT2 = 0.70710678118654752440

# Ken Perlin's permutation table
const HASH = Int32[
  151,160,137, 91, 90, 15,131, 13,201, 95, 96, 53,194,233,  7,225,
  140, 36,103, 30, 69,142,  8, 99, 37,240, 21, 10, 23,190,  6,148,
  247,120,234, 75,  0, 26,197, 62, 94,252,219,203,117, 35, 11, 32,
  57,177, 33, 88,237,149, 56, 87,174, 20,125,136,171,168, 68,175,
  74,165, 71,134,139, 48, 27,166, 77,146,158,231, 83,111,229,122,
  60,211,133,230,220,105, 92, 41, 55, 46,245, 40,244,102,143, 54,
  65, 25, 63,161,  1,216, 80, 73,209, 76,132,187,208, 89, 18,169,
  200,196,135,130,116,188,159, 86,164,100,109,198,173,186,  3, 64,
  52,217,226,250,124,123,  5,202, 38,147,118,126,255, 82, 85,212,
  207,206, 59,227, 47, 16, 58, 17,182,189, 28, 42,223,183,170,213,
  119,248,152,  2, 44,154,163, 70,221,153,101,155,167, 43,172,  9,
  129, 22, 39,253, 19, 98,108,110, 79,113,224,232,178,185,112,104,
  218,246, 97,228,251, 34,242,193,238,210,144, 12,191,179,162,241,
  81, 51,145,235,249, 14,239,107, 49,192,214, 31,181,199,106,157,
  184, 84,204,176,115,121, 50, 45,127,  4,150,254,138,236,205, 93,
  222,114, 67, 29, 24, 72,243,141,128,195, 78, 66,215, 61,156,180]
const GRADX = Float32[1, -1, 0, 0, INVSQRT2, -INVSQRT2, INVSQRT2, -INVSQRT2]
const GRADY = Float32[0, 0, 1, -1, INVSQRT2, INVSQRT2, -INVSQRT2, -INVSQRT2]

struct NoiseParams
    ppu::Float32
    seed::Int32
    octaves::Int32
    lacunarity::Float32
    persistence::Float32
end

@inline lerp(a, b, t) = a + t * (b - a)
@inline smooth(t) = t * t * t * (t * (t * 6.0f0 - 15.0f0) + 10.0f0)

Base.@propagate_inbounds function noiseAt(x::Float32, y::Float32, seed::Int32, hash, gx, gy)
    ix = unsafe_trunc(Int32, x)
    iy = unsafe_trunc(Int32, y)
    wx = x - Float32(ix)
    wy = y - Float32(iy)
    ix0 = ix & Int32(255); iy0 = iy & Int32(255)
    ix1 = (ix0 + Int32(1)) & Int32(255); iy1 = (iy0 + Int32(1)) & Int32(255)
    h0 = hash[ix0 + 1]; h1 = hash[ix1 + 1]
    iTL = (hash[((h0 + iy0) & Int32(255)) + 1] + seed) % N_GRADIENTS
    iTR = (hash[((h1 + iy0) & Int32(255)) + 1] + seed) % N_GRADIENTS
    iBL = (hash[((h0 + iy1) & Int32(255)) + 1] + seed) % N_GRADIENTS
    iBR = (hash[((h1 + iy1) & Int32(255)) + 1] + seed) % N_GRADIENTS
    dTopLeft  = gx[iTL + 1] * wx + gy[iTL + 1] * wy
    dTopRight = gx[iTR + 1] * (wx - 1.0f0) + gy[iTR + 1] * wy
    dBotLeft  = gx[iBL + 1] * wx + gy[iBL + 1] * (wy - 1.0f0)
    dBotRight = gx[iBR + 1] * (wx - 1.0f0) + gy[iBR + 1] * (wy - 1.0f0)
    tx = smooth(wx); ty = smooth(wy)
    leftInterp = lerp(dTopLeft, dBotLeft, ty)
    rightInterp = lerp(dTopRight, dBotRight, ty)
    # double literals in the original: computed in double, returned as float
    return Float32((Float64(lerp(leftInterp, rightInterp, tx)) + 1.0) * 0.5)
end

Base.@propagate_inbounds function sumOctaves(x::Float32, y::Float32, p::NoiseParams, hash, gx, gy)
    frequency = 1.0f0
    s = noiseAt(x * frequency, y * frequency, p.seed, hash, gx, gy)
    amplitude = 1.0f0
    range = 1.0f0
    for _ in 2:p.octaves
        frequency *= p.lacunarity
        amplitude *= p.persistence
        range += amplitude
        s += amplitude * noiseAt(x * frequency, y * frequency, p.seed, hash, gx, gy)
    end
    return s / range
end

@inline function perlin_kernel(i, yStart::Int32, width::Int32, p, out, hash, gx, gy)
    py0, px = divrem((i - 1) % Int32, width)
    py = py0 + yStart
    @inbounds noise = sumOctaves(Float32(px) / p.ppu, Float32(py) / p.ppu, p, hash, gx, gy)
    baseIdx = 4 * (Int64(py) * WIN_WIDTH + px)
    v = unsafe_trunc(Int32, noise * 255.0f0) % UInt8
    @inbounds begin
        out[baseIdx + 1] = v
        out[baseIdx + 2] = v
        out[baseIdx + 3] = v
        out[baseIdx + 4] = 0xff
    end
    return nothing
end

function calculate!(hPixels, dPixels, p, streams, hash, gx, gy; quiet = false)
    nStreams = length(streams)
    partialHeight = WIN_HEIGHT ÷ nStreams
    gridx = ceil(Int, WIN_WIDTH / 16.0); gridy = ceil(Int, partialHeight / 16.0)
    if !quiet
        println("Each stream will calculate ", partialHeight * WIN_WIDTH, " pixels.")
        println("For each stream, block size = (16,16,1), grid size = (", gridx, ",", gridy,
                ",1), total threads = ", 256 * gridx * gridy)
    end
    JACC.synchronize()
    start = time_ns()
    for s in 1:nStreams
        JACC.parallel_for(range = partialHeight * WIN_WIDTH, f = perlin_kernel,
                          args = (Int32(partialHeight * (s - 1)), Int32(WIN_WIDTH), p, dPixels, hash, gx, gy),
                          stream = streams[s], sync = false, shmem_size = 0)
    end
    foreach(s -> JACC.synchronize(stream = s), streams)
    t = time_ns() - start
    quiet && return
    @printf("Total kernel execution time %g (ms)\n", t * 1e-6)
    copyto!(hPixels, dPixels)
    return
end

function main()
    p = NoiseParams(250.0f0, 0, 3, 2, 0.5f0)
    n = 4 * WIN_WIDTH * WIN_HEIGHT
    hPixels = Vector{UInt8}(undef, n)
    # allocated once (the original allocates per calculate, outside the timed region)
    dPixels = JACC.array(UInt8, n)
    hash, gx, gy = JACC.array(HASH), JACC.array(GRADX), JACC.array(GRADY)

    nStreams = 1
    while nStreams <= 32
        println()
        println("Using ", nStreams, " streams.")
        streams = [JACC.create_stream() for _ in 1:nStreams]
        nStreams == 1 && calculate!(hPixels, dPixels, p, streams, hash, gx, gy; quiet = true)  # JIT warm-up
        calculate!(hPixels, dPixels, p, streams, hash, gx, gy)
        checksum = sum(UInt64, hPixels)
        println("checksum = ", checksum ÷ UInt64(n))
        foreach(finalize, streams)
        nStreams *= 2
    end
    return 0
end

main()
