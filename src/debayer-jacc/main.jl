# debayer: Malvar-He-Cutler demosaicing of an RGGB Bayer image.
# Ported from debayer-cuda (debayer-omp stores 4-byte uchar3 pixels; CUDA's
# uchar3 is 3 bytes, which changes the checksum). The CUDA kernel's shared
# apron is only a stencil cache: each work item reads global memory directly.
# Usage: julia --project=../jacc-common main.jl <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RGGB = Int32(0)
const GRBG = Int32(1)
const GBRG = Int32(2)
const BGGR = Int32(3)

# ADDRESS_REFLECT_BORDER_EXCLUSIVE
@inline function reflect(x::Int32, n::Int32)
    x = x < 0 ? -x : x
    return x >= n ? n - (x - n) - Int32(2) : x
end

@inline sat(x::Int32) = (x > 255 ? Int32(255) : (x < 0 ? Int32(0) : x)) % UInt8

@inline function demosaic_kernel(idx, inp, out, height::Int32, width::Int32, bayer_pattern::Int32)
    g_r, g_c = divrem((idx - 1) % Int32, width)
    @inline F(di, dj) = @inbounds Int32(inp[reflect(g_r + Int32(dj), height) * width +
                                            reflect(g_c + Int32(di), width) + 1])

    Fij = F(0, 0)
    R1 = (Int32(4) * Fij + Int32(2) * (F(-1, 0) + F(0, -1) + F(1, 0) + F(0, 1)) -
          F(-2, 0) - F(2, 0) - F(0, -2) - F(0, 2)) ÷ Int32(8)
    R2 = (Int32(8) * (F(-1, 0) + F(1, 0)) + Int32(10) * Fij + F(0, -2) + F(0, 2) -
          Int32(2) * ((F(-1, -1) + F(1, -1) + F(-1, 1) + F(1, 1)) + F(-2, 0) + F(2, 0))) ÷ Int32(16)
    R3 = (Int32(8) * (F(0, -1) + F(0, 1)) + Int32(10) * Fij + F(-2, 0) + F(2, 0) -
          Int32(2) * ((F(-1, -1) + F(1, -1) + F(-1, 1) + F(1, 1)) + F(0, -2) + F(0, 2))) ÷ Int32(16)
    R4 = (Int32(12) * Fij - Int32(3) * (F(-2, 0) + F(2, 0) + F(0, -2) + F(0, 2)) +
          Int32(4) * (F(-1, -1) + F(1, -1) + F(-1, 1) + F(1, 1))) ÷ Int32(16)

    r_mod_2 = g_r & Int32(1)
    c_mod_2 = g_c & Int32(1)
    red_col = Int32((bayer_pattern == GRBG) | (bayer_pattern == BGGR))
    red_row = Int32((bayer_pattern == GBRG) | (bayer_pattern == BGGR))
    blue_col = Int32(1) - red_col
    blue_row = Int32(1) - red_row
    in_red_row = Int32(r_mod_2 == red_row)
    in_blue_row = Int32(r_mod_2 == blue_row)
    is_red = Int32((r_mod_2 == red_row) & (c_mod_2 == red_col))
    is_blue = Int32((r_mod_2 == blue_row) & (c_mod_2 == blue_col))
    is_green = Int32(!((is_red | is_blue) != 0))

    R = sat(Fij * is_red + R4 * is_blue + R2 * (is_green & in_red_row) + R3 * (is_green & in_blue_row))
    B = sat(Fij * is_blue + R4 * is_red + R3 * (is_green & in_red_row) + R2 * (is_green & in_blue_row))
    G = sat(Fij * is_green + R1 * (Int32(1) - is_green))

    # uchar3 output pixel at r * pitch + c * 3, pitch = 4 * width
    o = g_r * (Int32(4) * width) + g_c * Int32(3) + Int32(1)
    @inbounds out[o] = R
    @inbounds out[o + 1] = G
    @inbounds out[o + 2] = B
    return nothing
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <width> <height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    width, height, repeat = parse.(Int, args)
    numPix = width * height

    g = CRand(123)
    input = Vector{UInt8}(undef, numPix)
    for i in 1:numPix
        input[i] = (crand(g) % 256) % UInt8
    end
    output = Vector{UInt8}(undef, numPix * 4)

    d_input = JACC.array(input)
    d_output = JACC.array(UInt8, numPix * 4)
    w32, h32 = Int32(width), Int32(height)

    run_once() = begin
        fill!(d_output, 0x00)
        JACC.parallel_for(range = numPix, f = demosaic_kernel,
                          args = (d_input, d_output, h32, w32, RGGB), sync = false, shmem_size = 0)
    end
    run_once()  # JIT warm-up (result does not depend on the launch count)

    t = elapsed_ns() do
        for _ in 1:repeat
            run_once()
        end
    end
    @printf("Average kernel execution time %f (s)\n", Float32(t) * 1.0f-9 / repeat)

    copyto!(output, d_output)
    s = 0
    for i in 1:numPix
        s += output[i]
    end
    @printf("Checksum: %ld\n", s)
end

main(ARGS)
