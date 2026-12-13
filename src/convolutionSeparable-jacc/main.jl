# convolutionSeparable: separable 2D convolution (row pass, then column pass).
# Ported from convolutionSeparable-omp. Usage: julia --project=../jacc-common main.jl W H REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const KERNEL_RADIUS = Int32(8)
const KERNEL_LENGTH = 2 * KERNEL_RADIUS + 1

# Same launch-shape constraints as the original, kept so both accept the same sizes.
const ROWS_BLOCKDIM_X, ROWS_BLOCKDIM_Y, ROWS_RESULT_STEPS = 16, 4, 8
const COLUMNS_BLOCKDIM_X, COLUMNS_BLOCKDIM_Y, COLUMNS_RESULT_STEPS = 16, 8, 8

# The original stages an image tile plus halo in block shared memory. JACC
# exposes no thread/block ids, so each work item computes one pixel straight
# from global memory (neighbours are served by the L1/L2 caches); this is about
# 2.7x slower than the tiled CUDA version on an RTX 3060. Staging the 17 filter
# taps with JACC.shared made it ~7x slower still (JACC 1.5.1), so it is not used.
@inline function conv_rows(i, dst, src, k, W::Int32, H::Int32)
    y, x = divrem((i - 1) % Int32, W)
    s = 0.0f0
    Base.Cartesian.@nexprs 17 t -> begin
        j = Int32(t - 9)
        d = x + j
        v = (d >= Int32(0) && d < W) ? (@inbounds src[y * W + d + Int32(1)]) : 0.0f0
        s += k[18 - t] * v
    end
    @inbounds dst[y * W + x + Int32(1)] = s
    return nothing
end

@inline function conv_columns(i, dst, src, k, W::Int32, H::Int32)
    # 32x8 tiles (W % 32 == 0 and H % 8 == 0 by the asserts) so vertical neighbours reuse L1
    t0 = (i - 1) % Int32
    blk, t = divrem(t0, Int32(256))
    ty, tx = divrem(t, Int32(32))
    by, bx = divrem(blk, W >> Int32(5))
    y = by * Int32(8) + ty
    x = bx * Int32(32) + tx
    s = 0.0f0
    Base.Cartesian.@nexprs 17 t -> begin
        j = Int32(t - 9)
        d = y + j
        v = (d >= Int32(0) && d < H) ? (@inbounds src[d * W + x + Int32(1)]) : 0.0f0
        s += k[18 - t] * v
    end
    @inbounds dst[y * W + x + Int32(1)] = s
    return nothing
end

function convolution!(dst, buf, src, kernel, W::Int32, H::Int32)
    n = Int(W) * Int(H)
    JACC.parallel_for(range = n, f = conv_rows, args = (buf, src, kernel, W, H), sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = n, f = conv_columns, args = (dst, buf, kernel, W, H), sync = false, threads = 256, shmem_size = 0)
end

# conv_gold.cpp: double accumulation, zero padding
function conv_row_host!(dst, src, kernel, W, H, R)
    Threads.@threads for y in 0:(H - 1)
        for x in 0:(W - 1)
            s = 0.0
            for k in -R:R
                d = x + k
                if 0 <= d < W
                    s += src[y * W + d + 1] * kernel[R - k + 1]
                end
            end
            dst[y * W + x + 1] = Float32(s)
        end
    end
end

function conv_column_host!(dst, src, kernel, W, H, R)
    Threads.@threads for y in 0:(H - 1)
        for x in 0:(W - 1)
            s = 0.0
            for k in -R:R
                d = y + k
                if 0 <= d < H
                    s += src[d * W + x + 1] * kernel[R - k + 1]
                end
            end
            dst[y * W + x + 1] = Float32(s)
        end
    end
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <image width> <image height> <repeat>")
        exit(1)
    end
    imageW, imageH, numIterations = parse.(Int, args)
    @assert imageW % (ROWS_RESULT_STEPS * ROWS_BLOCKDIM_X) == 0
    @assert imageH % ROWS_BLOCKDIM_Y == 0
    @assert imageW % COLUMNS_BLOCKDIM_X == 0
    @assert imageH % (COLUMNS_RESULT_STEPS * COLUMNS_BLOCKDIM_Y) == 0

    g = CRand(2009)
    h_Kernel = [Float32(crand(g) % 16) for _ in 1:KERNEL_LENGTH]
    h_Input = [Float32(crand(g) % 16) for _ in 1:(imageW * imageH)]

    d_Kernel = ntuple(i -> h_Kernel[i], 17)
    d_Input = JACC.array(h_Input)
    d_Buffer = JACC.zeros(Float32, imageW * imageH)
    d_Output = JACC.zeros(Float32, imageW * imageH)
    W, H = Int32(imageW), Int32(imageH)

    convolution!(d_Output, d_Buffer, d_Input, d_Kernel, W, H)  # warmup
    t = elapsed_ns() do
        for _ in 1:numIterations
            convolution!(d_Output, d_Buffer, d_Input, d_Kernel, W, H)
        end
    end
    @printf("Average kernel execution time %f (s)\n", (t * 1e-9) / numIterations)

    println("Comparing against Host/C++ computation...")
    h_OutputGPU = Array(d_Output)
    h_Buffer = similar(h_Input)
    h_OutputCPU = similar(h_Input)
    conv_row_host!(h_Buffer, h_Input, h_Kernel, imageW, imageH, KERNEL_RADIUS)
    conv_column_host!(h_OutputCPU, h_Buffer, h_Kernel, imageW, imageH, KERNEL_RADIUS)
    s = 0.0
    delta = 0.0
    for i in eachindex(h_OutputCPU)
        delta += (h_OutputCPU[i] - h_OutputGPU[i]) * (h_OutputCPU[i] - h_OutputGPU[i])
        s += h_OutputCPU[i] * h_OutputCPU[i]
    end
    L2norm = sqrt(delta / s)
    @printf("Relative L2 norm: %.3e\n\n", L2norm)
    println(L2norm < 1e-6 ? "PASS" : "FAIL")
end

main(ARGS)
