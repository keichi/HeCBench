# ssim: structural similarity of two volumes, computed in batches of
# 4096x16x16 voxels with a 7^3 uniform window. Ported from ssim-cuda; the
# per-batch thrust::reduce becomes `sum` over a view of the output (GPUArrays'
# generic mapreduce kernel). The original prints no PASS/FAIL, only the SSIM.
# Usage: main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WIN_SIZE = Int32(7)

@inline function compute_ssim(i, dimx::Int32, dimy::Int32, fx_, fy_, gx::Int32, gy::Int32,
                              data_range::Float32, cov_norm::Float32, K1::Float32, K2::Float32, out)
    # one item per voxel, x fastest (CUDA: 8x8x8 blocks)
    p = (i - 1) % Int32
    yz, x = divrem(p, dimx)
    z, y = divrem(yz, dimy)

    ux = 0.0f0; uy = 0.0f0; uxx = 0.0f0; uyy = 0.0f0; uxy = 0.0f0
    for kz in Int32(0):(WIN_SIZE - Int32(1))
        for ky in Int32(0):(WIN_SIZE - Int32(1))
            for kx in Int32(0):(WIN_SIZE - Int32(1))
                gidx = UInt32(x + kx) + UInt32(y + ky) * UInt32(gx) + UInt32(z + kz) * UInt32(gx) * UInt32(gy)
                @inbounds fx = fx_[gidx + 1]
                @inbounds fy = fy_[gidx + 1]
                ux += fx
                uy += fy
                uxx += fx * fx
                uyy += fy * fy
                uxy += fx * fy
            end
        end
    end

    w = 1.0f0 / Float32(WIN_SIZE * WIN_SIZE * WIN_SIZE)  # uniform filter
    ux *= w
    uy *= w
    uxx *= w
    uyy *= w
    uxy *= w

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    R = data_range
    C1 = (K1 * R) * (K1 * R)
    C2 = (K2 * R) * (K2 * R)

    A1 = 2.0f0 * ux * uy + C1
    A2 = 2.0f0 * vxy + C2
    B1 = ux * ux + uy * uy + C1
    B2 = vx + vy + C2
    D = B1 * B2
    S = (A1 * A2) / D

    @inbounds out[i] = S
    return nothing
end

function main()
    dims = (4096, 1024, 1024)  # inputs are volumetric data
    K1 = 0.01f0
    K2 = 0.03f0
    data_range = 1.0f0
    win_size = Int(WIN_SIZE)
    crop = win_size >> 1
    NP = win_size^3
    cov_norm = Float32(NP) / (NP - 1)  # sample covariance

    batch = min.((4096, 16, 16), dims)
    batch_grid = batch .+ (win_size - 1)
    batch_grid_count = cld(prod(batch_grid), 256) * 256

    output_count = batch_grid_count * 3

    h_grid_reference = Vector{Float32}(undef, batch_grid_count)
    h_grid_inference = Vector{Float32}(undef, batch_grid_count)
    g = CRand(123)
    for i in 1:batch_grid_count
        h_grid_reference[i] = crand(g) / Float32(typemax(Int32))
        h_grid_inference[i] = h_grid_reference[i] * 0.75f0
    end

    grid_output = JACC.array(Float32, output_count)
    grid_inference = JACC.array(h_grid_inference)
    grid_reference = JACC.array(h_grid_reference)

    function batch_ssim(block)
        block_count = prod(block)
        block_grid = block .+ (win_size - 1)
        JACC.parallel_for(range = block_count, f = compute_ssim,
                          args = (Int32(block[1]), Int32(block[2]), grid_reference, grid_inference,
                                  Int32(block_grid[1]), Int32(block_grid[2]),
                                  data_range, cov_norm, K1, K2, grid_output),
                          sync = false, shmem_size = 0)
        return sum(view(grid_output, 1:block_count))  # thrust::reduce
    end
    batch_ssim(batch)  # JIT warm-up (overwritten by the first timed batch)

    ssim_sum = Ref(0.0f0)
    etime = 0
    for z in crop:batch[3]:(dims[3] - crop - 1), y in crop:batch[2]:(dims[2] - crop - 1),
        x in crop:batch[1]:(dims[1] - crop - 1)
        block = min.(batch, dims .- crop .- (x, y, z))
        prod(block) == 0 && continue
        etime += elapsed_ns(() -> (ssim_sum[] += batch_ssim(block)))
    end

    @printf("Total kernel execution time (s): %f\n", etime * 1e-9)
    @printf("Structural Similarity Index Measure: %f\n",
            ssim_sum[] / prod(dims .- win_size .+ 1))
end

main()
