# upsample: 2x nearest-neighbour upsampling forward and backward (two kernels each).
# Ported from upsample-cuda.
# Usage: julia --project=../jacc-common main.jl <batch size> <number of channels> <height> <width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F2 = NTuple{2, VecElement{Float32}}  # float2: 64-bit loads/stores

ceil_div(a, b) = (a + b - 1) ÷ b

# Index math in UInt32: the CUDA host code computes B*C*H*W in int, so it fits.
@inline function upsample_forward_kernel(i, x, out, B::UInt32, C::UInt32, H::UInt32, W::UInt32)
    flat_idx = (i - 1) % UInt32
    img_size = H * W
    H_out = H * UInt32(2)
    W_out = W * UInt32(2)
    img_out_size = UInt64(H_out * W_out)
    b = flat_idx ÷ (C * img_size)
    c = (flat_idx ÷ img_size) % C
    ii = (flat_idx ÷ W) % H
    j = flat_idx % W
    @inbounds x_val = x[i]
    o = UInt64(b * C + c) * img_out_size + 2 * ii * W_out + 2 * j + 1
    for di in 0:1, dj in 0:1
        @inbounds out[o + di * W_out + dj] = x_val
    end
    return nothing
end

# CUDA: 2D blocks over (W, H) and blockIdx.z over B*C; here one item per input
# element in row-major order, writing float2 pairs.
@inline function upsample_forward_kernel2(i, x, out2, B::UInt32, C::UInt32, H::UInt32, W::UInt32)
    t = (i - 1) % UInt32
    bc, r = divrem(t, H * W)
    in_y, in_x = divrem(r, W)
    W_out = W * UInt32(2)
    H_out = H * UInt32(2)
    @inbounds val = x[i]
    # out_base is even (W_out is even), so it is a float2 index
    base = (UInt64(bc) * H_out * W_out + (in_y * UInt32(2)) * W_out + in_x * UInt32(2)) ÷ 2 + 1
    v = (VecElement(val), VecElement(val))
    @inbounds out2[base] = v
    @inbounds out2[base + W] = v
    return nothing
end

@inline function upsample_backward_kernel(i, dout, dx, B::UInt32, C::UInt32, H::UInt32, W::UInt32)
    flat_idx = (i - 1) % UInt32
    img_in_size = H * W
    H_out = H * UInt32(2)
    W_out = W * UInt32(2)
    img_out_size = UInt64(H_out * W_out)
    b = flat_idx ÷ (C * img_in_size)
    c = (flat_idx ÷ img_in_size) % C
    ii = (flat_idx ÷ W) % H
    j = flat_idx % W
    o = UInt64(b * C + c) * img_out_size + 2 * ii * W_out + 2 * j + 1
    dout_sum = 0.0f0
    for di in 0:1, dj in 0:1
        @inbounds dout_sum += dout[o + di * W_out + dj]
    end
    @inbounds dx[i] = dout_sum
    return nothing
end

@inline function upsample_backward_kernel2(i, dout2, dx, B::UInt32, C::UInt32, H::UInt32, W::UInt32)
    t = (i - 1) % UInt32
    bc, r = divrem(t, H * W)
    in_y, in_x = divrem(r, W)
    W_out = W * UInt32(2)
    H_out = H * UInt32(2)
    base = (UInt64(bc) * H_out * W_out + (in_y * UInt32(2)) * W_out + in_x * UInt32(2)) ÷ 2 + 1
    @inbounds row0 = dout2[base]
    @inbounds row1 = dout2[base + W]
    @inbounds dx[i] = row0[1].value + row0[2].value + row1[1].value + row1[2].value
    return nothing
end

launch(f, n, bs, args) = JACC.parallel_for(range = n, f = f, args = args, threads = bs,
                                           shmem_size = 0, sync = false)

function upsample_forward_reference!(x, out, B, C, H, W)
    H_out, W_out = H * 2, W * 2
    img_size, img_out_size = H * W, H_out * W_out
    for b in 0:B-1, c in 0:C-1, i in 0:H-1, j in 0:W-1
        x_val = x[b * C * img_size + c * img_size + i * W + j + 1]
        offset = b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j
        for ii in 0:1, jj in 0:1
            out[offset + ii * W_out + jj + 1] = x_val
        end
    end
end

function upsample_backward_reference!(dout, dx, B, C, H, W)
    H_out, W_out = H * 2, W * 2
    img_in_size, img_out_size = H * W, H_out * W_out
    for b in 0:B-1, c in 0:C-1, i in 0:H-1, j in 0:W-1
        dx_offset = b * C * img_in_size + c * img_in_size + i * W + j
        dout_offset = b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j
        dout_sum = 0.0f0
        for ii in 0:1, jj in 0:1
            dout_sum += dout[dout_offset + ii * W_out + jj + 1]
        end
        dx[dx_offset + 1] = dout_sum
    end
end

function make_random_float(g, N)
    arr = Vector{Float32}(undef, N)
    for i in 1:N
        arr[i] = Float32(crand(g)) / Float32(2147483647) * 2.0f0 - 1.0f0  # range -1..1
    end
    return arr
end

function validate_result(device_result, cpu_reference, name, num_elements; tolerance = 1.0f-4, n_print = 5)
    out_gpu = Array(device_result)
    nfaults = 0
    for i in 1:num_elements
        if abs(cpu_reference[i] - out_gpu[i]) > tolerance && isfinite(cpu_reference[i])
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, cpu_reference[i], out_gpu[i])
            nfaults += 1
            nfaults >= max(10, n_print) && break
        end
    end
    @printf("%s\n", nfaults == 0 ? "PASS" : "FAIL")
end

function benchmark_kernel(repeat, kernel)
    t = elapsed_ns() do
        for _ in 1:repeat
            kernel()
        end
    end
    return (Float32(t) * 1.0f-6) / repeat
end

function main(args)
    if length(args) != 5
        @printf("Usage: %s <batch size> <number of channels> <height> <width> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    B, C, H, W, repeat = parse.(Int32, args)

    g = CRand(0)
    S = Int(B) * C * H * W
    x = make_random_float(g, S)
    dout = make_random_float(g, S * 4)

    out = Vector{Float32}(undef, S * 4)
    dx = Vector{Float32}(undef, S)

    upsample_forward_reference!(x, out, Int(B), Int(C), Int(H), Int(W))

    d_x = JACC.array(x)
    d_out = JACC.array(Float32, S * 4)
    d_dout = JACC.array(dout)
    d_dx = JACC.array(Float32, S)
    d_out2 = reinterpret(F2, d_out)
    d_dout2 = reinterpret(F2, d_dout)
    dims = (UInt32(B), UInt32(C), UInt32(H), UInt32(W))

    forward1(bs) = launch(upsample_forward_kernel, S, bs, (d_x, d_out, dims...))
    forward2(bs) = launch(upsample_forward_kernel2, S, bs * bs, (d_x, d_out2, dims...))
    backward1(bs) = launch(upsample_backward_kernel, S, bs, (d_dout, d_dx, dims...))
    backward2(bs) = launch(upsample_backward_kernel2, S, bs * bs, (d_dout2, d_dx, dims...))

    block_sizes = (32, 64, 128, 256, 512, 1024)
    println("Checking forward pass")
    for block_size in block_sizes
        @printf("Checking block size %d\n", block_size)
        forward1(block_size)
        validate_result(d_out, out, "out", B * C * (H ÷ 2) * (W ÷ 2))
    end

    println("Forward1 pass benchmarks:")
    for block_size in block_sizes
        elapsed_time = benchmark_kernel(repeat, () -> forward1(block_size))
        gflops = Float32(S) / elapsed_time * 1.0f3 / 1.0f9
        @printf("block_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops)
    end

    println("\n─────────────────────────────────────────────────────")
    block2D_sizes = (8, 16, 32)
    for block_size in block2D_sizes
        @printf("Checking block size %d\n", block_size)
        forward2(block_size)
        validate_result(d_out, out, "out", B * C * (H ÷ 2) * (W ÷ 2))
    end
    println("Forward2 pass benchmarks:")
    for block_size in block2D_sizes
        elapsed_time = benchmark_kernel(repeat, () -> forward2(block_size))
        gflops = Float32(S) / elapsed_time * 1.0f3 / 1.0f9
        @printf("block2D_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops)
    end

    println("\n─────────────────────────────────────────────────────")
    println("Checking backward pass")
    upsample_backward_reference!(dout, dx, Int(B), Int(C), Int(H), Int(W))
    for block_size in block_sizes
        @printf("Checking block size %d\n", block_size)
        backward1(block_size)
        validate_result(d_dx, dx, "dx", S)
    end

    println("\nBackward pass benchmarks:")
    for block_size in block_sizes
        elapsed_time = benchmark_kernel(repeat, () -> backward1(block_size))
        gflops = Float32(S) / elapsed_time * 1.0f3 / 1.0f9
        @printf("block_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops)
    end

    println("\n─────────────────────────────────────────────────────")
    println("Checking backward2 pass")
    for block_size in block2D_sizes
        @printf("Checking block size %d\n", block_size)
        backward2(block_size)
        validate_result(d_dx, dx, "dx", S)
    end

    println("\nBackward2 pass benchmarks:")
    for block_size in block2D_sizes
        elapsed_time = benchmark_kernel(repeat, () -> backward2(block_size))
        gflops = Float32(S) / elapsed_time * 1.0f3 / 1.0f9
        @printf("block2D_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops)
    end
end

main(ARGS)
