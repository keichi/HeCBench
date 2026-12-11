# lrn: local response normalization (across channels), forward and backward,
# sweeping the work-group size. Ported from lrn-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# As in the original, the offset ignores d (tag 0 of data_off), so all D
# items of a (mb, c, h, w) write the same value to the same place.
@inline data_off(mb, c, d, h, w, stride_mb, C, H, W) = mb * stride_mb + c * H * W + h * W + w

@inline function lrn_fwd_kernel(i, src, dst, N::Int64, C::Int64, D::Int64, H::Int64, W::Int64,
                                stride_mb::Int64, ndims::Int64, wk_size::Int64, size::Int64,
                                alpha::Float32, beta::Float32, k::Float32)
    idx = Int64(i) - 1
    mb = (idx ÷ (C * D * H * W)) % N
    oc = (idx ÷ (D * H * W)) % C
    od = (idx ÷ (H * W)) % D
    oh = (idx ÷ W) % H
    ow = idx % W

    sum = 0.0f0
    half_size = (size - 1) ÷ 2
    c_st = max(oc - half_size + 0, Int64(0))
    c_en = min(oc + half_size + 1, C)
    for c in c_st:c_en-1
        @inbounds s = src[data_off(mb, c, od, oh, ow, stride_mb, C, H, W) + 1]
        sum = muladd(s, s, sum)  # nvcc contracts sum += s*s
    end
    sum = k + alpha * sum / size
    off = data_off(mb, oc, od, oh, ow, stride_mb, C, H, W) + 1
    @inbounds s = src[off]
    @inbounds dst[off] = s * sqrt(1.0f0 / (sqrt(sum) * sum))
    return nothing
end

@inline function get_omega(src, mb, oc, od, oh, ow, stride_mb, C, H, W, size, alpha, k)
    sum = Int32(0)  # `auto sum = 0;` in the original: an int, truncated after each add
    half_size = (size - 1) ÷ 2
    c_st = max(oc - half_size + 0, Int64(0))
    c_en = min(oc + half_size + 1, C)
    for c in c_st:c_en-1
        @inbounds s = src[data_off(mb, c, od, oh, ow, stride_mb, C, H, W) + 1]
        sum = unsafe_trunc(Int32, Float32(sum) + s * s)
    end
    return k + alpha * Float32(sum) / size
end

@inline function lrn_bwd_kernel(i, src, dst, diff_src, N::Int64, C::Int64, D::Int64, H::Int64, W::Int64,
                                stride_mb::Int64, ndims::Int64, wk_size::Int64, size::Int64,
                                alpha::Float32, beta::Float32, k::Float32)
    idx = Int64(i) - 1
    mb = (idx ÷ (C * D * H * W)) % N
    oc = (idx ÷ (D * H * W)) % C
    od = (idx ÷ (H * W)) % D
    oh = (idx ÷ W) % H
    ow = idx % W

    A = 0.0f0
    B = 0.0f0
    half_size = (size - 1) ÷ 2
    c_st = max(oc - half_size + 0, Int64(0))
    c_en = min(oc + half_size + 1, C)
    for c in c_st:c_en-1
        off = data_off(mb, c, od, oh, ow, stride_mb, C, H, W) + 1
        omega = get_omega(src, mb, c, od, oh, ow, stride_mb, C, H, W, size, alpha, k)
        omega_in_beta = sqrt(1.0f0 / (sqrt(omega) * omega))
        @inbounds dst_val = dst[off]
        tmp = omega_in_beta * dst_val
        if c == oc
            A = tmp
        end
        @inbounds src_val = src[off]
        B += src_val * tmp / omega
    end
    off = data_off(mb, oc, od, oh, ow, stride_mb, C, H, W) + 1
    @inbounds src_val = src[off]
    B *= 2.0f0 * alpha * beta * src_val / size
    @inbounds diff_src[off] = A - B
    return nothing
end

# duration_cast<microseconds>(...).count() / 1e6f
secs(t_ns) = Float32(t_ns ÷ 1000) / 1.0f6

function Forward(repeat)
    ndims = 5
    size = 5
    alpha = 0.000122f0
    beta = 0.750000f0
    k = 1.000000f0
    N = 6
    C = 150
    D = 100
    H = 160
    W = 160
    stride_mb = C * D * H * W
    wk_size = N * C * D * H * W

    src = Vector{Float32}(undef, wk_size)
    dst = zeros(Float32, wk_size)

    g = CRand(123)
    for i in 1:wk_size
        src[i] = Float32(crand(g)) / Float32(2147483647)
    end

    src_mem = JACC.array(src)
    dst_mem = JACC.array(dst)

    args = (src_mem, dst_mem, N, C, D, H, W, stride_mb, ndims, wk_size, size, alpha, beta, k)
    launch(wg_size) = JACC.parallel_for(range = wk_size, f = lrn_fwd_kernel, args = args,
                                        threads = wg_size, shmem_size = 0, sync = false)
    launch(64)  # JIT warm-up; the kernel is idempotent

    println("Sweep the work-group sizes from 64 to 512")
    wg_size = 64
    while wg_size <= 512
        t = elapsed_ns() do
            for _ in 1:repeat
                launch(wg_size)
            end
        end
        time = secs(t)
        @printf("Average execution time of lrn_fwd_kernel: %.6f sec \n", time / repeat)
        data_inGB = (2 * wk_size * sizeof(Float32)) / 1.0f9
        bandwidth = data_inGB * repeat / time
        @printf("Kernel bandwidth: %.6f GB/s \n", bandwidth)
        wg_size *= 2
    end

    copyto!(dst, dst_mem)
    checksum = 0.0
    for i in 1:wk_size
        checksum += dst[i]
    end
    @printf("Checksum: %f\n", checksum / wk_size)
end

function Backward(repeat)
    ndims = 5
    size = 5
    alpha = 0.000122f0
    beta = 0.750000f0
    k = 1.000000f0
    N = 5
    C = 150
    D = 100
    H = 160
    W = 160
    stride_mb = C * D * H * W
    wk_size = N * C * D * H * W

    src = Vector{Float32}(undef, wk_size)
    dst = Vector{Float32}(undef, wk_size)

    g = CRand(123)
    for i in 1:wk_size
        src[i] = Float32(crand(g)) / Float32(2147483647)
    end
    # diff_src starts as a copy of src; the kernel overwrites what it writes

    src_mem = JACC.array(src)
    diff_src_mem = JACC.array(src)
    dst_mem = JACC.array(src)

    args = (src_mem, dst_mem, diff_src_mem, N, C, D, H, W, stride_mb, ndims, wk_size, size, alpha, beta, k)
    launch(wg_size) = JACC.parallel_for(range = wk_size, f = lrn_bwd_kernel, args = args,
                                        threads = wg_size, shmem_size = 0, sync = false)
    launch(64)  # JIT warm-up; the kernel is idempotent

    println("Sweep the work-group sizes from 64 to 512")
    wg_size = 64
    while wg_size <= 512
        t = elapsed_ns() do
            for _ in 1:repeat
                launch(wg_size)
            end
        end
        time = secs(t)
        @printf("Average execution time of lrn_bwd_kernel: %.6f sec \n", time / repeat)
        data_inGB = (3 * wk_size * sizeof(Float32)) / 1.0f9
        bandwidth = data_inGB * repeat / time
        @printf("Kernel bandwidth: %.6f GB/s \n", bandwidth)
        wg_size *= 2
    end

    # as in the original, the checksum is over dst (an unchanged copy of src)
    copyto!(dst, dst_mem)
    checksum = 0.0
    for i in 1:wk_size
        checksum += dst[i]
    end
    @printf("Checksum: %f\n", checksum / wk_size)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    Forward(repeat)
    GC.gc()
    Backward(repeat)
end

main(ARGS)
