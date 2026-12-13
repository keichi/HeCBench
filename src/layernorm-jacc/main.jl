# layernorm: GPT-2 layernorm forward pass, three kernels at six block sizes.
# Ported from layernorm-cuda (output follows -cuda; -omp has the same kernels).
# Usage: julia --project=../jacc-common main.jl <batch size> <sequence length> <channel length> <repeat>
#
# Kernel 0 is one block per row with a block reduction; kernels 1 and 2 are one
# warp per row with cg::reduce. Both keep CUDA's launch shape (threads = block
# size) and replace the warp shuffles by shared memory: values are written,
# JACC.sync_workgroup, then each work item sums its warp's 32 values in the
# butterfly's order (tree32), so the reduction order is CUDA's.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline rsqrt(x::Float32) = @fastmath 1.0f0 / sqrt(x)   # rsqrtf

# Sum of 32 shared values in the order of a shuffle butterfly (offsets 16..1,
# val = partner + val, as WarpReduce and cg::reduce compute it): lane 0's
# result, which every lane gets bit for bit. Every work item computes it from
# shared memory after one barrier instead of five shuffle steps.
@inline function tree32(sh, base::Int32, n::Int32 = Int32(32))
    v = ntuple(k -> k <= n ? (@inbounds sh[base + Int32(k)]) : 0.0f0, Val(32))
    v16 = ntuple(k -> v[k + 16] + v[k], Val(16))
    v8 = ntuple(k -> v16[k + 8] + v16[k], Val(8))
    v4 = ntuple(k -> v8[k + 4] + v8[k], Val(4))
    v2 = ntuple(k -> v4[k + 2] + v4[k], Val(2))
    return v2[2] + v2[1]
end

# BlockReduce<SumOp, float> from rmsnorm-cuda/reduce.cuh in region r (0 or 1)
# of sh: BS per-thread values, then the per-warp sums. The two regions let the
# second reduction start without a barrier after the first one's reads (CUDA's
# second BlockReduce races there with readers of smem[0]).
@inline function block_reduce!(sh, t::Int32, v::Float32, r::Int32, ::Val{BS}) where {BS}
    base = r * Int32(BS + 33)
    @inbounds sh[base + t + Int32(1)] = v
    JACC.sync_workgroup()
    if t & Int32(31) == Int32(0)
        @inbounds sh[base + Int32(BS) + (t >> Int32(5)) + Int32(1)] = tree32(sh, base + t)
    end
    JACC.sync_workgroup()
    if t == Int32(0)
        @inbounds sh[base + Int32(BS + 33)] = tree32(sh, base + Int32(BS), Int32((BS + 31) ÷ 32))
    end
    JACC.sync_workgroup()
    return @inbounds sh[base + Int32(BS + 33)]
end

# per-warp reduction (cg::reduce) in region r of sh
@inline function warp_reduce!(sh, t::Int32, v::Float32, r::Int32, ::Val{BS}) where {BS}
    base = r * Int32(BS + 33)
    @inbounds sh[base + t + Int32(1)] = v
    JACC.sync_workgroup()
    if t & Int32(31) == Int32(0)
        @inbounds sh[base + t + Int32(1)] = tree32(sh, base + t)
    end
    JACC.sync_workgroup()
    return @inbounds sh[base + (t & ~Int32(31)) + Int32(1)]
end

@inline function kernel0(i, out, mean, rstd, inp, weight, bias, C::Int32,
                         ::Val{BS}, ::Val{U}, tmpl) where {BS,U}
    sh = shared_inline(tmpl)
    bid, t = divrem((i - 1) % Int32, Int32(BS))
    base = bid * C
    start = t * Int32(U)
    stride = Int32(BS * U)

    local_sum = 0.0f0
    off = start
    while off < C
        @inbounds for k in Int32(1):Int32(U)
            local_sum += inp[base + off + k]
        end
        off += stride
    end
    mean_sum = block_reduce!(sh, t, local_sum, Int32(0), Val(BS)) / Float32(C)
    if t == Int32(0)
        @inbounds mean[bid + Int32(1)] = mean_sum
    end

    local_sum = 0.0f0
    off = start
    while off < C
        @inbounds for k in Int32(1):Int32(U)
            diff = inp[base + off + k] - mean_sum
            local_sum += diff * diff
        end
        off += stride
    end
    mean_square = block_reduce!(sh, t, local_sum, Int32(1), Val(BS)) / Float32(C)
    s = rsqrt(mean_square + 1.0f-5)
    if t == Int32(0)
        @inbounds rstd[bid + Int32(1)] = s
    end

    off = start
    while off < C
        @inbounds for k in Int32(1):Int32(U)
            n = (inp[base + off + k] - mean_sum) * s
            out[base + off + k] = n * weight[off + k] + bias[off + k]
        end
        off += stride
    end
    return nothing
end

# kernels 1 (two-pass variance) and 2 (var = E[x^2] - E[x]^2); one warp per row.
# Every work item reaches the barriers, rows past N only skip the work.
@inline function kernel12(i, out, mean, rstd, inp, weight, bias, N::Int32, C::Int32,
                          ::Val{BS}, ::Val{K}, tmpl) where {BS,K}
    sh = shared_inline(tmpl)
    bid, t = divrem((i - 1) % Int32, Int32(BS))
    lane = t & Int32(31)
    idx = bid * Int32(BS ÷ 32) + (t >> Int32(5))
    active = idx < N
    base = active ? idx * C : Int32(0)

    if K == 1
        sum = 0.0f0
        c = lane
        while active && c < C
            @inbounds sum += inp[base + c + Int32(1)]
            c += Int32(32)
        end
        sum = warp_reduce!(sh, t, sum, Int32(0), Val(BS))
        m = sum / Float32(C)
        if active && lane == Int32(0)
            @inbounds mean[idx + Int32(1)] = m
        end
        sum = 0.0f0
        c = lane
        while active && c < C
            @inbounds diff = inp[base + c + Int32(1)] - m
            sum += diff * diff
            c += Int32(32)
        end
        sum = warp_reduce!(sh, t, sum, Int32(1), Val(BS))
        s = rsqrt(sum / Float32(C) + 1.0f-5)
    else
        sum = 0.0f0
        sum2 = 0.0f0
        c = lane
        while active && c < C
            @inbounds xi = inp[base + c + Int32(1)]
            sum += xi
            sum2 += xi * xi
            c += Int32(32)
        end
        sum = warp_reduce!(sh, t, sum, Int32(0), Val(BS))
        sum2 = warp_reduce!(sh, t, sum2, Int32(1), Val(BS))
        sum /= Float32(C)
        sum2 /= Float32(C)
        m = sum
        var = sum2 - sum * sum
        s = rsqrt(var + 1.0f-5)
        if active && lane == Int32(0)
            @inbounds mean[idx + Int32(1)] = m
        end
    end
    if active && lane == Int32(0)
        @inbounds rstd[idx + Int32(1)] = s
    end
    c = lane
    while active && c < C
        @inbounds n = s * (inp[base + c + Int32(1)] - m)
        @inbounds out[base + c + Int32(1)] = n * weight[c + Int32(1)] + bias[c + Int32(1)]
        c += Int32(32)
    end
    return nothing
end

function layernorm_forward(::Val{K}, ::Val{BS}, out, mean, rstd, inp, weight, bias,
                           N::Int32, C::Int32) where {K,BS}
    tmpl = SharedZeros{Float32,2 * (BS + 33)}()
    shm = 2 * (BS + 33) * sizeof(Float32)
    if K == 0
        if C % Int32(4) == 0
            JACC.parallel_for(range = Int(N) * BS, f = kernel0,
                              args = (out, mean, rstd, inp, weight, bias, C, Val(BS), Val(4), tmpl),
                              sync = false, threads = BS, shmem_size = shm)
        else
            JACC.parallel_for(range = Int(N) * BS, f = kernel0,
                              args = (out, mean, rstd, inp, weight, bias, C, Val(BS), Val(1), tmpl),
                              sync = false, threads = BS, shmem_size = shm)
        end
    else
        grid = cld(Int(N) * 32, BS)
        JACC.parallel_for(range = grid * BS, f = kernel12,
                          args = (out, mean, rstd, inp, weight, bias, N, C, Val(BS), Val(K), tmpl),
                          sync = false, threads = BS, shmem_size = shm)
    end
    JACC.synchronize()   # cudaDeviceSynchronize in every call
end

# benchmark_kernel: wall time of each call (launch + synchronize), averaged
function bench(k::Val, bs::Val, args, repeat)
    work = () -> for r in 1:repeat
        layernorm_forward(k, bs, args...)
    end
    return elapsed_ns(work)
end

function layernorm_forward_cpu!(out, mean, rstd, inp, weight, bias, B, T, C)
    eps = 1.0f-5
    for b in 0:B-1, t in 0:T-1
        x = b * T * C + t * C
        m = 0.0f0
        for i in 1:C
            m += inp[x + i]
        end
        m = m / Float32(C)
        v = 0.0f0
        for i in 1:C
            xshift = inp[x + i] - m
            v += xshift * xshift
        end
        v = v / Float32(C)
        s = 1.0f0 / sqrt(v + eps)
        for i in 1:C
            n = s * (inp[x + i] - m)
            o = n * weight[i] + bias[i]
            out[x + i] = o
        end
        mean[b * T + t + 1] = m
        rstd[b * T + t + 1] = s
    end
end

function validate_result(d, ref::Vector{Float32}, name, n, tolerance::Float32)
    h = Array(d)
    nfaults = 0
    for i in 1:n
        isfinite(ref[i]) || continue
        t_eff = tolerance + abs(ref[i]) * eps(Float32)
        if abs(ref[i] - h[i]) > t_eff
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, ref[i], h[i])
            nfaults += 1
            nfaults >= 10 && exit(1)
        end
    end
    nfaults > 0 && exit(1)
end

function make_random_float(g, n)
    arr = Vector{Float32}(undef, n)
    for i in 1:n
        arr[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * 2.0f0 - 1.0f0
    end
    return arr
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <batch size> <sequence length> <channel length> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    B = parse(Int, args[1])
    T = parse(Int, args[2])
    C = parse(Int, args[3])
    repeat = parse(Int, args[4])

    g = CRand(0)
    out = Vector{Float32}(undef, B * T * C)
    mean = Vector{Float32}(undef, B * T)
    rstd = Vector{Float32}(undef, B * T)
    inp = make_random_float(g, B * T * C)
    weight = make_random_float(g, C)
    bias = make_random_float(g, C)

    d_out = JACC.array(Float32, B * T * C)
    d_mean = JACC.array(Float32, B * T)
    d_rstd = JACC.array(Float32, B * T)
    d_inp = JACC.array(inp)
    d_weight = JACC.array(weight)
    d_bias = JACC.array(bias)
    fargs = (d_out, d_mean, d_rstd, d_inp, d_weight, d_bias, Int32(B * T), Int32(C))

    block_sizes = (32, 64, 128, 256, 512, 1024)

    # the reference does not depend on the kernel: computed once, not per kernel
    layernorm_forward_cpu!(out, mean, rstd, inp, weight, bias, B, T, C)

    for kernel_num in 0:2
        @printf("Using kernel %d\n", kernel_num)
        for block_size in block_sizes
            @printf("Checking block size %d.\n", block_size)
            # cleared so a kernel cannot pass on the previous kernel's results
            fill!(d_out, 1.0f6); fill!(d_mean, 1.0f6); fill!(d_rstd, 1.0f6)
            layernorm_forward(Val(kernel_num), Val(block_size), fargs...)
            validate_result(d_out, out, "out", B * T * C, 1.0f-5)
            validate_result(d_mean, mean, "mean", B * T, 1.0f-5)
            validate_result(d_rstd, rstd, "rstd", B * T, 1.0f-5)
        end

        @printf("All results match. Starting benchmarks.\n\n")

        for block_size in block_sizes
            bench(Val(kernel_num), Val(block_size), fargs, 0)   # compile the timed closure
            t = bench(Val(kernel_num), Val(block_size), fargs, repeat)
            elapsed_time = Float32(t * 1e-6) / repeat
            memory_ops = (2 * B * T * C) * 4
            memory_bandwidth = memory_ops / elapsed_time / 1e6
            @printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n",
                    block_size, elapsed_time, memory_bandwidth)
        end
    end
end

main(ARGS)
