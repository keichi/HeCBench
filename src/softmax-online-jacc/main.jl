# softmax-online: row-wise softmax over (B*T, V) logits, baseline and online
# (single-pass max and sum) variants.
# Ported from softmax-online-cuda (-omp has a different design: one row per
# team, no kernel 3, block sizes from 64).
# Usage: julia --project=../jacc-common main.jl [kernel_num 1-4]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels reduce a row across a warp (kernels 1-3: cub::WarpReduce,
# cg::reduce, __shfl_down_sync) or a block (kernel 4: shared-memory tree).
# JACC has no warp or block cooperation, so each kernel becomes launches:
# L lanes per row (L = 32, or the block size for kernel 4) write their
# strided partials, one item per row folds the L partials in the tree order
# (pairs (t, t + stride), stride halving: lane 0's result of a shfl_down or
# shared-memory tree), and L lanes per row write the outputs.

# -inf - -inf is NaN: use 0 as the exp shift while the running max is -inf
@inline softmax_exp_shift(m::Float32) = m == -Inf32 ? 0.0f0 : m

# kernel 2 (cg::reduce op)
@inline function reduce_sum_max_op(am::Float32, as::Float32, bm::Float32, bs::Float32)
    a_bigger = am > bm
    big_m, big_s = a_bigger ? (am, as) : (bm, bs)
    sm_m, sm_s = a_bigger ? (bm, bs) : (am, as)
    shift = softmax_exp_shift(big_m)
    return big_m, big_s + sm_s * exp(sm_m - shift)
end

# kernel 3 (shfl_down step)
@inline function shfl_step_op(maxval::Float32, sumval::Float32, om::Float32, os::Float32)
    if om > maxval
        sumval *= exp(maxval - om)
        maxval = om
    else
        os *= exp(om - softmax_exp_shift(maxval))
    end
    return maxval, sumval + os
end

# lane partials: pm/ps[row * L + lane + 1]
@inline function partial_kernel(i, kind::Int32, x, pm, ps, rmax, C::Int32, L::Int32)
    row, lane = divrem((i - 1) % Int32, L)
    base = row * C
    if kind == Int32(1)       # baseline, pass 1: max
        maxval = -Inf32
        for j in lane:L:C - Int32(1)
            maxval = max(@inbounds(x[base + j + Int32(1)]), maxval)
        end
        @inbounds pm[i] = maxval
    elseif kind == Int32(5)   # baseline, pass 2: sum of exp
        m = @inbounds rmax[row + Int32(1)]
        sumval = 0.0f0
        for j in lane:L:C - Int32(1)
            sumval += exp(@inbounds(x[base + j + Int32(1)]) - m)
        end
        @inbounds ps[i] = sumval
    elseif kind == Int32(2)   # online (cooperative groups)
        m = -Inf32
        s = 0.0f0
        for j in lane:L:C - Int32(1)
            m, s = reduce_sum_max_op(m, s, @inbounds(x[base + j + Int32(1)]), 1.0f0)
        end
        @inbounds pm[i] = m
        @inbounds ps[i] = s
    elseif kind == Int32(3)   # online 2 (shuffles)
        maxval = -Inf32
        sumval = 0.0f0
        for j in lane:L:C - Int32(1)
            xi = @inbounds x[base + j + Int32(1)]
            bigger = max(maxval, xi)
            shift = softmax_exp_shift(bigger)
            sumval = sumval * exp(maxval - shift) + exp(xi - shift)
            maxval = bigger
        end
        @inbounds pm[i] = maxval
        @inbounds ps[i] = sumval
    else                      # online 3 (block of L threads)
        maxval = -Inf32
        sumval = 0.0f0
        for j in lane:L:C - Int32(1)
            v = @inbounds x[base + j + Int32(1)]
            bigger = max(maxval, v)
            shift = softmax_exp_shift(bigger)
            if v > maxval
                sumval *= exp(maxval - shift)
                maxval = v
            end
            sumval += exp(v - shift)
        end
        @inbounds pm[i] = maxval
        @inbounds ps[i] = sumval
    end
    return nothing
end

# one item per row: fold its L partials in place, write the row's max and sum
@inline function fold_kernel(row, kind::Int32, pm, ps, rmax, rsum, L::Int32)
    b = (row - 1) * L
    if kind == Int32(1)        # max
        stride = L >> 1
        while stride > 0
            for t in Int32(1):stride
                @inbounds pm[b + t] = max(pm[b + t], pm[b + t + stride])
            end
            stride >>= 1
        end
        @inbounds rmax[row] = pm[b + 1]
    elseif kind == Int32(5)    # sum
        stride = L >> 1
        while stride > 0
            for t in Int32(1):stride
                @inbounds ps[b + t] = ps[b + t] + ps[b + t + stride]
            end
            stride >>= 1
        end
        @inbounds rsum[row] = ps[b + 1]
    elseif kind == Int32(4)    # block tree: max, then sum of rescaled partial sums
        row_max = -Inf32       # max is exact in any order
        for t in Int32(1):L
            row_max = max(row_max, @inbounds pm[b + t])
        end
        for t in Int32(1):L
            @inbounds ps[b + t] = ps[b + t] * exp(pm[b + t] - row_max)
        end
        stride = L >> 1
        while stride > 0
            for t in Int32(1):stride
                @inbounds ps[b + t] = ps[b + t] + ps[b + t + stride]
            end
            stride >>= 1
        end
        @inbounds rmax[row] = row_max
        @inbounds rsum[row] = ps[b + 1]
    else                       # kernels 2 and 3: (max, sum) pairs
        stride = L >> 1
        while stride > 0
            for t in Int32(1):stride
                am = @inbounds pm[b + t]; as = @inbounds ps[b + t]
                bm = @inbounds pm[b + t + stride]; bs = @inbounds ps[b + t + stride]
                m, s = kind == Int32(2) ? reduce_sum_max_op(am, as, bm, bs) : shfl_step_op(am, as, bm, bs)
                @inbounds pm[b + t] = m
                @inbounds ps[b + t] = s
            end
            stride >>= 1
        end
        @inbounds rmax[row] = pm[b + 1]
        @inbounds rsum[row] = ps[b + 1]
    end
    return nothing
end

# L lanes per row write y = exp(x - max) / sum, strided as in the original
@inline function output_kernel(i, y, x, rmax, rsum, C::Int32, L::Int32)
    row, lane = divrem((i - 1) % Int32, L)
    base = row * C
    m = @inbounds rmax[row + Int32(1)]
    s = @inbounds rsum[row + Int32(1)]
    for j in lane:L:C - Int32(1)
        @inbounds y[base + j + Int32(1)] = exp(x[base + j + Int32(1)] - m) / s
    end
    return nothing
end

function softmax_forward(kernel_num, out, inp, N::Int32, C::Int32, warp_size, block_size, s)
    if !(1 <= kernel_num <= 4)
        println("Invalid kernel number")
        exit(1)
    end
    L = Int32(kernel_num == 4 ? block_size : warp_size)
    # lanes of one row in one block, as in the original (block_size threads)
    thr = kernel_num == 4 ? block_size : 256
    k = Int32(kernel_num)
    if k == Int32(1)
        JACC.parallel_for(range = N * L, f = partial_kernel, args = (Int32(1), inp, s.pm, s.ps, s.rmax, C, L),
                          sync = false, shmem_size = 0, threads = thr)
        JACC.parallel_for(range = N, f = fold_kernel, args = (Int32(1), s.pm, s.ps, s.rmax, s.rsum, L),
                          sync = false, shmem_size = 0, threads = 64)
        JACC.parallel_for(range = N * L, f = partial_kernel, args = (Int32(5), inp, s.pm, s.ps, s.rmax, C, L),
                          sync = false, shmem_size = 0, threads = thr)
        JACC.parallel_for(range = N, f = fold_kernel, args = (Int32(5), s.pm, s.ps, s.rmax, s.rsum, L),
                          sync = false, shmem_size = 0, threads = 64)
    else
        JACC.parallel_for(range = N * L, f = partial_kernel, args = (k, inp, s.pm, s.ps, s.rmax, C, L),
                          sync = false, shmem_size = 0, threads = thr)
        JACC.parallel_for(range = N, f = fold_kernel, args = (k, s.pm, s.ps, s.rmax, s.rsum, L),
                          sync = false, shmem_size = 0, threads = 64)
    end
    JACC.parallel_for(range = N * L, f = output_kernel, args = (out, inp, s.rmax, s.rsum, C, L),
                      sync = false, shmem_size = 0, threads = thr)
    JACC.synchronize()  # cudaDeviceSynchronize in each wrapper
end

# reference.h
function softmax_forward_cpu(out, inp, N, C)
    Threads.@threads for i in 0:N-1
        off = i * C
        maxval = -Inf32
        for j in 1:C
            if inp[off + j] > maxval
                maxval = inp[off + j]
            end
        end
        sum = 0.0
        for j in 1:C
            out[off + j] = exp(inp[off + j] - maxval)
            sum += out[off + j]
        end
        norm = 1.0f0 / Float32(sum)
        for j in 1:C
            out[off + j] *= norm
        end
    end
end

function validate_result(out_gpu, device_result, cpu_reference, name, num_elements, tolerance::Float32)
    copyto!(out_gpu, device_result)
    nfaults = 0
    epsilon = eps(Float32)  # FLT_EPSILON
    for i in 1:num_elements
        r = cpu_reference[i]
        isfinite(r) || continue
        t_eff = tolerance + abs(r) * epsilon
        if abs(r - out_gpu[i]) > t_eff
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, r, out_gpu[i])
            nfaults += 1
            nfaults >= 10 && exit(1)
        end
    end
    nfaults > 0 && exit(1)
end

function main(args)
    g = CRand(0)
    B = Int32(8)
    T = Int32(1024)
    V = Int32(50257)
    N = B * T
    n = Int(N) * V

    out = Vector{Float32}(undef, n)
    inp = Vector{Float32}(undef, n)
    rmaxf = Float32(2147483647)
    for i in 1:n
        inp[i] = Float32((Float32(crand(g)) / rmaxf) * 2.0 - 1.0)  # range -1..1
    end
    outliers = Int32[crand(g) % V for _ in 1:Int(N) * 3]
    for k in 0:2, j in 0:N-1
        inp[j * V + outliers[j * 3 + k + 1] + 1] *= 20
    end

    d_inp = JACC.array(inp)
    d_out = JACC.array(Float32, n)

    kernel_num = length(args) > 0 ? something(tryparse(Int, args[1]), 0) : 2
    if kernel_num > 1
        @printf("Using kernel online %d\n", kernel_num)
    else
        @printf("Using kernel baseline %d\n", kernel_num)
    end

    warp_size = 32  # props.warpSize
    # scratch: lane partials for up to 1024 lanes per row, row max and sum
    s = (pm = JACC.array(Float32, Int(N) * 1024), ps = JACC.array(Float32, Int(N) * 1024),
         rmax = JACC.array(Float32, N), rsum = JACC.array(Float32, N))

    softmax_forward_cpu(out, inp, N, V)
    let max_el = -Inf32
        for i in 1:n
            max_el = max(max_el, out[i])
        end
        @assert max_el > 1e-4
        @printf("Largest output is: %f\n", max_el)
    end

    out_gpu = Vector{Float32}(undef, n)
    j = warp_size
    while j <= 1024
        @printf("Checking block size %d.\n", j)
        softmax_forward(kernel_num, d_out, d_inp, N, V, warp_size, j, s)
        validate_result(out_gpu, d_out, out, "out", n, 1.0f-4)
        j *= 2
    end

    @printf("All results match. Starting benchmarks.\n\n")

    j = warp_size
    while j <= 1024
        block_size = j
        repeat_times = 100
        elapsed_time = 0.0f0
        work = () -> softmax_forward(kernel_num, d_out, d_inp, N, V, warp_size, block_size, s)
        for _ in 1:repeat_times
            elapsed_time += Float32(elapsed_ns(work) / 1e6)
        end
        elapsed_time /= repeat_times
        @printf("block_size %4d | time %.4f ms | per token %.2f µs\n", block_size, elapsed_time,
                elapsed_time * 1000 / (B * T))
        j *= 2
    end
end

main(ARGS)
