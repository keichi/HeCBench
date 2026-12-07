# channelSum: per-channel sum and sum of squares of an integer tensor in
# NHWC and NCHW layouts. Ported from channelSum-omp; output follows channelSum-cuda.
# Usage: julia --project=../jacc-common main.jl <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels reduce one channel per block with cub::BlockReduce. Here
# each channel is split over G work items that add their partial sums
# atomically into out = [sum; sumsq] (zeroed before each call). Integer
# (wrapping) sums, so the order does not change the result.
const TARGET_ITEMS = 131072
groups(C, extent) = Int32(clamp(TARGET_ITEMS ÷ C, 1, extent))

# NHWC: X[i * C + c]; consecutive items are consecutive channels (coalesced)
@inline function nhwc_kernel(k, out, N::Int32, C::Int32, HxW::Int32, G::Int32, X)
    g, c = divrem((k - 1) % Int32, C)
    m_val = Int32(0); v_val = Int32(0)
    i = g
    while i < N * HxW
        @inbounds x = X[i * C + c + Int32(1)]
        m_val += x
        v_val += x * x
        i += G
    end
    JACC.@atomic :monotonic out[c + Int32(1)] += m_val
    JACC.@atomic :monotonic out[C + c + Int32(1)] += v_val
    return nothing
end

# NCHW: X[(n * C + c) * HxW + hw]; consecutive items are consecutive hw
@inline function nchw_kernel(k, out, N::Int32, C::Int32, HxW::Int32, G::Int32, X)
    c, g = divrem((k - 1) % Int32, G)
    m_val = Int32(0); v_val = Int32(0)
    for n in Int32(0):(N - Int32(1))
        base = (n * C + c) * HxW + Int32(1)
        hw = g
        while hw < HxW
            @inbounds x = X[base + hw]
            m_val += x
            v_val += x * x
            hw += G
        end
    end
    JACC.@atomic :monotonic out[c + Int32(1)] += m_val
    JACC.@atomic :monotonic out[C + c + Int32(1)] += v_val
    return nothing
end

function channel_sum!(kernel, out, N::Int32, C::Int32, HxW::Int32, G::Int32, X)
    fill!(out, Int32(0))
    JACC.parallel_for(range = Int(C) * Int(G), f = kernel, args = (out, N, C, HxW, G, X),
                      sync = false, shmem_size = 0)
end

function compute!(kernel, out, N, C, HxW, G, X, repeat)
    channel_sum!(kernel, out, N, C, HxW, G, X)  # JIT warm-up (the original times its cold launch)
    return elapsed_ns() do
        for _ in 1:repeat
            channel_sum!(kernel, out, N, C, HxW, G, X)
        end
    end
end

function ref_nchw(N, C, HxW, X)
    sum = zeros(Int32, C)
    for c in 0:(C - 1)
        m_val = Int32(0)
        for n in 0:(N - 1), hw in 0:(HxW - 1)
            m_val += X[(n * C + c) * HxW + hw + 1]
        end
        sum[c + 1] = m_val
    end
    return sum
end

function ref_nhwc(N, C, HxW, X)
    sum = zeros(Int32, C)
    for c in 0:(C - 1)
        m_val = Int32(0)
        for i in 0:(N * HxW - 1)
            m_val += X[i * C + c + 1]
        end
        sum[c + 1] = m_val
    end
    return sum
end

check(size, d, h) = all(i -> abs(d[i] - h[i]) <= 1, 1:size)

function main(args)
    if length(args) != 3
        @printf("Usage: %s <width> <height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    W, H, repeat = parse.(Int32, args)
    HxW = W * H

    N = Int32(1)
    while N <= 64
        C = Int32(32)
        while C <= 512
            @printf("\n(N=%d C=%d W=%d H=%d)\n", N, C, W, H)
            numel = N * C * W * H  # assume no integer overflow

            g = CRand(numel)
            h_X = Int32[crand(g) % Int32(256) for _ in 1:numel]

            d_X = JACC.array(h_X)
            d_out = JACC.zeros(Int32, 2 * C)

            t = compute!(nhwc_kernel, d_out, N, C, HxW, groups(C, N * HxW), d_X, repeat)
            h_sum = Array(d_out)[1:C]
            ok = check(C, h_sum, ref_nhwc(N, C, HxW, h_X))
            @printf("Average time of channel sum (nhwc): %f (ms)\n", (t * 1.0f-6) / repeat)
            @printf("Verification %s for channel sum (nhwc)\n", ok ? "PASS" : "FAIL")

            t = compute!(nchw_kernel, d_out, N, C, HxW, groups(C, HxW), d_X, repeat)
            h_sum = Array(d_out)[1:C]
            ok = check(C, h_sum, ref_nchw(N, C, HxW, h_X))
            @printf("Average time of channel sum (nchw): %f (ms)\n", (t * 1.0f-6) / repeat)
            @printf("Verification %s for channel sum (nchw)\n", ok ? "PASS" : "FAIL")

            finalize(d_X)
            C *= Int32(4)
        end
        N *= Int32(4)
    end
end

main(ARGS)
