# channelShuffle: channel shuffle of NHWC and NCHW tensors.
# Ported from channelShuffle-cuda. Usage: julia --project=../jacc-common main.jl <group size> <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_THREADS = 256
const sdiv = Core.Intrinsics.sdiv_int  # C division; divisors are nonzero
const srem = Core.Intrinsics.srem_int

# One work item per output element. The CUDA kernel's NCHW grid (S, N, C)
# flattens to the same order as Y.
@inline function ChannelShuffleNCHWKernel(i, G::Int32, K::Int32, HxW::Int32, X, Y)
    C = G * K
    e = (i - 1) % Int32
    nc = sdiv(e, HxW)
    s = e - nc * HxW
    n = sdiv(nc, C)
    c = nc - n * C
    g = srem(c, G)
    k = sdiv(c, G)
    @inbounds Y[i] = X[(n * C + g * K + k) * HxW + s + Int32(1)]
    return nothing
end

# The CUDA kernel stages one pixel's C channels in shared memory and then
# gathers from it; here each work item gathers its element straight from
# global memory (no block cooperation needed).
@inline function ChannelShuffleNHWCKernel(i, G::Int32, K::Int32, X, Y)
    C = G * K
    e = (i - 1) % Int32
    o = sdiv(e, C)
    c = e - o * C
    g = srem(c, G)
    k = sdiv(c, G)
    @inbounds Y[i] = X[o * C + g * K + k + Int32(1)]
    return nothing
end

function ChannelShuffleNCHW(X, N, C, G, numel, Y, repeat)
    (C % G != 0 || numel < N * C) && return false, 0
    K = C ÷ G
    HxW = numel ÷ (N * C)
    n = N * C * HxW
    a = (Int32(G), Int32(K), Int32(HxW), X, Y)
    JACC.parallel_for(range = n, f = ChannelShuffleNCHWKernel, args = a, shmem_size = 0)  # warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = ChannelShuffleNCHWKernel, args = a,
                              sync = false, threads = NUM_THREADS, shmem_size = 0)
        end
    end
    return true, time
end

function ChannelShuffleNHWC(X, N, C, G, numel, Y, repeat)
    (C % G != 0 || numel < N * C) && return false, 0
    K = C ÷ G
    HxW = numel ÷ (N * C)
    C > 512 && return true, 0  # the original launches no kernel
    n = N * HxW * C
    a = (Int32(G), Int32(K), X, Y)
    JACC.parallel_for(range = n, f = ChannelShuffleNHWCKernel, args = a, shmem_size = 0)  # warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = ChannelShuffleNHWCKernel, args = a,
                              sync = false, threads = NUM_THREADS, shmem_size = 0)
        end
    end
    return true, time
end

# reference.h. The original repeats the NHWC reference `repeat` times with
# the same result; it runs once here.
function ChannelShuffleNCHW_cpu(X, N, C, G, numel, Y)
    (C % G != 0 || numel < N * C) && return false
    K = C ÷ G
    HxW = numel ÷ (N * C)
    Threads.@threads for n in 0:(N - 1)
        for c in 0:(C - 1), s in 0:(HxW - 1)
            Y[(n * C + c) * HxW + s + 1] = X[(n * C + (c % G) * K + c ÷ G) * HxW + s + 1]
        end
    end
    return true
end

function ChannelShuffleNHWC_cpu(X, N, C, G, numel, Y)
    (C % G != 0 || numel < N * C) && return false
    K = C ÷ G
    HxW = numel ÷ (N * C)
    O = N * HxW
    C > 512 && return true
    Threads.@threads for o in 0:(O - 1)
        for i in 0:(C - 1)
            Y[o * C + i + 1] = X[o * C + (i % G) * K + i ÷ G + 1]
        end
    end
    return true
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <group size> <width> <height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    G, W, H, repeat = parse.(Int, args)

    # limited by the global device memory
    N = 1
    while N <= 64
        C = 32
        while C <= 512
            @printf("\n(N=%d C=%d W=%d H=%d)\n", N, C, W, H)
            numel = N * C * W * H

            local d_X, d_Y
            try
                d_X = JACC.zeros(Float32, numel)
                d_Y = JACC.zeros(Float32, numel)
            catch
                @printf("Device memory allocation failed. Exit\n")
                return
            end

            h_X = Float32[Float32(i) / Float32(numel) for i in 0:(numel - 1)]
            h_Y_ref = Vector{Float32}(undef, numel)
            copyto!(d_X, h_X)

            ok, time = ChannelShuffleNHWC(d_X, N, C, G, numel, d_Y, repeat)
            ChannelShuffleNHWC_cpu(h_X, N, C, G, numel, h_Y_ref)
            h_Y = Array(d_Y)
            if reinterpret(UInt32, h_Y) != reinterpret(UInt32, h_Y_ref)  # memcmp
                @printf("Failed to pass channel shuffle (NHWC) check\n")
            else
                @printf("Average time of channel shuffle (NHWC): %f (ms)\n", (time * 1.0f-6) / repeat)
            end

            ok, time = ChannelShuffleNCHW(d_X, N, C, G, numel, d_Y, repeat)
            ChannelShuffleNCHW_cpu(h_X, N, C, G, numel, h_Y_ref)
            h_Y = Array(d_Y)
            if reinterpret(UInt32, h_Y) != reinterpret(UInt32, h_Y_ref)
                @printf("Failed to pass channel shuffle (NCHW) check\n")
            else
                @printf("Average time of channel shuffle (NCHW): %f (ms)\n", (time * 1.0f-6) / repeat)
            end

            finalize(d_X); finalize(d_Y)
            h_X = h_Y = h_Y_ref = nothing
            GC.gc()
            C *= 4
        end
        N *= 4
    end
end

main(ARGS)
