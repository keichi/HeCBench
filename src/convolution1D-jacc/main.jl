# convolution1D: 1D convolution with mask widths 3..9 in FP64, FP32 and
# INT16, three kernels (basic, tiled, tiled + caching) at block sizes 64..1024.
# Ported from convolution1D-omp, with -cuda's output lines (block size in
# the timing line).
# Usage: julia --project=../jacc-common main.jl <input_width> <repeat>
#
# The mask lives in __constant__ memory in CUDA; here it is a device array.
# The tiles CUDA stages in shared memory are only a cache: the tiled kernel
# reads the halo from global memory (zero outside the input, as the tile's
# halo), and the tiled-caching kernel, which reads in-tile cells from the
# tile and the rest from global memory, is the basic kernel when everything
# comes from global memory. The block size is passed as `threads`.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_MASK_WIDTH = 10
const MAX_BLOCK_SIZE = 1024

@inline function conv1d(w, mask, in, out::AbstractVector{T}, input_width::Int32, mask_width::Int32) where {T}
    i = (w - 1) % Int32
    s = zero(T)
    start = i - mask_width ÷ Int32(2)
    for j in Int32(0):(mask_width - Int32(1))
        if start + j >= Int32(0) && start + j < input_width
            @inbounds s += in[start + j + 1] * mask[j + 1]
        end
    end
    @inbounds out[i + 1] = s
    return nothing
end

@inline function conv1d_tiled(w, mask, in, out::AbstractVector{T}, input_width::Int32, mask_width::Int32) where {T}
    i = (w - 1) % Int32
    s = zero(T)
    start = i - mask_width ÷ Int32(2)
    for j in Int32(0):(mask_width - Int32(1))
        k = start + j
        @inbounds v = (k < Int32(0) || k >= input_width) ? zero(T) : in[k + 1]
        @inbounds s += v * mask[j + 1]
    end
    @inbounds out[i + 1] = s
    return nothing
end

function reference(h_in::Vector{T}, d_out::Vector{T}, mask, input_width, mask_width) where {T}
    ok = true
    for i in 0:(input_width - 1)
        s = zero(T)
        start = i - mask_width ÷ 2
        for j in 0:(mask_width - 1)
            if start + j >= 0 && start + j < input_width
                s += h_in[start + j + 1] * mask[j + 1]
            end
        end
        if abs(Float64(s) - Float64(d_out[i + 1])) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function conv1D(::Type{T}, input_width::Int, mask_width::Int, repeat::Int) where {T}
    h_mask = ones(T, MAX_MASK_WIDTH)
    g = CRand(123)
    a = T[T(crand(g) % 256) for _ in 1:input_width]
    b = Vector{T}(undef, input_width)

    d_a = JACC.array(a)
    d_b = JACC.array(T, input_width)
    d_mask = JACC.array(h_mask[1:mask_width])
    args = (d_mask, d_a, d_b, Int32(input_width), Int32(mask_width))

    for (kernel, label) in ((conv1d, "conv1d"), (conv1d_tiled, "conv1d-tiled"),
                            (conv1d, "conv1d-tiled-caching"))
        # JIT warm-up
        JACC.parallel_for(range = input_width, f = kernel, args = args, threads = 64,
                          sync = true, shmem_size = 0)
        bs = 64
        while bs <= MAX_BLOCK_SIZE
            t = elapsed_ns() do
                for _ in 1:repeat
                    JACC.parallel_for(range = input_width, f = kernel, args = args,
                                      threads = bs, sync = false, shmem_size = 0)
                end
            end
            @printf("Average kernel execution time of %s kernel (block size %d): %f (us)\n",
                    label, bs, (t * 1.0f-3) / repeat)
            copyto!(b, d_b)
            reference(a, b, h_mask, input_width, mask_width)
            bs *= 2
        end
    end
    finalize(d_a)
    finalize(d_b)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <input_width> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    input_width = parse(Int, args[1])
    # a multiple of MAX BLOCK_SIZE
    input_width = (input_width + MAX_BLOCK_SIZE - 1) ÷ MAX_BLOCK_SIZE * MAX_BLOCK_SIZE
    repeat = parse(Int, args[2])

    for mask_width in 3:2:(MAX_MASK_WIDTH - 1)
        @printf("\n---------------------\n")
        @printf("Mask width: %d\n", mask_width)
        println("1D convolution (FP64)")
        conv1D(Float64, input_width, mask_width, repeat)
        println("1D convolution (FP32)")
        conv1D(Float32, input_width, mask_width, repeat)
        println("1D convolution (INT16)")
        conv1D(Int16, input_width, mask_width, repeat)
    end
end

main(ARGS)
