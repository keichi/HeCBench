# rotary: rotary position embedding of (x1, x2) pairs, two outputs per element.
# Ported from rotary-cuda (PyTorch's multi-output elementwise kernel: 4 elements
# per thread, 128-thread blocks; thrust::tuple is only the lambda's return type).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_THREADS = 32 * 4
const THREAD_WORK_SIZE = 4
const BLOCK_WORK_SIZE = THREAD_WORK_SIZE * NUM_THREADS
const ROTARY_DIM = 128
const ROTARY_PAIRS = ROTARY_DIM ÷ 2

# one item per element (the CUDA thread's 4 elements, 128 apart, are independent)
@inline function rotary_kernel(i, o1, o2, x1, x2, c, s)
    @inbounds begin
        a = x1[i]; b = x2[i]; co = c[i]; si = s[i]
        o1[i] = a * co - b * si
        o2[i] = a * si + b * co
    end
    return nothing
end

cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), x, y)

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    num_tokens = BLOCK_WORK_SIZE * 10000
    @printf("Number of tokens: %d\n", num_tokens)
    @printf("Rotary dimensions per token: %d\n", ROTARY_DIM)

    numel = num_tokens * ROTARY_PAIRS
    h_x1 = Vector{Float32}(undef, numel)
    h_x2 = Vector{Float32}(undef, numel)
    h_cos = Vector{Float32}(undef, numel)
    h_sin = Vector{Float32}(undef, numel)
    rng = MT19937(12345)
    input_dist = NormalFloat()
    for i in 1:numel
        h_x1[i] = input_dist(rng)
        h_x2[i] = input_dist(rng)
    end
    denom = [powf(10000.0f0, 2.0f0 * Float32(p) / ROTARY_DIM) for p in 0:ROTARY_PAIRS-1]
    Threads.@threads for i in 0:numel-1
        position = Float32(i ÷ ROTARY_PAIRS)
        angle = position / denom[i % ROTARY_PAIRS + 1]
        h_cos[i+1] = cosf(angle)
        h_sin[i+1] = sinf(angle)
    end

    d_x1 = JACC.array(h_x1)
    d_x2 = JACC.array(h_x2)
    d_cos = JACC.array(h_cos)
    d_sin = JACC.array(h_sin)
    d_o1 = JACC.array(Float32, numel)
    d_o2 = JACC.array(Float32, numel)

    @printf("Number of thread blocks: %d, thread block size: %d\n",
            (numel + BLOCK_WORK_SIZE - 1) ÷ BLOCK_WORK_SIZE, NUM_THREADS)

    launch() = JACC.parallel_for(range = numel, f = rotary_kernel,
                                 args = (d_o1, d_o2, d_x1, d_x2, d_cos, d_sin),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time: %f (us)\n", (t * 1.0f-3) / repeat)

    h_o1 = Array(d_o1)
    h_o2 = Array(d_o2)
    ok = true
    for i in 1:numel
        r1 = h_x1[i] * h_cos[i] - h_x2[i] * h_sin[i]
        r2 = h_x1[i] * h_sin[i] + h_x2[i] * h_cos[i]
        if (r1 - h_o1[i]) > 1.0f-3 || (r2 - h_o2[i]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
