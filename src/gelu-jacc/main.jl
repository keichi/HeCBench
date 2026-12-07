# gelu: bias add + GELU (tanh approximation) on a half-precision tensor, in place.
# Ported from gelu-omp; verifies and times both kernels as gelu-cuda does.
# Usage: julia --project=../jacc-common main.jl <batch> <sequence length> <hidden dimension> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const H2 = NTuple{2, VecElement{Float16}}  # half2: compiles to 32-bit loads/stores

@inline gelu(t::Float32) =
    0.5f0 * t * (1.0f0 + tanh(0.79788456f0 * muladd(0.044715f0 * t * t, t, t)))

# Vectorized: the CUDA kernel uses one block per (row, batch) whose threads
# stride over the row; here each work item handles one half2.
@inline function gelu_bias_loop_kernel(i, src2, bias2, half_width::UInt32)
    y = ((i - 1) % UInt32) % half_width
    @inbounds s = src2[i]
    @inbounds b = bias2[y + UInt32(1)]
    tx = gelu(Float32(s[1].value + b[1].value))  # __hadd2: half additions
    ty = gelu(Float32(s[2].value + b[2].value))
    @inbounds src2[i] = (VecElement(Float16(tx)), VecElement(Float16(ty)))
    return nothing
end

# Baseline: as in CUDA, block_size work items per row, each striding over the
# row (one item per element was 1.19x slower than CUDA, this is 1.04x).
@inline function gelu_bias_loop_base_kernel(i, src, bias, width::UInt32, bs::UInt32)
    row, t = divrem((i - 1) % UInt32, bs)
    index = Int64(row) * Int64(width)
    y = t
    while y < width
        @inbounds v = src[index + y + 1] + bias[y + UInt32(1)]  # half addition
        @inbounds src[index + y + 1] = Float16(gelu(Float32(v)))
        y += bs
    end
    return nothing
end

function gelu_bias_loop_cpu!(src, bias, batch_size, width, height)
    Threads.@threads for bx in 0:(batch_size * height - 1)
        base = bx * width  # batch * width * height + x * width
        for y in 0:2:(width - 1)
            vx = src[base + y + 1] + bias[y + 1]
            vy = src[base + y + 2] + bias[y + 2]
            tx = Float32(vx)
            ty = Float32(vy)
            tx = (0.5f0 * tx * (1.0f0 + tanh(0.79788456f0 * (tx + 0.044715f0 * tx * tx * tx))))
            ty = (0.5f0 * ty * (1.0f0 + tanh(0.79788456f0 * (ty + 0.044715f0 * ty * ty * ty))))
            src[base + y + 1] = Float16(tx)
            src[base + y + 2] = Float16(ty)
        end
    end
end

function check(output_ref, output)
    for i in eachindex(output_ref)
        if abs(Float32(output_ref[i]) - Float32(output[i])) > 1.0f-3
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <batch> <sequence length> <hidden dimension> <repeat>")
        println("The hidden dimension is a multiple of two")
        exit(1)
    end
    batch_size, seq_len, hidden_dim, repeat = parse.(Int, args)

    src_size = batch_size * seq_len * hidden_dim

    g = CRand(123)
    input = Vector{Float16}(undef, src_size)
    for i in 1:src_size
        input[i] = Float16(Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX))
    end
    output_ref = copy(input)

    bias = Vector{Float16}(undef, hidden_dim)
    for i in 1:hidden_dim
        bias[i] = Float16(Float32(-6 + (crand(g) % 12)))
    end

    d_output = JACC.zeros(Float16, src_size)
    d_bias = JACC.array(bias)
    d_output2 = reinterpret(H2, d_output)
    d_bias2 = reinterpret(H2, d_bias)

    block_size = hidden_dim >= 4096 ? 512 : hidden_dim >= 2048 ? 256 : 128

    vec() = JACC.parallel_for(range = src_size ÷ 2, f = gelu_bias_loop_kernel,
                              args = (d_output2, d_bias2, UInt32(hidden_dim ÷ 2)),
                              threads = block_size, shmem_size = 0, sync = false)
    base() = JACC.parallel_for(range = batch_size * seq_len * block_size, f = gelu_bias_loop_base_kernel,
                               args = (d_output, d_bias, UInt32(hidden_dim), UInt32(block_size)),
                               threads = block_size, shmem_size = 0, sync = false)

    # warmup and verify
    gelu_bias_loop_cpu!(output_ref, bias, batch_size, hidden_dim, seq_len)

    copyto!(d_output, input)
    base()
    println(check(output_ref, Array(d_output)) ? "PASS" : "FAIL")

    copyto!(d_output, input)
    vec()
    println(check(output_ref, Array(d_output)) ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            vec()
        end
    end
    @printf("Average execution time of vectorized kernel %f (ms)\n", (t * 1.0f-6) / repeat)

    t = elapsed_ns() do
        for _ in 1:repeat
            base()
        end
    end
    @printf("Average execution time of baseline kernel %f (ms)\n", (t * 1.0f-6) / repeat)
end

main(ARGS)
