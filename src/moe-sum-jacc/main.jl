# moe-sum: sum the top-k expert outputs per token (plain and float4 kernels).
# Ported from moe-sum-cuda. Usage: julia --project=../jacc-common main.jl <number of tokens> <hidden size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F4 = NTuple{4, VecElement{Float32}}

# One work item per output element (the original's block loops over d).
@inline function moe_sum_kernel(i, out, input, d, ::Val{TOPK}) where {TOPK}
    t, idx = divrem(i - 1, d)
    output_base = t * d
    input_base = output_base * TOPK
    x = 0.0f0
    for k in 0:TOPK-1
        @inbounds x += input[input_base + k * d + idx + 1]
    end
    @inbounds out[output_base + idx + 1] = x
    return nothing
end

@inline function moe_sum_kernel_vec4(i, out4, input4, d, ::Val{TOPK}) where {TOPK}
    d4 = d >> 2
    t, idx = divrem(i - 1, d4)
    output_base4 = (t * d) >> 2
    input_base4 = (t * d * TOPK) >> 2
    ax = 0.0f0; ay = 0.0f0; az = 0.0f0; aw = 0.0f0
    for k in 0:TOPK-1
        @inbounds v = input4[input_base4 + k * d4 + idx + 1]
        ax += v[1].value; ay += v[2].value; az += v[3].value; aw += v[4].value
    end
    @inbounds out4[output_base4 + idx + 1] = (VecElement(ax), VecElement(ay), VecElement(az), VecElement(aw))
    return nothing
end

function moe_sum_ref(TOPK, out, input, num_blocks, d)
    for block in 0:num_blocks-1
        output_base = block * d
        input_base = output_base * TOPK
        for idx in 0:d-1
            x = 0.0f0
            for k in 0:TOPK-1
                x += input[input_base + k * d + idx + 1]
            end
            out[output_base + idx + 1] = x
        end
    end
end

function run_kernel(kernel, label, out, input, n, d, topk, repeat)
    go(k) = JACC.parallel_for(range = n, f = kernel, args = (out, input, d, Val(k)),
                              sync = false, shmem_size = 0)
    go(topk)  # JIT warm-up
    for i in 1:100  # the original's warm-up
        go(2)
    end
    JACC.synchronize()
    time = elapsed_ns() do
        if topk == 2
            for i in 1:repeat; go(2); end
        elseif topk == 3
            for i in 1:repeat; go(3); end
        elseif topk == 4
            for i in 1:repeat; go(4); end
        else
            @printf("Not implemented for topK value %d\n", topk)
        end
    end
    @printf("Average execution time of %s (TopK = %d): %f (us)\n",
            label, topk, (time * 1.0f-3) / repeat)
    return time
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of tokens> <hidden size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_tokens = parse(Int32, args[1])
    hidden_size = parse(Int32, args[2])
    repeat = parse(Int32, args[3])

    if hidden_size % 4 != 0
        println("Hidden size is a multiple of four")
        exit(1)
    end

    nout = Int(num_tokens) * hidden_size
    output_size_bytes = nout * sizeof(Float32)
    d_output = JACC.array(Float32, nout)
    r_output = Vector{Float32}(undef, nout)
    output = Vector{Float32}(undef, nout)
    output_vec4 = Vector{Float32}(undef, nout)
    d = Int(hidden_size)

    for topk in 2:4
        input_size_bytes = output_size_bytes * topk
        gen = MT19937(topk)
        input = Float32[uniform_float(gen, -1.0f0, 1.0f0) for _ in 1:nout*topk]

        moe_sum_ref(topk, r_output, input, Int(num_tokens), d)

        d_input = JACC.array(input)

        nano_seconds = run_kernel(moe_sum_kernel, "kernel", d_output, d_input, nout, d, topk, repeat)
        copyto!(output, d_output)
        ok = true
        for i in 1:nout
            if abs(r_output[i] - output[i]) > 1.0f-4
                ok = false; break
            end
        end
        println(ok ? "PASS" : "FAIL")

        io_bytes = 1.0f0 * repeat * (input_size_bytes + output_size_bytes)
        bw = io_bytes / Float32(nano_seconds)
        @printf("Kernel bandwidth: %f GB/s \n", bw)

        nano_seconds = run_kernel(moe_sum_kernel_vec4, "vec4 kernel",
                                  reinterpret(F4, d_output), reinterpret(F4, d_input),
                                  nout ÷ 4, d, topk, repeat)
        copyto!(output_vec4, d_output)
        println(output == output_vec4 ? "PASS" : "FAIL")  # memcmp

        bw_vec4 = io_bytes / Float32(nano_seconds)
        @printf("Kernel(vec4) bandwidth: %f GB/s (%f%%)\n", bw_vec4, 100 * (bw_vec4 - bw) / bw)

        finalize(d_input)
    end
end

main(ARGS)
