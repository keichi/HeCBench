# scatterAdd: scatter_add_ of [batch, vector_dim] rows into [output_size, vector_dim].
# Ported from scatterAdd-cuda (timing loops, launch order). Usage: main.jl BATCH OUTPUT VDIM REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One work item per source element (row i, column d): consecutive items read
# consecutive source elements and add to different outputs.
@inline function scatter_add_kernel(e, idx, src, out, vdim::Int32)
    i, d = divrem((e - 1) % Int32, vdim)
    @inbounds JACC.@atomic :monotonic out[idx[i + Int32(1)] * vdim + d + Int32(1)] += src[e]
    return nothing
end

scatter_add!(d_index, d_source, d_output, batch_size, vdim) =
    JACC.parallel_for(range = batch_size * Int(vdim), f = scatter_add_kernel,
                      args = (d_index, d_source, d_output, vdim), sync = false, shmem_size = 0)

function scatter_add_reference(batch_size, vector_dim, out, idx, src)
    for d in 0:vector_dim-1, i in 0:batch_size-1
        index = idx[i+1]
        out[index * vector_dim + d + 1] += src[i * vector_dim + d + 1]
    end
end

function index_accumulate(batch_size, output_size, vector_dim, repeat)
    g = CRand(2)
    index = Int32[crand(g) % Int32(output_size) for _ in 1:batch_size]
    source = fill(-1.0f0, batch_size * vector_dim)
    output = Vector{Float32}(undef, output_size * vector_dim)
    output_ref = zeros(Float32, output_size * vector_dim)
    scatter_add_reference(batch_size, vector_dim, output_ref, index, source)

    d_source = JACC.array(source)
    d_index = JACC.array(index)
    d_output = JACC.array(Float32, output_size * vector_dim)
    vdim = Int32(vector_dim)

    # verify and warmup
    for _ in 1:10
        fill!(d_output, 0.0f0)
        scatter_add!(d_index, d_source, d_output, batch_size, vdim)
    end
    copyto!(output, d_output)
    ok = true
    for i in 1:output_size*vector_dim
        if abs(output[i] - output_ref[i]) > 1.0f-3
            @printf("output %d: %f %f\n", i - 1, output[i], output_ref[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    # kernel1 and kernel2 differ only in CUDA address generation; same port
    for k in 1:2
        t = elapsed_ns() do
            for _ in 1:repeat
                scatter_add!(d_index, d_source, d_output, batch_size, vdim)
            end
        end
        @printf("Average execution time of kernel%d: %f (us)\n", k, (t * 1.0f-3) / repeat)
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <batch size> <output size> <vector dimension> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    batch_size, output_size, vector_dim, repeat = parse.(Int, args)
    @printf("batch_size: %d\n", batch_size)
    @printf("output_size (range of index values): %d\n", output_size)
    @printf("vector_dimension: %d\n", vector_dim)
    index_accumulate(batch_size, output_size, vector_dim, repeat)
end

main(ARGS)
