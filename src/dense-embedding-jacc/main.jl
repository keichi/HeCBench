# dense-embedding: add a dense [batch_size x embedding_dim] tensor to the
# variable-length segments of an embedding table, three kernel variants.
# Ported from dense-embedding-cuda (one CUDA block per batch is mapped to
# block_size consecutive work items, launched with threads = block_size).
# Usage: julia --project=../jacc-common main.jl <number of rows> <batch size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function reference(input, dense, output, embedding_dim, batch_size, offset)
    for batch_idx in 0:(batch_size - 1)
        range = offset[batch_idx + 2] - offset[batch_idx + 1]
        for idx in 0:(embedding_dim - 1)
            dense_elem = dense[batch_idx * embedding_dim + idx + 1]
            nested_idx = idx
            while nested_idx < range
                output[offset[batch_idx + 1] + nested_idx + 1] =
                    input[offset[batch_idx + 1] + nested_idx + 1] + dense_elem
                nested_idx += embedding_dim
            end
        end
    end
end

@inline function dense_esuhm(i, input, dense, output, embedding_dim::Int32, offset, block_size::Int32)
    batch_idx, tid = divrem((i - 1) % Int32, block_size)  # each batch is handled by a block
    grain_size = block_size
    @inbounds range = offset[batch_idx + 2] - offset[batch_idx + 1]
    idx = tid
    while idx < embedding_dim
        @inbounds dense_elem = dense[batch_idx * embedding_dim + idx + 1]
        nested_idx = idx
        while nested_idx < range
            @inbounds output[offset[batch_idx + 1] + nested_idx + 1] =
                input[offset[batch_idx + 1] + nested_idx + 1] + dense_elem
            nested_idx += embedding_dim
        end
        idx += grain_size
    end
    return nothing
end

@inline function dense_esuhm2(i, input, dense, output, embedding_dim::Int32, offset, block_size::Int32)
    batch_idx, tid = divrem((i - 1) % Int32, block_size)
    @inbounds start = offset[batch_idx + 1]
    @inbounds range = offset[batch_idx + 2] - start
    idx = tid
    while idx < embedding_dim
        @inbounds dense_elem = dense[batch_idx * embedding_dim + idx + 1]
        nested_idx = idx
        while nested_idx < range
            @inbounds output[start + nested_idx + 1] = input[start + nested_idx + 1] + dense_elem
            nested_idx += embedding_dim
        end
        idx += block_size
    end
    return nothing
end

# modified AI-generated kernel
@inline function dense_esuhm3(i, input, dense, output, embedding_dim::Int32, offset, block_size::Int32)
    batch_idx, tid = divrem((i - 1) % Int32, block_size)
    @inbounds start = offset[batch_idx + 1]
    @inbounds range = offset[batch_idx + 2] - start
    s = Int32(0)
    while s < range
        idx = s + tid
        if idx < range
            @inbounds input_elem = input[start + idx + 1]
            @inbounds dense_elem = dense[batch_idx * embedding_dim + idx % embedding_dim + 1]
            @inbounds output[start + idx + 1] = input_elem + dense_elem
        end
        s += block_size
    end
    return nothing
end

function launch(kernel, batch_size, block_size, d_input, d_dense, d_output, ncols, d_input_offset)
    JACC.parallel_for(range = batch_size * block_size, f = kernel,
        args = (d_input, d_dense, d_output, Int32(ncols), d_input_offset, Int32(block_size)),
        threads = block_size, shmem_size = 0, sync = false)
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of rows> <batch size> <repeat>")
        exit(1)
    end
    nrows = parse(Int32, args[1])
    batch_size = parse(Int32, args[2])
    repeat = parse(Int, args[3])
    @assert nrows > batch_size * batch_size

    @printf("Number of rows in the embedding table: %d\n", nrows)
    @printf("Batch size: %d\n", batch_size)

    embed_dims = (768, 2048, 12288)
    for ncols in embed_dims
        run_dim(nrows, batch_size, repeat, ncols)
        GC.gc()  # free this dimension's host and device arrays before the next
    end
end

function run_dim(nrows, batch_size, repeat, ncols)
    kernels = (dense_esuhm, dense_esuhm2, dense_esuhm3)
    @printf("\nEmbedding dimension: %d\n", ncols)

    input_size = Int(nrows) * ncols  # same as output size (an int in the original)
    @assert input_size <= typemax(Int32)
    dense_size = Int(batch_size) * ncols

    input = Vector{Float32}(undef, input_size)
    dense = Vector{Float32}(undef, dense_size)
    output_ref = zeros(Float32, input_size)
    input_offset = Vector{Int32}(undef, batch_size + 1)

    # meet a few conditions:
    # range > ncols
    # range + offset[i] < input_size
    # offset[i] > offset[i-1]
    rg = CRand(123)
    input_offset[1] = 0
    for i in 1:batch_size
        input_offset[i + 1] = input_offset[i] + (crand(rg) % batch_size + Int32(1)) * Int32(ncols)
    end

    g = MinStdRand0(123)
    for i in 1:dense_size
        dense[i] = uniform_float(g, -1.0f0, 1.0f0)
    end
    for i in 1:input_size
        input[i] = uniform_float(g, -1.0f0, 1.0f0)
    end

    reference(input, dense, output_ref, ncols, batch_size, input_offset)

    d_input = JACC.array(input)
    d_dense = JACC.array(dense)
    d_output = JACC.zeros(Float32, input_size)
    d_input_offset = JACC.array(input_offset)

    # JIT warm-up of the three kernels (results are overwritten below)
    for k in kernels
        launch(k, batch_size, 128, d_input, d_dense, d_output, ncols, d_input_offset)
    end

    for block_size in (128, 256, 512, 1024)
        @printf("block size: %d\n", block_size)
        outs = Vector{Vector{Float32}}()
        for (kn, k) in enumerate(kernels)
            fill!(d_output, 0.0f0)
            t = elapsed_ns() do
                for _ in 1:repeat
                    launch(k, batch_size, block_size, d_input, d_dense, d_output, ncols, d_input_offset)
                end
            end
            @printf("Average execution time of dense embedding kernel (k%d): %f (us)\n", kn, (t * 1.0f-3) / repeat)
            push!(outs, Array(d_output))
        end
        output_k1, output_k2, output_k3 = outs

        ok = true
        for i in 1:input_size
            if abs(output_k1[i] - output_ref[i]) > 1.0f-3 ||
               abs(output_k2[i] - output_ref[i]) > 1.0f-3 ||
               abs(output_k3[i] - output_ref[i]) > 1.0f-3
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
