# concat: concatenate two 3-D tensors along the middle dimension.
# Ported from concat-omp. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Convert 3-dim tensor index into vector index
@inline flat_3dim(id1, id2, id3, dim2, dim3) = id1 * dim2 * dim3 + id2 * dim3 + id3

@inline function concat_kernel(i, inp1, inp2, output, sz2::Int32, sz1_1::Int32, sz1_2::Int32)
    idx = (i - 1) % Int32
    idx_y, idx_x = divrem(idx, sz2)
    idx0, idx1 = divrem(idx_y, sz1_1 + sz1_2)
    if idx1 < sz1_1
        @inbounds output[i] = inp1[flat_3dim(idx0, idx1, idx_x, sz1_1, sz2) + Int32(1)]
    else
        idx1 -= sz1_1
        @inbounds output[i] = inp2[flat_3dim(idx0, idx1, idx_x, sz1_2, sz2) + Int32(1)]
    end
    return nothing
end

function concat!(inp1, inp2, output, sz0, sz2, sz1_1, sz1_2)
    nele = sz0 * sz2 * (sz1_1 + sz1_2)
    JACC.parallel_for(range = nele, f = concat_kernel,
                      args = (inp1, inp2, output, Int32(sz2), Int32(sz1_1), Int32(sz1_2)),
                      sync = false, shmem_size = 0)
end

function concat_cpu!(output, inp1, inp2, sz0, sz2, sz1_1, sz1_2)
    Threads.@threads for idx0 in 0:(sz0 - 1)
        for idx1 in 0:(sz1_1 + sz1_2 - 1), idx2 in 0:(sz2 - 1)
            dst = flat_3dim(idx0, idx1, idx2, sz1_1 + sz1_2, sz2) + 1
            if idx1 < sz1_1
                output[dst] = inp1[flat_3dim(idx0, idx1, idx2, sz1_1, sz2) + 1]
            else
                output[dst] = inp2[flat_3dim(idx0, idx1 - sz1_1, idx2, sz1_2, sz2) + 1]
            end
        end
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    nhead = 6
    while nhead <= 48
        g = CRand(nhead)

        seq_len = 1024
        batch_size = 8
        hidden_dim = nhead * 128
        head_dim = hidden_dim ÷ nhead

        sl1 = crand(g) % (seq_len - 1) + 1
        sl2 = seq_len - sl1
        beam_size = 8

        print("\n")
        @printf("num_head = %d\t", nhead)
        @printf("seq_len = %d\t", seq_len)
        @printf("batch_size = %d\t", batch_size)
        @printf("hidden_dimension = %d\t", hidden_dim)
        @printf("beam_size = %d\n", beam_size)

        inp1_size = batch_size * beam_size * hidden_dim * sl1
        inp2_size = batch_size * beam_size * hidden_dim * sl2
        outp_size = batch_size * beam_size * hidden_dim * seq_len

        size_bytes = Float32(2 * outp_size * sizeof(Float32) * 1e-9)
        @printf("Total device memory usage (GB) = %.2f\n", size_bytes)

        inp1 = Vector{Float32}(undef, inp1_size)
        inp2 = Vector{Float32}(undef, inp2_size)
        outp_ref = Vector{Float32}(undef, outp_size)
        for i in 1:inp1_size
            inp1[i] = Float32(crand(g) % inp1_size)
        end
        for i in 1:inp2_size
            inp2[i] = Float32(crand(g) % inp2_size)
        end

        d_inp1 = JACC.array(inp1)
        d_inp2 = JACC.array(inp2)
        d_outp = JACC.zeros(Float32, outp_size)
        sz0 = batch_size * beam_size * nhead

        # warmup and verify
        concat!(d_inp1, d_inp2, d_outp, sz0, head_dim, sl1, sl2)
        concat_cpu!(outp_ref, inp1, inp2, sz0, head_dim, sl1, sl2)
        outp = Array(d_outp)
        error = outp_ref != outp  # bitwise comparison like memcmp (no NaNs here)
        println(error ? "FAIL" : "PASS")

        t = elapsed_ns() do
            for _ in 1:repeat
                concat!(d_inp1, d_inp2, d_outp, sz0, head_dim, sl1, sl2)
            end
        end
        avg_time = (t * 1.0f-3) / repeat
        @printf("Average kernel execution time: %f (us)\n", avg_time)
        @printf("Average kernel throughput : %f (GB/s)\n", size_bytes / (avg_time * 1e-6))

        d_inp1 = d_inp2 = d_outp = nothing
        GC.gc()
        nhead *= 2
    end
end

main(ARGS)
