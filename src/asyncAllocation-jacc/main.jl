# asyncAllocation: a queue of jobs of varying size, each allocating device
# scratch buffers, copying in, transforming, copying out and freeing; once
# with cudaMalloc/cudaFree and once with cudaMallocAsync/cudaFreeAsync.
# Ported from asyncAllocation-cuda.
# Usage: julia --project=../jacc-common main.jl [num_jobs] [iter]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NSTREAMS = 4

sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)

@inline function process_kernel(i, in, out, iter)
    @inbounds v = in[i]
    for _ in 1:iter
        v = v * 0.9999f0 + 1.0f-4
        v = sin(v) * cos(v) + sqrt(abs(v) + 1.0f0)
    end
    @inbounds out[i] = v
    return nothing
end

function process_ref(v::Float32, iter)
    for _ in 1:iter
        v = v * 0.9999f0 + 1.0f-4
        v = sinf(v) * cosf(v) + sqrt(abs(v) + 1.0f0)
    end
    return v
end

# JACC has neither cudaMalloc nor cudaMallocAsync: both runs allocate from
# CUDA.jl's stream-ordered memory pool (JACC.array) and release with finalize.
# copyto! is synchronous on the default stream, so jobs cannot overlap across
# streams: every job runs on the default stream. The "synchronous" run adds
# the device-wide synchronize that cudaFree implies.
function run_jobs!(h_in, h_out, sizes, offsets, iter, sync_free::Bool)
    start = time_ns()
    for j in eachindex(sizes)
        n = sizes[j]
        d_in = JACC.array(Float32, n)
        d_out = JACC.array(Float32, n)
        copyto!(d_in, 1, h_in, offsets[j] + 1, n)
        JACC.parallel_for(range = n, f = process_kernel, args = (d_in, d_out, Int32(iter)),
                          threads = 256, sync = false, shmem_size = 0)
        copyto!(h_out, offsets[j] + 1, d_out, 1, n)
        finalize(d_in)
        finalize(d_out)
        sync_free && JACC.synchronize()
    end
    JACC.synchronize()
    return (time_ns() - start) * 1e-6
end

function main(args)
    num_jobs = length(args) > 0 ? parse(Int, args[1]) : 2000
    iter = length(args) > 1 ? parse(Int, args[2]) : 50
    println(stderr, "asyncAllocation-jacc: JACC has no cudaMalloc/cudaMallocAsync, pinned memory or async copies; both runs use CUDA.jl's memory pool on one stream")

    minN = 1 << 15
    maxN = 1 << 17
    rng = MT19937(123)
    sizes = Vector{Int}(undef, num_jobs)
    offsets = Vector{Int}(undef, num_jobs)
    total = 0
    for j in 1:num_jobs
        sizes[j] = uniform_int(rng, minN, maxN)
        offsets[j] = total
        total += sizes[j]
    end

    @printf("Streaming pipeline: %d jobs over %d streams, sizes [%d, %d], %d compute iterations/element\n",
            num_jobs, NSTREAMS, minN, maxN, iter)
    @printf("Total working set: %.1f MB per array\n", total * 4 / (1024.0 * 1024.0))

    h_in = Vector{Float32}(undef, total)
    h_out_sync = Vector{Float32}(undef, total)
    h_out_async = Vector{Float32}(undef, total)
    for j in 0:num_jobs-1, i in 0:sizes[j+1]-1
        h_in[offsets[j+1] + i + 1] = sinf(Float32(j) * 0.001f0 + Float32(i) * 1.0f-6)
    end

    # warm up both paths, untimed
    run_jobs!(h_in, h_out_async, sizes, offsets, iter, false)
    run_jobs!(h_in, h_out_sync, sizes, offsets, iter, true)

    t_async = run_jobs!(h_in, h_out_async, sizes, offsets, iter, false)
    t_sync = run_jobs!(h_in, h_out_sync, sizes, offsets, iter, true)

    @printf("\nSynchronous  (cudaMalloc / cudaFree)          : %8.2f ms\n", t_sync)
    @printf("Asynchronous (cudaMallocAsync / cudaFreeAsync): %8.2f ms\n", t_async)
    @printf("Speedup from asynchronous allocation          : %8.2fx\n", t_sync / t_async)

    ok = reinterpret(UInt32, h_out_sync) == reinterpret(UInt32, h_out_async)  # memcmp
    j = 0
    while j < num_jobs && ok
        n = sizes[j+1]
        i = 0
        while i < n
            ref = process_ref(h_in[offsets[j+1] + i + 1], iter)
            if abs(ref - h_out_async[offsets[j+1] + i + 1]) > 1.0f-3
                ok = false
                break
            end
            i += n ÷ 8 + 1
        end
        j += num_jobs ÷ 16 + 1
    end
    @printf("\n%s\n", ok ? "PASS" : "FAIL")
    return ok ? 0 : 1
end

exit(main(ARGS))
