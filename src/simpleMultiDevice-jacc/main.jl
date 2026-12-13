# simpleMultiDevice: split a sum reduction over every GPU (CUDA sample).
# Ported from simpleMultiDevice-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
#
# Each GPU gets a slice through JACC.Async (array, parallel_for, synchronize by
# device id). JACC has no asynchronous copy and no pinned host memory, so the
# per-GPU copies are synchronous copyto! from pageable memory: with several GPUs
# the copies of one GPU no longer overlap the work of the others.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_GPU_COUNT = 8
const DATA_N = 1048576 * 32
const BLOCK_N = 32
const THREAD_N = 256
const ACCUM_N = BLOCK_N * THREAD_N

# one work item per CUDA thread: the grid-stride sum is kept per thread
@inline function reduce_kernel(i, d_result, d_input, n::Int32)
    tid = (i - 1) % Int32
    sum = 0.0f0
    pos = tid
    while pos < n
        @inbounds sum += d_input[pos + Int32(1)]
        pos += Int32(ACCUM_N)
    end
    @inbounds d_result[i] = sum
    return nothing
end

function run_gpus!(plan, gpu_n)
    for i in 1:gpu_n
        p = plan[i]
        copyto!(p.d_data, p.h_data)
        JACC.Async.parallel_for(i, ACCUM_N, reduce_kernel, p.d_sum, p.d_data, Int32(p.n))
        copyto!(p.h_sum, p.d_sum)
    end
    for i in 1:gpu_n
        JACC.Async.synchronize(i)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    println("Starting simpleMultiDevice")
    gpu_n = min(JACC.Async.ndev(), MAX_GPU_COUNT)
    @printf("GPU device count: %i\n", gpu_n)
    @printf("Generating input data of size %d ...\n\n", DATA_N)

    sizes = fill(DATA_N ÷ gpu_n, gpu_n)
    for i in 1:DATA_N % gpu_n
        sizes[i] += 1
    end

    g = CRand(1)
    plan = map(1:gpu_n) do i
        n = sizes[i]
        h_data = Vector{Float32}(undef, n)
        for j in 1:n
            h_data[j] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
        end
        (n = n, h_data = h_data, h_sum = Vector{Float32}(undef, ACCUM_N),
         d_data = JACC.Async.zeros(Float32, i, n), d_sum = JACC.Async.zeros(Float32, i, ACCUM_N))
    end

    @printf("Computing with %d GPUs...\n", gpu_n)
    run_gpus!(plan, gpu_n)   # untimed JIT warm-up; the result does not depend on it

    t0 = time_ns()
    for k in 1:repeat
        run_gpus!(plan, gpu_n)
    end
    t = time_ns() - t0
    @printf("  Average GPU Processing time: %f (us)\n\n", Float32(t) * 1.0f-3 / repeat)

    h_sum_gpu = zeros(Float32, gpu_n)
    for i in 1:gpu_n
        s = 0.0f0
        for j in 1:ACCUM_N
            s += plan[i].h_sum[j]
        end
        h_sum_gpu[i] = s
    end
    sum_gpu = 0.0f0
    for i in 1:gpu_n
        sum_gpu += h_sum_gpu[i]
    end

    @printf("Computing with Host CPU...\n\n")
    sum_cpu = 0.0
    for i in 1:gpu_n
        for x in plan[i].h_data
            sum_cpu += x
        end
    end

    @printf("Comparing GPU and Host CPU results...\n")
    diff = abs(sum_cpu - sum_gpu) / abs(sum_cpu)
    @printf("  GPU sum: %f\n  CPU sum: %f\n", sum_gpu, sum_cpu)
    @printf("  Relative difference: %E \n\n", diff)

    exit(diff < 1e-5 ? 0 : 1)
end

main(ARGS)
