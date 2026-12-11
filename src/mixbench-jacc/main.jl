# mixbench: read-only mixed compute/memory micro-benchmark. Ported from mixbench-cuda.
# Usage: julia --project=../jacc-common main.jl COMPUTE_ITERATIONS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VECTOR_SIZE = 8 * 1024 * 1024
const granularity = 8
const fusion_degree = 4
const seed = 0.1f0
const block_dim = Int32(256)

# One work item per CUDA thread; block/thread ids recovered from the 1D index.
@inline function benchmark_func(i, g_data, compute_iterations::Int32, grid_dim::Int32)
    blk, tid = divrem((i - 1) % Int32, block_dim)
    stride = block_dim
    idx = blk * block_dim * Int32(granularity) + tid
    big_stride = grid_dim * block_dim * Int32(granularity)
    for k in Int32(0):Int32(fusion_degree - 1)
        Base.Cartesian.@nexprs 8 j -> begin
            # Load elements (memory intensive part)
            t_j = @inbounds g_data[idx + Int32(j - 1) * stride + k * big_stride + Int32(1)]
            # Perform computations (compute intensive part); nvcc contracts to FMA
            for _ in Int32(1):compute_iterations
                t_j = muladd(t_j, t_j, seed)
            end
        end
        # Multiply add reduction
        sum = 0.0f0
        sum += t_1 * t_2
        sum += t_3 * t_4
        sum += t_5 * t_6
        sum += t_7 * t_8
        @inbounds g_data[idx + k * big_stride + Int32(1)] = sum
    end
    return nothing
end

function mixbenchGPU(size, compute_iterations, repeat)
    benchtype = "compute with global memory (block strided)"
    @printf("Trade-off type:%s\n", benchtype)
    cd = zeros(Float32, size)

    reduced_grid_size = size ÷ granularity ÷ 128
    grid_dim = Int32(reduced_grid_size ÷ block_dim)

    d_cd = JACC.array(cd)
    n = Int(grid_dim) * Int(block_dim)
    launch() = JACC.parallel_for(range = n, f = benchmark_func, threads = Int(block_dim),
                                 args = (d_cd, Int32(compute_iterations), grid_dim),
                                 sync = false, shmem_size = 0)

    # warmup
    for _ in 1:repeat
        launch()
    end

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Total kernel execution time: %f (s)\n", Float32(t * 1.0f-9))

    copyto!(cd, d_cd)

    # verification
    ok = true
    for i in 0:(size - 1)
        if cd[i + 1] != 0
            if abs(cd[i + 1] - 0.050807f0) > 1.0f-6
                ok = false
                @printf("Verification failed at index %d: %f\n", i, cd[i + 1])
                break
            end
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <compute iterations> <repeat>")
        exit(1)
    end
    compute_iterations = parse(Int, args[1])
    repeat = parse(Int, args[2])

    datasize = VECTOR_SIZE * sizeof(Float32)
    @printf("Buffer size: %dMB\n", datasize ÷ (1024 * 1024))

    mixbenchGPU(VECTOR_SIZE, compute_iterations, repeat)
end

main(ARGS)
