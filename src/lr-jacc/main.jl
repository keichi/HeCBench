# lr: linear regression (and R squared) of a temperature dataset.
# Ported from lr-cuda. Usage: julia --project=../jacc-common main.jl <repeat> <cpu offset>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RESULT_FILENAME = "../lr-sycl/assets/_results.txt"
const TEMP_FILENAME = "../lr-sycl/assets/temperature.txt"
const TEMP_SIZE = 96453
const TEMP_WORKGROUP_SIZE = 63
const TEMP_WORKGROUP_NBR = TEMP_SIZE ÷ TEMP_WORKGROUP_SIZE
const local_size = TEMP_WORKGROUP_SIZE

const data_t = NTuple{2, Float32}   # float2
const sum_t = NTuple{4, Float32}    # float4

mutable struct result_t
    a0::Float32
    a1::Float32
    rsquared::Int32
    ktime::Float64  # total kernel execution time
end
result_t() = result_t(0, 0, 0, 0)

# The CUDA kernels reduce each block of wg_size threads in shared memory
# (a tree with __syncthreads). JACC has no block-shared memory, so one work
# item per block sums its wg_size elements sequentially: the summation order
# within a block changes (the check is a relative tolerance).
@inline function linear_regression(g, dataset, result, wg_size::Int32)
    base = ((g - 1) % Int32) * wg_size
    s = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    @inbounds for k in Int32(1):wg_size
        x, y = dataset[base + k]
        s = (s[1] + x, s[2] + y, s[3] + x * y, s[4] + x * x)
    end
    @inbounds result[g] = s
    return nothing
end

@inline function rsquared(g, dataset, mean::Float32, eq_x::Float32, eq_y::Float32, result, wg_size::Int32)
    base = ((g - 1) % Int32) * wg_size
    s = (0.0f0, 0.0f0)
    @inbounds for k in Int32(1):wg_size
        x, y = dataset[base + k]
        d1 = y - mean
        y_estimated = x * eq_y + eq_x
        d2 = y_estimated - mean
        s = (s[1] + d1 * d1, s[2] + d2 * d2)  # powf(v, 2.f) is exact: v * v
    end
    @inbounds result[g] = s
    return nothing
end

# Host fallbacks for the cpu offset, as in the original (bugs included).
function linear_regressionOMP(dataset, result, gpu_size, global_size)
    interns = [(0.0f0, 0.0f0, 0.0f0, 0.0f0) for _ in 1:local_size]
    for group_id in (gpu_size ÷ local_size):(global_size ÷ local_size - 1)
        for loc_id in (local_size - 1):-1:0
            x, y = dataset[loc_id + group_id * local_size + 1]
            interns[loc_id + 1] = (x, y, x * y, x * x)
            i, old_i = local_size ÷ 2, local_size
            while i > 0
                if loc_id < i
                    interns[loc_id + 1] = interns[loc_id + 1] .+ interns[loc_id + i + 1]
                    if loc_id == i - 1 && old_i % 2 != 0
                        interns[loc_id + 1] = interns[loc_id + 1] .+ interns[old_i]
                    end
                end
                old_i = i
                i ÷= 2
            end
            loc_id == 0 && (result[group_id + 1] = interns[1])
        end
    end
end

function rsquaredOMP(dataset, mean, equation, result, gpu_size, global_size)
    dist = [(0.0f0, 0.0f0) for _ in 1:local_size]
    for group_id in (gpu_size ÷ local_size):(global_size ÷ local_size - 1)
        for loc_id in (local_size - 1):-1:0
            x, _ = dataset[loc_id + group_id * local_size + 1]
            d1 = x - mean
            y_estimated = x * equation[1] + equation[2]
            d2 = y_estimated - mean
            dist[loc_id + 1] = (d1 * d1, d2 * d2)
            i, old_i = local_size ÷ 2, local_size
            while i > 0
                if loc_id < i
                    dist[loc_id + 1] = dist[loc_id + 1] .+ dist[loc_id + i + 1]
                    if loc_id == i - 1 && old_i % 2 != 0
                        dist[loc_id + 1] = dist[loc_id + 1] .+ dist[old_i]
                    end
                end
                old_i = i
                i ÷= 2
            end
            loc_id == 0 && (result[group_id + 1] = dist[1])
        end
    end
end

function split_sizes(cpu_offset, size, wg_size)
    globalWorkSize = size
    size % wg_size != 0 && (globalWorkSize += wg_size - (size % wg_size))
    cpu_global_size = cpu_offset * globalWorkSize ÷ 100
    if cpu_global_size % wg_size != 0
        cpu_global_size = (1 + cpu_global_size ÷ wg_size) * wg_size
    end
    return globalWorkSize - cpu_global_size
end

function timed_launches(kernel, n, repeat, args)
    launch = () -> JACC.parallel_for(range = n, f = kernel, args = args,
                                     sync = false, threads = 64, shmem_size = 0)
    launch()  # JIT warm-up (each launch recomputes the result)
    return elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
end

function r_squared(repeat, cpu_offset, dataset, linreg, response)
    size, wg_size, wg_count = TEMP_SIZE, TEMP_WORKGROUP_SIZE, TEMP_WORKGROUP_NBR
    mean = linreg[2] / Float32(size)
    equation = (response.a0, response.a1)
    results = [(0.0f0, 0.0f0) for _ in 1:wg_count]  # malloc'ed in the original
    gpu_global_size = split_sizes(cpu_offset, size, wg_size)
    if gpu_global_size > 0
        d_dataset = JACC.array(dataset)
        d_result = JACC.array([(0.0f0, 0.0f0) for _ in 1:wg_count])
        response.ktime += timed_launches(rsquared, gpu_global_size ÷ wg_size, repeat,
                                         (d_dataset, mean, equation[1], equation[2], d_result, Int32(wg_size)))
    end
    cpu_offset > 0 && rsquaredOMP(dataset, mean, equation, results, gpu_global_size, size)
    if gpu_global_size > 0
        m = wg_count * (100 - cpu_offset) ÷ 100
        copyto!(results, 1, Array(d_result), 1, m)
    end
    final_result = (0.0f0, 0.0f0)
    for i in 1:wg_count
        final_result = final_result .+ results[i]
    end
    response.rsquared = unsafe_trunc(Int32, final_result[2] / final_result[1] * 100)
end

function parallelized_regression(repeat, cpu_offset, dataset, response)
    size, wg_size, wg_count = TEMP_SIZE, TEMP_WORKGROUP_SIZE, TEMP_WORKGROUP_NBR
    results = [(0.0f0, 0.0f0, 0.0f0, 0.0f0) for _ in 1:wg_count]
    gpu_global_size = split_sizes(cpu_offset, size, wg_size)
    if gpu_global_size > 0
        d_dataset = JACC.array(dataset)
        d_result = JACC.array([(0.0f0, 0.0f0, 0.0f0, 0.0f0) for _ in 1:wg_count])
        response.ktime += timed_launches(linear_regression, gpu_global_size ÷ wg_size, repeat,
                                         (d_dataset, d_result, Int32(wg_size)))
    end
    cpu_offset > 0 && linear_regressionOMP(dataset, results, gpu_global_size, size)
    if gpu_global_size > 0
        m = wg_count * (100 - cpu_offset) ÷ 100
        copyto!(results, 1, Array(d_result), 1, m)
    end
    final_result = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    for i in 1:wg_count
        final_result = final_result .+ results[i]
    end
    x, y, z, w = final_result
    denom = Float64(Float32(size) * w - (x * x))
    response.a0 = Float32((y * w - x * z) / denom)
    response.a1 = Float32((Float32(size) * z - x * y) / denom)
    r_squared(repeat, cpu_offset, dataset, final_result, response)
end

function iterative_regression(dataset, response)
    size = Float32(TEMP_SIZE)
    sx = sy = sz = sw = 0.0f0
    for (x, y) in dataset
        sx += x
        sy += y
        sz += x * y
        sw += x * x
    end
    det = Float64(size * sw - sx * sx)
    response.a0 = Float32((sy * sw - sx * sz) / det)
    response.a1 = Float32((size * sz - sx * sy) / det)

    mean = sy / size
    dx = dy = 0.0f0
    for (x, y) in dataset
        dx += (y - mean) * (y - mean)
        y_estimated = x * response.a1 + response.a0
        dy += (y_estimated - mean) * (y_estimated - mean)
    end
    response.rsquared = unsafe_trunc(Int32, dy / dx * 100)
end

# fgets + strtok("\t") + atof per line
function create_dataset(filename, size)
    dataset = [(0.0f0, 0.0f0) for _ in 1:size]
    if !isfile(filename)
        println(stderr, "Failed to load dataset file: No such file or directory")
        exit(1)
    end
    for (i, line) in enumerate(eachline(filename))
        i > size && break
        tok = split(line, '\t'; keepempty = false)
        dataset[i] = (Float32(parse(Float64, tok[1])), Float32(parse(Float64, tok[2])))
    end
    return dataset
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <repeat> <cpu offset>\n", PROGRAM_FILE)
        println("Device execution only when cpu offset is 0")
        println("Host execution only when cpu offset is 100")
        exit(0)
    end
    repeat = parse(Int, args[1])
    cpu_offset = parse(Int, args[2])
    @printf("CPU offset: %d\n", cpu_offset)

    parallelized = result_t()
    iterative = result_t()
    start = time_ns()
    dataset = create_dataset(TEMP_FILENAME, TEMP_SIZE)
    parallelized_regression(repeat, cpu_offset, dataset, parallelized)
    iterative_regression(dataset, iterative)
    t = time_ns() - start
    @printf("Total execution time: %lf ms\n", t * 1e-6)
    @printf("Average kernel execution time: %lf us\n", parallelized.ktime * 1e-3 / repeat)

    open(RESULT_FILENAME, "a") do file
        for r in (parallelized, iterative)
            @printf(file, "%.3f   %.3f   %3.f   %d\n", r.a0, r.a1, r.ktime * 1e-6, r.rsquared)
        end
    end

    @printf("\n> TEMPERATURE REGRESSION (%d)\n\n", TEMP_SIZE)
    for (title, r) in (("Parallelized", parallelized), ("Iterative", iterative))
        @printf("\t%s\n\t--------\n\t| Equation: y = %.3fx + %.3f\n\n", title, r.a1, r.a0)
    end

    tol = 1.0f-3
    ok = abs(iterative.a0 - parallelized.a0) <= tol * abs(iterative.a0) &&
         abs(iterative.a1 - parallelized.a1) <= tol * abs(iterative.a1)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
