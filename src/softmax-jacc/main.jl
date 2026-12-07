# softmax: row-wise softmax over numSlice slices of sliceSize elements.
# Ported from softmax-cuda (softmax-omp has implementation 0 only).
# Usage: julia --project=../jacc-common main.jl <number of slices> <slice size> <implementation> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Implementation 0: one work item per slice.
@inline function softmax_kernel(i, sliceSize::Int32, src, dest)
    base = ((i - 1) % Int32) * sliceSize
    @inbounds max_ = src[base + Int32(1)]
    for j in Int32(1):sliceSize
        @inbounds max_ = max(max_, src[base + j])
    end
    s = 0.0f0
    for j in Int32(1):sliceSize
        @inbounds s += exp(src[base + j] - max_)
    end
    for j in Int32(1):sliceSize
        @inbounds dest[base + j] = exp(src[base + j] - max_) / s
    end
    return nothing
end

# Implementation 1 (softMax2) reduces each slice across a 32-lane warp. JACC
# has no warp operations, so the same work split is done in three launches:
# 32 work items per slice write partial max/sum values to scratch arrays,
# and each later pass folds the slice's 32 partials (served from cache).
const LANES = Int32(32)

@inline function slice_max(pm, s)
    m = @inbounds pm[s * LANES + Int32(1)]
    for l in Int32(2):LANES
        @inbounds m = max(m, pm[s * LANES + l])
    end
    return m
end

@inline function slice_sum(ps, s)
    t = 0.0f0
    for l in Int32(1):LANES
        @inbounds t += ps[s * LANES + l]
    end
    return t
end

@inline function partial_max_kernel(i, sliceSize::Int32, src, pm)
    s, l = divrem((i - 1) % Int32, LANES)
    base = s * sliceSize
    @inbounds m = src[base + Int32(1)]
    for j in l:LANES:(sliceSize - Int32(1))
        @inbounds m = max(m, src[base + j + Int32(1)])
    end
    @inbounds pm[i] = m
    return nothing
end

@inline function partial_sum_kernel(i, sliceSize::Int32, src, pm, ps)
    s, l = divrem((i - 1) % Int32, LANES)
    base = s * sliceSize
    m = slice_max(pm, s)
    t = 0.0f0
    for j in l:LANES:(sliceSize - Int32(1))
        @inbounds t += exp(src[base + j + Int32(1)] - m)
    end
    @inbounds ps[i] = t
    return nothing
end

@inline function normalize_kernel(i, sliceSize::Int32, src, dest, pm, ps)
    s, l = divrem((i - 1) % Int32, LANES)
    base = s * sliceSize
    m = slice_max(pm, s)
    t = slice_sum(ps, s)
    for j in l:LANES:(sliceSize - Int32(1))
        @inbounds dest[base + j + Int32(1)] = exp(src[base + j + Int32(1)] - m) / t
    end
    return nothing
end

function softmax2!(numSlice, ss, src, dest, pm, ps)
    n = numSlice * Int(LANES)
    JACC.parallel_for(range = n, f = partial_max_kernel, args = (ss, src, pm), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = partial_sum_kernel, args = (ss, src, pm, ps), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = normalize_kernel, args = (ss, src, dest, pm, ps), sync = false, shmem_size = 0)
end

function softmax_cpu(numSlice, sliceSize, src)
    dest = similar(src)
    for i in 0:(numSlice - 1)
        b = i * sliceSize
        max_ = src[b + 1]
        for j in 2:sliceSize
            max_ = max_ < src[b + j] ? src[b + j] : max_
        end
        s = 0.0f0
        for j in 1:sliceSize
            e = exp(src[b + j] - max_)
            s += e
            dest[b + j] = e
        end
        for j in 1:sliceSize
            dest[b + j] /= s
        end
    end
    return dest
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <number of slices> <slice size> <implementations> <repeat>")
        println("implementation 0: naive")
        println("implementation 1: optimized")
        exit(1)
    end
    numSlice, sliceSize, kernel, repeat = parse.(Int, args)
    numElem = numSlice * sliceSize

    g = CRand(2)
    input = [Float32(crand(g) % 13) for _ in 1:numElem]

    d_input = JACC.array(input)
    d_output = JACC.zeros(Float32, numElem)
    ss = Int32(sliceSize)
    if kernel == 1
        pm = JACC.zeros(Float32, numSlice * Int(LANES))
        ps = JACC.zeros(Float32, numSlice * Int(LANES))
        launch = () -> softmax2!(numSlice, ss, d_input, d_output, pm, ps)
    else
        launch = () -> JACC.parallel_for(range = numSlice, f = softmax_kernel,
                                         args = (ss, d_input, d_output), sync = false, shmem_size = 0)
    end

    launch()  # JIT warm-up (the original has none; compilation would dominate otherwise)
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (t * 1e-6) / repeat)

    output_gpu = Array(d_output)
    output_cpu = softmax_cpu(numSlice, sliceSize, input)
    ok = true
    for i in 1:numElem
        if abs(output_cpu[i] - output_gpu[i]) > 1e-3
            @printf("@index %d host: %f device: %f\n", i - 1, output_cpu[i], output_gpu[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
