# matern: Matern (nu = 2.5) kernel summation over 50 sources for each target point.
# Ported from matern-cuda (matern-omp has a different, two-kernel design).
# Usage: julia --project=../jacc-common main.jl <number of points> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NSOURCES = 50

# The CUDA kernel stages targets/sources/weights in shared memory (a cache)
# and has thread ty == 0 sum the 50 per-source terms serially; here one work
# item per target does the same serial sum, reading global memory directly.
@inline function matern_term(t1, t2, t3, s1, s2, s3, w, l)
    squared_diff = 0.0f0
    squared_diff += (t1 - s1) * (t1 - s1)
    squared_diff += (t2 - s2) * (t2 - s2)
    squared_diff += (t3 - s3) * (t3 - s3)
    diff = sqrt(squared_diff)
    s5 = sqrt(5.0f0)
    return (1.0f0 + s5 * diff / l + 5.0f0 * squared_diff / (3.0f0 * l * l)) *
           exp(-s5 * diff / l) * w
end

@inline function matern_kernel(i, l, sources, targets, weights, result)
    px = (i - 1) % Int32
    @inbounds begin
        t1 = targets[px * Int32(3) + Int32(1)]
        t2 = targets[px * Int32(3) + Int32(2)]
        t3 = targets[px * Int32(3) + Int32(3)]
        res = 0.0f0
        for py in Int32(0):Int32(NSOURCES - 1)
            res += matern_term(t1, t2, t3, sources[py * Int32(3) + Int32(1)],
                               sources[py * Int32(3) + Int32(2)],
                               sources[py * Int32(3) + Int32(3)], weights[py + Int32(1)], l)
        end
        result[px + Int32(1)] = res
    end
    return nothing
end

launch(n, l, ds, dt, dw, dr) =
    JACC.parallel_for(range = n, f = matern_kernel, args = (l, ds, dt, dw, dr), sync = false, shmem_size = 0)

function matern_reference(num_sources, num_targets, l, sources, targets, weights, result)
    for t in 0:(num_targets - 1)
        sum = 0.0f0
        for s in 0:(num_sources - 1)
            squared_diff = 0.0f0
            for i in 1:3
                squared_diff += (sources[s * 3 + i] - targets[t * 3 + i]) *
                                (sources[s * 3 + i] - targets[t * 3 + i])
            end
            diff = sqrt(squared_diff)
            sum += (1.0f0 + sqrt(5.0f0) * diff / l + 5.0f0 * squared_diff / (3.0f0 * l * l)) *
                   exp(-sqrt(5.0f0) * diff / l) * weights[s + 1]
        end
        result[t + 1] = sum
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of points> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    npoints = parse(Int, args[1])
    repeat = parse(Int, args[2])

    source_size = NSOURCES * 3
    weight_size = NSOURCES
    ntargets = npoints * npoints * npoints
    target_size = ntargets * 3

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    sources = [Float32(crand(g)) / rmax for _ in 1:source_size]
    weights = [Float32(crand(g)) / rmax for _ in 1:weight_size]
    targets = [Float32(crand(g)) / rmax for _ in 1:target_size]
    result = Vector{Float32}(undef, ntargets)
    result_ref = Vector{Float32}(undef, ntargets)

    d_sources = JACC.array(sources)
    d_weights = JACC.array(weights)
    d_targets = JACC.array(targets)
    d_result = JACC.array(Float32, ntargets)

    l = 0.1f0
    ntargets_small = 16 * 16 * 16
    println("------------------------------------------------------------")
    println("Verifying the kernel results with the problem size (16 cube)")
    println("------------------------------------------------------------")
    while l <= 1.0f5
        launch(ntargets_small, l, d_sources, d_targets, d_weights, d_result)
        matern_reference(NSOURCES, ntargets_small, l, sources, targets, weights, result_ref)
        copyto!(result, 1, d_result, 1, ntargets_small)
        ok = true
        for i in 1:ntargets_small
            if abs(result[i] - result_ref[i]) > 1.0f-3
                @printf("@%d actual=%f expected=%f\n", i - 1, result[i], result_ref[i])
                ok = false
                break
            end
        end
        @printf("Length scale = %.1e check = %s\n", l, ok ? "PASS" : "FAIL")
        l = l * 10.0f0
    end

    println("--------------------------------------------------------------------")
    @printf("Timing the kernel execution with the problem size (%d cube)\n", npoints)
    println("--------------------------------------------------------------------")

    l = 0.1f0
    while l <= 1.0f5
        println("Warmup..")
        for _ in 1:repeat
            launch(ntargets, l, d_sources, d_targets, d_weights, d_result)
        end
        t = elapsed_ns() do
            for _ in 1:repeat
                launch(ntargets, l, d_sources, d_targets, d_weights, d_result)
            end
        end
        @printf("Length scale = %.1e ", l)
        @printf("Average kernel execution time: %f (us)\n", Float32(t * 1.0f-3) / repeat)
        l = l * 10.0f0
    end
end

main(ARGS)
