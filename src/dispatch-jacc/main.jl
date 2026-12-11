# dispatch: enqueue rate and dispatch latency of an empty kernel.
# Ported from dispatch-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARMUP_RUN_COUNT = 100
const TIMING_RUN_COUNT = 1000
const TOTAL_RUN_COUNT = WARMUP_RUN_COUNT + TIMING_RUN_COUNT
const BATCH_SIZE = 1000

@inline empty_kernel(i) = nothing

# NUM_GROUPS * GROUP_SIZE = 1 work item
@inline launch() = JACC.parallel_for(range = 1, f = empty_kernel, args = (), sync = false, shmem_size = 0)

function print_timing(test, results, batch = 1)
    total_us = 0.0f0
    for r in results[WARMUP_RUN_COUNT+1:end]  # skip warm-up runs
        total_us += (r * 1000) / batch
    end
    mean_us = total_us / TIMING_RUN_COUNT
    total_us = 0.0f0
    for r in results[WARMUP_RUN_COUNT+1:end]
        dev_us = ((r * 1000) / batch) - mean_us
        total_us += dev_us * dev_us
    end
    stddev_us = sqrt(total_us / TIMING_RUN_COUNT)
    @printf("\n %s: mean = %.1f us, stddev = %.1f us\n", test, mean_us, stddev_us)
end

ms(start, stop) = Float32((stop - start) * 1e-6)

function main()
    results = zeros(Float32, TOTAL_RUN_COUNT)
    launch(); JACC.synchronize()  # JIT warm-up (the original's warm-up runs are timed, then skipped)

    # Kernel launch enqueue rate
    for i in 1:TOTAL_RUN_COUNT
        start = time_ns()
        launch()
        stop = time_ns()
        results[i] = ms(start, stop)
    end
    print_timing("Enqueue rate", results)

    # Single dispatch execution latency
    for i in 1:TOTAL_RUN_COUNT
        start = time_ns()
        launch()
        JACC.synchronize()
        stop = time_ns()
        results[i] = ms(start, stop)
    end
    print_timing("Single dispatch latency", results)

    # Batch dispatch execution latency
    for i in 1:TOTAL_RUN_COUNT
        start = time_ns()
        for j in 1:BATCH_SIZE
            launch()
        end
        JACC.synchronize()
        stop = time_ns()
        results[i] = ms(start, stop)
    end
    print_timing("Batch dispatch latency", results, BATCH_SIZE)
end

main()
