# clock: per-block timing of a shared-memory min reduction with the device clock().
# Ported from clock-cuda. Usage: main.jl
# JACC has no device clock(): the reduction runs as in CUDA (JACC.shared + sync_workgroup),
# but the clock values cannot be sampled (see the stderr message).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_BLOCKS = 32
const NUM_THREADS = 256

@inline function timed_reduction(i, input, output)
    shared = shared_inline(input)  # copy input (2 * NUM_THREADS floats), then barrier
    tid = ((i - 1) % Int32) % Int32(NUM_THREADS)
    bid = ((i - 1) % Int32) ÷ Int32(NUM_THREADS)
    # Perform reduction to find minimum.
    d = Int32(NUM_THREADS)
    while d > 0
        JACC.sync_workgroup()
        if tid < d
            @inbounds f0 = shared[tid + 1]
            @inbounds f1 = shared[tid + d + 1]
            if f1 < f0
                @inbounds shared[tid + 1] = f1
            end
        end
        d ÷= Int32(2)
    end
    tid == 0 && @inbounds output[bid + 1] = shared[1]
    JACC.sync_workgroup()
    return nothing
end

launch!(dinput, doutput) =
    JACC.parallel_for(range = NUM_BLOCKS * NUM_THREADS, f = timed_reduction, args = (dinput, doutput),
                      sync = false, threads = NUM_THREADS, shmem_size = 2 * NUM_THREADS * sizeof(Float32))

function main()
    println("CUDA Clock sample")
    input = Float32[i for i in 0:NUM_THREADS*2-1]
    dinput = JACC.array(input)
    doutput = JACC.array(Float32, NUM_BLOCKS)
    launch!(dinput, doutput)  # JIT warm-up
    t = elapsed_ns(() -> launch!(dinput, doutput))
    output = Array(doutput)
    get(ENV, "DEBUG", "no") == "yes" && println(stderr, "block minima: ", output)

    # shortcut: no device clock() or clock-rate attribute in JACC; fixed at this GPU's
    # rate (RTX 3060, kHz), override with CLOCK_RATE_KHZ.
    clockRate = parse(Int, get(ENV, "CLOCK_RATE_KHZ", "1837000"))
    println(stderr, "note: JACC has no device clock(): 'Total clocks' is the host-timed launch ",
            "(", t, " ns, including launch overhead) times CLOCK_RATE_KHZ; per-block clocks ",
            "cannot be sampled, so the execution efficiency is nan")
    @printf("Total clocks = %d\n", round(Int, t * clockRate / 1e6))
    println("Execution efficiency = nan")  # C printf("%Lf") of NaN
end

main()
