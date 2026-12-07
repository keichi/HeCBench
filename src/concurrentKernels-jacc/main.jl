# concurrentKernels: nkernels spin kernels on separate streams, then a sum
# kernel on one more stream that waits for them. Ported from concurrentKernels-cuda.
# Usage: julia --project=../jacc-common main.jl <number of concurrent kernels>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# A kernel that does no real work but runs for clock_count loop iterations
@inline function clock_block(i, d_o, k, clock_count)
    clock_offset = 0
    j = Int32(0)
    while j < clock_count
        # 32-bit partial sums: with an Int64 accumulator LLVM widens the loop
        # counter and computes % 3 with 64-bit mul.hi (2x slower than nvcc).
        jend = clock_count - j > Int32(1 << 24) ? j + Int32(1 << 24) : clock_count
        part = Int32(0)
        while j < jend
            part += Core.Intrinsics.srem_int(j, Int32(3))
            j += Int32(1)
        end
        clock_offset += part
    end
    @inbounds d_o[k] = clock_offset
    return nothing
end

# The original's single-warp shared-memory reduction, as one work item
# (integer sum, so the order does not matter).
@inline function sum_kernel(i, d_clocks, N)
    my_sum = 0
    for k in 1:N
        @inbounds my_sum += d_clocks[k]
    end
    @inbounds d_clocks[1] = my_sum
    return nothing
end

function run!(d_a, streams, nkernels, time_clocks)
    nstreams = nkernels + 1
    for i in 1:nkernels
        JACC.parallel_for(range = 1, f = clock_block, args = (d_a, i, time_clocks),
                          stream = streams[i], threads = 1, sync = false, shmem_size = 0)
    end
    # JACC has no events (cudaEventRecord/cudaStreamWaitEvent): the host waits
    # for each kernel stream before queueing the sum on the last stream.
    for i in 1:nkernels
        JACC.synchronize(stream = streams[i])
    end
    JACC.parallel_for(range = 1, f = sum_kernel, args = (d_a, nkernels),
                      stream = streams[nstreams], threads = 1, sync = false, shmem_size = 0)
    JACC.synchronize(stream = streams[nstreams])
    return Array(d_a)[1]
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <number of concurrent kernels>\n", PROGRAM_FILE)
        return 1
    end
    nkernels = parse(Int, args[1])
    nstreams = nkernels + 1
    kernel_time = 20.0f0
    @printf("[%s] - Starting...\n", PROGRAM_FILE)

    d_a = JACC.zeros(Int, nkernels)
    streams = [JACC.create_stream() for _ in 1:nstreams]

    # JACC exposes no device attributes (cudaDevAttrClockRate): use this
    # GPU's value (RTX 3060, kHz) unless CLOCK_RATE_KHZ is set.
    clockRate = parse(Int, get(ENV, "CLOCK_RATE_KHZ", "1837000"))
    time_clocks = trunc(Int, kernel_time * Float32(clockRate))
    @printf("time clocks = %d\n", time_clocks)

    run!(d_a, streams, nkernels, Int32(10))  # JIT warm-up, untimed

    start = time_ns()
    a = run!(d_a, streams, nkernels, time_clocks % Int32)
    t = time_ns() - start
    @printf("Measured time for sample = %.3fs\n", t * 1e-9)

    s = 0
    for i in 0:time_clocks-1
        s += i % 3
    end
    println(a == nkernels * s ? "PASS" : "FAIL")
    return 0
end

exit(main(ARGS))
