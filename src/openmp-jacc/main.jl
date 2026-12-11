# openmp: several CPU threads each copy a slice of an array to the device,
# increment it in a kernel and copy it back. Ported from openmp-cuda.
# Usage: julia -t auto --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# simply increments each array element by b
@inline function addConstant(idx, g_a, b::Int32, repeat::Int32)
    v = @inbounds g_a[idx]
    for i in Int32(0):(repeat - Int32(1))
        v += Core.Intrinsics.srem_int(i, b)  # b != 0; C % semantics
    end
    @inbounds g_a[idx] = v
    return nothing
end

function correctResult(data, n, b, repeat)
    for i in Int32(0):Int32(n - 1)
        sum = Int32(0)
        for j in Int32(0):Int32(repeat - 1)
            sum += j % Int32(b)
        end
        if sum + i != data[i + 1]
            @printf("check: %d != %d\n", data[i + 1], sum)
            return false
        end
    end
    return true
end

# One CPU task per "CPU thread"; CUDA.jl gives each task its own stream, as
# each host thread of the original uses its own default-stream context.
function work(a, nwords, num_cpu_threads, b, repeat)
    @sync for cpu_thread_id in 0:(num_cpu_threads - 1)
        Threads.@spawn begin
            nwords_per_kernel = nwords ÷ num_cpu_threads
            off = cpu_thread_id * nwords_per_kernel
            for n in 0:(nwords_per_kernel - 1)
                @inbounds a[off + n + 1] = (n + off) % Int32
            end
            d_a = JACC.array(Int32, nwords_per_kernel)  # uninitialised, like cudaMalloc
            copyto!(d_a, 1, a, off + 1, nwords_per_kernel)
            JACC.parallel_for(range = nwords_per_kernel, f = addConstant,
                              args = (d_a, Int32(b), Int32(repeat)), sync = true, shmem_size = 0)
            copyto!(a, off + 1, d_a, 1, nwords_per_kernel)
            finalize(d_a)
        end
    end
end

function main(args)
    println("main.jl Starting...\n")
    repeat = parse(Int, args[1])
    num_gpus = 1  # Use a single GPU

    @printf("number of host CPUs:\t%d\n", Sys.CPU_THREADS)
    @printf("number of devices:\t%d\n", num_gpus)

    nwords = num_gpus * 33554432
    b = 3  # value by which the array is incremented
    a = Vector{Int32}(undef, nwords)

    work(a, nwords, 1, b, repeat)  # JIT warm-up, not in the original

    overhead = 0.0  # record overhead of first run
    for i in 0:1
        f = 1
        while f <= 32
            start = time()
            work(a, nwords, f * num_gpus, b, repeat)
            stop = time()
            @printf("Work took %f seconds with %d CPU threads\n", stop - start, f * num_gpus)
            if f == 1
                overhead = i == 0 ? stop - start : overhead - (stop - start)
            end
            bResult = correctResult(a, nwords, b, repeat)
            println(bResult ? "PASS" : "FAIL")
            f *= 2
        end
    end
    @printf("Runtime overhead of first run is %f seconds\n", overhead)
end

main(ARGS)
