# prefetch: y += x over managed memory, with and without cudaMemPrefetchAsync
# to the device before each launch. Ported from prefetch-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
#
# Not expressible in JACC: managed memory (cudaMallocManaged), its page
# migration and cudaMemPrefetchAsync, which are what the benchmark measures.
# Both sections use plain device arrays instead: the timed region copies the
# host-initialised inputs to the device once (in place of the first
# iteration's migration) and then launches and synchronizes `repeat` times.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function add_kernel(i, x, y)
    @inbounds y[i] += x[i]
    return nothing
end

function run_section(title, numElements, repeat)
    println(title)
    A = fill(1.0f0, numElements)
    B = fill(2.0f0, numElements)
    dA = JACC.array(Float32, numElements)
    dB = JACC.array(Float32, numElements)

    t = elapsed_ns() do
        copyto!(dA, A)
        copyto!(dB, B)
        for _ in 1:repeat
            JACC.parallel_for(range = numElements, f = add_kernel, args = (dA, dB),
                              threads = 256, sync = false, shmem_size = 0)
            JACC.synchronize()
        end
    end
    @printf("Average execution time: %f (ms)\n", Float32(t) * 1.0f-6 / repeat)

    copyto!(B, dB)
    maxError = 0.0f0
    for i in 1:numElements
        maxError = max(maxError, abs(B[i] - (repeat + 2)))
    end
    finalize(dA)
    finalize(dB)
    println(maxError == 0.0f0 ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    println("info: set device to 0")
    println(stderr, "managed memory and cudaMemPrefetchAsync are not expressible in JACC: ",
            "both sections time a host-to-device copy plus synchronized launches on device arrays")

    numElements = 64 * 1024 * 1024

    # JIT warm-up of the kernel, copies and printf formats
    redirect_stdout(devnull) do
        run_section("", 1024, 1)
    end

    for _ in 1:10
        run_section("Concurrent managed access with prefetch", numElements, repeat)
    end
    for _ in 1:10
        run_section("Concurrent managed access without prefetch", numElements, repeat)
    end
end

main(ARGS)
