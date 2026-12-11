# kernelLaunch: launch time of 1-thread kernels with 16, 256 and 4096 bytes of
# by-value arguments. Ported from kernelLaunch-cuda. Usage: julia --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# DO_NOT_OPTIMIZE_AWAY: out is nullptr in every launch; here `nothing`.
@inline function kernel(i, args, out)
    if out !== nothing
        @inbounds out[1] = args[i]
    end
    return nothing
end

@inline launch(args) = JACC.parallel_for(range = 1, f = kernel, args = (args, nothing), sync = false, shmem_size = 0)

function main(argv)
    if length(argv) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, argv[1])

    small_kernel_args = ntuple(_ -> Int8(0), Val(16))
    medium_kernel_args = ntuple(_ -> Int8(0), Val(256))
    large_kernel_args = ntuple(_ -> Int8(0), Val(4096))

    for i in 1:repeat  # warmup
        launch(small_kernel_args)
    end
    JACC.synchronize()
    t = elapsed_ns() do
        for i in 1:repeat
            launch(small_kernel_args)
        end
    end
    @printf("Average execution time of kernelWithSmallArgs: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    for i in 1:repeat  # warmup
        launch(medium_kernel_args)
    end
    JACC.synchronize()
    # as in the original, no device synchronize before the clock stops
    start = time_ns()
    for i in 1:repeat
        launch(medium_kernel_args)
    end
    t = time_ns() - start
    @printf("Average execution time of kernelWithMediumArgs: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    for i in 1:repeat  # warmup
        launch(large_kernel_args)
    end
    JACC.synchronize()
    t = elapsed_ns() do
        for i in 1:repeat
            launch(large_kernel_args)
        end
    end
    @printf("Average execution time of kernelWithLargeArgs: %f (us)\n", Float32(t * 1.0f-3) / repeat)
end

main(ARGS)
