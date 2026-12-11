# memcpy: host-to-device and device-to-host copy time of pageable buffers
# from 64 B to 2 MB. Ported from memcpy-cuda. Usage: julia --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_SIZE = 16

function main(args)
    if length(args) != 1
        println(stderr, "Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    size = [1 << (i + 6) for i in 0:NUM_SIZE-1]

    for i in 1:NUM_SIZE
        A = fill(Int32(1), size[i] ÷ sizeof(Int32))
        d_A = JACC.zeros(Int32, length(A))

        # The original's cudaMemcpyAsync from pageable (malloc) memory is staged
        # and returns once the host buffer is consumed; copyto! is the
        # synchronous equivalent on the default stream.
        for j in 1:repeat  # warmup
            copyto!(d_A, A)
        end
        timeH2D = Int64(elapsed_ns() do
            for j in 1:repeat
                copyto!(d_A, A)
            end
        end)
        @printf("Copy %d bytes from host to device takes %g us\n", size[i], Float32(timeH2D * 1.0f-3) / repeat)

        for j in 1:repeat  # warmup
            copyto!(A, d_A)
        end
        timeD2H = Int64(elapsed_ns() do
            for j in 1:repeat
                copyto!(A, d_A)
            end
        end)
        @printf("Copy %d bytes from device to host takes %g us\n", size[i], Float32(timeD2H * 1.0f-3) / repeat)

        finalize(d_A)
        @printf("Timing gap in nanoseconds per byte: %g\n\n", Float32(abs(timeH2D - timeD2H)) / (repeat * size[i]))
    end
end

main(ARGS)
