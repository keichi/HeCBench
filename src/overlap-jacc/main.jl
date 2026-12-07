# overlap: overlap of kernel execution with host<->device copies, issuing a
# kernel, the next frame's upload and the current frame's download on 1 or 4
# streams. Ported from overlap-cuda. Usage: julia --project=../jacc-common main.jl
#
# Not expressible in JACC (1.5.1): pinned host memory (cudaHostAlloc) and
# asynchronous host<->device copies on a stream (cudaMemcpyAsync). JACC's
# streams only take kernel launches (parallel_for/parallel_reduce); copies are
# Base.copyto!, which runs on the backend's default stream and, for the plain
# (pageable) host Arrays JACC offers, returns only when the copy is done. So
# the kernels run on their streams as in the original, but every copy is
# synchronous: before a copy, the stream whose kernel touches that buffer is
# synchronized (there are no events), and copies cannot overlap kernels or
# each other. The measured "overlapped" time is therefore not an overlap
# measurement, and both timings include pageable-memory copies.
# The original's first (1-stream) experiment runs cold; here one untimed pass
# warms up the JIT first.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const STREAM_COUNT = 4
const N = Int32(1 << 22)
const nreps = 10       # number of times each experiment is repeated
const inner_reps = Int32(5)  # loop iterations in the GPU kernel
const memsize = N * sizeof(Int32)

@inline function incKernel(idx, g_out, g_in, N, inner_reps)
    if idx <= N
        for i in Int32(0):inner_reps-Int32(1)
            @inbounds g_out[idx] = (i == 0 ? g_in[idx] : g_out[idx]) + Int32(1)
        end
    end
    return nothing
end

function processWithStreams(streams_used, h_data_in, d_data_in, h_data_out, d_data_out, stream)
    current_stream = 1
    start = time_ns()
    for _ in 1:nreps
        next_stream = current_stream % streams_used + 1

        # Process current frame
        JACC.parallel_for(range = Int(N), f = incKernel,
                          args = (d_data_out[current_stream], d_data_in[current_stream], N, inner_reps),
                          stream = stream[current_stream], sync = false, threads = 256, shmem_size = 0)

        # Upload next frame (synchronous copy: wait for kernels reading it first)
        JACC.synchronize(stream = stream[next_stream])
        copyto!(d_data_in[next_stream], h_data_in[next_stream])

        # Download current frame
        JACC.synchronize(stream = stream[current_stream])
        copyto!(h_data_out[current_stream], d_data_out[current_stream])

        current_stream = next_stream
    end
    for s in stream
        JACC.synchronize(stream = s)
    end
    JACC.synchronize()
    return Float32((time_ns() - start) * 1e-6)  # milliseconds
end

function main()
    @printf("Length of the array = %d\n", N)

    # cudaHostAlloc -> plain host arrays (pinned memory is not expressible)
    h_data_in = [zeros(Int32, N) for _ in 1:STREAM_COUNT]
    h_data_out = [Vector{Int32}(undef, N) for _ in 1:STREAM_COUNT]
    d_data_in = [JACC.zeros(Int32, N) for _ in 1:STREAM_COUNT]
    d_data_out = [JACC.array(Int32, N) for _ in 1:STREAM_COUNT]
    stream = [JACC.create_stream() for _ in 1:STREAM_COUNT]

    processWithStreams(STREAM_COUNT, h_data_in, d_data_in, h_data_out, d_data_out, stream)  # JIT warm-up

    # Process pipelined work
    serial_time = processWithStreams(1, h_data_in, d_data_in, h_data_out, d_data_out, stream)
    overlap_time = processWithStreams(STREAM_COUNT, h_data_in, d_data_in, h_data_out, d_data_out, stream)

    @printf("\nAverage measured timings over %d repetitions:\n", nreps)
    @printf(" Avg. time when execution fully serialized\t: %f ms\n", serial_time / nreps)
    @printf(" Avg. time when overlapped using %d streams\t: %f ms\n", STREAM_COUNT,
            overlap_time / nreps)
    @printf(" Avg. speedup gained (serialized - overlapped)\t: %f\n",
            (serial_time - overlap_time) / nreps)

    @printf("\nMeasured throughput:\n")
    @printf(" Fully serialized execution\t\t: %f GB/s\n", (nreps * (memsize * 2e-6)) / serial_time)
    @printf(" Overlapped using %d streams\t\t: %f GB/s\n", STREAM_COUNT,
            (nreps * (memsize * 2e-6)) / overlap_time)

    # Verify the results
    bResults = all(h -> all(==(inner_reps), h), h_data_out)
    @printf("\n%s\n", bResults ? "PASS" : "FAIL")
    exit(bResults ? 0 : 1)
end

main()
