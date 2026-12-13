# allreduce: baidu-allreduce ring allreduce over CUDA-aware MPI. Ported from
# allreduce-cuda as the single-rank run (OMPI_COMM_WORLD_LOCAL_RANK=0, no
# mpirun): with one rank the ring has no steps, so RingAllreduce is an output
# allocation, a device-to-device copy and a temporary buffer allocation. MPI
# (the length allgather, the ring sends and the kernel_add reduction they feed)
# is not available to JACC and is not ported.
# Usage: OMPI_COMM_WORLD_LOCAL_RANK=0 julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const mpi_size = 1
const mpi_rank = 0

function RingAllreduce(data, len)
    # with mpi_size ranks the segments would be len ÷ mpi_size (+1 for the first len % mpi_size)
    segment0 = len ÷ mpi_size + (len % mpi_size > 0 ? 1 : 0)
    output = JACC.array(Float32, len)
    copyto!(output, data)          # copy(): cudaMemcpyAsync D2D + stream synchronize
    JACC.synchronize()
    buffer = JACC.array(Float32, segment0)
    # ring scatter-reduce and allgather: mpi_size - 1 = 0 steps
    finalize(buffer)
    return output
end

function TestCollectivesGPU(sizes, iterations)
    env_str = get(ENV, "OMPI_COMM_WORLD_LOCAL_RANK", get(ENV, "SLURM_LOCALID", nothing))
    env_str === nothing && error("Could not find OMPI_COMM_WORLD_LOCAL_RANK or SLURM_LOCALID!")
    parse(Int, env_str)  # local rank: the only device here

    for (sz, iters) in zip(sizes, iterations)
        cpu_data = Vector{Float32}(undef, sz)
        data = JACC.array(Float32, sz)
        seconds = 0.0f0
        for _ in 1:iters
            fill!(cpu_data, 1.0f0)
            copyto!(data, cpu_data)
            output = Ref{typeof(data)}()
            seconds += Float32(elapsed_ns(() -> (output[] = RingAllreduce(data, sz))) * 1e-9)
            copyto!(cpu_data, output[])
            for j in 1:sz
                if cpu_data[j] != Float32(mpi_size)
                    println(stderr, "Unexpected result from allreduce: ", cpu_data[j])
                    return
                end
            end
            finalize(output[])
        end
        if mpi_rank == 0
            @printf("Verified allreduce for size %d (%g us per iteration)\n", sz, Float64(seconds) * 1e6 / iters)
        end
        finalize(data)
    end
end

function main()
    buffer_sizes = [0, 32, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 8388608, 67108864, 536870912]
    iterations = [100000, 100000, 100000, 100000, 1000, 1000, 1000, 1000, 100, 50, 10, 1]
    # JIT warm-up, untimed
    redirect_stdout(devnull) do
        TestCollectivesGPU([32], [2])
    end
    TestCollectivesGPU(buffer_sizes, iterations)
end

main()
