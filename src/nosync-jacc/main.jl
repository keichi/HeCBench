# nosync: thrust::sequence, thrust::inclusive_scan and an asynchronous
# thrust::reduce (std::async) on n integers, repeated with fresh vectors.
# Ported from nosync-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function sequence_kernel(i, d)
    @inbounds d[i] = (i - 1) % Int32
    return nothing
end

# One iteration of the original loop body; returns reduce - last scan value.
function iteration(n)
    # thrust::device_vector<int>(n) value-initialises (a fill kernel)
    d_vec = JACC.zeros(Int32, n)
    d_res = JACC.zeros(Int32, n)
    JACC.parallel_for(range = n, f = sequence_kernel, args = (d_vec,), sync = false, shmem_size = 0)
    # par_nosync has no JACC equivalent; the reduce task runs on its own task-local
    # stream, so the sequence must be finished before it starts.
    JACC.synchronize()
    # reduce(+) keeps Int32 wrap-around like thrust::reduce<int> (sum would widen)
    future_result = Threads.@spawn reduce(+, d_vec)
    accumulate!(+, d_res, d_vec)
    last = Array(view(d_res, n:n))[1]
    s = fetch(future_result) - last
    finalize(d_vec)
    finalize(d_res)
    return s
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    println("Thrust version: JACC")

    iteration(Int(n))  # JIT warm-up at full size (small sizes take other reduce/scan paths)
    sum = Ref(Int32(-1))
    t = elapsed_ns() do
        for i in 1:repeat
            sum[] = iteration(Int(n))
        end
    end
    @printf("Average execution time: %g (us)\n", (t * 1.0f-3) / repeat)
    println(sum[] == 0 ? "PASS" : "FAIL")
end

main(ARGS)
