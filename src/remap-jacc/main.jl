import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_THREADS = 256

# 0-based positions as in the original, +1 at the array accesses
@inline function remap_kernel(i, second_order, first_order, output, N, K)
    idx = second_order[i]
    output[first_order[idx+1]+1] = Int32(i - 1)
    idx += Int32(1)
    while idx < N && (i == K || idx != second_order[i+1])
        output[first_order[idx+1]+1] = Int32(i - 1)
        idx += Int32(1)
    end
    return nothing
end

@inline sequence_kernel(i, a) = (a[i] = Int32(i - 1); nothing)
@inline head_kernel(j, flags, buffer) = (flags[j] = j == 1 || buffer[j] != buffer[j-1]; nothing)

function eval_remap(N::Int32, repeat::Int)
    h_input = Vector{Int32}(undef, N)
    g = CRand(123)
    for i in 1:N
        h_input[i] = crand(g) % N
    end
    h_output = Vector{Int32}(undef, N)

    seq_time = 0; sort_time = 0; unique_time = 0; kernel_time = 0
    copy_time = 0; alloc_time = 0; dealloc_time = 0

    offload_start = time_ns()

    for i in 1:repeat
        local d_input, d_output, order1, order2, buffer, heads
        alloc_time += elapsed_ns() do
            d_input = JACC.array(Int32, N)
            d_output = JACC.array(Int32, N)
            # thrust::device_vector<int>(N) value-initialises
            order1 = JACC.zeros(Int32, N)
            order2 = JACC.zeros(Int32, N)
        end

        copy_time += elapsed_ns() do
            copyto!(d_input, h_input)
        end

        seq_time += elapsed_ns() do
            JACC.parallel_for(range = N, f = sequence_kernel, args = (order1,), sync = false, shmem_size = 0)
            JACC.parallel_for(range = N, f = sequence_kernel, args = (order2,), sync = false, shmem_size = 0)
        end

        # thrust::sort_by_key(buffer, order1) -> stable sortperm + gathers
        sort_time += elapsed_ns() do
            p = sortperm(d_input)
            buffer = d_input[p]
            order1 = order1[p]
        end

        # thrust::unique_by_key(buffer, order2) -> run heads by findall, gather order2 there
        # (the compacted keys are not used afterwards and are not written)
        unique_time += elapsed_ns() do
            flags = JACC.array(Bool, N)
            JACC.parallel_for(range = N, f = head_kernel, args = (flags, buffer), sync = false, shmem_size = 0)
            heads = order2[findall(flags)]
        end

        K = length(heads)

        i == 1 && @printf("Percentage of unique elements: %.1f %%\n", Float32(K) * 100 / N)

        kernel_time += elapsed_ns() do
            JACC.parallel_for(range = K, f = remap_kernel, args = (heads, order1, d_output, N, K),
                              sync = false, threads = NUM_THREADS, shmem_size = 0)
        end

        copy_time += elapsed_ns() do
            copyto!(h_output, d_output)
        end

        dealloc_time += elapsed_ns() do
            finalize(d_output)
            finalize(d_input)
        end
    end

    offload_time = time_ns() - offload_start

    @printf("Average offload time: %f (s)\n", offload_time * 1.0f-9 / repeat)
    @printf("Average execution time of memory allocation : %f (us)\n", (alloc_time * 1.0f-3) / repeat)
    @printf("Average execution time of memory deallocation : %f (us)\n", (dealloc_time * 1.0f-3) / repeat)
    @printf("Average execution time of data copy : %f (us)\n", (copy_time * 1.0f-3) / repeat)
    @printf("Average execution time of Thrust sequence : %f (us)\n", (seq_time * 1.0f-3) / repeat)
    @printf("Average execution time of Thrust sort-by-key : %f (us)\n", (sort_time * 1.0f-3) / repeat)
    @printf("Average execution time of Thrust unique-by-key : %f (us)\n", (unique_time * 1.0f-3) / repeat)
    @printf("Average execution time of remap kernel: %f (us)\n", (kernel_time * 1.0f-3) / repeat)

    cs1 = Int32(0); cs2 = Int32(0)
    for i in 1:N-1
        cs1 ⊻= h_output[i] - h_output[i+1]
    end
    for i in 1:N
        cs2 ⊻= h_output[i]
    end
    @printf("Checksum: %d %d\n", cs1, cs2)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    N = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    # warmup and run
    for i in 0:1
        @printf("\nRun %d\n", i)
        eval_remap(N, repeat)
    end
    return 0
end

exit(main(ARGS))
