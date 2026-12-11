# tqs: task queue system; the device consumes tasks from a queue that the
# host refills, with dynamic task fetching through an atomic counter.
# Ported from tqs-cuda. Usage: julia --project=../jacc-common main.jl [-i threads] [-g blocks] [-w warmup] [-r reps] [-f file] [-k pattern] [-s pool] [-q queue] [-n iterations]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const SIGNAL_WORK_KERNEL = Int32(1)
const SIGNAL_NOTWORK_KERNEL = Int32(2)

const USAGE = """

Usage:  ./tq [options]

General options:
    -h        help
    -i <I>    # of device threads per block (default=64)
    -g <G>    # of device blocks (default=320)
    -t <T>    # of host threads (default=1)
    -w <W>    # of untimed warmup iterations (default=5)
    -r <R>    # of timed repetition iterations (default=1000)

Benchmark-specific options:
    -f <F>    patterns file name (default=input/patternsNP100NB512FB25.txt)
    -k <K>    pattern in file (default=1)
    -s <S>    task pool size (default=3200)
    -q <Q>    task queue size (default=320)
    -n <N>    # of iterations in heavy task (default=1000)
"""

function parse_params(args)
    p = Dict{Char, Any}('i' => 64, 'g' => 320, 't' => 1, 'w' => 5, 'r' => 1000,
                        'f' => "input/patternsNP100NB512FB25.txt", 'k' => 1, 's' => 3200, 'q' => 320, 'n' => 1000)
    k = 1
    while k <= length(args)
        a = args[k]
        o = length(a) == 2 && a[1] == '-' ? a[2] : '?'
        if o == 'h'
            print(stderr, USAGE)
            exit(0)
        elseif haskey(p, o) && k < length(args)
            p[o] = o == 'f' ? args[k + 1] : something(tryparse(Int, args[k + 1]), 0)  # atoi
            k += 2
        else
            print(stderr, "\nUnrecognized option!\n", USAGE)
            exit(0)
        end
    end
    @assert p['i'] > 0 "Invalid # of device threads!"
    @assert p['g'] > 0 "Invalid # of device blocks!"
    @assert p['t'] > 0 "Invalid # of host threads!"
    return p
end

# The CUDA kernel runs n_gpu_blocks persistent blocks: thread 0 takes the
# next task with atomicAdd on `consumed`, broadcasts it through __shared__
# memory, and the block's n_gpu_threads threads each update one data
# element of the task (__syncthreads between tasks). Without block-shared
# memory the queue is consumed per element here: the same number of
# persistent work items each take the next (task, lane) unit with an atomic
# add, so there are n_gpu_threads times more atomics on the counter.
# `data` is __restrict__ in the original, so its loop runs in a register.
@inline function task_queue(t, queue, data, consumed, iterations::Int32, offset::Int32,
                            gpuQueueSize::Int32, tile_size::Int32)
    next = (JACC.@atomic :monotonic consumed[1] += Int32(1)) - Int32(1)  # `+=` returns the new value
    while next < gpuQueueSize * tile_size
        q, tid = divrem(next, tile_size)
        @inbounds id, op = queue[q + Int32(1)]
        idx = (id - offset) * tile_size + tid + Int32(1)
        if op == SIGNAL_WORK_KERNEL
            @inbounds v = data[idx]
            for _ in Int32(1):iterations
                v += tile_size
            end
            @inbounds data[idx] = v + id
        end
        if op == SIGNAL_NOTWORK_KERNEL
            @inbounds data[idx] += tile_size + id
        end
        next = (JACC.@atomic :monotonic consumed[1] += Int32(1)) - Int32(1)
    end
    return nothing
end

function read_input(p)
    pool_size = p['s']
    pattern = zeros(Int32, pool_size)
    file = p['f']
    if !isfile(file)
        @printf("Unable to open file %s\n", file)
        exit(255)
    end
    vals = parse.(Int32, split(read(file, String)))
    for y in 0:p['k'], x in 1:512  # rows 0 .. pattern, the last one stays
        pattern[x] = vals[y * 512 + x]
    end
    task_pool = [(Int32(i), SIGNAL_NOTWORK_KERNEL) for i in 0:(pool_size - 1)]
    for i in 1:pool_size
        pattern[i] = pattern[(i - 1) % 512 + 1]
        if pattern[i] == 1
            task_pool[i] = (Int32(i - 1), SIGNAL_WORK_KERNEL)
        end
    end
    return pattern, task_pool
end

function verify(data, pattern, poolSize, iterations, n_work_items)
    error = 0
    for i in 0:(poolSize * n_work_items - 1)
        pat = pattern[i ÷ n_work_items + 1]
        if pat == SIGNAL_WORK_KERNEL
            data[i + 1] - n_work_items * iterations - i ÷ n_work_items != 0 && (error += 1)
        end
        if pat == SIGNAL_NOTWORK_KERNEL
            data[i + 1] - n_work_items * 1 - i ÷ n_work_items != 0 && (error += 1)
        end
    end
    error != 0 && @printf("Test failed\n")
end

function main(args)
    p = parse_params(args)
    max_gpu_threads = 256
    @assert p['i'] <= max_gpu_threads "The thread block size is greater than the maximum thread block size that can be used on this device"
    T, Q, pool_size = p['i'], p['q'], p['s']

    h_pattern, h_task_pool = read_input(p)
    h_task_queues = h_task_pool[1:Q]  # real tasks, so the warm-up launch indexes in bounds
    h_data_pool = zeros(Int32, pool_size * T)
    h_data_queues = zeros(Int32, Q * T)
    h_consumed = zeros(Int32, 1)

    d_task_queues = JACC.array(h_task_queues)
    d_data_queues = JACC.zeros(Int32, Q * T)
    d_consumed = JACC.zeros(Int32, 1)

    launch(offset) = JACC.parallel_for(range = p['g'] * T, f = task_queue,
                                       args = (d_task_queues, d_data_queues, d_consumed, Int32(p['n']),
                                               Int32(offset), Int32(Q), Int32(T)),
                                       sync = false, threads = T, shmem_size = 0)
    # JIT warm-up (the original's n_warmup iterations are inside its timed loop)
    launch(0)
    JACC.synchronize()

    start = time_ns()
    for rep in 1:(p['r'] + p['w'])
        fill!(h_data_pool, 0)  # reset
        n_written_tasks = 0
        n_consumed_tasks = 0
        while n_consumed_tasks < pool_size
            # host_insert_tasks
            copyto!(h_task_queues, 1, h_task_pool, n_consumed_tasks + 1, Q)
            copyto!(h_data_queues, 1, h_data_pool, n_consumed_tasks * T + 1, Q * T)
            n_written_tasks += Q

            copyto!(d_task_queues, h_task_queues)
            copyto!(d_data_queues, h_data_queues)
            copyto!(d_consumed, h_consumed)
            launch(n_consumed_tasks)
            copyto!(h_data_pool, n_consumed_tasks * T + 1, d_data_queues, 1, Q * T)
            n_consumed_tasks += Q
        end
    end
    time = time_ns() - start
    @printf("Total task execution time for %d iterations: %f (ms)\n", p['r'] + p['w'], Float32(time * 1.0f-6))

    verify(h_data_pool, h_pattern, pool_size, p['n'], T)
    @printf("Test Passed\n")
end

main(ARGS)
