import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# What the original measures is Unified Memory: every task's data lives in
# cudaMallocManaged memory, tasks of size >= 100 run cublasDgemv on one stream
# per OpenMP thread (pages migrate to the device on demand), smaller ones run on
# the host. JACC has no managed memory, so the migration becomes explicit:
# each worker (one Julia task per host thread, each with its own task-local
# stream) copies a device task's matrix and vector into preallocated device
# buffers, runs mul! (cublasDgemv) and copies the result back. Host tasks run
# the host gemv as in the original. Not expressible: managed memory and its
# on-demand page migration.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

const MAXSIZE = 999  # sizes are max(floor(drand48() * 1000), 64)

struct Task
    size::Int
    data::Vector{Float64}
    result::Vector{Float64}
    vector::Vector{Float64}
end

function allocate_task(size)
    data = [drand48() for _ in 1:size*size]
    result = zeros(Float64, size)
    vector = [drand48() for _ in 1:size]
    return Task(size, data, result, vector)
end

initialise_tasks(N) = [allocate_task(max(trunc(Int, drand48() * 1000.0), 64)) for _ in 1:N]

# simple host dgemv: row-major, square
function gemv(m, n, alpha, A, x, beta, result)
    for i in 1:m
        result[i] *= beta
        for j in 1:n
            result[i] += A[(i-1)*n+j] * x[j]
        end
    end
end

# reference of the device dgemv (column-major: A^T x for row-major data)
function ref_gemv(m, n, A, x)
    result = zeros(Float64, n)
    for i in 1:n
        for j in 1:m
            result[i] += A[(j-1)*n+i] * x[j]
        end
    end
    return result
end

struct DeviceBuffers{V}
    A::V
    x::V
    y::V
end

DeviceBuffers() = DeviceBuffers(JACC.array(Float64, MAXSIZE * MAXSIZE),
                                JACC.array(Float64, MAXSIZE), JACC.array(Float64, MAXSIZE))

function execute(t::Task, buf::DeviceBuffers)
    s = t.size
    if s < 100
        gemv(s, s, 1.0, t.data, t.vector, 0.0, t.result)
    else
        # the page migration of managed memory, made explicit
        copyto!(buf.A, 1, t.data, 1, s * s)
        copyto!(buf.x, 1, t.vector, 1, s)
        A = reshape(view(buf.A, 1:s*s), s, s)
        mul!(view(buf.y, 1:s), A, view(buf.x, 1:s))  # cublasDgemv, CUBLAS_OP_N
        copyto!(t.result, 1, buf.y, 1, s)  # waits for this task's stream
    end
end

# omp parallel for schedule(dynamic): nthreads workers take the next task
function run_tasks(tasks, bufs)
    next = Threads.Atomic{Int}(1)
    workers = map(bufs) do buf
        Threads.@spawn begin
            i = Threads.atomic_add!(next, 1)
            while i <= length(tasks)
                execute(tasks[i], buf)
                i = Threads.atomic_add!(next, 1)
            end
        end
    end
    foreach(wait, workers)
end

function check(tasks)
    ok = true
    for tl in tasks
        if tl.size >= 100
            ref_result = ref_gemv(tl.size, tl.size, tl.data, tl.vector)
            for j in 1:tl.size
                if abs(tl.result[j] - ref_result[j]) > 1e-3
                    ok = false
                    break
                end
            end
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of host threads> <number of tasks> <verify>\n", PROGRAM_FILE)
        return 1
    end
    nthreads = parse(Int, args[1])
    N = parse(Int, args[2])
    verify = parse(Int, args[3])
    @info "streamUM: JACC has no managed memory; device tasks copy their data explicitly (not-expressible)"

    srand48(48)
    bufs = [DeviceBuffers() for _ in 1:nthreads]
    tasks = initialise_tasks(N)

    @printf("Executing tasks on host / device\n")

    # JIT warm-up on scratch tasks (one host, one device size) on every worker
    warm = [Task(s, ones(s * s), zeros(s), ones(s)) for s in (64, 128) for _ in 1:nthreads]
    run_tasks(warm, bufs)

    time = elapsed_ns() do
        run_tasks(tasks, bufs)
    end
    @printf("Task execution time : %f (s)\n", time * 1.0f-9)

    if verify != 0
        check(tasks)
    end
    return 0
end

exit(main(ARGS))
