# sssp: single-source shortest path (Chai), frontier-switching between host
# and device: small frontiers run on the host, large ones in a persistent
# device kernel with block-local output queues.
# Ported from sssp-cuda (no -omp). Usage: main.jl [-i threads] [-g blocks]
#   [-t host threads] [-w warmup] [-r reps] [-f input] [-c comparison] [-l limit]
# The device kernel keeps CUDA's structure (JACC.shared block queue with
# shared atomics, global head/tail counters, atomicMax relaxations). The host
# worker threads run serially (the Makefile run uses -t 1); the costs are
# unique shortest paths, so the order does not change them.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UnsafeAtomics = parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics
const xchg = UnsafeAtomics.right  # atomicExch as the 3-argument @atomic op

const INF = Int32(-2147483647)
const WHITE = Int32(16677217)
const GRAY0 = Int32(16677219)
const GRAY1 = Int32(16677220)
const BLACK = Int32(16677221)
const W_QUEUE_SIZE = Int32(1600)
# shared Int32: l_q2[W_QUEUE_SIZE], shift, base, tail_bin
const SH_SHIFT = W_QUEUE_SIZE + Int32(1)
const SH_BASE = W_QUEUE_SIZE + Int32(2)
const SH_TAIL = W_QUEUE_SIZE + Int32(3)
const SH_N = Int(W_QUEUE_SIZE) + 3

@inline function sssp_kernel(gi, nodes, edges, cost, color, q1, q2, n_t, head, tail, overflow,
                             gray_shade, iter, WG::Int32, tmpl)
    sh = shared_inline(tmpl)
    gtid = (gi - 1) % Int32
    tid = gtid % WG
    o = Int32(1)
    @inbounds begin
        n_t_local = n_t[1]
        gray = gray_shade[1]
        if tid == 0
            sh[SH_TAIL] = 0
            sh[SH_BASE] = (JACC.@atomic :monotonic head[1] + WG).first
        end
        JACC.sync_workgroup()
        my_base = sh[SH_BASE]
        while my_base < n_t_local
            if sh[SH_TAIL] >= W_QUEUE_SIZE ÷ Int32(2)
                if tid == 0
                    sh[SH_SHIFT] = (JACC.@atomic :monotonic tail[1] + sh[SH_TAIL]).first
                end
                JACC.sync_workgroup()
                ls = tid
                tb = sh[SH_TAIL]
                while ls < tb
                    q2[sh[SH_SHIFT] + ls + o] = sh[ls + o]
                    ls += WG
                end
                JACC.sync_workgroup()
                tid == 0 && (sh[SH_TAIL] = 0)
                JACC.sync_workgroup()
            end
            JACC.sync_workgroup()
            if my_base + tid < n_t_local && overflow[1] == 0
                pid = q1[my_base + tid + o]
                JACC.@atomic :monotonic color[pid + o] xchg BLACK
                cur_cost = cost[pid + o]
                nx = nodes[2pid + o]
                ny = nodes[2pid + Int32(2)]
                i = nx
                while i < ny + nx
                    id = edges[2i + o]
                    cost_local = edges[2i + Int32(2)] + cur_cost
                    orig_cost = (JACC.@atomic :monotonic cost[id + o] max cost_local).first
                    if orig_cost < cost_local
                        old_color = (JACC.@atomic :monotonic color[id + o] max gray).first
                        if old_color != gray
                            tail_index = (JACC.@atomic :monotonic sh[SH_TAIL] + o).first
                            if tail_index >= W_QUEUE_SIZE
                                overflow[1] = 1
                            else
                                sh[tail_index + o] = id
                            end
                        end
                    end
                    i += o
                end
            end
            if tid == 0
                sh[SH_BASE] = (JACC.@atomic :monotonic head[1] + WG).first
            end
            JACC.sync_workgroup()
            my_base = sh[SH_BASE]
        end
        if tid == 0
            sh[SH_SHIFT] = (JACC.@atomic :monotonic tail[1] + sh[SH_TAIL]).first
        end
        JACC.sync_workgroup()
        ls = tid
        tb = sh[SH_TAIL]
        while ls < tb
            q2[sh[SH_SHIFT] + ls + o] = sh[ls + o]
            ls += WG
        end
        if gtid == 0
            JACC.@atomic :monotonic iter[1] += o
        end
    end
    return nothing
end

# CPU worker (run_cpu_threads with the workers run one after another).
function run_cpu_threads!(nodes, edges, cost, color, qin, qout, n_t, head, tail, gray_shade, iter, n_threads)
    for k in 0:n_threads-1
        gray = gray_shade[1]
        base = head[1]; head[1] += 1
        while base < n_t[1]
            pid = qin[base+1]
            color[pid+1] = BLACK
            cur_cost = cost[pid+1]
            for i in nodes[2pid+1]:(nodes[2pid+2] + nodes[2pid+1] - 1)
                id = edges[2i+1]
                cost_local = edges[2i+2] + cur_cost
                orig_cost = cost[id+1]
                orig_cost < cost_local && (cost[id+1] = cost_local)
                if orig_cost < cost_local
                    old_color = color[id+1]
                    old_color < gray && (color[id+1] = gray)
                    if old_color != gray
                        qout[tail[1]+1] = id
                        tail[1] += 1
                    end
                end
            end
            base = head[1]; head[1] += 1
        end
        k == 0 && (iter[1] += 1)
    end
end

# support/timer.h: per-name sums of Float32 nanoseconds
mutable struct Timer
    t0::Dict{String,UInt64}
    tot::Dict{String,Float64}
end
Timer() = Timer(Dict{String,UInt64}(), Dict{String,Float64}())
function start!(t::Timer, name)
    haskey(t.tot, name) || (t.tot[name] = 0.0)
    t.t0[name] = time_ns()
end
stop!(t::Timer, name) = (t.tot[name] += Float64(Float32(time_ns() - t.t0[name])))
print_time(t::Timer, name, rep) = @printf("%s time (ms): %f\n", name, get(t.tot, name, 0.0) * Float64(1.0f-6) / rep)

function read_ints(path)
    s = read(path, String)
    return [parse(Int32, w) for w in eachsplit(s)]
end

function verify(h_cost, n_nodes, file_name)
    isfile(file_name) || (println("Error Reading output file"); return false)
    v = read_ints(file_name)
    n_o = v[1]
    if n_nodes != n_o
        println("FAIL: Number of nodes does not match the expected value")
        return false
    end
    for i in 0:n_o-1
        j = v[2i+2]; c = v[2i+3]
        if i != j || h_cost[i+1] * Int32(-1) != c
            @printf("FAIL: Computed node %d cost (%d != %d) does not match the expected value\n", i, h_cost[i+1], c)
            return false
        end
    end
    return true
end

function main(args)
    n_gpu_threads = 256; n_gpu_blocks = 8; n_threads = 2; n_warmup = 1; n_reps = 1
    file_name = joinpath(@__DIR__, "..", "sssp-cuda", "input", "NYR_input.dat")
    comparison_file = joinpath(@__DIR__, "..", "sssp-cuda", "output", "NYR_bfs.out")
    switching_limit = 128
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-h"
            println(stderr, "Usage: main.jl [-i threads] [-g blocks] [-t host threads] [-w warmup] [-r reps] [-f input] [-c comparison] [-l limit]")
            exit(0)
        elseif length(a) == 2 && a[1] == '-' && a[2] in "dig twrfcl" && k < length(args)
            val = args[k+1]
            a == "-i" && (n_gpu_threads = parse(Int, val))
            a == "-g" && (n_gpu_blocks = parse(Int, val))
            a == "-t" && (n_threads = parse(Int, val))
            a == "-w" && (n_warmup = parse(Int, val))
            a == "-r" && (n_reps = parse(Int, val))
            a == "-f" && (file_name = val)
            a == "-c" && (comparison_file = val)
            a == "-l" && (switching_limit = parse(Int, val))
            k += 2
            continue
        end
        k += 1  # getopt leaves stray arguments in place
    end
    @assert n_gpu_threads > 0 "Invalid # of device threads!"
    @assert n_gpu_blocks > 0 "Invalid # of device blocks!"
    @assert n_threads > 0 "Invalid # of host threads!"

    if !isfile(file_name)
        @printf("Error: failed to read file %s. Exit\n", file_name)
        exit(1)
    end
    timer = Timer()
    data = read_ints(file_name)
    n_nodes = Int(data[1]); n_edges = Int(data[2])

    start!(timer, "Host/Device Allocation")
    h_nodes = zeros(Int32, 2n_nodes)
    h_edges = zeros(Int32, 2n_edges)
    h_color = zeros(Int32, n_nodes); h_cost = zeros(Int32, n_nodes)
    h_q1 = zeros(Int32, n_nodes); h_q2 = zeros(Int32, n_nodes)
    d_nodes = JACC.array(Int32, 2n_nodes); d_edges = JACC.array(Int32, 2n_edges)
    d_color = JACC.array(Int32, n_nodes); d_cost = JACC.array(Int32, n_nodes)
    d_q1 = JACC.array(Int32, n_nodes); d_q2 = JACC.array(Int32, n_nodes)
    h_head = Int32[0]; h_tail = Int32[0]; h_threads_end = Int32[0]; h_threads_run = Int32[0]
    h_num_t = Int32[0]; h_overflow = Int32[0]; h_gray_shade = Int32[0]; h_iter = Int32[0]
    d_head = JACC.array(Int32, 1); d_tail = JACC.array(Int32, 1); d_threads_end = JACC.array(Int32, 1)
    d_threads_run = JACC.array(Int32, 1); d_num_t = JACC.array(Int32, 1); d_overflow = JACC.array(Int32, 1)
    d_gray_shade = JACC.array(Int32, 1); d_iter = JACC.array(Int32, 1)
    JACC.synchronize()
    stop!(timer, "Host/Device Allocation")

    start!(timer, "Initialization")
    source = data[3]
    @printf("Number of nodes = %d\t", n_nodes)
    @printf("Number of edges = %d\t", n_edges)
    p = 4
    for i in 0:n_nodes-1
        h_nodes[2i+1] = data[p]; h_nodes[2i+2] = data[p+1]; p += 2
    end
    for i in 0:n_edges-1
        h_edges[2i+1] = data[p]; h_edges[2i+2] = -data[p+1]; p += 2
    end
    fill!(h_cost, INF); h_cost[source+1] = 0
    fill!(h_color, WHITE)
    stop!(timer, "Initialization")
    print_time(timer, "Initialization", 1)

    start!(timer, "Copy To Device")
    copyto!(d_nodes, h_nodes); copyto!(d_edges, h_edges)
    JACC.synchronize()
    stop!(timer, "Copy To Device")

    WG = Int32(n_gpu_threads)
    tmpl = SharedZeros{Int32,SH_N}()
    for rep in 0:n_reps+n_warmup-1
        timed = rep >= n_warmup
        fill!(h_cost, INF); h_cost[source+1] = 0
        fill!(h_color, WHITE)
        h_tail[1] = 0; h_head[1] = 0; h_threads_end[1] = 0; h_threads_run[1] = 0
        h_q1[1] = source; h_iter[1] = 0; h_overflow[1] = 0; h_gray_shade[1] = GRAY0

        timed && start!(timer, "Kernel")
        h_num_t[1] = 1
        for index_i in 0:h_num_t[1]-1
            pid = h_q1[index_i+1]
            h_color[pid+1] = BLACK
            cur_cost = h_cost[pid+1]
            for i in h_nodes[2pid+1]:(h_nodes[2pid+2] + h_nodes[2pid+1] - 1)
                id = h_edges[2i+1]
                h_cost[id+1] = h_edges[2i+2] + cur_cost
                h_color[id+1] = GRAY0
                h_q2[h_tail[1]+1] = id
                h_tail[1] += 1
            end
        end
        h_num_t[1] = h_tail[1]; h_tail[1] = 0
        h_threads_run[1] += 1
        h_gray_shade[1] = GRAY1
        h_iter[1] += 1
        timed && stop!(timer, "Kernel")

        CPU_EXEC = n_threads > 0
        GPU_EXEC = n_gpu_blocks > 0 && n_gpu_threads > 0
        while h_num_t[1] != 0
            if (h_num_t[1] < switching_limit || !GPU_EXEC) && CPU_EXEC
                timed && start!(timer, "Kernel on Host")
                while h_num_t[1] != 0 && (h_num_t[1] < switching_limit || !GPU_EXEC) && CPU_EXEC
                    qin, qout = h_iter[1] % 2 == 0 ? (h_q1, h_q2) : (h_q2, h_q1)
                    run_cpu_threads!(h_nodes, h_edges, h_cost, h_color, qin, qout, h_num_t, h_head, h_tail,
                                     h_gray_shade, h_iter, n_threads)
                    h_num_t[1] = h_tail[1]; h_tail[1] = 0; h_head[1] = 0
                    h_gray_shade[1] = h_iter[1] % 2 == 0 ? GRAY0 : GRAY1
                end
                timed && stop!(timer, "Kernel on Host")
            elseif (h_num_t[1] >= switching_limit || !CPU_EXEC) && GPU_EXEC
                timed && start!(timer, "Copy To Device")
                copyto!(d_cost, h_cost); copyto!(d_color, h_color)
                copyto!(d_threads_run, h_threads_run); copyto!(d_threads_end, h_threads_end)
                copyto!(d_overflow, h_overflow)
                copyto!(d_q1, h_q1); copyto!(d_q2, h_q2)
                copyto!(d_iter, h_iter)
                JACC.synchronize()
                timed && stop!(timer, "Copy To Device")
                while h_num_t[1] != 0 && (h_num_t[1] >= switching_limit || !CPU_EXEC) && GPU_EXEC
                    d_qin, d_qout = h_iter[1] % 2 == 0 ? (d_q1, d_q2) : (d_q2, d_q1)
                    timed && start!(timer, "Copy To Device")
                    copyto!(d_num_t, h_num_t); copyto!(d_tail, h_tail)
                    copyto!(d_head, h_head); copyto!(d_gray_shade, h_gray_shade)
                    JACC.synchronize()
                    timed && stop!(timer, "Copy To Device")
                    @assert n_gpu_threads <= 256 "The thread block size is greater than the maximum thread block size that can be used on this device"
                    timed && start!(timer, "Kernel on Device")
                    JACC.parallel_for(range = n_gpu_blocks * n_gpu_threads, f = sssp_kernel,
                                      args = (d_nodes, d_edges, d_cost, d_color, d_qin, d_qout, d_num_t,
                                              d_head, d_tail, d_overflow, d_gray_shade, d_iter, WG, tmpl),
                                      sync = false, threads = n_gpu_threads, shmem_size = 4 * SH_N)
                    JACC.synchronize()
                    timed && stop!(timer, "Kernel on Device")
                    timed && start!(timer, "Copy Back and Merge")
                    copyto!(h_tail, d_tail); copyto!(h_iter, d_iter)
                    JACC.synchronize()
                    timed && stop!(timer, "Copy Back and Merge")
                    h_num_t[1] = h_tail[1]; h_tail[1] = 0; h_head[1] = 0
                    h_gray_shade[1] = h_iter[1] % 2 == 0 ? GRAY0 : GRAY1
                end
                timed && start!(timer, "Copy Back and Merge")
                copyto!(h_cost, d_cost); copyto!(h_color, d_color)
                copyto!(h_threads_run, d_threads_run); copyto!(h_threads_end, d_threads_end)
                copyto!(h_overflow, d_overflow)
                copyto!(h_q1, d_q1); copyto!(h_q2, d_q2)
                JACC.synchronize()
                timed && stop!(timer, "Copy Back and Merge")
            end
        end
    end
    print_time(timer, "Host/Device Allocation", 1)
    print_time(timer, "Copy To Device", n_reps)
    print_time(timer, "Kernel on Host", n_reps)
    print_time(timer, "Kernel on Device", n_reps)
    print_time(timer, "Copy Back and Merge", n_reps)

    ok = verify(h_cost, n_nodes, comparison_file)

    start!(timer, "Host/Device Deallocation")
    stop!(timer, "Host/Device Deallocation")
    print_time(timer, "Host/Device Deallocation", 1)
    println(ok ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
