# bfs: level-synchronous breadth-first search (Rodinia), verified against a CPU BFS.
# Ported from bfs-cuda. Usage: julia --project=../jacc-common main.jl <input_file>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct Node
    starting::Int32
    no_of_edges::Int32
end

@inline function bfs_kernel(tid, nodes, edges, mask, updating_mask, visited, cost)
    @inbounds if mask[tid] != 0
        mask[tid] = 0
        nd = nodes[tid]
        c = cost[tid] + Int32(1)
        for i in nd.starting:(nd.starting + nd.no_of_edges - Int32(1))
            id = edges[i + 1] + Int32(1)
            if visited[id] == 0
                cost[id] = c
                updating_mask[id] = 1
            end
        end
    end
    return nothing
end

@inline function bfs_kernel2(tid, mask, updating_mask, visited, over)
    @inbounds if updating_mask[tid] != 0
        mask[tid] = 1
        visited[tid] = 1
        over[1] = 1
        updating_mask[tid] = 0
    end
    return nothing
end

function run_bfs_cpu(n, nodes, edges, mask, updating_mask, visited, cost)
    while true
        stop = false
        for tid in 1:n
            if mask[tid] == 1
                mask[tid] = 0
                nd = nodes[tid]
                for i in nd.starting:(nd.starting + nd.no_of_edges - 1)
                    id = edges[i + 1] + 1
                    if visited[id] == 0
                        cost[id] = cost[tid] + Int32(1)
                        updating_mask[id] = 1
                    end
                end
            end
        end
        for tid in 1:n
            if updating_mask[tid] == 1
                mask[tid] = 1
                visited[tid] = 1
                stop = true
                updating_mask[tid] = 0
            end
        end
        stop || break
    end
end

function check_graph(n, nodes, edge_list_size, edges, source)
    if n <= 0
        @printf(stderr, "Invalid graph: no_of_nodes (%d) must be positive\n", n)
        return false
    end
    if edge_list_size <= 0
        @printf(stderr, "Invalid graph: edge_list_size (%d) must be positive\n", edge_list_size)
        return false
    end
    if source < 0 || source >= n
        @printf(stderr, "Invalid graph: source (%d) out of range [0, %d)\n", source, n)
        return false
    end
    total_edges = 0
    for i in 1:n
        starting, num_edges = nodes[i].starting, nodes[i].no_of_edges
        if num_edges < 0
            @printf(stderr, "Invalid graph: node %d has negative edge count (%d)\n", i - 1, num_edges)
            return false
        end
        if starting < 0 || starting > edge_list_size
            @printf(stderr, "Invalid graph: node %d starting offset (%d) out of range [0, %d]\n",
                    i - 1, starting, edge_list_size)
            return false
        end
        if Int(starting) + num_edges > edge_list_size
            @printf(stderr, "Invalid graph: node %d edge range [%d, %d) exceeds edge_list_size (%d)\n",
                    i - 1, starting, Int(starting) + num_edges, edge_list_size)
            return false
        end
        total_edges += num_edges
    end
    for i in 1:edge_list_size
        id = edges[i]
        if id < 0 || id >= n
            @printf(stderr, "Invalid graph: edge %d references node id (%d) out of range [0, %d)\n",
                    i - 1, id, n)
            return false
        end
    end
    @printf("Graph check passed (#nodes = %d, #edges in list = %d, edges referenced = %d)\n",
            n, edge_list_size, total_edges)
    return true
end

function run_bfs_gpu(n, nodes, edges, mask, updating_mask, visited, cost)
    d_nodes = JACC.array(nodes)
    d_edges = JACC.array(edges)
    d_mask = JACC.array(mask)
    d_updating_mask = JACC.array(updating_mask)
    d_visited = JACC.array(visited)
    d_cost = JACC.array(cost)
    d_over = JACC.zeros(Int8, 1)
    h_over = Int8[0]

    launch(m) = begin
        JACC.parallel_for(range = n, f = bfs_kernel,
                          args = (d_nodes, d_edges, m, d_updating_mask, d_visited, d_cost),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = n, f = bfs_kernel2,
                          args = (d_mask, d_updating_mask, d_visited, d_over),
                          sync = false, threads = 256, shmem_size = 0)
    end
    # JIT warm-up: the updating mask is all zero, so both kernels change nothing
    launch(d_updating_mask)
    JACC.synchronize()

    time = 0
    while true
        h_over[1] = 0
        copyto!(d_over, h_over)
        time += elapsed_ns(() -> launch(d_mask))
        copyto!(h_over, d_over)
        h_over[1] == 0 && break
    end
    @printf("Total kernel execution time : %f (us)\n", Float32(time) * 1.0f-3)

    copyto!(cost, d_cost)
end

# Whitespace-separated integers, as successive fscanf("%d") calls read them.
function read_ints(path)
    buf = read(path)
    out = Int32[]
    sizehint!(out, length(buf) ÷ 4)
    i, n = 1, length(buf)
    while i <= n
        c = buf[i]
        if c == UInt8('-') || UInt8('0') <= c <= UInt8('9')
            neg = c == UInt8('-')
            neg && (i += 1)
            v = Int32(0)
            while i <= n && UInt8('0') <= buf[i] <= UInt8('9')
                v = v * Int32(10) + Int32(buf[i] - UInt8('0'))
                i += 1
            end
            push!(out, neg ? -v : v)
        else
            i += 1
        end
    end
    return out
end

function main(args)
    if length(args) != 1
        println(stderr, "Usage: main.jl <input_file>")
        exit(0)
    end
    input_f = args[1]
    println("Reading File")
    if !isfile(input_f)
        println("Error Reading graph file $input_f")
        exit(1)
    end
    tok = read_ints(input_f)
    n = Int(tok[1])
    nodes = [Node(tok[2i], tok[2i + 1]) for i in 1:n]
    mask = zeros(Int8, n)
    updating_mask = zeros(Int8, n)
    visited = zeros(Int8, n)
    # tok[2n + 2] is the source in the file; the original overrides it with 0
    source = 0
    mask[source + 1] = 1
    visited[source + 1] = 1
    edge_list_size = Int(tok[2n + 3])
    edges = [tok[2n + 2 + 2i] for i in 1:max(edge_list_size, 0)]  # (id, cost) pairs; cost unused

    if !check_graph(n, nodes, edge_list_size, edges, source)
        println(stderr, "Graph check failed. Aborting.")
        exit(1)
    end

    cost = fill(Int32(-1), n)
    cost_ref = fill(Int32(-1), n)
    cost[source + 1] = 0
    cost_ref[source + 1] = 0

    @printf("run bfs (#nodes = %d) on device\n", n)
    run_bfs_gpu(n, nodes, edges, mask, updating_mask, visited, cost)

    @printf("run bfs (#nodes = %d) on host (cpu) \n", n)
    fill!(mask, 0)
    fill!(updating_mask, 0)
    fill!(visited, 0)
    mask[source + 1] = 1
    visited[source + 1] = 1
    run_bfs_cpu(n, nodes, edges, mask, updating_mask, visited, cost_ref)

    println(cost_ref == cost ? "PASS" : "FAIL")
end

main(ARGS)
