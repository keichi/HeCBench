# mis (ECL-MIS v1.3): maximal independent set of a graph in binary CSR format.
# Ported from mis-cuda. Usage: julia --project=../jacc-common main.jl <input_file_name> <repeat>
#
# findmins keeps the original's persistent grid-stride items (24 blocks of 256,
# all resident) that rescan their nodes until all are decided; the volatile
# status bytes are read and written with relaxed atomics so that the loads are
# not hoisted out of the loop.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ThreadsPerBlock = 256
const blocks = 24
const in_ = 0xfe
const out_ = 0x00

@inline vload(a, i) = JACC.@atomic :monotonic a[i]
@inline vstore!(a, i, v) = (JACC.@atomic :monotonic a[i] = v; nothing)

@inline function findmins(it, nodes::Int32, nidx, nlist, nstat)
    from = (it - 1) % Int32
    incr = Int32(blocks * ThreadsPerBlock)
    missing = Int32(1)
    while missing != 0
        missing = Int32(0)
        v = from
        while v < nodes
            nv = vload(nstat, v + 1)
            if nv & 0x01 != 0
                @inbounds i = nidx[v + 1]
                @inbounds e = nidx[v + 2]
                while i < e
                    @inbounds u = nlist[i + 1]
                    su = vload(nstat, u + 1)
                    ((nv > su) || ((nv == su) && (v > u))) || break
                    i += Int32(1)
                end
                if i < e
                    missing = Int32(1)
                else
                    for j in nidx[v + 1]:e-Int32(1)
                        @inbounds vstore!(nstat, nlist[j + 1] + 1, out_)
                    end
                    vstore!(nstat, v + 1, in_)
                end
            end
            v += incr
        end
    end
    return nothing
end

@inline function hash32(val::UInt32)
    val = ((val >> 16) ⊻ val) * 0x45d9f3b % UInt32
    val = ((val >> 16) ⊻ val) * 0x45d9f3b % UInt32
    return (val >> 16) ⊻ val
end

@inline function init(it, nodes::Int32, edges::Int32, nidx, nstat)
    i = (it - 1) % Int32
    avg = Float32(edges) / Float32(nodes)
    scaledavg = Float32((Int32(in_) ÷ Int32(2)) - Int32(1)) * avg
    begin  # one item per node (the original's grid-stride loop)
        val = in_
        @inbounds degree = nidx[i + 2] - nidx[i + 1]
        if degree > 0
            # nvcc contracts degree - hash * c into an FMA
            x = muladd(-Float32(hash32(i % UInt32)), 0.00000000023283064365386962890625f0, Float32(degree))
            res = unsafe_trunc(Int32, scaledavg / (avg + x))
            val = ((res + res) | Int32(1)) % UInt8
        end
        @inbounds nstat[i + 1] = val
    end
    return nothing
end

function readECLgraph(fname)
    fail(msg) = (print(stderr, msg); exit(-1))
    isfile(fname) || fail("ERROR: could not open file $fname\n\n")
    bytes = read(fname)
    nw = length(bytes) ÷ 4
    words = reinterpret(Int32, view(bytes, 1:4*nw))
    (nw < 1 || words[1] < 1) && fail("ERROR: failed to read valid nodes\n\n")
    nodes = words[1]
    (nw < 2 || words[2] < 0) && fail("ERROR: failed to read valid edges\n\n")
    edges = words[2]
    p = 3
    nw - p + 1 < nodes + 1 && fail("ERROR: failed to read neighbor index list\n\n")
    nindex = Vector{Int32}(words[p:p+nodes]); p += nodes + 1
    nindex[1] != 0 && fail("ERROR: neighbor index list always starts at value 0\n")
    nindex[nodes+1] != edges && fail("ERROR: final value in the neighbor index list equals the total number of edges\n")
    for v in 1:nodes
        nindex[v] > nindex[v+1] && fail("ERROR: neighbor index list must contain non-decreasing values\n")
    end
    nw - p + 1 < edges && fail("ERROR: failed to read neighbor list\n\n")
    nlist = Vector{Int32}(words[p:p+edges-1]); p += edges
    for x in nlist
        (x < 0 || x >= nodes) && fail("ERROR: value in neighbor list must be a valide node index\n")
    end
    rest = nw - p + 1
    (rest != 0 && rest < edges) && fail("ERROR: failed to read edge weights\n\n")
    return nodes, edges, nindex, nlist
end

function verifyUndirectedECLgraph(nodes, nindex, nlist)
    fail(msg) = (print(stderr, msg); exit(-1))
    for v in 0:nodes-1, i in nindex[v+1]:nindex[v+2]-1
        nlist[i+1] == v && fail("ERROR: neighbor list must not contain self loops\n")
        (i > nindex[v+1] && nlist[i] >= nlist[i+1]) &&
            fail("ERROR: neighbor list of each node must be sorted in increasing order\n")
    end
    for v in 0:nodes-1, i in nindex[v+1]:nindex[v+2]-1
        u = nlist[i+1]
        lo = nindex[u+1]; hi = nindex[u+2] - 1
        found = false
        while lo <= hi
            mid = lo + (hi - lo) ÷ 2
            if nlist[mid+1] == v
                found = true
                break
            end
            if nlist[mid+1] < v
                lo = mid + 1
            else
                hi = mid - 1
            end
        end
        found || fail("ERROR: graph must be undirected, edge $v -> $u is not matched by $u -> $v\n")
    end
end

function computeMIS(repeat, nodes, edges, nidx, nlist, nstat)
    nidx_d = JACC.array(nidx)
    nlist_d = JACC.array(nlist)
    nstat_d = JACC.array(UInt8, Int(nodes))
    nt = blocks * ThreadsPerBlock
    run() = begin
        JACC.parallel_for(range = Int(nodes), f = init, args = (nodes, edges, nidx_d, nstat_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = nt, f = findmins, args = (nodes, nidx_d, nlist_d, nstat_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
    end
    run()  # JIT warm-up; init resets the status
    t = elapsed_ns() do
        for n in 1:repeat
            run()
        end
    end
    runtime = Float32(t * 1e-9) / repeat
    @printf("compute time: %.6f s\n", runtime)
    @printf("throughput: %.6f Mnodes/s\n", nodes * 0.000001 / runtime)
    @printf("throughput: %.6f Medges/s\n", edges * 0.000001 / runtime)
    copyto!(nstat, nstat_d)
end

function main(args)
    @printf("ECL-MIS v1.3 (%s)\n", @__FILE__)
    @printf("Copyright 2017-2020 Texas State University\n")
    if length(args) != 2
        @printf(stderr, "USAGE: %s <input_file_name> <repeat>\n\n", PROGRAM_FILE)
        exit(-1)
    end
    nodes, edges, nindex, nlist = readECLgraph(args[1])
    verifyUndirectedECLgraph(nodes, nindex, nlist)
    @printf("configuration: %d nodes and %d edges (%s)\n", nodes, edges, args[1])
    @printf("average degree: %.2f edges per node\n", 1.0 * edges / nodes)

    nstatus = Vector{UInt8}(undef, nodes)
    repeat = parse(Int, args[2])
    computeMIS(repeat, nodes, edges, nindex, nlist, nstatus)

    # result verification code (errors on stderr, exit status 0, as the original)
    for v in 0:nodes-1
        if nstatus[v+1] != in_ && nstatus[v+1] != out_
            print(stderr, "ERROR: found unprocessed node in graph\n\n")
            break
        end
        if nstatus[v+1] == in_
            for i in nindex[v+1]:nindex[v+2]-1
                if nstatus[nlist[i+1]+1] == in_
                    print(stderr, "ERROR: found adjacent nodes in MIS\n\n")
                    break
                end
            end
        else
            flag = 0
            for i in nindex[v+1]:nindex[v+2]-1
                nstatus[nlist[i+1]+1] == in_ && (flag = 1)
            end
            if flag == 0
                print(stderr, "ERROR: set is not maximal\n\n")
                break
            end
        end
    end
end

main(ARGS)
