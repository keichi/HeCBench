# cc (ECL-CC v1.1): connected components of a graph in binary CSR format.
# Ported from cc-cuda. Usage: julia --project=../jacc-common main.jl <input_file_name> <repeat>
#
# Hooking uses compare-and-swap and is order-independent (each component ends
# at its smallest vertex ID), so the original's dynamic scheduling is replaced:
# compute2 (a warp per medium-degree vertex, tickets from posL broadcast by
# __shfl_sync) and compute3 (a block per high-degree vertex, tickets from posH
# broadcast through __shared__) walk their worklist part with a static
# grid stride, 32 or 256 lanes per vertex. The __device__ counters topL, posL,
# topH, posH live in a 4-element device array; posL/posH are set but unused.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ThreadsPerBlock = 256
const warpsize = 32
# shortcut: device attributes are not queryable in JACC; RTX 3060 values, override by env.
const SMs = parse(Int, get(ENV, "SM_COUNT", "28"))
const mTSM = parse(Int, get(ENV, "MAX_THREADS_PER_SM", "1536"))
const blocks = SMs * mTSM ÷ ThreadsPerBlock
const TOPL, POSL, TOPH, POSH = 1, 2, 3, 4

# relaxed atomic load/store to avoid data races on nstat[]
@inline vload(a, i) = @inbounds JACC.@atomic :monotonic a[i]
@inline vstore!(a, i, v) = (@inbounds JACC.@atomic :monotonic a[i] = v; nothing)

struct CompareSwap
    cmp::Int32
end
@inline (c::CompareSwap)(old::Int32, new::Int32) = old == c.cmp ? new : old
@inline atomic_cas!(a, i, cmp::Int32, new::Int32) =
    (@inbounds JACC.@atomic :monotonic a[i] CompareSwap(cmp) new).first

# initialize with first smaller neighbor ID (one work item per node)
@inline function init(it, nodes::Int32, nidx, nlist, nstat, ctr)
    v = (it - 1) % Int32
    @inbounds begin
        beg = nidx[v + 1]
        end_ = nidx[v + 2]
        m = v
        i = beg
        while (m == v) && (i < end_)
            m = min(m, nlist[i + 1])
            i += Int32(1)
        end
        nstat[v + 1] = m
        if v == 0
            ctr[TOPL] = Int32(0); ctr[POSL] = Int32(0)
            ctr[TOPH] = nodes - Int32(1); ctr[POSH] = nodes - Int32(1)
        end
    end
    return nothing
end

# intermediate pointer jumping (0-based ids)
@inline function representative(idx::Int32, nstat)
    curr = vload(nstat, idx + 1)
    if curr != idx
        prev = idx
        while curr > (next = vload(nstat, curr + 1))
            vstore!(nstat, prev + 1, next)
            prev = curr
            curr = next
        end
    end
    return curr
end

@inline function hook(vstat::Int32, ostat::Int32, nstat)
    repeat = true
    while repeat
        repeat = false
        if vstat != ostat
            if vstat < ostat
                if (ret = atomic_cas!(nstat, ostat + 1, ostat, vstat)) != ostat
                    ostat = ret
                    repeat = true
                end
            else
                if (ret = atomic_cas!(nstat, vstat + 1, vstat, ostat)) != vstat
                    vstat = ret
                    repeat = true
                end
            end
        end
    end
    return vstat
end

# process low-degree vertices at thread granularity and fill worklists
@inline function compute1(it, nidx, nlist, nstat, wl, ctr)
    v = (it - 1) % Int32
    vstat = vload(nstat, v + 1)
    @inbounds if v != vstat
        beg = nidx[v + 1]
        end_ = nidx[v + 2]
        deg = end_ - beg
        if deg > 16
            if deg <= 352
                idx = (JACC.@atomic :monotonic ctr[TOPL] += Int32(1)) - Int32(1)
            else
                idx = (JACC.@atomic :monotonic ctr[TOPH] -= Int32(1)) + Int32(1)
            end
            wl[idx + 1] = v
        else
            vstat = representative(v, nstat)
            for i in beg:end_-Int32(1)
                nli = nlist[i + 1]
                if v > nli
                    vstat = hook(vstat, representative(nli, nstat), nstat)
                end
            end
        end
    end
    return nothing
end

# medium-degree (compute2, lanes = 32: wl[0, topL)) and high-degree vertices
# (compute3, lanes = 256: wl(topH, nodes-1], taken from the end as posH counts down)
@inline function compute23(it, nodes::Int32, nidx, nlist, nstat, wl, ctr, lanes::Int32, high::Bool)
    t = (it - 1) % Int32
    lane = t % lanes
    group = t ÷ lanes
    ngroups = Int32(blocks * ThreadsPerBlock) ÷ lanes
    @inbounds count = high ? nodes - Int32(1) - ctr[TOPH] : ctr[TOPL]
    k = group
    @inbounds while k < count
        v = wl[(high ? nodes - Int32(1) - k : k) + 1]
        vstat = representative(v, nstat)
        i = nidx[v + 1] + lane
        end_ = nidx[v + 2]
        while i < end_
            nli = nlist[i + 1]
            if v > nli
                vstat = hook(vstat, representative(nli, nstat), nstat)
            end
            i += lanes
        end
        k += ngroups
    end
    return nothing
end

# link all vertices to sink
@inline function flatten(it, nstat)
    v = (it - 1) % Int32
    vstat = vload(nstat, v + 1)
    old = vstat
    while vstat > (next = vload(nstat, vstat + 1))
        vstat = next
    end
    if old != vstat
        vstore!(nstat, v + 1, vstat)
    end
    return nothing
end

function computeCC(repeat, nodes, edges, nidx, nlist, nstat)
    @printf("Number of multiprocessor = %d\n", SMs)
    @printf("Max threads per multiprocessor = %d\n", mTSM)
    @printf("Number of thread blocks in a grid = %d\n", blocks)

    nidx_d = JACC.array(nidx)
    nlist_d = JACC.array(nlist)
    nstat_d = JACC.array(Int32, Int(nodes))
    wl_d = JACC.array(Int32, Int(nodes))
    ctr_d = JACC.zeros(Int32, 4)
    nt = blocks * ThreadsPerBlock
    run() = begin
        JACC.parallel_for(range = Int(nodes), f = init, args = (nodes, nidx_d, nlist_d, nstat_d, ctr_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = Int(nodes), f = compute1, args = (nidx_d, nlist_d, nstat_d, wl_d, ctr_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = nt, f = compute23,
                          args = (nodes, nidx_d, nlist_d, nstat_d, wl_d, ctr_d, Int32(warpsize), false),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = nt, f = compute23,
                          args = (nodes, nidx_d, nlist_d, nstat_d, wl_d, ctr_d, Int32(ThreadsPerBlock), true),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = Int(nodes), f = flatten, args = (nstat_d,),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
    end
    run()  # JIT warm-up; init resets all state
    t = elapsed_ns() do
        for n in 1:repeat
            run()
        end
    end
    runtime = Float32(t * 1e-9 / repeat)
    @printf("Average kernel execution time: %.4f s\n", runtime)
    @printf("throughput: %.3f Mnodes/s\n", nodes * 0.000001 / runtime)
    @printf("throughput: %.3f Medges/s\n", edges * 0.000001 / runtime)
    copyto!(nstat, nstat_d)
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


# the original's recursive verify with an explicit stack (the recursion depth
# needs `ulimit -s unlimited` in C); pushes neighbours in reverse to visit
# them in the original's order
function verify(v, id, nidx, nlist, nstat, ok)
    stack = Int32[v]
    while !isempty(stack)
        u = pop!(stack)
        if nstat[u+1] >= 0
            if nstat[u+1] != id
                print(stderr, "ERROR: found incorrect ID value\n\n")
                ok[] = false
                continue
            end
            nstat[u+1] = -1
            for i in nidx[u+2]-1:-1:nidx[u+1]
                push!(stack, nlist[i+1])
            end
        end
    end
end

function main(args)
    @printf("ECL-CC v1.1 (%s)\n", @__FILE__)
    @printf("Copyright 2017-2020 Texas State University\n")
    if length(args) != 2
        @printf(stderr, "USAGE: %s <input_file_name> <repeat>\n\n", PROGRAM_FILE)
        exit(-1)
    end
    nodes, edges, nindex, nlist = readECLgraph(args[1])
    verifyUndirectedECLgraph(nodes, nindex, nlist)
    repeat = parse(Int, args[2])
    nodestatus = Vector{Int32}(undef, nodes)

    @printf("input graph: %d nodes and %d edges (%s)\n", nodes, edges, args[1])
    @printf("average degree: %.2f edges per node\n", 1.0 * edges / nodes)
    mindeg = nodes
    maxdeg = Int32(0)
    for v in 1:nodes
        deg = nindex[v+1] - nindex[v]
        mindeg = min(mindeg, deg)
        maxdeg = max(maxdeg, deg)
    end
    @printf("minimum degree: %d edges\n", mindeg)
    @printf("maximum degree: %d edges\n", maxdeg)

    computeCC(repeat, nodes, edges, nindex, nlist, nodestatus)

    s1 = Set{Int32}(nodestatus)
    @printf("number of connected components: %d\n", length(s1))

    ok = Ref(true)
    for v in 0:nodes-1
        for i in nindex[v+1]:nindex[v+2]-1
            if nodestatus[nlist[i+1]+1] != nodestatus[v+1]
                print(stderr, "ERROR: found adjacent nodes in different components\n\n")
                ok[] = false
                break
            end
        end
    end
    for v in 1:nodes
        if nodestatus[v] < 0
            print(stderr, "ERROR: found negative component number\n\n")
            ok[] = false
            break
        end
    end
    s2 = Set{Int32}()
    count = 0
    for v in 0:nodes-1
        if nodestatus[v+1] >= 0
            count += 1
            push!(s2, nodestatus[v+1])
            verify(v, nodestatus[v+1], nindex, nlist, nodestatus, ok)
        end
    end
    if length(s1) != length(s2)
        print(stderr, "ERROR: number of components do not match\n\n")
        ok[] = false
    end
    if length(s1) != count
        print(stderr, "ERROR: component IDs are not unique\n\n")
        ok[] = false
    end
    @printf("%s\n", ok[] ? "PASS" : "FAIL")
end

main(ARGS)
