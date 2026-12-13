# gc (ECL-GC v1.2): graph coloring with shortcutting on a binary CSR graph.
# Ported from gc-cuda (gc-omp runs runLarge/runSmall in one team and returns
# wlsize to the host). Usage: julia --project=../jacc-common main.jl <input_file_name> <repeat>
#
# runLarge and runSmall keep the original's persistent grid-stride items
# (blocks x 512, all resident) that rescan their nodes until all are colored;
# volatile color/posscol words are read and written with relaxed atomics.
# The warp-cooperative paths (a warp walking one high-degree node's
# neighbours with ballots, shuffles and __all_sync) become one work item
# walking the list serially: the compacted nlist2 keeps the neighbour order,
# and the warp's AND/all reductions do not depend on the order.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ThreadsPerBlock = 512
const WS = Int32(32)
const MSB = typemin(Int32)  # 1 << 31; `MSB >> r` is an arithmetic shift as in C
const MSBU = 0x80000000     # (unsigned int)MSB
const Mask = Int32((1 << 16) - 1)
# shortcut: device attributes are not queryable in JACC; RTX 3060 values, override by env.
const SMs = parse(Int, get(ENV, "SM_COUNT", "28"))
const mTpSM = parse(Int, get(ENV, "MAX_THREADS_PER_SM", "1536"))
const blocks = SMs * mTpSM ÷ ThreadsPerBlock

@inline vload(a, i) = JACC.@atomic :monotonic a[i]
@inline vstore!(a, i, v) = (JACC.@atomic :monotonic a[i] = v; nothing)
@inline ushr(i::Int32) = reinterpret(Int32, MSBU >> i)  # (unsigned int)MSB >> i, 0 for i >= 32 as PTX
@inline clz(x::Int32) = leading_zeros(x) % Int32
@inline popc(x::Int32) = count_ones(x) % Int32

@inline function hash32(val::UInt32)
    val = ((val >> 16) ⊻ val) * 0x45d9f3b % UInt32
    val = ((val >> 16) ⊻ val) * 0x45d9f3b % UInt32
    return (val >> 16) ⊻ val
end

@inline prio(degv, degn, v, nei) =
    (degv < degn) || ((degv == degn) && (hash32(v % UInt32) < hash32(nei % UInt32))) ||
    ((degv == degn) && (hash32(v % UInt32) == hash32(nei % UInt32)) && (v < nei))

@inline function init(it, nodes::Int32, edges::Int32, nidx, nlist, nlist2, posscol, posscol2, color, wl, wlsize)
    v = (it - 1) % Int32
    @inbounds if v < nodes
        beg = nidx[v + 1]
        end_ = nidx[v + 2]
        degv = end_ - beg
        cond = degv >= WS
        pos = beg
        active = Int32(0)
        if cond
            k = (JACC.@atomic :monotonic wlsize[1] += Int32(1)) - Int32(1)
            wl[k + 1] = v
            for i in beg:end_-Int32(1)
                nei = nlist[i + 1]
                if prio(degv, nidx[nei + 2] - nidx[nei + 1], v, nei)
                    nlist2[pos + 1] = nei
                    pos += Int32(1)
                end
            end
        else
            for i in beg:end_-Int32(1)
                nei = nlist[i + 1]
                if prio(degv, nidx[nei + 2] - nidx[nei + 1], v, nei)
                    active |= ushr(i - beg)
                    pos += Int32(1)
                end
            end
        end
        range = pos - beg
        color[v + 1] = (cond || (range == 0)) ? (range << 16) : active
        posscol[v + 1] = (range >= WS) ? Int32(-1) : (MSB >> range)
    end
    @inbounds if v < edges ÷ WS + Int32(1)
        posscol2[v + 1] = Int32(-1)
    end
    return nothing
end

@inline function runLarge(it, nidx, nlist, posscol, posscol2, color, wl, wlsize)
    @inbounds stop = wlsize[1]
    stop == 0 && return nothing
    thread = (it - 1) % Int32
    threads = Int32(blocks * ThreadsPerBlock)
    again = true
    while again
        again = false
        w = thread
        while w < stop
            @inbounds v = wl[w + 1]
            data = vload(color, v + 1)
            range = data >> 16
            if range > 0
                @inbounds beg = nidx[v + 1]
                @inbounds pcol = posscol[v + 1]
                mincol = data & Mask
                maxcol = mincol + range
                end_ = beg + maxcol
                offs = beg ÷ WS
                shortcut = true
                done = true
                for i in beg:end_-Int32(1)
                    @inbounds nei = nlist[i + 1]
                    neidata = vload(color, nei + 1)
                    neirange = neidata >> 16
                    if neirange == 0
                        neicol = neidata
                        if neicol < WS
                            pcol &= ~ushr(neicol)
                        else
                            k = offs + neicol ÷ WS + Int32(1)
                            if (mincol <= neicol) && (neicol < maxcol) && ((@inbounds posscol2[k]) << (neicol % WS)) < 0
                                @inbounds JACC.@atomic :monotonic posscol2[k] & ~ushr(neicol % WS)
                            end
                        end
                    else
                        done = false
                        neimincol = neidata & Mask
                        neimaxcol = neimincol + neirange
                        if (neimincol <= mincol) && (neimaxcol >= mincol)
                            shortcut = false
                        end
                    end
                end
                val = pcol
                mc = Int32(0)
                if pcol == 0
                    mc = max(Int32(1), mincol ÷ WS)
                    while (val = (@inbounds posscol2[offs + mc + 1])) == 0
                        mc += Int32(1)
                    end
                end
                newmincol = mc * WS + clz(val)
                if mincol != newmincol
                    shortcut = false
                end
                if shortcut || done
                    pcol = (newmincol < WS) ? ushr(newmincol) : Int32(0)
                else
                    newmincol = ((maxcol - newmincol) << 16) | newmincol
                    again = true
                end
                @inbounds posscol[v + 1] = pcol
                vstore!(color, v + 1, newmincol)
            end
            w += threads
        end
    end
    return nothing
end

@inline function runSmall(it, nodes::Int32, nidx, nlist, posscol, color)
    thread = (it - 1) % Int32
    threads = Int32(blocks * ThreadsPerBlock)
    again = true
    while again
        again = false
        v = thread
        while v < nodes
            pcol = vload(posscol, v + 1)
            if popc(pcol) > 1
                @inbounds beg = nidx[v + 1]
                @inbounds active = color[v + 1]
                allnei = Int32(0)
                keep = active
                while true
                    old = active
                    active &= active - Int32(1)
                    curr = old ⊻ active
                    i = beg + clz(curr)
                    @inbounds nei = nlist[i + 1]
                    neipcol = vload(posscol, nei + 1)
                    allnei |= neipcol
                    if (pcol & neipcol) == 0
                        pcol &= pcol - Int32(1)
                        keep ⊻= curr
                    elseif popc(neipcol) == 1
                        pcol ⊻= neipcol
                        keep ⊻= curr
                    end
                    active != 0 || break
                end
                if keep != 0
                    best = ushr(clz(pcol))
                    if (best & ~allnei) != 0
                        pcol = best
                        keep = Int32(0)
                    end
                end
                again |= keep != 0
                if keep == 0
                    keep = clz(pcol)
                end
                @inbounds color[v + 1] = keep
                vstore!(posscol, v + 1, pcol)
            end
            v += threads
        end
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


function main(args)
    @printf("ECL-GC v1.2 (%s)\n", @__FILE__)
    @printf("Copyright 2020 Texas State University\n\n")
    if length(args) != 2
        @printf("USAGE: %s <input_file_name> <repeat>\n\n", PROGRAM_FILE)
        exit(-1)
    end
    nodes, edges, nindex, nlist = readECLgraph(args[1])
    verifyUndirectedECLgraph(nodes, nindex, nlist)
    @printf("input: %s\n", args[1])
    @printf("nodes: %d\n", nodes)
    @printf("edges: %d\n", edges)
    @printf("avg degree: %.2f\n", 1.0 * edges / nodes)
    repeat = parse(Int, args[2])

    nidx_d = JACC.array(nindex)
    nlist_d = JACC.array(nlist)
    nlist2_d = JACC.array(Int32, Int(edges))
    posscol_d = JACC.array(Int32, Int(nodes))
    posscol2_d = JACC.array(Int32, Int(edges ÷ WS + 1))
    color_d = JACC.array(Int32, Int(nodes))
    wl_d = JACC.array(Int32, Int(nodes))
    wlsize_d = JACC.array(Int32, 1)

    @printf("Total number of compute units: %d\n", SMs)
    @printf("Maximum resident threads per compute unit: %d\n", mTpSM)
    @printf("Work-group size: %d\n", ThreadsPerBlock)
    @printf("Total number of work-groups: %d\n", blocks)

    nt = blocks * ThreadsPerBlock
    ninit = max(Int(nodes), Int(edges ÷ WS + 1))
    run() = begin
        fill!(wlsize_d, Int32(0))
        JACC.parallel_for(range = ninit, f = init,
                          args = (nodes, edges, nidx_d, nlist_d, nlist2_d, posscol_d, posscol2_d, color_d, wl_d, wlsize_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = nt, f = runLarge,
                          args = (nidx_d, nlist2_d, posscol_d, posscol2_d, color_d, wl_d, wlsize_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
        JACC.parallel_for(range = nt, f = runSmall, args = (nodes, nidx_d, nlist_d, posscol_d, color_d),
                          threads = ThreadsPerBlock, shmem_size = 0, sync = false)
    end
    run()  # JIT warm-up; init resets all state
    t = elapsed_ns() do
        for n in 1:repeat
            run()
        end
    end
    runtime = Float32(t * 1e-9 / repeat)
    @printf("average runtime (%d runs):    %.6f s\n", repeat, runtime)
    @printf("throughput: %.6f Mnodes/s\n", nodes * 0.000001 / runtime)
    @printf("throughput: %.6f Medges/s\n", edges * 0.000001 / runtime)

    color = Array(color_d)

    ok = true
    for v in 0:nodes-1
        if color[v+1] < 0
            @printf("ERROR: found unprocessed node in graph (node %d with deg %d)\n\n", v, nindex[v+2] - nindex[v+1])
            ok = false
            break
        end
        for i in nindex[v+1]:nindex[v+2]-1
            if color[nlist[i+1]+1] == color[v+1]
                @printf("ERROR: found adjacent nodes with same color %d (%d %d)\n\n", color[v+1], v, nlist[i+1])
                ok = false
                break
            end
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")

    if ok
        vals = 16
        c = zeros(Int32, vals)
        cols = Int32(-1)
        for v in 1:nodes
            cols = max(cols, color[v])
            color[v] < vals && (c[color[v]+1] += Int32(1))
        end
        cols += Int32(1)
        @printf("Number of distinct colors used: %d\n", cols)
        s = Int32(0)
        for i in 0:min(vals, cols)-1
            s += c[i+1]
            @printf("color %2d: %10d (%5.1f%%)\n", i, c[i+1], 100.0 * s / nodes)
        end
    end
end

main(ARGS)
