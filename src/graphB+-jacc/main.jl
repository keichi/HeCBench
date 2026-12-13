# graphB+: balancing of signed social network graphs (Texas State University).
# Ported from graphB+-cuda. Usage: julia main.jl input_file iteration_count output_file
#
# The CUDA kernels that give one warp per node with independent lanes become
# one work item per (node, lane). treelabel's warp cooperation (shuffle scan,
# ballot partition) keeps a 32-item block per node, with ballots and the
# scan through shared memory.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const INT_MAX = typemax(Int32)

# ---------------------------------------------------------------- host input

Base.@propagate_inbounds function representative(idx::Int32, label)
    curr = label[idx + 1]
    if curr != idx
        prev = idx
        next = label[curr + 1]
        while curr > next
            label[prev + 1] = next
            prev = curr
            curr = next
            next = label[curr + 1]
        end
    end
    return curr
end

struct Graph
    nodes::Int32
    edges::Int32
    nindex::Vector{Int32}
    nlist::Vector{Int32}
    eweight::Vector{Int32}
    origID::Vector{Int32}
end

function read_graph(name)
    isfile(name) || (@printf("ERROR: could not open input file %s\n", name); exit(-1))
    lines = readlines(name)
    selfedges = wrongweights = duplicates = inconsistent = 0
    line = 1
    cnt = Int32(0)
    map = Dict{Int32,Int32}()
    set2 = Set{Tuple{Int32,Int32}}()
    set3 = Set{Tuple{Int32,Int32,Int32}}()
    for l in @view lines[2:end]
        f = split(l, ',')
        length(f) == 3 || break
        src, dst, wei = parse(Int32, f[1]), parse(Int32, f[2]), parse(Int32, f[3])
        if src == dst
            selfedges += 1
        elseif wei < -1 || wei > 1
            wrongweights += 1
        elseif (min(src, dst), max(src, dst)) in set2
            if (min(src, dst), max(src, dst), wei) in set3
                duplicates += 1
            else
                inconsistent += 1
            end
        else
            push!(set2, (min(src, dst), max(src, dst)))
            push!(set3, (min(src, dst), max(src, dst), wei))
            haskey(map, src) || (map[src] = cnt; cnt += Int32(1))
            haskey(map, dst) || (map[dst] = cnt; cnt += Int32(1))
        end
        line += 1
    end
    @printf("  read %d lines\n", line)
    selfedges > 0 && @printf("  skipped %d self-edges\n", selfedges)
    wrongweights > 0 && @printf("  skipped %d edges with out-of-range weights\n", wrongweights)
    duplicates > 0 && @printf("  skipped %d duplicate edges\n", duplicates)
    inconsistent > 0 && @printf("  skipped %d inconsistent edges\n", inconsistent)
    length(map) != cnt && @printf("ERROR: wrong node count\n")
    @printf("  number of unique nodes: %d\n", length(map))
    @printf("  number of unique edges: %d\n", length(set3))

    sorted3 = sort!(collect(set3))  # std::set iteration order
    label = collect(Int32(0):cnt - Int32(1))
    for (s, d, _) in sorted3
        vstat = representative(map[s], label)
        ostat = representative(map[d], label)
        if vstat != ostat
            if vstat < ostat
                label[ostat + 1] = vstat
            else
                label[vstat + 1] = ostat
            end
        end
    end
    for v in 1:cnt
        vstat = label[v]
        while vstat > label[vstat + 1]
            vstat = label[vstat + 1]
        end
        label[v] = vstat
    end
    size = zeros(Int32, cnt)
    for v in 1:cnt
        size[label[v] + 1] += 1
    end
    hi = 0
    for v in 1:cnt - 1
        size[hi + 1] < size[v + 1] && (hi = v)
    end

    origID = zeros(Int32, cnt)
    nodes = Int32(0)
    edges = Int32(0)
    newmap = Dict{Int32,Int32}()
    node = [Set{Tuple{Int32,Int32}}() for _ in 1:cnt]
    for (s, d, w) in sorted3
        if label[map[s] + 1] == hi
            haskey(newmap, s) || (origID[nodes + 1] = s; newmap[s] = nodes; nodes += Int32(1))
            haskey(newmap, d) || (origID[nodes + 1] = d; newmap[d] = nodes; nodes += Int32(1))
            push!(node[newmap[s] + 1], (newmap[d], w))
            push!(node[newmap[d] + 1], (newmap[s], w))
            edges += Int32(2)
        end
    end
    nodes > cnt && @printf("ERROR: too many nodes\n")
    edges > length(set3) * 2 && @printf("ERROR: too many edges\n")

    nindex = zeros(Int32, nodes + 1)
    nlist = zeros(Int32, edges)
    eweight = zeros(Int32, edges)
    acc = Int32(0)
    for v in 1:nodes
        nindex[v] = acc
        for (d, w) in sort!(collect(node[v]))
            nlist[acc + 1] = d
            eweight[acc + 1] = w
            acc += Int32(1)
        end
    end
    nindex[nodes + 1] = acc
    acc != edges && @printf("ERROR: wrong edge count in final graph\n")
    return Graph(nodes, edges, nindex, nlist, eweight, origID[1:nodes])
end

# libstdc++ std::partial_sort (heap select + sort_heap), 1-based [first, last)
function adjust_heap!(v, first, hole, len, value, lt)
    top = hole
    second = hole
    while second < (len - 1) ÷ 2
        second = 2 * (second + 1)
        lt(v[first + second], v[first + second - 1]) && (second -= 1)
        v[first + hole] = v[first + second]
        hole = second
    end
    if len & 1 == 0 && second == (len - 2) ÷ 2
        second = 2 * (second + 1)
        v[first + hole] = v[first + second - 1]
        hole = second - 1
    end
    parent = (hole - 1) ÷ 2
    while hole > top && lt(v[first + parent], value)
        v[first + hole] = v[first + parent]
        hole = parent
        parent = (hole - 1) ÷ 2
    end
    v[first + hole] = value
end

function cpp_partial_sort!(v, middle, lt)
    len = middle - 1
    if len >= 2
        parent = (len - 2) ÷ 2
        while true
            adjust_heap!(v, 1, parent, len, v[1 + parent], lt)
            parent == 0 && break
            parent -= 1
        end
    end
    for i in middle:length(v)
        if lt(v[i], v[1])
            value = v[i]
            v[i] = v[1]
            adjust_heap!(v, 1, 0, len, value, lt)
        end
    end
    last = middle
    while last - 1 > 1
        last -= 1
        value = v[last]
        v[last] = v[1]
        adjust_heap!(v, 1, 0, last - 1, value, lt)
    end
    return v
end

# ------------------------------------------------------------------ kernels

@inline function ghash(val::UInt32)
    val = ((val >> 16) ⊻ val) * 0x045d9f3b
    val = ((val >> 16) ⊻ val) * 0x045d9f3b
    return (val >> 16) ⊻ val
end
@inline ihash(x::Int32) = reinterpret(Int32, ghash(reinterpret(UInt32, x)))

# error codes for the VERIFY checks (CUDA traps)
const E_HEAD, E_TAIL, E_UNVISITED, E_LBL, E_MOVED, E_PATH = Int32.(1:6)

@inline function init_kernel(j, nlist, eweight, eend, inTree, negCnt)
    @inbounds begin
        nlist[j] <<= 1
        eend[j] = eweight[j] == -1 ? Int32(1) : Int32(0)
        inTree[j] = 0
        negCnt[j] = 0
    end
    return nothing
end

@inline function init2_kernel(k, edges::Int32, nodes::Int32, root::Int32, nlist, parent, queue, label, tail)
    j = (k - 1) % Int32
    @inbounds begin
        j < edges && (nlist[j + 1] &= ~Int32(1))
        if j < nodes
            parent[j + 1] = root == j ? (INT_MAX & ~Int32(3)) : Int32(-1)
            label[j + 1] = 1
        end
        if j == 0
            queue[1] = root
            tail[1] = 1
        end
    end
    return nothing
end

# replace the parent if the candidate wins (CUDA's atomicCAS loop)
struct PickParent
    bit::Int32
    seed3::Int32
    hash_me::Int32
end
@inline function pick_cond(p::PickParent, val::Int32, me::Int32)
    hash_val = ihash(val ⊻ p.seed3)
    return (val < 0) || (((val & 3) == p.bit) && ((hash_val < p.hash_me) ||
           ((hash_val == p.hash_me) && (val < me))))
end
@inline (p::PickParent)(val::Int32, me::Int32) = pick_cond(p, val, me) ? me : val

@inline function gst_kernel(k, nindex, nlist, seed::Int32, parent, queue, level::Int32, tail, start::Int32)
    w = (k - 1) % Int32
    i = start + (w >> 5)
    lane = w & Int32(31)
    seed2 = seed * seed + seed
    bit = (level & Int32(1)) | Int32(2)
    @inbounds begin
        node = queue[i + 1]
        me = (node << 2) | bit
        lane == 0 && JACC.@atomic :monotonic parent[node + 1] (&) ~Int32(3)
        j = nindex[node + 2] - Int32(1) - lane
        lo = nindex[node + 1]
        while j >= lo  # reverse order on purpose
            neighbor = nlist[j + 1] >> 1
            seed3 = neighbor ⊻ seed2
            p = PickParent(bit, seed3, ihash(me ⊻ seed3))
            val = JACC.@atomic :monotonic parent[neighbor + 1]
            if pick_cond(p, val, me)
                val = (JACC.@atomic :monotonic parent[neighbor + 1] p me).first
                if val < 0
                    v = (JACC.@atomic :monotonic tail[1] += Int32(1)) - Int32(1)
                    queue[v + 1] = neighbor
                end
            end
            j -= Int32(32)
        end
    end
    return nothing
end

@inline function verify_gst_kernel(v, nodes::Int32, parent, tail, en::Int32, err)
    @inbounds begin
        if v == 1
            en != tail[1] && (err[1] = E_HEAD)
            tail[1] != nodes && (err[1] = E_TAIL)
        end
        parent[v] < 0 && (err[1] = E_UNVISITED)
    end
    return nothing
end

@inline function rootcount_kernel(k, parent, queue, label, start::Int32)
    @inbounds begin
        node = queue[start + k]
        JACC.@atomic :monotonic label[(parent[node + 1] >> 2) + 1] += label[node + 1]
    end
    return nothing
end

Base.@propagate_inbounds function swap_edge!(a::Int32, b::Int32, nlist, ebeg, eend, inTree, negCnt)
    nlist[a + 1], nlist[b + 1] = nlist[b + 1], nlist[a + 1]
    ebeg[a + 1], ebeg[b + 1] = ebeg[b + 1], ebeg[a + 1]
    eend[a + 1], eend[b + 1] = eend[b + 1], eend[a + 1]
    inTree[a + 1], inTree[b + 1] = inTree[b + 1], inTree[a + 1]
    negCnt[a + 1], negCnt[b + 1] = negCnt[b + 1], negCnt[a + 1]
end

# Warp primitives for a 32-item workgroup (one CUDA warp): each call writes
# one value per lane into one of two shared buffers (alternating, so one
# barrier per call suffices) and reads all 32 back.
@inline function wballot(sh, ph::Int32, lane::Int32, pred::Bool)
    base = ph * Int32(32)
    @inbounds sh[base + lane + 1] = Int32(pred)
    JACC.sync_workgroup()
    m = UInt32(0)
    for l in Int32(0):Int32(31)
        @inbounds m |= UInt32(sh[base + l + 1] != 0) << l
    end
    return m, ph ⊻ Int32(1)
end

@inline function wscan(sh, ph::Int32, lane::Int32, x::Int32)  # inclusive prefix, total
    base = ph * Int32(32)
    @inbounds sh[base + lane + 1] = x
    JACC.sync_workgroup()
    inc = Int32(0)
    tot = Int32(0)
    for l in Int32(0):Int32(31)
        @inbounds v = sh[base + l + 1]
        tot += v
        l <= lane && (inc += v)
    end
    return inc, tot, ph ⊻ Int32(1)
end

@inline lt_mask(lane::Int32) = ~(typemax(UInt32) << lane)  # ~(-1 << lane)

const NONE, SOME, LEFT, RIGHT = Int32.(0:3)

# one block of 32 work items per node, as CUDA's warp per node
@inline function treelabel_kernel(k, nodes::Int32, nindex, nlist, ebeg, eend, inTree, negCnt,
                                  parent, queue, label, start::Int32, verify::Bool, err)
    w = (k - 1) % Int32
    i = start + (w >> 5)
    lane = w & Int32(31)
    sh = shared_inline(SharedZeros{Int32,64}())
    ph = Int32(0)
    @inbounds begin
        node = queue[i + 1]
        par = parent[node + 1] >> 2
        nodelabel = label[node + 1]
        beg = nindex[node + 1]
        en = nindex[node + 2]

        # set nlist flag + set edge info
        lbl = (nodelabel >> 1) + Int32(1)
        j = beg + lane
        while j - lane < en  # __any_sync(j < end)
            lblinc = Int32(0)
            neighbor = Int32(-1)
            cond = false
            if j < en
                neighbor = nlist[j + 1] >> 1
                cond = (neighbor != par) && ((parent[neighbor + 1] >> 2) == node)
                cond && (lblinc = label[neighbor + 1])
            end
            currcount = lblinc
            inc, tot, ph = wscan(sh, ph, lane, lblinc)
            if cond
                l2 = lbl + inc
                lblval = (l2 - currcount) << 1
                label[neighbor + 1] = lblval
                ebeg[j + 1] = lblval
                eend[j + 1] = (eend[j + 1] & Int32(1)) | ((l2 - Int32(1)) << 1)
                nlist[j + 1] |= Int32(1)  # child edge is in tree
            end
            lbl += tot  # lane 31's value
            j += Int32(32)
        end
        JACC.sync_workgroup()

        # move tree nodes to front
        len = en - beg
        if len > 0
            if len <= 32
                src = beg + lane
                b = e = inn = neg = n = Int32(0)
                state = NONE
                if lane < len
                    b = ebeg[src + 1]; e = eend[src + 1]; inn = inTree[src + 1]
                    neg = negCnt[src + 1]; n = nlist[src + 1]
                    nb = n >> 1
                    state = ((nb != par) && ((parent[nb + 1] >> 2) == node)) ? LEFT : RIGHT
                end
                ball, ph = wballot(sh, ph, lane, state == LEFT)
                balr, ph = wballot(sh, ph, lane, state == RIGHT)
                pfsl = count_ones(ball & lt_mask(lane)) % Int32
                pfsr = count_ones(balr & lt_mask(lane)) % Int32
                pos = beg + ((state == RIGHT) ? (len - Int32(1) - pfsr) : pfsl)
                if state != NONE
                    ebeg[pos + 1] = b; eend[pos + 1] = e; inTree[pos + 1] = inn
                    negCnt[pos + 1] = neg; nlist[pos + 1] = n
                end
            else
                lp = beg
                rp = en - Int32(1)
                state = SOME
                read = beg + min(Int32(32), len)
                src = beg + lane
                b = ebeg[src + 1]; e = eend[src + 1]; n = nlist[src + 1]
                inn = inTree[src + 1]; neg = negCnt[src + 1]
                while true
                    if state == SOME
                        nb = n >> 1
                        state = ((nb != par) && ((parent[nb + 1] >> 2) == node)) ? LEFT : RIGHT
                    end
                    ball, ph = wballot(sh, ph, lane, state == LEFT)
                    if state == LEFT
                        pos = lp + (count_ones(ball & lt_mask(lane)) % Int32)
                        ob = oe = oin = oneg = on = Int32(0)
                        if pos >= read
                            ob = ebeg[pos + 1]; oe = eend[pos + 1]; oin = inTree[pos + 1]
                            oneg = negCnt[pos + 1]; on = nlist[pos + 1]
                        end
                        ebeg[pos + 1] = b; eend[pos + 1] = e; inTree[pos + 1] = inn
                        negCnt[pos + 1] = neg; nlist[pos + 1] = n
                        b = ob; e = oe; inn = oin; neg = oneg; n = on
                        state = pos < read ? NONE : SOME
                    end
                    lp += count_ones(ball) % Int32
                    read = max(read, lp)
                    balr, ph = wballot(sh, ph, lane, state == RIGHT)
                    if state == RIGHT
                        pos = rp - (count_ones(balr & lt_mask(lane)) % Int32)
                        ob = oe = oin = oneg = on = Int32(0)
                        if pos >= read
                            ob = ebeg[pos + 1]; oe = eend[pos + 1]; oin = inTree[pos + 1]
                            oneg = negCnt[pos + 1]; on = nlist[pos + 1]
                        end
                        ebeg[pos + 1] = b; eend[pos + 1] = e; inTree[pos + 1] = inn
                        negCnt[pos + 1] = neg; nlist[pos + 1] = n
                        b = ob; e = oe; inn = oin; neg = oneg; n = on
                        state = pos < read ? NONE : SOME
                    end
                    rp -= count_ones(balr) % Int32
                    if read <= rp
                        bal, ph = wballot(sh, ph, lane, state == NONE)
                        if state == NONE
                            pos = read + (count_ones(bal & lt_mask(lane)) % Int32)
                            if pos <= rp
                                b = ebeg[pos + 1]; e = eend[pos + 1]; inn = inTree[pos + 1]
                                neg = negCnt[pos + 1]; n = nlist[pos + 1]
                                state = SOME
                            end
                        end
                        read += count_ones(bal) % Int32  # may be too high but okay
                    end
                    anysome, ph = wballot(sh, ph, lane, state == SOME)
                    anysome == 0 && break
                end
            end
        end
        JACC.sync_workgroup()

        # find paredge here
        paredge = Int32(-1)
        j = beg + lane
        while j - lane < en
            if j < en
                (nlist[j + 1] >> 1) == par && (paredge = j)
            end
            m, ph = wballot(sh, ph, lane, paredge >= 0)
            m != 0 && break
            j += Int32(32)
        end
        pos = Int32(-1)
        j = beg + lane
        while j - lane < en
            if j < en
                (parent[(nlist[j + 1] >> 1) + 1] >> 2) != node && (pos = j)
            end
            m, ph = wballot(sh, ph, lane, pos >= 0)
            m != 0 && break
            j += Int32(32)
        end
        bal, ph = wballot(sh, ph, lane, pos >= 0)
        # __shfl_sync(pos, ffs - 1): the lowest finding lane's j in the last chunk
        pos = bal == 0 ? Int32(-1) : (j - lane) + (trailing_zeros(bal) % Int32)
        if paredge >= 0  # only one thread per warp
            ebeg[paredge + 1] = nodelabel | Int32(1)
            eend[paredge + 1] = (eend[paredge + 1] & Int32(1)) | ((lbl - Int32(1)) << 1)
            nlist[paredge + 1] |= Int32(1)
            if paredge != beg
                if paredge != pos
                    swap_edge!(pos, paredge, nlist, ebeg, eend, inTree, negCnt)
                    paredge = pos
                end
                paredge != beg && swap_edge!(beg, paredge, nlist, ebeg, eend, inTree, negCnt)
            end
        end

        if verify
            JACC.sync_workgroup()
            if lane == 0
                i == 0 && lbl != nodes && (err[1] = E_LBL)
                j = beg
                while j < en && (nlist[j + 1] & 1) != 0; j += Int32(1); end
                while j < en && (nlist[j + 1] & 1) == 0; j += Int32(1); end
                j != en && (err[1] = E_MOVED)
            end
        end
    end
    return nothing
end

# cudaMemset of one element, as a launch (a host copy would synchronise)
@inline function set_kernel(_, a, idx::Int32)
    @inbounds a[idx] = 0
    return nothing
end

@inline function intree_kernel(j, nlist, inTree)
    @inbounds inTree[j] += nlist[j] & Int32(1)
    return nothing
end

@inline function minus_true_kernel(j, minus)
    @inbounds minus[j] = true
    return nothing
end

@inline function minus_tree_kernel(i, nindex, nlist, eend, minus)
    @inbounds begin
        j = nindex[i]
        while j < nindex[i + 1] && (nlist[j + 1] & 1) != 0
            minus[j + 1] = (eend[j + 1] & 1) != 0
            j += Int32(1)
        end
    end
    return nothing
end

@inline function cycles_kernel(k, nindex, nlist, label, ebeg, eend, minus, verify::Bool, err)
    w = (k - 1) % Int32
    i = w >> 5
    lane = w & Int32(31)
    @inbounds begin
        target0 = label[i + 1]
        target1 = target0 | Int32(1)
        j = nindex[i + 2] - Int32(1) - lane
        while j >= nindex[i + 1] && (nlist[j + 1] & 1) == 0
            curr = nlist[j + 1] >> 1
            if curr > i  # only process edges in one direction
                sum = Int32(0)
                while label[curr + 1] != target0
                    kk = nindex[curr + 1]
                    while (ebeg[kk + 1] & 1) == Int32((ebeg[kk + 1] <= target1) & (target0 <= eend[kk + 1]))
                        kk += Int32(1)
                    end
                    if verify && ((kk >= nindex[curr + 2]) || (nlist[kk + 1] & 1) == 0)
                        err[1] = E_PATH
                        return nothing
                    end
                    sum += eend[kk + 1] & Int32(1)
                    curr = nlist[kk + 1] >> 1
                end
                minus[j + 1] = (sum & 1) != 0
            end
            j -= Int32(32)
        end
    end
    return nothing
end

@inline function init3_kernel(v, label, count)
    @inbounds label[v] = v - 1
    @inbounds count[v] = 0
    return nothing
end

struct CasOp
    cmp::Int32
end
@inline (c::CasOp)(old::Int32, new::Int32) = old == c.cmp ? new : old

@inline function compute1_kernel(k, nidx, nlist, label, minus, negCnt)
    w = (k - 1) % Int32
    v = w >> 5
    lane = w & Int32(31)
    @inbounds begin
        beg = nidx[v + 1]
        en = nidx[v + 2]
        vstat = representative(v, label)
        j = beg + lane
        while j < en
            nli = nlist[j + 1] >> 1
            if minus[j + 1]
                negCnt[j + 1] += Int32(1)
            else
                ostat = representative(nli, label)
                repeat = true
                while repeat
                    repeat = false
                    if vstat != ostat
                        if vstat < ostat
                            ret = (JACC.@atomic :monotonic label[ostat + 1] CasOp(ostat) vstat).first
                            ret != ostat && (ostat = ret; repeat = true)
                        else
                            ret = (JACC.@atomic :monotonic label[vstat + 1] CasOp(vstat) ostat).first
                            ret != vstat && (vstat = ret; repeat = true)
                        end
                    end
                end
            end
            j += Int32(32)
        end
    end
    return nothing
end

@inline function flatten_kernel(v, label)
    @inbounds begin
        vstat = label[v]
        old = vstat
        while vstat > label[vstat + 1]
            vstat = label[vstat + 1]
        end
        old != vstat && (label[v] = vstat)
    end
    return nothing
end

@inline function ccsize_kernel(v, label, count, hi, wsize)
    @inbounds begin
        if v == 1
            hi[1] = 0
            wsize[1] = 0
        end
        JACC.@atomic :monotonic count[label[v] + 1] += Int32(1)
    end
    return nothing
end

@inline function largestcc_kernel(v, count, hi)
    @inbounds begin
        d_hi = (UInt64(reinterpret(UInt32, count[v])) << 32) | UInt64(v - 1)
        hi[1] < d_hi && JACC.@atomic :monotonic hi[1] max d_hi
    end
    return nothing
end

@inline function hopcount_kernel(k, nidx, nlist, label, count, ws1, ws2, hi, wsize)
    w = (k - 1) % Int32
    v = w >> 5
    lane = w & Int32(31)
    @inbounds begin
        hi2 = (hi[1] & 0xffffffff) % Int32
        lblv = label[v + 1]
        if lblv == v
            count[lblv + 1] = lblv == hi2 ? Int32(0) : INT_MAX - Int32(1)
        end
        j = nidx[v + 1] + lane
        while j < nidx[v + 2]
            nli = nlist[j + 1] >> 1
            lbln = label[nli + 1]
            if lblv < lbln  # only one direction
                idx = (JACC.@atomic :monotonic wsize[1] += Int32(1)) - Int32(1)
                ws1[idx + 1] = lblv
                ws2[idx + 1] = lbln
            end
            j += Int32(32)
        end
    end
    return nothing
end

@inline function bellmanford_kernel(i, count, changed, ws1, ws2, wsize)
    @inbounds if i <= wsize[1]
        lblv = ws1[i]
        lbln = ws2[i]
        distv = count[lblv + 1]
        distn = count[lbln + 1]
        if distv + Int32(1) < distn
            count[lbln + 1] = distv + Int32(1)
            changed[1] = 1
        elseif distn + Int32(1) < distv
            count[lblv + 1] = distn + Int32(1)
            changed[1] = 1
        end
    end
    return nothing
end

@inline function incrementcc_kernel(v, label, count, inCC)
    @inbounds inCC[v] += (count[label[v] + 1] % Int32(2)) ⊻ Int32(1)
    return nothing
end

# ------------------------------------------------------------------ driver

struct Dev{A,B,C}
    nindex::A; nlist::A; eweight::A; inTree::A; negCnt::A; inCC::A
    ebeg::A; eend::A; label::A; parent::A; queue::A; tail::A
    ws1::A; ws2::A; minus::B; changed::A; hi::C; wsize::A; err::A
end

function setup(g::Graph)
    E, N = Int(g.edges), Int(g.nodes)
    a(n) = JACC.array(Int32, n)
    d = Dev(JACC.array(g.nindex), JACC.array(g.nlist), JACC.array(g.eweight), a(E), a(E),
            JACC.zeros(Int32, N), a(E), a(E), a(N), a(N), a(N), a(1), a(E), a(E),
            JACC.array(Bool, E), a(1), JACC.zeros(UInt64, 1), JACC.zeros(Int32, 1), JACC.zeros(Int32, 1))
    # use random pluses and minuses
    JACC.parallel_for(range = E, f = init_kernel, args = (d.nlist, d.eweight, d.eend, d.inTree, d.negCnt),
                      sync = true, shmem_size = 0)
    return d
end

function check_err(d::Dev, verify::Bool)
    verify || return
    e = Array(d.err)[1]
    e == 0 && return
    msg = ("head mismatch", "tail mismatch", "found unvisited node", "lbl mismatch", "not moved",
           "couldn't find path")[e]
    println("ERROR: ", msg)
    exit(1)
end

function run!(d::Dev, g::Graph, root::Vector{Int32}, iterations::Int, verify::Bool, stats::Vector{Int})
    E, N = Int(g.edges), Int(g.nodes)
    nodes = g.nodes
    border = zeros(Int32, N + 2)
    tail_h = Int32[1]
    label_h = Int32[0]
    changed_h = Int32[0]
    min_d, max_d, sum_d = typemax(Int32), typemin(Int32), Int32(0)
    for iter in 0:iterations - 1
        r = root[iter % N + 1]
        # generate tree
        JACC.parallel_for(range = max(E, N), f = init2_kernel,
                          args = (g.edges, nodes, r, d.nlist, d.parent, d.queue, d.label, d.tail),
                          sync = false, shmem_size = 0)
        level = Int32(0)
        tail_h[1] = 1
        border[1] = 0
        border[2] = 1
        while border[level + 2] < nodes
            JACC.parallel_for(range = Int(border[level + 2] - border[level + 1]) * 32, f = gst_kernel,
                              args = (d.nindex, d.nlist, Int32(iter + 17), d.parent, d.queue, level,
                                      d.tail, border[level + 1]),
                              sync = false, shmem_size = 0)
            copyto!(tail_h, d.tail)
            level += Int32(1)
            border[level + 2] = tail_h[1]
        end
        levels = level + Int32(1)
        sum_d += level
        level < min_d && (min_d = level)
        level > max_d && (max_d = level)

        if verify
            JACC.parallel_for(range = N, f = verify_gst_kernel,
                              args = (nodes, d.parent, d.tail, border[level + 2], d.err), sync = false, shmem_size = 0)
            check_err(d, verify)
        end

        for lv in levels - 1:-1:1
            JACC.parallel_for(range = Int(border[lv + 2] - border[lv + 1]), f = rootcount_kernel,
                              args = (d.parent, d.queue, d.label, border[lv + 1]), sync = false, shmem_size = 0)
        end

        if verify
            copyto!(label_h, 1, d.label, r + 1, 1)
            label_h[1] != nodes && @printf("ERROR: root count mismatch\n")
        end

        # tree label
        JACC.parallel_for(range = 1, f = set_kernel, args = (d.label, r + Int32(1)), sync = false, shmem_size = 0)
        for lv in 0:levels - 1
            JACC.parallel_for(range = Int(border[lv + 2] - border[lv + 1]) * 32, f = treelabel_kernel,
                              args = (nodes, d.nindex, d.nlist, d.ebeg, d.eend, d.inTree, d.negCnt,
                                      d.parent, d.queue, d.label, border[lv + 1],
                                      verify, d.err),
                              sync = false, threads = 32, shmem_size = 64 * sizeof(Int32))
        end
        check_err(d, verify)

        JACC.parallel_for(range = E, f = intree_kernel, args = (d.nlist, d.inTree), sync = false, shmem_size = 0)
        JACC.parallel_for(range = E, f = minus_true_kernel, args = (d.minus,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = minus_tree_kernel, args = (d.nindex, d.nlist, d.eend, d.minus),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = N * 32, f = cycles_kernel,
                          args = (d.nindex, d.nlist, d.label, d.ebeg, d.eend, d.minus, verify, d.err),
                          sync = false, shmem_size = 0)
        check_err(d, verify)

        JACC.parallel_for(range = N, f = init3_kernel, args = (d.label, d.queue), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N * 32, f = compute1_kernel,
                          args = (d.nindex, d.nlist, d.label, d.minus, d.negCnt), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = flatten_kernel, args = (d.label,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = ccsize_kernel, args = (d.label, d.queue, d.hi, d.wsize),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = largestcc_kernel, args = (d.queue, d.hi), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N * 32, f = hopcount_kernel,
                          args = (d.nindex, d.nlist, d.label, d.queue, d.ws1, d.ws2, d.hi, d.wsize),
                          sync = false, shmem_size = 0)
        while true
            JACC.parallel_for(range = 1, f = set_kernel, args = (d.changed, Int32(1)), sync = false, shmem_size = 0)
            for _ in 1:3
                JACC.parallel_for(range = E, f = bellmanford_kernel,
                                  args = (d.queue, d.changed, d.ws1, d.ws2, d.wsize), sync = false, shmem_size = 0)
            end
            copyto!(changed_h, d.changed)
            changed_h[1] != 0 || break
        end

        JACC.parallel_for(range = N, f = incrementcc_kernel, args = (d.label, d.queue, d.inCC),
                          sync = false, shmem_size = 0)
    end
    stats[1], stats[2], stats[3] = min_d, max_d, sum_d
    return nothing
end

function main(args)
    @printf("graphB+ balancing code for signed social network graphs (%s)\n", @__FILE__)
    @printf("Copyright 2021 Texas State University\n")
    if length(args) != 3
        @printf("USAGE: %s input_file_name iteration_count output_file_name\n", PROGRAM_FILE)
        exit(-1)
    end
    verify = get(ENV, "VERIFY", "") == "yes"
    @printf("verification is %s\n", verify ? "on" : "off")
    @printf("input: %s\n", args[1])
    g = read_graph(args[1])
    @printf("nodes: %d\n", g.nodes)
    @printf("edges: %d\n", g.edges)
    iterations = parse(Int, args[2])

    nindex = g.nindex
    root = collect(Int32(0):g.nodes - Int32(1))
    deg(a) = nindex[a + 2] - nindex[a + 1]
    cpp_partial_sort!(root, min(iterations, Int(g.nodes)) + 1, (a, b) -> deg(a) > deg(b))

    println("Device: JACC backend ", JACC.backend)

    stats = zeros(Int, 3)
    st = Ref(setup(g))
    niter = Ref(1)
    work = () -> run!(st[], g, root, niter[], verify, stats)
    elapsed_ns(work)  # warm-up on a scratch state
    st[] = setup(g)
    niter[] = iterations
    GC.gc()
    t = elapsed_ns(work)
    @printf("Total graphB+ runtime:    %.6f s\n", t * 1e-9)

    inCC = Array(st[].inCC)
    min_d, max_d, sum_d = stats
    avg_d = Float64(sum_d ÷ iterations)
    @printf("number of trees %d\n", iterations)
    @printf("Min depth of the trees %d\n Max depth of the trees %d\n Avg depth of the trees %.4f\n", min_d, max_d, avg_d)
    for i in 1:min(10, Int(g.nodes))
        @printf("%6d: %6d   (%5.1f%%)  %d\n", i - 1, inCC[i], 100.0 * inCC[i] / iterations, g.origID[i])
    end

    # output results to file; the original prints its uninitialised host
    # inTree/negCnt (never copied back) and the unshifted host nlist >> 1:
    # zeros here, same neighbour indexing
    open(args[3], "w") do f
        println(f, "original node ID, percentage node was in agreeable majority")
        for i in 1:g.nodes
            @printf(f, "%d,%.1f\n", g.origID[i], 100.0 * inCC[i] / iterations)
        end
        println(f, "source node ID, destination node ID, percentage edge was in tree, percentage edge was negative")
        for v in 0:g.nodes - 1, j in g.nindex[v + 1]:g.nindex[v + 2] - 1
            n = g.nlist[j + 1] >> 1
            v < n && @printf(f, "%d,%d,%.1f,%.1f\n", g.origID[v + 1], g.origID[n + 1], 0.0, 0.0)
        end
    end
end

main(ARGS)
