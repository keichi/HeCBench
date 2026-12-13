# kclique: k-clique counting with pivot-based recursion on a degeneracy-
# oriented R-MAT DAG. One 256-work-item group per root vertex: the root's
# local bitset adjacency in global scratch, the recursion tree expanded
# breadth-first in barrier-separated rounds through block task lists (block
# counters in JACC.shared, as CUDA's __shared__), small subtrees searched
# depth-first per work item with an explicit frame stack.
# Ported from kclique-cuda (there is no -omp version).
# Usage: julia --project=../jacc-common main.jl <log2 of vertex count> <edge factor> <clique size k> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---------------------------------------------------------------- reference.h

# std::mt19937_64 (copy of logic-rewrite-jacc/verify.jl)
mutable struct MT19937_64
    mt::Vector{UInt64}
    idx::Int
end
function MT19937_64(seed::UInt64)
    mt = Vector{UInt64}(undef, 312)
    mt[1] = seed
    for i in 2:312
        mt[i] = 0x5851f42d4c957f2d * (mt[i - 1] ⊻ (mt[i - 1] >> 62)) + UInt64(i - 1)
    end
    return MT19937_64(mt, 313)
end
function (g::MT19937_64)()
    mt = g.mt
    if g.idx > 312
        for i in 1:312
            x = (mt[i] & 0xffffffff80000000) | (mt[mod1(i + 1, 312)] & 0x000000007fffffff)
            xa = x >> 1
            isodd(x) && (xa ⊻= 0xb5026f5aa96619e9)
            mt[i] = mt[mod1(i + 156, 312)] ⊻ xa
        end
        g.idx = 1
    end
    y = mt[g.idx]; g.idx += 1
    y ⊻= (y >> 29) & 0x5555555555555555
    y ⊻= (y << 17) & 0x71d67fffeda60000
    y ⊻= (y << 37) & 0xfff7eee000000000
    y ⊻= y >> 43
    return y
end

# std::uniform_real_distribution<double>(0, 1) on mt19937_64: libstdc++'s
# generate_canonical takes one 64-bit draw
function unif01(g::MT19937_64)
    r = Float64(g()) / 18446744073709551616.0
    return r >= 1.0 ? prevfloat(1.0) : r
end

struct DagGraph
    n::Int64
    m::Int64
    max_out::Int64
    row::Vector{Int64}  # n + 1 offsets into col (0-based)
    col::Vector{Int64}  # out-neighbors (0-based), sorted ascending per vertex
end

function build_dag(scale, edge_factor, seed)
    n = Int64(1) << scale
    target = Int64(edge_factor) * n
    pa, pb, pc = 0.57, 0.19, 0.19
    rng = MT19937_64(UInt64(seed))
    edges = Tuple{Int64,Int64}[]
    sizehint!(edges, target)
    for _ in 1:target
        u = Int64(0); v = Int64(0)
        for b in scale-1:-1:0
            r = unif01(rng)
            bit = Int64(1) << b
            if r < pa
            elseif r < pa + pb
                v |= bit
            elseif r < pa + pb + pc
                u |= bit
            else
                u |= bit
                v |= bit
            end
        end
        u != v && push!(edges, (min(u, v), max(u, v)))
    end
    sort!(edges)
    unique!(edges)

    # undirected adjacency in CSR form
    deg = zeros(Int64, n)
    for (a, b) in edges
        deg[a+1] += 1; deg[b+1] += 1
    end
    arow = zeros(Int64, n + 1)
    for v in 0:n-1
        arow[v+2] = arow[v+1] + deg[v+1]
    end
    adj = zeros(Int64, arow[n+1])
    fill_ = arow[1:n]
    for (a, b) in edges
        adj[fill_[a+1]+1] = b; fill_[a+1] += 1
        adj[fill_[b+1]+1] = a; fill_[b+1] += 1
    end

    # degeneracy ordering (Batagelj and Zaversnik bucket peeling), 0-based values
    cdeg = copy(deg)
    md = maximum(cdeg; init = Int64(0))
    bin = zeros(Int64, md + 1); pos = zeros(Int64, n); vert = zeros(Int64, n)
    for v in 0:n-1
        bin[cdeg[v+1]+1] += 1
    end
    start = Int64(0)
    for d in 0:md
        num = bin[d+1]
        bin[d+1] = start
        start += num
    end
    for v in 0:n-1
        pos[v+1] = bin[cdeg[v+1]+1]
        vert[pos[v+1]+1] = v
        bin[cdeg[v+1]+1] += 1
    end
    for d in md:-1:1
        bin[d+1] = bin[d]
    end
    bin[1] = 0
    for i in 0:n-1
        v = vert[i+1]
        for a in arow[v+1]:arow[v+2]-1
            u = adj[a+1]
            if cdeg[u+1] > cdeg[v+1]
                du = cdeg[u+1]
                pu = pos[u+1]
                pw = bin[du+1]
                w = vert[pw+1]
                if u != w
                    pos[u+1] = pw; vert[pu+1] = w
                    pos[w+1] = pu; vert[pw+1] = u
                end
                bin[du+1] += 1
                cdeg[u+1] -= 1
            end
        end
    end
    rank = zeros(Int64, n)
    for i in 0:n-1
        rank[vert[i+1]+1] = i
    end

    # orient every undirected edge from the lower rank to the higher rank
    m = Int64(length(edges))
    odeg = zeros(Int64, n)
    for (e1, e2) in edges
        a, b = rank[e1+1], rank[e2+1]
        odeg[min(a, b)+1] += 1
    end
    row = zeros(Int64, n + 1)
    max_out = Int64(0)
    for v in 0:n-1
        row[v+2] = row[v+1] + odeg[v+1]
        max_out = max(max_out, odeg[v+1])
    end
    col = zeros(Int64, m)
    fill_ = row[1:n]
    for (e1, e2) in edges
        a, b = rank[e1+1], rank[e2+1]
        col[fill_[min(a, b)+1]+1] = max(a, b); fill_[min(a, b)+1] += 1
    end
    for v in 0:n-1
        sort!(view(col, row[v+1]+1:row[v+2]))
    end
    return DagGraph(n, m, max_out, row, col)
end

function make_binomial_table(rows, kcols)
    t = zeros(UInt64, rows * kcols)
    for r in 0:rows-1
        t[r*kcols+1] = 1
        for c in 1:kcols-1
            r == 0 && break
            t[r*kcols+c+1] = t[(r-1)*kcols+c] + t[(r-1)*kcols+c+1]
        end
    end
    return t
end

# sequential reference: kClist-style recursion without pivoting
function count_rec(g::DagGraph, cand::Vector{Int64}, need::Int)
    need == 1 && return UInt64(length(cand))
    total = UInt64(0)
    next = Int64[]
    for i in 1:length(cand)
        v = cand[i]
        length(cand) - i < need - 1 && break
        empty!(next)
        # std::set_intersection(cand[i+1:end], col[row[v]:row[v+1]))
        a = i + 1; b = g.row[v+1] + 1; be = g.row[v+2]
        while a <= length(cand) && b <= be
            x, y = cand[a], g.col[b]
            if x < y
                a += 1
            elseif y < x
                b += 1
            else
                push!(next, x); a += 1; b += 1
            end
        end
        length(next) < need - 1 && continue
        total += count_rec(g, next, need - 1)
    end
    return total
end

function count_kcliques_reference(g::DagGraph, k)
    total = UInt64(0)
    for u in 0:g.n-1
        cand = g.col[g.row[u+1]+1:g.row[u+2]]
        length(cand) < k - 1 && continue
        total += count_rec(g, cand, k - 1)
    end
    return total
end

# ---------------------------------------------------------------- device code

const kBlock = 256
const kMaxBlocks = 1024
const kTaskCap = 2048
const kTheta = 8
const kWarmup = 100
const FRAME_BYTES = 24  # sizeof(Frame): uint64_t acc + 4 ints

# JACC.shared template for [s_next, s_tail]: every value is written before
# it is read, so a constant zero needs no global load. They stay 32-bit as
# in CUDA: a 64-bit shared atomic add is a CAS loop on sm_86 (spinning 43M
# times per launch).
struct ZeroTemplate <: AbstractVector{Int32} end
Base.size(::ZeroTemplate) = (2,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

# atomicCAS loop "claim cnt slots if they fit": old + cnt <= cap ? old + cnt : old
struct ClaimOp
    cap::Int32
end
@inline (c::ClaimOp)(old::Int32, cnt::Int32) = old + cnt <= c.cap ? old + cnt : old

@inline ctz64(x::UInt64) = trailing_zeros(x) % Int64
@inline popc(x::UInt64) = count_ones(x) % Int64
@inline ctz32(x::UInt64) = trailing_zeros(x) % Int32

# eval_node: (known, ret, nv, pivot). P is the W words at P[po+1 : po+W],
# adj at adj[ao+1 : ...].
@inline function eval_node(P, po::Int64, cs::Int64, np::Int64, adj, ao::Int64, binom,
                           bstride::Int32, k::Int32, W::Int32)
    nv = Int64(0)
    @inbounds for w in Int32(0):W-Int32(1)
        nv += popc(P[po+w+1])
    end
    holds = cs - np
    if nv + cs < k
        return (true, UInt64(0), nv, Int64(-1))
    end
    if nv == 0 || holds == k
        r = k - holds
        ret = (r >= 0 && r <= np) ? (@inbounds binom[np*bstride+r+1]) : UInt64(0)
        return (true, ret, nv, Int64(-1))
    end
    if holds == k - 1
        return (true, (nv + np) % UInt64, nv, Int64(-1))
    end
    if holds == k - 2
        sumdeg = UInt64(0)
        @inbounds for w in Int32(0):W-Int32(1)
            bits = P[po+w+1]
            while bits != 0
                v = w * Int32(64) + ctz32(bits)
                bits &= bits - 1
                for w2 in Int32(0):W-Int32(1)
                    sumdeg += count_ones(adj[ao+(v*W+w2)+1] & P[po+w2+1]) % UInt64
                end
            end
        end
        edges = sumdeg ÷ 2
        ret = (np % UInt64) * ((np - 1) % UInt64) ÷ 2 + edges + (nv % UInt64) * (np % UInt64)
        return (true, ret, nv, Int64(-1))
    end
    # pivot: vertex of maximum degree inside P
    best = Int64(-1)
    bestd = Int64(-1)
    @inbounds for w in Int32(0):W-Int32(1)
        bits = P[po+w+1]
        while bits != 0
            v = w * Int32(64) + ctz32(bits)
            bits &= bits - 1
            d = Int64(0)
            for w2 in Int32(0):W-Int32(1)
                d += popc(adj[ao+(v*W+w2)+1] & P[po+w2+1])
            end
            if d > bestd
                bestd = d
                best = Int64(v)
            end
        end
    end
    return (false, UInt64(0), nv, best)
end

# dfs_subtree: count the k-cliques of the subtree whose candidate set is in
# pstk[so+1 : so+W]; stacks pstk (so), nnstk (no) and the frames (fo) are
# private to the work item. Frame f: facc[fo+f+1], fint[4(fo+f)+1..4] = cs, np, p, cur.
@inline function dfs_subtree(ts, so::Int64, no::Int64, facc, fint, fo::Int64,
                             cs0::Int64, np0::Int64, adj, ao::Int64, binom, bstride::Int32,
                             k::Int32, W::Int32, D::Int64, err)
    @inbounds begin
        fint[4*fo+1] = cs0 % Int32
        fint[4*fo+2] = np0 % Int32
        fint[4*fo+3] = Int32(-1)
        fint[4*fo+4] = Int32(-1)
        facc[fo+1] = UInt64(0)
    end
    top = Int64(0)
    while true
        fi = 4 * (fo + top)
        Po = so + top * W
        done = false
        ret = UInt64(0)
        @inbounds fp = Int64(fint[fi+3])
        if fp < 0
            @inbounds cs = Int64(fint[fi+1])
            @inbounds np = Int64(fint[fi+2])
            known, r, nv, best = eval_node(ts, Po, cs, np, adj, ao, binom, bstride, k, W)
            if known
                ret = r
                done = true
            else
                if top + 1 >= D
                    @inbounds err[1] = Int32(1)
                    return UInt64(0)
                end
                NNo = no + top * W
                CPo = so + (top + 1) * W
                PAo = ao + best * W
                @inbounds for w in 1:W
                    pw = ts[Po+w]; aw = adj[PAo+w]
                    ts[NNo+w] = pw & ~aw   # non-neighbors of the pivot (incl. pivot)
                    ts[CPo+w] = pw & aw    # include branch: candidates = N(pivot)
                end
                @inbounds begin
                    fint[fi+3] = best % Int32
                    fint[fi+4] = Int32(-1)
                    facc[fo+top+1] = UInt64(0)
                end
                top += 1
                fj = 4 * (fo + top)
                @inbounds begin
                    fint[fj+1] = (cs + 1) % Int32
                    fint[fj+2] = (np + 1) % Int32
                    fint[fj+3] = Int32(-1)
                    fint[fj+4] = Int32(-1)
                    facc[fo+top+1] = UInt64(0)
                end
                continue
            end
        else
            # loop stage: exclude-pivot branch, one child per non-neighbor v != p
            NNo = no + top * W
            p = fp
            @inbounds start = Int64(fint[fi+4]) + 1
            found = Int64(-1)
            w = start >> 6
            while w < W && found < 0
                @inbounds bits = ts[NNo+w+1]
                if w == (start >> 6)
                    bits &= typemax(UInt64) << (start & 63)
                end
                if w == (p >> 6)
                    bits &= ~(UInt64(1) << (p & 63))
                end
                if bits != 0
                    found = w * 64 + ctz64(bits)
                end
                w += 1
            end
            if found < 0
                @inbounds ret = facc[fo+top+1]
                done = true
            else
                if top + 1 >= D
                    @inbounds err[1] = Int32(1)
                    return UInt64(0)
                end
                @inbounds fint[fi+4] = found % Int32
                CPo = so + (top + 1) * W
                VAo = ao + found * W
                fw = found >> 6
                @inbounds for w in 0:W-1
                    mask = w < fw ? typemax(UInt64) :
                           (w == fw ? (UInt64(1) << (found & 63)) - UInt64(1) : UInt64(0))
                    ts[CPo+w+1] = ts[Po+w+1] & adj[VAo+w+1] & ~(ts[NNo+w+1] & mask)
                end
                @inbounds cs = Int64(fint[fi+1])
                @inbounds np = Int64(fint[fi+2])
                top += 1
                fj = 4 * (fo + top)
                @inbounds begin
                    fint[fj+1] = (cs + 1) % Int32
                    fint[fj+2] = np % Int32
                    fint[fj+3] = Int32(-1)
                    fint[fj+4] = Int32(-1)
                    facc[fo+top+1] = UInt64(0)
                end
                continue
            end
        end
        if done
            top == 0 && return ret
            top -= 1
            @inbounds facc[fo+top+1] += ret
        end
    end
end

# One 256-work-item group per root vertex (strided over the groups).
# Task record layout: W words of candidate set, then cs, then np.
function kclique_kernel(i, tmpl, n::Int64, n_max::Int64, grid::Int64, row, col, binom,
                        bstride::Int32, k::Int32, W::Int32, D::Int64, cap::Int32, theta::Int32,
                        bs, ts, facc, fint, order, total, err)
    sh = shared_inline(tmpl)  # s_next, s_tail
    nt = Int64(kBlock)
    i0 = Int64(i - 1)
    bid = i0 ÷ nt
    tid = i0 % nt
    rec = W + 2
    words_block = n_max * W + 2 * cap * rec
    ao = bid * words_block           # adj
    l0 = ao + n_max * W              # list0
    l1 = l0 + cap * rec              # list1
    tglob = bid * nt + tid
    so = tglob * 2 * D * W           # pstk
    no = so + D * W                  # nnstk
    fo = tglob * D                   # frames

    ri = bid
    while ri < n
        @inbounds u = order[ri+1]
        @inbounds b0 = row[u+1]
        @inbounds nv = row[u+2] - b0
        if nv >= k - 1  # uniform across the group
            # local adjacency of the out-neighborhood of u
            idx = tid
            while idx < nv * W
                @inbounds bs[ao+idx+1] = UInt64(0)
                idx += nt
            end
            JACC.sync_workgroup()
            # phase 1: row i gets its bits j > i
            ii = tid
            while ii < nv
                @inbounds v = col[b0+ii+1]
                @inbounds a = row[v+1]
                @inbounds ae = row[v+2]
                j = ii + 1
                while a < ae && j < nv
                    @inbounds x = col[a+1]
                    @inbounds y = col[b0+j+1]
                    if x < y
                        a += 1
                    elseif y < x
                        j += 1
                    else
                        @inbounds bs[ao+ii*W+(j>>6)+1] |= UInt64(1) << (j & 63)
                        a += 1
                        j += 1
                    end
                end
                ii += nt
            end
            JACC.sync_workgroup()
            # phase 2: mirror the upper triangle into the lower triangle
            ii = tid
            while ii < nv
                for j in 0:ii-1
                    if ((@inbounds bs[ao+j*W+(ii>>6)+1]) >> (ii & 63)) & 1 != 0
                        @inbounds bs[ao+ii*W+(j>>6)+1] |= UInt64(1) << (j & 63)
                    end
                end
                ii += nt
            end

            # seed the task list with the root node: all local vertices, cs = 1
            cur = l0
            nxt = l1
            ncur = Int64(1)
            if tid == 0
                for w in 0:W-1
                    @inbounds bs[cur+w+1] = w < (nv >> 6) ? typemax(UInt64) :
                        (w == (nv >> 6) ? (UInt64(1) << (nv & 63)) - UInt64(1) : UInt64(0))
                end
                @inbounds bs[cur+W+1] = UInt64(1)
                @inbounds bs[cur+W+2] = UInt64(0)
            end
            JACC.sync_workgroup()

            local_ = UInt64(0)
            while ncur > 0
                if tid == 0
                    @inbounds sh[1] = Int32(0)
                    @inbounds sh[2] = Int32(0)
                end
                JACC.sync_workgroup()
                while true
                    j = Int64((@inbounds JACC.@atomic :monotonic sh[1] += Int32(1)) - Int32(1))
                    j >= ncur && break
                    tr = cur + j * rec
                    @inbounds cs = reinterpret(Int64, bs[tr+W+1])
                    @inbounds np = reinterpret(Int64, bs[tr+W+2])
                    known, ret, nvt, piv = eval_node(bs, tr, cs, np, bs, ao, binom, bstride, k, W)
                    if known
                        local_ += ret
                        continue
                    end
                    handled = false
                    if nvt >= theta
                        # children: the include branch plus one per non-neighbor of
                        # the pivot (the pivot itself is a non-neighbor but is skipped)
                        PAo = ao + piv * W
                        cnt = Int64(0)
                        for w in 0:W-1
                            @inbounds nn = bs[tr+w+1] & ~bs[PAo+w+1]
                            cnt += popc(nn)
                            @inbounds ts[no+w+1] = nn
                        end
                        claim = @inbounds JACC.@atomic :monotonic sh[2] ClaimOp(cap % Int32) (cnt % Int32)
                        if claim.second != claim.first
                            base = Int64(claim.first)
                            c = nxt + base * rec
                            for w in 0:W-1
                                @inbounds bs[c+w+1] = bs[tr+w+1] & bs[PAo+w+1]
                            end
                            @inbounds bs[c+W+1] = (cs + 1) % UInt64
                            @inbounds bs[c+W+2] = (np + 1) % UInt64
                            slot = base + 1
                            for w in 0:W-1
                                @inbounds bits = ts[no+w+1]
                                if w == (piv >> 6)
                                    bits &= ~(UInt64(1) << (piv & 63))
                                end
                                while bits != 0
                                    v = w * 64 + ctz64(bits)
                                    bits &= bits - 1
                                    cc = nxt + slot * rec
                                    fw = v >> 6
                                    for w2 in 0:W-1
                                        mask = w2 < fw ? typemax(UInt64) :
                                               (w2 == fw ? (UInt64(1) << (v & 63)) - UInt64(1) : UInt64(0))
                                        @inbounds bs[cc+w2+1] = bs[tr+w2+1] & bs[ao+v*W+w2+1] & ~(ts[no+w2+1] & mask)
                                    end
                                    @inbounds bs[cc+W+1] = (cs + 1) % UInt64
                                    @inbounds bs[cc+W+2] = np % UInt64
                                    slot += 1
                                end
                            end
                            handled = true
                        end
                    end
                    if !handled
                        for w in 1:W
                            @inbounds ts[so+w] = bs[tr+w]
                        end
                        local_ += dfs_subtree(ts, so, no, facc, fint, fo, cs, np, bs, ao, binom,
                                              bstride, k, W, D, err)
                    end
                end
                JACC.sync_workgroup()
                ncount = Int64(@inbounds sh[2])
                JACC.sync_workgroup()
                cur, nxt = nxt, cur
                ncur = ncount
            end
            # the original sums local into __shared__ s_sum, then work item 0
            # into a per-block total added to *total at the end: here each work
            # item adds its nonzero count to *total directly (exact integer sum;
            # keeps the kernel at 126 registers, 2 groups per SM, vs 136 and 1)
            if local_ != 0
                @inbounds JACC.@atomic :monotonic total[1] += local_
            end
        end
        ri += grid
    end
    return nothing
end

# ---------------------------------------------------------------- main

function main(args)
    if length(args) != 4
        @printf("Usage: %s <log2 of vertex count> <edge factor> <clique size k> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    scale = something(tryparse(Int, args[1]), 0)
    edge_factor = something(tryparse(Int, args[2]), 0)
    k = something(tryparse(Int, args[3]), 0)
    repeat = something(tryparse(Int, args[4]), 0)
    if scale < 1 || scale > 30 || edge_factor < 1 || k < 3 || k > 64 || repeat < 1
        println("Invalid arguments")
        exit(1)
    end

    g = build_dag(scale, edge_factor, 123)
    @printf("Graph: %d vertices, %d undirected edges, max out-degree %d\n", g.n, g.m, g.max_out)
    @printf("Clique size k = %d\n", k)

    expected = count_kcliques_reference(g, k)

    n_max = max(g.max_out, Int64(1))
    W = (n_max + 63) ÷ 64
    D = n_max + k + 4  # frame-stack depth bound
    bstride = k + 1
    binom_host = make_binomial_table(n_max + 2, bstride)

    block = kBlock
    cap = kTaskCap
    theta = kTheta
    grid = min(g.n, kMaxBlocks)
    T = grid * block
    rec = W + 2
    words_block = n_max * W + 2 * cap * rec
    words_thread = 2 * D * W
    @printf("Scratch: %.2f MB\n", (grid * words_block * 8 + T * words_thread * 8 + T * D * FRAME_BYTES) / (1 << 20))

    d_row = JACC.array(g.row)
    d_col = JACC.array(g.m > 0 ? g.col : zeros(Int64, 1))
    # process the roots with the largest out-neighborhoods first (stable)
    order = sort(collect(Int64(0):g.n-1); by = v -> g.row[v+2] - g.row[v+1], rev = true, alg = MergeSort)
    d_order = JACC.array(order)
    d_binom = JACC.array(binom_host)
    d_block_scratch = JACC.array(UInt64, grid * words_block)
    d_thread_scratch = JACC.array(UInt64, T * words_thread)
    d_facc = JACC.array(UInt64, T * D)
    d_fint = JACC.array(Int32, 4 * T * D)
    d_total = JACC.zeros(UInt64, 1)
    d_err = JACC.zeros(Int32, 1)

    launch() = JACC.parallel_for(range = T, f = kclique_kernel, threads = block,
        args = (ZeroTemplate(), g.n, n_max, grid, d_row, d_col, d_binom, Int32(bstride), Int32(k),
                Int32(W), D, Int32(cap), Int32(theta), d_block_scratch, d_thread_scratch, d_facc, d_fint,
                d_order, d_total, d_err),
        sync = false, shmem_size = 2 * sizeof(Int32))

    for _ in 1:kWarmup  # warm-up launches (not timed)
        launch()
    end
    JACC.synchronize()

    total_ms = 0.0
    result = UInt64(0)
    for _ in 1:repeat
        fill!(d_total, UInt64(0))
        fill!(d_err, Int32(0))
        total_ms += elapsed_ns(launch) * 1e-6
        result = Array(d_total)[1]
        if Array(d_err)[1] != 0
            println("Frame stack overflow (internal error)")
            exit(1)
        end
    end

    @printf("Average execution time of the fast solve: %f (ms)\n", total_ms / repeat)
    @printf("Number of %d-cliques: %u (reference: %u)\n", k, result, expected)
    ok = result == expected
    println(ok ? "PASS" : "FAIL")
    ok || exit(1)
end

main(ARGS)
