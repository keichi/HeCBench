# rewrite.cu / rewrite.h: 4-input cut enumeration, library-based pre-evaluation and
# sub-graph replacement on the device; choice and re-ordering on the host (CPUSolver).

const RW_BLOCK_SIZE = 64
const RW_RATIO = 2.3
const CUT_SET_SIZE = Int32(8)
const RW_TABLE_SIZE = Int32(8)
const LARGE_BLOCK_SIZE = 512
const NMATCH = Int32(54)
const MFFC_STACK = Int32(16)

# 0-based view of a host vector (the C arrays)
struct ZV{T}
    v::Vector{T}
end
@inline Base.getindex(z::ZV, i::Integer) = z.v[i + 1]
@inline Base.setindex!(z::ZV, x, i::Integer) = (z.v[i + 1] = x)

struct Cut
    sign::UInt32
    l0::Int32
    l1::Int32
    l2::Int32
    l3::Int32
    tt::UInt32
    value::UInt32
    nLeaves::Int32
    used::Int32
end
const CUT0 = Cut(0, 0, 0, 0, 0, 0, 0, 0, 0)
@inline leaf(c::Cut, i) = i == 0 ? c.l0 : i == 1 ? c.l1 : i == 2 ? c.l2 : c.l3
@inline setleaf(c::Cut, i, v::Int32) = Cut(c.sign, i == 0 ? v : c.l0, i == 1 ? v : c.l1, i == 2 ? v : c.l2,
                                           i == 3 ? v : c.l3, c.tt, c.value, c.nLeaves, c.used)
@inline withused(c::Cut, u) = Cut(c.sign, c.l0, c.l1, c.l2, c.l3, c.tt, c.value, c.nLeaves, Int32(u))
@inline withtt(c::Cut, t) = Cut(c.sign, c.l0, c.l1, c.l2, c.l3, UInt32(t) & 0xffff, c.value, c.nLeaves, c.used)
@inline withvalue(c::Cut, v) = Cut(c.sign, c.l0, c.l1, c.l2, c.l3, c.tt, reinterpret(UInt32, Int32(v)) & 0x7ff, c.nLeaves, c.used)
@inline withnleaves(c::Cut, n) = Cut(c.sign, c.l0, c.l1, c.l2, c.l3, c.tt, c.value, Int32(n) & Int32(15), c.used)
@inline withsign(c::Cut, s) = Cut(UInt32(s), c.l0, c.l1, c.l2, c.l3, c.tt, c.value, c.nLeaves, c.used)

# ---------------- library (rewrite_library.inc) ----------------
const LIB_CACHE = Ref{Any}(nothing)
function read_library()
    LIB_CACHE[] === nothing || return LIB_CACHE[]
    txt = read(joinpath(@__DIR__, "..", "logic-rewrite-cuda", "rewrite_library.inc"), String)
    body = txt[findfirst('{', txt) + 1:findlast('}', txt) - 1]
    L = parse.(Int32, split(body, ','))
    cur = 1
    take(n) = (r = L[cur:cur + n - 1]; cur += n; r)
    pPhases = take(1 << 16)
    pPerms = take(1 << 16)
    pPerms4 = take(24 * 4)
    pMap = take(1 << 16)
    nNodes = take(222)
    nSubgr = take(222)
    f0 = zeros(Int32, 222 * 60); f1 = zeros(Int32, 222 * 60)
    c0 = zeros(Int32, 222 * 60); c1 = zeros(Int32, 222 * 60)
    pSubgr = zeros(Int32, 222 * 20)
    for cls in 0:221
        for i in 0:nNodes[cls + 1] - 1
            f0[cls * 60 + i + 1] = L[cur]; f1[cls * 60 + i + 1] = L[cur + 1]
            c0[cls * 60 + i + 1] = L[cur + 2]; c1[cls * 60 + i + 1] = L[cur + 3]
            cur += 4
        end
        for j in 0:nSubgr[cls + 1] - 1
            pSubgr[cls * 20 + j + 1] = L[cur]; cur += 1
        end
    end
    host = (pPhases = pPhases, pPerms = pPerms, pPerms4 = pPerms4, pMap = pMap, nNodes = nNodes, nSubgr = nSubgr,
            pSubgr = pSubgr, fanin0 = f0, fanin1 = f1, isC0 = c0, isC1 = c1)
    dev = map(todev, host)
    LIB_CACHE[] = dev
    return dev
end

# ---------------- device kernels ----------------
@inline function CutFindValue(c::Cut, nRef)
    value = Int32(0); nOnes = Int32(0)
    for i in Int32(0):c.nLeaves - Int32(1)
        r = @inbounds nRef[leaf(c, i) + 1]
        value += r
        nOnes += r == 1 ? Int32(1) : Int32(0)
    end
    c.nLeaves < 2 && return Int32(1001)
    value > 1000 && (value = Int32(1000))
    nOnes > 3 && (value = Int32(5) - nOnes)
    return value
end

@inline cutidx(id, j) = id * CUT_SET_SIZE + j + Int32(1)

@inline function k_Inputs(i, nRef, cuts)
    idx = Int32(i)
    c = Cut(UInt32(1) << (idx & Int32(31)), idx, 0, 0, 0, 0xAAAA, 0, 1, 1)
    @inbounds cuts[cutidx(idx, 0)] = withvalue(c, CutFindValue(c, nRef))
    nothing
end

@inline function FindCut(idx::Int32, cuts)
    @inbounds begin
        for i in Int32(0):CUT_SET_SIZE - Int32(1)
            cuts[cutidx(idx, i)].used == 0 && return i
        end
        ans = Int32(-1)
        for i in Int32(0):CUT_SET_SIZE - Int32(1)
            c = cuts[cutidx(idx, i)]
            if c.nLeaves > 2 && (ans == -1 || c.value < cuts[cutidx(idx, ans)].value)
                ans = i
            end
        end
        if ans == -1
            for i in Int32(0):CUT_SET_SIZE - Int32(1)
                c = cuts[cutidx(idx, i)]
                if c.nLeaves == 2 && (ans == -1 || c.value < cuts[cutidx(idx, ans)].value)
                    ans = i
                end
            end
        end
        if ans == -1
            for i in Int32(0):CUT_SET_SIZE - Int32(1)
                c = cuts[cutidx(idx, i)]
                if c.nLeaves < 2 && (ans == -1 || c.value < cuts[cutidx(idx, ans)].value)
                    ans = i
                end
            end
        end
        k = cutidx(idx, ans)
        cuts[k] = withused(cuts[k], 0)
    end
    return ans
end

# MergeCutOrdered(a, b) with a.nLeaves >= b.nLeaves; returns (ok, merged leaves...)
@inline function MergeCutOrdered(a::Cut, b::Cut)
    o0 = Int32(0); o1 = Int32(0); o2 = Int32(0); o3 = Int32(0)
    i = Int32(0); k = Int32(0); c = Int32(0)
    while c < 4
        if k == b.nLeaves
            if i == a.nLeaves
                return (true, c, o0, o1, o2, o3)
            end
            v = leaf(a, i); i += Int32(1)
        elseif i == a.nLeaves
            v = leaf(b, k); k += Int32(1)
        else
            la = leaf(a, i); lb = leaf(b, k)
            if la < lb
                v = la; i += Int32(1)
            elseif la > lb
                v = lb; k += Int32(1)
            else
                v = la; i += Int32(1); k += Int32(1)
            end
        end
        c == 0 ? (o0 = v) : c == 1 ? (o1 = v) : c == 2 ? (o2 = v) : (o3 = v)
        c += Int32(1)
    end
    (i < a.nLeaves || k < b.nLeaves) && return (false, c, o0, o1, o2, o3)
    return (true, c, o0, o1, o2, o3)
end

@inline function CutDominance(a::Cut, b::Cut)
    for i in Int32(0):a.nLeaves - Int32(1)
        ok = false
        for j in Int32(0):b.nLeaves - Int32(1)
            leaf(b, j) == leaf(a, i) && (ok = true)
        end
        ok || return false
    end
    return true
end

# CutFilter on the cuts of node idx; returns 1 if cut id is dominated (and drops it)
@inline function CutFilter(cuts, idx::Int32, id::Int32)
    @inbounds for i in Int32(0):CUT_SET_SIZE - Int32(1)
        i == id && continue
        ci = cuts[cutidx(idx, i)]
        ci.used == 0 && continue
        cid = cuts[cutidx(idx, id)]
        if ci.nLeaves > cid.nLeaves
            (ci.sign & cid.sign) != cid.sign && continue
            if CutDominance(cid, ci)
                cuts[cutidx(idx, i)] = withused(ci, 0)
            end
        else
            (ci.sign & cid.sign) != ci.sign && continue
            if CutDominance(ci, cid)
                cuts[cutidx(idx, id)] = withused(cid, 0)
                return true
            end
        end
    end
    return false
end

@inline function CutTruthPhase(x::Cut, cut::Cut)
    phase = Int32(0)
    for i in Int32(0):cut.nLeaves - Int32(1)
        for j in Int32(0):x.nLeaves - Int32(1)
            leaf(x, j) == leaf(cut, i) && (phase |= Int32(1) << i)
        end
    end
    return phase
end

@inline function SwapAdjacentVars(u::UInt32, iVar)
    iVar == 0 && return (u & 0x99999999) | ((u & 0x22222222) << 1) | ((u & 0x44444444) >> 1)
    iVar == 1 && return (u & 0xC3C3C3C3) | ((u & 0x0C0C0C0C) << 2) | ((u & 0x30303030) >> 2)
    iVar == 2 && return (u & 0xF00FF00F) | ((u & 0x00F000F0) << 4) | ((u & 0x0F000F00) >> 4)
    return UInt32(0)
end

@inline function CutTruthStretch(tt::UInt32, nVar, phase)
    Var = Int32(nVar) - Int32(1)
    for i in Int32(3):Int32(-1):Int32(0)
        if (phase >> i) & 1 != 0
            k = Var
            while k < i
                tt = SwapAdjacentVars(tt, k)
                k += Int32(1)
            end
            Var -= Int32(1)
        end
    end
    return tt
end

@inline function CutTruthShrink(u::UInt32, phase)
    Var = Int32(0)
    for i in Int32(0):Int32(3)
        if phase & (Int32(1) << i) != 0
            k = i - Int32(1)
            while k >= Var
                u = SwapAdjacentVars(u, k)
                k -= Int32(1)
            end
            Var += Int32(1)
        end
    end
    return u
end

@inline function MinimizeCutSupport(c::Cut)
    phase = Int32(0)
    truth = c.tt & 0xFFFF
    nLeaves = c.nLeaves
    for i in Int32(0):c.nLeaves - Int32(1)
        m0 = i == 0 ? 0x5555 : i == 1 ? 0x3333 : i == 2 ? 0x0F0F : 0x00FF
        m1 = i == 0 ? 0xAAAA : i == 1 ? 0xCCCC : i == 2 ? 0xF0F0 : 0xFF00
        if (truth & UInt32(m0)) == ((truth & UInt32(m1)) >> (Int32(1) << i))
            nLeaves -= Int32(1)
        else
            phase |= Int32(1) << i
        end
    end
    nLeaves == c.nLeaves && return (false, c)
    truth = CutTruthShrink(truth, phase)
    sign = UInt32(0)
    nc = withtt(c, truth & 0xFFFF)
    k = Int32(0)
    for i in Int32(0):c.nLeaves - Int32(1)
        if (phase >> i) & 1 != 0
            l = leaf(c, i)
            nc = setleaf(nc, k, l)
            k += Int32(1)
            sign |= UInt32(1) << (Int32(31) & l)
        end
    end
    nc = withnleaves(withsign(nc, sign), nLeaves)
    return (true, nc)
end

@inline function k_CutEnumerate(i, fanin0, fanin1, isC0, isC1, nRef, cuts, delta)
    idx = Int32(i) + delta
    @inbounds begin
        c = Cut(UInt32(1) << (idx & Int32(31)), idx, 0, 0, 0, 0xAAAA, 0, 1, 1)
        cuts[cutidx(idx, 0)] = withvalue(c, CutFindValue(c, nRef))
        in0 = fanin0[idx + 1]; in1 = fanin1[idx + 1]
        cC0 = isC0[idx + 1]; cC1 = isC1[idx + 1]
        for ii in Int32(0):CUT_SET_SIZE - Int32(1)
            cuts[cutidx(in0, ii)].used == 1 || continue
            for jj in Int32(0):CUT_SET_SIZE - Int32(1)
                cuts[cutidx(in1, jj)].used == 1 || continue
                a = cuts[cutidx(in0, ii)]; b = cuts[cutidx(in1, jj)]
                count_ones(a.sign | b.sign) > 4 && continue
                cutId = FindCut(idx, cuts)
                ok, nl, o0, o1, o2, o3 = a.nLeaves >= b.nLeaves ? MergeCutOrdered(a, b) : MergeCutOrdered(b, a)
                ok || continue
                k = cutidx(idx, cutId)
                old = cuts[k]
                cuts[k] = Cut(a.sign | b.sign, o0, o1, o2, o3, old.tt, old.value, nl, 1)
                CutFilter(cuts, idx, cutId) && continue
                cn = cuts[k]
                tt0 = cC0 != 0 ? ~a.tt : a.tt
                tt1 = cC1 != 0 ? ~b.tt : b.tt
                tt0 = CutTruthStretch(tt0, a.nLeaves, CutTruthPhase(a, cn))
                tt1 = CutTruthStretch(tt1, b.nLeaves, CutTruthPhase(b, cn))
                cn = withtt(cn, 0xFFFF & (tt0 & tt1))
                cuts[k] = cn
                changed, cm = MinimizeCutSupport(cn)
                if changed
                    cuts[k] = cm
                    CutFilter(cuts, idx, cutId)
                end
                cn = cuts[k]
                cuts[k] = withvalue(cn, CutFindValue(cn, nRef))
                cn.nLeaves < 2 && return nothing
            end
        end
    end
    nothing
end

# Decrease / IsDeleted on the per-thread table (tableId/tableNum in scratch)
@inline function Decrease(id::Int32, c::Cut, tSize::Int32, tId, tNum, base::Int32, stride::Int32, nRef)
    for i in Int32(0):c.nLeaves - Int32(1)
        id == leaf(c, i) && return (Int32(1), tSize)
    end
    @inbounds for i in Int32(0):tSize - Int32(1)
        if tId[base + i * stride] == id
            v = tNum[base + i * stride] - Int32(1)
            tNum[base + i * stride] = v
            return (v, tSize)
        end
    end
    tSize == RW_TABLE_SIZE && return (Int32(1), tSize)
    @inbounds r = nRef[id + 1] - Int32(1)
    @inbounds tId[base + tSize * stride] = id
    @inbounds tNum[base + tSize * stride] = r
    return (r, tSize + Int32(1))
end
@inline function IsDeleted(id::Int32, tSize::Int32, tId, tNum, base::Int32, stride::Int32)
    @inbounds for i in Int32(0):tSize - Int32(1)
        tId[base + i * stride] == id && return tNum[base + i * stride] == 0
    end
    return false
end

# CalcMFFC (recursive in CUDA) with an explicit stack of node*4 + state
@inline function CalcMFFC(root::Int32, c::Cut, fanin0, fanin1, tId, tNum, stk, base::Int32, stride::Int32, nRef)
    tSize = Int32(0)
    ans = Int32(0)
    top = Int32(0)
    @inbounds stk[base] = root << 2
    @inbounds while top >= 0
        e = stk[base + top * stride]
        cur = e >> 2; st = e & Int32(3)
        if st == 0
            ans += Int32(1)
            stk[base + top * stride] = (cur << 2) | Int32(1)
            f = fanin0[cur + 1]
            r, tSize = Decrease(f, c, tSize, tId, tNum, base, stride, nRef)
            if r == 0
                top += Int32(1)
                stk[base + top * stride] = f << 2
            end
        elseif st == 1
            stk[base + top * stride] = (cur << 2) | Int32(2)
            f = fanin1[cur + 1]
            r, tSize = Decrease(f, c, tSize, tId, tNum, base, stride, nRef)
            if r == 0
                top += Int32(1)
                stk[base + top * stride] = f << 2
            end
        else
            top -= Int32(1)
        end
    end
    return (ans, tSize)
end

@inline function rw_hashkey(in0::Int32, in1::Int32, C0::Int32, C1::Int32, P::UInt64)
    key = UInt64(0)
    key ⊻= reinterpret(UInt64, Int64(in0 * Int32(7937)))
    key ⊻= reinterpret(UInt64, Int64(in1 * Int32(2971)))
    key ⊻= reinterpret(UInt64, Int64(C0 * Int32(911)))
    key ⊻= reinterpret(UInt64, Int64(C1 * Int32(353)))
    return (key % P) % Int32
end

# Original-graph table: CUDA returns the first match in a chain whose order depends on
# atomicCAS timing; with duplicate keys the smallest node id is returned here.
@inline function TableLookupMin(in0::Int32, in1::Int32, C0::Int32, C1::Int32, tval, tnext, fanin0, fanin1, isC0, isC1, P::UInt64)
    if in0 > in1
        in0, in1 = in1, in0
        C0, C1 = C1, C0
    end
    key = rw_hashkey(in0, in1, C0, C1, P)
    best = Int32(-1)
    @inbounds cur = tnext[key + 1]
    @inbounds while cur != -1
        val = tval[cur + 1]
        if fanin0[val + 1] == in0 && fanin1[val + 1] == in1 && isC0[val + 1] == C0 && isC1[val + 1] == C1
            (best == -1 || val < best) && (best = val)
        end
        cur = tnext[cur + 1]
    end
    return best
end

# Table of new nodes: first match in insertion (chain) order, as in CUDA.
@inline function TableLookupFirst(in0::Int32, in1::Int32, C0::Int32, C1::Int32, tval, tnext, fanin0, fanin1, isC0, isC1, P::UInt64)
    if in0 > in1
        in0, in1 = in1, in0
        C0, C1 = C1, C0
    end
    key = rw_hashkey(in0, in1, C0, C1, P)
    @inbounds cur = tnext[key + 1]
    @inbounds while cur != -1
        val = tval[cur + 1]
        if fanin0[val + 1] == in0 && fanin1[val + 1] == in1 && isC0[val + 1] == C0 && isC1[val + 1] == C1
            return val
        end
        cur = tnext[cur + 1]
    end
    return Int32(-1)
end

@inline function TableInsert(in0::Int32, in1::Int32, C0::Int32, C1::Int32, tval, tnext, idx::Int32, offset::Int32, P::UInt64)
    index = idx - offset - Int32(1)
    key = rw_hashkey(in0, in1, C0, C1, P)
    Pi = Int32(P)
    @inbounds tval[Pi + index + 1] = idx
    while true
        res = (JACC.@atomic :monotonic tnext[key + 1] CompareSwap{Int32}(Int32(-1)) (Pi + index)).first
        res == -1 && break
        key = res
    end
    nothing
end

@inline function k_BuildHashTable(i, tval, tnext, fanin0, fanin1, isC0, isC1, P)
    index = Int32(i) - Int32(1)
    id = index + Int32(1)
    @inbounds begin
        (fanin0[id + 1] == 0 && fanin1[id + 1] == 0) && return nothing
        key = rw_hashkey(fanin0[id + 1], fanin1[id + 1], isC0[id + 1], isC1[id + 1], P)
        Pi = Int32(P)
        tval[Pi + index + 1] = id
        while true
            res = (JACC.@atomic :monotonic tnext[key + 1] CompareSwap{Int32}(Int32(-1)) (Pi + index)).first
            res == -1 && break
            key = res
        end
    end
    nothing
end

# match[] / matchLevel[] scratch: element j of item id at j * stride + id
@inline function k_EvaluateNode(i, sz, bestout, fanin0, fanin1, isC0, isC1, nodeLevels, cuts, selectedCuts, nRef,
                                lib, tval, tnext, P, fUseZeros, match, matchLevel, tId, tNum, stk)
    id = Int32(i)
    stride = sz
    base = id
    reduction = Int32(-1); bestLevel = Int32(99999999); bestCut = Int32(-1); bestOut = Int32(0)
    @inbounds for ci in Int32(0):CUT_SET_SIZE - Int32(1)
        k = cutidx(id, ci)
        c = cuts[k]
        (c.used == 0 || c.nLeaves < 3) && continue
        nleaves = c.nLeaves
        if nleaves == 3
            c = withnleaves(setleaf(c, 3, Int32(0)), 4)
            cuts[k] = c
        end
        saved, tSize = CalcMFFC(id, c, fanin0, fanin1, tId, tNum, stk, base, stride, nRef)
        tt = c.tt
        uPhase = lib.pPhases[tt + 1]
        Class = lib.pMap[tt + 1]
        perm = lib.pPerms[tt + 1]
        for j in Int32(0):NMATCH - Int32(1)
            match[j * stride + base] = Int32(-1)
            matchLevel[j * stride + base] = Int32(-1)
        end
        isC = UInt64(0)
        for j in Int32(0):Int32(3)
            mj = leaf(c, lib.pPerms4[perm * 4 + j + 1])
            match[j * stride + base] = mj
            matchLevel[j * stride + base] = nodeLevels[mj + 1]
            if (uPhase >> j) & 1 != 0
                isC |= UInt64(1) << j
            end
        end
        nN = lib.nNodes[Class + 1]
        for j in Int32(0):nN - Int32(1)
            num = j + Int32(4)
            in0 = lib.fanin0[Class * 60 + j + 1]; in1 = lib.fanin1[Class * 60 + j + 1]
            ml0 = matchLevel[in0 * stride + base]; ml1 = matchLevel[in1 * stride + base]
            matchLevel[num * stride + base] = Int32(1) + max(ml0, ml1)
            m0 = match[in0 * stride + base]; m1 = match[in1 * stride + base]
            (m0 == -1 || m1 == -1 || m0 == id || m1 == id) && continue
            nodeId = TableLookupMin(m0, m1, Int32((isC >> in0) & 1) ⊻ lib.isC0[Class * 60 + j + 1],
                                    Int32((isC >> in1) & 1) ⊻ lib.isC1[Class * 60 + j + 1], tval, tnext,
                                    fanin0, fanin1, isC0, isC1, P)
            if nodeId != -1 && !IsDeleted(nodeId, tSize, tId, tNum, base, stride)
                match[num * stride + base] = nodeId
                matchLevel[num * stride + base] = nodeLevels[nodeId + 1]
            end
        end
        nS = lib.nSubgr[Class + 1]
        for out in Int32(0):nS - Int32(1)
            rt = lib.pSubgr[Class * 20 + out + 1]
            match[rt * stride + base] == id && continue
            # Eval(rt): nodes reachable from rt through unmatched nodes, marked with curId
            curId = -out - Int32(2)
            reach = UInt64(1) << rt
            nodesAdded = Int32(0)
            j = rt
            while j >= 4
                if (reach >> j) & 1 != 0
                    mj = match[j * stride + base]
                    if !(mj > -1) && mj != curId
                        match[j * stride + base] = curId
                        nodesAdded += Int32(1)
                        reach |= UInt64(1) << lib.fanin0[Class * 60 + j - 4 + 1]
                        reach |= UInt64(1) << lib.fanin1[Class * 60 + j - 4 + 1]
                    end
                end
                j -= Int32(1)
            end
            rtLevel = matchLevel[rt * stride + base]
            d = saved - nodesAdded
            (d < 0 || (d == 0 && fUseZeros == 0)) && continue
            (d < reduction || (d == reduction && rtLevel >= bestLevel)) && continue
            reduction = d
            bestLevel = rtLevel
            bestCut = ci
            bestOut = out
        end
        if nleaves == 3
            cuts[k] = withnleaves(cuts[k], nleaves)
        end
    end
    @inbounds if bestCut != -1
        selectedCuts[id + 1] = withused(cuts[cutidx(id, bestCut)], 1)
        bestout[id + 1] = bestOut
    else
        selectedCuts[id + 1] = withused(selectedCuts[id + 1], 0)
    end
    nothing
end

@inline function k_ReplaceSubgr(i, sz, off, bestout, fanin0, fanin1, isC0, isC1, selectedCuts, lib, tval, tnext, nval, nnext, P,
                                phase, replace, Ncnt, match)
    id = Int32(i)
    stride = sz
    base = id
    @inbounds begin
        c = selectedCuts[id + 1]
        (c.used == 0 || c.nLeaves < 3) && return nothing
        if c.nLeaves == 3
            c = withnleaves(setleaf(c, 3, Int32(0)), 4)
        end
        tt = c.tt
        uPhase = lib.pPhases[tt + 1]
        Class = lib.pMap[tt + 1]
        perm = lib.pPerms[tt + 1]
        for j in Int32(0):NMATCH - Int32(1)
            match[j * stride + base] = Int32(-1)
        end
        isC = UInt64(0)
        for j in Int32(0):Int32(3)
            match[j * stride + base] = leaf(c, lib.pPerms4[perm * 4 + j + 1])
            if (uPhase >> j) & 1 != 0
                isC |= UInt64(1) << j
            end
        end
        rt = lib.pSubgr[Class * 20 + bestout[id + 1] + 1]
        used = UInt64(1) << rt
        j = rt
        while j >= 4
            if (used >> j) & 1 != 0
                used |= UInt64(1) << lib.fanin0[Class * 60 + j - 4 + 1]
                used |= UInt64(1) << lib.fanin1[Class * 60 + j - 4 + 1]
            end
            j -= Int32(1)
        end
        nN = lib.nNodes[Class + 1]
        for j in Int32(0):nN - Int32(1)
            (used >> (j + 4)) & 1 != 0 || continue
            num = j + Int32(4)
            in0 = lib.fanin0[Class * 60 + j + 1]; in1 = lib.fanin1[Class * 60 + j + 1]
            m0 = match[in0 * stride + base]; m1 = match[in1 * stride + base]
            (m0 == -1 || m1 == -1) && continue
            nodeId = TableLookupMin(m0, m1, Int32((isC >> in0) & 1) ⊻ lib.isC0[Class * 60 + j + 1],
                                    Int32((isC >> in1) & 1) ⊻ lib.isC1[Class * 60 + j + 1], tval, tnext,
                                    fanin0, fanin1, isC0, isC1, P)
            nodeId != -1 && (match[num * stride + base] = nodeId)
        end
        match[rt * stride + base] == id && return nothing
        # BuildSubgr(rt): create the unmatched nodes reachable from rt through unmatched
        # nodes, fanins before fanouts (lib nodes are topologically numbered)
        need = UInt64(0)
        if match[rt * stride + base] == -1
            need = UInt64(1) << rt
        end
        j = rt
        while j >= 4
            if (need >> j) & 1 != 0
                f = lib.fanin0[Class * 60 + j - 4 + 1]
                match[f * stride + base] == -1 && (need |= UInt64(1) << f)
                f = lib.fanin1[Class * 60 + j - 4 + 1]
                match[f * stride + base] == -1 && (need |= UInt64(1) << f)
            end
            j -= Int32(1)
        end
        for cur in Int32(4):rt
            (need >> cur) & 1 != 0 || continue
            in0 = lib.fanin0[Class * 60 + cur - 4 + 1]; in1 = lib.fanin1[Class * 60 + cur - 4 + 1]
            node = (JACC.@atomic :monotonic Ncnt[1] += Int32(1))
            a0 = match[in0 * stride + base]; a1 = match[in1 * stride + base]
            c0 = lib.isC0[Class * 60 + cur - 4 + 1] ⊻ Int32((isC >> in0) & 1)
            c1 = lib.isC1[Class * 60 + cur - 4 + 1] ⊻ Int32((isC >> in1) & 1)
            phase[node + 1] = (phase[a0 + 1] ⊻ c0) & (phase[a1 + 1] ⊻ c1)
            if a0 > a1
                a0, a1 = a1, a0
                c0, c1 = c1, c0
            end
            fanin0[node + 1] = a0; fanin1[node + 1] = a1
            isC0[node + 1] = c0; isC1[node + 1] = c1
            TableInsert(a0, a1, c0, c1, nval, nnext, node, off, P)
            actual = TableLookupFirst(a0, a1, c0, c1, nval, nnext, fanin0, fanin1, isC0, isC1, P)
            if actual != node
                fanin0[node + 1] = Int32(-1); fanin1[node + 1] = Int32(-1)
                match[cur * stride + base] = actual
            else
                match[cur * stride + base] = node
            end
        end
        mr = match[rt * stride + base]
        replace[id + 1] = mr * Int32(2) + (phase[mr + 1] ⊻ phase[id + 1])
    end
    nothing
end

@inline function k_Convert(i, fanin, isC)
    @inbounds isC[i] = fanin[i] & Int32(1)
    @inbounds fanin[i] >>= 1
    nothing
end
@inline function k_Revert(i, fanin, isC)
    @inbounds fanin[i] = (fanin[i] << 1) + isC[i]
    nothing
end

function IsPrime(n)
    i = 2
    while i * i <= n
        n % i == 0 && return false
        i += 1
    end
    return true
end
GetPrime(n) = (while !IsPrime(n); n += 1; end; n)

# ---------------- host solver ----------------
mutable struct CPUSolver
    n::Int
    numInputs::Int
    numOutputs::Int
    nLevels::Int
    expected::Int
    cap::Int
    fanin0::Vector{Int32}
    fanin1::Vector{Int32}
    ref::Vector{Int32}
    phase::Vector{Int32}
    level::Vector{Int32}
    isDeleted::Vector{Int32}
    bestOut::Vector{Int32}
    order::Vector{Int32}
    output::Vector{Int32}
    temp0::Vector{Int32}
    temp1::Vector{Int32}
    bestCut::Vector{Cut}
    levelCount::Vector{Int}
end
CPUSolver() = CPUSolver(0, 0, 0, -1, 0, 0, Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[],
                        Int32[], Int32[], Int32[], Cut[], Int[])

# The C arrays are 200M-entry `new int[]` blocks: fresh pages read as zero. They are
# grown here on demand and zero-filled the same way.
function ensure_cap!(s::CPUSolver, need::Int)
    need <= s.cap && return
    newcap = max(need, 2 * s.cap)
    for f in (:fanin0, :fanin1, :ref, :phase, :level, :isDeleted, :bestOut, :order, :temp0, :temp1)
        v = getfield(s, f)
        old = length(v)
        resize!(v, newcap)
        fill!(view(v, old + 1:newcap), Int32(0))
    end
    old = length(s.bestCut)
    resize!(s.bestCut, newcap)
    fill!(view(s.bestCut, old + 1:newcap), CUT0)
    s.cap = newcap
end

const ENUM_TIME = Ref(0.0); const EVAL_TIME = Ref(0.0); const REPLACE_TIME = Ref(0.0)
const REORDER_TIME = Ref(0.0); const REDUNDANCY_TIME = Ref(0.0)
const COPYBACK_TIME = Ref(0.0); const REID_TIME = Ref(0.0); const CHOICE_TIME = Ref(0.0)

prt(msg) = @printf("[%6.3f] %s\n", Float32(hrClock() / NS_PER_SEC), msg)

@inline rid(x) = x >> 1
@inline risC(x) = x & Int32(1)

function rw_reset!(s::CPUSolver, nInputs, nOutputs, nTotal, pF0, pF1, pOuts)
    s.cap = 0
    for f in (:fanin0, :fanin1, :ref, :phase, :level, :isDeleted, :bestOut, :order, :temp0, :temp1)
        setfield!(s, f, Int32[])
    end
    s.bestCut = Cut[]
    ensure_cap!(s, ceil(Int, RW_RATIO * (nTotal + 2)) + 16)
    s.output = zeros(Int32, nOutputs)
    nAnds = nTotal - nInputs
    s.numInputs = nInputs; s.numOutputs = nOutputs; s.n = nTotal
    f0 = ZV(s.fanin0); f1 = ZV(s.fanin1)
    for k in 0:nAnds - 1
        t = k + 1 + nInputs
        f0[t] = invertConstTrueFalse(pF0[t + 1])
        f1[t] = invertConstTrueFalse(pF1[t + 1])
    end
    for k in 1:nOutputs
        s.output[k] = invertConstTrueFalse(pOuts[k])
    end
    s.expected = 0
    for k in nInputs + 1:s.n
        (rid(f0[k]) == 0 || rid(f1[k]) == 0) && println("CONSTANT INPUTS FOUND")
    end
    rw_reorder!(s)
end

isRedundant(s, f0, f1, node) = node > s.numInputs && (f0[node] == f1[node] || f0[node] == 1)
function Fanin(s, f0, f1, x)
    c = Int32(0)
    while isRedundant(s, f0, f1, rid(x))
        c ⊻= risC(x)
        x = f1[rid(x)]
    end
    return x ⊻ c
end

function rw_levelcount!(s::CPUSolver)
    level = ZV(s.level); isDel = ZV(s.isDeleted)
    maxLevel = 0
    for k in 1:s.n
        isDel[k] == 0 && (maxLevel = max(maxLevel, level[k]))
    end
    lc = zeros(Int, maxLevel + 1)
    for k in 1:s.n
        isDel[k] == 0 && (lc[level[k] + 1] += 1)
    end
    for k in 2:maxLevel + 1
        lc[k] += lc[k - 1]
    end
    s.levelCount = lc
    s.nLevels = maxLevel
end

function rw_toposort!(s::CPUSolver, root, stack)
    level = ZV(s.level); f0 = ZV(s.fanin0); f1 = ZV(s.fanin1)
    level[root] != -1 && return
    push!(stack, root)
    while !isempty(stack)
        x = stack[end]
        if level[x] != -1
            pop!(stack); continue
        end
        a = rid(f0[x]); b = rid(f1[x])
        if level[a] == -1
            push!(stack, a); continue
        end
        if level[b] == -1
            push!(stack, b); continue
        end
        level[x] = 1 + max(level[a], level[b])
        pop!(stack)
    end
end

function rw_init!(s::CPUSolver)
    n = s.n
    f0 = ZV(s.fanin0); f1 = ZV(s.fanin1); ref = ZV(s.ref); level = ZV(s.level); phase = ZV(s.phase)
    for k in s.numInputs + 1:n
        if f0[k] > f1[k]
            t = f0[k]; f0[k] = f1[k]; f1[k] = t
        end
    end
    fill!(view(s.isDeleted, 1:n + 1), Int32(0))
    fill!(view(s.ref, 1:n + 1), Int32(0))
    for k in s.numInputs + 1:n
        ref[rid(f0[k])] += 1
        ref[rid(f1[k])] += 1
        level[k] = max(level[rid(f0[k])], level[rid(f1[k])]) + 1
        phase[k] = (phase[rid(f0[k])] ⊻ risC(f0[k])) & (phase[rid(f1[k])] ⊻ risC(f1[k]))
    end
    for k in 1:s.numOutputs
        ref[rid(s.output[k])] += 1
    end
end

function rw_reorder!(s::CPUSolver)
    startTime = hrClock()
    n = s.n
    level = ZV(s.level); isDel = ZV(s.isDeleted); order = ZV(s.order)
    f0 = ZV(s.fanin0); f1 = ZV(s.fanin1); t0 = ZV(s.temp0); t1 = ZV(s.temp1)
    for k in 1:n
        level[k] = k <= s.numInputs ? 0 : -1
    end
    startTime2 = hrClock()
    for k in s.numInputs + 1:n
        isDel[k] = 0
    end
    stack = Int32[]
    for k in s.numInputs + 1:n
        isDel[k] == 0 && rw_toposort!(s, k, stack)
    end
    @printf(" *** Topo sort time: %.2f sec\n", (hrClock() - startTime2) / NS_PER_SEC)
    rw_levelcount!(s)
    lc = s.levelCount
    newN = lc[end]
    for k in n:-1:1
        if isDel[k] == 0
            order[k] = lc[level[k] + 1]
            lc[level[k] + 1] -= 1
        end
    end
    for k in s.numInputs + 1:n
        t0[k] = f0[k]; t1[k] = f1[k]
    end
    for k in s.numInputs + 1:n
        isDel[k] == 0 && (f0[order[k]] = order[rid(t0[k])] * Int32(2) + risC(t0[k]))
    end
    for k in s.numInputs + 1:n
        isDel[k] == 0 && (f1[order[k]] = order[rid(t1[k])] * Int32(2) + risC(t1[k]))
    end
    for k in 1:s.numOutputs
        o = s.output[k]
        s.output[k] = order[rid(o)] * Int32(2) + risC(o)
    end
    s.n = newN
    REORDER_TIME[] += hrClock() - startTime
    rw_init!(s)
end

function rw_rewrite!(s::CPUSolver, fUseZeros::Bool)
    s.expected = 0
    n = s.n
    ensure_cap!(s, ceil(Int, RW_RATIO * (n + 2)) + 16)
    # ---- GPUSolver::Init ----
    P = GetPrime(n + 1)
    capN = (trunc(Int, RW_RATIO * (n + 1) * 4)) ÷ 4
    d_fanin0 = JACC.array(Int32, capN); d_fanin1 = JACC.array(Int32, capN)
    d_nRef = JACC.array(Int32, n + 1)
    d_isC0 = JACC.array(Int32, capN); d_isC1 = JACC.array(Int32, capN)
    d_best = JACC.array(Int32, n + 1)
    d_phase = JACC.array(Int32, capN); d_replace = JACC.array(Int32, capN)
    tsz = 2 * n + 1 + P
    d_tval = JACC.array(Int32, tsz); d_tnext = JACC.array(Int32, tsz)
    d_nval = JACC.array(Int32, tsz); d_nnext = JACC.array(Int32, tsz)
    d_sel = JACC.array(Cut, n + 1)
    d_cuts = JACC.array(Cut, CUT_SET_SIZE * (n + 1))

    prt("Rewrite Iteration")
    lib = read_library()
    rw_levelcount!(s)
    lc = s.levelCount

    # ---- EnumerateAndPreEvaluate ----
    nodeLevels = d_phase
    copyto!(nodeLevels, 1, s.level, 1, n + 1)
    copyto!(d_fanin0, 1, s.fanin0, 1, n + 1)
    copyto!(d_fanin1, 1, s.fanin1, 1, n + 1)
    copyto!(d_nRef, 1, s.ref, 1, n + 1)
    fill!(d_tval, Int32(-1)); fill!(d_tnext, Int32(-1))
    fill!(d_cuts, CUT0)
    JACC.synchronize()
    startTime = hrClock()
    launch(n + 1, k_Convert, d_fanin0, d_isC0)
    launch(n + 1, k_Convert, d_fanin1, d_isC1)
    launch(lc[1], k_Inputs, d_nRef, d_cuts)
    for k in 2:length(lc)
        launch(lc[k] - lc[k - 1], k_CutEnumerate, d_fanin0, d_fanin1, d_isC0, d_isC1, d_nRef, d_cuts, Int32(lc[k - 1]);
               threads = LARGE_BLOCK_SIZE)
    end
    JACC.synchronize()
    ENUM_TIME[] += hrClock() - startTime
    startTime = hrClock()
    Pu = UInt64(P)
    launch(n, k_BuildHashTable, d_tval, d_tnext, d_fanin0, d_fanin1, d_isC0, d_isC1, Pu)
    scrM = JACC.array(Int32, NMATCH * (n + 1)); scrL = JACC.array(Int32, NMATCH * (n + 1))
    scrTI = JACC.array(Int32, RW_TABLE_SIZE * (n + 1)); scrTN = JACC.array(Int32, RW_TABLE_SIZE * (n + 1))
    scrS = JACC.array(Int32, MFFC_STACK * (n + 1))
    launch(n, k_EvaluateNode, Int32(n + 1), d_best, d_fanin0, d_fanin1, d_isC0, d_isC1, nodeLevels, d_cuts, d_sel, d_nRef,
           lib, d_tval, d_tnext, Pu, Int32(fUseZeros), scrM, scrL, scrTI, scrTN, scrS; threads = LARGE_BLOCK_SIZE)
    JACC.synchronize()
    EVAL_TIME[] += hrClock() - startTime
    prt("Finished GPU enumeration and pre-evaluation")

    startTime = hrClock()
    # ---- GetResults ----
    copyto!(s.bestOut, 1, d_best, 1, n + 1)
    copyto!(s.bestCut, 1, d_sel, 1, n + 1)
    nn = n
    replace = Vector{Int32}(undef, n + 1)
    # ---- ReplaceSubgraphs ----
    prt("Replacing sub-graphs")
    copyto!(d_phase, 1, s.phase, 1, n + 1)
    fill!(d_replace, Int32(-1))
    fill!(d_nval, Int32(-1)); fill!(d_nnext, Int32(-1))
    Ncnt = todev(Int32[n])
    launch(n, k_ReplaceSubgr, Int32(n + 1), Int32(n), d_best, d_fanin0, d_fanin1, d_isC0, d_isC1, d_sel, lib, d_tval, d_tnext,
           d_nval, d_nnext, Pu, d_phase, d_replace, Ncnt, scrM; threads = RW_BLOCK_SIZE)
    N = Int(getone(Ncnt, 1))
    @printf("N = %d   n = %d   n * RATIO = %d\n", N, n, trunc(Int, RW_RATIO * n))
    launch(N + 1, k_Revert, d_fanin0, d_isC0)
    launch(N + 1, k_Revert, d_fanin1, d_isC1)
    JACC.synchronize()
    st2 = hrClock()
    tempIn0 = tohost(d_fanin0, N + 1)
    tempIn1 = tohost(d_fanin1, N + 1)
    copyto!(replace, 1, d_replace, 1, n + 1)
    COPYBACK_TIME[] += hrClock() - st2
    st2 = hrClock()
    ensure_cap!(s, n + (N - nn) + 16)
    f0 = ZV(s.fanin0); f1 = ZV(s.fanin1)
    mapping = fill(Int32(-1), N + 1)
    nc = Ref(n)
    function rebuild(rId)
        rId <= nn && return Int32(rId)
        mapping[rId + 1] != -1 && return mapping[rId + 1]
        a = tempIn0[rId + 1]; b = tempIn1[rId + 1]
        in0 = rebuild(a ÷ 2) * Int32(2) + (a & Int32(1))
        in1 = rebuild(b ÷ 2) * Int32(2) + (b & Int32(1))
        nc[] += 1
        f0[nc[]] = in0; f1[nc[]] = in1
        mapping[rId + 1] = nc[]
        return Int32(nc[])
    end
    @printf("before rebuild, nn = %d\n", nn)
    rep = ZV(replace)
    for k in 1:nn
        rep[k] == -1 && continue
        rep[k] = rebuild(rep[k] ÷ 2) * Int32(2) + (rep[k] & Int32(1))
    end
    REID_TIME[] += hrClock() - st2
    n = nc[]
    s.n = n
    for a in (d_fanin0, d_fanin1, d_nRef, d_isC0, d_isC1, d_best, d_phase, d_replace, d_tval, d_tnext, d_nval, d_nnext,
              d_sel, d_cuts, scrM, scrL, scrTI, scrTN, scrS, Ncnt)
        finalize(a)
    end
    @printf("after rebuild, n = %d\n", n)

    choiceStartTime = hrClock()
    isDel = ZV(s.isDeleted); ref = ZV(s.ref)
    for k in nn + 1:n
        isDel[k] = 1; ref[k] = 0
    end
    function install(idx)
        if isDel[idx] != 0
            isDel[idx] = 0
            cnt = isRedundant(s, f0, f1, idx) ? 0 : 1
            cnt += install(rid(f0[idx]))
            cnt += install(rid(f1[idx]))
            ref[rid(f0[idx])] += 1
            ref[rid(f1[idx])] += 1
            return cnt
        end
        return 0
    end
    function fastDelete(node)
        node <= s.numInputs && return 0
        in0 = rid(f0[node]); in1 = rid(f1[node])
        ref[in0] -= 1; ref[in1] -= 1
        cnt = isRedundant(s, f0, f1, node) ? 0 : 1
        ref[in0] == 0 && (cnt += fastDelete(in0))
        ref[in1] == 0 && (cnt += fastDelete(in1))
        isDel[node] = 1
        return cnt
    end
    replacedCount = 0; compromisedCount = 0; revertedCount = 0; preEvalRejectCount = 0
    smallCutRejectCount = 0; newIdxRejectCount = 0; replacedPosCount = 0; replacedZeroCount = 0
    for k in s.numInputs + 1:nn
        c = s.bestCut[k + 1]
        newIdx = rid(rep[k])
        if c.used == 0
            preEvalRejectCount += 1; continue
        end
        if c.nLeaves < 3
            smallCutRejectCount += 1; continue
        end
        if newIdx == -1
            newIdxRejectCount += 1; continue
        end
        (newIdx == k || rid(f1[newIdx]) == k) && continue
        if c.nLeaves == 3
            c = withnleaves(setleaf(c, 3, Int32(0)), 4)
            s.bestCut[k + 1] = c
        end
        compromised = false
        for j in 0:c.nLeaves - 1
            isDel[leaf(c, j)] != 0 && (compromised = true)
        end
        if compromised
            compromisedCount += 1; continue
        end
        added = install(newIdx)
        ref[newIdx] += 1
        saved = fastDelete(k)
        ref[newIdx] -= 1
        if saved - added > 0 || (saved == added && fUseZeros)
            replacedCount += 1
            saved - added > 0 ? (replacedPosCount += 1) : (replacedZeroCount += 1)
            s.expected += saved - added
            isDel[k] = 0
            f0[k] = 1
            f1[k] = rep[k]
            ref[0] += 1
            ref[newIdx] += 1
        else
            revertedCount += 1
            install(k)
            ref[k] += 1
            ref[newIdx] == 0 && fastDelete(newIdx)
            ref[k] -= 1
        end
    end
    CHOICE_TIME[] += hrClock() - choiceStartTime
    @printf("successfully replaced %d cones (pos %d, zero %d), reverted %d cones, compromised %d cones, pre-eval rejected %d cones, small cut reject %d cones, new idx reject %d cones\n",
            replacedCount, replacedPosCount, replacedZeroCount, revertedCount, compromisedCount, preEvalRejectCount,
            smallCutRejectCount, newIdxRejectCount)
    REPLACE_TIME[] += hrClock() - startTime
    @printf("after replace, n = %d\n", n)
    prt("Finished eval and replace")
    startTime = hrClock()
    for k in s.numInputs + 1:n
        isDel[k] == 0 || continue
        if !isRedundant(s, f0, f1, k)
            f0[k] = Fanin(s, f0, f1, f0[k])
            f1[k] = Fanin(s, f0, f1, f1[k])
        else
            isDel[k] = 1
        end
    end
    for k in 1:s.numOutputs
        s.output[k] = Fanin(s, f0, f1, s.output[k])
    end
    REDUNDANCY_TIME[] += hrClock() - startTime
    startTime = hrClock()
    rw_reorder!(s)
    prt("Rewrite Iteration Ends")
    @printf("real reduction: %d\n", s.expected)
    @printf("** Total Time breakdown: ENUM %.2f, EVAL %.2f, REPLACE %.2f, REORDER %.2f, REDUNDANCY %.2f\n",
            ENUM_TIME[] / NS_PER_SEC, EVAL_TIME[] / NS_PER_SEC, REPLACE_TIME[] / NS_PER_SEC, REORDER_TIME[] / NS_PER_SEC,
            REDUNDANCY_TIME[] / NS_PER_SEC)
    @printf("** Replace Time breakdown: COPYBACK %.2f, REID %.2f, CHOICE %.2f\n",
            COPYBACK_TIME[] / NS_PER_SEC, REID_TIME[] / NS_PER_SEC, CHOICE_TIME[] / NS_PER_SEC)
    @printf("** CPU sequential time: %.2f sec\n", (REDUNDANCY_TIME[] + CHOICE_TIME[] + (hrClock() - startTime)) / NS_PER_SEC)
    @printf("after rewrite, n = %d\n", s.n)
end

# ---------------- AIGMan::rewrite ----------------
@inline function k_processRwmanFanins(idx, f0, f1, nfo, nPIs)
    nodeId = Int32(idx) + nPIs
    @inbounds begin
        f0[nodeId + 1] < 2 && (f0[nodeId + 1] = Int32(1) - f0[nodeId + 1])
        f1[nodeId + 1] < 2 && (f1[nodeId + 1] = Int32(1) - f1[nodeId + 1])
        JACC.@atomic :monotonic nfo[AigNodeID(f0[nodeId + 1]) + 1] += Int32(1)
        JACC.@atomic :monotonic nfo[AigNodeID(f1[nodeId + 1]) + 1] += Int32(1)
    end
    nothing
end
@inline function k_processRwmanOuts(i, outs, nfo)
    @inbounds begin
        outs[i] < 2 && (outs[i] = Int32(1) - outs[i])
        JACC.@atomic :monotonic nfo[AigNodeID(outs[i]) + 1] += Int32(1)
    end
    nothing
end

function updateFromRewriteManager!(m)
    if !m.prevCmdRewrite
        println("updateFromRewriteManager: previous command is not rewrite. Do not update data from reMan.")
        return
    end
    s = m.rwMan
    clearDevice!(m); clearHost!(m)
    m.nPIs = s.numInputs; m.nPOs = s.numOutputs
    m.nObjs = s.n + 1; m.nNodes = s.n - s.numInputs; m.nLevels = s.nLevels
    allocHost!(m)
    fill!(m.pFanin0, Int32(-1)); fill!(m.pFanin1, Int32(-1))
    # GPU deduplicate (deduplicateMode 2; `rw` always selects it)
    m.d_pFanin0 = todev(s.fanin0[1:m.nObjs])
    m.d_pFanin1 = todev(s.fanin1[1:m.nObjs])
    m.d_pOuts = todev(s.output[1:m.nPOs])
    m.d_pNumFanouts = devfill(Int32, m.nObjs, 0)
    m.deviceAllocated = true
    launch(m.nNodes, k_processRwmanFanins, m.d_pFanin0, m.d_pFanin1, m.d_pNumFanouts, Int32(m.nPIs))
    launch(m.nPOs, k_processRwmanOuts, m.d_pOuts, m.d_pNumFanouts)
    strash!(m, false, false)
end

function rewrite!(m, fUseZeros::Bool, fGPUDeduplicate::Bool)
    fUseZeros && println("rewrite: use zeros activated!")
    if !m.aigCreated
        println("rewrite: AIG is null! ")
        return
    end
    startFullTime = hrClock()
    if m.deviceAllocated
        toHost!(m); clearDevice!(m)
    end
    m.prevCmdRewrite || rw_reset!(m.rwMan, m.nPIs, m.nPOs, m.nObjs - 1, m.pFanin0, m.pFanin1, m.pOuts)
    startAlgTime = hrClock()
    rw_rewrite!(m.rwMan, fUseZeros)
    m.prevAlgTime = hrClock() - startAlgTime
    m.totalAlgTime += m.prevAlgTime
    m.prevCmdRewrite = true
    updateFromRewriteManager!(m)
    @printf("rewrite: after rewrite, nNodes = %d\n", m.nNodes)
    m.prevFullTime = hrClock() - startFullTime
    m.totalFullTime += m.prevFullTime
    @printf("rewrite: alg time %.2f, full time %.2f\n", m.prevAlgTime / NS_PER_SEC, m.prevFullTime / NS_PER_SEC)
end
