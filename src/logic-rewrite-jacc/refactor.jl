# refactor.cu / refactor_mffc.cu / mffc.cuh / truth.cuh / minato_isop.cuh / alg_factor.cuh:
# MFFC-based refactoring (`rf -m`, the variant resyn2 uses).

const RF_MAX_CUT_SIZE = 15
const CUT_TABLE_SIZE = Int32(16)
const RF_STACK_SIZE = Int32(192)
const SUBG_CAP = 256
const HT_LOAD_FACTOR = 0.25
const ISOP_FACTOR_MEM_CAP = 1 << 13

# ---------------- MFFC cut finding (mffc.cuh, linear-search variant) ----------------
@inline function trav_find(trI, base::Int32, n::Int32, id::Int32)
    for j in Int32(0):n - Int32(1)
        @inbounds trI[base + j] == id && return j
    end
    return Int32(-1)
end

@inline function k_recordMFFC(i, vRoots, f0, f1, nfo, lev, cutTab, cutSizes, coneSizes, trI, trR, nPIs, nMaxCut)
    base = (Int32(i) - Int32(1)) * RF_STACK_SIZE + Int32(1)
    @inbounds begin
        rootId = vRoots[i]
        cb = rootId * CUT_TABLE_SIZE + Int32(1)
        ncs = Int32(0)
        trI[base] = rootId; trR[base] = Int32(0)
        tsz = Int32(1)
        fid = AigNodeID(f0[rootId + 1])
        cutTab[cb + ncs] = fid; ncs += Int32(1)
        trI[base + tsz] = fid; trR[base + tsz] = nfo[fid + 1] - Int32(1); tsz += Int32(1)
        fid = AigNodeID(f1[rootId + 1])
        cutTab[cb + ncs] = fid; ncs += Int32(1)
        trI[base + tsz] = fid; trR[base + tsz] = nfo[fid + 1] - Int32(1); tsz += Int32(1)
        coneSize = Int32(1)
        while true
            bestCost = Int32(100); bestId = Int32(-1); bestIdx = Int32(-1)
            for ii in Int32(0):ncs - Int32(1)
                nodeId = cutTab[cb + ii]
                loc = trav_find(trI, base, tsz, nodeId)
                nodeRef = loc == -1 ? Int32(-1) : trR[base + loc]
                if nodeId <= nPIs || nodeRef != 0
                    cost = Int32(999)
                else
                    v0 = trav_find(trI, base, tsz, AigNodeID(f0[nodeId + 1])) != -1
                    v1 = trav_find(trI, base, tsz, AigNodeID(f1[nodeId + 1])) != -1
                    cost = Int32(!v0) + Int32(!v1)
                end
                if bestCost > cost || (bestCost == cost && lev[nodeId + 1] > lev[bestId + 1])
                    bestCost = cost; bestId = nodeId; bestIdx = ii
                end
                bestCost == 0 && break
            end
            bestId == -1 && break
            ncs - Int32(1) + bestCost > nMaxCut && break
            # shortcut: stop growing a cone that would overflow the 192-entry traversal
            # list (CUDA asserts this never happens; asserts are off in Release)
            tsz + Int32(2) > RF_STACK_SIZE && break
            for ii in bestIdx + Int32(1):ncs - Int32(1)
                cutTab[cb + ii - Int32(1)] = cutTab[cb + ii]
            end
            ncs -= Int32(1)
            for k in 0:1
                fid = AigNodeID(k == 0 ? f0[bestId + 1] : f1[bestId + 1])
                loc = trav_find(trI, base, tsz, fid)
                if loc == -1
                    cutTab[cb + ncs] = fid; ncs += Int32(1)
                    loc = tsz
                    trI[base + tsz] = fid; trR[base + tsz] = nfo[fid + 1]; tsz += Int32(1)
                end
                trR[base + loc] -= Int32(1)
            end
            coneSize += Int32(1)
        end
        cutSizes[rootId + 1] = ncs
        coneSizes[rootId + 1] = coneSize
    end
    nothing
end

@inline function k_setStatus(i, vRoots, cutTab, cutSizes, status, nPIs)
    @inbounds begin
        rootId = vRoots[i]
        cb = rootId * CUT_TABLE_SIZE + Int32(1)
        for k in Int32(0):cutSizes[rootId + 1] - Int32(1)
            nodeId = cutTab[cb + k]
            if nodeId > nPIs && cutSizes[nodeId + 1] == -1
                status[nodeId + 1] = Int32(1)
            end
        end
    end
    nothing
end

@inline function k_smallMFFC(i, cutSizes, numSaved)
    @inbounds begin
        v = numSaved[i]
        (v != -1 && v < 2) && (cutSizes[i] = Int32(-1))
    end
    nothing
end

@inline function k_gatherCuts(i, cutTab, roots, cutRanges, cuts)
    @inbounds begin
        s = i == 1 ? Int32(0) : cutRanges[i - 1]
        n = cutRanges[i] - s
        cb = roots[i] * CUT_TABLE_SIZE
        for k in Int32(0):n - Int32(1)
            cuts[s + k + 1] = cutTab[cb + k + 1]
        end
    end
    nothing
end

# ---------------- cut truth tables (getCutTruthTableConsecutive, in two passes) ----------------
# Pass 1: the cone traversal; it also marks the cone nodes. Pass 2 computes the truth
# tables into scratch sized by a prefix sum (CUDA mallocs per warp on the device heap).
@inline function k_coneTrav(i, f0, f1, roots, cuts, cutRanges, vis, stk, sres, nInt, node2cone)
    base = (Int32(i) - Int32(1)) * RF_STACK_SIZE + Int32(1)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        rootId = roots[i]
        s = i == 1 ? Int32(0) : cutRanges[i - 1]
        nVars = cutRanges[i] - s
        vsz = Int32(0)
        for k in Int32(0):nVars - Int32(1)
            vis[base + vsz] = cuts[s + k + 1]; vsz += Int32(1)
        end
        top = Int32(0); rtop = Int32(-1)
        stk[base] = rootId
        while top != -1
            nodeId = stk[base + top]; top -= Int32(1)
            seen = false
            for k in Int32(0):vsz - Int32(1)
                if vis[base + k] == nodeId
                    seen = true; break
                end
            end
            seen && continue
            vis[base + vsz] = nodeId; vsz += Int32(1)
            nodeId != rootId && (node2cone[nodeId + 1] = idx)
            j = rtop; rtop += Int32(1)
            while j >= 0 && sres[base + j] < nodeId
                sres[base + j + Int32(1)] = sres[base + j]
                j -= Int32(1)
            end
            sres[base + j + Int32(1)] = nodeId
            top += Int32(1); stk[base + top] = AigNodeID(f1[nodeId + 1])
            top += Int32(1); stk[base + top] = AigNodeID(f0[nodeId + 1])
        end
        nInt[i] = rtop + Int32(1)
    end
    nothing
end

@inline function k_coneTruth(i, coneOff, f0, f1, cuts, cutRanges, truthRanges, vis, sres, nInt, memOff, mem, elem,
                             nWordsElem, truths)
    c = Int32(i) + coneOff          # 1-based cone
    base = (c - Int32(1)) * RF_STACK_SIZE + Int32(1)
    @inbounds begin
        s = c == 1 ? Int32(0) : cutRanges[c - 1]
        nVars = cutRanges[c] - s
        nWords = TruthWordNum(nVars)
        mb = memOff[i] + Int64(1)
        vsz = Int32(0)
        for k in Int32(0):nVars - Int32(1)
            for w in Int32(0):nWords - Int32(1)
                mem[mb + k * nWords + w] = elem[k * nWordsElem + w + 1]
            end
            vis[base + vsz] = cuts[s + k + 1]; vsz += Int32(1)
        end
        for r in nInt[c] - Int32(1):Int32(-1):Int32(0)
            nodeId = sres[base + r]
            l0 = f0[nodeId + 1]; l1 = f1[nodeId + 1]
            i0 = AigNodeID(l0); i1 = AigNodeID(l1)
            t0 = Int32(-1); t1 = Int32(-1)
            for k in Int32(0):vsz - Int32(1)
                if vis[base + k] == i0
                    t0 = k; break
                end
            end
            for k in Int32(0):vsz - Int32(1)
                if vis[base + k] == i1
                    t1 = k; break
                end
            end
            m0 = AigNodeIsComplement(l0) != 0 ? typemax(UInt32) : UInt32(0)
            m1 = AigNodeIsComplement(l1) != 0 ? typemax(UInt32) : UInt32(0)
            for w in Int32(0):nWords - Int32(1)
                mem[mb + vsz * nWords + w] = (mem[mb + t0 * nWords + w] ⊻ m0) & (mem[mb + t1 * nWords + w] ⊻ m1)
            end
            vis[base + vsz] = nodeId; vsz += Int32(1)
        end
        ts = c == 1 ? Int32(0) : truthRanges[c - 1]
        for w in Int32(0):nWords - Int32(1)
            truths[ts + w + 1] = mem[mb + (vsz - Int32(1)) * nWords + w]
        end
    end
    nothing
end

function elemTruthTable(nVars)
    masks = (0xAAAAAAAA, 0xCCCCCCCC, 0xF0F0F0F0, 0xFF00FF00, 0xFFFF0000)
    nWords = TruthWordNum(nVars)
    t = zeros(UInt32, nVars * nWords)
    for i in 0:nVars - 1, k in 0:nWords - 1
        t[i * nWords + k + 1] = i < 5 ? masks[i + 1] : ((k & (1 << (i - 5))) != 0 ? typemax(UInt32) : UInt32(0))
    end
    return t
end

# ---------------- ISOP + algebraic factoring (host; recursion as in the CUDA device code) ----------------
# shortcut: factorFromTruth runs on the host: it is deeply recursive per thread (CUDA raises
# the device stack to 64 KB), which JACC kernels cannot express; results are per-cone and
# deterministic, so the output is the same.
mutable struct VMem
    a::Vector{UInt32}   # [0, CAP) = VecsMem; the input truth table is stored after it
    n::Int
end
VMem() = VMem(zeros(UInt32, ISOP_FACTOR_MEM_CAP + 4096), 0)
function vfetch!(m::VMem, nWords)
    nWords <= 0 && return -1
    m.n + nWords > ISOP_FACTOR_MEM_CAP && error("try to decrease K in refactor !!!")
    m.n += nWords
    return m.n - nWords
end
mutable struct Sop
    nLits::Int
    nCubes::Int
    p::Int
end
Sop() = Sop(0, 0, -1)
mutable struct Subg
    a::Vector{UInt64}
    n::Int
end
Subg() = Subg(zeros(UInt64, SUBG_CAP), 0)

wnum(n) = n <= 5 ? 1 : 1 << (n - 5)
@inline A(m, o) = @inbounds m.a[o + 1]
@inline setA!(m, o, v) = @inbounds m.a[o + 1] = v

function isConst0(m, o, nVars)
    for w in wnum(nVars) - 1:-1:0
        A(m, o + w) != 0 && return false
    end
    true
end
function isConst1(m, o, nVars)
    for w in wnum(nVars) - 1:-1:0
        A(m, o + w) != typemax(UInt32) && return false
    end
    true
end
tclear!(m, o, nVars) = (for w in wnum(nVars) - 1:-1:0; setA!(m, o + w, UInt32(0)); end)
tfill!(m, o, nVars) = (for w in wnum(nVars) - 1:-1:0; setA!(m, o + w, typemax(UInt32)); end)
tor!(m, o, i0, i1, nVars) = (for w in wnum(nVars) - 1:-1:0; setA!(m, o + w, A(m, i0 + w) | A(m, i1 + w)); end)
tand!(m, o, i0, i1, nVars) = (for w in wnum(nVars) - 1:-1:0; setA!(m, o + w, A(m, i0 + w) & A(m, i1 + w)); end)
tsharp!(m, o, i0, i1, nVars) = (for w in wnum(nVars) - 1:-1:0; setA!(m, o + w, A(m, i0 + w) & ~A(m, i1 + w)); end)

const VMASK0 = (0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF)
const VMASK1 = (0xAAAAAAAA, 0xCCCCCCCC, 0xF0F0F0F0, 0xFF00FF00, 0xFFFF0000)
word_in_support(u::UInt32, iVar) = (u & VMASK0[iVar + 1]) != ((u & VMASK1[iVar + 1]) >> (1 << iVar))
function varInSupport(m, o, nVars, iVar)
    nWords = wnum(nVars)
    if iVar < 5
        for i in 0:nWords - 1
            word_in_support(A(m, o + i), iVar) && return true
        end
        return false
    end
    step = 1 << (iVar - 5)
    k = 0
    while k < nWords
        for i in 0:step - 1
            A(m, o + i) != A(m, o + step + i) && return true
        end
        o += 2 * step
        k += 2 * step
    end
    return false
end
cof0(u::UInt32, iVar) = (u & VMASK0[iVar + 1]) | ((u & VMASK0[iVar + 1]) << (1 << iVar))
cof1(u::UInt32, iVar) = (u & VMASK1[iVar + 1]) | ((u & VMASK1[iVar + 1]) >> (1 << iVar))

function minatoIsop5Rec(uOn::UInt32, uOnDc::UInt32, nVars, res::Sop, m::VMem)
    if uOn == 0
        res.nLits = 0; res.nCubes = 0; res.p = -1
        return UInt32(0)
    end
    if uOnDc == typemax(UInt32)
        res.nLits = 0; res.nCubes = 1; res.p = vfetch!(m, 1)
        setA!(m, res.p, UInt32(0))
        return typemax(UInt32)
    end
    Var = nVars - 1
    while Var >= 0
        (word_in_support(uOn, Var) || word_in_support(uOnDc, Var)) && break
        Var -= 1
    end
    uOn0 = cof0(uOn, Var); uOn1 = cof1(uOn, Var)
    uOnDc0 = cof0(uOnDc, Var); uOnDc1 = cof1(uOnDc, Var)
    r0 = Sop(); r1 = Sop(); r2 = Sop()
    uRes0 = minatoIsop5Rec(uOn0 & ~uOnDc1, uOnDc0, Var, r0, m)
    uRes1 = minatoIsop5Rec(uOn1 & ~uOnDc0, uOnDc1, Var, r1, m)
    uRes2 = minatoIsop5Rec((uOn0 & ~uRes0) | (uOn1 & ~uRes1), uOnDc0 & uOnDc1, Var, r2, m)
    res.nLits = r0.nLits + r1.nLits + r2.nLits + r0.nCubes + r1.nCubes
    res.nCubes = r0.nCubes + r1.nCubes + r2.nCubes
    res.p = vfetch!(m, res.nCubes)
    k = 0
    for i in 0:r0.nCubes - 1
        setA!(m, res.p + k, A(m, r0.p + i) | (UInt32(1) << ((Var << 1) + 0))); k += 1
    end
    for i in 0:r1.nCubes - 1
        setA!(m, res.p + k, A(m, r1.p + i) | (UInt32(1) << ((Var << 1) + 1))); k += 1
    end
    for i in 0:r2.nCubes - 1
        setA!(m, res.p + k, A(m, r2.p + i)); k += 1
    end
    uRes2 |= (uRes0 & ~VMASK1[Var + 1]) | (uRes1 & VMASK1[Var + 1])
    return uRes2
end

function minatoIsopRec(puOn, puOnDc, nVars, res::Sop, m::VMem)
    nWordsAll = wnum(nVars)
    pTemp = vfetch!(m, nWordsAll)
    if isConst0(m, puOn, nVars)
        res.nLits = 0; res.nCubes = 0; res.p = -1
        tclear!(m, pTemp, nVars)
        return pTemp
    end
    if isConst1(m, puOnDc, nVars)
        res.nLits = 0; res.nCubes = 1; res.p = vfetch!(m, 1)
        setA!(m, res.p, UInt32(0))
        tfill!(m, pTemp, nVars)
        return pTemp
    end
    Var = nVars - 1
    while Var >= 0
        (varInSupport(m, puOn, nVars, Var) || varInSupport(m, puOnDc, nVars, Var)) && break
        Var -= 1
    end
    if Var < 5
        uRes = minatoIsop5Rec(A(m, puOn), A(m, puOnDc), Var + 1, res, m)
        for i in 0:nWordsAll - 1
            setA!(m, pTemp + i, uRes)
        end
        return pTemp
    end
    nWords = wnum(Var)
    puOn0 = puOn; puOn1 = puOn + nWords
    puOnDc0 = puOnDc; puOnDc1 = puOnDc + nWords
    pTemp0 = pTemp; pTemp1 = pTemp + nWords
    r0 = Sop(); r1 = Sop(); r2 = Sop()
    tsharp!(m, pTemp0, puOn0, puOnDc1, Var)
    puRes0 = minatoIsopRec(pTemp0, puOnDc0, Var, r0, m)
    tsharp!(m, pTemp1, puOn1, puOnDc0, Var)
    puRes1 = minatoIsopRec(pTemp1, puOnDc1, Var, r1, m)
    tsharp!(m, pTemp0, puOn0, puRes0, Var)
    tsharp!(m, pTemp1, puOn1, puRes1, Var)
    tor!(m, pTemp0, pTemp0, pTemp1, Var)
    tand!(m, pTemp1, puOnDc0, puOnDc1, Var)
    puRes2 = minatoIsopRec(pTemp0, pTemp1, Var, r2, m)
    res.nLits = r0.nLits + r1.nLits + r2.nLits + r0.nCubes + r1.nCubes
    res.nCubes = r0.nCubes + r1.nCubes + r2.nCubes
    res.p = vfetch!(m, res.nCubes)
    k = 0
    for i in 0:r0.nCubes - 1
        setA!(m, res.p + k, A(m, r0.p + i) | (UInt32(1) << ((Var << 1) + 0))); k += 1
    end
    for i in 0:r1.nCubes - 1
        setA!(m, res.p + k, A(m, r1.p + i) | (UInt32(1) << ((Var << 1) + 1))); k += 1
    end
    for i in 0:r2.nCubes - 1
        setA!(m, res.p + k, A(m, r2.p + i)); k += 1
    end
    tor!(m, pTemp0, puRes0, puRes2, Var)
    tor!(m, pTemp1, puRes1, puRes2, Var)
    nWords <<= 1
    for i in 1:nWordsAll ÷ nWords - 1, k2 in 0:nWords - 1
        setA!(m, pTemp + i * nWords + k2, A(m, pTemp + k2))
    end
    return pTemp
end

function minatoIsop(puTruth, nVars, m::VMem)
    res = Sop()
    m.n = 0
    minatoIsopRec(puTruth, puTruth, nVars, res, m)
    if res.nCubes == 0 || (res.nCubes == 1 && A(m, res.p) == 0)
        setA!(m, 0, UInt32(0))
        m.n = res.nCubes
        return
    end
    pTemp = vfetch!(m, res.nCubes)
    for i in 0:res.nCubes - 1
        setA!(m, pTemp + i, A(m, res.p + i))
    end
    for i in 0:res.nCubes - 1
        setA!(m, i, A(m, pTemp + i))
    end
    m.n = res.nCubes
end

@inline cubeHasLit(u::UInt32, i) = (u & (UInt32(1) << i)) > 0
@inline cubeRemLit(u::UInt32, i) = u & ~(UInt32(1) << i)
@inline cubeContains(uL::UInt32, uS::UInt32) = (uL & uS) == uS
@inline cubeSharp(u::UInt32, mask::UInt32) = u & ~mask
@inline cubeIsMarked(u::UInt32) = cubeHasLit(u, 31)
@inline cubeMark(u::UInt32) = u | (UInt32(1) << 31)
@inline cubeUnmark(u::UInt32) = cubeRemLit(u, 31)

@inline flagKey(lit1, lit2, fComp) =
    (UInt64(reinterpret(UInt32, Int32(lit1))) << 32) | UInt64((reinterpret(UInt32, Int32(lit2)) << 1) | UInt32(fComp))
@inline unbindFlag(key::UInt64) = (Int32(key >> 32), Int32((key & 0xffffffff) >> 1), Int32(key & 1))

function subgAddAnd!(s::Subg, lit0, lit1)
    s.n >= SUBG_CAP && error("refactor: subgraph capacity exceeded")
    lit0 > lit1 && ((lit0, lit1) = (lit1, lit0))
    s.n += 1
    s.a[s.n] = flagKey(lit0, lit1, 0)
    return 2 * (s.n - 1)
end
function subgAddOr!(s::Subg, lit0, lit1)
    s.n >= SUBG_CAP && error("refactor: subgraph capacity exceeded")
    lit0 > lit1 && ((lit0, lit1) = (lit1, lit0))
    (lit0 ⊻ 1) > (lit1 ⊻ 1) && @printf("%d %d\n", lit0, lit1)
    s.n += 1
    s.a[s.n] = flagKey(lit0 ⊻ 1, lit1 ⊻ 1, 1)
    return 2 * (s.n - 1) + 1
end
subgSingleVar!(s::Subg, realLit) = (s.n += 1; s.a[s.n] = flagKey(realLit, realLit, realLit & 1))

function sopCommonCube(m, c::Sop)
    mask = typemax(UInt32)
    for i in 0:c.nCubes - 1
        mask &= A(m, c.p + i)
    end
    return mask
end
function sopMakeCubeFree(m, c::Sop)
    mask = sopCommonCube(m, c)
    mask == 0 && return
    for i in 0:c.nCubes - 1
        setA!(m, c.p + i, cubeSharp(A(m, c.p + i), mask))
    end
end
function sopDivideByLiteralQuo(m, c::Sop, iLit)
    k = 0
    for i in 0:c.nCubes - 1
        u = A(m, c.p + i)
        if cubeHasLit(u, iLit)
            setA!(m, c.p + k, cubeRemLit(u, iLit)); k += 1
        end
    end
    c.nCubes = k
end
function litCount(m, c::Sop, i)
    n = 0
    for k in 0:c.nCubes - 1
        cubeHasLit(A(m, c.p + k), i) && (n += 1)
    end
    return n
end
function sopWorstLiteral(m, c::Sop, nLits)
    iMin = -1; nMin = 1000000
    for i in 0:nLits - 1
        n = litCount(m, c, i)
        n < 2 && continue
        if nMin > n
            nMin = n; iMin = i
        end
    end
    return nMin < 1000000 ? iMin : -1
end
function sopDivisorZeroKernelRec(m, c::Sop, nLits)
    while true
        iLit = sopWorstLiteral(m, c, nLits)
        iLit == -1 && return
        sopDivideByLiteralQuo(m, c, iLit)
        sopMakeCubeFree(m, c)
    end
end
function sopDup(m, r::Sop, c::Sop)
    r.nCubes = 0
    r.p = vfetch!(m, c.nCubes)
    for i in 0:c.nCubes - 1
        setA!(m, r.p + r.nCubes, A(m, c.p + i)); r.nCubes += 1
    end
end
function sopAnyLiteral(m, c::Sop, nLits)
    for i in 0:nLits - 1
        litCount(m, c, i) > 1 && return i
    end
    return -1
end
function sopDivisor(m, r::Sop, c::Sop, nLits)
    c.nCubes <= 1 && return false
    sopAnyLiteral(m, c, nLits) == -1 && return false
    sopDup(m, r, c)
    sopDivisorZeroKernelRec(m, r, nLits)
    return true
end
function sopFactorTrivialCubeRec(u::UInt32, nStart, nFinish, s::Subg)
    iLit = -1; nL = 0
    for i in nStart:nFinish - 1
        if cubeHasLit(u, i)
            iLit = i; nL += 1
        end
    end
    nL == 1 && return iLit
    nL1 = nL ÷ 2
    nL = 0
    i = nStart
    while i < nFinish
        if cubeHasLit(u, i)
            nL == nL1 && break
            nL += 1
        end
        i += 1
    end
    e1 = sopFactorTrivialCubeRec(u, nStart, i, s)
    e2 = sopFactorTrivialCubeRec(u, i, nFinish, s)
    return subgAddAnd!(s, e1, e2)
end
function sopFactorTrivialRec(m, p, nCubes, nLits, s::Subg)
    nCubes == 1 && return sopFactorTrivialCubeRec(A(m, p), 0, nLits, s)
    n1 = nCubes ÷ 2
    e1 = sopFactorTrivialRec(m, p, n1, nLits, s)
    e2 = sopFactorTrivialRec(m, p + n1, nCubes - n1, nLits, s)
    return subgAddOr!(s, e1, e2)
end
function sopDivideByCube(m, c::Sop, d::Sop, q::Sop, r::Sop)
    uDiv = A(m, d.p)
    q.nCubes = 0; q.p = vfetch!(m, c.nCubes)
    r.nCubes = 0; r.p = vfetch!(m, c.nCubes)
    for i in 0:c.nCubes - 1
        u = A(m, c.p + i)
        if cubeContains(u, uDiv)
            setA!(m, q.p + q.nCubes, cubeSharp(u, uDiv)); q.nCubes += 1
        else
            setA!(m, r.p + r.nCubes, u); r.nCubes += 1
        end
    end
end
function sopDivideInternal(m, c::Sop, d::Sop, q::Sop, r::Sop)
    if d.nCubes == 1
        sopDivideByCube(m, c, d, q, r)
        return
    end
    q.nCubes = 0
    q.p = vfetch!(m, c.nCubes ÷ d.nCubes)
    uCube2 = UInt32(0)
    for i in 0:c.nCubes - 1
        u = A(m, c.p + i)
        cubeIsMarked(u) && continue
        uDiv = typemax(UInt32)
        k = 0
        while k < d.nCubes
            uDiv = A(m, d.p + k)
            cubeContains(u, uDiv) && break
            k += 1
        end
        k == d.nCubes && continue
        uQuo = cubeSharp(u, uDiv)
        k2 = 0
        while k2 < d.nCubes
            uDiv2 = A(m, d.p + k2)
            if k2 == k
                k2 += 1; continue
            end
            i2 = 0
            while i2 < c.nCubes
                uCube2 = A(m, c.p + i2)
                if !cubeIsMarked(uCube2) && cubeContains(uCube2, uDiv2) && uQuo == cubeSharp(uCube2, uDiv2)
                    break
                end
                i2 += 1
            end
            i2 == c.nCubes && break
            k2 += 1
        end
        k2 != d.nCubes && continue
        setA!(m, q.p + q.nCubes, uQuo); q.nCubes += 1
        setA!(m, c.p + i, cubeMark(u))
        for k3 in 0:d.nCubes - 1
            k3 == k && continue
            uDiv2 = A(m, d.p + k3)
            i2 = 0
            while i2 < c.nCubes
                uCube2 = A(m, c.p + i2)
                if !cubeIsMarked(uCube2) && cubeContains(uCube2, uDiv2) && uQuo == cubeSharp(uCube2, uDiv2)
                    break
                end
                i2 += 1
            end
            setA!(m, c.p + i2, cubeMark(uCube2))
        end
    end
    nRem = c.nCubes - q.nCubes * d.nCubes
    r.nCubes = 0
    r.p = vfetch!(m, nRem)
    for i in 0:c.nCubes - 1
        u = A(m, c.p + i)
        if !cubeIsMarked(u)
            setA!(m, r.p + r.nCubes, u); r.nCubes += 1
            continue
        end
        setA!(m, c.p + i, cubeUnmark(u))
    end
end
function sopBestLiteral(m, c::Sop, nLits, mask::UInt32)
    iMax = -1; nMax = -1
    for i in 0:nLits - 1
        cubeHasLit(mask, i) || continue
        n = litCount(m, c, i)
        n < 2 && continue
        if nMax < n
            nMax = n; iMax = i
        end
    end
    return nMax >= 0 ? iMax : -1
end

function sopFactorRec(m, c::Sop, nLits, s::Subg)
    d = Sop(); q = Sop(); r = Sop(); com = Sop()
    sopDivisor(m, d, c, nLits) || return sopFactorTrivialRec(m, c.p, c.nCubes, nLits, s)
    sopDivideInternal(m, c, d, q, r)
    q.nCubes == 1 && return sopFactorLFRec(m, c, q, nLits, s)
    sopMakeCubeFree(m, q)
    sopDivideInternal(m, c, q, d, r)
    if sopCommonCube(m, d) == 0
        eD = sopFactorRec(m, d, nLits, s)
        eQ = sopFactorRec(m, q, nLits, s)
        eA = subgAddAnd!(s, eD, eQ)
        r.nCubes == 0 && return eA
        eR = sopFactorRec(m, r, nLits, s)
        return subgAddOr!(s, eA, eR)
    end
    com.nCubes = 0; com.p = vfetch!(m, 1)
    setA!(m, com.p, sopCommonCube(m, d)); com.nCubes = 1
    return sopFactorLFRec(m, c, com, nLits, s)
end
function sopFactorLFRec(m, c::Sop, simple::Sop, nLits, s::Subg)
    d = Sop(); q = Sop(); r = Sop()
    iBest = sopBestLiteral(m, c, nLits, A(m, simple.p))
    d.nCubes = 0; d.p = vfetch!(m, 1)
    setA!(m, d.p, UInt32(1) << iBest); d.nCubes = 1
    sopDivideByCube(m, c, d, q, r)
    eD = sopFactorTrivialCubeRec(A(m, d.p), 0, nLits, s)
    eQ = sopFactorRec(m, q, nLits, s)
    eA = subgAddAnd!(s, eD, eQ)
    r.nCubes == 0 && return eA
    eR = sopFactorRec(m, r, nLits, s)
    return subgAddOr!(s, eA, eR)
end
function sopFactor(m::VMem, nCover, fCompl, cut, nVars, s::Subg)
    s.n = nVars
    if nCover == 0
        subgSingleVar!(s, fCompl != 0 ? 0 : 1)
        return
    end
    if nCover == 1 && A(m, 0) == 0
        subgSingleVar!(s, fCompl != 0 ? 1 : 0)
        return
    end
    c = Sop()
    c.nCubes = 0; c.p = vfetch!(m, nCover)
    for i in 0:nCover - 1
        u = A(m, i)
        mask = (u | (u >> 1)) & 0x55555555
        mask |= mask << 1
        setA!(m, c.p + c.nCubes, u ⊻ mask); c.nCubes += 1
    end
    eRoot = sopFactorRec(m, c, 2 * nVars, s)
    if (eRoot >> 1) < nVars
        subgSingleVar!(s, 2 * Int(cut[(eRoot >> 1) + 1]) + Int((eRoot & 1) != fCompl))
        return
    end
    if fCompl != 0
        l0, l1, fc = unbindFlag(s.a[s.n])
        s.a[s.n] = flagKey(l0, l1, 1 - fc)
    end
end

# factorFromTruth for all 2*nResyn graphs; graph 2*idx + fNeg. Returns flat node keys,
# per-graph start offsets and lengths (CUDA links fixed-size rows; same contents).
function factorFromTruth_host(cuts, cutRanges, truths, truthRanges, nResyn)
    m = VMem(); s = Subg()
    lens = zeros(Int32, 2 * nResyn)
    nodes = Vector{Vector{UInt64}}(undef, 2 * nResyn)
    inOff = ISOP_FACTOR_MEM_CAP
    for idx in 0:nResyn - 1, fNeg in 0:1
        cs = idx == 0 ? 0 : cutRanges[idx]
        nVars = cutRanges[idx + 1] - cs
        ts = idx == 0 ? 0 : truthRanges[idx]
        nW = truthRanges[idx + 1] - ts
        for w in 0:nW - 1
            t = truths[ts + w + 1]
            m.a[inOff + w + 1] = fNeg != 0 ? ~t : t
        end
        minatoIsop(inOff, nVars, m)
        sopFactor(m, m.n, fNeg, view(cuts, cs + 1:cs + nVars), nVars, s)
        row = 2 * idx + fNeg
        lens[row + 1] = s.n - nVars
        nodes[row + 1] = s.a[nVars + 1:s.n]
    end
    starts = zeros(Int32, 2 * nResyn)
    acc = 0
    for g in 1:2 * nResyn
        starts[g] = acc
        acc += lens[g]
    end
    flat = Vector{UInt64}(undef, acc)
    for g in 1:2 * nResyn
        copyto!(flat, starts[g] + 1, nodes[g], 1, lens[g])
    end
    return flat, starts, lens
end

# ---------------- evaluation and insertion ----------------
@inline function evalSubgNumAdded(rootId::Int32, cuts, cs::Int32, nVars::Int32, nNodeMax::Int32, levels, node2cone,
                                  hk, hv, cap, flat, starts, lens, g::Int32, vF, vL, base::Int32, stride::Int32)
    @inbounds begin
        len = lens[g + 1] + nVars
        st = starts[g + 1]
        if lens[g + 1] == 1
            l0, l1, fc = unbindFlag(flat[st + 1])
            l0 == l1 && return (Int32(0), Int32(0))
        end
        for k in Int32(0):nVars - Int32(1)
            c = cuts[cs + k + 1]
            vF[base + k * stride] = c
            vL[base + k * stride] = levels[c + 1]
        end
        counter = Int32(0)
        for k in nVars:len - Int32(1)
            l0, l1, fc = unbindFlag(flat[st + k - nVars + 1])
            id0 = AigNodeID(l0); id1 = AigNodeID(l1)
            func0 = vF[base + id0 * stride]; func1 = vF[base + id1 * stride]
            if func0 != -1 && func1 != -1
                func0 = AigNodeLitCond(func0, AigNodeIsComplement(l0))
                func1 = AigNodeLitCond(func1, AigNodeIsComplement(l1))
                func0 > func1 && ((func0, func1) = (func1, func0))
                retr = retrieveHashTableCheckTrivial(func0, func1, hk, hv, cap)
                currId = retr == EMPTY32 ? Int32(-1) : reinterpret(Int32, retr)
                retr == reinterpret(UInt32, rootId) && return (Int32(-1), Int32(0))
            else
                currId = Int32(-1)
            end
            if currId == -1 || node2cone[currId + 1] != -1
                counter += Int32(1)
                counter > nNodeMax && return (Int32(-1), Int32(0))
            end
            lv0 = vL[base + id0 * stride]; lv1 = vL[base + id1 * stride]
            newLevel = Int32(1) + max(lv0, lv1)
            if currId != -1
                if currId == 0
                    newLevel = Int32(0)
                elseif currId == AigNodeID(func0)
                    newLevel = lv0
                elseif currId == AigNodeID(func1)
                    newLevel = lv1
                end
            end
            vF[base + k * stride] = currId
            vL[base + k * stride] = newLevel
        end
        return (counter, vL[base + (len - Int32(1)) * stride])
    end
end

# evalFactoredForm: one item per cone evaluates both graphs (CUDA pairs lanes with shfl_xor)
@inline function k_evalFactoredForm(i, nResyn, roots, cuts, cutRanges, numSaved, levels, node2cone, hk, hv, cap,
                                    flat, starts, lens, selected, vF, vL)
    c = Int32(i) - Int32(1)
    @inbounds begin
        rootId = roots[i]
        cs = c == 0 ? Int32(0) : cutRanges[c]
        nVars = cutRanges[i] - cs
        nSaved = numSaved[rootId + 1]
        nA0, lv0 = evalSubgNumAdded(rootId, cuts, cs, nVars, nSaved, levels, node2cone, hk, hv, cap, flat, starts, lens,
                                    Int32(2) * c, vF, vL, Int32(i), nResyn)
        nA1, lv1 = evalSubgNumAdded(rootId, cuts, cs, nVars, nSaved, levels, node2cone, hk, hv, cap, flat, starts, lens,
                                    Int32(2) * c + Int32(1), vF, vL, Int32(i), nResyn)
        sel = Int32(-1)
        nA0 > -1 && (sel = Int32(0))
        if nA1 > -1
            if nA0 == -1
                sel = Int32(1)
            elseif nA1 < nA0 || (nA1 == nA0 && (lens[2 * c + 2] == 1 || lv1 < lv0))
                sel = Int32(1)
            end
        end
        selected[i] = sel == -1 ? Int32(-1) : Int32(2) * c + sel
    end
    nothing
end

@inline function k_dupWithoutMFFCs(i, node2cone, selected, hk, hv, dk, dv, dcap)
    @inbounds begin
        key = hk[i]
        if key != EMPTY64
            nodeId = reinterpret(Int32, hv[i])
            cone = node2cone[nodeId + 1]
            if cone == -1 || selected[cone + 1] == -1
                ht_insert_min!(dk, dv, key, hv[i], dcap)
            end
        end
    end
    nothing
end

@inline function k_checkSingleVarSubg(i, flat, starts, lens, roots, selected, old2new, finished)
    @inbounds begin
        g = selected[i]
        if g == -1
            finished[i] = Int32(1)
        elseif lens[g + 1] == 1
            l0, l1, fc = unbindFlag(flat[starts[g + 1] + 1])
            if l0 == l1
                old2new[roots[i] + 1] = l0
                finished[i] = Int32(1)
            end
        end
    end
    nothing
end

@inline function subgFanin(lit::Int32, nVars::Int32, cuts, cs::Int32, flat, st::Int32)
    id = AigNodeID(lit)
    @inbounds if id < nVars
        return AigNodeLitCond(cuts[cs + id + 1], AigNodeIsComplement(lit))
    else
        t0, t1 = unbindAndNodeKeys(flat[st + id - nVars + 1])
        return AigNodeNotCond(reinterpret(Int32, t1), AigNodeIsComplement(lit))
    end
end

@inline function k_insertSubgIter(i, iter, seq, cuts, cutRanges, dk, dv, dcap, flat, starts, selected, idCounter)
    @inbounds begin
        r = seq[i]
        g = selected[r + 1]
        cs = r == 0 ? Int32(0) : cutRanges[r]
        nVars = cutRanges[r + 1] - cs
        st = starts[g + 1]
        l0, l1, fComp = unbindFlag(flat[st + iter + 1])
        fan0 = subgFanin(l0, nVars, cuts, cs, flat, st)
        fan1 = subgFanin(l1, nVars, cuts, cs, flat, st)
        fan0 > fan1 && ((fan0, fan1) = (fan1, fan0))
        if checkTrivialAndCases(fan0, fan1) == EMPTY32
            ht_insert_min!(dk, dv, formAndNodeKey(fan0, fan1), reinterpret(UInt32, idCounter + Int32(i) - Int32(1)), dcap)
        end
        flat[st + iter + 1] = flagKey(fan0, fan1, fComp)
    end
    nothing
end

@inline function k_updateInsertedIdsIter(i, iter, roots, seq, dk, dv, dcap, flat, starts, lens, selected, old2new, finished)
    @inbounds begin
        r = seq[i]
        g = selected[r + 1]
        st = starts[g + 1]
        fan0, fan1, fComp = unbindFlag(flat[st + iter + 1])
        t = checkTrivialAndCases(fan0, fan1)
        if t == EMPTY32
            t = ht_retrieve(dk, dv, formAndNodeKey(fan0, fan1), dcap) << 1
        end
        flat[st + iter + 1] = formAndNodeKey(Int32(0), reinterpret(Int32, t))
        if iter == lens[g + 1] - Int32(1)
            finished[i] = Int32(1)
            old2new[roots[r + 1] + 1] = AigNodeNotCond(reinterpret(Int32, t), fComp)
        end
    end
    nothing
end

@inline function k_unbindKeysUpdateOldRoots(i, old2new, keys, ids, f0n, f1n, nObjs)
    @inbounds begin
        lit0, lit1 = unbindAndNodeKeys(keys[i])
        nodeId = reinterpret(Int32, ids[i])
        if nodeId < nObjs && old2new[nodeId + 1] != -1
            n0 = AigConst1; n1 = old2new[nodeId + 1]
        else
            n0 = reinterpret(Int32, lit0); n1 = reinterpret(Int32, lit1)
        end
        f0n[nodeId + 1] = n0
        f1n[nodeId + 1] = n1
    end
    nothing
end

isOneI32(x::Int32) = x == 1
notMinusOne(x::Int32) = x != -1

function insertMFFCs(dk, dv, dcap, flat, starts, lens, roots, cuts, cutRanges, selected, old2new, nObjs, nResyn)
    seq = JACC.array(Int32, nResyn)
    tmp = JACC.array(Int32, nResyn)
    finished = devfill(Int32, nResyn, 0)
    sequence!(seq, nResyn, 0)
    launch(nResyn, k_checkSingleVarSubg, flat, starts, lens, roots, selected, old2new, finished)
    nReplace = remove_if!(seq, finished, nResyn, isNonzeroI32, tmp)
    @printf("Number of subgraphs to be inserted: %d\n", nReplace)
    iter = Int32(0)
    idCounter = Int32(nObjs)
    while nReplace > 0
        fill!(view(finished, 1:nReplace), Int32(0))
        launch(nReplace, k_insertSubgIter, iter, seq, cuts, cutRanges, dk, dv, dcap, flat, starts, selected, idCounter)
        launch(nReplace, k_updateInsertedIdsIter, iter, roots, seq, dk, dv, dcap, flat, starts, lens, selected, old2new,
               finished)
        idCounter += Int32(nReplace)
        nReplace = remove_if!(seq, finished, nReplace, isNonzeroI32, tmp)
        iter += Int32(1)
        @printf("iter %d: number of subgraphs remained: %d\n", iter, nReplace)
    end
    @printf("Insertion complete, idCounter = %d\n", idCounter)
    finalize(seq); finalize(tmp); finalize(finished)
    return Int(idCounter)
end

# host reorder (refactor_mffc.cu)
function rf_reorder(f0, f1, pOuts, nPIs, nPOs, nObjs, nBufferLen)
    lev = fill(Int32(-1), nBufferLen)
    newInd = zeros(Int32, nBufferLen)
    println("Start reordering ...")
    t0 = hrClock()
    isRed(id) = id > nPIs && f0[id + 1] == AigConst1
    for i in 0:nPIs
        lev[i + 1] = 0
    end
    stack = Int32[]
    for i in nPIs + 1:nBufferLen - 1
        (f0[i + 1] != -1 && lev[i + 1] == -1) || continue
        push!(stack, i)
        while !isempty(stack)
            x = stack[end]
            if lev[x + 1] != -1
                pop!(stack); continue
            end
            if isRed(x)
                c = f1[x + 1] >> 1
                if lev[c + 1] == -1
                    push!(stack, c); continue
                end
                lev[x + 1] = lev[c + 1]
            else
                a = f0[x + 1] >> 1; b = f1[x + 1] >> 1
                if lev[a + 1] == -1
                    push!(stack, a); continue
                end
                if lev[b + 1] == -1
                    push!(stack, b); continue
                end
                lev[x + 1] = 1 + max(lev[a + 1], lev[b + 1])
            end
            pop!(stack)
        end
    end
    nMaxLevel = 0
    cnt = [0]
    for i in nPIs + 1:nBufferLen - 1
        if f0[i + 1] != -1 && !isRed(i)
            l = lev[i + 1]
            if l > nMaxLevel
                while length(cnt) < l + 1
                    push!(cnt, 0)
                end
                nMaxLevel = l
            end
            cnt[l + 1] += 1
        end
    end
    for i in 2:nMaxLevel + 1
        cnt[i] += cnt[i - 1]
    end
    nNodesNew = cnt[end]
    nObjsNew = nNodesNew + nPIs + 1
    for i in nBufferLen - 1:-1:nPIs + 1
        if f0[i + 1] != -1 && !isRed(i)
            cnt[lev[i + 1] + 1] -= 1
            newInd[i + 1] = cnt[lev[i + 1] + 1] + nPIs + 1
        end
    end
    for i in 0:nPIs
        newInd[i + 1] = i
    end
    f0New = fill(Int32(-1), nObjsNew); f1New = fill(Int32(-1), nObjsNew); outsNew = zeros(Int32, nPOs)
    function prop(lit)
        while isRed(lit >> 1)
            lit = AigNodeNotCond(f1[(lit >> 1) + 1], AigNodeIsComplement(lit))
        end
        return AigNodeLitCond(newInd[(lit >> 1) + 1], AigNodeIsComplement(lit))
    end
    for i in nPIs + 1:nBufferLen - 1
        if f0[i + 1] != -1 && !isRed(i)
            a = prop(f0[i + 1]); b = prop(f1[i + 1])
            a > b && ((a, b) = (b, a))
            f0New[newInd[i + 1] + 1] = a; f1New[newInd[i + 1] + 1] = b
        end
    end
    for i in 1:nPOs
        outsNew[i] = prop(pOuts[i])
    end
    @printf("Reordered network new nObjs: %d, original nObjs: %d\n", nObjsNew, nObjs)
    println("Reordering complete!")
    @printf(" ** CPU sequential time: %.2f sec\n", (hrClock() - t0) / NS_PER_SEC)
    return (nObjsNew, f0New, f1New, outsNew, nMaxLevel)
end

const TRUTH_MEM_LIMIT = 1 << 28   # words of truth-table scratch per launch

function refactorMFFCPerform(fUseZeros, cutSize, nObjs, nPIs, nPOs, nNodes, d_f0, d_f1, d_outs, d_nfo, d_lev, pOuts)
    nPIs32 = Int32(nPIs)
    cutTab = JACC.array(Int32, nObjs * CUT_TABLE_SIZE)
    cutSizes = devfill(Int32, nObjs, -1)
    numSaved = devfill(Int32, nObjs, -1)
    status = JACC.array(Int32, nObjs)
    indices = JACC.array(Int32, nObjs)
    sequence!(indices, nObjs, 0)

    outsH = tohost(d_outs, nPOs)
    rootsH = [AigNodeID(l) for l in outsH if AigNodeID(l) > nPIs]
    currLen = length(rootsH)
    currLen == 0 && return nothing
    @printf("Gathered %d POs\n", currLen)
    rootsH = unique(sort(rootsH))
    currLen = length(rootsH)
    vRoots = todev(rootsH, nObjs)
    trI = JACC.array(Int32, 1); trR = JACC.array(Int32, 1)
    levelCount = 0
    @printf("Level %d, global list len %d\n", levelCount, currLen)
    while currLen > 0
        fill!(status, Int32(0))
        if length(trI) < currLen * RF_STACK_SIZE
            finalize(trI); finalize(trR)
            trI = JACC.array(Int32, currLen * RF_STACK_SIZE); trR = JACC.array(Int32, currLen * RF_STACK_SIZE)
        end
        launch(currLen, k_recordMFFC, vRoots, d_f0, d_f1, d_nfo, d_lev, cutTab, cutSizes, numSaved, trI, trR, nPIs32,
               Int32(cutSize))
        launch(currLen, k_setStatus, vRoots, cutTab, cutSizes, status, nPIs32)
        currLen = copy_if!(vRoots, indices, status, nObjs, isOneI32)
        levelCount += 1
        @printf("Level %d, global list len %d\n", levelCount, currLen)
    end
    finalize(trI); finalize(trR); finalize(vRoots); finalize(status)

    launch(nObjs, k_smallMFFC, cutSizes, numSaved)
    cutSizesH = tohost(cutSizes, nObjs)
    resynH = Int32[i for i in nPIs + 1:nObjs - 1 if cutSizesH[i + 1] != -1]
    nResyn = length(resynH)
    @printf("Total number of cones to be resyned: %d\n", nResyn)
    if nResyn == 0
        finalize(cutTab); finalize(cutSizes); finalize(numSaved); finalize(indices)
        return nothing
    end
    keysH = cutSizesH[resynH .+ 1]
    p = sortperm(keysH; alg = MergeSort)     # thrust::sort_by_key (radix sort, stable)
    resynH = resynH[p]; keysH = keysH[p]
    cutRangesH = Int32.(cumsum(keysH))
    truthRangesH = Int32.(cumsum(TruthWordNum.(keysH)))
    nCutArrayLen = Int(cutRangesH[end]); nTruthArrayLen = Int(truthRangesH[end])
    roots = todev(resynH); cutRanges = todev(cutRangesH); truthRanges = todev(truthRangesH)
    cuts = JACC.array(Int32, nCutArrayLen)
    truths = JACC.array(UInt32, nTruthArrayLen)
    launch(nResyn, k_gatherCuts, cutTab, roots, cutRanges, cuts)
    finalize(cutTab)
    node2cone = devfill(Int32, nObjs, -1)
    elem = todev(elemTruthTable(cutSize))
    startTruthTime = hrClock()
    vis = JACC.array(Int32, nResyn * RF_STACK_SIZE)
    stk = JACC.array(Int32, nResyn * RF_STACK_SIZE)
    sres = JACC.array(Int32, nResyn * RF_STACK_SIZE)
    nInt = JACC.array(Int32, nResyn)
    launch(nResyn, k_coneTrav, d_f0, d_f1, roots, cuts, cutRanges, vis, stk, sres, nInt, node2cone)
    nIntH = tohost(nInt, nResyn)
    memLen = [Int64(keysH[c] + nIntH[c]) * TruthWordNum(keysH[c]) for c in 1:nResyn]
    c0 = 1
    while c0 <= nResyn
        c1 = c0; tot = memLen[c0]
        while c1 < nResyn && tot + memLen[c1 + 1] <= TRUTH_MEM_LIMIT
            c1 += 1; tot += memLen[c1]
        end
        offs = zeros(Int64, c1 - c0 + 1)
        for k in 2:length(offs)
            offs[k] = offs[k - 1] + memLen[c0 + k - 2]
        end
        mem = JACC.array(UInt32, tot)
        dOffs = todev(offs)
        launch(c1 - c0 + 1, k_coneTruth, Int32(c0 - 1), d_f0, d_f1, cuts, cutRanges, truthRanges, vis, sres, nInt, dOffs,
               mem, elem, TruthWordNum(cutSize), truths)
        JACC.synchronize()
        finalize(mem); finalize(dOffs)
        c0 = c1 + 1
    end
    finalize(vis); finalize(stk); finalize(sres); finalize(nInt)
    JACC.synchronize()
    @printf("Truth table computation time: %.2f sec\n", (hrClock() - startTruthTime) / NS_PER_SEC)

    startResynTime = hrClock()
    truthsH = tohost(truths, nTruthArrayLen)
    cutsH = tohost(cuts, nCutArrayLen)
    flatH, startsH, lensH = factorFromTruth_host(cutsH, cutRangesH, truthsH, truthRangesH, nResyn)
    flat = todev(flatH); starts = todev(startsH); lens = todev(lensH)
    JACC.synchronize()
    @printf("ISOP + factor time: %.2f sec\n", (hrClock() - startResynTime) / NS_PER_SEC)

    ht = HashTable(UInt64, trunc(Int, nObjs / (HT_LOAD_FACTOR * 1.5)))
    launch(nNodes, k_buildHashTable, d_f0, d_f1, ht.keys, ht.values, ht.capacity, nPIs32)
    selected = JACC.array(Int32, nResyn)
    vF = JACC.array(Int32, SUBG_CAP * nResyn); vL = JACC.array(Int32, SUBG_CAP * nResyn)
    launch(nResyn, k_evalFactoredForm, Int32(nResyn), roots, cuts, cutRanges, numSaved, d_lev, node2cone, ht.keys,
           ht.values, ht.capacity, flat, starts, lens, selected, vF, vL)
    finalize(vF); finalize(vL)
    htNew = HashTable(UInt64, trunc(Int, nObjs / HT_LOAD_FACTOR))
    launch(ht.capacity, k_dupWithoutMFFCs, node2cone, selected, ht.keys, ht.values, htNew.keys, htNew.values,
           htNew.capacity)
    freeht!(ht)
    old2new = devfill(Int32, nObjs, -1)
    nBufferLen = insertMFFCs(htNew.keys, htNew.values, htNew.capacity, flat, starts, lens, roots, cuts, cutRanges,
                             selected, old2new, nObjs, nResyn)
    rKeys = JACC.array(UInt64, nBufferLen); rIds = JACC.array(UInt32, nBufferLen)
    f0n = devfill(Int32, nBufferLen, -1); f1n = devfill(Int32, nBufferLen, -1)
    nEntries = retrieve_all!(htNew, rKeys, rIds, nBufferLen)
    freeht!(htNew)
    launch(nEntries, k_unbindKeysUpdateOldRoots, old2new, rKeys, rIds, f0n, f1n, Int32(nObjs))
    reorderStartTime = hrClock()
    res = rf_reorder(tohost(f0n, nBufferLen), tohost(f1n, nBufferLen), pOuts, nPIs, nPOs, nObjs, nBufferLen)
    @printf("Sequential reorder time: %.2f secs\n", (hrClock() - reorderStartTime) / NS_PER_SEC)
    for a in (cutSizes, numSaved, indices, roots, cuts, cutRanges, truthRanges, truths, elem, node2cone, flat, starts,
              lens, selected, old2new, rKeys, rIds, f0n, f1n)
        finalize(a)
    end
    return res
end

function refactor!(m, fAlgMFFC::Bool, fUseZeros::Bool, cutSize::Int)
    fUseZeros && println("refactor: use zeros activated!")
    fAlgMFFC && println("refactor: perform MFFC covering algorithm")
    if cutSize > RF_MAX_CUT_SIZE
        @printf("refactor: maximum cut size is %d!\n", RF_MAX_CUT_SIZE)
        return
    end
    cutSize != 12 && @printf("refactor: cut size updated to %d\n", cutSize)
    if !m.aigCreated
        println("refactor: AIG is null! ")
        return
    end
    if !fAlgMFFC
        # shortcut: `rf` without -m (refactorPerform, resynCut) is not ported; resyn2 uses -m
        println(stderr, "refactor: only the MFFC algorithm (rf -m) is supported in the JACC port")
        exit(1)
    end
    startFullTime = hrClock()
    if m.deviceAllocated
        toHost!(m); clearDevice!(m)
    end
    nObjs, nPIs = m.nObjs, m.nPIs
    pLevel = zeros(Int32, nObjs)
    for i in nPIs + 1:nObjs - 1
        pLevel[i + 1] = 1 + max(pLevel[(m.pFanin0[i + 1] >> 1) + 1], pLevel[(m.pFanin1[i + 1] >> 1) + 1])
    end
    d_lev = todev(pLevel)
    toDevice!(m)
    startAlgTime = hrClock()
    res = refactorMFFCPerform(fUseZeros, cutSize, m.nObjs, m.nPIs, m.nPOs, m.nNodes, m.d_pFanin0, m.d_pFanin1,
                              m.d_pOuts, m.d_pNumFanouts, d_lev, m.pOuts)
    m.prevAlgTime = hrClock() - startAlgTime
    m.totalAlgTime += m.prevAlgTime
    clearDevice!(m)
    finalize(d_lev)
    if res === nothing
        println("input AIG is not changed, since no cut meets the resyn requirements")
        return
    end
    nObjsNew, f0, f1, outs, nLevelsNew = res
    m.nLevels = nLevelsNew
    m.nObjs = nObjsNew
    m.nNodes = nObjsNew - m.nPIs - 1
    m.pFanin0, m.pFanin1, m.pOuts = f0, f1, outs
    nfo = zeros(Int32, m.nObjs)
    for i in 0:m.nNodes - 1
        t = i + 1 + m.nPIs
        nfo[(f0[t + 1] >> 1) + 1] += 1
        nfo[(f1[t + 1] >> 1) + 1] += 1
    end
    for i in 1:m.nPOs
        nfo[(outs[i] >> 1) + 1] += 1
    end
    m.pNumFanouts = nfo
    m.prevCmdRewrite = false
    m.prevFullTime = hrClock() - startFullTime
    m.totalFullTime += m.prevFullTime
end
