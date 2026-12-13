# balance.cu: cover finding (phase 1) and level-wise cover reconstruction (phase 2).

const MAX_LOCAL_COVER_SIZE = Int32(1024)
const DFS_COVER_STACK_SIZE = Int32(128)
const COVER_TABLE_NUM_COLS = Int32(4)
const BAL_HT_LOAD_FACTOR = 0.5

@inline function k_checkCoverTravEnd(idx, isEnd, vInputs, vInputsFilter, vCanonTable, nPIs)
    @inbounds begin
        thisLit = vInputs[idx]
        nodeId = AigNodeID(thisLit)
        vInputs[idx] = nodeId
        if AigIsNode(nodeId, nPIs)
            isEnd[1] = Int32(0)
            vInputsFilter[idx] = Int32(1)
            old = atomic_cas!(vCanonTable, nodeId + 1, Int32(0), Int32(idx))
            if old > 0
                vInputsFilter[idx] = -old
            end
        else
            vInputsFilter[idx] = Int32(0)
        end
    end
    nothing
end

@inline function retrieveAndNode(lit1::Int32, lit2::Int32, hk, hv, cap::Int32)
    trivial = checkTrivialAndCases(lit1, lit2)
    trivial != EMPTY32 && return trivial
    if lit1 > lit2
        lit1, lit2 = lit2, lit1
    end
    value = ht_retrieve(hk, hv, formAndNodeKey(lit1, lit2), cap)
    if value != EMPTY32
        value = value << 1
    end
    return value
end

@inline function k_prepareDataToInsert(i, vArr, vLev, vLens, vStepKeys, vStepValues, vStepMask, vStepLevels,
                                       hRk, hRv, hRcap, hLk, hLv, hLcap, newIdCounter, nPIs, maxCoverLen, red)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        length = vLens[i]
        st = idx * maxCoverLen
        if length <= 1
            vStepMask[i] = Int32(0)
            return nothing
        end
        lit1 = vArr[st + length]
        lit2 = vArr[st + length - 1]
        lv1 = vLev[st + length]
        lv2 = vLev[st + length - 1]
        vLens[i] = length - Int32(2)
        retrieveRes = retrieveAndNode(lit1, lit2, hRk, hRv, hRcap)
        if retrieveRes != EMPTY32
            vStepMask[i] = Int32(2)
            red[1] < UInt32(2) && JACC.@atomic :monotonic red[1] max UInt32(2)
            vStepValues[i] = retrieveRes
            retrievedId = AigNodeID(reinterpret(Int32, retrieveRes))
            if AigIsNode(retrievedId, nPIs)
                retrieveRes = ht_retrieve(hLk, hLv, reinterpret(UInt32, retrievedId), hLcap)
            else
                retrieveRes = UInt32(0)
            end
            vStepLevels[i] = retrieveRes
            return nothing
        end
        if lit1 > lit2
            lit1, lit2 = lit2, lit1
        end
        vStepMask[i] = Int32(1)
        red[1] < UInt32(1) && JACC.@atomic :monotonic red[1] max UInt32(1)
        vStepKeys[i] = formAndNodeKey(lit1, lit2)
        vStepValues[i] = reinterpret(UInt32, newIdCounter + idx)
        vStepLevels[i] = reinterpret(UInt32, max(lv1, lv2) + Int32(1))
    end
    nothing
end

@inline function k_sharedNodeDrivenPermute(i, vArr, vLev, vLens, hRk, hRv, hRcap, maxCoverLen)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        length = vLens[i]
        st = idx * maxCoverLen
        length <= 1 && return nothing
        if length < 3
            leftMostIdx = Int32(0)
        else
            leftMostIdx = length - Int32(2)
            borderLevel = vLev[st + leftMostIdx + 1]
            leftMostIdx -= Int32(1)
            while leftMostIdx >= 0
                vLev[st + leftMostIdx + 1] != borderLevel && break
                leftMostIdx -= Int32(1)
            end
            leftMostIdx += Int32(1)
        end
        rightBoundIdx = length - Int32(2)
        if leftMostIdx < rightBoundIdx
            lit1 = vArr[st + rightBoundIdx + 2]
            lit2 = vArr[st + rightBoundIdx + 1]
            j = rightBoundIdx
            while j >= leftMostIdx
                lit3 = vArr[st + j + 1]
                if retrieveAndNode(lit1, lit3, hRk, hRv, hRcap) != EMPTY32
                    if lit3 != lit2
                        vArr[st + j + 1] = lit2
                        vArr[st + rightBoundIdx + 1] = lit3
                        t = vLev[st + j + 1]
                        vLev[st + j + 1] = vLev[st + rightBoundIdx + 1]
                        vLev[st + rightBoundIdx + 1] = t
                    end
                    break
                end
                j -= Int32(1)
            end
        end
    end
    nothing
end

# ---- thrust::shuffle(thrust::seq, ..., thrust::default_random_engine(idx)) ----
# default_random_engine is minstd_rand (48271, 0, 2^31 - 1); shuffle_copy draws 24
# Feistel round keys with uniform_int_distribution<uint32_t> and gathers in[key]
# for the bijection images key < m of 0 .. 2^bits - 1, in order.
@inline minstd_next(x::UInt32) = UInt32((UInt64(x) * UInt64(48271)) % UInt64(2147483647))
@inline function minstd_seed(s::UInt32)
    x = s % UInt32(2147483647)
    return x == 0 ? UInt32(1) : x
end
@inline function thrust_u32(x::UInt32)
    r = Float64(x - UInt32(1)) / (1.0 + Float64(UInt32(2147483646) - UInt32(1)))
    return unsafe_trunc(UInt32, r * 4294967296.0)
end
@inline function feistel(val::UInt64, seed::UInt32, L::Int32, R::Int32)
    lmask = (UInt64(1) << L) - UInt64(1)
    rmask = (UInt64(1) << R) - UInt64(1)
    s0 = UInt32(val >> R)
    s1 = UInt32(val & rmask)
    x = minstd_seed(seed)
    for _ in 1:24
        x = minstd_next(x)
        key = thrust_u32(x)
        product = 0xD2B74407B1CE6E93 * UInt64(s0)
        hi = UInt32(product >> 32)
        lo = UInt32(product & 0xffffffff)
        lo = (lo << (R - L)) | (s1 >> L)
        s0 = UInt32(((hi ⊻ key) ⊻ s1) & UInt32(lmask))
        s1 = UInt32(lo & UInt32(rmask))
    end
    return (UInt64(s0) << R) | UInt64(s1)
end
@inline function cipher_bits(m::Int32)
    m <= 16 && return Int32(4)
    i = Int32(0)
    mm = m - Int32(1)
    while mm != 0
        i += Int32(1)
        mm >>= 1
    end
    return i
end
@inline function thrust_shuffle!(vArr, vLev, tArr, tLev, st, m::Int32, seed::UInt32)
    @inbounds for k in Int32(1):m
        tArr[st + k] = vArr[st + k]
        tLev[st + k] = vLev[st + k]
    end
    bits = cipher_bits(m)
    L = bits >> 1
    R = bits - L
    nn = UInt64(1) << bits
    cnt = Int32(0)
    v = UInt64(0)
    while v < nn
        key = feistel(v, seed, L, R)
        if key < UInt64(m)
            cnt += Int32(1)
            @inbounds vArr[st + cnt] = tArr[st + Int32(key) + 1]
            @inbounds vLev[st + cnt] = tLev[st + Int32(key) + 1]
        end
        v += UInt64(1)
    end
    nothing
end

@inline function k_prepareReconstructArrays(i, gathered, vNodeCoverIdMapping, vCoverNodeNewLitMapping,
                                            tab, links, lens, hLk, hLv, hLcap, vArr, vLev, vLens, tArr, tLev,
                                            nPIs, maxCoverLen, sortDecId)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        oldOut = gathered[i]
        curRow = oldOut
        col = Int32(0)
        length = lens[oldOut + 1]
        st = idx * maxCoverLen
        vLens[i] = length
        length == 0 && return nothing
        for k in Int32(0):length - Int32(1)
            if col == COVER_TABLE_NUM_COLS
                col = Int32(0)
                curRow = links[curRow + 1]
            end
            inLit = tab[curRow * COVER_TABLE_NUM_COLS + col + 1]
            col += Int32(1)
            inOldId = AigNodeID(inLit)
            if AigIsPIConst(inOldId, nPIs)
                vArr[st + k + 1] = inLit
                vLev[st + k + 1] = Int32(0)
            else
                newLit = vCoverNodeNewLitMapping[vNodeCoverIdMapping[inOldId + 1] + 1]
                vArr[st + k + 1] = AigNodeNotCond(newLit, AigNodeIsComplement(inLit))
                newId = AigNodeID(newLit)
                if AigIsPIConst(newId, nPIs)
                    vLev[st + k + 1] = Int32(0)
                else
                    vLev[st + k + 1] = reinterpret(Int32, ht_retrieve(hLk, hLv, reinterpret(UInt32, newId), hLcap))
                end
            end
        end
        if sortDecId != 0
            # thrust::sort (seq, stable merge sort) with decreaseLevelIds: stable insertion sort
            for a in Int32(2):length
                x = vArr[st + a]
                lx = vLev[st + a]
                b = a - Int32(1)
                while b >= 1
                    y = vArr[st + b]
                    ly = vLev[st + b]
                    before = lx == ly ? (x > y) : (lx > ly)
                    !before && break
                    vArr[st + b + 1] = y
                    vLev[st + b + 1] = ly
                    b -= Int32(1)
                end
                vArr[st + b + 1] = x
                vLev[st + b + 1] = lx
            end
        else
            thrust_shuffle!(vArr, vLev, tArr, tLev, st, length, reinterpret(UInt32, idx))
            # stable sort with decreaseLevels
            for a in Int32(2):length
                x = vArr[st + a]
                lx = vLev[st + a]
                b = a - Int32(1)
                while b >= 1
                    ly = vLev[st + b]
                    !(lx > ly) && break
                    vArr[st + b + 1] = vArr[st + b]
                    vLev[st + b + 1] = ly
                    b -= Int32(1)
                end
                vArr[st + b + 1] = x
                vLev[st + b + 1] = lx
            end
        end
    end
    nothing
end

@inline function k_addBackLocalArrays(i, vArr, vLev, vLens, vStepValues, vStepMask, vStepLevels, maxCoverLen)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        mask = vStepMask[i]
        mask == 0 && return nothing
        litToInsert = mask == 2 ? reinterpret(Int32, vStepValues[i]) : reinterpret(Int32, vStepValues[i] << 1)
        st = idx * maxCoverLen
        length = vLens[i]
        for k in Int32(1):length
            vArr[st + k] == litToInsert && return nothing
        end
        vArr[st + length + 1] = litToInsert
        vLev[st + length + 1] = reinterpret(Int32, vStepLevels[i])
        vLens[i] = length + Int32(1)
        k = length
        while k > 0
            vLev[st + k + 1] <= vLev[st + k] && break
            t = vArr[st + k + 1]; vArr[st + k + 1] = vArr[st + k]; vArr[st + k] = t
            t = vLev[st + k + 1]; vLev[st + k + 1] = vLev[st + k]; vLev[st + k] = t
            k -= Int32(1)
        end
    end
    nothing
end

@inline function k_recordReconstructedCovers(i, vArr, vLens, gathered, vNodeCoverIdMapping, vCoverNodeNewLitMapping, maxCoverLen)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        newLit = vLens[i] == 0 ? AigConst0 : vArr[idx * maxCoverLen + 1]
        nodeId = gathered[i]
        vCoverNodeNewLitMapping[vNodeCoverIdMapping[nodeId + 1] + 1] = newLit
    end
    nothing
end

@inline function k_markIsCoverOutput(i, lens, marks)
    @inbounds marks[i] = lens[i] != -1 ? Int32(1) : Int32(0)
    nothing
end

# localCoverTravToTable with the per-thread DFS stack in global scratch (stride n).
@inline function coverTravToTable(nodeLit::Int32, f0, f1, nfo, tab, links, lens, nextRow, nPIs::Int32,
                                  stk, sbase::Int32, sstride::Int32)
    superLen = Int32(0)
    top = Int32(-1)
    top += Int32(1); @inbounds stk[sbase + top * sstride] = nodeLit
    outId = AigNodeID(nodeLit)
    @inbounds links[outId + 1] = Int32(0)
    curRow = outId
    col = Int32(0)
    @inbounds while top != -1
        curLit = stk[sbase + top * sstride]
        top -= Int32(1)
        samePolar = false
        chkRow = outId
        chkCol = Int32(0)
        k = Int32(0)
        while k < superLen
            if chkCol == COVER_TABLE_NUM_COLS
                chkCol = Int32(0)
                chkRow = links[chkRow + 1]
            end
            chk = tab[chkRow * COVER_TABLE_NUM_COLS + chkCol + 1]
            if chk == curLit
                samePolar = true
                break
            elseif chk == AigNodeNot(curLit)
                lens[outId + 1] = Int32(0)
                return (Int32(0), superLen)
            end
            k += Int32(1)
            chkCol += Int32(1)
        end
        samePolar && continue
        nodeId = AigNodeID(curLit)
        if curLit != nodeLit && (AigNodeIsComplement(curLit) != 0 || !AigIsNode(nodeId, nPIs) || nfo[nodeId + 1] > 1 ||
                                 top + Int32(2) >= DFS_COVER_STACK_SIZE ||
                                 superLen + Int32(2) * (top + Int32(1)) + Int32(1) >= MAX_LOCAL_COVER_SIZE)
            if col == COVER_TABLE_NUM_COLS
                lastRow = curRow
                curRow = atomic_add_old!(nextRow, 1, Int32(1))
                links[lastRow + 1] = curRow
                links[curRow + 1] = Int32(0)
                col = Int32(0)
            end
            tab[curRow * COVER_TABLE_NUM_COLS + col + 1] = curLit
            col += Int32(1)
            superLen += Int32(1)
            continue
        end
        top += Int32(1); stk[sbase + top * sstride] = f1[nodeId + 1]
        top += Int32(1); stk[sbase + top * sstride] = f0[nodeId + 1]
    end
    @inbounds lens[outId + 1] = superLen
    return (Int32(1), superLen)
end

@inline function k_coverFindingToTable(i, vNodes, vNodesStatus, vLastAppearLevel, f0, f1, nfo,
                                       tab, links, lens, nextRow, nPIs, arrayLen, levelCount, stk)
    @inbounds begin
        nodeId = vNodes[i]
        thisLit = nodeId << 1
        vLastAppearLevel[nodeId + 1] = levelCount
        if links[nodeId + 1] != -1
            superLen = lens[nodeId + 1]
            ret = superLen != 0 ? Int32(1) : Int32(0)
        else
            ret, superLen = coverTravToTable(thisLit, f0, f1, nfo, tab, links, lens, nextRow, nPIs,
                                             stk, Int32(i), arrayLen)
        end
        if ret == 0
            vNodes[i] = Int32(0)
        else
            curRow = nodeId
            col = Int32(0)
            for _ in Int32(1):superLen
                if col == COVER_TABLE_NUM_COLS
                    col = Int32(0)
                    curRow = links[curRow + 1]
                end
                curId = AigNodeID(tab[curRow * COVER_TABLE_NUM_COLS + col + 1])
                col += Int32(1)
                if AigIsNode(curId, nPIs)
                    vNodesStatus[curId + 1] = Int32(1)
                end
            end
        end
    end
    nothing
end

@inline function k_findLevelNodeRanges(i, vLastAppearLevel, ranges, nCovers)
    idx = Int32(i) - Int32(1)
    @inbounds if idx == nCovers - 1
        ranges[vLastAppearLevel[i] + 1] = idx + Int32(1)
    elseif vLastAppearLevel[i] < vLastAppearLevel[i + 1]
        ranges[vLastAppearLevel[i] + 1] = idx + Int32(1)
    end
    nothing
end

@inline function k_parseOutputRes(i, keys, hOk, hOv, hOcap, vFanin0New, vFanin1New, vNumFanoutsNew, nPIs)
    @inbounds begin
        oldLit0, oldLit1 = unbindAndNodeKeys(keys[i])
        oldId0 = reinterpret(Int32, oldLit0 >> 1)
        oldId1 = reinterpret(Int32, oldLit1 >> 1)
        newId0 = AigIsPIConst(oldId0, nPIs) ? oldId0 : reinterpret(Int32, ht_retrieve(hOk, hOv, reinterpret(UInt32, oldId0), hOcap))
        newId1 = AigIsPIConst(oldId1, nPIs) ? oldId1 : reinterpret(Int32, ht_retrieve(hOk, hOv, reinterpret(UInt32, oldId1), hOcap))
        vFanin0New[nPIs + 1 + i] = AigNodeLitCond(newId0, oldLit0 & 1)
        vFanin1New[nPIs + 1 + i] = AigNodeLitCond(newId1, oldLit1 & 1)
        JACC.@atomic :monotonic vNumFanoutsNew[newId0 + 1] += Int32(1)
        JACC.@atomic :monotonic vNumFanoutsNew[newId1 + 1] += Int32(1)
    end
    nothing
end

@inline function k_processPO(i, pOuts, vNodeCoverIdMapping, vCoverNodeNewLitMapping, hOk, hOv, hOcap,
                             vNewOuts, vNumFanoutsNew, nPIs, flagPI)
    @inbounds begin
        oldLit = pOuts[i]
        oldId = AigNodeID(oldLit)
        if AigIsPIConst(oldId, nPIs)
            vNewOuts[i] = oldLit
            JACC.@atomic :monotonic vNumFanoutsNew[oldId + 1] += Int32(1)
        else
            newLit = vCoverNodeNewLitMapping[vNodeCoverIdMapping[oldId + 1] + 1]
            outId = reinterpret(Int32, ht_retrieve(hOk, hOv, reinterpret(UInt32, AigNodeID(newLit)), hOcap))
            if outId == -1
                # CUDA printf("oldId: ..."): reported from the host
                flagPI[1] = Int32(i)
                outId = AigNodeID(newLit)
            end
            vNewOuts[i] = AigNodeLitCond(outId, AigNodeIsComplement(oldLit) ⊻ AigNodeIsComplement(newLit))
            JACC.@atomic :monotonic vNumFanoutsNew[outId + 1] += Int32(1)
        end
    end
    nothing
end

isOneI32(x::Int32) = x == 1
isNotMinusOneI32(x::Int32) = x != -1

# thrust::reduce(max) of the masked new ids, as an atomic max into red[2]
@inline function k_maskedValue(i, red, vals, mask)
    @inbounds if mask[i] == 1
        v = vals[i]
        red[2] < v && JACC.@atomic :monotonic red[2] max v
    end
    nothing
end

function balancePerformV2(nObjs, nPIs, nPOs, nNodes, d_pFanin0, d_pFanin1, d_pOuts, d_pNumFanouts, sortDecId)
    nObjs = Int32(nObjs); nPIs = Int32(nPIs)
    levelCount = 0
    start_t = hrClock()
    globalListLen = max(nPOs, 131072)
    vNodes = JACC.array(Int32, nObjs)
    vNodesFilter = JACC.array(Int32, globalListLen)
    copyto!(vNodes, 1, d_pOuts, 1, nPOs)
    vNodesStatus = JACC.array(Int32, nObjs)
    vNodesIndices = JACC.array(Int32, nObjs)
    vCanonTable = devfill(Int32, nObjs, 0)
    vLastAppearLevel = devfill(Int32, nObjs, -1)
    vLastAppearLevelNodes = JACC.array(Int32, nObjs)
    vCoverTable = JACC.array(Int32, 2 * nObjs * COVER_TABLE_NUM_COLS)
    vCoverTableLinks = devfill(Int32, 2 * nObjs, -1)
    vCoverTableLens = devfill(Int32, nObjs, -1)
    nCoverTableNext = todev(Int32[nObjs])
    isEnd = todev(Int32[1])
    stk = JACC.array(Int32, Int(nObjs) * DFS_COVER_STACK_SIZE)

    currLen = nPOs
    launch(nPOs, k_checkCoverTravEnd, isEnd, vNodes, vNodesFilter, vCanonTable, nPIs)
    isEndH = getone(isEnd, 1)
    if isEndH == 0
        tmp = JACC.array(Int32, nPOs)
        currLen = remove_if!(vNodes, vNodesFilter, nPOs, x -> x != Int32(1), tmp)
    end
    if isEndH != 0 || currLen == 0
        return nothing
    end
    sequence!(vNodesIndices, nObjs)
    while true
        fill!(vNodesStatus, Int32(0))
        launch(currLen, k_coverFindingToTable, vNodes, vNodesStatus, vLastAppearLevel, d_pFanin0, d_pFanin1, d_pNumFanouts,
               vCoverTable, vCoverTableLinks, vCoverTableLens, nCoverTableNext, nPIs, Int32(currLen), Int32(levelCount), stk;
               threads = THREAD_PER_BLOCK)
        currLen = copy_if!(vNodes, vNodesIndices, vNodesStatus, nObjs, isOneI32)
        levelCount += 1
        currLen > 0 || break
    end
    JACC.synchronize()
    finalize(stk)
    phase1_t = hrClock()
    @printf("Phase 1 time: %f\n", (phase1_t - start_t) / NS_PER_SEC)

    maxCoverLen = Int32(maximum(vCoverTableLens))
    @printf("Max cover len: %d\n", maxCoverLen)

    # ---- phase 2 ----
    phase2_start_t = hrClock()
    vNodeCoverIdMapping = JACC.array(Int32, nObjs)
    levelHT = HashTable(UInt32, trunc(Int, nObjs / BAL_HT_LOAD_FACTOR))
    reconHT = HashTable(UInt64, trunc(Int, nObjs / BAL_HT_LOAD_FACTOR))

    launch(nObjs, k_markIsCoverOutput, vCoverTableLens, vNodeCoverIdMapping)
    accumulate!(+, vNodeCoverIdMapping, vNodeCoverIdMapping)
    nCovers = Int(getone(vNodeCoverIdMapping, nObjs))
    @printf("Total number of covers: %d\n", nCovers)

    # remove_if / remove of the -1 levels, then the stable sort_by_key on levels
    sequence!(vLastAppearLevelNodes, nObjs)
    lvlTmp = JACC.array(Int32, nCovers)
    nodesTmp = JACC.array(Int32, nCovers)
    copy_if!(nodesTmp, vLastAppearLevelNodes, vLastAppearLevel, nObjs, isNotMinusOneI32)
    copy_if!(lvlTmp, vLastAppearLevel, vLastAppearLevel, nObjs, isNotMinusOneI32)
    p = sortperm(lvlTmp)
    copyto!(vLastAppearLevel, 1, lvlTmp[p], 1, nCovers)
    copyto!(vLastAppearLevelNodes, 1, nodesTmp[p], 1, nCovers)
    finalize(lvlTmp); finalize(nodesTmp)

    vLastAppearLevelRanges = JACC.array(Int32, levelCount)
    launch(nCovers, k_findLevelNodeRanges, vLastAppearLevel, vLastAppearLevelRanges, Int32(nCovers))
    @printf("*** Max Level: %d\n", getone(vLastAppearLevel, nCovers))

    iterLen = 32768
    levelRanges = tohost(vLastAppearLevelRanges, levelCount)
    maxReadyCovers = Int(levelRanges[1])
    for k in 2:levelCount
        maxReadyCovers = max(maxReadyCovers, Int(levelRanges[k] - levelRanges[k - 1]))
    end
    maxReadyCovers = min(maxReadyCovers, iterLen)

    vCoverNodeNewLitMapping = devfill(Int32, nCovers + 1, -1)
    vArr = JACC.array(Int32, maxReadyCovers * maxCoverLen)
    vLev = JACC.array(Int32, maxReadyCovers * maxCoverLen)
    tArr = JACC.array(Int32, maxReadyCovers * maxCoverLen)
    tLev = JACC.array(Int32, maxReadyCovers * maxCoverLen)
    vLens = JACC.array(Int32, maxReadyCovers)
    vStepKeys = JACC.array(UInt64, maxReadyCovers)
    vStepValues = JACC.array(UInt32, maxReadyCovers)
    vStepMask = JACC.array(Int32, maxReadyCovers)
    vStepLevels = JACC.array(UInt32, maxReadyCovers)
    red = JACC.array(UInt32, 2)

    nReconstructed = 0
    newIdCounter = Int32(nPIs + 1)
    lc = levelCount - 1
    while lc >= 0
        readyStart = lc == 0 ? 0 : Int(levelRanges[lc])
        nReady = Int(levelRanges[lc + 1]) - readyStart
        nReconstructed += nReady
        inner = cld(nReady, iterLen)
        for it in 0:inner - 1
            thisStart = readyStart + it * iterLen
            thisReady = it == inner - 1 ? nReady - (inner - 1) * iterLen : iterLen
            gathered = view(vLastAppearLevelNodes, thisStart + 1:thisStart + thisReady)
            launch(thisReady, k_prepareReconstructArrays, gathered, vNodeCoverIdMapping, vCoverNodeNewLitMapping,
                   vCoverTable, vCoverTableLinks, vCoverTableLens, levelHT.keys, levelHT.values, levelHT.capacity,
                   vArr, vLev, vLens, tArr, tLev, nPIs, maxCoverLen, Int32(sortDecId); threads = THREAD_PER_BLOCK)
            while true
                fill!(red, UInt32(0))
                launch(thisReady, k_sharedNodeDrivenPermute, vArr, vLev, vLens, reconHT.keys, reconHT.values,
                       reconHT.capacity, maxCoverLen; threads = THREAD_PER_BLOCK)
                launch(thisReady, k_prepareDataToInsert, vArr, vLev, vLens, vStepKeys, vStepValues, vStepMask, vStepLevels,
                       reconHT.keys, reconHT.values, reconHT.capacity, levelHT.keys, levelHT.values, levelHT.capacity,
                       newIdCounter, nPIs, maxCoverLen, red; threads = THREAD_PER_BLOCK)
                maxMask = getone(red, 1)
                maxMask == 0 && break
                insert_batch_masked!(reconHT, vStepKeys, vStepValues, vStepMask, thisReady)
                retrieve_batch_masked!(reconHT, vStepKeys, vStepValues, vStepMask, thisReady)
                launch(thisReady, k_maskedValue, red, vStepValues, vStepMask)
                maxId = getone(red, 2)
                if maxId != 0
                    newIdCounter = reinterpret(Int32, maxId) + Int32(1)
                end
                insert_batch_masked!(levelHT, vStepValues, vStepLevels, vStepMask, thisReady)
                launch(thisReady, k_addBackLocalArrays, vArr, vLev, vLens, vStepValues, vStepMask, vStepLevels, maxCoverLen)
            end
            launch(thisReady, k_recordReconstructedCovers, vArr, vLens, gathered, vNodeCoverIdMapping,
                   vCoverNodeNewLitMapping, maxCoverLen)
        end
        lc -= 1
    end
    @printf("Reconstruct complete! #reconstructed covers = %d\n", nReconstructed)

    vReconKeys = JACC.array(UInt64, nObjs)
    vReconIds = JACC.array(UInt32, nObjs)
    nEntries = retrieve_all!(reconHT, vReconKeys, vReconIds, nObjs)

    outHT = HashTable(UInt32, trunc(Int, nEntries / BAL_HT_LOAD_FACTOR))
    vOutIds = JACC.array(UInt32, max(nEntries, 1))
    sequence!(vOutIds, nEntries, nPIs + 1, 1)
    insert_batch!(outHT, vReconIds, vOutIds, nEntries)

    nObjsNew = nEntries + nPIs + 1
    vFanin0New = JACC.array(Int32, nObjsNew)
    vFanin1New = JACC.array(Int32, nObjsNew)
    vNumFanoutsNew = devfill(Int32, nObjsNew, 0)
    copyto!(vFanin0New, 1, d_pFanin0, 1, nPIs + 1)
    copyto!(vFanin1New, 1, d_pFanin1, 1, nPIs + 1)
    launch(nEntries, k_parseOutputRes, vReconKeys, outHT.keys, outHT.values, outHT.capacity,
           vFanin0New, vFanin1New, vNumFanoutsNew, nPIs)
    vNewOuts = JACC.array(Int32, nPOs)
    flagPI = todev(Int32[0])
    launch(nPOs, k_processPO, d_pOuts, vNodeCoverIdMapping, vCoverNodeNewLitMapping, outHT.keys, outHT.values,
           outHT.capacity, vNewOuts, vNumFanoutsNew, nPIs, flagPI)
    if getone(flagPI, 1) != 0
        println("(balance: a PO maps to a PI or constant)")
    end
    @printf("#nodes = %d\n", nEntries)

    for a in (vNodes, vNodesFilter, vNodesStatus, vNodesIndices, vCanonTable, vCoverTable, vCoverTableLinks,
              vCoverTableLens, nCoverTableNext, vLastAppearLevel, vLastAppearLevelNodes, vLastAppearLevelRanges,
              vNodeCoverIdMapping, vCoverNodeNewLitMapping, vArr, vLev, tArr, tLev, vLens, vStepKeys, vStepValues,
              vStepMask, vStepLevels, red, vReconKeys, vReconIds, vOutIds, isEnd, flagPI)
        finalize(a)
    end
    freeht!(levelHT); freeht!(reconHT); freeht!(outHT)
    JACC.synchronize()
    phase2_t = hrClock()
    @printf("Phase 2 time: %f\n", (phase2_t - phase2_start_t) / NS_PER_SEC)
    @printf("Total time: %f\n", (phase2_t - start_t) / NS_PER_SEC)
    return (vFanin0New, vFanin1New, vNumFanoutsNew, vNewOuts, nEntries)
end
