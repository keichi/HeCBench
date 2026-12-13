# strash.cu: level-wise GPU structural hashing (and the CPU variant, st -c).

@inline function k_markDanglingNodesIter(idx, f0, f1, nfo, marks, nPIs)
    nodeId = Int32(idx) + nPIs
    @inbounds if marks[idx] == 0 && nfo[nodeId + 1] == 0
        marks[idx] = Int32(1)
        id0 = AigNodeID(f0[nodeId + 1])
        id1 = AigNodeID(f1[nodeId + 1])
        JACC.@atomic :monotonic nfo[id0 + 1] -= Int32(1)
        JACC.@atomic :monotonic nfo[id1 + 1] -= Int32(1)
    end
    nothing
end

@inline function k_markReadyNodes(i, f0, f1, vRemain, vOld2NewLit, marks)
    @inbounds begin
        nodeId = vRemain[i]
        id0 = AigNodeID(f0[nodeId + 1])
        id1 = AigNodeID(f1[nodeId + 1])
        marks[i] = (vOld2NewLit[id0 + 1] != -1 && vOld2NewLit[id1 + 1] != -1) ? Int32(1) : Int32(0)
    end
    nothing
end

@inline function k_insertLevelNodes(i, vReady, vOld2NewLit, f0, f1, hk, hv, cap, vKeysBuffer, idCounter)
    idx = Int32(i) - Int32(1)
    @inbounds begin
        nodeId = vReady[i]
        lit0 = f0[nodeId + 1]
        lit1 = f1[nodeId + 1]
        id0 = AigNodeID(lit0)
        id1 = AigNodeID(lit1)
        lit0 = AigNodeNotCond(vOld2NewLit[id0 + 1], AigNodeIsComplement(lit0))
        lit1 = AigNodeNotCond(vOld2NewLit[id1 + 1], AigNodeIsComplement(lit1))
        if lit0 > lit1
            lit0, lit1 = lit1, lit0
        end
        key = formAndNodeKey(lit0, lit1)
        vKeysBuffer[i] = key
        if checkTrivialAndCases(lit0, lit1) == EMPTY32
            ht_insert_min!(hk, hv, key, reinterpret(UInt32, idCounter + idx), cap)
        end
    end
    nothing
end

@inline function k_updateLevelNodesNewIds(i, vReady, vOld2NewLit, vKeysBuffer, hk, hv, cap)
    @inbounds begin
        nodeId = vReady[i]
        key = vKeysBuffer[i]
        lit0, lit1 = unbindAndNodeKeys(key)
        t = checkTrivialAndCases(reinterpret(Int32, lit0), reinterpret(Int32, lit1))
        if t == EMPTY32
            t = ht_retrieve(hk, hv, key, cap) << 1
        end
        vOld2NewLit[nodeId + 1] = reinterpret(Int32, t)
    end
    nothing
end

@inline function k_assignOld2NewConsecutiveIds(i, vOldIds, vMap, nPIs)
    idx = Int32(i) - Int32(1)
    @inbounds if idx <= nPIs + 1
        vMap[i] = idx
    else
        vMap[reinterpret(Int32, vOldIds[idx - nPIs]) + 1] = idx
    end
    nothing
end

@inline function k_unbindKeysReId(i, vOldKeys, vMap, vFanin0New, vFanin1New, nfoNew, nPIs)
    @inbounds begin
        oldLit0, oldLit1 = unbindAndNodeKeys(vOldKeys[i])
        newId0 = vMap[reinterpret(Int32, oldLit0 >> 1) + 1]
        newId1 = vMap[reinterpret(Int32, oldLit1 >> 1) + 1]
        vFanin0New[nPIs + 1 + i] = AigNodeLitCond(newId0, oldLit0 & 1)
        vFanin1New[nPIs + 1 + i] = AigNodeLitCond(newId1, oldLit1 & 1)
        JACC.@atomic :monotonic nfoNew[newId0 + 1] += Int32(1)
        JACC.@atomic :monotonic nfoNew[newId1 + 1] += Int32(1)
    end
    nothing
end

@inline function k_poReId(i, vMap, vOutsNew, nfoNew)
    @inbounds begin
        oldLit = vOutsNew[i]
        newId = vMap[AigNodeID(oldLit) + 1]
        vOutsNew[i] = AigNodeLitCond(newId, AigNodeIsComplement(oldLit))
        JACC.@atomic :monotonic nfoNew[newId + 1] += Int32(1)
    end
    nothing
end

@inline function k_poUpdateId(i, pOuts, vOld2NewLit, vOutsNew)
    @inbounds begin
        oldLit = pOuts[i]
        vOutsNew[i] = AigNodeNotCond(vOld2NewLit[AigNodeID(oldLit) + 1], AigNodeIsComplement(oldLit))
    end
    nothing
end

@inline function k_old2newPI(i, a)
    @inbounds a[i] = Int32(2) * (Int32(i) - Int32(1))
    nothing
end

isNonzeroI32(x::Int32) = x != 0

function strash_gpu(pFanin0, pFanin1, pOuts, pNumFanouts, nObjs, nPIs, nPOs)
    nObjs = Int32(nObjs); nPIs = Int32(nPIs)
    nNodes = nObjs - nPIs - Int32(1)
    @printf("GPU strash: start with nNodes = %d\n", nNodes)
    startTime = hrClock()
    ht = HashTable(UInt64, 2 * nObjs)
    vRemain = JACC.array(Int32, nNodes)
    vReady = JACC.array(Int32, nNodes)
    vMarks = devfill(Int32, nNodes, 0)
    vOld2NewLit = devfill(Int32, nObjs, -1)
    vKeysBuffer = JACC.array(UInt64, nNodes)
    vValuesBuffer = JACC.array(UInt32, nNodes)
    tmp = JACC.array(Int32, nNodes)

    nDangling = 0
    nDanglingNew = 0
    while true
        nDangling = nDanglingNew
        launch(nNodes, k_markDanglingNodesIter, pFanin0, pFanin1, pNumFanouts, vMarks, nPIs)
        nDanglingNew = Int(reduce(+, view(vMarks, 1:nNodes)))
        nDanglingNew == nDangling && break
    end
    @printf("  detected %d dangling nodes\n", nDangling)

    sequence!(vRemain, nNodes, nPIs + 1)
    nRemain = Int(nNodes)
    if nDangling > 0
        nRemain = remove_if!(vRemain, vMarks, nNodes, isNonzeroI32, tmp)
    end
    launch(nPIs + 1, k_old2newPI, vOld2NewLit)

    idCounter = nPIs + Int32(1)
    levelCount = 0
    while nRemain > 0
        launch(nRemain, k_markReadyNodes, pFanin0, pFanin1, vRemain, vOld2NewLit, vMarks)
        nReady = partition!(vReady, tmp, vRemain, vMarks, nRemain, isNonzeroI32)
        nRemain -= nReady
        vRemain, tmp = tmp, vRemain
        launch(nReady, k_insertLevelNodes, vReady, vOld2NewLit, pFanin0, pFanin1, ht.keys, ht.values, ht.capacity,
               vKeysBuffer, idCounter)
        launch(nReady, k_updateLevelNodesNewIds, vReady, vOld2NewLit, vKeysBuffer, ht.keys, ht.values, ht.capacity)
        idCounter += Int32(nReady)
        levelCount += 1
    end

    nNodesNew = retrieve_all!(ht, vKeysBuffer, vValuesBuffer, nNodes)
    nObjsNew = nNodesNew + nPIs + 1
    vMap = vOld2NewLit
    vFanin0New = JACC.array(Int32, nObjsNew)
    vFanin1New = JACC.array(Int32, nObjsNew)
    vOutsNew = JACC.array(Int32, nPOs)
    nfoNew = devfill(Int32, nObjsNew, 0)
    launch(nPOs, k_poUpdateId, pOuts, vOld2NewLit, vOutsNew)
    launch(nObjsNew, k_assignOld2NewConsecutiveIds, vValuesBuffer, vMap, nPIs)
    launch(nNodesNew, k_unbindKeysReId, vKeysBuffer, vMap, vFanin0New, vFanin1New, nfoNew, nPIs)
    launch(nPOs, k_poReId, vMap, vOutsNew, nfoNew)
    JACC.synchronize()
    for a in (vRemain, vReady, vMarks, vOld2NewLit, vKeysBuffer, vValuesBuffer, tmp)
        finalize(a)
    end
    freeht!(ht)
    @printf("GPU strash: finish with nNodes = %d, time = %.2f sec\n", nNodesNew, (hrClock() - startTime) / NS_PER_SEC)
    return (nObjsNew, vFanin0New, vFanin1New, vOutsNew, nfoNew, levelCount)
end
