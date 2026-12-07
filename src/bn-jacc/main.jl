# bn: Bayesian network structure learning (order-graph MCMC).
# Ported from bn-cuda. Usage: julia --project=../jacc-common main.jl <path to output file> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# data45.h: NODE_N, STATE_N, DATA_N and the synthesized data set
const NODE_N = 45
const STATE_N = 2
const DATA_N = 600
const data = let s = read(joinpath(@__DIR__, "..", "bn-cuda", "data45.h"), String)
    body = s[findfirst('{', s) + 1:findfirst('}', s) - 1]
    d = Int32[parse(Int32, m.match) for m in eachmatch(r"-?\d+", body)]
    @assert length(d) == DATA_N * NODE_N
    d
end

const HIGHEST = 3
const ITER = 100
const WORKLOAD = 1

# C(n, a) as written: falling product, then divided by a, a-1, ...
@inline function D_C(n::Int32, a::Int32)
    res = Int32(1)
    for _ in Int32(1):a
        res *= n
        n -= Int32(1)
    end
    for _ in Int32(1):a
        res = Core.Intrinsics.sdiv_int(res, a)
        a -= Int32(1)
    end
    return res
end

# D_findComb: the l-th parent combination of n candidates, as 4 values (-1 = none)
@inline function D_findComb(l::Int32, n::Int32)
    comb = (Int32(-1), Int32(-1), Int32(-1), Int32(-1))
    l == Int32(0) && return comb
    sum = Int32(0)
    k = Int32(1)
    while sum < l
        sum += D_C(n, k)
        k += Int32(1)
    end
    k -= Int32(1)
    l -= sum - D_C(n, k)
    low = Int32(0)
    pos = 1
    while k > Int32(1)
        sum = Int32(0)
        s = Int32(1)
        while sum < l
            sum += D_C(n - s, k - Int32(1))
            s += Int32(1)
        end
        s -= Int32(1)
        k -= Int32(1)
        l -= sum - D_C(n - s, k)
        low += s
        comb = Base.setindex(comb, low, pos)
        pos += 1
        n -= s
    end
    return Base.setindex(comb, low + l, pos)
end

# D_findindex(arr, size) with arr = (0, p1, p2, p3, p4)
@inline function D_findindex(arr::NTuple{5, Int32}, size::Int32)
    size == Int32(0) && return Int32(0)  # empty parent set maps to slot 0
    index = Int32(0)
    for i in Int32(1):(size - Int32(1))
        index += D_C(Int32(NODE_N - 1), i)
    end
    for i in Int32(1):(size - Int32(1))
        for j in (arr[i] + Int32(1)):(arr[i + 1] - Int32(1))
            index += D_C(Int32(NODE_N - 1) - j, size - i)
        end
    end
    return index + arr[size + 1] - arr[size]
end

# genScoreKernel. The per-thread arrays become values: pre[j] (all nodes but
# `node`) is computed, and state[] (a base-STATE_N counter advanced by
# D_getState, STATE_N = 2) is the bits of the state number t. The local
# score is accumulated in a register and added once (0 + the same sums).
@inline function genScoreKernel(id, sizepernode::Int32, D_localscore, D_data, D_LG)
    id = (id - 1) % Int32
    id < sizepernode || return nothing
    parent = D_findComb(id, Int32(NODE_N - 1))
    parN = Int32(0)
    for i in 1:4
        parent[i] > Int32(0) && (parN += Int32(1))
    end
    for node in Int32(0):Int32(NODE_N - 1)
        index = sizepernode * node + id + Int32(1)
        # parent columns: pre[parent[t2]]
        Base.Cartesian.@nexprs 4 q -> (col_q = parent[q] - Int32(1) < node ? parent[q] - Int32(1) : parent[q])
        acc = 0.0f0
        nstates = Int32(1) << parN  # STATE_N^parN
        for t in Int32(0):(nstates - Int32(1))
            n0 = Int32(0)
            n1 = Int32(0)
            @inbounds for t1 in Int32(0):Int32(DATA_N - 1)
                row = t1 * Int32(NODE_N) + Int32(1)
                flag = true
                Base.Cartesian.@nexprs 4 q -> begin
                    if flag && Int32(q - 1) < parN && D_data[row + col_q] != (t >> (q - 1)) & Int32(1)
                        flag = false
                    end
                end
                flag || continue
                if D_data[row + node] == Int32(0)
                    n0 += Int32(1)
                else
                    n1 += Int32(1)
                end
            end
            ls = 0.0f0
            @inbounds ls += D_LG[n0 + Int32(1)]
            @inbounds ls += D_LG[n1 + Int32(1)]
            tmp = Int32(STATE_N - 1) + n0 + n1
            @inbounds ls -= D_LG[tmp + Int32(1)]
            @inbounds ls += D_LG[STATE_N]
            acc += ls
        end
        @inbounds D_localscore[index] += acc
    end
    return nothing
end

# pre[k] of computeKernel: the k-th (1-based) node set in the parent mask
@inline function nth_set(mask::UInt64, k::Int32)
    for _ in Int32(2):k
        mask &= mask - UInt64(1)
    end
    return trailing_zeros(mask) % Int32
end

# computeKernel, per-thread part: the best local score over the thread's
# tasks, kept for the block reduction below (lsinblock in shared memory in
# the original).
@inline function computeKernel(id, taskperthr::Int32, sizepernode::Int32, D_localscore,
                               D_parent, node::Int32, total::Int32, ls_thr, bp_thr)
    id0 = (id - 1) % Int32
    mask = UInt64(0)
    posN = Int32(1)
    for i in 0:(NODE_N - 1)
        if @inbounds D_parent[i + 1]
            mask |= UInt64(1) << i
            posN += Int32(1)
        end
    end
    bestls = -999999999999999.0f0
    bestparent = (Int32(0), Int32(0), Int32(0), Int32(0))
    i = Int32(0)
    while i < taskperthr && (id0 * taskperthr + i) < total
        comb = D_findComb(id0 * taskperthr + i, posN - Int32(1))
        parN = Int32(0)
        mapped = comb
        while parN < Int32(4)
            p = comb[parN + 1]
            p < Int32(0) && break
            pre = nth_set(mask, p)
            mapped = Base.setindex(mapped, pre > node ? pre : pre + Int32(1), parN + 1)
            parN += Int32(1)
        end
        # leading 0 expected by D_findindex; entries past parN keep comb's values
        parent = (Int32(0), mapped[1], mapped[2], mapped[3], mapped[4])
        index = D_findindex(parent, parN) + sizepernode * node
        ls = @inbounds D_localscore[index + Int32(1)]
        if ls > bestls
            bestls = ls
            bestparent = (parent[2], parent[3], parent[4], parent[5])
        end
        i += Int32(1)
    end
    @inbounds ls_thr[id] = bestls
    Base.Cartesian.@nexprs 4 q -> (@inbounds bp_thr[4 * (id - 1) + q] = bestparent[q])
    return nothing
end

# computeKernel, after the first __syncthreads: the block's tree reduction on
# lsinblock (the per-thread scores, overwritten with thread indices as the
# original does), thread 0's index chase, and the winner's parents. One work
# item per block; the pairs (tid, tid + i) of a level are disjoint, so a
# sequential pass gives the same result.
@inline function computeReduce(bid, ls_thr, bp_thr, D_Score, D_resP)
    base = (bid - 1) * 256
    @inbounds begin
        i = 128
        while i >= 1
            for tid in 0:(i - 1)
                a = ls_thr[base + tid + 1]
                b = ls_thr[base + tid + i + 1]
                if b > a && b < 0
                    ls_thr[base + tid + 1] = b
                    ls_thr[base + tid + i + 1] = Float32(tid + i)
                elseif b < a && a < 0
                    ls_thr[base + tid + i + 1] = Float32(tid)
                elseif a > 0 && b < 0
                    ls_thr[base + tid + 1] = b
                    ls_thr[base + tid + i + 1] = Float32(tid + i)
                elseif a < 0 && b > 0
                    ls_thr[base + tid + i + 1] = Float32(tid)
                end
            end
            i ÷= 2
        end
        D_Score[bid] = ls_thr[base + 1]
        t = Int32(0)
        k = 0
        while k < 7 && t < Int32(128) && t >= Int32(0)
            t = unsafe_trunc(Int32, ls_thr[base + (1 << k) + t + 1])
            k += 1
        end
        if t >= Int32(0) && t < Int32(256)  # tid == (int)lsinblock[0]
            for q in 1:4
                D_resP[4 * (bid - 1) + q] = bp_thr[4 * (base + t) + q]
            end
        end
    end
    return nothing
end

# --- host side (main.cu, reference.h) ---
mutable struct State
    rng::CRand
    sizepernode::Int
    preScore::Float32
    score::Float32
    maxScore::Vector{Float32}
    orders::Matrix{Bool}
    preOrders::Matrix{Bool}
    preGraph::Matrix{Bool}
    bestGraph::Array{Bool, 3}
    graph::Matrix{Bool}
end

rand_(st) = Int(crand(st.rng))

C(n, a) = D_C(Int32(n), Int32(a))

function initial(st)
    tmp = 1
    for i in 1:4
        tmp += C(NODE_N - 1, i)
    end
    st.sizepernode = tmp
    o = st.orders
    fill!(o, false)
    for i in 1:NODE_N, j in 1:(i - 1)
        o[i, j] = true
    end
    r = rand_(st) % 10000
    for _ in 1:r
        a = rand_(st) % NODE_N + 1
        b = rand_(st) % NODE_N + 1
        for j in 1:NODE_N
            o[j, a], o[j, b] = o[j, b], o[j, a]
        end
        for j in 1:NODE_N
            o[a, j], o[b, j] = o[b, j], o[a, j]
        end
    end
    st.preOrders .= o
end

function genOrders(st)
    a = rand_(st) % NODE_N + 1
    b = rand_(st) % NODE_N + 1
    o = st.orders
    for j in 1:NODE_N
        o[a, j], o[b, j] = o[b, j], o[a, j]
    end
    for j in 1:NODE_N
        o[j, a], o[j, b] = o[j, b], o[j, a]
    end
end

function ConCore(st)
    tmp = Float32(log((rand_(st) % 100000) / 100000.0))
    if tmp < (st.score - st.preScore)
        st.preOrders .= st.orders
        st.preGraph .= st.graph
        st.preScore = st.score
        return 1
    end
    return 0
end

function Pre_logGamma()
    LG = zeros(Float32, DATA_N + 2)
    LG[1] = 0.0f0  # log(0!) = 0; Nij counts can be zero
    LG[2] = Float32(log(1.0))
    i = 2.0f0
    while i <= DATA_N + 1
        LG[Int(i) + 1] = LG[Int(i)] + log(i)  # logf((float)i), float sum
        i += 1.0f0
    end
    return LG
end

function swapGraph(st, a, b)
    for i in 1:NODE_N, j in 1:NODE_N
        st.bestGraph[a, i, j], st.bestGraph[b, i, j] = st.bestGraph[b, i, j], st.bestGraph[a, i, j]
    end
end

function sortGraph(st)
    ms = st.maxScore
    for j in 1:(HIGHEST - 1)
        mx = ms[j]
        maxi = j
        for i in (j + 1):HIGHEST
            if ms[i] > mx
                mx = ms[i]
                maxi = i
            end
        end
        swapGraph(st, j, maxi)
        tmp = ms[j]
        ms[j] = mx
        ms[maxi] = tmp
    end
end

# genScore_ref (an OpenMP loop over id in the original; the CMake build has no -fopenmp)
function genScore_ref(sizepernode, localscore, data, LG)
    Threads.@threads for id in 0:(sizepernode - 1)
        parent = D_findComb(Int32(id), Int32(NODE_N - 1))
        parN = count(>(0), parent)
        state = zeros(Int, 5)
        pre = zeros(Int, NODE_N)
        Nij = zeros(Int, STATE_N)
        for node in 0:(NODE_N - 1)
            j = 1
            for i in 0:(NODE_N - 1)
                i != node && (pre[j + 1] = i; j += 1)
            end
            state[1:parN] .= 0
            index = sizepernode * node + id + 1
            for t in 0:(STATE_N^parN - 1)
                if t >= 1  # HincrS
                    n = 1
                    state[n] += 1
                    while state[n] >= 2 && n <= 5
                        state[n] = 0
                        n += 1
                        n <= 5 && (state[n] += 1)
                    end
                end
                ls = 0.0f0
                fill!(Nij, 0)
                for t1 in 0:(DATA_N - 1)
                    flag = true
                    for t2 in 1:parN
                        if data[t1 * NODE_N + pre[parent[t2] + 1] + 1] != state[t2]
                            flag = false
                            break
                        end
                    end
                    flag || continue
                    Nij[data[t1 * NODE_N + node + 1] + 1] += 1
                end
                tmp = STATE_N - 1
                for t1 in 1:STATE_N
                    ls += LG[Nij[t1] + 1]
                    tmp += Nij[t1]
                end
                ls -= LG[tmp + 1]
                ls += LG[STATE_N]
                localscore[index] += ls
            end
        end
    end
end

function computeKernel_ref(sizepernode, localscore, parentMask, node, total)
    bestScore = -999999999999999.0f0
    bestParents = zeros(Int, 4)
    pre = zeros(Int, NODE_N)
    posN = 1
    for i in 0:(NODE_N - 1)
        if parentMask[i + 1]
            pre[posN + 1] = i
            posN += 1
        end
    end
    for task in 0:(total - 1)
        comb = D_findComb(Int32(task), Int32(posN - 1))
        parent = [Int(c) for c in comb]
        parN = 0
        while parN < 4
            parent[parN + 1] < 0 && break
            p = pre[parent[parN + 1] + 1]
            parent[parN + 1] = p > node ? p : p + 1
            parN += 1
        end
        arr = (Int32(0), Int32.(parent)...)
        index = D_findindex(arr, Int32(parN)) + sizepernode * node
        score = localscore[index + 1]
        if score > bestScore
            bestScore = score
            bestParents .= parent
        end
    end
    return bestScore, bestParents
end

function findBestGraph_ref(st, localscore)
    score = 0.0f0
    fill!(st.graph, false)
    for node in 0:(NODE_N - 1)
        posN = count(st.orders[node + 1, :])
        total = C(posN, 4) + C(posN, 3) + C(posN, 2) + posN + 1
        bestScore, bestParents = computeKernel_ref(st.sizepernode, localscore,
                                                   st.orders[node + 1, :], node, total)
        bestpN = 0
        for i in 1:4
            bestParents[i] <= 0 && break
            bestpN += 1
        end
        if bestScore > -99999999.0f0
            for i in 1:bestpN
                if bestParents[i] < node
                    st.graph[node + 1, bestParents[i]] = true
                else
                    st.graph[node + 1, bestParents[i] + 1] = true
                end
            end
            score += bestScore
        end
    end
    return score
end

function findBestGraph(st, D_localscore, D_resP, D_Score, D_parent, ls_thr, bp_thr, parents, scores)
    score = 0.0f0
    bestparent = zeros(Int, 5)
    bestpN = 0
    fill!(st.graph, false)
    for node in 0:(NODE_N - 1)
        bestls = -99999999.0f0
        posN = count(st.orders[node + 1, :])
        total = C(posN, 4) + C(posN, 3) + C(posN, 2) + posN + 1
        blocknum = total ÷ (256 * WORKLOAD) + 1

        fill!(D_resP, Int32(0))
        copyto!(D_parent, st.orders[node + 1, :])
        JACC.parallel_for(range = blocknum * 256, f = computeKernel,
                          args = (Int32(WORKLOAD), Int32(st.sizepernode), D_localscore, D_parent,
                                  Int32(node), Int32(total), ls_thr, bp_thr),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = blocknum, f = computeReduce,
                          args = (ls_thr, bp_thr, D_Score, D_resP),
                          sync = false, shmem_size = 0)
        copyto!(parents, 1, D_resP, 1, blocknum * 4)
        copyto!(scores, 1, D_Score, 1, blocknum)

        for i in 0:(blocknum - 1)
            if scores[i + 1] > bestls
                bestls = scores[i + 1]
                parN = 0
                for tmp in 0:3
                    parents[i * 4 + tmp + 1] < 0 && break
                    bestparent[tmp + 1] = parents[i * 4 + tmp + 1]
                    parN += 1
                end
                bestpN = parN
            end
        end
        if bestls > -99999999.0f0
            for i in 1:bestpN
                if bestparent[i] < node
                    st.graph[node + 1, bestparent[i]] = true
                else
                    st.graph[node + 1, bestparent[i] + 1] = true
                end
            end
            score += bestls
        end
    end
    return score
end

function main(args)
    if length(args) != 2
        @printf("Usage: ./%s <path to output file> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    fpout = try
        open(args[1], "w")
    catch
        @printf("Error: failed to open %s. Exit..\n", args[1])
        exit(255)
    end
    repeat = parse(Int, args[2])

    @printf("NODE_N=%d\nInitialization...\n", NODE_N)

    st = State(CRand(2), 0, -99999999999.0f0, 0.0f0, [-999999999.0f0, 0.0f0, 0.0f0],
               zeros(Bool, NODE_N, NODE_N), zeros(Bool, NODE_N, NODE_N),
               zeros(Bool, NODE_N, NODE_N), zeros(Bool, HIGHEST, NODE_N, NODE_N),
               zeros(Bool, NODE_N, NODE_N))
    initial(st)
    sizepernode = st.sizepernode
    nscore = sizepernode ÷ (256 * WORKLOAD) + 1
    scores = zeros(Float32, nscore)
    parents = zeros(Int32, nscore * 4)
    LG = Pre_logGamma()

    D_data = JACC.array(data)
    D_localscore = JACC.zeros(Float32, NODE_N * sizepernode)
    D_LG = JACC.array(LG)
    D_Score = JACC.zeros(Float32, nscore)
    D_parent = JACC.zeros(Bool, NODE_N)
    D_resP = JACC.zeros(Int32, nscore * 4)
    ls_thr = JACC.zeros(Float32, nscore * 256)
    bp_thr = JACC.zeros(Int32, nscore * 256 * 4)

    grid = sizepernode ÷ 256 + 1
    launch = () -> begin
        fill!(D_localscore, 0.0f0)
        JACC.parallel_for(range = grid * 256, f = genScoreKernel,
                          args = (Int32(sizepernode), D_localscore, D_data, D_LG),
                          sync = false, threads = 256, shmem_size = 0)
    end
    launch()  # JIT warm-up (the scores are reset before each launch)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of genScoreKernel: %f (s)\n", t * 1.0f-9 / repeat)

    localscore = Array(D_localscore)
    localscore_ref = zeros(Float32, NODE_N * sizepernode)
    genScore_ref(sizepernode, localscore_ref, data, LG)
    ok = true
    for i in 1:(NODE_N * sizepernode)
        if abs(localscore[i] - localscore_ref[i]) > 1.0f-3
            ok = false
            break
        end
    end
    @printf("Check genScoreKernel results: %s\n", ok ? "PASS" : "FAIL")

    if ok
        findBestGraph_time = 0
        c = 0
        i = 0
        while i != ITER
            i += 1
            st.orders .= st.preOrders
            tmp = rand_(st) % 6
            for _ in 1:tmp
                genOrders(st)
            end

            start = time_ns()
            st.score = findBestGraph(st, D_localscore, D_resP, D_Score, D_parent, ls_thr, bp_thr, parents, scores)
            findBestGraph_time += time_ns() - start

            score_ref = findBestGraph_ref(st, localscore)
            if abs(st.score - score_ref) > 1.0f-3
                ok = false
                @printf("Check scores error: %f != %f (reference)\n", st.score, score_ref)
                break
            end

            ConCore(st)

            # store the top HIGHEST highest orders
            if c < HIGHEST
                tmp = 1
                for j in 1:c
                    st.maxScore[j] == st.preScore && (tmp = 0)
                end
                if tmp != 0
                    st.maxScore[c + 1] = st.preScore
                    st.bestGraph[c + 1, :, :] .= st.preGraph
                    c += 1
                end
            elseif c == HIGHEST
                sortGraph(st)
                c += 1
            else
                tmp = 1
                for j in 1:HIGHEST
                    if st.maxScore[j] == st.preScore
                        tmp = 0
                        break
                    end
                end
                if tmp != 0 && st.preScore > st.maxScore[HIGHEST]
                    st.maxScore[HIGHEST] = st.preScore
                    st.bestGraph[HIGHEST, :, :] .= st.preGraph
                    b = HIGHEST
                    for a in (HIGHEST - 1):-1:1
                        if st.maxScore[b] > st.maxScore[a]
                            swapGraph(st, a, b)
                            st.maxScore[a], st.maxScore[b] = st.maxScore[b], st.maxScore[a]
                            b = a
                        end
                    end
                end
            end
        end
        @printf("Find best graph time %lf (s)\n", findBestGraph_time * 1e-9)
        @printf("Check findBestGraph results: %s\n", ok ? "PASS" : "FAIL")
    end

    for j in 1:HIGHEST
        @printf(fpout, "score:%f\n", st.maxScore[j])
        print(fpout, "Best Graph:\n")
        for a in 1:NODE_N
            for b in 1:NODE_N
                @printf(fpout, "%d ", st.bestGraph[j, a, b])
            end
            print(fpout, "\n")
        end
        print(fpout, "--------------------------------------------------------------------\n")
    end
    close(fpout)
end

main(ARGS)
