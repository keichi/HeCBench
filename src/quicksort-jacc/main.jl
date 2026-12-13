# quicksort: GPU-Quicksort (Cederman & Tsigas) on uint, float and double keys.
# Ported from quicksort-cuda (quicksort-omp has the same kernels).
# Usage: main.jl <iterations> <width> <height>  (array size = width * height)
# gqsort_kernel and lqsort_kernel keep CUDA's block structure with
# JACC.shared and JACC.sync_workgroup (in-block scans, partition, bitonic
# sort). CUDA's kernels convert keys and pivots to uint; here they stay in T,
# which is the same for the integer-valued inputs (1..N) the benchmark sorts.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CMake build defines neither CPU_DEVICE nor NVIDIA_GPU: default sizes.
const QUICKSORT_BLOCK_SIZE = UInt32(1728)
const GQ = UInt32(128)   # GQSORT_LOCAL_WORKGROUP_SIZE
const LQ = UInt32(128)   # LQSORT_LOCAL_WORKGROUP_SIZE
const SORT_THRESHOLD = UInt32(256)
const EMPTY_RECORD = UInt32(42)

struct WorkRecord{T}
    start::UInt32
    stop::UInt32
    pivot::T
    direction::UInt32
end

struct BlockRecord{T}
    start::UInt32
    stop::UInt32
    pivot::T
    direction::UInt32
    parent::UInt32
end

# parent_record: 5 UInt32 per record (sstart, send, oldstart, oldend, blockcount)
# in a flat array so its fields can be updated atomically.

@inline function median3(x1, x2, x3)
    if x1 < x2
        return x2 < x3 ? x2 : (x1 < x3 ? x3 : x1)
    else
        return x1 < x3 ? x1 : (x2 < x3 ? x3 : x2)
    end
end

# ---------------------------------------------------------------- gqsort_kernel
# shared UInt32: lt[0:GQ] at 1.., gt[0:GQ] at GQ+2.., ltsum, gtsum, lbeg, gbeg
const G_LT = UInt32(0)
const G_GT = GQ + UInt32(1)
const G_LTSUM = UInt32(2) * (GQ + UInt32(1))
const G_GTSUM = G_LTSUM + UInt32(1)
const G_LBEG = G_LTSUM + UInt32(2)
const G_GBEG = G_LTSUM + UInt32(3)
const G_SHN = Int(G_LTSUM + 4)

@inline function gqsort_kernel(gi, d, dn, blocks, parents, result, tmpl)
    sh = shared_inline(tmpl)
    g0 = (gi - 1) % UInt32
    blockid = g0 ÷ GQ
    localid = g0 % GQ
    o = UInt32(1)
    @inbounds begin
        block = blocks[blockid + o]
        start = block.start
        stop = block.stop
        direction = block.direction
        pivot = block.pivot
        pp = block.parent * UInt32(5)
        if direction == UInt32(1)
            s = d
            sn = dn
        else
            s = dn
            sn = d
        end
        sh[G_LT + localid + o] = 0
        sh[G_GT + localid + o] = 0
        JACC.sync_workgroup()

        ltp = UInt32(0)
        gtp = UInt32(0)
        i = start + localid
        while i < stop
            tmp = s[i + o]
            ltp += UInt32(tmp < pivot)
            gtp += UInt32(tmp > pivot)
            i += GQ
        end
        sh[G_LT + localid + o] = ltp
        sh[G_GT + localid + o] = gtp
        JACC.sync_workgroup()

        n = UInt32(0)
        i = UInt32(1)
        while i < GQ
            n = i + i - o
            if (localid & n) == n
                sh[G_LT + localid + o] += sh[G_LT + localid - i + o]
                sh[G_GT + localid + o] += sh[G_GT + localid - i + o]
            end
            JACC.sync_workgroup()
            i <<= 1
        end
        if (localid & n) == n
            sh[G_LT + GQ + o] = sh[G_LTSUM + o] = sh[G_LT + localid + o]
            sh[G_GT + GQ + o] = sh[G_GTSUM + o] = sh[G_GT + localid + o]
            sh[G_LT + localid + o] = 0
            sh[G_GT + localid + o] = 0
        end
        i = GQ ÷ UInt32(2)
        while i >= o
            n = i + i - o
            if (localid & n) == n
                a = sh[G_LT + localid - i + o]; b = sh[G_LT + localid + o]
                sh[G_LT + localid - i + o] = b; sh[G_LT + localid + o] = b + a
                a = sh[G_GT + localid - i + o]; b = sh[G_GT + localid + o]
                sh[G_GT + localid - i + o] = b; sh[G_GT + localid + o] = b + a
            end
            JACC.sync_workgroup()
            i >>= 1
        end

        if localid == 0
            ltsum = sh[G_LTSUM + o]
            gtsum = sh[G_GTSUM + o]
            sh[G_LBEG + o] = (JACC.@atomic :monotonic parents[pp + o] + ltsum).first
            sh[G_GBEG + o] = (JACC.@atomic :monotonic parents[pp + UInt32(2)] - gtsum).first - gtsum
        end
        JACC.sync_workgroup()

        lfrom = sh[G_LBEG + o] + sh[G_LT + localid + o]
        gfrom = sh[G_GBEG + o] + sh[G_GT + localid + o]
        i = start + localid
        while i < stop
            tmp = s[i + o]
            if tmp < pivot
                sn[lfrom + o] = tmp
                lfrom += o
            end
            if tmp > pivot
                sn[gfrom + o] = tmp
                gfrom += o
            end
            i += GQ
        end
        JACC.sync_workgroup()

        if localid == 0
            # seq_cst (CUDA: relaxed atomicSub): orders the other blocks' sn writes
            # before the last block reads them.
            if (JACC.@atomic parents[pp + UInt32(5)] - o).first == 0
                sstart = parents[pp + o]
                send = parents[pp + UInt32(2)]
                oldstart = parents[pp + UInt32(3)]
                oldend = parents[pp + UInt32(4)]
                k = sstart
                while k < send
                    d[k + o] = pivot
                    k += o
                end
                lpivot = sn[oldstart + o]
                gpivot = sn[oldend - o + o]
                if oldstart < sstart
                    lpivot = median3(lpivot, sn[((oldstart + sstart) >> 1) + o], sn[sstart - o + o])
                end
                if send < oldend
                    gpivot = median3(sn[send + o], sn[((oldend + send) >> 1) + o], gpivot)
                end
                direction ⊻= o
                result[blockid + blockid + o] = WorkRecord(oldstart, sstart, lpivot, direction)
                result[blockid + blockid + UInt32(2)] = WorkRecord(send, oldend, gpivot, direction)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------- lqsort_kernel
# shared: T part mys[QB], mysn[QB], temp[ST]; then UInt32 part workstack
# (3 per record), stack depth (pointer + 1), ltsum, gtsum, lt[0:LQ], gt[0:LQ].
const L_MYS = UInt32(0)
const L_MYSN = QUICKSORT_BLOCK_SIZE
const L_TEMP = UInt32(2) * QUICKSORT_BLOCK_SIZE
const L_NT = Int(2 * QUICKSORT_BLOCK_SIZE + SORT_THRESHOLD)
const L_NWS = QUICKSORT_BLOCK_SIZE ÷ SORT_THRESHOLD
l_ub(::Type{T}) where {T} = UInt32(L_NT * sizeof(T) ÷ 4)
l_shn(::Type{T}) where {T} = (n = Int(l_ub(T)) + 3 * Int(L_NWS) + 3 + 2 * Int(LQ + 1); n + n % 2)

Base.@propagate_inbounds function bitonic_sort!(sT, base::UInt32, localid::UInt32)
    o = UInt32(1)
    ulevel = o
    while ulevel < LQ
        j = ulevel
        while j > 0
            pos = base + localid + localid - (localid & (j - o))
            direction = localid & ulevel
            av = sT[pos + o]
            bv = sT[pos + j + o]
            sortThem = av > bv
            greater = sortThem ? av : bv
            lesser = sortThem ? bv : av
            sT[pos + o] = direction != 0 ? greater : lesser
            sT[pos + j + o] = direction != 0 ? lesser : greater
            JACC.sync_workgroup()
            j >>= 1
        end
        ulevel <<= 1
    end
    j = LQ
    while j > 0
        pos = base + localid + localid - (localid & (j - o))
        av = sT[pos + o]
        bv = sT[pos + j + o]
        sortThem = av > bv
        sT[pos + o] = sortThem ? bv : av
        sT[pos + j + o] = sortThem ? av : bv
        JACC.sync_workgroup()
        j >>= 1
    end
end

Base.@propagate_inbounds function sort_threshold!(sT, inb::UInt32, d, d_offset::UInt32,
                                                  start::UInt32, stop::UInt32, localid::UInt32)
    o = UInt32(1)
    T = eltype(d)
    tsum = stop - start
    if tsum == SORT_THRESHOLD
        bitonic_sort!(sT, inb + start, localid)
        i = localid
        while i < SORT_THRESHOLD
            d[d_offset + start + i + o] = sT[inb + start + i + o]
            i += LQ
        end
    elseif tsum > o
        i = localid
        while i < SORT_THRESHOLD
            sT[L_TEMP + i + o] = i < tsum ? sT[inb + start + i + o] : T(typemax(UInt32))
            i += LQ
        end
        JACC.sync_workgroup()
        bitonic_sort!(sT, L_TEMP, localid)
        i = localid
        while i < tsum
            d[d_offset + start + i + o] = sT[L_TEMP + i + o]
            i += LQ
        end
    elseif tsum == o && localid == 0
        d[d_offset + start + o] = sT[inb + start + o]
    end
end

@inline function lqsort_kernel(gi, d, dn, seqs, tmpl)
    sh = shared_inline(tmpl)
    T = eltype(d)
    sT = reinterpret(T, sh)
    UB = l_ub(T)
    WS = UB
    WP = UB + UInt32(3) * L_NWS
    LTSUM = WP + UInt32(1)
    GTSUM = WP + UInt32(2)
    LT = WP + UInt32(3)
    GT = LT + LQ + UInt32(1)
    g0 = (gi - 1) % UInt32
    blockid = g0 ÷ LQ
    localid = g0 % LQ
    o = UInt32(1)
    @inbounds begin
        block = seqs[blockid + o]
        d_offset = block.start
        start = UInt32(0)
        stop = block.stop - d_offset
        direction = o
        if localid == 0
            sh[WP + o] = o
            sh[WS + o] = start
            sh[WS + UInt32(2)] = stop
            sh[WS + UInt32(3)] = direction
        end
        src = block.direction == o ? d : dn
        i = localid
        while i < stop
            sT[L_MYS + i + o] = src[i + d_offset + o]
            i += LQ
        end
        JACC.sync_workgroup()

        while sh[WP + o] > 0
            w = UInt32(3) * (sh[WP + o] - o)
            start = sh[WS + w + o]
            stop = sh[WS + w + UInt32(2)]
            direction = sh[WS + w + UInt32(3)]
            JACC.sync_workgroup()
            if localid == 0
                sh[WP + o] -= o
                sh[LTSUM + o] = 0
                sh[GTSUM + o] = 0
            end
            sb, snb = direction == o ? (L_MYS, L_MYSN) : (L_MYSN, L_MYS)
            sh[LT + localid + o] = 0
            sh[GT + localid + o] = 0
            ltp = UInt32(0)
            gtp = UInt32(0)
            JACC.sync_workgroup()

            pivot = sT[sb + start + o]
            if start < stop
                pivot = median3(pivot, sT[sb + ((start + stop) >> 1) + o], sT[sb + stop - o + o])
            end
            i = start + localid
            while i < stop
                tmp = sT[sb + i + o]
                ltp += UInt32(tmp < pivot)
                gtp += UInt32(tmp > pivot)
                i += LQ
            end
            sh[LT + localid + o] = ltp
            sh[GT + localid + o] = gtp
            JACC.sync_workgroup()

            n = UInt32(0)
            i = o
            while i < LQ
                n = i + i - o
                if (localid & n) == n
                    sh[LT + localid + o] += sh[LT + localid - i + o]
                    sh[GT + localid + o] += sh[GT + localid - i + o]
                end
                JACC.sync_workgroup()
                i <<= 1
            end
            if (localid & n) == n
                sh[LT + LQ + o] = sh[LTSUM + o] = sh[LT + localid + o]
                sh[GT + LQ + o] = sh[GTSUM + o] = sh[GT + localid + o]
                sh[LT + localid + o] = 0
                sh[GT + localid + o] = 0
            end
            i = LQ ÷ UInt32(2)
            while i >= o
                n = i + i - o
                if (localid & n) == n
                    a = sh[LT + localid - i + o]; b = sh[LT + localid + o]
                    sh[LT + localid - i + o] = b; sh[LT + localid + o] = b + a
                    a = sh[GT + localid - i + o]; b = sh[GT + localid + o]
                    sh[GT + localid - i + o] = b; sh[GT + localid + o] = b + a
                end
                JACC.sync_workgroup()
                i >>= 1
            end

            lfrom = start + sh[LT + localid + o]
            gfrom = stop - sh[GT + localid + o + o]
            i = start + localid
            while i < stop
                tmp = sT[sb + i + o]
                if tmp < pivot
                    sT[snb + lfrom + o] = tmp
                    lfrom += o
                end
                if tmp > pivot
                    sT[snb + gfrom + o] = tmp
                    gfrom += o
                end
                i += LQ
            end
            JACC.sync_workgroup()

            ltsum = sh[LTSUM + o]
            gtsum = sh[GTSUM + o]
            i = start + ltsum + localid
            while i < stop - gtsum
                d[i + d_offset + o] = pivot
                i += LQ
            end
            JACC.sync_workgroup()

            if ltsum <= SORT_THRESHOLD
                sort_threshold!(sT, snb, d, d_offset, start, start + ltsum, localid)
            else
                if localid == 0
                    w = UInt32(3) * sh[WP + o]
                    sh[WP + o] += o
                    sh[WS + w + o] = start
                    sh[WS + w + UInt32(2)] = start + ltsum
                    sh[WS + w + UInt32(3)] = direction ⊻ o
                end
                JACC.sync_workgroup()
            end
            if gtsum <= SORT_THRESHOLD
                sort_threshold!(sT, snb, d, d_offset, stop - gtsum, stop, localid)
            else
                if localid == 0
                    w = UInt32(3) * sh[WP + o]
                    sh[WP + o] += o
                    sh[WS + w + o] = stop - gtsum
                    sh[WS + w + UInt32(2)] = stop
                    sh[WS + w + UInt32(3)] = direction ⊻ o
                end
                JACC.sync_workgroup()
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------- host side
function gqsort!(db, dnb, blocks::Vector{BlockRecord{T}}, parents, news) where {T}
    resize!(news, 2 * length(blocks))
    fill!(news, WorkRecord{T}(0, 0, zero(T), EMPTY_RECORD))
    blocksb = JACC.array(blocks)
    parentsb = JACC.array(parents)
    newsb = JACC.array(news)
    JACC.parallel_for(range = length(blocks) * Int(GQ), f = gqsort_kernel,
                      args = (db, dnb, blocksb, parentsb, newsb, SharedZeros{UInt32,G_SHN}()),
                      sync = false, threads = Int(GQ), shmem_size = G_SHN * 4)
    JACC.synchronize()
    copyto!(news, newsb)
    finalize(blocksb); finalize(parentsb); finalize(newsb)
end

function lqsort!(db::AbstractVector{T}, dnb, done) where {T}
    doneb = JACC.array(done)
    N = l_shn(T)
    JACC.parallel_for(range = length(done) * Int(LQ), f = lqsort_kernel,
                      args = (db, dnb, doneb, SharedZeros{UInt32,N}()),
                      sync = false, threads = Int(LQ), shmem_size = N * 4)
    JACC.synchronize()
    finalize(doneb)
end

optp(s, k, m) = UInt64(2.0^floor(log(s * k + m) / log(2.0) + 0.5))

function gpuqsort!(d::Vector{T}, dn::Vector{T}, size::Int) where {T}
    db = JACC.array(d)
    dnb = JACC.array(dn)
    MAXSEQ = Int(optp(size, 0.00009516, 203))
    MAX_SIZE = 12 * max(MAXSEQ, Int(QUICKSORT_BLOCK_SIZE))
    startpivot = UInt32(median3(d[1], d[size ÷ 2 + 1], d[size]))
    work = WorkRecord{T}[]; done = WorkRecord{T}[]; news = WorkRecord{T}[]
    parents = UInt32[]; blocks = BlockRecord{T}[]
    sizehint!(work, MAX_SIZE); sizehint!(done, MAX_SIZE); sizehint!(news, MAX_SIZE)
    sizehint!(parents, 5MAX_SIZE); sizehint!(blocks, MAX_SIZE)
    push!(work, WorkRecord{T}(0, size, T(startpivot), 1))

    while !isempty(work)
        blocksize = 0
        for w in work
            blocksize += max(Int(w.stop - w.start) ÷ MAXSEQ, 1)
        end
        for w in work
            start = Int(w.start); stop = Int(w.stop)
            blockcount = (stop - start + blocksize - 1) ÷ blocksize
            push!(parents, start, stop, start, stop, blockcount - 1)
            np = length(parents) ÷ 5 - 1
            for i in 0:blockcount-2
                bstart = start + blocksize * i
                push!(blocks, BlockRecord{T}(bstart, bstart + blocksize, w.pivot, w.direction, np))
            end
            push!(blocks, BlockRecord{T}(start + blocksize * (blockcount - 1), stop, w.pivot, w.direction, np))
        end
        gqsort!(db, dnb, blocks, parents, news)
        empty!(work); empty!(parents); empty!(blocks)
        for r in news
            if r.direction != EMPTY_RECORD
                if r.stop - r.start <= QUICKSORT_BLOCK_SIZE
                    r.stop - r.start > 0 && push!(done, r)
                else
                    push!(work, r)
                end
            end
        end
        empty!(news)
    end
    for r in work
        r.stop - r.start > 0 && push!(done, r)
    end
    length(done) > 0 && lqsort!(db, dnb, done)
    copyto!(d, 1, db, 1, size)
    finalize(db); finalize(dnb)
    return nothing
end

# CPU quicksort of the original (0-based left/right, inclusive).
function partition!(a, left, right, pivot)
    temp = a[right + 1]; a[right + 1] = pivot; a[left + 1] = temp
    store = left
    for p in left:right-1
        if a[p + 1] < pivot
            a[store + 1], a[p + 1] = a[p + 1], a[store + 1]
            store += 1
        end
    end
    temp = a[store + 1]; a[store + 1] = pivot; a[right + 1] = temp
    return store
end

function cpu_quicksort!(data, left, right)
    nright = partition!(data, left, right, data[left + 1])
    nleft = nright + 1
    if left < nright
        if nright - left > 32
            cpu_quicksort!(data, left, nright)
        else
            sort!(view(data, left+1:nright+1))
        end
    end
    if nleft < right
        if right - nleft > 32
            cpu_quicksort!(data, nleft, right)
        else
            sort!(view(data, nleft+1:right+1))
        end
    end
end

# std::shuffle (libstdc++), copied from src/segment-reduce2-jacc.
function cpp_shuffle!(a, g)
    n = length(a)
    n == 0 && return a
    if typemax(UInt32) ÷ UInt64(n) < UInt64(n)
        for i in 1:n-1
            j = uniform_int(g, 0, i)
            a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        end
        return a
    end
    i = 1
    if n % 2 == 0
        j = uniform_int(g, 0, 1)
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        i += 1
    end
    while i != n
        swap_range = i + 1
        x = uniform_int(g, 0, swap_range * (swap_range + 1) - 1)
        j1, j2 = x ÷ (swap_range + 1), x % (swap_range + 1)
        a[i + 1], a[j1 + 1] = a[j1 + 1], a[i + 1]
        i += 1
        a[i + 1], a[j2 + 1] = a[j2 + 1], a[i + 1]
        i += 1
    end
    return a
end

function verify(ref::Vector{T}, got::Vector{T}, print_each::Bool) where {T}
    print("verifying: ")
    sort!(ref)
    correct = ref == got
    nd = 0
    if !correct
        for i in eachindex(ref)
            if ref[i] != got[i]
                print_each && println("discrepancy at ", i - 1, " ", got[i], " expected ", ref[i])
                nd += 1
            end
        end
    end
    println(correct)
    return correct, nd
end

function test(::Type{T}, arraySize::Int, NUM_ITERATIONS::Int, type_name) where {T}
    @printf("\n\n\n--------------------------------------------------------------------\n")
    @printf("Allocating array size of %d (data type: %s)\n", arraySize, type_name)
    pArray = T.(1:arraySize)
    cpp_shuffle!(pArray, MT19937(19937))

    println("Sorting the regular way...")
    pArrayCopy = copy(pArray)
    t0 = time_ns()
    sort!(pArrayCopy)
    stdSortTime = (time_ns() - t0) * 1e-9
    @printf("Time to sort: %g ms\n", stdSortTime * 1000)

    println("quicksort on the cpu: ")
    copyto!(pArrayCopy, pArray)
    t0 = time_ns()
    cpu_quicksort!(pArrayCopy, 0, arraySize - 1)
    quickSortTime = (time_ns() - t0) * 1e-9
    @printf("Time to sort: %g ms\n", quickSortTime * 1000)
    correct, nd = verify(copy(pArray), pArrayCopy, false)
    correct || println("num_discrepancies: ", nd)

    println("Sorting with GPU quicksort: ")
    original = copy(pArray)
    # untimed JIT warm-up on a small call (the timed region allocates, copies and sorts)
    let m = min(arraySize, 100000)
        w = original[1:m]; wn = copy(w)
        gpuqsort!(w, wn, m)
    end

    times = zeros(NUM_ITERATIONS)
    AverageTime = 0.0
    num_failures = 0
    for k in 1:NUM_ITERATIONS
        copyto!(pArray, original)
        ref = copy(pArray)
        t0 = time_ns()
        gpuqsort!(pArray, pArrayCopy, arraySize)
        totalTime = (time_ns() - t0) * 1e-9
        @printf("Time to sort: %g ms\n", totalTime * 1000)
        times[k] = totalTime
        AverageTime += totalTime
        correct, nd = verify(ref, pArray, true)
        if !correct
            println("num_discrepancies: ", nd)
            num_failures += 1
        end
    end
    @printf(" Number of failures: %d out of %d\n", num_failures, NUM_ITERATIONS)
    AverageTime /= NUM_ITERATIONS
    @printf("Average Time: %g ms\n", AverageTime * 1000)
    stdDev = 0.0; minTime = 1000000.0; maxTime = 0.0
    for k in 1:NUM_ITERATIONS
        stdDev += (AverageTime - times[k])^2
        minTime = min(minTime, times[k])
        maxTime = max(maxTime, times[k])
    end
    if NUM_ITERATIONS > 1
        stdDev = sqrt(stdDev / (NUM_ITERATIONS - 1))
        @printf("Standard Deviation: %g\n", stdDev * 1000)
        @printf("%%error (3*stdDev)/Average: %g%%\n", 3 * stdDev / AverageTime * 100)
        @printf("min time: %g ms\n", minTime * 1000)
        @printf("max time: %g ms\n", maxTime * 1000)
    end
    @printf("Average speedup over CPU quicksort: %g\n", quickSortTime / AverageTime)
    @printf("Average speedup over CPU std::sort: %g\n", stdSortTime / AverageTime)
    println("-------done--------------------------------------------------------")
    return num_failures
end

function main(args)
    if length(args) != 3
        print("Usage: Quicksort [num test iterations] [SurfWidth(^2 only)] [SurfHeight(^2 only)]")
        exit(255)
    end
    iters = parse(Int, args[1])
    arraySize = Int(UInt32(parse(Int, args[2]) * parse(Int, args[3])))
    test(UInt32, arraySize, iters, "uint")
    test(Float32, arraySize, iters, "float")
    test(Float64, arraySize, iters, "double")
    return 0
end

main(ARGS)
