# hybridsort: bucket sort into 1024 divisions, then a float4 merge sort per division.
# Ported from hybridsort-cuda. Usage: julia --project=../jacc-common main.jl r|<input file>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const SIZE = 50000000
const LOG_DIVISIONS = 10
const DIVISIONS = 1 << LOG_DIVISIONS
const BUCKET_WARP_LOG_SIZE = 5
const BUCKET_THREAD_N = 1 << BUCKET_WARP_LOG_SIZE
const BUCKET_BLOCK_MEMORY = DIVISIONS  # BUCKET_WARP_N = 1
const BUCKET_BAND = 128
const HISTOGRAM_BIN_COUNT = 1024

const F4 = NTuple{4,VecElement{Float32}}
@inline f4(x, y, z, w) = (VecElement(x), VecElement(y), VecElement(z), VecElement(w))

# ---------------------------------------------------------------- bucket sort
# The CUDA kernels keep per-warp histograms and per-block bucket counters in
# shared memory (atomicAdd there), then combine them. JACC has no
# block-shared memory, so the atomics go to global memory instead:
# histogram1024 adds each element straight into the 1024 global bins, and
# bucketcount counts into the block's row of prefixoffsets (zeroed first),
# where the original copies its shared counters at the end. The block of an
# element is the one its grid-stride loop would visit it in, so the offsets
# and the bucket layout are the original's; each work item handles one
# element. The order within a bucket depends on atomic order in both, and
# the merge sort makes the result unique. The 0x07FFFFFF masks of the
# shared counters are dropped (counts stay far below 2^27).
@inline function histogram1024(pos, histoOutput, histoInput, minimum::Float32, maximum::Float32)
    @inbounds data4 = unsafe_trunc(UInt32, ((histoInput[pos] - minimum) / (maximum - minimum)) * HISTOGRAM_BIN_COUNT)
    JACC.@atomic :monotonic histoOutput[(data4 & 0x3FF) + 1] += UInt32(1)
    return nothing
end

@inline function find_bucket(elem, pivotpoints)
    idx = Int32(DIVISIONS ÷ 2 - 1)
    jump = Int32(DIVISIONS ÷ 4)
    @inbounds piv = pivotpoints[idx + 1]
    while jump >= 1
        idx = elem < piv ? idx - jump : idx + jump
        @inbounds piv = pivotpoints[idx + 1]
        jump ÷= Int32(2)
    end
    return elem < piv ? idx : idx + Int32(1)
end

@inline function bucketcount(t, input, indice, prefixoffsets, pivotpoints, gsize::Int32)
    tid = (t - 1) % Int32
    blk = (tid % gsize) >> BUCKET_WARP_LOG_SIZE
    @inbounds elem = input[tid + 1]
    idx = find_bucket(elem, pivotpoints)
    old = (JACC.@atomic :monotonic prefixoffsets[blk * Int32(BUCKET_BLOCK_MEMORY) + idx + 1] += UInt32(1)) - UInt32(1)
    @inbounds indice[tid + 1] = reinterpret(Int32, old << LOG_DIVISIONS) + idx
    return nothing
end

@inline function bucketprefix(t, prefixoffsets, offsets, blocks::Int32)
    tid = (t - 1) % Int32
    size = blocks * Int32(BUCKET_BLOCK_MEMORY)
    sum = Int32(0)
    i = tid
    while i < size
        @inbounds x = reinterpret(Int32, prefixoffsets[i + 1])
        @inbounds prefixoffsets[i + 1] = reinterpret(UInt32, sum)
        sum += x
        i += Int32(DIVISIONS)
    end
    @inbounds offsets[tid + 1] = reinterpret(UInt32, sum)
    return nothing
end

@inline function bucketsort_k(t, input, indice, output, prefixoffsets, offsets, gsize::Int32)
    tid = (t - 1) % Int32
    blk = (tid % gsize) >> BUCKET_WARP_LOG_SIZE
    @inbounds elem = input[tid + 1]
    @inbounds id = indice[tid + 1]
    b = id & Int32(DIVISIONS - 1)
    @inbounds base = offsets[b + 1] + prefixoffsets[blk * Int32(BUCKET_BLOCK_MEMORY) + b + 1]
    @inbounds output[base + reinterpret(UInt32, id >> LOG_DIVISIONS) + 1] = elem
    return nothing
end

function calcPivotPoints(histogram, histosize, listsize, divisions, min, max, pivotPoints, histo_width)
    elemsPerSlice = listsize / Float32(divisions)
    startsAt = min
    endsAt = min + histo_width
    we_need = elemsPerSlice
    p_idx = 0
    for i in 1:histosize
        if i == histosize
            if !(p_idx < divisions)
                pivotPoints[p_idx + 1] = startsAt + (we_need / histogram[i]) * histo_width
                p_idx += 1
            end
            break
        end
        while histogram[i] > we_need
            if !(p_idx < divisions)
                @printf("i=%d, p_idx = %d, divisions = %d\n", i - 1, p_idx, divisions)
                exit(0)
            end
            pivotPoints[p_idx + 1] = startsAt + (we_need / histogram[i]) * histo_width
            p_idx += 1
            startsAt += (we_need / histogram[i]) * histo_width
            histogram[i] -= we_need
            we_need = elemsPerSlice
        end
        we_need -= histogram[i]
        startsAt = endsAt
        endsAt += histo_width
    end
    while p_idx < divisions
        pivotPoints[p_idx + 1] = pivotPoints[p_idx]
        p_idx += 1
    end
end

function bucketSort!(d_input, d_output, listsize, sizes, nullElements, minimum, maximum, origOffsets)
    histosize = 1024
    h_offsets = zeros(UInt32, DIVISIONS)
    pivotPoints = zeros(Float32, DIVISIONS)
    blocks = (listsize - 1) ÷ (BUCKET_THREAD_N * BUCKET_BAND) + 1
    gsize = Int32(blocks * BUCKET_THREAD_N)

    d_input_buff = JACC.array(d_input)
    d_offsets_buff = JACC.array(h_offsets)
    JACC.parallel_for(range = listsize, f = histogram1024,
                      args = (d_offsets_buff, d_input_buff, minimum, maximum),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(h_offsets, Array(d_offsets_buff))
    historesult = Float32.(h_offsets)

    calcPivotPoints(historesult, histosize, listsize, DIVISIONS, minimum, maximum, pivotPoints,
                    (maximum - minimum) / Float32(histosize))

    d_pivotPoints_buff = JACC.array(pivotPoints)
    d_indice_buff = JACC.zeros(Int32, listsize)
    d_prefixoffsets_buff = JACC.zeros(UInt32, blocks * BUCKET_BLOCK_MEMORY)
    JACC.parallel_for(range = listsize, f = bucketcount,
                      args = (d_input_buff, d_indice_buff, d_prefixoffsets_buff, d_pivotPoints_buff, gsize),
                      sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = DIVISIONS, f = bucketprefix,
                      args = (d_prefixoffsets_buff, d_offsets_buff, Int32(blocks)),
                      sync = false, threads = 128, shmem_size = 0)
    copyto!(h_offsets, Array(d_offsets_buff))

    origOffsets[1] = 0
    for i in 1:DIVISIONS
        origOffsets[i + 1] = h_offsets[i] + origOffsets[i]
        nullElements[i] = (h_offsets[i] % 4) != 0 ? (h_offsets[i] & ~UInt32(3)) + 4 - h_offsets[i] : 0
    end
    for i in 1:DIVISIONS
        sizes[i] = (h_offsets[i] + nullElements[i]) ÷ 4
    end
    for i in 1:DIVISIONS
        (h_offsets[i] % 4) != 0 && (h_offsets[i] = (h_offsets[i] & ~UInt32(3)) + 4)
    end
    for i in 2:DIVISIONS
        h_offsets[i] = h_offsets[i - 1] + h_offsets[i]
    end
    for i in DIVISIONS:-1:2
        h_offsets[i] = h_offsets[i - 1]
    end
    h_offsets[1] = 0

    copyto!(d_offsets_buff, h_offsets)
    d_bucketOutput = JACC.array(d_output)
    JACC.parallel_for(range = listsize, f = bucketsort_k,
                      args = (d_input_buff, d_indice_buff, d_bucketOutput, d_prefixoffsets_buff, d_offsets_buff, gsize),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(d_output, Array(d_bucketOutput))
    foreach(finalize, (d_bucketOutput, d_input_buff, d_offsets_buff, d_pivotPoints_buff, d_indice_buff,
                       d_prefixoffsets_buff))
end

# ---------------------------------------------------------------- merge sort
@inline function sortElem(r::F4)
    xt, yt, zt, wt = r[1].value, r[2].value, r[3].value, r[4].value
    nr_xt = xt > yt ? yt : xt
    nr_yt = yt > xt ? yt : xt
    nr_zt = zt > wt ? wt : zt
    nr_wt = wt > zt ? wt : zt
    xt = nr_xt > nr_zt ? nr_zt : nr_xt
    yt = nr_yt > nr_wt ? nr_wt : nr_yt
    zt = nr_zt > nr_xt ? nr_zt : nr_xt
    wt = nr_wt > nr_yt ? nr_wt : nr_yt
    return f4(xt, yt > zt ? zt : yt, zt > yt ? zt : yt, wt)
end

@inline function getLowest(a::F4, b::F4)
    ax, ay, az, aw = a[1].value, a[2].value, a[3].value, a[4].value
    bx, by, bz, bw = b[1].value, b[2].value, b[3].value, b[4].value
    return f4(ax < bw ? ax : bw, ay < bz ? ay : bz, az < by ? az : by, aw < bx ? aw : bx)
end

@inline function getHighest(a::F4, b::F4)
    ax, ay, az, aw = a[1].value, a[2].value, a[3].value, a[4].value
    bx, by, bz, bw = b[1].value, b[2].value, b[3].value, b[4].value
    return f4(aw >= bx ? aw : bx, az >= by ? az : by, ay >= bz ? ay : bz, ax >= bw ? ax : bw)
end

@inline function sortElement(gid, result, input)
    @inbounds result[gid] = sortElem(input[gid])
    return nothing
end

@inline function mergeSortPass(t, input, result, constStartAddr, threadsPerDiv::Int32, nrElems::Int32, size::Int32)
    gid = (t - 1) % Int32
    division = gid ÷ threadsPerDiv
    division >= DIVISIONS && return nothing
    int_gid = gid - division * threadsPerDiv
    @inbounds Astart = constStartAddr[division + 1] + int_gid * nrElems
    Bstart = Astart + nrElems ÷ Int32(2)
    @inbounds border = constStartAddr[division + 2]
    Astart >= border && return nothing
    if Bstart >= border
        for i in Int32(0):(border - Astart - Int32(1))
            @inbounds result[Astart + i + 1] = input[Astart + i + 1]
        end
        return nothing
    end
    aidx = Int32(0)
    bidx = Int32(0)
    outidx = Int32(0)
    @inbounds a = input[Astart + aidx + 1]
    @inbounds b = input[Bstart + bidx + 1]
    while true
        @inbounds nextA = input[Astart + aidx + 2]
        nextB = Bstart + bidx + Int32(1) >= size ? f4(0.0f0, 0.0f0, 0.0f0, 0.0f0) : (@inbounds input[Bstart + bidx + 2])
        na = getLowest(a, b)
        nb = getHighest(a, b)
        a = sortElem(na)
        b = sortElem(nb)
        @inbounds result[Astart + outidx + 1] = a
        outidx += Int32(1)
        elemsLeftInA = aidx + Int32(1) < nrElems ÷ Int32(2)
        elemsLeftInB = (bidx + Int32(1) < nrElems ÷ Int32(2)) && (Bstart + bidx + Int32(1) < border)
        if elemsLeftInA
            if elemsLeftInB
                if nextA[1].value < nextB[1].value
                    aidx += Int32(1); a = nextA
                else
                    bidx += Int32(1); a = nextB
                end
            else
                aidx += Int32(1); a = nextA
            end
        else
            if elemsLeftInB
                bidx += Int32(1); a = nextB
            else
                break
            end
        end
    end
    @inbounds result[Astart + outidx + 1] = b
    return nothing
end

@inline function mergepack(t, result, orig, constStartAddr, finalStartAddr, nullElems, width::Int32)
    division, gid = divrem((t - 1) % Int32, width)
    @inbounds fs = finalStartAddr[division + 1]
    @inbounds if fs + gid < finalStartAddr[division + 2]
        result[fs + gid + 1] = orig[constStartAddr[division + 1] * 4 + nullElems[division + 1] + gid + 1]
    end
    return nothing
end

function runMergeSort!(d_origList, listsize, divisions, sizes, nullElements, origOffsets)
    startaddr = zeros(Int32, divisions + 1)
    largestSize = -1
    for i in 1:divisions
        startaddr[i + 1] = startaddr[i] + sizes[i]
        sizes[i] > largestSize && (largestSize = sizes[i])
    end
    largestSize *= 4

    n4 = listsize ÷ 4
    d_resultList_buff = JACC.zeros(Float32, 4 * n4)
    d_origList_buff = JACC.array(d_origList[1:(4 * n4)])
    d_constStartAddr = JACC.array(startaddr)
    res4, orig4 = reinterpret(F4, d_resultList_buff), reinterpret(F4, d_origList_buff)

    JACC.parallel_for(range = n4, f = sortElement, args = (res4, orig4), sync = false, threads = 256, shmem_size = 0)

    nrElems = 2
    swapped = false
    while true
        floatsperthread = nrElems * 4
        threadsPerDiv = ceil(Int, largestSize / Float32(floatsperthread))
        threadsNeeded = threadsPerDiv * divisions
        orig4, res4 = res4, orig4  # swap
        swapped = !swapped
        # launch shape (208 threads, at least 8 blocks) is not honoured
        JACC.parallel_for(range = threadsNeeded, f = mergeSortPass,
                          args = (orig4, res4, d_constStartAddr, Int32(threadsPerDiv), Int32(nrElems), Int32(n4)),
                          sync = false, threads = 208, shmem_size = 0)
        nrElems *= 2
        threadsPerDiv == 1 && break
    end

    width = cld(largestSize, 256) * 256
    d_finalStartAddr = JACC.array(origOffsets)
    d_nullElements = JACC.array(nullElements)
    # mergepack writes the floats of the list that orig4 now views
    origF, resF = swapped ? (d_resultList_buff, d_origList_buff) : (d_origList_buff, d_resultList_buff)
    JACC.parallel_for(range = width * divisions, f = mergepack,
                      args = (origF, resF, d_constStartAddr, d_finalStartAddr, d_nullElements, Int32(width)),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(d_origList, 1, Array(origF), 1, 4 * n4)
    foreach(finalize, (d_resultList_buff, d_origList_buff, d_finalStartAddr, d_constStartAddr, d_nullElements))
end

# Both device phases on a list; returns (bucketsort ns, mergesort ns, sorted list).
function hybridsort(cpu_idata, numElements, datamin, datamax)
    d_output = zeros(Float32, length(cpu_idata))
    sizes = zeros(Int32, DIVISIONS)
    nullElements = zeros(UInt32, DIVISIONS)
    origOffsets = zeros(UInt32, DIVISIONS + 1)
    tb = elapsed_ns(() -> bucketSort!(cpu_idata, d_output, numElements, sizes, nullElements, datamin, datamax, origOffsets))
    newlistsize = 0
    for i in 1:DIVISIONS
        newlistsize += sizes[i] * 4
    end
    tm = elapsed_ns(() -> runMergeSort!(d_output, newlistsize, DIVISIONS, sizes, nullElements, origOffsets))
    return tb, tm, d_output
end

function main(args)
    if args[1] == "r"
        numElements = SIZE
        input = nothing
    else
        input = parse.(Float32, split(read(args[1], String)))
        numElements = length(input)
    end
    @printf("Sorting list of %d floats.\n", numElements)
    cpu_idata = zeros(Float32, numElements + DIVISIONS * 4)
    datamin = floatmax(Float32)
    datamax = -floatmax(Float32)
    g = CRand(1)
    for i in 1:numElements
        cpu_idata[i] = input === nothing ? Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) : input[i]
        datamin = min(cpu_idata[i], datamin)
        datamax = max(cpu_idata[i], datamax)
    end
    # The original also writes the input to ./hybridinput.txt (50M values,
    # about 450 MB); the port skips that file.
    cpu_odata = copy(cpu_idata)

    # JIT warm-up of both phases on a small list
    w = [Float32(i % 997) / 997 for i in 1:(100000 + DIVISIONS * 4)]
    hybridsort(w, 100000, 0.0f0, 996 / 997.0f0)

    tb, tm, gpu_odata = hybridsort(cpu_idata, numElements, datamin, datamax)
    bucketsort_msec = tb * 1.0f-6
    mergesort_msec = tm * 1.0f-6
    @printf("GPU execution time: %0.3f ms  \n", bucketsort_msec + mergesort_msec)
    @printf("  --Bucketsort execution time: %0.3f ms \n", bucketsort_msec)
    @printf("  --Mergesort execution time: %0.3f ms \n", mergesort_msec)

    t = @elapsed sort!(view(cpu_odata, 1:numElements))
    @printf("CPU execution time: %0.3f ms  \n", t * 1000.0f0)
    print("Checking result...")
    count = 0
    for i in 1:numElements
        if cpu_odata[i] != gpu_odata[i]
            @printf("Sort missmatch on element %d: \n", i - 1)
            @printf("CPU = %f : GPU = %f\n", cpu_odata[i], gpu_odata[i])
            count += 1
            break
        end
    end
    print(count == 0 ? "PASSED.\n" : "FAILED.\n")
end

main(ARGS)
