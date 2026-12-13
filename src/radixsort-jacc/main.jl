# radixsort: 4-bit-per-pass LSD radix sort of 32-bit keys (Satish, Harris &
# Garland: block sort, radix offsets, scan, reorder).
# Ported from radixsort-omp/-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const CTA_SIZE = Int32(128)
const WORKGROUP_SIZE = Int32(256)
const BIT_STEP = UInt32(4)

# ---------------------------------------------------------------------------
# radixSortBlocksKeysK: one CTA_SIZE-work-item group per block of 4*CTA_SIZE
# keys, nbits stable 1-bit splits in JACC.shared (same kernel as split-jacc).
# CUDA's warp-synchronous warp scan becomes a two-level scan: each item sums
# its group of GRP totals, the last item of a group stores the group total,
# each item adds the totals of earlier groups.
# Shared layout (UInt32): [keys: 4*CTA_SIZE | item totals: CTA_SIZE | group totals].
const GRP = Int32(8)
const NGRP = CTA_SIZE ÷ GRP
const TOT = Int32(4) * CTA_SIZE
const GTOT = TOT + CTA_SIZE
const SHLEN = Int(GTOT + NGRP)

# Template JACC.shared copies into shared memory: every entry is written
# before it is read, so a constant zero needs no global load.
struct ZeroTemplate{N} <: AbstractVector{UInt32} end
Base.size(::ZeroTemplate{N}) where {N} = (N,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = UInt32(0)

@inline function sort_blocks_kernel(i, keysIn, keysOut, tmpl, nbits::UInt32, startbit::UInt32)
    sh = shared_inline(tmpl)
    T = CTA_SIZE
    g = (i - 1) % Int32
    l = g % T                           # threadIdx.x
    base = (g - l) * Int32(4)           # first key of the block
    grp, lane = divrem(l, GRP)
    @inbounds begin
        k1 = keysIn[base + Int32(4) * l + Int32(1)]
        k2 = keysIn[base + Int32(4) * l + Int32(2)]
        k3 = keysIn[base + Int32(4) * l + Int32(3)]
        k4 = keysIn[base + Int32(4) * l + Int32(4)]
        for b in Int32(0):(nbits % Int32 - Int32(1))
            sft = (startbit + b % UInt32) & 0x1f
            p1 = ((k1 >> sft) & 0x1) ⊻ 0x1
            p2 = ((k2 >> sft) & 0x1) ⊻ 0x1
            p3 = ((k3 >> sft) & 0x1) ⊻ 0x1
            p4 = ((k4 >> sft) & 0x1) ⊻ 0x1
            s1 = p1 + p2
            s2 = s1 + p3
            tot = s2 + p4
            sh[TOT + l + Int32(1)] = tot
            JACC.sync_workgroup()
            a1 = UInt32(0)
            for j in Int32(0):(GRP - Int32(2))
                v = sh[TOT + grp * GRP + j + Int32(1)]
                a1 += ifelse(j < lane, v, UInt32(0))
            end
            if lane == GRP - Int32(1)
                sh[GTOT + grp + Int32(1)] = a1 + tot
            end
            JACC.sync_workgroup()
            numtrue = UInt32(0)
            for j in Int32(0):(NGRP - Int32(1))
                v = sh[GTOT + j + Int32(1)]
                a1 += ifelse(j < grp, v, UInt32(0))
                numtrue += v
            end
            a2 = a1 + p1
            a3 = a1 + s1
            a4 = a1 + s2
            idx = UInt32(4) * (l % UInt32)
            r1 = p1 != 0 ? a1 : numtrue + idx - a1
            r2 = p2 != 0 ? a2 : numtrue + idx + UInt32(1) - a2
            r3 = p3 != 0 ? a3 : numtrue + idx + UInt32(2) - a3
            r4 = p4 != 0 ? a4 : numtrue + idx + UInt32(3) - a4
            # strided across 4 T-regions as in CUDA: rank r at (r & 3)*T + (r >> 2)
            sh[(r1 & 0x3) % Int32 * T + (r1 >> 2) % Int32 + Int32(1)] = k1
            sh[(r2 & 0x3) % Int32 * T + (r2 >> 2) % Int32 + Int32(1)] = k2
            sh[(r3 & 0x3) % Int32 * T + (r3 >> 2) % Int32 + Int32(1)] = k3
            sh[(r4 & 0x3) % Int32 * T + (r4 >> 2) % Int32 + Int32(1)] = k4
            JACC.sync_workgroup()
            k1 = sh[l + Int32(1)]
            k2 = sh[l + T + Int32(1)]
            k3 = sh[l + Int32(2) * T + Int32(1)]
            k4 = sh[l + Int32(3) * T + Int32(1)]
        end
        keysOut[base + Int32(4) * l + Int32(1)] = k1
        keysOut[base + Int32(4) * l + Int32(2)] = k2
        keysOut[base + Int32(4) * l + Int32(3)] = k3
        keysOut[base + Int32(4) * l + Int32(4)] = k4
    end
    return nothing
end

# ---------------------------------------------------------------------------
# findRadixOffsetsK: per block of 2*CTA_SIZE keys (sorted by the digit), the
# start offset and count of each of the 16 digits. One work item per
# (block, digit) with binary searches instead of CUDA's shared boundary
# detection; absent digits get start 0 and count 0 as in CUDA.
@inline function find_offsets_kernel(i, keys, counters, blockOffsets, startbit::UInt32,
                                     totalBlocks::Int32)
    g = (i - 1) % Int32
    groupId = g >> 4
    d = (g & Int32(15)) % UInt32
    base = groupId * Int32(2) * CTA_SIZE
    sft = startbit & 0x1f
    @inbounds begin
        lo = Int32(0); hi = Int32(2) * CTA_SIZE     # first position with digit >= d
        while lo < hi
            m = (lo + hi) >> 1
            if ((keys[base + m + Int32(1)] >> sft) & 0xF) < d
                lo = m + Int32(1)
            else
                hi = m
            end
        end
        lo2 = lo; hi = Int32(2) * CTA_SIZE          # first position with digit > d
        while lo2 < hi
            m = (lo2 + hi) >> 1
            if ((keys[base + m + Int32(1)] >> sft) & 0xF) <= d
                lo2 = m + Int32(1)
            else
                hi = m
            end
        end
        cnt = lo2 - lo
        blockOffsets[groupId * Int32(16) + d % Int32 + Int32(1)] = cnt == 0 ? UInt32(0) : lo % UInt32
        counters[d % Int32 * totalBlocks + groupId + Int32(1)] = cnt % UInt32
    end
    return nothing
end

# reorderDataKeysOnlyK: one work item per key (CUDA's shared staging is only a cache).
@inline function reorder_kernel(i, outKeys, keys, blockOffsets, offsets, startbit::UInt32,
                                numElements::UInt32, totalBlocks::Int32)
    j = (i - 1) % Int32
    groupId = j ÷ (Int32(2) * CTA_SIZE)
    localId = (j - groupId * Int32(2) * CTA_SIZE) % UInt32
    @inbounds begin
        key = keys[j + Int32(1)]
        radix = ((key >> (startbit & 0x1f)) & 0xF) % Int32
        globalOffset = offsets[radix * totalBlocks + groupId + Int32(1)] + localId -
                       blockOffsets[groupId * Int32(16) + radix + Int32(1)]
        if globalOffset < numElements
            outKeys[globalOffset % Int32 + Int32(1)] = key
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Scan (scanExclusiveLarge): CUDA's shared-memory kernels with JACC.shared,
# WORKGROUP_SIZE work items per group.

# scan1Inclusive: naive inclusive scan over `size` consecutive work items.
@inline function scan1_inclusive(sh, idata::UInt32, tid::Int32, size::Int32)
    pos = Int32(2) * tid - (tid & (size - Int32(1)))
    @inbounds sh[pos + Int32(1)] = UInt32(0)
    pos += size
    @inbounds sh[pos + Int32(1)] = idata
    offset = Int32(1)
    while offset < size
        JACC.sync_workgroup()
        @inbounds t = sh[pos + Int32(1)] + sh[pos - offset + Int32(1)]
        JACC.sync_workgroup()
        @inbounds sh[pos + Int32(1)] = t
        offset <<= 1
    end
    return @inbounds sh[pos + Int32(1)]
end

@inline function scan_local1_kernel(i, dst, src, tmpl, size::Int32)
    sh = shared_inline(tmpl)
    g = (i - 1) % Int32
    tid = g % WORKGROUP_SIZE
    @inbounds begin
        x = src[Int32(4) * g + Int32(1)]
        y = src[Int32(4) * g + Int32(2)]
        z = src[Int32(4) * g + Int32(3)]
        w = src[Int32(4) * g + Int32(4)]
        # scan4Exclusive = scan4Inclusive - data4
        y2 = y + x
        z2 = z + y2
        w2 = w + z2
        val = scan1_inclusive(sh, w2, tid, size >> 2) - w2
        dst[Int32(4) * g + Int32(1)] = x + val - x
        dst[Int32(4) * g + Int32(2)] = y2 + val - y
        dst[Int32(4) * g + Int32(3)] = z2 + val - z
        dst[Int32(4) * g + Int32(4)] = w2 + val - w
    end
    return nothing
end

@inline function scan_local2_kernel(i, buf, dst, src, tmpl, N::Int32, arrayLength::Int32)
    sh = shared_inline(tmpl)
    g = (i - 1) % Int32
    tid = g % WORKGROUP_SIZE
    data = UInt32(0)
    L = Int32(4) * WORKGROUP_SIZE
    if g < N
        @inbounds data = dst[(L - Int32(1)) + L * g + Int32(1)] + src[(L - Int32(1)) + L * g + Int32(1)]
    end
    odata = scan1_inclusive(sh, data, tid, arrayLength) - data
    if g < N
        @inbounds buf[g + Int32(1)] = odata
    end
    return nothing
end

@inline function uniform_update_kernel(i, data, buf)
    g = (i - 1) % Int32
    @inbounds begin
        b = buf[g ÷ WORKGROUP_SIZE + Int32(1)]
        for k in Int32(1):Int32(4)
            data[Int32(4) * g + k] += b
        end
    end
    return nothing
end

isnapup(a, b) = a % b == 0 ? a : a - a % b + b

function scan_exclusive_large(dst, src, buf, batchSize, arrayLength)
    tmpl = ZeroTemplate{2 * Int(WORKGROUP_SIZE)}()
    shm = 4 * 2 * Int(WORKGROUP_SIZE)
    L = 4 * Int(WORKGROUP_SIZE)
    # scanExclusiveLocal1(n = batch*len/L, size = L): n*size/4 work items
    JACC.parallel_for(range = (batchSize * arrayLength) ÷ 4, f = scan_local1_kernel,
                      threads = Int(WORKGROUP_SIZE), args = (dst, src, tmpl, Int32(L)),
                      sync = false, shmem_size = shm)
    # scanExclusiveLocal2(n = batch, size = len/L)
    elements = batchSize * (arrayLength ÷ L)
    JACC.parallel_for(range = isnapup(elements, Int(WORKGROUP_SIZE)), f = scan_local2_kernel,
                      threads = Int(WORKGROUP_SIZE),
                      args = (buf, dst, src, tmpl, Int32(elements), Int32(arrayLength ÷ L)),
                      sync = false, shmem_size = shm)
    # uniformUpdate(n = batch*len/L blocks of WORKGROUP_SIZE)
    JACC.parallel_for(range = ((batchSize * arrayLength) ÷ L) * Int(WORKGROUP_SIZE),
                      f = uniform_update_kernel, args = (dst, buf), sync = false, shmem_size = 0)
end

function radix_sort_keys(d_keys, d_tempKeys, d_counters, d_blockOffsets, d_countersSum,
                         d_buffer, numElements, keyBits, batchSize)
    i = UInt32(0)
    while keyBits > i * BIT_STEP
        startbit = i * BIT_STEP
        # radixSortBlocksKeysOnly
        JACC.parallel_for(range = numElements ÷ 4, f = sort_blocks_kernel, threads = Int(CTA_SIZE),
                          args = (d_keys, d_tempKeys, ZeroTemplate{SHLEN}(), BIT_STEP, startbit),
                          sync = false, shmem_size = 4 * SHLEN)
        # findRadixOffsets
        totalBlocks = numElements ÷ 2 ÷ Int(CTA_SIZE)
        JACC.parallel_for(range = totalBlocks * 16, f = find_offsets_kernel,
                          args = (d_tempKeys, d_counters, d_blockOffsets, startbit, Int32(totalBlocks)),
                          sync = false, shmem_size = 0)
        scan_exclusive_large(d_countersSum, d_counters, d_buffer, batchSize,
                             numElements ÷ 2 ÷ Int(CTA_SIZE) * 16)
        # reorderDataKeysOnly
        JACC.parallel_for(range = numElements, f = reorder_kernel,
                          args = (d_keys, d_tempKeys, d_blockOffsets, d_countersSum, startbit,
                                  UInt32(numElements), Int32(totalBlocks)),
                          sync = false, shmem_size = 0)
        i += UInt32(1)
    end
end

function factor_radix2(L)
    L == 0 && return 0, 0
    log2L = 0
    while L & 1 == 0
        L >>= 1
        log2L += 1
    end
    return L, log2L
end

function verify_sort(keysSorted, len)
    for i in 1:(len - 1)
        if keysSorted[i] > keysSorted[i + 1]
            # C prints the unsigned keys with %d
            @printf("Unordered key[%d]: %d > key[%d]: %d\n", i - 1, reinterpret(Int32, keysSorted[i]),
                    i, reinterpret(Int32, keysSorted[i + 1]))
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    numIterations = parse(Int, args[1])

    numElements = 128 * 128 * 128 * 2
    keybits = UInt32(32)
    batchSize = 1

    arrayLength = numElements ÷ 2 ÷ Int(CTA_SIZE) * 16
    rem2, _ = factor_radix2(arrayLength)
    @assert rem2 == 1
    @assert arrayLength >= 8 * WORKGROUP_SIZE && arrayLength <= 4 * WORKGROUP_SIZE * WORKGROUP_SIZE
    @assert arrayLength > 1024
    @assert batchSize * arrayLength <= 64 * 1048576

    # makeRandomUintVector with keybits = 32 (rand() operands evaluated left to right)
    keyshiftmask = Int32((1 << (keybits - 16)) - 1)
    keymask = Int32(0xffff)
    g = CRand(95123)
    h_keys = Vector{UInt32}(undef, numElements)
    for i in 1:numElements
        hi = (crand(g) & keyshiftmask) << 16
        lo = crand(g) & keymask
        h_keys[i] = reinterpret(UInt32, hi | lo)
    end

    numBlocks = cld(numElements, Int(CTA_SIZE) * 4)
    d_keys = JACC.array(h_keys)
    d_tempKeys = JACC.array(UInt32, numElements)
    d_counters = JACC.array(UInt32, 32 * numBlocks)
    d_countersSum = JACC.array(UInt32, 32 * numBlocks)
    d_blockOffsets = JACC.array(UInt32, 32 * numBlocks)
    d_buffer = JACC.array(UInt32, arrayLength ÷ 1024)

    # JIT warm-up on a scratch copy, so the first timed sort sees unsorted keys as in CUDA
    d_scratch = JACC.array(h_keys)
    radix_sort_keys(d_scratch, d_tempKeys, d_counters, d_blockOffsets, d_countersSum,
                    d_buffer, numElements, keybits, batchSize)
    t = elapsed_ns() do
        for _ in 1:numIterations
            radix_sort_keys(d_keys, d_tempKeys, d_counters, d_blockOffsets, d_countersSum,
                            d_buffer, numElements, keybits, batchSize)
        end
    end
    @printf("Average execution time of radixsort: %f (s)\n", (Float32(t) * 1.0f-9) / numIterations)

    h_keysSorted = Array(d_keys)
    passed = verify_sort(h_keysSorted, numElements)
    if get(ENV, "CHECK_PERM", "") == "yes"   # scratch: also compare with sort(h_keys)
        println(h_keysSorted == sort(h_keys) ? "permutation ok" : "permutation WRONG")
    end
    println(passed ? "PASS" : "FAIL")
end

main(ARGS)
