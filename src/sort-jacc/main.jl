import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const T = UInt32
const NWG = 64     # num_work_groups
const TE = 1024    # elements per tile

# The original's shared-memory scans become a two-level scan over per-tile
# digit counts. Sixteen work items share a tile, one per digit: each reads
# the whole tile (uniform loads) and handles the elements of its digit in
# element order, so each pass is the same stable partition as the original's
# and every intermediate array equals CUDA's.
# Tile t = g * tpg + k (tile k of group g); counts at cnt[k * 1024 + d * NWG + g + 1].

@inline function tile_of(i, tpg)
    t, d = divrem((i - 1) % Int32, Int32(16))
    g, k = divrem(t, tpg)
    return t * Int32(TE), k * Int32(1024) + d * Int32(NWG) + g + 1, d % UInt32
end

@inline function reduce_kernel(i, inp, cnt, tpg, shift)
    base, ci, d = tile_of(i, tpg)
    n = Int32(0)
    for j in 1:TE
        n += ((inp[base + j] >> shift) & 0xf) == d
    end
    cnt[ci] = n
    return nothing
end

# per (digit, group): exclusive scan over the group's tiles; group total to isums
@inline function group_scan_kernel(i, cnt, isums, tpg)
    s = T(0)
    for k in 0:tpg-1
        idx = k * Int32(1024) + i
        v = cnt[idx]
        cnt[idx] = s
        s += v
    end
    isums[i] = s
    return nothing
end

# top_scan: exclusive scan of isums in (digit, group) order
@inline function top_scan_kernel(i, isums)
    s = T(0)
    for j in 1:16*NWG
        v = isums[j]
        isums[j] = s
        s += v
    end
    return nothing
end

@inline function bottom_scan_kernel(i, out, inp, isums, cnt, tpg, shift)
    base, ci, d = tile_of(i, tpg)
    gi = (ci - 1) & (16 * NWG - 1)  # d * NWG + g
    addr = isums[gi + 1] + cnt[ci]
    for j in 1:TE
        x = inp[base + j]
        if ((x >> shift) & 0xf) == d
            out[addr + 1] = x
            addr += T(1)
        end
    end
    return nothing
end

function verifySort(keys)
    passed = true
    for i in 1:length(keys)-1
        if keys[i] > keys[i+1]
            passed = false
            break
        end
    end
    println(passed ? "PASS" : "FAIL")
end

function radix_sort!(d_idata, d_odata, d_isums, d_cnt, size)
    tpg = Int32(size ÷ (NWG * TE))
    nit = 16 * NWG * Int(tpg)
    d_out = d_odata
    for shift in UInt32(0):UInt32(4):UInt32(28)
        even = (shift ÷ 4) % 2 == 0
        d_in = even ? d_idata : d_odata
        d_out = even ? d_odata : d_idata
        JACC.parallel_for(range = nit, f = reduce_kernel, args = (d_in, d_cnt, tpg, shift),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = 16 * NWG, f = group_scan_kernel, args = (d_cnt, d_isums, tpg),
                          threads = 64, sync = false, shmem_size = 0)
        JACC.parallel_for(range = 1, f = top_scan_kernel, args = (d_isums,),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = nit, f = bottom_scan_kernel,
                          args = (d_out, d_in, d_isums, d_cnt, tpg, shift),
                          sync = false, shmem_size = 0)
    end
    return d_out
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <problem size> <number of passes>\n.", PROGRAM_FILE)
        return 255
    end
    select = parse(Int, args[1])
    passes = parse(Int, args[2])

    probSizes = (1, 8, 32, 64)
    size = (probSizes[select+1] * 1024 * 1024) ÷ sizeof(T)
    # shortcut: whole tiles per group, true for all four sizes; generalize if sizes change
    @assert size % (NWG * TE) == 0

    println("Initializing host memory.")
    h_idata = T[(i % 16) for i in 0:size-1]
    h_odata = T[(size - i) for i in 0:size-1]
    println("Running benchmark with input array length ", size)

    d_idata = JACC.array(T, size)
    copyto!(d_idata, h_idata)
    d_odata = JACC.array(T, size)
    d_isums = JACC.array(T, NWG * 16)
    d_cnt = JACC.array(T, 16 * (size ÷ TE))

    # JIT warm-up on scratch copies (the sort is in place across passes)
    s_i = JACC.array(T, size); s_o = JACC.array(T, size)
    copyto!(s_i, h_idata)
    radix_sort!(s_i, s_o, d_isums, d_cnt, size)
    JACC.synchronize()
    finalize(s_i); finalize(s_o)

    d_out = Ref(d_odata)
    work = () -> (d_out[] = radix_sort!(d_idata, d_odata, d_isums, d_cnt, size))
    time = 0.0
    for k in 1:passes
        time += elapsed_ns(work)
    end
    @printf("Average elapsed time of sort: %f (s)\n", time * 1e-9 / passes)

    copyto!(h_odata, d_out[])
    verifySort(h_odata)

    # reference sort: thrust::sort -> Base sort! (AcceleratedKernels radix sort)
    copyto!(d_odata, h_idata)
    sort!(d_odata)
    JACC.synchronize()
    time = 0.0
    for k in 1:passes
        copyto!(d_odata, h_idata)
        time += elapsed_ns(() -> sort!(d_odata))
    end
    @printf("Average elapsed time of Thrust::sort: %f (s)\n", time * 1e-9 / passes)

    copyto!(h_odata, d_odata)
    verifySort(h_odata)
    return 0
end

exit(main(ARGS))
