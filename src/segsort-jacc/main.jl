import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# segsort: segmented sort of 2^25 int keys (and uint64 values) grouped into
# random segments, checked against a per-segment CPU stable_sort.
#
# This is a port of the CUDA bb_segsort algorithm (src/bb_segsort*.cuh), not a
# black-box sort:
#   * segments are binned by length (CUDA bb_bin): bin b holds the segments
#     whose padded size nextpow2(size) == 2^b;
#   * each short segment is sorted by a per-size bitonic network run by one
#     block (CUDA gen_bk* kernels). CUDA keeps the keys in registers and
#     exchanges across lanes with __shfl_xor_sync; JACC has no warp shuffle, so
#     the identical bitonic compare-exchange network is run in shared memory
#     with index addressing (the shuffle-free equivalent, per the skill's
#     shared-memory-atomics-warp guidance). One JACC block sorts one segment.
#   * the long bin (size > 2048, i.e. pad 8192) is sorted by a batched bitonic
#     pass over a scratch buffer -- the role gen_grid_kern's tile-sort + merge
#     path plays in CUDA. Keys (4 B) fit a 48 KB block even at pad 8192
#     (32 KB), so only the pairs long bin, whose UInt64 values push a padded
#     segment past 48 KB of shared memory, uses the global scratch path.
#
# Keys are generated in [0, n] (non-negative), so an unsigned key compare
# matches the CPU signed `a < b`; the pairs path packs (UInt32(key)<<32 | local
# index) into a UInt64 so one shared array both sorts by key and carries the
# permutation used to gather the values. The check re-sorts the values of every
# equal-key run on both sides, so tie order is irrelevant. Only the pairs run is
# timed in CUDA (bb_segsort.cuh wraps bb_segsort_run), so only it prints
# "Kernel execution time"; the timed region covers the whole sort dispatch.

const MAX_SEG = 5000

# CPU reference (main.cu gold_segsort): stable sort per segment.
function gold_segsort!(key::Vector{Int32}, val::Vector{UInt64}, seg::Vector{Int32}, keys_only::Bool)
    nseg = length(seg) - 1
    for i in 1:nseg
        st = Int(seg[i]); ed = Int(seg[i+1])
        st == ed && continue
        rng = (st+1):ed
        if keys_only
            sort!(view(key, rng); alg = Base.Sort.MergeSort)
        else
            perm = sortperm(view(key, rng); alg = Base.Sort.MergeSort)  # stable by key
            key[rng] = key[rng][perm]
            val[rng] = val[rng][perm]
        end
    end
end

# main.cu sort_vals_of_same_key: within each segment, sort the values of every
# equal-key run (key is already the sorted reference, so runs are contiguous).
function sort_vals_of_same_key!(key::Vector{Int32}, val::Vector{UInt64}, seg::Vector{Int32})
    nseg = length(seg) - 1
    for i in 1:nseg
        st = Int(seg[i]); ed = Int(seg[i+1])
        j = st
        while j < ed
            k = key[j+1]
            je = j
            while je < ed && key[je+1] == k
                je += 1
            end
            sort!(view(val, (j+1):je))
            j = je
        end
    end
end

# ---------------------------------------------------------------------------
# GPU kernels
# ---------------------------------------------------------------------------

# One block per segment; sorts `sz` Int32 keys of one segment with an in-shared
# bitonic network (CUDA gen_bk* / kern_block_sort networks, shuffle-free).
function bitonic_keys!(i, keyin, keyout, begins, sizes, binsegs, pad::Int, threads::Int, tmpl)
    lb  = (i - 1) % threads          # lane within the block (0-based)
    blk = (i - 1) ÷ threads          # which segment of this bin
    seg = Int(binsegs[blk + 1])
    beg = Int(begins[seg])
    sz  = Int(sizes[seg])
    sh  = shared_inline(tmpl)
    e   = pad ÷ threads
    for t in 0:e-1
        ix = lb + t * threads
        @inbounds sh[ix + 1] = ix < sz ? keyin[beg + ix + 1] : typemax(Int32)
    end
    JACC.sync_workgroup()
    k = 2
    while k <= pad
        j = k >> 1
        while j >= 1
            for t in 0:e-1
                ix = lb + t * threads
                partner = ix ⊻ j
                if partner > ix
                    up = (ix & k) == 0
                    @inbounds a = sh[ix + 1]
                    @inbounds b = sh[partner + 1]
                    if (a > b) == up
                        @inbounds sh[ix + 1] = b
                        @inbounds sh[partner + 1] = a
                    end
                end
            end
            JACC.sync_workgroup()
            j >>= 1
        end
        k <<= 1
    end
    for t in 0:e-1
        p = lb + t * threads
        if p < sz
            @inbounds keyout[beg + p + 1] = sh[p + 1]
        end
    end
    return nothing
end

# One block per segment; sorts (key, value) pairs by packing
# (UInt32(key)<<32 | local-index) into shared UInt64, then gathering values.
function bitonic_pairs!(i, keyin, valin, keyout, valout, begins, sizes, binsegs, pad::Int, threads::Int, tmpl)
    lb  = (i - 1) % threads
    blk = (i - 1) ÷ threads
    seg = Int(binsegs[blk + 1])
    beg = Int(begins[seg])
    sz  = Int(sizes[seg])
    sh  = shared_inline(tmpl)
    e   = pad ÷ threads
    for t in 0:e-1
        ix = lb + t * threads
        if ix < sz
            @inbounds ky = reinterpret(UInt32, keyin[beg + ix + 1])
            @inbounds sh[ix + 1] = (UInt64(ky) << 32) | UInt64(ix)
        else
            @inbounds sh[ix + 1] = typemax(UInt64)
        end
    end
    JACC.sync_workgroup()
    k = 2
    while k <= pad
        j = k >> 1
        while j >= 1
            for t in 0:e-1
                ix = lb + t * threads
                partner = ix ⊻ j
                if partner > ix
                    up = (ix & k) == 0
                    @inbounds a = sh[ix + 1]
                    @inbounds b = sh[partner + 1]
                    if (a > b) == up
                        @inbounds sh[ix + 1] = b
                        @inbounds sh[partner + 1] = a
                    end
                end
            end
            JACC.sync_workgroup()
            j >>= 1
        end
        k <<= 1
    end
    for t in 0:e-1
        p = lb + t * threads
        if p < sz
            @inbounds c = sh[p + 1]
            @inbounds keyout[beg + p + 1] = reinterpret(Int32, UInt32(c >> 32))
            li = Int(c & 0x00000000ffffffff)
            @inbounds valout[beg + p + 1] = valin[beg + li + 1]
        end
    end
    return nothing
end

# size <= 1 segments: copy the single element (CUDA gen_copy / kern_copy).
function copy_keys!(i, keyin, keyout, begins, sizes, binsegs, limit::Int)
    g = i - 1
    if g < limit
        seg = Int(binsegs[g + 1])
        @inbounds if Int(sizes[seg]) == 1
            beg = Int(begins[seg])
            keyout[beg + 1] = keyin[beg + 1]
        end
    end
    return nothing
end

function copy_pairs!(i, keyin, valin, keyout, valout, begins, sizes, binsegs, limit::Int)
    g = i - 1
    if g < limit
        seg = Int(binsegs[g + 1])
        @inbounds if Int(sizes[seg]) == 1
            beg = Int(begins[seg])
            keyout[beg + 1] = keyin[beg + 1]
            valout[beg + 1] = valin[beg + 1]
        end
    end
    return nothing
end

# Long pairs bin: pack each segment into a padded (PAD) slot of scratch.
function pack_scratch!(i, keyin, scratch, begins, sizes, binsegs, limit::Int, PAD::Int)
    g = i - 1
    if g < limit
        bigidx = g ÷ PAD
        p = g % PAD
        seg = Int(binsegs[bigidx + 1])
        sz = Int(sizes[seg])
        if p < sz
            beg = Int(begins[seg])
            @inbounds ky = reinterpret(UInt32, keyin[beg + p + 1])
            @inbounds scratch[g + 1] = (UInt64(ky) << 32) | UInt64(p)
        else
            @inbounds scratch[g + 1] = typemax(UInt64)
        end
    end
    return nothing
end

# One in-place cross-tile bitonic compare-exchange stage (j >= 2048) over all
# long segments; partners straddle 2048-element tiles so this must be global.
function bitonic_stage!(i, scratch, limit::Int, PAD::Int, k::Int, j::Int, jb::Int)
    g = i - 1
    if g < limit
        bigidx = g ÷ (PAD >> 1)
        p = g % (PAD >> 1)
        ix = ((p >> jb) << (jb + 1)) | (p & (j - 1))
        partner = ix | j
        base = bigidx * PAD
        up = (ix & k) == 0
        @inbounds a = scratch[base + ix + 1]
        @inbounds b = scratch[base + partner + 1]
        if (a > b) == up
            @inbounds scratch[base + ix + 1] = b
            @inbounds scratch[base + partner + 1] = a
        end
    end
    return nothing
end

# Within-tile bitonic stages done in shared memory: one block per 2048 tile.
# `klo..khi` is the range of bitonic k-levels whose j=min(k>>1,1024)..1 stages
# all stay inside the tile (partner = local ^ j, j < 2048). Direction uses the
# global index so the tiles form the correct bitonic pattern for later merges.
function tile_stages!(i, scratch, ntile::Int, threads::Int, klo::Int, khi::Int, tps::Int, tmpl)
    lb   = (i - 1) % threads
    tile = (i - 1) ÷ threads
    tile >= ntile && return nothing
    base = tile * 2048
    gbase = (tile % tps) * 2048   # within-segment offset, for the bitonic direction bit
    sh = shared_inline(tmpl)
    e = 2048 ÷ threads
    for t in 0:e-1
        loc = lb + t * threads
        @inbounds sh[loc + 1] = scratch[base + loc + 1]
    end
    JACC.sync_workgroup()
    k = klo
    while k <= khi
        j = min(k >> 1, 1024)
        while j >= 1
            for t in 0:e-1
                loc = lb + t * threads
                partner = loc ⊻ j
                if partner > loc
                    up = ((gbase + loc) & k) == 0
                    @inbounds a = sh[loc + 1]
                    @inbounds b = sh[partner + 1]
                    if (a > b) == up
                        @inbounds sh[loc + 1] = b
                        @inbounds sh[partner + 1] = a
                    end
                end
            end
            JACC.sync_workgroup()
            j >>= 1
        end
        k <<= 1
    end
    for t in 0:e-1
        loc = lb + t * threads
        @inbounds scratch[base + loc + 1] = sh[loc + 1]
    end
    return nothing
end

function scatter_scratch!(i, scratch, valin, keyout, valout, begins, sizes, binsegs, limit::Int, PAD::Int)
    g = i - 1
    if g < limit
        bigidx = g ÷ PAD
        p = g % PAD
        seg = Int(binsegs[bigidx + 1])
        sz = Int(sizes[seg])
        if p < sz
            beg = Int(begins[seg])
            @inbounds c = scratch[g + 1]
            @inbounds keyout[beg + p + 1] = reinterpret(Int32, UInt32(c >> 32))
            li = Int(c & 0x00000000ffffffff)
            @inbounds valout[beg + p + 1] = valin[beg + li + 1]
        end
    end
    return nothing
end

roundup(x, m) = cld(x, m) * m

# Run the full binned sort (bb_segsort_run: bb_bin + dispatch). Result lands in
# the *B buffers. `bins[b+1]` is the device list of segment indices with
# nextpow2(size) == 2^b (b in 0..13); b==0 is the size<=1 copy bin.
function dispatch!(d_kin, d_kout, d_vin, d_vout, d_begins, d_sizes, bins, counts,
                   keys_only::Bool, scratch, nbig::Int)
    # copy bin (size <= 1)
    if counts[1] > 0
        lim = counts[1]
        r = roundup(lim, 64)
        if keys_only
            JACC.parallel_for(range=r, threads=64, f=copy_keys!,
                args=(d_kin, d_kout, d_begins, d_sizes, bins[1], lim), sync=false)
        else
            JACC.parallel_for(range=r, threads=64, f=copy_pairs!,
                args=(d_kin, d_vin, d_kout, d_vout, d_begins, d_sizes, bins[1], lim), sync=false)
        end
    end
    # short bins b = 1..13 (pad 2..8192); pairs long bin (b==13) goes to scratch
    for b in 1:13
        cnt = counts[b + 1]
        cnt == 0 && continue
        pad = 1 << b
        if !keys_only && b == 13
            # Scratch bitonic for the only case that overflows 48 KB shared
            # (pad-8192 pairs). Within-tile stages (j<2048) run in shared; only
            # the cross-tile stages (j>=2048) touch global memory.
            PAD = pad
            packlim = nbig * PAD
            JACC.parallel_for(range=roundup(packlim, 256), threads=256, f=pack_scratch!,
                args=(d_kin, scratch, d_begins, d_sizes, bins[b + 1], packlim, PAD), sync=false)
            ntile = nbig * (PAD ÷ 2048)
            ttmpl = SharedZeros{UInt64, 2048}()
            # k = 2..2048 entirely within tiles
            JACC.parallel_for(range=ntile * 1024, threads=1024, f=tile_stages!,
                args=(scratch, ntile, 1024, 2, 2048, PAD ÷ 2048, ttmpl), sync=false, shmem_size=2048 * sizeof(UInt64))
            stagelim = nbig * (PAD >> 1)
            kk = 4096
            while kk <= PAD
                jj = kk >> 1
                while jj >= 2048
                    jb = trailing_zeros(jj)
                    JACC.parallel_for(range=roundup(stagelim, 256), threads=256, f=bitonic_stage!,
                        args=(scratch, stagelim, PAD, kk, jj, jb), sync=false)
                    jj >>= 1
                end
                JACC.parallel_for(range=ntile * 1024, threads=1024, f=tile_stages!,
                    args=(scratch, ntile, 1024, kk, kk, PAD ÷ 2048, ttmpl), sync=false, shmem_size=2048 * sizeof(UInt64))
                kk <<= 1
            end
            JACC.parallel_for(range=roundup(packlim, 256), threads=256, f=scatter_scratch!,
                args=(scratch, d_vin, d_kout, d_vout, d_begins, d_sizes, bins[b + 1], packlim, PAD), sync=false)
        else
            threads = min(pad >> 1, 1024)
            range = cnt * threads
            if keys_only
                tmpl = SharedZeros{Int32, pad}()
                JACC.parallel_for(range=range, threads=threads, f=bitonic_keys!,
                    args=(d_kin, d_kout, d_begins, d_sizes, bins[b + 1], pad, threads, tmpl),
                    sync=false, shmem_size=pad * sizeof(Int32))
            else
                tmpl = SharedZeros{UInt64, pad}()
                JACC.parallel_for(range=range, threads=threads, f=bitonic_pairs!,
                    args=(d_kin, d_vin, d_kout, d_vout, d_begins, d_sizes, bins[b + 1], pad, threads, tmpl),
                    sync=false, shmem_size=pad * sizeof(UInt64))
            end
        end
    end
    return nothing
end

function run_segsort(n::Int, keys_only::Bool)
    g = MT19937(reinterpret(UInt32, Int32(-278642091)))
    println("seed: -278642091")

    key = Vector{Int32}(undef, n)
    for i in 1:n
        key[i] = Int32(uniform_int(g, 0, n))
    end

    seg = Int32[]
    off = 0
    while off < n
        push!(seg, Int32(off))
        sz = uniform_int(g, 0, MAX_SEG)
        off += sz
    end
    push!(seg, Int32(n))
    num_segs = length(seg) - 1
    @printf("synthesized segments # %d (max_size: %d, min_size: %d)\n", num_segs, MAX_SEG, 0)

    val = UInt64[]
    if !keys_only
        val = Vector{UInt64}(undef, n)
        for i in 1:n
            val[i] = UInt64(uniform_int(g, 0, n))
        end
    end
    # JACC exposes no device memory info without `using CUDA`; the CUDA
    # "GPU memory usage" line is omitted (not part of the check).

    # CPU gold
    gkey = copy(key)
    gval = keys_only ? UInt64[] : copy(val)
    gold_segsort!(gkey, gval, seg, keys_only)

    # bb_bin on the host: group segment indices by nextpow2(size) == 2^b.
    begins = Int32[seg[i] for i in 1:num_segs]
    sizes  = Int32[seg[i+1] - seg[i] for i in 1:num_segs]
    binvecs = [Int32[] for _ in 0:13]
    for s in 1:num_segs
        sz = Int(sizes[s])
        b = sz <= 1 ? 0 : trailing_zeros(Int(nextpow(2, sz)))
        push!(binvecs[b + 1], Int32(s))
    end
    counts = [length(v) for v in binvecs]
    nbig = counts[14]  # b == 13 bin

    d_begins = JACC.array(begins)
    d_sizes  = JACC.array(sizes)
    bins = [JACC.array(length(v) == 0 ? Int32[0] : v) for v in binvecs]

    d_kin = JACC.array(key)
    d_kout = JACC.array(key)          # B buffer (overwritten)
    key_h = Vector{Int32}(undef, n)
    val_h = UInt64[]

    if keys_only
        dv = JACC.array(UInt64[0])
        sc = JACC.array(UInt64[0])
        dispatch!(d_kin, d_kout, dv, dv, d_begins, d_sizes, bins, counts, true, sc, nbig)
        JACC.synchronize()
        key_h = Array(d_kout)
    else
        d_vin = JACC.array(val)
        d_vout = JACC.array(val)
        scratch = JACC.array(Vector{UInt64}(undef, max(1, nbig * 8192)))
        work = () -> dispatch!(d_kin, d_kout, d_vin, d_vout, d_begins, d_sizes, bins, counts, false, scratch, nbig)
        work(); JACC.synchronize()    # warm-up / JIT
        t = elapsed_ns(work)
        @printf("Kernel execution time: %f (s)\n", t * 1e-9)
        key_h = Array(d_kout)
        val_h = Array(d_vout)
    end

    # checks (main.cu)
    cnt = 0
    for i in 1:n
        gkey[i] != key_h[i] && (cnt += 1)
    end
    if cnt != 0
        @printf("[NOT PASSED] checking keys: #err = %i (%4.2f%% #nnz)\n", cnt, 100.0 * cnt / n)
    else
        println("[PASSED] checking keys")
    end

    if !keys_only
        sort_vals_of_same_key!(gkey, gval, seg)
        sort_vals_of_same_key!(gkey, val_h, seg)
        cnt = 0
        for i in 1:n
            gval[i] != val_h[i] && (cnt += 1)
        end
        if cnt != 0
            @printf("[NOT PASSED] checking vals: #err = %i (%4.2f%% #nnz)\n", cnt, 100.0 * cnt / n)
        else
            println("[PASSED] checking vals")
        end
    end
end

function main()
    num_elements = 1 << 25
    @printf("The number of elements is %d\n", num_elements)
    println("Running key only test")
    run_segsort(num_elements, true)
    println("\nRunning key-value test")
    run_segsort(num_elements, false)
end

main()
