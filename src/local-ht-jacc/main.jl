# local-ht: local assembly (MetaHipMer localassm): per contig, count k-mer
# extensions of its reads in a local hash table and walk the extensions from
# the contig end, for right walks and (on the reverse complement) left walks.
# Ported from local-ht-cuda. Usage:
#   julia --project=../jacc-common main.jl <localassm_extend_*.dat> <kmer_size> <out_file>
#
# CUDA runs one warp per contig. Here each contig gets a block of 32 work
# items; __syncwarp becomes sync_workgroup and lane 0's loop decisions are
# broadcast through shared memory. The warp-wide ht_get_atomic (atomicCAS on
# the key length, __match_any_sync + __syncwarp so others see the claimer's
# key and zeroed counts) becomes a CAS on the key's read offset (all keys of
# one pass have length mer_len), with the counts zeroed when the table is
# reset. Hash table entries are split into arrays (key offset, 8 counts, ext).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const EMPTY = Int32(-1)            # 0xFFFFFFFF
const LASSM_MIN_QUAL = 10
const LASSM_MIN_HI_QUAL = 20
const LASSM_MIN_VIABLE_DEPTH = 0.2
const LASSM_MIN_EXPECTED_DEPTH = 0.3
const LASSM_RATING_THRES = 0
const LASSM_MIN_KMER_LEN = Int32(21)
const LASSM_SHIFT_SIZE = Int32(8)
const LASSM_MAX_KMER_LEN = Int32(121)
const SIZEOF_LOC_HT = 56           # sizeof(loc_ht) in the CUDA build
const SIZEOF_LOC_HT_BOOL = 24      # sizeof(loc_ht_bool)
# shortcut: cudaMemGetInfo has no JACC equivalent; free memory is fixed at this
# GPU's idle value (override with GPU_FREE_MB); it only sets the slice count.
const GPU_TOTAL_MB = 11929.3
const GPU_FREE_MB = parse(Float64, get(ENV, "GPU_FREE_MB", "11226.9"))

# ---- device helpers ----

struct CompareSwap
    cmp::Int32
end
@inline (c::CompareSwap)(old::Int32, new::Int32) = old == c.cmp ? new : old

# MurmurHashAligned2 (same hash as MurmurHash2 for any alignment), little-endian
Base.@propagate_inbounds function murmur2(buf, off::Int32, len::Int32)
    m = 0x5bd1e995
    h = 0x3FB0BB5F ⊻ (len % UInt32)
    p = off
    l = len
    while l >= Int32(4)
        k = UInt32(buf[p+1]) | (UInt32(buf[p+2]) << 8) | (UInt32(buf[p+3]) << 16) | (UInt32(buf[p+4]) << 24)
        k *= m
        k ⊻= k >> 24
        k *= m
        h *= m
        h ⊻= k
        p += Int32(4)
        l -= Int32(4)
    end
    if l == Int32(3)
        h ⊻= UInt32(buf[p+3]) << 16
    end
    if l >= Int32(2)
        h ⊻= UInt32(buf[p+2]) << 8
    end
    if l >= Int32(1)
        h ⊻= UInt32(buf[p+1])
        h *= m
    end
    h ⊻= h >> 13
    h *= m
    h ⊻= h >> 15
    return h
end

Base.@propagate_inbounds function streq(a, aoff::Int32, b, boff::Int32, len::Int32)
    for t in Int32(1):len
        a[aoff+t] != b[boff+t] && return false
    end
    return true
end

# MerBase as (base, nvotes_hi_q, nvotes, rating)
@inline function base_rating(nvotes_hi_q::UInt32, nvotes::UInt32, depth::Int32)
    min_viable = max(LASSM_MIN_VIABLE_DEPTH * depth, 2.0)
    min_expected_depth = max(LASSM_MIN_EXPECTED_DEPTH * depth, 2.0)
    nvotes == 0 && return UInt32(0)
    nvotes == 1 && return UInt32(1)
    nvotes < min_viable && return UInt32(2)
    (min_expected_depth > nvotes && nvotes >= min_viable && nvotes_hi_q < min_viable) && return UInt32(3)
    (min_expected_depth > nvotes && nvotes >= min_viable && nvotes_hi_q >= min_viable) && return UInt32(4)
    (nvotes >= min_expected_depth && nvotes_hi_q < min_viable) && return UInt32(5)
    (nvotes >= min_expected_depth && min_viable < nvotes_hi_q && nvotes_hi_q < min_expected_depth) && return UInt32(6)
    return UInt32(7)
end

@inline function comp_merbase(a, b)
    a[4] != b[4] && return a[4] > b[4]
    a[2] != b[2] && return a[2] > b[2]
    a[3] != b[3] && return a[3] > b[3]
    return true
end
# sort_merbase swaps merbases[i], merbases[j] whenever comp(i, j), for all i, j
@inline cs(a, b) = comp_merbase(a, b) ? (b, a) : (a, b)

# MerFreqs::set_ext; c = (hiA, hiC, hiG, hiT, loA, loC, loG, loT)
@inline function set_ext(c::NTuple{8,UInt32}, depth::Int32)
    m1 = (UInt8('A'), c[1], c[5], base_rating(c[1], c[5], depth))
    m2 = (UInt8('C'), c[2], c[6], base_rating(c[2], c[6], depth))
    m3 = (UInt8('G'), c[3], c[7], base_rating(c[3], c[7], depth))
    m4 = (UInt8('T'), c[4], c[8], base_rating(c[4], c[8], depth))
    m1, m2 = cs(m1, m2); m1, m3 = cs(m1, m3); m1, m4 = cs(m1, m4)
    m2, m1 = cs(m2, m1); m2, m3 = cs(m2, m3); m2, m4 = cs(m2, m4)
    m3, m1 = cs(m3, m1); m3, m2 = cs(m3, m2); m3, m4 = cs(m3, m4)
    m4, m1 = cs(m4, m1); m4, m2 = cs(m4, m2); m4, m3 = cs(m4, m3)
    top_rating = m1[4]
    runner_up_rating = m2[4]
    ext = UInt8('X')
    if top_rating > LASSM_RATING_THRES
        if top_rating <= 3
            runner_up_rating == 0 && (ext = m1[1])
        elseif top_rating < 6
            runner_up_rating < 3 && (ext = m1[1])
        elseif top_rating == 6
            runner_up_rating < 4 && (ext = m1[1])
        else
            if runner_up_rating < 7
                ext = m1[1]
            else
                if m3[4] == 7 || m1[3] == m2[3]
                    ext = UInt8('F')
                elseif m1[3] > m2[3]
                    ext = m1[1]
                elseif m2[3] > m1[3]
                    ext = m2[1]
                end
            end
        end
    end
    return ext
end

# ht_get on the bool map: (slot, found)
Base.@propagate_inbounds function bool_get(bool_key, bbase::Int32, mwt, off::Int32, mer_len::Int32, size::Int32)
    h = (murmur2(mwt, off, mer_len) % UInt32(size)) % Int32
    while true
        k = bool_key[bbase+h+1]
        k == EMPTY && return h, false
        streq(mwt, k, mwt, off, mer_len) && return h, true
        h = (h + Int32(1)) % size
    end
end

# ht_get on the k-mer table: slot, or -1 when the mer is absent
Base.@propagate_inbounds function ht_get(ht_key, hbase::Int32, reads, mwt, off::Int32, mer_len::Int32, size::Int32)
    h = (murmur2(mwt, off, mer_len) % UInt32(size)) % Int32
    while true
        k = ht_key[hbase+h+1]
        k == EMPTY && return Int32(-1)
        streq(reads, k, mwt, off, mer_len) && return h
        h = (h + Int32(1)) % size
    end
end

# ht_get_atomic: claim or find the slot of the mer at reads[off]
Base.@propagate_inbounds function ht_get_atomic(ht_key, hbase::Int32, reads, off::Int32, mer_len::Int32, size::Int32)
    h = (murmur2(reads, off, mer_len) % UInt32(size)) % Int32
    while true
        prev = ht_key[hbase+h+1]
        if prev == EMPTY
            prev = (JACC.@atomic :monotonic ht_key[hbase+h+1] CompareSwap(EMPTY) off).first
            prev == EMPTY && return h
        end
        streq(reads, prev, reads, off, mer_len) && return h
        h = (h + Int32(1)) % size
    end
end

@inline function ext_index(ext::UInt8)
    ext == UInt8('A') && return Int32(0)
    ext == UInt8('C') && return Int32(1)
    ext == UInt8('G') && return Int32(2)
    ext == UInt8('T') && return Int32(3)
    return Int32(-1)
end

# count_mers: each lane inserts the mers of every read starting at lane, lane + 32, ...
Base.@propagate_inbounds function count_mers(ht_key, ht_cnt, hbase::Int32, size::Int32, reads, quals, rbase::Int32,
                                             reads_offset, rsum_w::Int32, r_cnt::Int32, mer_len::Int32, lane::Int32)
    running = Int32(0)
    for i in Int32(0):r_cnt-Int32(1)
        g = rsum_w - r_cnt + i
        len = g == 0 ? reads_offset[g+1] % Int32 : (reads_offset[g+1] - reads_offset[g]) % Int32
        mer_len > len && continue   # as in CUDA, the running offset is not advanced here
        num_mers = len - mer_len
        start = lane
        while start < num_mers
            moff = rbase + running + start
            h = ht_get_atomic(ht_key, hbase, reads, moff, mer_len, size)
            epos = rbase + running + start + mer_len
            ext = reads[epos+1]
            if ext != UInt8('N')
                qual_diff = Int32(quals[epos+1]) - Int32(33)
                e = ext_index(ext)
                if e >= 0
                    slot = Int32(8) * (hbase + h)
                    if qual_diff >= LASSM_MIN_QUAL
                        JACC.@atomic :monotonic ht_cnt[slot+Int32(5)+e] += UInt32(1)
                    end
                    if qual_diff >= LASSM_MIN_HI_QUAL
                        JACC.@atomic :monotonic ht_cnt[slot+Int32(1)+e] += UInt32(1)
                    end
                end
            end
            start += Int32(32)
        end
        running += len
    end
end

function iterative_walks_kernel(i, ctg_offsets, contigs, reads, quals, reads_offset, rds_sum, ctg_depth,
                                ht_key, ht_cnt, ht_ext, prefix_ht, bool_key, kmer_len::Int32,
                                max_mer_len_off::Int32, max_walk_len::Int32, longest_walks, mwt, final_walk_lens)
    sh = shared_inline(SharedZeros{Int32,2}())
    w, lane = divrem((i - 1) % Int32, Int32(32))
    @inbounds begin
        if w == 0
            ctg_start = Int32(0)
            ctg_len = ctg_offsets[1] % Int32
            r_cnt = rds_sum[1] % Int32
            rbase = Int32(0)
            hbase = Int32(0)
        else
            ctg_start = ctg_offsets[w] % Int32
            ctg_len = (ctg_offsets[w+1] - ctg_offsets[w]) % Int32
            r_cnt = (rds_sum[w+1] - rds_sum[w]) % Int32
            rbase = rds_sum[w] == 0 ? Int32(0) : reads_offset[rds_sum[w]] % Int32
            hbase = prefix_ht[w] % Int32
        end
        size = (prefix_ht[w+1] % Int32) - hbase
        rsum_w = rds_sum[w+1] % Int32
        depth = unsafe_trunc(Int32, ctg_depth[w+1])
        bbase = w * max_walk_len
        lbase = w * max_walk_len
        mbase = w * (max_walk_len + max_mer_len_off)
        max_mer_len = min(LASSM_MAX_KMER_LEN, ctg_len)
        longest_len = Int32(0)
        shift = Int32(0)
        mer_len = kmer_len
        while mer_len >= LASSM_MIN_KMER_LEN && mer_len <= max_mer_len
            k = lane
            while k < size
                ht_key[hbase+k+1] = EMPTY
                for t in Int32(1):Int32(8)
                    ht_cnt[Int32(8)*(hbase+k)+t] = UInt32(0)
                end
                k += Int32(32)
            end
            JACC.sync_workgroup()
            count_mers(ht_key, ht_cnt, hbase, size, reads, quals, rbase, reads_offset, rsum_w, r_cnt, mer_len, lane)
            JACC.sync_workgroup()
            k = lane
            while k < size
                if ht_key[hbase+k+1] != EMPTY
                    s = Int32(8) * (hbase + k)
                    c = ntuple(t -> (@inbounds ht_cnt[s+t]), Val(8))
                    ht_ext[hbase+k+1] = set_ext(c, depth)
                end
                k += Int32(32)
            end
            k = lane
            while k < max_walk_len
                bool_key[bbase+k+1] = EMPTY
                k += Int32(32)
            end
            JACC.sync_workgroup()
            if lane == 0
                done = Int32(0)
                for t in Int32(1):mer_len   # last mer of the contig
                    mwt[mbase+t] = contigs[ctg_start+ctg_len-mer_len+t]
                end
                ws = mbase           # start of the current mer
                walk_len = Int32(0)
                walk_res = UInt8('X')
                for _ in Int32(1):max_walk_len
                    bslot, seen = bool_get(bool_key, bbase, mwt, ws, mer_len, max_walk_len)
                    if seen
                        walk_res = UInt8('R')
                        break
                    end
                    bool_key[bbase+bslot+1] = ws
                    hslot = ht_get(ht_key, hbase, reads, mwt, ws, mer_len, size)
                    if hslot < 0
                        walk_res = UInt8('X')
                        break
                    end
                    ext = ht_ext[hbase+hslot+1]
                    if ext == UInt8('F') || ext == UInt8('X')
                        walk_res = ext
                        break
                    end
                    ws += Int32(1)
                    mwt[ws+mer_len] = ext
                    if ext != 0
                        walk_len += Int32(1)
                    end
                end
                if walk_len > longest_len
                    for t in Int32(1):walk_len
                        longest_walks[lbase+t] = mwt[mbase+mer_len+t]
                    end
                    longest_len = walk_len
                end
                if walk_res == UInt8('X')
                    if shift == LASSM_SHIFT_SIZE
                        done = Int32(1)
                    else
                        shift = -LASSM_SHIFT_SIZE
                    end
                else
                    if shift == -LASSM_SHIFT_SIZE
                        done = Int32(1)
                    elseif mer_len > ctg_len
                        done = Int32(1)
                    else
                        shift = LASSM_SHIFT_SIZE
                    end
                end
                sh[1] = shift
                sh[2] = done
            end
            JACC.sync_workgroup()
            shift = sh[1]
            sh[2] != 0 && break
            mer_len += shift
        end
        if lane == 0
            final_walk_lens[w+1] = longest_len % UInt32
        end
    end
    return nothing
end

# ---- host ----

struct ReadSeq
    seq::String
    quals::String
end

mutable struct CtgWithReads
    cid::Int32
    seq::String
    depth::Float64
    max_reads::Int
    reads_left::Vector{ReadSeq}
    reads_right::Vector{ReadSeq}
end

# std::cout << value
fmtv(x::AbstractFloat) = @sprintf("%g", x)
fmtv(x) = string(x)
print_vals(vals...) = for v in vals
    print(fmtv(v), "\n")
end

function read_locassm_data(fname)
    data = CtgWithReads[]
    max_ctg_size = 0
    max_read_size = 0
    max_l_count = 0
    max_r_count = 0
    for line in eachline(fname)
        tok = split(line)
        isempty(tok) && continue
        cid = parse(Int32, tok[1])
        seq = String(tok[2])
        depth = parse(Float64, tok[3])
        lsize = parse(Int, tok[4])
        rsize = parse(Int, tok[5])
        max_r_count = max(max_r_count, rsize)
        max_l_count = max(max_l_count, lsize)
        max_ctg_size = max(max_ctg_size, length(seq))
        p = 6
        rl = ReadSeq[]
        rr = ReadSeq[]
        for _ in 1:lsize
            push!(rl, ReadSeq(String(tok[p+1]), String(tok[p+2])))
            max_read_size = max(max_read_size, length(tok[p+1]))
            p += 3
        end
        for _ in 1:rsize
            push!(rr, ReadSeq(String(tok[p+1]), String(tok[p+2])))
            max_read_size = max(max_read_size, length(tok[p+1]))
            p += 3
        end
        push!(data, CtgWithReads(cid, seq, depth, max(lsize, rsize), rl, rr))
    end
    print_vals("inside max:", max_r_count)
    return data, max_ctg_size, max_read_size, max_r_count, max_l_count
end

const RC = Dict('A' => 'T', 'C' => 'G', 'G' => 'C', 'T' => 'A', 'N' => 'N')
function revcomp(s::AbstractString)
    io = IOBuffer()
    for c in reverse(s)
        if haskey(RC, c)
            print(io, RC[c])
        elseif c in "URYKMSWBDHV"
            print(io, 'N')
        else
            print_vals("Illegal char", c, "in revcomp of ")
        end
    end
    return String(take!(io))
end
revcomp_bytes(v::AbstractVector{UInt8}) = codeunits(revcomp(String(copy(v))))

mutable struct Timer
    t0::UInt64
    t1::UInt64
end
Timer() = Timer(0, 0)
start!(t::Timer) = (t.t0 = time_ns())
stop!(t::Timer) = (t.t1 = time_ns())
total(t::Timer) = (t.t1 - t.t0) * 1e-9

const WARMED = Ref(false)

dev(v) = JACC.array(v)
dev(::Type{T}, n) where {T} = JACC.array(T, max(n, 1))
up!(d, h, n) = n > 0 && copyto!(d, 1, h, 1, n)

# sum over a 0-based [a, b) range of a vector, in the original's 32-bit int
accum(v, a, b) = reduce((x, y) -> x + Int32(y), @view(v[a+1:b]); init = Int32(0)) % UInt32

function call_kernel(data_in::Vector{CtgWithReads}, max_ctg_size, max_read_size, max_r_count, max_l_count,
                     mer_len, sizes, out_file)
    max_mer_len = Int(LASSM_MAX_KMER_LEN)
    tot_extensions = length(data_in)
    max_read_count = max(max_r_count, max_l_count)
    insert_avg = 121
    insert_stddev = 246
    max_walk_len = insert_avg + 2 * insert_stddev
    ht_sizes, ctg_sizes, l_cnts, r_cnts = sizes
    ht_tot_size = accum(ht_sizes, 0, length(ht_sizes))
    total_r_reads = Int(accum(r_cnts, 0, length(r_cnts)))
    total_l_reads = Int(accum(l_cnts, 0, length(l_cnts)))
    total_ctg_len = Int(accum(ctg_sizes, 0, length(ctg_sizes)))
    print_vals("new HT size:", Int(ht_tot_size) * SIZEOF_LOC_HT)
    gpu_mem_req = 4 * tot_extensions * 6 + 4 * total_l_reads + 4 * total_r_reads + total_ctg_len +
                  total_l_reads * max_read_size * 2 + total_r_reads * max_read_size * 2 +
                  8 * tot_extensions + total_r_reads * max_read_size + total_l_reads * max_read_size + 8 * 3 +
                  SIZEOF_LOC_HT * Int(ht_tot_size) + tot_extensions * max_walk_len +
                  (max_mer_len + max_walk_len) * tot_extensions + SIZEOF_LOC_HT_BOOL * tot_extensions * max_walk_len
    print_vals("Total GPU mem required (GBs):", gpu_mem_req / (1024 * 1024 * 1024))
    println("GPU 0 has free memory (Mbytes):=", fmtv(GPU_FREE_MB), ", out of total (Mbytes):=", fmtv(GPU_TOTAL_MB))
    gpu_mem_avail = round(Int, GPU_FREE_MB * 1024 * 1024)
    factor = Float64(0.90f0)
    print_vals("GPU Mem using (MB):", (gpu_mem_avail * factor) / (1024 * 1024))
    iterations = ceil(Int, gpu_mem_req / (gpu_mem_avail * factor))
    print_vals("Iterations:", iterations)
    slice_size = tot_extensions ÷ iterations
    remaining = tot_extensions % iterations
    max_ht = UInt32(0); max_r_rds_its = UInt32(0); max_l_rds_its = UInt32(0); max_ctg_len_it = UInt32(0)
    test_sum = UInt32(0)
    for i in 0:iterations-1
        e = (i + 1) * slice_size + (i < iterations - 1 ? 0 : remaining)
        a = i * slice_size
        max_ht = max(max_ht, accum(ht_sizes, a, e))
        max_r_rds_its = max(max_r_rds_its, accum(r_cnts, a, e))
        max_l_rds_its = max(max_l_rds_its, accum(l_cnts, a, e))
        max_ctg_len_it = max(max_ctg_len_it, accum(ctg_sizes, a, e))
        test_sum += accum(ht_sizes, a, e)
    end
    print_vals("test_sum:", Int(test_sum) * SIZEOF_LOC_HT)
    print_vals("slice size regular:", slice_size)
    slice_size = slice_size + remaining
    print_vals("slice size maximum:", slice_size)
    print_vals("max ctg size:", max_ctg_size, "slice size:", slice_size, "product:",
               (UInt32(max_ctg_size) * UInt32(slice_size)))
    cpu_mem_est = 4 * slice_size * 4 + max_ctg_size * slice_size * 2 + 8 * slice_size +
                  max_l_count * max_read_size * slice_size + max_r_count * max_read_size * slice_size +
                  4 * max_l_count * slice_size + 4 * max_r_count * slice_size +
                  slice_size * max_walk_len * iterations * 2 + 4 * slice_size * iterations * 2
    print_vals("cpu_mem:", cpu_mem_est)
    mem_timer = Timer()
    cpu_mem_aloc_time = 0.0; gpu_mem_aloc_time = 0.0; cpu_mem_dealoc_time = 0.0; gpu_mem_dealoc_time = 0.0

    start!(mem_timer)
    ctg_seqs_h = Vector{UInt8}(undef, max_ctg_size * slice_size)
    ctg_seq_offsets_h = Vector{UInt32}(undef, slice_size)
    depth_h = Vector{Float64}(undef, slice_size)
    reads_left_h = Vector{UInt8}(undef, max_l_count * max_read_size * slice_size)
    reads_right_h = Vector{UInt8}(undef, max_r_count * max_read_size * slice_size)
    quals_right_h = Vector{UInt8}(undef, max_r_count * max_read_size * slice_size)
    quals_left_h = Vector{UInt8}(undef, max_l_count * max_read_size * slice_size)
    reads_l_offset_h = Vector{UInt32}(undef, max_l_count * slice_size)
    reads_r_offset_h = Vector{UInt32}(undef, max_r_count * slice_size)
    rds_l_cnt_offset_h = Vector{UInt32}(undef, slice_size)
    rds_r_cnt_offset_h = Vector{UInt32}(undef, slice_size)
    longest_walks_r_h = Vector{UInt8}(undef, slice_size * max_walk_len * iterations)
    longest_walks_l_h = Vector{UInt8}(undef, slice_size * max_walk_len * iterations)
    final_walk_lens_r_h = Vector{UInt32}(undef, slice_size * iterations)
    final_walk_lens_l_h = Vector{UInt32}(undef, slice_size * iterations)
    prefix_ht_size_h = Vector{UInt32}(undef, slice_size)
    stop!(mem_timer)
    cpu_mem_aloc_time += total(mem_timer)
    gpu_mem_req = 4 * slice_size * 6 + 4 * 3 + 4 * Int(max_l_rds_its) + 4 * Int(max_r_rds_its) + Int(max_ctg_len_it) +
                  Int(max_l_rds_its) * max_read_size * 2 + Int(max_r_rds_its) * max_read_size * 2 + 8 * slice_size +
                  SIZEOF_LOC_HT * Int(max_ht) + slice_size * max_walk_len + (max_mer_len + max_walk_len) * slice_size +
                  SIZEOF_LOC_HT_BOOL * slice_size * max_walk_len
    print_vals("Device Mem requesting per slice (MB):", gpu_mem_req / (1024 * 1024))
    print_vals("**old lochash size:", SIZEOF_LOC_HT * Int(UInt32(max_read_size) * UInt32(max_read_count)) * slice_size,
               "new local hash:", SIZEOF_LOC_HT * Int(max_ht))
    print_vals("**boolhash size:", SIZEOF_LOC_HT_BOOL * slice_size * max_walk_len)
    print_vals("**max_read_count:", max_read_count)
    print_vals("max read l count:", max_l_count)
    print_vals("max read r count:", max_r_count)
    print_vals("size of loc_host:", SIZEOF_LOC_HT)

    start!(mem_timer)
    prefix_ht_size_d = dev(UInt32, slice_size)
    ctg_seq_offsets_d = dev(UInt32, slice_size)
    reads_l_offset_d = dev(UInt32, Int(max_l_rds_its))
    reads_r_offset_d = dev(UInt32, Int(max_r_rds_its))
    rds_l_cnt_offset_d = dev(UInt32, slice_size)
    rds_r_cnt_offset_d = dev(UInt32, slice_size)
    ctg_seqs_d = dev(UInt8, Int(max_ctg_len_it))
    reads_left_d = dev(UInt8, max_read_size * Int(max_l_rds_its))
    reads_right_d = dev(UInt8, max_read_size * Int(max_r_rds_its))
    depth_d = dev(Float64, slice_size)
    quals_right_d = dev(UInt8, max_read_size * Int(max_r_rds_its))
    quals_left_d = dev(UInt8, max_read_size * Int(max_l_rds_its))
    ht_key_d = dev(Int32, Int(max_ht))
    ht_cnt_d = dev(UInt32, 8 * Int(max_ht))
    ht_ext_d = dev(UInt8, Int(max_ht))
    longest_walks_d = dev(UInt8, slice_size * max_walk_len)
    mer_walk_temp_d = dev(UInt8, (max_mer_len + max_walk_len) * slice_size)
    bool_key_d = dev(Int32, slice_size * max_walk_len)
    final_walk_lens_d = dev(UInt32, slice_size)
    JACC.synchronize()
    stop!(mem_timer)
    gpu_mem_aloc_time += total(mem_timer)

    loop_time = Timer()
    start!(loop_time)
    data_mv_tim = 0.0
    packing_tim = 0.0
    kernel_tim = 0.0
    slice_size = tot_extensions ÷ iterations
    for slice in 0:iterations-1
        print_vals("Done(%):", (slice / iterations) * 100)
        left_over = iterations - 1 == slice ? tot_extensions % iterations : 0
        slice_data = data_in[slice*slice_size+1:(slice+1)*slice_size+left_over]
        vec_size = length(slice_data)
        print_vals("current_slice vec_size:", vec_size)
        print_vals("current_slice slice_size:", slice_size)
        print_vals("Starting Data Packing")
        ctgs_offset_sum = 0
        prefix_ht_sum = UInt32(0)
        reads_r_offset_sum = 0
        reads_l_offset_sum = 0
        read_l_index = 0
        read_r_index = 0
        tim_temp = Timer()
        start!(tim_temp)
        for i in 1:vec_size
            c = slice_data[i]
            depth_h[i] = c.depth
            s = codeunits(c.seq)
            copyto!(ctg_seqs_h, ctgs_offset_sum + 1, s, 1, length(s))
            ctgs_offset_sum += length(s)
            ctg_seq_offsets_h[i] = ctgs_offset_sum
            prefix_ht_sum += UInt32(c.max_reads * max_read_size)
            prefix_ht_size_h[i] = prefix_ht_sum
            for r in c.reads_left
                q = codeunits(r.seq)
                copyto!(reads_left_h, reads_l_offset_sum + 1, q, 1, length(q))
                copyto!(quals_left_h, reads_l_offset_sum + 1, codeunits(r.quals), 1, length(r.quals))
                reads_l_offset_sum += length(q)
                read_l_index += 1
                reads_l_offset_h[read_l_index] = reads_l_offset_sum
            end
            rds_l_cnt_offset_h[i] = read_l_index
            for r in c.reads_right
                q = codeunits(r.seq)
                copyto!(reads_right_h, reads_r_offset_sum + 1, q, 1, length(q))
                copyto!(quals_right_h, reads_r_offset_sum + 1, codeunits(r.quals), 1, length(r.quals))
                reads_r_offset_sum += length(q)
                read_r_index += 1
                reads_r_offset_h[read_r_index] = reads_r_offset_sum
            end
            rds_r_cnt_offset_h[i] = read_r_index
        end
        stop!(tim_temp)
        packing_tim += total(tim_temp)

        start!(tim_temp)
        print_vals("Host to Device Transfer...")
        up!(prefix_ht_size_d, prefix_ht_size_h, vec_size)
        up!(ctg_seq_offsets_d, ctg_seq_offsets_h, vec_size)
        up!(reads_l_offset_d, reads_l_offset_h, read_l_index)
        up!(reads_r_offset_d, reads_r_offset_h, read_r_index)
        up!(rds_l_cnt_offset_d, rds_l_cnt_offset_h, vec_size)
        up!(rds_r_cnt_offset_d, rds_r_cnt_offset_h, vec_size)
        up!(ctg_seqs_d, ctg_seqs_h, ctgs_offset_sum)
        up!(reads_left_d, reads_left_h, reads_l_offset_sum)
        up!(reads_right_d, reads_right_h, reads_r_offset_sum)
        up!(depth_d, depth_h, vec_size)
        up!(quals_right_d, quals_right_h, reads_r_offset_sum)
        up!(quals_left_d, quals_left_h, reads_l_offset_sum)
        stop!(tim_temp)
        data_mv_tim += total(tim_temp)

        thread_per_blk = 512
        blocks = (vec_size * 32 + thread_per_blk) ÷ thread_per_blk
        print_vals("Calling Kernel with blocks:", blocks, "Threads:", thread_per_blk)
        walk!(reads, quals, offs, cnts) =
            JACC.parallel_for(range = vec_size * 32, f = iterative_walks_kernel, threads = 32, shmem_size = 8,
                              sync = false,
                              args = (ctg_seq_offsets_d, ctg_seqs_d, reads, quals, offs, cnts, depth_d,
                                      ht_key_d, ht_cnt_d, ht_ext_d, prefix_ht_size_d, bool_key_d, Int32(mer_len),
                                      Int32(max_mer_len), Int32(max_walk_len), longest_walks_d, mer_walk_temp_d,
                                      final_walk_lens_d))
        if !WARMED[]   # JIT warm-up (the kernel only writes scratch and its outputs)
            walk!(reads_right_d, quals_right_d, reads_r_offset_d, rds_r_cnt_offset_d)
            JACC.synchronize()
            WARMED[] = true
        end
        start!(tim_temp)
        kernel_tim += elapsed_ns(() -> walk!(reads_right_d, quals_right_d, reads_r_offset_d, rds_r_cnt_offset_d)) * 1e-9
        stop!(tim_temp)

        print_vals("revcomp-ing the contigs for next kernel")
        ctgs_seqs_rc_h = similar(ctg_seqs_h)
        for j in 1:vec_size
            a = j == 1 ? 0 : Int(ctg_seq_offsets_h[j-1])
            b = Int(ctg_seq_offsets_h[j])
            ctgs_seqs_rc_h[a+1:b] .= revcomp_bytes(@view ctg_seqs_h[a+1:b])
        end
        start!(tim_temp)
        copyto!(longest_walks_r_h, slice * max_walk_len * slice_size + 1, longest_walks_d, 1, vec_size * max_walk_len)
        copyto!(final_walk_lens_r_h, slice * slice_size + 1, final_walk_lens_d, 1, vec_size)
        up!(ctg_seqs_d, ctgs_seqs_rc_h, ctgs_offset_sum)
        stop!(tim_temp)
        data_mv_tim += total(tim_temp)

        kernel_tim += elapsed_ns(() -> walk!(reads_left_d, quals_left_d, reads_l_offset_d, rds_l_cnt_offset_d)) * 1e-9

        print_vals("Device to Host Transfer...", "Copying back left walks")
        start!(tim_temp)
        copyto!(longest_walks_l_h, slice * max_walk_len * slice_size + 1, longest_walks_d, 1, vec_size * max_walk_len)
        copyto!(final_walk_lens_l_h, slice * slice_size + 1, final_walk_lens_d, 1, vec_size)
        stop!(tim_temp)
        data_mv_tim += total(tim_temp)
    end
    stop!(loop_time)
    print_vals("Total Loop Time:", total(loop_time))
    print_vals("Total Data Move Time:", data_mv_tim)
    print_vals("Total Packing Time:", packing_tim)
    print(stderr, "Total Kernel Time (s):", fmtv(kernel_tim), "\n")

    loc_left_over = tot_extensions % iterations
    for j in 0:iterations-1
        loc_size = j == iterations - 1 ? slice_size + loc_left_over : slice_size
        for i in 0:loc_size-1
            c = data_in[j*slice_size+i+1]
            ll = final_walk_lens_l_h[j*slice_size+i+1]
            if ll != 0
                o = j * slice_size * max_walk_len + max_walk_len * i
                c.seq = revcomp(String(longest_walks_l_h[o+1:o+ll])) * c.seq
            end
            rl = final_walk_lens_r_h[j*slice_size+i+1]
            if rl != 0
                o = j * slice_size * max_walk_len + max_walk_len * i
                c.seq = c.seq * String(longest_walks_r_h[o+1:o+rl])
            end
            print(out_file, c.cid, " ", c.seq, "\n")
        end
    end

    start!(mem_timer)
    for a in (prefix_ht_size_d, ctg_seq_offsets_d, reads_l_offset_d, reads_r_offset_d, rds_l_cnt_offset_d,
              rds_r_cnt_offset_d, ctg_seqs_d, reads_left_d, reads_right_d, depth_d, quals_right_d, quals_left_d,
              ht_key_d, ht_cnt_d, ht_ext_d, longest_walks_d, mer_walk_temp_d, bool_key_d, final_walk_lens_d)
        finalize(a)
    end
    stop!(mem_timer)
    gpu_mem_dealoc_time += total(mem_timer)
    start!(mem_timer)
    stop!(mem_timer)
    cpu_mem_dealoc_time += total(mem_timer)
    print_vals("gpu_aloc_time:", gpu_mem_aloc_time, "gpu_dealoc_time:", gpu_mem_dealoc_time, "cpu_aloc_time:",
               cpu_mem_aloc_time, "cpu_dealoc_time:", cpu_mem_dealoc_time)
end

function main(args)
    if length(args) != 4 - 1
        print_vals("argc:" * string(length(args) + 1))
        println("Usage:")
        println("./build/ht_loc ../locassm_data/localassm_extend_7-21.dat 21 ./out_file.dat")
        return
    end
    in_file = args[1]
    max_mer_len = parse(Int, args[2])
    ofile = open(args[3], "w")
    data_in, max_ctg_size, max_read_size, _, _ = read_locassm_data(in_file)
    overall_time = Timer()
    start!(overall_time)

    zero_slice = CtgWithReads[]
    mid_slice = CtgWithReads[]
    outlier_slice = CtgWithReads[]
    newsizes() = (UInt32[], UInt32[], UInt32[], UInt32[])   # ht, ctg, l, r
    sizes_mid = newsizes()
    sizes_out = newsizes()
    mid_l_max = mid_r_max = outlier_l_max = outlier_r_max = 0
    mid_max_contig_sz = outliers_max_contig_sz = 0
    for c in data_in
        if c.max_reads == 0
            push!(zero_slice, c)
            continue
        end
        mid = c.max_reads < 10
        s = mid ? sizes_mid : sizes_out
        push!(mid ? mid_slice : outlier_slice, c)
        push!(s[1], UInt32(c.max_reads * max_read_size))
        push!(s[2], UInt32(length(c.seq)))
        push!(s[3], UInt32(length(c.reads_left)))
        push!(s[4], UInt32(length(c.reads_right)))
        if mid
            mid_l_max = max(mid_l_max, length(c.reads_left))
            mid_r_max = max(mid_r_max, length(c.reads_right))
            mid_max_contig_sz = max(mid_max_contig_sz, length(c.seq))
        else
            outlier_l_max = max(outlier_l_max, length(c.reads_left))
            outlier_r_max = max(outlier_r_max, length(c.reads_right))
            outliers_max_contig_sz = max(outliers_max_contig_sz, length(c.seq))
        end
    end

    print_vals("zeroes, count:", length(zero_slice))
    file_time = Timer()
    start!(file_time)
    for c in zero_slice
        print(ofile, c.cid, " ", c.seq, "\n")
    end
    stop!(file_time)
    print_vals("zeroes file write time:", total(file_time))
    print_vals("mids calling", "mids count:", length(mid_slice))
    call_kernel(mid_slice, mid_max_contig_sz, max_read_size, mid_r_max, mid_l_max, max_mer_len, sizes_mid, ofile)
    print_vals("outliers calling", "outliers count:", length(outlier_slice))
    call_kernel(outlier_slice, outliers_max_contig_sz, max_read_size, outlier_r_max, outlier_l_max, max_mer_len,
                sizes_out, ofile)
    stop!(overall_time)
    print_vals("Total Time including file write:", total(overall_time))
    close(ofile)
end

main(ARGS)
