# hisparse: one HiSparse decode step (backup, invalidate, resolve,
# gather_compact, gather_plan), checked against the CPU reference, then timed.
# Ported from hisparse-omp (resolve: one 256-wide work group per batch row
# running the -omp phases with group prefix sums), output and checks as -cuda.
# Usage: julia --project=../jacc-common main.jl <num_rows> <top_k> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Caches are arrays of 16-byte units. CUDA copies with 16-byte vectors when
# every base, stride and span is 16-byte aligned, which holds for the fixed
# layout below (row 512, value 384, scale 128 bytes).
const U16 = NTuple{4,VecElement{UInt32}}
const UNIT = 16
const ZERO16 = (VecElement(0x00000000), VecElement(0x00000000), VecElement(0x00000000), VecElement(0x00000000))
const LANES = 32           # one CUDA warp per copied row
const NT = 256             # work items per resolve group (-omp team size)
const TOKEN_DONE = Int32(-1)
const HASH_EMPTY = Int32(-1)

@inline hash_slot(key::Int32, hash_size::Int32) =
    ((reinterpret(UInt32, key) * 0x9e3779b1) % reinterpret(UInt32, hash_size)) % Int32

# Byte offset of byte b of cache row `row` (split value/scale layout when value_bytes > 0).
@inline function row_byte_offset(row::Int64, block_size::Int32, block_stride::Int64,
                                 row_bytes::Int64, value_bytes::Int64, b::Int64)
    page = (row ÷ block_size) * block_stride
    offset = row % block_size
    value_bytes <= 0 && return page + offset * row_bytes + b
    b < value_bytes && return page + offset * value_bytes + b
    return page + block_size * value_bytes + offset * (row_bytes - value_bytes) + (b - value_bytes)
end

@inline function attention_of(physical_row::Int32, hot_block_size::Int32, attention_block_stride::Int64)
    physical_row < 0 && return Int32(-1)
    return ((physical_row ÷ hot_block_size) * attention_block_stride + physical_row % hot_block_size) % Int32
end

@inline function physical_hot_row(table, row::Int32, table_stride::Int64, block_size::Int32, slot::Int32)
    @inbounds block = table[Int64(row) * table_stride + slot ÷ block_size + 1]
    return (Int64(block) * block_size + slot % block_size) % Int32
end

# ---------------------------------------------------------------- row copies

# Lane `lane` of LANES copies units lane, lane + LANES, ... of the value span,
# then of the scale span. Offsets in bytes.
@inline function copy_row_lanes!(dst, src, src_row, src_scale, dst_row, dst_scale, value_units, units, lane)
    sv = src_row ÷ UNIT; dv = dst_row ÷ UNIT
    u = lane
    while u < value_units
        @inbounds dst[dv + u + 1] = src[sv + u + 1]
        u += LANES
    end
    ss = src_scale ÷ UNIT; ds = dst_scale ÷ UNIT
    u = lane
    while u < units - value_units
        @inbounds dst[ds + u + 1] = src[ss + u + 1]
        u += LANES
    end
end

@inline function zero_row_lanes!(dst, dst_row, dst_scale, value_units, units, lane)
    dv = dst_row ÷ UNIT
    u = lane
    while u < value_units
        @inbounds dst[dv + u + 1] = ZERO16
        u += LANES
    end
    ds = dst_scale ÷ UNIT
    u = lane
    while u < units - value_units
        @inbounds dst[ds + u + 1] = ZERO16
        u += LANES
    end
end

struct Layout
    row_bytes::Int64
    row_value_bytes::Int64
    value_bytes::Int64
    units::Int64
    value_units::Int64
end
Layout(row_bytes, row_value_bytes) = (vb = row_value_bytes > 0 ? row_value_bytes : row_bytes;
    Layout(row_bytes, row_value_bytes, vb, row_bytes ÷ UNIT, vb ÷ UNIT))

@inline function copy_cache_row!(dst, src, L::Layout, s::Int64, sbs::Int32, sstride::Int64,
                                 d::Int64, dbs::Int32, dstride::Int64, lane)
    copy_row_lanes!(dst, src,
        row_byte_offset(s, sbs, sstride, L.row_bytes, L.row_value_bytes, Int64(0)),
        row_byte_offset(s, sbs, sstride, L.row_bytes, L.row_value_bytes, L.value_bytes),
        row_byte_offset(d, dbs, dstride, L.row_bytes, L.row_value_bytes, Int64(0)),
        row_byte_offset(d, dbs, dstride, L.row_bytes, L.row_value_bytes, L.value_bytes),
        L.value_units, L.units, lane)
end

@inline function zero_cache_row!(dst, L::Layout, d::Int64, dbs::Int32, dstride::Int64, lane)
    zero_row_lanes!(dst,
        row_byte_offset(d, dbs, dstride, L.row_bytes, L.row_value_bytes, Int64(0)),
        row_byte_offset(d, dbs, dstride, L.row_bytes, L.row_value_bytes, L.value_bytes),
        L.value_units, L.units, lane)
end

function backup_kernel(t, src_cache, src_indices, host_cache, dst_slots, L::Layout,
                       src_block_stride::Int64, src_block_size::Int32, host_block_stride::Int64,
                       host_block_size::Int32, src_rows::Int64, host_rows::Int64)
    t0 = Int64(t - 1)
    i = t0 ÷ LANES; lane = t0 % LANES
    @inbounds s = src_indices[i + 1]
    @inbounds d = dst_slots[i + 1]
    (s < 0 || s >= src_rows || d < 0 || d >= host_rows) && return nothing
    copy_cache_row!(host_cache, src_cache, L, s, src_block_size, src_block_stride,
                    d, host_block_size, host_block_stride, lane)
    return nothing
end

function backup!(src_cache, src_indices, host_cache, dst_slots, L, src_block_stride, src_block_size,
                 host_block_stride, host_block_size, num_items, src_rows, host_rows)
    num_items == 0 && return
    JACC.parallel_for(range = Int(num_items) * LANES, f = backup_kernel,
        args = (src_cache, src_indices, host_cache, dst_slots, L, Int64(src_block_stride), Int32(src_block_size),
                Int64(host_block_stride), Int32(host_block_size), Int64(src_rows), Int64(host_rows)),
        sync = false, shmem_size = 0)
end

# One 256-wide group per token, as CUDA's one block per token.
const INV_THREADS = 256
function invalidate_kernel(t, dgi, state_idx_tab, req_id_per_token, written_slots,
                           num_request_ids::Int64, num_state_rows::Int64, region_stride::Int64)
    t0 = Int32(t - 1)
    token = t0 ÷ Int32(INV_THREADS); tid = t0 % Int32(INV_THREADS)
    @inbounds req = req_id_per_token[token + 1]
    (req < 0 || req >= num_request_ids) && return nothing
    @inbounds state = state_idx_tab[req + 1]
    @inbounds written = written_slots[token + 1]
    (state < 0 || state >= num_state_rows || written < 0) && return nothing
    row = Int64(state) * region_stride
    offset = Int64(tid)
    while offset < region_stride
        @inbounds if dgi[row + offset + 1] == written
            dgi[row + offset + 1] = Int32(-1)
        end
        offset += INV_THREADS
    end
    return nothing
end

function invalidate!(dgi, state_tab, req, written, num_tokens, num_request_ids, num_state_rows, region_stride)
    (num_tokens == 0 || num_state_rows == 0 || region_stride == 0) && return
    JACC.parallel_for(range = Int(num_tokens) * INV_THREADS, f = invalidate_kernel,
        args = (dgi, state_tab, req, written, Int64(num_request_ids), Int64(num_state_rows), Int64(region_stride)),
        sync = false, threads = INV_THREADS, shmem_size = 0)
end

function gather_plan_kernel(t, host_cache, hot_cache, global_indices, hot_indices, miss_mask,
                            attention_indices, request_state_indices, host_rows::Int64,
                            host_block_size::Int32, host_block_stride::Int64, hot_rows::Int64, L::Layout,
                            hot_block_stride::Int64, hot_block_size::Int32, top_k::Int32,
                            attention_block_stride::Int64)
    t0 = Int64(t - 1)
    item = t0 ÷ LANES; lane = t0 % LANES
    row = item ÷ top_k
    @inbounds is_padding = request_state_indices[row + 1] < 0
    @inbounds dst = hot_indices[item + 1]
    if lane == 0
        @inbounds attention_indices[item + 1] = is_padding ? Int32(-1) :
            attention_of(dst, hot_block_size, attention_block_stride)
    end
    @inbounds (is_padding || miss_mask[item + 1] == 0) && return nothing
    @inbounds g = global_indices[item + 1]
    (g < 0 || dst < 0 || dst >= hot_rows) && return nothing
    if g < host_rows
        copy_cache_row!(hot_cache, host_cache, L, Int64(g), host_block_size, host_block_stride,
                        Int64(dst), hot_block_size, hot_block_stride, lane)
    else
        zero_cache_row!(hot_cache, L, Int64(dst), hot_block_size, hot_block_stride, lane)
    end
    return nothing
end

function gather_plan!(host_cache, hot_cache, global_indices, hot_indices, miss_mask, attention_indices,
                      request_state_indices, host_rows, host_block_size, host_block_stride, hot_rows, L,
                      hot_block_stride, hot_block_size, num_rows, top_k, attention_block_stride)
    (num_rows == 0 || top_k == 0) && return
    JACC.parallel_for(range = Int(num_rows) * Int(top_k) * LANES, f = gather_plan_kernel,
        args = (host_cache, hot_cache, global_indices, hot_indices, miss_mask, attention_indices,
                request_state_indices, Int64(host_rows), Int32(host_block_size), Int64(host_block_stride),
                Int64(hot_rows), L, Int64(hot_block_stride), Int32(hot_block_size), Int32(top_k),
                Int64(attention_block_stride)),
        sync = false, shmem_size = 0)
end

function gather_compact_kernel(t, host_cache, hot_cache, miss_global_indices, miss_hot_indices, miss_counts,
                               host_rows::Int64, host_block_size::Int32, host_block_stride::Int64,
                               hot_rows::Int64, L::Layout, hot_block_stride::Int64, hot_block_size::Int32,
                               top_k::Int32)
    t0 = Int64(t - 1)
    item = t0 ÷ LANES; lane = t0 % LANES
    row = item ÷ top_k; col = item % top_k
    @inbounds miss_count = miss_counts[row + 1]
    miss_count = miss_count < 0 ? Int32(0) : (miss_count > top_k ? top_k : miss_count)
    col >= miss_count && return nothing
    @inbounds g = miss_global_indices[item + 1]
    @inbounds dst = miss_hot_indices[item + 1]
    (g < 0 || dst < 0 || dst >= hot_rows) && return nothing
    if g < host_rows
        copy_cache_row!(hot_cache, host_cache, L, Int64(g), host_block_size, host_block_stride,
                        Int64(dst), hot_block_size, hot_block_stride, lane)
    else
        zero_cache_row!(hot_cache, L, Int64(dst), hot_block_size, hot_block_stride, lane)
    end
    return nothing
end

function gather_compact!(host_cache, hot_cache, miss_g, miss_h, miss_counts, host_rows, host_block_size,
                         host_block_stride, hot_rows, L, hot_block_stride, hot_block_size, num_rows, top_k)
    (num_rows == 0 || top_k == 0) && return
    JACC.parallel_for(range = Int(num_rows) * Int(top_k) * LANES, f = gather_compact_kernel,
        args = (host_cache, hot_cache, miss_g, miss_h, miss_counts, Int64(host_rows), Int32(host_block_size),
                Int64(host_block_stride), Int64(hot_rows), L, Int64(hot_block_stride), Int32(hot_block_size),
                Int32(top_k)),
        sync = false, shmem_size = 0)
end

# ---------------------------------------------------------------- resolve

struct CasEmpty end
@inline (::CasEmpty)(old::Int32, g::Int32) = old == HASH_EMPTY ? g : old

# Exclusive prefix sum of v over the group (buf: NT shared Int32). Returns (exclusive, total).
@inline function team_exclusive_scan(buf, v::Int32, tid::Int32)
    @inbounds buf[tid + 1] = v
    JACC.sync_workgroup()
    d = Int32(1)
    while d < NT
        @inbounds x = tid >= d ? buf[tid - d + 1] : Int32(0)
        JACC.sync_workgroup()
        @inbounds buf[tid + 1] += x
        JACC.sync_workgroup()
        d <<= 1
    end
    @inbounds total = buf[NT]
    @inbounds excl = buf[tid + 1] - v
    JACC.sync_workgroup()
    return excl, total
end

@inline function store_hot_index!(row_out, row_attn, out_off, attn_off, i, physical_row::Int32, hbs, abs_)
    @inbounds row_out[out_off + i + 1] = physical_row
    @inbounds row_attn[attn_off + i + 1] = attention_of(physical_row, hbs, abs_)
end

# Scalars of the resolve launch (main passes every optional table, so the
# -omp/-cuda null-pointer branches are not ported).
struct ResolveParams
    request_state_count::Int32
    host_rows::Int64
    hot_table_stride::Int64
    hot_block_size::Int32
    top_k::Int32
    hot_size::Int32
    region_stride::Int64
    attention_block_stride::Int64
    source_bt_stride::Int64
    source_num_reqs::Int32
    source_num_blocks::Int32
    source_block_size::Int32
    resident_bt_stride::Int64
    resident_num_reqs::Int32
    resident_num_blocks::Int32
    resident_block_size::Int32
    resident_null_block::Int32
    input_row_stride::Int64
    attention_row_stride::Int64
    valid_count_stride::Int64
end

function resolve_kernel(t, a, p::ResolveParams)
    team_scan = shared_inline(SharedZeros{Int32,NT}())
    t0 = Int32(t - 1)
    batch_row = t0 ÷ Int32(NT)
    tid = t0 % Int32(NT)
    top_k = p.top_k
    hot_size = p.hot_size
    hash_size = Int32(2) * top_k
    region_stride = p.region_stride
    hbs = p.hot_block_size
    abs_ = p.attention_block_stride

    @inbounds request_row = a.request_ids[batch_row + 1]
    @inbounds state_row = (request_row >= 0 && request_row < p.request_state_count) ?
        a.request_state_indices[request_row + 1] : Int32(-1)
    out_off = Int64(batch_row) * top_k
    attn_off = Int64(batch_row) * p.attention_row_stride
    if state_row < 0
        i = tid
        while i < top_k
            @inbounds a.hot_indices[out_off + i + 1] = Int32(-1)
            @inbounds a.attention_indices[attn_off + i + 1] = Int32(-1)
            @inbounds a.resolved[out_off + i + 1] = Int32(-1)
            i += Int32(NT)
        end
        if tid == 0
            @inbounds a.valid_counts[Int64(batch_row) * p.valid_count_stride + 1] = Int32(0)
            @inbounds a.swap_counts[batch_row + 1] = Int32(0)
        end
        return nothing
    end

    topk_off = Int64(batch_row) * p.input_row_stride
    dgi_off = Int64(state_row) * region_stride
    lru_off = Int64(state_row) * hot_size
    s_topk = Int64(batch_row) * top_k
    s_hash = Int64(batch_row) * hash_size
    s_hot = Int64(batch_row) * hot_size
    row_out = a.hot_indices; row_attn = a.attention_indices

    # Phase 1: translate and resolve resident rows.
    local_phase1 = Int32(0)
    local_valid = Int32(0)
    i = tid
    while i < top_k
        @inbounds token_index = a.global_indices[topk_off + i + 1]
        g = token_index
        resident_row = Int32(-1)
        request_id = request_row
        source_block = token_index >= 0 ? token_index ÷ p.source_block_size : Int32(-1)
        if request_id >= 0 && request_id < p.source_num_reqs && source_block >= 0 && source_block < p.source_num_blocks
            @inbounds physical_block = a.source_block_table[Int64(request_id) * p.source_bt_stride + source_block + 1]
            g = physical_block > 0 ? physical_block * p.source_block_size + token_index % p.source_block_size : Int32(-1)
        else
            g = Int32(-1)
        end
        resident_block = token_index >= 0 ? token_index ÷ p.resident_block_size : Int32(-1)
        if request_id >= 0 && request_id < p.resident_num_reqs && resident_block >= 0 && resident_block < p.resident_num_blocks
            @inbounds physical_block = a.resident_block_table[Int64(request_id) * p.resident_bt_stride + resident_block + 1]
            if physical_block != p.resident_null_block && physical_block >= 0
                resident_row = physical_block * p.resident_block_size + token_index % p.resident_block_size
            end
        end
        if g >= p.host_rows
            g = Int32(-1)
        end
        @inbounds a.resolved[out_off + i + 1] = g
        if resident_row >= 0 || g >= 0
            local_valid += Int32(1)
        end
        @inbounds a.miss_mask[out_off + i + 1] = Int32(0)
        if resident_row >= 0
            store_hot_index!(row_out, row_attn, out_off, attn_off, i, resident_row, hbs, abs_)
            @inbounds a.scratch_topk[s_topk + i + 1] = TOKEN_DONE
            local_phase1 += Int32(1)
        elseif g < 0
            store_hot_index!(row_out, row_attn, out_off, attn_off, i, Int32(-1), hbs, abs_)
            @inbounds a.scratch_topk[s_topk + i + 1] = TOKEN_DONE
            local_phase1 += Int32(1)
        else
            @inbounds a.scratch_topk[s_topk + i + 1] = g
        end
        i += Int32(NT)
    end
    _, phase1 = team_exclusive_scan(team_scan, local_phase1, tid)
    _, valid = team_exclusive_scan(team_scan, local_valid, tid)
    if tid == 0
        @inbounds a.valid_counts[Int64(batch_row) * p.valid_count_stride + 1] = valid
    end
    if phase1 == top_k
        if tid == 0
            @inbounds a.swap_counts[batch_row + 1] = Int32(0)
        end
        return nothing
    end

    i = tid
    while i < hash_size
        @inbounds a.scratch_hash_keys[s_hash + i + 1] = HASH_EMPTY
        i += Int32(NT)
    end
    JACC.sync_workgroup()
    i = tid
    while i < top_k
        @inbounds g = a.scratch_topk[s_topk + i + 1]
        if g != TOKEN_DONE
            slot = hash_slot(g, hash_size)
            while true
                @inbounds old = (JACC.@atomic :monotonic a.scratch_hash_keys[s_hash + slot + 1] CasEmpty() g).first
                (old == HASH_EMPTY || old == g) && break
                slot = (slot + Int32(1)) % hash_size
            end
            @inbounds a.scratch_hash_vals[s_hash + slot + 1] = i % Int16
        end
        i += Int32(NT)
    end
    JACC.sync_workgroup()

    # Phase 2: look up each hot slot's owner, then compact hits forward and
    # evictables backward per contiguous chunk.
    pos = tid
    while pos < hot_size
        @inbounds slot = a.lru_slots[lru_off + pos + 1]
        @inbounds cached_g = (slot >= 0 && slot < region_stride) ? a.dgi[dgi_off + slot + 1] : Int32(-1)
        found = Int32(-1)
        if cached_g >= 0
            h = hash_slot(cached_g, hash_size)
            while true
                @inbounds k = a.scratch_hash_keys[s_hash + h + 1]
                if k == cached_g
                    @inbounds found = Int32(a.scratch_hash_vals[s_hash + h + 1])
                    break
                end
                k == HASH_EMPTY && break
                h = (h + Int32(1)) % hash_size
            end
        end
        @inbounds a.scratch_found[s_hot + pos + 1] = found % Int16
        pos += Int32(NT)
    end
    JACC.sync_workgroup()
    lru_chunk = (hot_size + Int32(NT) - Int32(1)) ÷ Int32(NT)
    lru_begin = min(tid * lru_chunk, hot_size)
    lru_end = min(lru_begin + lru_chunk, hot_size)
    chunk_hits = Int32(0)
    for q in lru_begin:(lru_end - Int32(1))
        @inbounds chunk_hits += a.scratch_found[s_hot + q + 1] >= 0 ? Int32(1) : Int32(0)
    end
    hit_index, total_hits = team_exclusive_scan(team_scan, chunk_hits, tid)
    evict_index = lru_begin - hit_index
    for q in lru_begin:(lru_end - Int32(1))
        @inbounds slot = a.lru_slots[lru_off + q + 1]
        @inbounds f = Int32(a.scratch_found[s_hot + q + 1])
        if f >= 0
            @inbounds a.scratch_topk[s_topk + f + 1] = TOKEN_DONE
            store_hot_index!(row_out, row_attn, out_off, attn_off, f,
                physical_hot_row(a.hot_block_table, request_row, p.hot_table_stride, hbs, Int32(slot)), hbs, abs_)
            @inbounds a.scratch_lru_out[s_hot + hit_index + 1] = slot
            hit_index += Int32(1)
        else
            @inbounds a.scratch_lru_out[s_hot + hot_size - Int32(1) - evict_index + 1] = slot
            evict_index += Int32(1)
        end
    end
    JACC.sync_workgroup()

    # Phase 3: number the misses per contiguous chunk and assign eviction slots.
    topk_chunk = (top_k + Int32(NT) - Int32(1)) ÷ Int32(NT)
    topk_begin = min(tid * topk_chunk, top_k)
    topk_end = min(topk_begin + topk_chunk, top_k)
    chunk_misses = Int32(0)
    for q in topk_begin:(topk_end - Int32(1))
        @inbounds chunk_misses += a.scratch_topk[s_topk + q + 1] != TOKEN_DONE ? Int32(1) : Int32(0)
    end
    m, total_misses = team_exclusive_scan(team_scan, chunk_misses, tid)
    for q in topk_begin:(topk_end - Int32(1))
        @inbounds g = a.scratch_topk[s_topk + q + 1]
        g == TOKEN_DONE && continue
        @inbounds evict_slot = Int32(a.scratch_lru_out[s_hot + hot_size - Int32(1) - m + 1])
        compact_index = Int64(batch_row) * top_k + m
        if evict_slot < 0 || evict_slot >= region_stride
            store_hot_index!(row_out, row_attn, out_off, attn_off, q, Int32(-1), hbs, abs_)
            @inbounds a.swap_host[compact_index + 1] = g
            @inbounds a.swap_device[compact_index + 1] = Int32(-1)
        else
            physical_row = physical_hot_row(a.hot_block_table, request_row, p.hot_table_stride, hbs, evict_slot)
            store_hot_index!(row_out, row_attn, out_off, attn_off, q, physical_row, hbs, abs_)
            @inbounds a.swap_host[compact_index + 1] = g
            @inbounds a.swap_device[compact_index + 1] = physical_row
            @inbounds a.miss_mask[out_off + q + 1] = Int32(1)
            @inbounds a.dgi[dgi_off + evict_slot + 1] = g
        end
        m += Int32(1)
    end
    if tid == 0
        @inbounds a.swap_counts[batch_row + 1] = total_misses
        @inbounds JACC.@atomic :monotonic a.stats[1] += total_hits % UInt64
        @inbounds JACC.@atomic :monotonic a.stats[2] += total_misses % UInt64
    end

    # Phase 4: write back the LRU order (stale evictables, new misses, hits).
    total_evictable = hot_size - total_hits
    remaining = total_evictable - total_misses
    i = tid
    while i < hot_size
        @inbounds if i < remaining
            a.lru_slots[lru_off + i + 1] = a.scratch_lru_out[s_hot + hot_size - Int32(1) - total_misses - i + 1]
        elseif i < remaining + total_misses
            a.lru_slots[lru_off + i + 1] = a.scratch_lru_out[s_hot + hot_size - Int32(1) - (i - remaining) + 1]
        else
            a.lru_slots[lru_off + i + 1] = a.scratch_lru_out[s_hot + i - remaining - total_misses + 1]
        end
        i += Int32(NT)
    end
    return nothing
end

function resolve!(a, p::ResolveParams, num_rows)
    (num_rows == 0 || p.top_k == 0) && return
    JACC.parallel_for(range = Int(num_rows) * NT, f = resolve_kernel, args = (a, p),
        sync = false, threads = NT, shmem_size = NT * sizeof(Int32))
end

# ---------------------------------------------------------------- CPU reference (reference.h)

cache_bytes(rows, block_size, block_stride) = rows <= 0 ? Int64(0) : ((rows + block_size - 1) ÷ block_size) * block_stride

function copy_cache_row_ref!(dst, drow, dbs, dstride, src, srow, sbs, sstride, row_bytes, value_bytes)
    if value_bytes <= 0
        d0 = (drow ÷ dbs) * dstride + (drow % dbs) * row_bytes
        s0 = (srow ÷ sbs) * sstride + (srow % sbs) * row_bytes
        copyto!(dst, d0 + 1, src, s0 + 1, row_bytes)
        return
    end
    scale_bytes = row_bytes - value_bytes
    sp = (srow ÷ sbs) * sstride; so = srow % sbs
    dp = (drow ÷ dbs) * dstride; dof = drow % dbs
    copyto!(dst, dp + dof * value_bytes + 1, src, sp + so * value_bytes + 1, value_bytes)
    copyto!(dst, dp + dbs * value_bytes + dof * scale_bytes + 1, src, sp + sbs * value_bytes + so * scale_bytes + 1, scale_bytes)
end

function zero_cache_row_ref!(c, row, bs, stride, row_bytes, value_bytes)
    if value_bytes <= 0
        o = (row ÷ bs) * stride + (row % bs) * row_bytes
        fill!(view(c, o + 1:o + row_bytes), 0x00)
        return
    end
    scale_bytes = row_bytes - value_bytes
    off = row % bs; page = (row ÷ bs) * stride
    fill!(view(c, page + off * value_bytes + 1:page + off * value_bytes + value_bytes), 0x00)
    o = page + bs * value_bytes + off * scale_bytes
    fill!(view(c, o + 1:o + scale_bytes), 0x00)
end

ref_attention_of(pr, hbs, abs_) = pr < 0 ? Int32(-1) : ((pr ÷ hbs) * Int64(abs_) + pr % hbs) % Int32
ref_phys(table, row, ts, bs, slot) = (Int64(table[row * ts + slot ÷ bs + 1]) * bs + slot % bs) % Int32

function resolve_reference!(hot_block_table, global_indices, request_ids, source_bt, resident_bt,
        hot_indices, attention, miss_mask, resolved, valid_counts, swap_host, swap_device, swap_counts,
        dgi, lru, state_tab, request_state_count, stats, num_rows, top_k, hot_size, host_rows,
        hot_table_stride, hbs, region_stride, abs_, source_bt_stride, source_num_reqs, source_num_blocks,
        source_block_size, resident_bt_stride, resident_num_reqs, resident_num_blocks, resident_block_size,
        resident_null_block, input_row_stride, attention_row_stride, valid_count_stride)
    stats[1] = 0; stats[2] = 0
    want = Dict{Int32,Int}()
    hit_slots = zeros(Int16, hot_size)
    evict_slots = zeros(Int16, hot_size)
    done = zeros(Bool, top_k)
    for row in 0:num_rows - 1
        for col in 0:top_k - 1
            swap_host[row * top_k + col + 1] = -2
            swap_device[row * top_k + col + 1] = -2
        end
        request_row = request_ids[row + 1]
        state_row = (request_row >= 0 && request_row < request_state_count) ? state_tab[request_row + 1] : Int32(-1)
        if state_row < 0
            for i in 0:top_k - 1
                hot_indices[row * top_k + i + 1] = -1
                attention[row * attention_row_stride + i + 1] = -1
                resolved[row * top_k + i + 1] = -1
            end
            valid_counts[row * valid_count_stride + 1] = 0
            swap_counts[row + 1] = 0
            continue
        end
        topk0 = row * input_row_stride; out0 = row * top_k; attn0 = row * attention_row_stride
        dgi0 = state_row * region_stride; lru0 = state_row * hot_size
        phase1 = 0; valid = 0
        for i in 0:top_k - 1
            token_index = global_indices[topk0 + i + 1]
            g = token_index
            resident_row_id = Int32(-1)
            request_id = request_ids[row + 1]
            source_block = token_index >= 0 ? token_index ÷ source_block_size : Int32(-1)
            if request_id >= 0 && request_id < source_num_reqs && source_block >= 0 && source_block < source_num_blocks
                pb = source_bt[request_id * source_bt_stride + source_block + 1]
                g = pb > 0 ? Int32(pb * source_block_size + token_index % source_block_size) : Int32(-1)
            else
                g = Int32(-1)
            end
            resident_block = token_index >= 0 ? token_index ÷ resident_block_size : Int32(-1)
            if request_id >= 0 && request_id < resident_num_reqs && resident_block >= 0 && resident_block < resident_num_blocks
                pb = resident_bt[request_id * resident_bt_stride + resident_block + 1]
                if pb != resident_null_block && pb >= 0
                    resident_row_id = Int32(pb * resident_block_size + token_index % resident_block_size)
                end
            end
            if Int64(g) >= host_rows
                g = Int32(-1)
            end
            resolved[out0 + i + 1] = g
            miss_mask[out0 + i + 1] = 0
            (resident_row_id >= 0 || g >= 0) && (valid += 1)
            if resident_row_id >= 0
                hot_indices[out0 + i + 1] = resident_row_id
                attention[attn0 + i + 1] = ref_attention_of(resident_row_id, hbs, abs_)
                done[i + 1] = true; phase1 += 1
            elseif g < 0
                hot_indices[out0 + i + 1] = -1
                attention[attn0 + i + 1] = -1
                done[i + 1] = true; phase1 += 1
            else
                done[i + 1] = false
            end
        end
        valid_counts[row * valid_count_stride + 1] = valid
        if phase1 == top_k
            swap_counts[row + 1] = 0
            continue
        end
        empty!(want)
        for i in 0:top_k - 1
            if !done[i + 1] && resolved[out0 + i + 1] >= 0
                want[resolved[out0 + i + 1]] = i
            end
        end
        n_hit = 0; n_evict = 0
        for pos in 0:hot_size - 1
            slot = lru[lru0 + pos + 1]
            cached = (slot >= 0 && slot < region_stride) ? dgi[dgi0 + slot + 1] : Int32(-1)
            idx = cached >= 0 ? get(want, cached, -1) : -1
            if idx >= 0
                done[idx + 1] = true
                hit_slots[n_hit + 1] = slot; n_hit += 1
                physical = ref_phys(hot_block_table, request_row, hot_table_stride, hbs, slot)
                hot_indices[out0 + idx + 1] = physical
                attention[attn0 + idx + 1] = ref_attention_of(physical, hbs, abs_)
            else
                evict_slots[n_evict + 1] = slot; n_evict += 1
            end
        end
        total_hits = n_hit
        total_misses = top_k - total_hits - phase1
        total_evictable = hot_size - total_hits
        remaining = total_evictable - total_misses
        if total_misses < 0 || remaining < 0 || n_evict != total_evictable
            @printf(stderr, "reference invariant failed on row %d (hits=%d misses=%d evict=%d phase1=%d)\n",
                    row, total_hits, total_misses, n_evict, phase1)
            return false
        end
        m = 0
        for i in 0:top_k - 1
            done[i + 1] && continue
            evict_slot = evict_slots[m + 1]
            g = resolved[out0 + i + 1]
            if evict_slot < 0 || evict_slot >= region_stride
                hot_indices[out0 + i + 1] = -1
                attention[attn0 + i + 1] = -1
                swap_host[out0 + m + 1] = g
                swap_device[out0 + m + 1] = -1
            else
                physical = ref_phys(hot_block_table, request_row, hot_table_stride, hbs, evict_slot)
                hot_indices[out0 + i + 1] = physical
                attention[attn0 + i + 1] = ref_attention_of(physical, hbs, abs_)
                miss_mask[out0 + i + 1] = 1
                dgi[dgi0 + evict_slot + 1] = g
                swap_host[out0 + m + 1] = g
                swap_device[out0 + m + 1] = physical
            end
            m += 1
        end
        if m != total_misses
            @printf(stderr, "miss count mismatch on row %d: walked %d formula %d\n", row, m, total_misses)
            return false
        end
        swap_counts[row + 1] = total_misses
        stats[1] += UInt64(total_hits)
        stats[2] += UInt64(total_misses)
        for i in 0:hot_size - 1
            if i < remaining
                lru[lru0 + i + 1] = evict_slots[total_misses + i + 1]
            elseif i < remaining + total_misses
                lru[lru0 + i + 1] = evict_slots[i - remaining + 1]
            else
                lru[lru0 + i + 1] = hit_slots[i - remaining - total_misses + 1]
            end
        end
    end
    return true
end

function backup_reference!(src_cache, host_cache, src_indices, dst_slots, num_items, src_rows, host_rows,
                           sbs, sstride, hbs, hstride, row_bytes, value_bytes)
    for i in 1:num_items
        s = src_indices[i]; d = dst_slots[i]
        (s < 0 || s >= src_rows || d < 0 || d >= host_rows) && continue
        copy_cache_row_ref!(host_cache, d, hbs, hstride, src_cache, s, sbs, sstride, row_bytes, value_bytes)
    end
end

function invalidate_reference!(dgi, state_tab, req_id_per_token, written_slots, num_tokens,
                               num_request_ids, num_state_rows, region_stride)
    for token in 1:num_tokens
        req = req_id_per_token[token]
        (req < 0 || req >= num_request_ids) && continue
        state = state_tab[req + 1]
        written = written_slots[token]
        (state < 0 || state >= num_state_rows || written < 0) && continue
        for offset in 0:region_stride - 1
            k = state * region_stride + offset + 1
            Int64(dgi[k]) == written && (dgi[k] = -1)
        end
    end
end

function gather_plan_reference!(host_cache, hot_cache, global_indices, hot_indices, miss_mask, attention,
        batch_state, num_rows, top_k, host_rows, hbs_host, host_stride, hot_rows, row_bytes, value_bytes,
        hot_stride, hbs, abs_)
    for row in 0:num_rows - 1
        is_padding = batch_state[row + 1] < 0
        for col in 0:top_k - 1
            index = row * top_k + col + 1
            dst = hot_indices[index]
            attention[index] = is_padding ? Int32(-1) : ref_attention_of(dst, hbs, abs_)
            (is_padding || miss_mask[index] == 0) && continue
            g = global_indices[index]
            (g < 0 || dst < 0 || dst >= hot_rows) && continue
            if g < host_rows
                copy_cache_row_ref!(hot_cache, Int64(dst), hbs, hot_stride, host_cache, Int64(g), hbs_host, host_stride, row_bytes, value_bytes)
            else
                zero_cache_row_ref!(hot_cache, Int64(dst), hbs, hot_stride, row_bytes, value_bytes)
            end
        end
    end
end

function gather_compact_reference!(host_cache, hot_cache, swap_host, swap_device, swap_counts, num_rows, top_k,
        host_rows, hbs_host, host_stride, hot_rows, row_bytes, value_bytes, hot_stride, hbs)
    for row in 0:num_rows - 1
        mc = clamp(swap_counts[row + 1], 0, top_k)
        for col in 0:mc - 1
            index = row * top_k + col + 1
            g = swap_host[index]; dst = swap_device[index]
            (g < 0 || dst < 0 || dst >= hot_rows) && continue
            if g < host_rows
                copy_cache_row_ref!(hot_cache, Int64(dst), hbs, hot_stride, host_cache, Int64(g), hbs_host, host_stride, row_bytes, value_bytes)
            else
                zero_cache_row_ref!(hot_cache, Int64(dst), hbs, hot_stride, row_bytes, value_bytes)
            end
        end
    end
end

# ---------------------------------------------------------------- host driver

const Invalid, Oob, Unmapped, Overflow, Resident, Hit, Miss = 0, 1, 2, 3, 4, 5, 6

mutable struct ColSpec
    kind::Int
    token::Int32
    block::Int32
    g::Int32
    resident_row::Int32
end

function fill_kinds(top_k, full)
    kinds = fill(Miss, top_k)
    full && return fill!(kinds, Resident)
    cursor = 0
    put(kind, n) = for _ in 1:n
        cursor < top_k || break
        kinds[cursor += 1] = kind
    end
    if top_k >= 16
        put(Invalid, 1); put(Oob, 1); put(Unmapped, 1); put(Overflow, 1)
        put(Resident, max(1, top_k ÷ 8)); put(Hit, max(1, top_k ÷ 4))
    elseif top_k >= 4
        put(Invalid, 1); put(Resident, 1); put(Hit, 1)
    elseif top_k == 3
        put(Resident, 1); put(Hit, 1)
    elseif top_k == 2
        put(Resident, 1)
    end
    return kinds
end

function build_columns(top_k, full, block_size)
    kinds = fill_kinds(top_k, full)
    cols = [ColSpec(kinds[i], -1, -1, -1, -1) for i in 1:top_k]
    next_token = Int32(0)
    for kind in (Resident, Hit, Miss, Unmapped, Overflow)
        any(==(kind), kinds) || continue
        rem_ = next_token % block_size
        rem_ != 0 && (next_token += Int32(block_size - rem_))
        for i in 1:top_k
            kinds[i] == kind || continue
            cols[i].token = next_token
            cols[i].block = next_token ÷ block_size
            next_token += Int32(1)
        end
    end
    return cols
end

function paint_split!(buf, rows, block_size, block_stride, row_bytes, value_bytes, tag::UInt8)
    fill!(buf, tag)
    scale_bytes = row_bytes - value_bytes
    for r in 0:rows - 1
        page = (r ÷ block_size) * block_stride
        off = r % block_size
        value = page + off * value_bytes
        scale = page + block_size * value_bytes + off * scale_bytes
        buf[value + 1] = tag ⊻ UInt8(r & 255)
        buf[value + value_bytes] = UInt8((r * 3) & 255)
        buf[scale + 1] = tag ⊻ UInt8((r * 5) & 255)
        buf[scale + scale_bytes] = UInt8((r * 7) & 255)
    end
end

to_dev_bytes(v::Vector{UInt8}) = JACC.array(collect(reinterpret(U16, v)))
from_dev_bytes(d) = collect(reinterpret(UInt8, Array(d)))

function equal_n(got, ref, name)
    for i in eachindex(ref)
        if got[i] != ref[i]
            @printf(stderr, "mismatch %s at %d: gpu %d ref %d\n", name, i - 1, Int64(got[i]), Int64(ref[i]))
            return false
        end
    end
    return true
end

function equal_bytes(got, ref, name)
    got == ref && return true
    i = findfirst(k -> got[k] != ref[k], eachindex(ref))
    @printf(stderr, "mismatch %s at byte %d: gpu %d ref %d\n", name, i - 1, got[i], ref[i])
    return false
end

function run(num_rows::Int, top_k::Int, repeat::Int)
    if num_rows <= 0 || top_k <= 0 || top_k > 32767 || repeat <= 0
        println(stderr, "num_rows and repeat must be positive and top_k in [1, 32767]")
        return 1
    end
    block_size = Int32(16)
    row_bytes = Int64(512)
    value_bytes = Int64(384)
    hot_size = Int32(top_k)
    region_stride = Int64(hot_size)
    attention_block_stride = Int64(64)
    input_row_stride = Int64(top_k)
    attention_row_stride = Int64(top_k)
    valid_count_stride = Int64(1)
    resident_null_block = Int32(0)
    block_stride = Int64(block_size) * row_bytes
    L = Layout(row_bytes, value_bytes)
    @assert block_stride % UNIT == 0 && L.value_bytes % UNIT == 0 && (row_bytes - L.value_bytes) % UNIT == 0

    any_pad = num_rows >= 2
    n_active = any_pad ? num_rows - 1 : num_rows
    any_full = n_active >= 2
    rows_per_request = (Int64(hot_size) + block_size - 1) ÷ block_size * block_size
    max_attention = (Int64(n_active) * rows_per_request - 1) ÷ block_size * attention_block_stride + block_size - 1
    if max_attention > typemax(Int32)
        println(stderr, "hot cache is too large for the int32 attention ids")
        return 1
    end
    request_of_batch = fill(Int32(-1), num_rows)
    batch_is_full = falses(num_rows)
    req_is_full = falses(n_active)
    active_i = 0
    for b in 0:num_rows - 1
        any_pad && b == num_rows - 1 && continue
        req = n_active - 1 - active_i
        request_of_batch[b + 1] = req
        if any_full && active_i == 0
            batch_is_full[b + 1] = true
            req_is_full[req + 1] = true
        end
        active_i += 1
    end

    cols = Vector{Vector{ColSpec}}(undef, n_active)
    source_num_blocks = Int32(1)
    for req in 0:n_active - 1
        cols[req + 1] = build_columns(top_k, req_is_full[req + 1], block_size)
        for col in cols[req + 1]
            col.block + 1 > source_num_blocks && (source_num_blocks = col.block + Int32(1))
        end
    end
    oob_token = Int64(source_num_blocks) * block_size
    if oob_token > typemax(Int32)
        println(stderr, "source token id does not fit in int32")
        return 1
    end
    for req in 1:n_active, col in cols[req]
        col.kind == Oob && (col.token = Int32(oob_token))
    end

    source_bt_stride = Int64(source_num_blocks)
    resident_bt_stride = Int64(source_num_blocks)
    h_source = zeros(Int32, n_active * source_num_blocks)
    h_resident = copy(h_source)
    source_set = falses(length(h_source))
    resident_set = falses(length(h_source))
    next_src = Int32(1); next_res = Int32(1)
    for req in 0:n_active - 1, col in cols[req + 1]
        col.block < 0 && continue
        idx = req * source_num_blocks + col.block + 1
        if (col.kind == Hit || col.kind == Miss) && !source_set[idx]
            h_source[idx] = next_src; next_src += Int32(1); source_set[idx] = true
        end
        if col.kind == Resident && !resident_set[idx]
            h_resident[idx] = next_res; next_res += Int32(1); resident_set[idx] = true
        end
    end
    host_rows = Int64(next_src) * block_size
    if host_rows > typemax(Int32) || host_rows * block_size > typemax(Int32)
        println(stderr, "host pool is too large for the int32 slot ids")
        return 1
    end
    for req in 0:n_active - 1, col in cols[req + 1]
        (col.kind != Overflow || col.block < 0) && continue
        h_source[req * source_num_blocks + col.block + 1] = Int32(host_rows)
    end
    for req in 0:n_active - 1, col in cols[req + 1]
        (col.block < 0 || col.token < 0) && continue
        idx = req * source_num_blocks + col.block + 1
        if col.kind == Hit || col.kind == Miss
            col.g = h_source[idx] * block_size + col.token % block_size
        elseif col.kind == Resident
            col.resident_row = h_resident[idx] * block_size + col.token % block_size
            col.g = -1
        end
    end

    blocks_per_row = (hot_size + block_size - 1) ÷ block_size
    hot_table_stride = Int64(blocks_per_row)
    hot_rows = Int64(n_active) * blocks_per_row * block_size
    index_n = num_rows * top_k
    state_n = n_active * Int(hot_size)
    h_state = zeros(Int32, n_active + 2)
    for req in 0:n_active - 1
        h_state[req + 1] = (req + 1) % n_active
    end
    h_state[n_active + 1] = -1
    h_state[n_active + 2] = n_active
    request_state_count = Int32(n_active)
    num_request_ids = Int64(n_active) + 2
    num_state_rows = Int64(n_active)

    h_block_table = zeros(Int32, n_active * blocks_per_row)
    for req in 0:n_active - 1, c in 0:blocks_per_row - 1
        h_block_table[req * blocks_per_row + c + 1] = req * blocks_per_row + c
    end

    h_global = fill(Int32(-1), index_n)
    h_dgi = fill(Int32(-1), state_n)
    h_lru = zeros(Int16, state_n)
    h_batch_state = zeros(Int32, num_rows)
    any_resident = any_overflow = any_corrupt = any_request_map = false
    n_writes = 0
    for b in 0:num_rows - 1
        if request_of_batch[b + 1] < 0
            h_batch_state[b + 1] = -1
            continue
        end
        req = request_of_batch[b + 1]
        req != b && (any_request_map = true)
        state = h_state[req + 1]
        full = batch_is_full[b + 1]
        n_hit = n_miss = n_phase1 = 0
        for col in cols[req + 1]
            if col.kind == Hit
                n_hit += 1
            elseif col.kind == Miss
                n_miss += 1
            else
                n_phase1 += 1
            end
            col.kind == Resident && (any_resident = true)
            col.kind == Overflow && (any_overflow = true)
        end
        corrupt = !full && n_phase1 > 0
        corrupt && (any_corrupt = true)
        real_slots = corrupt ? hot_size - 1 : hot_size
        if n_hit + n_miss > real_slots
            println(stderr, "not enough hot slots for hits and misses")
            return 1
        end
        for s in 0:hot_size - 1
            h_lru[state * hot_size + s + 1] = !corrupt ? Int16(s) : (s == 0 ? Int16(-1) : Int16(s - 1))
        end
        hit_i = miss_i = 0
        for i in 0:top_k - 1
            col = cols[req + 1][i + 1]
            h_global[b * top_k + i + 1] = col.token
            if col.kind == Hit
                h_dgi[state * hot_size + n_miss + hit_i + 1] = col.g; hit_i += 1
            elseif col.kind == Miss
                h_dgi[state * hot_size + miss_i + 1] = col.g; miss_i += 1; n_writes += 1
            end
        end
    end

    h_src_index = zeros(Int64, n_writes + 3)
    h_backup_dst = zeros(Int64, n_writes + 3)
    h_req = zeros(Int32, n_writes + 4)
    h_written = zeros(Int64, n_writes + 4)
    write_i = 0
    for b in 0:num_rows - 1
        req = request_of_batch[b + 1]
        req < 0 && continue
        for col in cols[req + 1]
            col.kind != Miss && continue
            h_src_index[write_i + 1] = write_i
            h_backup_dst[write_i + 1] = col.g
            h_req[write_i + 1] = req
            h_written[write_i + 1] = col.g
            write_i += 1
        end
    end
    src_rows = max(write_i, 1)
    num_backup = write_i + 3
    num_invalidate = write_i + 4
    h_src_index[write_i + 1] = -1;       h_backup_dst[write_i + 1] = 0
    h_src_index[write_i + 2] = 0;        h_backup_dst[write_i + 2] = host_rows
    h_src_index[write_i + 3] = src_rows; h_backup_dst[write_i + 3] = 0
    h_req[write_i + 1] = -1;            h_written[write_i + 1] = 1
    h_req[write_i + 2] = n_active;      h_written[write_i + 2] = 1
    h_req[write_i + 3] = n_active + 1;  h_written[write_i + 3] = 1
    h_req[write_i + 4] = n_active + 2;  h_written[write_i + 4] = 1

    host_bytes = cache_bytes(host_rows, block_size, block_stride)
    hot_bytes = cache_bytes(hot_rows, block_size, block_stride)
    src_bytes = cache_bytes(src_rows, block_size, block_stride)
    # The CUDA host pools are mapped pinned host memory the kernels access over
    # PCIe; JACC has none, so they are device arrays here.
    h_pinned = Vector{UInt8}(undef, host_bytes)
    h_pinned_b = Vector{UInt8}(undef, host_bytes)
    paint_split!(h_pinned, host_rows, block_size, block_stride, row_bytes, value_bytes, 0x11)
    paint_split!(h_pinned_b, host_rows, block_size, block_stride, row_bytes, value_bytes, 0x22)
    h_src = Vector{UInt8}(undef, src_bytes)
    h_hot = Vector{UInt8}(undef, hot_bytes)
    h_hot_b = Vector{UInt8}(undef, hot_bytes)
    paint_split!(h_src, src_rows, block_size, block_stride, row_bytes, value_bytes, 0x33)
    paint_split!(h_hot, hot_rows, block_size, block_stride, row_bytes, value_bytes, 0xA5)
    paint_split!(h_hot_b, hot_rows, block_size, block_stride, row_bytes, value_bytes, 0x3C)

    @printf("hisparse rows=%d top_k=%d active=%d writes=%d host_rows=%d hot_rows=%d row_bytes=%d value_bytes=%d repeat=%d\n",
            num_rows, top_k, n_active, write_i, host_rows, hot_rows, row_bytes, value_bytes, repeat)
    flush(stdout)

    ref_dgi = copy(h_dgi)
    ref_lru = copy(h_lru)
    ref_host = copy(h_pinned)
    backup_reference!(h_src, ref_host, h_src_index, h_backup_dst, num_backup, src_rows, host_rows,
                      block_size, block_stride, block_size, block_stride, row_bytes, value_bytes)
    if write_i > 0 && ref_host == h_pinned
        println(stderr, "backup reference did not change the host pool")
        return 1
    end
    invalidate_reference!(ref_dgi, h_state, h_req, h_written, num_invalidate, num_request_ids, num_state_rows, region_stride)
    ref_dgi_invalidated = copy(ref_dgi)

    ref_hot_idx = fill(Int32(-2), index_n)
    ref_attn = fill(Int32(-2), index_n)
    ref_miss = zeros(Int32, index_n)
    ref_resolved = fill(Int32(-2), index_n)
    ref_valid = fill(Int32(-1), num_rows)
    ref_swap_host = fill(Int32(-2), index_n)
    ref_swap_device = fill(Int32(-2), index_n)
    ref_swap_counts = fill(Int32(-1), num_rows)
    ref_stats = zeros(UInt64, 2)
    resolve_reference!(h_block_table, h_global, request_of_batch, h_source, h_resident, ref_hot_idx, ref_attn,
        ref_miss, ref_resolved, ref_valid, ref_swap_host, ref_swap_device, ref_swap_counts, ref_dgi, ref_lru,
        h_state, request_state_count, ref_stats, num_rows, top_k, hot_size, host_rows, hot_table_stride,
        block_size, region_stride, attention_block_stride, source_bt_stride, n_active, source_num_blocks,
        block_size, resident_bt_stride, n_active, source_num_blocks, block_size, resident_null_block,
        input_row_stride, attention_row_stride, valid_count_stride) || return 1
    if ref_stats[2] == 0
        println(stderr, "setup produced no misses")
        return 1
    end
    if top_k >= 3 && ref_stats[1] == 0
        println(stderr, "setup produced no LRU hits")
        return 1
    end
    any_tripwire = false
    for b in 0:num_rows - 1
        any(m -> ref_swap_device[b * top_k + m + 1] < 0, 0:ref_swap_counts[b + 1] - 1) && (any_tripwire = true; break)
    end
    if any_corrupt && !any_tripwire
        println(stderr, "corrupt LRU slot was never handed to a miss")
        return 1
    end
    ref_attn_resolve = copy(ref_attn)

    ref_hot = copy(h_hot)
    gather_compact_reference!(ref_host, ref_hot, ref_swap_host, ref_swap_device, ref_swap_counts, num_rows, top_k,
        host_rows, block_size, block_stride, hot_rows, row_bytes, value_bytes, block_stride, block_size)
    ref_hot_b = copy(h_hot_b)
    gather_plan_reference!(h_pinned_b, ref_hot_b, ref_resolved, ref_hot_idx, ref_miss, ref_attn, h_batch_state,
        num_rows, top_k, host_rows, block_size, block_stride, hot_rows, row_bytes, value_bytes, block_stride,
        block_size, attention_block_stride)

    d_pinned = to_dev_bytes(h_pinned)
    d_pinned_b = to_dev_bytes(h_pinned_b)
    d_src = to_dev_bytes(h_src)
    d_hot = to_dev_bytes(h_hot)
    d_hot_b = to_dev_bytes(h_hot_b)
    d_dgi = JACC.array(h_dgi); d_dgi_init = JACC.array(h_dgi)
    d_lru = JACC.array(h_lru); d_lru_init = JACC.array(h_lru)
    d_state = JACC.array(h_state)
    d_req = JACC.array(h_req)
    d_batch_state = JACC.array(h_batch_state)
    d_src_index = JACC.array(h_src_index)
    d_backup_dst = JACC.array(h_backup_dst)
    d_written = JACC.array(h_written)
    out_init = fill(Int32(-2), index_n)
    a = (hot_block_table = JACC.array(h_block_table), global_indices = JACC.array(h_global),
         request_ids = JACC.array(request_of_batch), source_block_table = JACC.array(h_source),
         resident_block_table = JACC.array(h_resident), resolved = JACC.array(out_init),
         valid_counts = JACC.array(zeros(Int32, num_rows)), swap_host = JACC.array(out_init),
         swap_device = JACC.array(out_init), swap_counts = JACC.array(zeros(Int32, num_rows)),
         hot_indices = JACC.array(out_init), attention_indices = JACC.array(out_init),
         miss_mask = JACC.zeros(Int32, index_n), dgi = d_dgi, lru_slots = d_lru,
         stats = JACC.zeros(UInt64, 2), request_state_indices = d_state,
         scratch_topk = JACC.array(Int32, index_n), scratch_hash_keys = JACC.array(Int32, 2 * index_n),
         scratch_hash_vals = JACC.array(Int16, 2 * index_n), scratch_lru_out = JACC.array(Int16, num_rows * Int(hot_size)),
         scratch_found = JACC.array(Int16, num_rows * Int(hot_size)))
    p = ResolveParams(request_state_count, host_rows, hot_table_stride, block_size, Int32(top_k), hot_size,
        region_stride, attention_block_stride, source_bt_stride, Int32(n_active), source_num_blocks, block_size,
        resident_bt_stride, Int32(n_active), source_num_blocks, block_size, resident_null_block,
        input_row_stride, attention_row_stride, valid_count_stride)

    do_backup() = backup!(d_src, d_src_index, d_pinned, d_backup_dst, L, block_stride, block_size,
                          block_stride, block_size, num_backup, src_rows, host_rows)
    do_invalidate() = invalidate!(d_dgi, d_state, d_req, d_written, num_invalidate, num_request_ids,
                                  num_state_rows, region_stride)
    do_resolve() = resolve!(a, p, num_rows)
    do_compact() = gather_compact!(d_pinned, d_hot, a.swap_host, a.swap_device, a.swap_counts, host_rows,
                                   block_size, block_stride, hot_rows, L, block_stride, block_size, num_rows, top_k)
    do_plan() = gather_plan!(d_pinned_b, d_hot_b, a.resolved, a.hot_indices, a.miss_mask, a.attention_indices,
                             d_batch_state, host_rows, block_size, block_stride, hot_rows, L, block_stride,
                             block_size, num_rows, top_k, attention_block_stride)

    do_backup()
    if !equal_bytes(from_dev_bytes(d_pinned), ref_host, "backup host cache")
        return 1
    end
    do_invalidate()
    if !equal_n(Array(d_dgi), ref_dgi_invalidated, "invalidate device_global_indices")
        return 1
    end
    do_resolve()
    if !equal_n(Array(a.hot_indices), ref_hot_idx, "hot_indices") ||
       !equal_n(Array(a.attention_indices), ref_attn_resolve, "attention_indices") ||
       !equal_n(Array(a.miss_mask), ref_miss, "miss_mask") ||
       !equal_n(Array(a.resolved), ref_resolved, "resolved") ||
       !equal_n(Array(a.valid_counts), ref_valid, "valid_counts") ||
       !equal_n(Array(a.swap_host), ref_swap_host, "swap_host") ||
       !equal_n(Array(a.swap_device), ref_swap_device, "swap_device") ||
       !equal_n(Array(a.swap_counts), ref_swap_counts, "swap_counts") ||
       !equal_n(Array(d_dgi), ref_dgi, "device_global_indices") ||
       !equal_n(Array(d_lru), ref_lru, "lru_slots") ||
       !equal_n(Array(a.stats), ref_stats, "stats")
        return 1
    end
    do_compact()
    if !equal_bytes(from_dev_bytes(d_hot), ref_hot, "gather_compact hot cache")
        return 1
    end
    do_plan()
    if !equal_bytes(from_dev_bytes(d_hot_b), ref_hot_b, "gather_plan hot cache") ||
       !equal_n(Array(a.attention_indices), ref_attn, "gather_plan attention_indices")
        return 1
    end

    # check_gather_zero_fill: the gather zero-fill branch resolve never feeds.
    g = Int32(host_rows); dst = Int32(0)
    gather_compact_reference!(ref_host, ref_hot, Int32[g], Int32[dst], Int32[1], 1, 1, host_rows, block_size,
        block_stride, hot_rows, row_bytes, value_bytes, block_stride, block_size)
    fill!(a.swap_host, Int32(-1)); fill!(a.swap_device, Int32(-1)); fill!(a.swap_counts, Int32(0))
    copyto!(a.swap_host, 1, Int32[g], 1, 1)
    copyto!(a.swap_device, 1, Int32[dst], 1, 1)
    copyto!(a.swap_counts, 1, Int32[1], 1, 1)
    do_compact()
    if !equal_bytes(from_dev_bytes(d_hot), ref_hot, "gather_compact zero-fill")
        return 1
    end
    attn1 = Int32[-2]
    gather_plan_reference!(h_pinned_b, ref_hot_b, Int32[g], Int32[dst], Int32[1], attn1, Int32[0], 1, 1,
        host_rows, block_size, block_stride, hot_rows, row_bytes, value_bytes, block_stride, block_size,
        attention_block_stride)
    fill!(a.miss_mask, Int32(0))
    copyto!(a.resolved, 1, Int32[g], 1, 1)
    copyto!(a.hot_indices, 1, Int32[dst], 1, 1)
    copyto!(a.miss_mask, 1, Int32[1], 1, 1)
    do_plan()
    got_hot_b = from_dev_bytes(d_hot_b)
    got_attn = Array(a.attention_indices)[1]
    if got_attn != attn1[1]
        @printf(stderr, "mismatch gather_plan zero-fill attention: gpu %d ref %d\n", got_attn, attn1[1])
        return 1
    end
    equal_bytes(got_hot_b, ref_hot_b, "gather_plan zero-fill") || return 1
    ref_host = ref_hot = ref_hot_b = got_hot_b = nothing

    step() = (do_backup(); do_invalidate(); do_resolve(); do_compact(); do_plan())
    elapsed_ns(step)  # compile the timed closure (the state is reset before each timed step)
    total_ns = 0
    for _ in 1:repeat
        copyto!(d_dgi, d_dgi_init)
        copyto!(d_lru, d_lru_init)
        fill!(a.stats, UInt64(0))
        total_ns += Int(elapsed_ns(step))
    end
    if !equal_n(Array(d_dgi), ref_dgi, "timed device_global_indices") ||
       !equal_n(Array(d_lru), ref_lru, "timed lru_slots") ||
       !equal_n(Array(a.stats), ref_stats, "timed stats")
        return 1
    end

    println("checked backup, invalidate, resolve, gather_compact, gather_plan")
    print("paths:")
    print(" request-ids")
    n_active >= 2 && print(" state-map")
    print(" source-blocks")
    any_request_map && print(" request-map")
    any_resident && print(" resident-rows")
    any_pad && print(" padding")
    any_full && print(" fully-resident")
    any_overflow && print(" host-overflow")
    print(" zero-fill")
    any_corrupt && print(" corrupt-lru")
    println(" split-kv")
    @printf("Average execution time of kernels: %f (ms)\n", total_ns * 1e-6 / repeat)
    return 0
end

function main(args)
    vals = length(args) == 3 ? tryparse.(Int32, args) : nothing
    if vals === nothing || any(isnothing, vals)
        println("Usage: main.jl <num_rows> <top_k> <repeat>")
        exit(1)
    end
    status = run(Int(vals[1]), Int(vals[2]), Int(vals[3]))
    println(status == 0 ? "PASS" : "FAIL")
    exit(status)
end

main(ARGS)
