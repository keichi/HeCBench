# Shared helpers: literal utilities (common.h), launches, thrust replacements,
# and the open-addressing device hash table (hash_table.h).

const NS_PER_SEC = 1e9
const PROGRAM_T0 = time_ns()
hrClock() = Float64(time_ns() - PROGRAM_T0)

const THREAD_PER_BLOCK = 128

# ---- literal helpers (dUtils) ----
@inline AigNodeID(lit::Int32) = lit >> Int32(1)
@inline AigNodeIsComplement(lit::Int32) = lit & Int32(1)
@inline AigIsNode(id::Int32, nPIs::Int32) = id > nPIs
@inline AigIsPIConst(id::Int32, nPIs::Int32) = id <= nPIs
@inline AigNodeLitCond(id::Int32, c) = reinterpret(Int32, (reinterpret(UInt32, id) << 1) | UInt32(c != 0))
@inline AigNodeNotCond(lit::Int32, c) = lit ⊻ Int32(c != 0)
@inline AigNodeNot(lit::Int32) = lit ⊻ Int32(1)
@inline TruthWordNum(nVars) = nVars <= 5 ? Int32(1) : Int32(1) << (Int32(nVars) - Int32(5))
const AigConst1 = Int32(0)
const AigConst0 = Int32(1)
invertConstTrueFalse(lit) = lit < 2 ? 1 - lit : lit

# ---- launches ----
# shortcut: every launch passes the original's 128-thread block when long per-item loops
# are involved (threads = 128); elementwise launches use JACC's default.
@inline function launch(n, f, args...; threads = 0)
    n <= 0 && return nothing
    if threads > 0
        JACC.parallel_for(range = Int(n), f = f, args = args, sync = false, shmem_size = 0, threads = threads)
    else
        JACC.parallel_for(range = Int(n), f = f, args = args, sync = false, shmem_size = 0)
    end
    return nothing
end

function getone(a, i)
    h = Vector{eltype(a)}(undef, 1)
    copyto!(h, 1, a, i, 1)
    return h[1]
end
function setone!(a, i, v)
    h = [convert(eltype(a), v)]
    copyto!(a, i, h, 1, 1)
    return nothing
end
tohost(a, n = length(a)) = (h = Vector{eltype(a)}(undef, n); n > 0 && copyto!(h, 1, a, 1, n); h)
function todev(h::Vector{T}, cap = length(h)) where {T}
    d = JACC.array(T, max(cap, 1))
    length(h) > 0 && copyto!(d, 1, h, 1, length(h))
    return d
end
devfill(T, n, v) = (d = JACC.array(T, max(n, 1)); fill!(d, T(v)); d)

# thrust::sequence
@inline function k_sequence(i, a, start, step)
    @inbounds a[i] = start + (i - 1) * step
    nothing
end
sequence!(a, n, start = 0, step = 1) = launch(n, k_sequence, a, eltype(a)(start), eltype(a)(step))

# ---- stream compaction (thrust::copy_if / remove_if) ----
@inline function k_flag(i, flags, stencil, pred)
    @inbounds flags[i] = pred(stencil[i]) ? Int32(1) : Int32(0)
    nothing
end
@inline function k_scatter(i, dst, src, scanned, stencil, pred)
    @inbounds if pred(stencil[i])
        dst[scanned[i]] = src[i]
    end
    nothing
end
const SCAN_BUF = Ref{Any}(nothing)
function scanbuf(n)
    b = SCAN_BUF[]
    if b === nothing || length(b) < n
        b = JACC.array(Int32, max(n, 1024))
        SCAN_BUF[] = b
    end
    return b
end
# dst[1:k] = src[i] for i in 1:n with pred(stencil[i]) (stable); dst must not alias src.
function copy_if!(dst, src, stencil, n, pred)
    n <= 0 && return 0
    f = scanbuf(n)
    launch(n, k_flag, f, stencil, pred)
    fv = view(f, 1:n)
    accumulate!(+, fv, fv)
    k = Int(getone(f, n))
    k > 0 && launch(n, k_scatter, dst, src, f, stencil, pred)
    return k
end
# stable partition of src[1:n] by pred(stencil): matches -> dst_t (copy_if), the rest -> dst_f
# (remove_if); one scan and one host sync instead of two.
@inline function k_partition(i, dt, df, src, scanned, stencil, pred)
    @inbounds if pred(stencil[i])
        dt[scanned[i]] = src[i]
    else
        df[i - scanned[i]] = src[i]
    end
    nothing
end
function partition!(dt, df, src, stencil, n, pred)
    n <= 0 && return 0
    f = scanbuf(n)
    launch(n, k_flag, f, stencil, pred)
    fv = view(f, 1:n)
    accumulate!(+, fv, fv)
    launch(n, k_partition, dt, df, src, f, stencil, pred)
    return Int(getone(f, n))
end
struct NotPred{F}
    f::F
end
@inline (p::NotPred)(x) = !p.f(x)
# in-place thrust::remove_if(first, last, stencil, pred): keeps elements with !pred
function remove_if!(a, stencil, n, pred, tmp)
    n <= 0 && return 0
    copyto!(tmp, 1, a, 1, n)
    return copy_if!(a, tmp, stencil, n, NotPred(pred))
end

# ---- device hash table (open addressing, linear probing) ----
const EMPTY32 = typemax(UInt32)
const EMPTY64 = typemax(UInt64)
@inline htempty(::Type{UInt32}) = EMPTY32
@inline htempty(::Type{UInt64}) = EMPTY64

@inline function hashkey(x::UInt64)
    x ⊻= x >> 33
    x *= 0xff51afd7ed558ccd
    x ⊻= x >> 33
    x *= 0xc4ceb9fe1a85ec53
    x ⊻= x >> 33
    return x
end
@inline function hashkey(x::UInt32)
    x ⊻= x >> 16
    x *= 0x85ebca6b
    x ⊻= x >> 13
    x *= 0xc2b2ae35
    x ⊻= x >> 16
    return x
end

struct CompareSwap{T}
    cmp::T
end
@inline (c::CompareSwap{T})(old::T, new::T) where {T} = old == c.cmp ? new : old
@inline function atomic_cas!(a, i, cmp::T, new::T) where {T}
    cur = JACC.@atomic :monotonic a[i]
    (cur != cmp) && return cur
    return (JACC.@atomic :monotonic a[i] CompareSwap{T}(cmp) new).first
end
@inline atomic_add_old!(a, i, v) = (JACC.@atomic :monotonic a[i] += v) - v

struct HashTable{K}
    keys::Any
    values::Any
    capacity::Int32
end
function HashTable(::Type{K}, capacity::Integer) where {K}
    keys = devfill(K, capacity, htempty(K))
    vals = devfill(UInt32, capacity, EMPTY32)
    return HashTable{K}(keys, vals, Int32(capacity))
end

@inline htloc(key::UInt64, cap::Int32) = (hashkey(key) % UInt64(cap)) % Int32
@inline htloc(key::UInt32, cap::Int32) = (hashkey(key) % reinterpret(UInt32, cap)) % Int32

@inline function ht_retrieve(keys, vals, key::K, cap::Int32) where {K}
    loc = htloc(key, cap)
    while true
        @inbounds k = keys[loc + 1]
        if k == key
            return @inbounds vals[loc + 1]
        elseif k == htempty(K)
            return EMPTY32
        end
        loc += Int32(1)
        loc = loc == cap ? Int32(0) : loc
    end
end

# insert_single_no_update. When several items insert the same key in one launch,
# CUDA keeps whichever value the winning atomicCAS wrote; here the smallest value
# wins (atomic min), a deterministic choice among CUDA's possible outcomes. Keys
# inserted by earlier launches always hold smaller (earlier) values.
@inline function ht_insert_min!(keys, vals, key::K, val::UInt32, cap::Int32) where {K}
    loc = htloc(key, cap)
    while true
        prev = atomic_cas!(keys, loc + 1, htempty(K), key)
        if prev == htempty(K) || prev == key
            JACC.@atomic :monotonic vals[loc + 1] min val
            return nothing
        end
        loc += Int32(1)
        loc = loc == cap ? Int32(0) : loc
    end
end

@inline function k_ht_insert_masked(i, hk, hv, keys, vals, mask, cap)
    @inbounds if mask[i] == 1
        ht_insert_min!(hk, hv, keys[i], vals[i], cap)
    end
    nothing
end
@inline function k_ht_insert(i, hk, hv, keys, vals, cap)
    @inbounds ht_insert_min!(hk, hv, keys[i], vals[i], cap)
    nothing
end
@inline function k_ht_retrieve_masked(i, hk, hv, keys, vals, mask, cap)
    @inbounds if mask[i] == 1
        vals[i] = ht_retrieve(hk, hv, keys[i], cap)
    end
    nothing
end
insert_batch_masked!(ht::HashTable, keys, vals, mask, n) = launch(n, k_ht_insert_masked, ht.keys, ht.values, keys, vals, mask, ht.capacity)
insert_batch!(ht::HashTable, keys, vals, n) = launch(n, k_ht_insert, ht.keys, ht.values, keys, vals, ht.capacity)
retrieve_batch_masked!(ht::HashTable, keys, vals, mask, n) = launch(n, k_ht_retrieve_masked, ht.keys, ht.values, keys, vals, mask, ht.capacity)

isnotempty64(k::UInt64) = k != EMPTY64
isnotempty32(k::UInt32) = k != EMPTY32
# retrieve_all(sorted = 1): entries sorted by value
function retrieve_all!(ht::HashTable{K}, okeys, ovals, buffer_len) where {K}
    cap = Int(ht.capacity)
    pred = K === UInt64 ? isnotempty64 : isnotempty32
    nk = copy_if!(okeys, ht.keys, ht.keys, cap, pred)
    if nk > buffer_len
        println("[HashTable::retrieve_all] Error: provided buffer len is smaller than number of entries!")
        return 0
    end
    copy_if!(ovals, ht.values, ht.keys, cap, pred)
    if nk > 1
        vv = view(ovals, 1:nk)
        p = sortperm(vv)
        tv = vv[p]
        tk = view(okeys, 1:nk)[p]
        copyto!(ovals, 1, tv, 1, nk)
        copyto!(okeys, 1, tk, 1, nk)
    end
    return nk
end
freeht!(ht::HashTable) = (finalize(ht.keys); finalize(ht.values); nothing)

@inline function formAndNodeKey(lit1::Int32, lit2::Int32)
    return (UInt64(reinterpret(UInt32, lit1)) << 32) | UInt64(reinterpret(UInt32, lit2))
end
@inline unbindAndNodeKeys(key::UInt64) = (UInt32(key >> 32), UInt32(key & 0xffffffff))

@inline function checkTrivialAndCases(lit1::Int32, lit2::Int32)
    lit1 == lit2 && return reinterpret(UInt32, lit1)
    lit1 == AigNodeNot(lit2) && return UInt32(AigConst0)
    lit1 == AigConst1 && return reinterpret(UInt32, lit2)
    lit2 == AigConst1 && return reinterpret(UInt32, lit1)
    (lit1 == AigConst0 || lit2 == AigConst0) && return UInt32(AigConst0)
    return EMPTY32
end

# Aig::retrieveHashTableCheckTrivial
@inline function retrieveHashTableCheckTrivial(lit0::Int32, lit1::Int32, hk, hv, cap::Int32)
    res = checkTrivialAndCases(lit0, lit1)
    res != EMPTY32 && return res
    return ht_retrieve(hk, hv, formAndNodeKey(lit0, lit1), cap)
end

@inline function k_buildHashTable(idx, f0, f1, hk, hv, cap, nPIs)
    id = Int32(idx) + nPIs
    @inbounds lit0 = f0[id + 1]
    @inbounds lit1 = f1[id + 1]
    if lit0 > lit1
        lit0, lit1 = lit1, lit0
    end
    ht_insert_min!(hk, hv, formAndNodeKey(lit0, lit1), reinterpret(UInt32, id), cap)
    nothing
end
