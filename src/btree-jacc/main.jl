# btree: GPU B-Tree (B-link tree, Awad et al.) bulk insertion and search, one warp per batch of
# 32 keys, lanes holding the 32 words of a node. Ported from btree-cuda (no -omp).
# Usage: main.jl [numKeys] [numQueries]
# insert_keys: each CUDA warp is a JACC workgroup of 32 work items. Warp shuffles and ballots go
# through shared memory: a ring of four 64-word slots (32 shuffle words + a ballot word filled
# with shared atomic OR), one sync_workgroup per primitive; each lane counts its primitives in a
# register to pick the slot, and lane 0 clears the ballot word two primitives ahead.
# search_b_tree: one work item per query (see there).
# release_lock syncs the workgroup first, as lanes are not in lockstep; __threadfence becomes
# acquire/release ordering on the lock atomics.
import JACC
JACC.@init_backend
using Printf
using Random
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const KEY_PIVOT_MASK = 0xAAAAAAA8
const PIVOT_KEY_MASK = 0x55555554
const MASK31 = 0x7FFFFFFF
const HIGH = 0x80000000
const SEARCH_NOT_FOUND = UInt32(0)
const NODE_SIZE = 32
const MAX_NODES = 1 << 25
const MAX_SIZE = MAX_NODES * NODE_SIZE  # 4 GB of UInt32

const SHWORDS = 4 * 64  # four slots of 64 words: 32 shuffle words, the ballot word at 32

struct Warp{S,P,C}
    sh::S
    pool::P
    count::C
    lane::Int32
    n::Base.RefValue{UInt32}
end

@inline ffs(x::UInt32) = x == 0 ? Int32(0) : Int32(trailing_zeros(x) + 1)

# Slot of the next primitive; lane 0 clears the ballot word of the slot used two primitives on.
@inline function nextslot(w::Warp)
    c = w.n[]
    w.n[] = (c + UInt32(1)) & UInt32(3)
    return Int32(c) << 6
end

@inline function clear_ahead(w::Warp, base::Int32)
    if w.lane == 0
        @inbounds w.sh[((base + Int32(128)) & Int32(255)) + 33] = UInt32(0)  # slot n+2 mod 4
    end
end

@inline function shfl(w::Warp, v::UInt32, src)
    base = nextslot(w)
    @inbounds w.sh[base + w.lane + 1] = v
    JACC.sync_workgroup()
    @inbounds r = w.sh[base + Int32(src) + 1]
    clear_ahead(w, base)
    return r
end
@inline shfl(w::Warp, v::Bool, src) = shfl(w, UInt32(v), src) != 0
@inline function shfl_down(w::Warp, v::UInt32, d)
    s = w.lane + Int32(d)
    return shfl(w, v, s < 32 ? s : w.lane)
end
@inline function shfl_up(w::Warp, v::UInt32, d)
    s = w.lane - Int32(d)
    return shfl(w, v, s >= 0 ? s : w.lane)
end

@inline function ballot(w::Warp, p::Bool)
    base = nextslot(w)
    if p
        @inbounds JACC.@atomic :monotonic w.sh[base + 33] |= UInt32(1) << w.lane
    end
    JACC.sync_workgroup()
    @inbounds r = w.sh[base + 33]
    clear_ahead(w, base)
    return r
end

# Node word index (address * 32 wraps in 32 bits as in CUDA, dropping flag bits).
@inline node(a::UInt32) = Int((a * UInt32(32)) % UInt32) + 1
@inline readR(w::Warp, a::UInt32) = @inbounds w.pool[node(a) + 31 - w.lane]
@inline writeR(w::Warp, a::UInt32, v::UInt32) = (@inbounds w.pool[node(a) + 31 - w.lane] = v; nothing)

@inline function lock_or(w::Warp, a::UInt32)
    old = @inbounds (JACC.@atomic :acquire_release w.pool[node(a) + 1] | HIGH).first
    return (old & HIGH) != 0
end

@inline function try_acquire_lock(w::Warp, a::UInt32)
    isLocked = true
    if w.lane == 1
        isLocked = lock_or(w, a)
    end
    return shfl(w, isLocked, 1)
end

@inline function acquire_lock(w::Warp, a::UInt32)
    isLocked = true
    while isLocked
        if w.lane == 1
            isLocked = lock_or(w, a)
        end
        isLocked = shfl(w, isLocked, 1)
    end
    return nothing
end

@inline function release_lock(w::Warp, a::UInt32)
    JACC.sync_workgroup()  # every lane's node writes before the release
    if w.lane == 1
        @inbounds JACC.@atomic :acquire_release w.pool[node(a) + 1] & MASK31
    end
    return nothing
end

@inline allocate(w::Warp) = @inbounds (JACC.@atomic :monotonic w.count[1] += UInt32(1)) - UInt32(1)

@inline function insert_into_node(w::Warp, isIntermediate::Bool, next::UInt32, src_key::UInt32,
                                  src_value::UInt32, src_unit_data::UInt32)
    lane = w.lane
    if isIntermediate
        src_unit_data = readR(w, next)
    end
    src_unit_data &= MASK31
    src_key &= MASK31
    insertion_location = ballot(w, (src_key > src_unit_data) && (src_unit_data != 0)) & KEY_PIVOT_MASK
    dest = ffs(insertion_location) - Int32(1)
    dest < 0 && (dest = Int32(33))
    to_move = (UInt32(1) << ((dest - Int32(3)) & Int32(31))) - UInt32(1)
    lane_mask = UInt32(1) << lane
    my_new_data = shfl_down(w, src_unit_data, 2)
    to_move &= 0xfffffffc
    shifted = (lane_mask & to_move) != 0
    my_new_data = shifted ? my_new_data : src_unit_data
    key_loc = UInt32(1) << ((dest - Int32(2)) & Int32(31))
    val_loc = UInt32(1) << ((dest - Int32(3)) & Int32(31))
    (key_loc & lane_mask) != 0 && (my_new_data = src_key)
    (val_loc & lane_mask) != 0 && (my_new_data = src_value)
    # int valid_location = ballot(...) >> 2: an arithmetic shift
    valid_location = reinterpret(UInt32, reinterpret(Int32, ballot(w, src_unit_data != 0)) >> 2)
    if isIntermediate && (valid_location & lane_mask & KEY_PIVOT_MASK) != 0
        my_new_data |= HIGH
    end
    lane == 30 && (my_new_data |= HIGH)
    writeR(w, next, my_new_data)
    return nothing
end

# Returns (restart, nodeIdx, mydata).
@inline function split_node1(w::Warp, myParent::UInt32, src_key::UInt32, nodeIdx::UInt32, mydata::UInt32)
    lane = w.lane
    rightData = shfl_up(w, mydata, 16)
    lane < 18 && (rightData = UInt32(0))
    lane < 2 && (rightData = mydata)
    rightDataMin = shfl(w, rightData, 31) & MASK31
    acquire_lock(w, myParent)
    parent_data = readR(w, myParent)
    parent_last_key = shfl(w, parent_data, 3)
    if parent_last_key != 0  # parent is full
        release_lock(w, nodeIdx)
        release_lock(w, myParent)
        return true, nodeIdx, mydata
    end
    isItMyParent = ballot(w, (parent_data & MASK31) == nodeIdx) & PIVOT_KEY_MASK
    if isItMyParent == 0  # not my parent
        release_lock(w, nodeIdx)
        release_lock(w, myParent)
        return true, nodeIdx, mydata
    end
    rightIdx = UInt32(0)
    lane == 0 && (rightIdx = allocate(w))
    rightIdx = shfl(w, rightIdx, 0)
    acquire_lock(w, rightIdx)
    insert_into_node(w, true, myParent, rightDataMin, rightIdx, parent_data)
    release_lock(w, myParent)
    lane == 30 && (rightData |= HIGH)
    writeR(w, rightIdx, rightData)
    lane < 16 && (mydata = UInt32(0))
    lane == 1 && (mydata = rightDataMin)
    lane == 0 && (mydata = rightIdx)
    lane == 30 && (mydata |= HIGH)
    writeR(w, nodeIdx, mydata)
    if src_key >= rightDataMin  # go right
        release_lock(w, nodeIdx)
        mydata = rightData
        nodeIdx = rightIdx
    else
        release_lock(w, rightIdx)
    end
    return false, nodeIdx, mydata & MASK31
end

# Returns (nodeIdx, mydata).
@inline function split_root_node(w::Warp, src_key::UInt32, nodeIdx::UInt32, mydata::UInt32)
    lane = w.lane
    r = Int32(31) - lane
    leftIdx = UInt32(0)
    rightIdx = UInt32(0)
    if lane == 0
        leftIdx = allocate(w)
        rightIdx = allocate(w)
    end
    leftIdx = shfl(w, leftIdx, 0)
    rightIdx = shfl(w, rightIdx, 0)
    acquire_lock(w, leftIdx)
    acquire_lock(w, rightIdx)
    rootData = shfl(w, mydata, 15) | HIGH
    if r == 0
        rootData = mydata | HIGH
    elseif r == 1
        rootData = leftIdx | HIGH  # locked
    elseif r == 3
        rootData = rightIdx
    elseif r == 2
    else
        rootData = UInt32(0)
    end
    writeR(w, nodeIdx, rootData)
    release_lock(w, nodeIdx)
    rightDataMin = shfl(w, rootData, 29) & MASK31
    leftData = mydata
    lane < 16 && (leftData = UInt32(0))
    lane == 1 && (leftData = rightDataMin)
    lane == 0 && (leftData = rightIdx)
    if lane < 16
        lane == 14 && (mydata |= HIGH)
        @inbounds w.pool[node(rightIdx) + 15 - lane] = mydata
    end
    lane == 30 && (leftData |= HIGH)
    writeR(w, leftIdx, leftData)
    r == 0 && (rootData &= MASK31)
    r == 2 && (rootData &= MASK31)
    goRight = true
    (r == 2 && src_key < rootData) && (goRight = false)
    goRight = shfl(w, goRight, 29)
    if goRight
        release_lock(w, leftIdx)
        mydata = shfl_up(w, mydata, 16)
        lane < 16 && (mydata = UInt32(0))
        nodeIdx = rightIdx
    else
        release_lock(w, rightIdx)
        mydata = leftData
        nodeIdx = leftIdx
    end
    return nodeIdx, mydata & MASK31
end

@inline leafbit(flr::UInt8, first_key::UInt32) = (first_key & HIGH) == 0 ? flr | 0x04 : flr & 0x03

@inline function insertion_unit(w::Warp, to_be_inserted::Bool, myKey::UInt32, myValue::UInt32, d_root)
    lane = w.lane
    last_work_queue = UInt32(0)
    @inbounds rootAddress = d_root[1]
    parent = rootAddress
    next = rootAddress
    work_queue = ballot(w, to_be_inserted)
    while work_queue != 0
        flr = 0x00
        src_key = shfl(w, myKey, ffs(work_queue) - Int32(1))
        if last_work_queue != work_queue
            next = rootAddress
            parent = rootAddress
        end
        restart = false
        src_unit_data = readR(w, next)
        link_min = shfl(w, src_unit_data, 1) & MASK31
        while link_min != 0 && src_key >= link_min  # traverse to right
            next = shfl(w, src_unit_data, 0) & MASK31
            src_unit_data = readR(w, next)
            link_min = shfl(w, src_unit_data, 1) & MASK31
            flr |= 0x02
        end
        first_key = shfl(w, src_unit_data, 31)
        flr = leafbit(flr, first_key)

        if flr & 0x04 != 0  # acquire lock for a leaf
            if try_acquire_lock(w, next)
                next = parent
                restart = true
            else
                src_unit_data = readR(w, next)
                first_key = shfl(w, src_unit_data, 31)  # still a leaf?
                flr = leafbit(flr, first_key)
                link_min = shfl(w, src_unit_data, 1) & MASK31
                if parent == rootAddress && link_min != 0 && src_key >= link_min
                    release_lock(w, next)
                    next = rootAddress
                    parent = rootAddress
                    restart = true
                else
                    flr & 0x04 == 0 && release_lock(w, next)
                    while link_min != 0 && src_key >= link_min
                        flr & 0x04 != 0 && release_lock(w, next)
                        next = shfl(w, src_unit_data, 0) & MASK31
                        flr & 0x04 != 0 && acquire_lock(w, next)
                        src_unit_data = readR(w, next)
                        first_key = shfl(w, src_unit_data, 31)
                        flr = leafbit(flr, first_key)
                        flr & 0x04 == 0 && release_lock(w, next)
                        link_min = shfl(w, src_unit_data, 1) & MASK31
                        flr |= 0x02
                    end
                end
            end
        end

        if !restart  # parent info is correct
            flr = shfl(w, src_unit_data, 3) != 0 ? flr | 0x08 : flr & 0x07
            if (flr & 0x02 != 0) && (flr & 0x08 != 0)
                if flr & 0x04 != 0
                    release_lock(w, next)
                    next = rootAddress
                    parent = rootAddress
                    restart = true
                else
                    flr &= 0x07
                end
            end
        end

        if !restart && (flr & 0x08 != 0) && (flr & 0x04 == 0)  # a leaf is locked already
            if try_acquire_lock(w, next)
                next = parent
                restart = true
            else
                src_unit_data = readR(w, next)
                flr = shfl(w, src_unit_data, 3) != 0 ? flr | 0x08 : flr & 0x07
                if flr & 0x08 != 0  # not full anymore?
                    link_min = shfl(w, src_unit_data, 1) & MASK31
                    if link_min != 0 && src_key >= link_min  # traverse to right?
                        release_lock(w, next)
                        next = rootAddress
                        parent = rootAddress
                        restart = true
                    end
                else
                    release_lock(w, next)
                    link_min = shfl(w, src_unit_data, 1) & MASK31
                    while link_min != 0 && src_key >= link_min  # traverse to right
                        next = shfl(w, src_unit_data, 0) & MASK31
                        src_unit_data = readR(w, next)
                        link_min = shfl(w, src_unit_data, 1) & MASK31
                        flr |= 0x02
                    end
                end
            end
        end

        if !restart && (flr & 0x08 != 0) && next != rootAddress && parent == next
            release_lock(w, next)
            next = rootAddress
            parent = rootAddress
            restart = true
        end

        if !restart
            if (flr & 0x08 != 0) && next != rootAddress
                again, next, src_unit_data = split_node1(w, parent, src_key, next, src_unit_data)
                if again
                    next = rootAddress
                    parent = rootAddress
                    restart = true
                elseif flr & 0x04 == 0
                    release_lock(w, next)
                end
            elseif flr & 0x08 != 0
                next, src_unit_data = split_root_node(w, src_key, next, src_unit_data)
                flr |= 0x01
                flr & 0x04 == 0 && release_lock(w, next)
            end
        end

        if !restart
            parent = flr & 0x01 != 0 ? rootAddress : next
            if flr & 0x04 != 0
                src_lane1 = ffs(work_queue) - Int32(1)
                src_value = shfl(w, myValue, src_lane1)
                key_exist = ballot(w, src_key == src_unit_data) & KEY_PIVOT_MASK
                if key_exist == 0
                    insert_into_node(w, false, next, src_key, src_value, src_unit_data)
                end
                release_lock(w, next)
                src_lane1 == lane && (to_be_inserted = false)
            else
                src_unit_data = src_unit_data != 0 ? src_unit_data : 0xFFFFFFFF
                src_unit_key = src_unit_data & MASK31
                nb = ffs(ballot(w, src_key >= src_unit_key) & KEY_PIVOT_MASK)
                if nb == 0
                    next = shfl(w, src_unit_key, 30)
                else
                    next = shfl(w, src_unit_key, nb - Int32(2))
                end
            end
            last_work_queue = work_queue  # skipped by every `continue` in CUDA
        end
        work_queue = ballot(w, to_be_inserted)
    end
    return nothing
end

@inline function insert_keys(i, d_root, d_keys, d_values, num_keys::UInt32, pool, count, tmpl)
    tid = UInt32(i - 1)
    lane = Int32(tid & UInt32(31))
    (tid - UInt32(lane)) >= num_keys && return nothing  # whole workgroup
    w = Warp(shared_inline(tmpl), pool, count, lane, Ref(UInt32(0)))
    myKey = UInt32(0)
    myValue = UInt32(0)
    to_insert = false
    if tid < num_keys
        @inbounds myKey = d_keys[tid + 1] + UInt32(2)
        @inbounds myValue = d_values[tid + 1] + UInt32(2)
        to_insert = true
    end
    insertion_unit(w, to_insert, myKey, myValue, d_root)
    return nothing
end

# search_unit, one work item per query: the tree is read-only here and every query of a warp
# starts again from the root, so walking the warp's queries one after another (CUDA) or each in
# its own work item gives the same results. Lane l of the warp holds node word 31 - l; the
# ballot's lowest pivot lane (odd lanes 3..31) is the first matching word from 28 down to 0.
@inline function search_b_tree(i, d_root, d_queries, d_results, num_queries::UInt32, pool)
    tid = UInt32(i - 1)
    tid >= num_queries && return nothing
    @inbounds src_key = d_queries[tid + 1] + UInt32(2)
    @inbounds next = d_root[1]
    myResult = SEARCH_NOT_FOUND
    while true
        nb = node(next)
        @inbounds isLeaf = (pool[nb] & HIGH) == 0  # word 0 (lane 31)
        dest = Int32(-1)
        for word in Int32(28):Int32(-2):Int32(0)
            @inbounds d = pool[nb + word]
            d = d != 0 ? d : 0xFFFFFFFF
            if src_key >= (d & MASK31)
                dest = word
                break
            end
        end
        dest < 0 && break  # not found in an intermediate node
        @inbounds d1 = pool[nb + dest + 1]  # lane dest - 1
        next = d1 != 0 ? d1 : 0xFFFFFFFF
        @inbounds d0 = pool[nb + dest]
        found = isLeaf && (d0 != 0 ? d0 : 0xFFFFFFFF) == src_key
        if found
            myResult = next
            break
        end
        isLeaf && break
    end
    myResult = myResult != 0 ? myResult - UInt32(2) : myResult
    @inbounds d_results[tid + 1] = myResult
    return nothing
end

const TMPL = SharedZeros{UInt32,SHWORDS}()

# init_btree: lane 0 allocates the root (node 0); words 0 and 1 of it become 1 and 0.
function init_btree!(pool, count, d_root)
    fill!(pool, UInt32(0))
    copyto!(count, UInt32[1])
    copyto!(d_root, UInt32[0])
    copyto!(pool, 1, UInt32[1, 0], 1, 2)
end

function build_tree!(pool, count, d_root, d_keys, d_values, n::UInt32)
    JACC.parallel_for(range = cld(Int(n), 32) * 32, f = insert_keys, sync = false, threads = 32,
                      shmem_size = SHWORDS * 4,
                      args = (d_root, d_keys, d_values, n, pool, count, TMPL))
end

function search_tree!(pool, count, d_root, d_queries, d_results, n::UInt32)
    JACC.parallel_for(range = Int(n), f = search_b_tree, sync = false, shmem_size = 0,
                      args = (d_root, d_queries, d_results, n, pool))
end

function main(args)
    pool = JACC.array(UInt32, MAX_SIZE)
    count = JACC.array(UInt32, 1)
    d_root = JACC.array(UInt32, 1)

    numKeys = length(args) > 0 ? UInt32(parse(Int, args[1])) : UInt32(1) << 20
    @printf("Building the tree with %d keys\n", numKeys)
    # std::random_device seeds the original: any shuffle will do
    keys = shuffle!(collect(UInt32(0):numKeys-UInt32(1)))
    values = copy(keys)

    numQueries = length(args) > 1 ? UInt32(parse(Int, args[2])) : numKeys
    @printf("Searching the tree with %d queries\n", numQueries)
    query_keys = shuffle!(collect(UInt32(0):UInt32(2) * numQueries - UInt32(1)))
    query_results = zeros(UInt32, numQueries)

    # Untimed JIT warm-up on a small tree, then the pool is reset as at construction.
    init_btree!(pool, count, d_root)
    wk = JACC.array(UInt32[0x5, 0x3, 0x9, 0x1])
    wr = JACC.array(UInt32, 4)
    build_tree!(pool, count, d_root, wk, wk, UInt32(4))
    search_tree!(pool, count, d_root, wk, wr, UInt32(4))
    @assert Array(wr) == UInt32[0x5, 0x3, 0x9, 0x1]
    init_btree!(pool, count, d_root)
    JACC.synchronize()
    GC.gc()

    t = elapsed_ns() do
        d_keys = JACC.array(keys)
        d_values = JACC.array(values)
        build_tree!(pool, count, d_root, d_keys, d_values, numKeys)
        d_queries = JACC.array(UInt32, Int(numQueries))
        copyto!(d_queries, 1, query_keys, 1, Int(numQueries))
        d_results = JACC.array(UInt32, Int(numQueries))
        search_tree!(pool, count, d_root, d_queries, d_results, numQueries)
        copyto!(query_results, d_results)
        finalize(d_keys); finalize(d_values); finalize(d_queries); finalize(d_results)
    end
    @printf("Total device execution time = %.3f s\n", Float32(t / 1e3) / 1.0f6)

    ok = true
    exist_count = UInt32(0)
    for iKey in 1:Int(numQueries)
        q = query_keys[iKey]
        r = query_results[iKey]
        if q < numKeys
            exist_count += UInt32(1)
            if r != q
                ok = false
                @printf("Error validating queries (Key = %i, Value = %i) found (Value = %i)\n", q, q, r)
                break
            end
        elseif r != 0
            ok = false
            @printf("Error validating queries (Key = %i, Value = NOT_FOUND) found (Value = %i)\n", q, r)
            break
        end
    end
    if ok
        @printf("PASS. ([%0.2f%%] queries exist in search.)\n",
                Float64(Float32(exist_count) / Float32(numQueries)) * 100.0)
    end
    allocations = Array(count)[1]
    @printf("Tree size: %f GiBs.\n", Float32(Float64(allocations) * NODE_SIZE * 4 / (1 << 30)))
    return 0
end

main(ARGS)
