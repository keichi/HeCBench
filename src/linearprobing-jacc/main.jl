# linearprobing: GPU hash table with linear probing (insert, delete, iterate).
# Ported from linearprobing-cuda. Usage: julia --project=../jacc-common main.jl <number of insert batches> <number of delete batches>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct KeyValue
    key::UInt32
    value::UInt32
end

const kHashTableCapacity = UInt32(64 * 1024 * 1024)
const kNumKeyValues = kHashTableCapacity ÷ UInt32(2)
const kEmpty = 0xffffffff

# The CUDA table is an array of KeyValue with atomicCAS on the key field and
# atomicExch on the value field. JACC.@atomic addresses whole array elements,
# so the table is a UInt32 array with the same layout: slot s (0-based) has
# its key at 2s + 1 and its value at 2s + 2.
@inline keyidx(slot::UInt32) = (slot << 1) + UInt32(1)
@inline validx(slot::UInt32) = (slot << 1) + UInt32(2)

# 32 bit Murmur3 hash
@inline function hash32(k::UInt32)
    k ⊻= k >> 16
    k *= 0x85ebca6b
    k ⊻= k >> 13
    k *= 0xc2b2ae35
    k ⊻= k >> 16
    return k & (kHashTableCapacity - UInt32(1))
end

# JACC exports no compare-and-swap (Atomix has @atomicreplace, but JACC
# re-exports only @atomic). `JACC.@atomic a[i] op x` with a custom op runs
# a CAS loop that stores op(old, x) and returns old => new, so this op makes
# it a compare-and-swap: it stores `new` only if the slot holds `cmp`.
struct CompareSwap
    cmp::UInt32
end
@inline (c::CompareSwap)(old::UInt32, new::UInt32) = old == c.cmp ? new : old

@inline function atomic_cas!(a, i, cmp::UInt32, new::UInt32)
    # A slot that holds another key never changes again, so skip the CAS
    # (an atomic write of the same value) when the slot is already taken.
    cur = JACC.@atomic :monotonic a[i]
    (cur != cmp) && return cur
    return (JACC.@atomic :monotonic a[i] CompareSwap(cmp) new).first
end

@inline function insert_kernel(i, hashtable, kvs)
    @inbounds kv = kvs[i]
    key = kv.key
    value = kv.value
    slot = hash32(key)
    while true
        prev = atomic_cas!(hashtable, keyidx(slot), kEmpty, key)
        if prev == kEmpty || prev == key
            # atomicExch whose result is unused: an atomic store
            JACC.@atomic :monotonic hashtable[validx(slot)] = value
            return nothing
        end
        slot = (slot + UInt32(1)) & (kHashTableCapacity - UInt32(1))
    end
end

# A deleted key is left in the table with its value set to kEmpty.
@inline function delete_kernel(i, hashtable, kvs)
    @inbounds key = kvs[i].key
    slot = hash32(key)
    while true
        @inbounds k = hashtable[keyidx(slot)]
        if k == key
            @inbounds hashtable[validx(slot)] = kEmpty
            return nothing
        end
        if k == kEmpty
            return nothing
        end
        slot = (slot + UInt32(1)) & (kHashTableCapacity - UInt32(1))
    end
end

@inline function iterate_kernel(i, hashtable, kvs, kvs_size)
    slot = (i - 1) % UInt32
    @inbounds key = hashtable[keyidx(slot)]
    if key != kEmpty
        @inbounds value = hashtable[validx(slot)]
        if value != kEmpty
            size = JACC.@atomic(:monotonic, kvs_size[1] += UInt32(1)) - UInt32(1)  # `+=` returns the new value
            @inbounds kvs[size + UInt32(1)] = KeyValue(key, value)
        end
    end
    return nothing
end

insert_hashtable(table, kvs, n) = elapsed_ns() do
    JACC.parallel_for(range = n, f = insert_kernel, args = (table, kvs), sync = false, threads = 256, shmem_size = 0)
end

delete_hashtable(table, kvs, n) = elapsed_ns() do
    JACC.parallel_for(range = n, f = delete_kernel, args = (table, kvs), sync = false, threads = 256, shmem_size = 0)
end

function iterate_hashtable(table; report = true)
    d_num_kvs = JACC.zeros(UInt32, 1)
    d_kvs = JACC.array(Vector{KeyValue}(undef, kNumKeyValues))
    t = elapsed_ns() do
        JACC.parallel_for(range = Int(kHashTableCapacity), f = iterate_kernel, args = (table, d_kvs, d_num_kvs),
                          sync = false, threads = 256, shmem_size = 0)
    end
    report && @printf("Kernel execution time (iterate): %f (s)\n", t * 1.0f-9)
    num_kvs = Int(Array(d_num_kvs)[1])
    kvs = Array(d_kvs)[1:num_kvs]
    finalize(d_kvs)
    return kvs
end

# std::uniform_int_distribution<uint32_t>(a, b) with std::mt19937, libstdc++
# (Lemire's method; the helper's uniform_int returns Int32).
function uniform_uint32(g::MT19937, a::UInt32, b::UInt32)
    range = b - a + UInt32(1)
    product = UInt64(g()) * range
    low = product % UInt32
    if low < range
        threshold = (-range) % range
        while low < threshold
            product = UInt64(g()) * range
            low = product % UInt32
        end
    end
    return a + UInt32(product >> 32)
end

function generate_random_keyvalues(rnd, numkvs)
    kvs = Vector{KeyValue}(undef, numkvs)
    for i in 1:numkvs
        rand0 = uniform_uint32(rnd, UInt32(0), kEmpty - UInt32(1))
        rand1 = uniform_uint32(rnd, UInt32(0), kEmpty - UInt32(1))
        kvs[i] = KeyValue(rand0, rand1)
    end
    return kvs
end

# std::shuffle (libstdc++): for a range this large it draws one
# uniform_int_distribution(0, i) per element (no two-swaps-per-draw path).
function shuffle_keyvalues(rnd, kvs, numshuffledkvs)
    kvs = copy(kvs)
    for i in 1:(length(kvs) - 1)
        j = uniform_uint32(rnd, UInt32(0), UInt32(i))
        kvs[i + 1], kvs[j + 1] = kvs[j + 1], kvs[i + 1]
    end
    return kvs[1:numshuffledkvs]
end

function test_unordered_map(insert_kvs, delete_kvs)
    t0 = time_ns()
    @printf("Timing std::unordered_map...\n")
    kvs_map = Dict{UInt32, UInt32}()
    for kv in insert_kvs
        kvs_map[kv.key] = kv.value
    end
    for kv in delete_kvs
        delete!(kvs_map, kv.key)
    end
    milliseconds = (time_ns() - t0) * 1e-6
    seconds = milliseconds / 1000
    @printf("Total time for std::unordered_map: %f ms (%f million keys/second)\n",
            milliseconds, kNumKeyValues / seconds / 1000000)
end

function test_correctness(insert_kvs, delete_kvs, kvs)
    @printf("Testing that there are no duplicate keys...\n")
    unique_keys = Set{UInt32}()
    for i in 0:(length(kvs) - 1)
        i % 10000000 == 0 && @printf("    Verifying %d/%d\n", i, length(kvs))
        key = kvs[i + 1].key
        if key in unique_keys
            @printf("Duplicate key found in GPU hash table at slot %d\n", i)
            return false
        end
        push!(unique_keys, key)
    end

    @printf("Building unordered_map from original list...\n")
    all_kvs_map = Dict{UInt32, Vector{UInt32}}()
    for i in 0:(length(insert_kvs) - 1)
        i % 10000000 == 0 && @printf("    Inserting %u/%u\n", i, length(insert_kvs))
        kv = insert_kvs[i + 1]
        push!(get!(() -> UInt32[], all_kvs_map, kv.key), kv.value)
    end
    for i in 0:(length(delete_kvs) - 1)
        i % 10000000 == 0 && @printf("    Deleting %u/%u\n", i, length(delete_kvs))
        delete!(all_kvs_map, delete_kvs[i + 1].key)
    end

    if length(unique_keys) != length(all_kvs_map)
        @printf("# of unique keys in hashtable is incorrect\n")
        return false
    end

    @printf("Testing that each key/value in hashtable is in the original list...\n")
    for i in 0:(length(kvs) - 1)
        i % 10000000 == 0 && @printf("    Verifying %d/%d\n", i, length(kvs))
        values = get(all_kvs_map, kvs[i + 1].key, nothing)
        if values === nothing
            @printf("Hashtable key not found in original list\n")
            return false
        end
        if !(kvs[i + 1].value in values)
            @printf("Hashtable value not found in original list\n")
            return false
        end
    end
    @printf("Deleting std::unordered_map and std::unique_set...\n")
    return true
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of insert batches> <number of delete batches>\n", PROGRAM_FILE)
        exit(1)
    end
    num_insert_batches = parse(UInt32, args[1])
    num_delete_batches = parse(UInt32, args[2])

    seed = UInt32(123)
    rnd = MT19937(seed)
    @printf("Random number generator seed = %u\n", seed)
    @printf("Initializing keyvalue pairs with random numbers...\n")
    insert_kvs = generate_random_keyvalues(rnd, kNumKeyValues)
    delete_kvs = shuffle_keyvalues(rnd, insert_kvs, kNumKeyValues ÷ UInt32(2))

    @printf("Testing insertion/deletion of %d/%d elements into GPU hash table...\n",
            length(insert_kvs), length(delete_kvs))

    t0 = time_ns()
    table = JACC.array(fill(kEmpty, 2 * Int(kHashTableCapacity)))

    num_inserts_per_batch = Int(kNumKeyValues ÷ num_insert_batches)
    num_deletes_per_batch = Int(UInt32(length(delete_kvs)) ÷ num_delete_batches)
    d_insert = JACC.array(insert_kvs[1:num_inserts_per_batch])
    d_delete = JACC.array(delete_kvs[1:num_deletes_per_batch])

    # JIT warm-up of the three kernels, then reset the table
    insert_hashtable(table, d_insert, num_inserts_per_batch)
    delete_hashtable(table, d_delete, num_deletes_per_batch)
    iterate_hashtable(table; report = false)
    fill!(table, kEmpty)

    total_ktime = 0.0
    for i in 0:(num_insert_batches - 1)
        copyto!(d_insert, insert_kvs[(i * num_inserts_per_batch + 1):((i + 1) * num_inserts_per_batch)])
        total_ktime += insert_hashtable(table, d_insert, num_inserts_per_batch)
    end
    @printf("Average kernel execution time (insert): %f (s)\n", (total_ktime * 1e-9) / num_insert_batches)

    total_ktime = 0.0
    for i in 0:(num_delete_batches - 1)
        copyto!(d_delete, delete_kvs[(i * num_deletes_per_batch + 1):((i + 1) * num_deletes_per_batch)])
        total_ktime += delete_hashtable(table, d_delete, num_deletes_per_batch)
    end
    @printf("Average kernel execution time (delete): %f (s)\n", (total_ktime * 1e-9) / num_delete_batches)

    kvs = iterate_hashtable(table)

    milliseconds = (time_ns() - t0) * 1e-6
    seconds = milliseconds / 1000
    @printf("Total time (including memory copies, readback, etc): %f ms (%f million keys/second)\n",
            milliseconds, kNumKeyValues / seconds / 1000000)

    test_unordered_map(insert_kvs, delete_kvs)
    ok = test_correctness(insert_kvs, delete_kvs, kvs)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
