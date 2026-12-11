# storeKVCache: scatter rows of K and V into a KV cache at given slots (copy-bandwidth kernels).
# Ported from storeKVCache-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARP_SIZE = 32
const U2 = NTuple{2, VecElement{UInt64}}  # ulong2
const U4 = NTuple{4, VecElement{UInt64}}  # ulong4

# 256x1 (u64), 256x1_v2 (ulong2) and 256x1_v4 (ulong4): one warp per batch row,
# each lane copies elements lane, lane + 32, ... of the row. The arrays are
# passed already reinterpreted to the vector type and the strides in that unit.
@inline function store_256x1(idx, k_cache, v_cache, out_loc, k, v, kv_cache_stride, kv_input_stride, num_items)
    i0 = (idx - 1) % Int32
    warp_id = i0 >> 5
    lane_id = i0 & Int32(31)
    @inbounds begin
        offset = (out_loc[warp_id + 1] % Int64) * kv_cache_stride
        src = Int64(warp_id) * kv_input_stride
        for i in 0:(num_items - 1)
            e = lane_id + i * WARP_SIZE + 1
            k_cache[offset + e] = k[src + e]
            v_cache[offset + e] = v[src + e]
        end
    end
    return nothing
end

# 128x2: half a warp copies the K row, the other half the V row.
@inline function store_128x2(idx, k_cache, v_cache, out_loc, k, v, kv_cache_stride, kv_input_stride, num_items)
    i0 = (idx - 1) % Int32
    warp_id = i0 >> 5
    lane_id = i0 & Int32(31)
    copy_k = lane_id < WARP_SIZE ÷ 2
    copy_id = lane_id & Int32(15)
    @inbounds begin
        dst = (out_loc[warp_id + 1] % Int64) * kv_cache_stride
        src = Int64(warp_id) * kv_input_stride
        for i in 0:(num_items - 1)
            e = copy_id + i * (WARP_SIZE ÷ 2) + 1
            if copy_k
                k_cache[dst + e] = k[src + e]
            else
                v_cache[dst + e] = v[src + e]
            end
        end
    end
    return nothing
end

function launch(f, batch_size, args...)
    JACC.parallel_for(range = Int(batch_size) * WARP_SIZE, f = f, args = args,
                      sync = false, threads = 256, shmem_size = 0)
end

gpu_alloc(T, n) = try
    JACC.array(T, n)
catch e  # GPU_CHECK(cudaMalloc): the original exits on out of memory
    println(stderr, "device allocation failed: ", sprint(showerror, e))
    exit(1)
end

function store_kv_cache(repeat)
    num_layers = 8  # H
    cache_size = 2 * 1024 * 1024 ÷ num_layers
    elem_size = 8

    h_indices = Vector{UInt64}(undef, cache_size)
    nd = NormalFloat()

    item_size = WARP_SIZE ÷ 2 ÷ num_layers  # D
    while item_size <= 1024
        kvc_size = num_layers * cache_size * item_size
        r_k_cache = Vector{UInt64}(undef, kvc_size)
        r_v_cache = Vector{UInt64}(undef, kvc_size)
        k_cache = gpu_alloc(UInt64, kvc_size)
        v_cache = gpu_alloc(UInt64, kvc_size)

        batch_size = 1
        while batch_size <= 16384
            if cache_size < batch_size
                println("Warning: skip the test when cache size < batch_size")
                batch_size *= 2
                continue
            end
            kv_size = num_layers * batch_size * item_size
            h_k = Vector{UInt64}(undef, kv_size)
            h_v = Vector{UInt64}(undef, kv_size)
            k = gpu_alloc(UInt64, kv_size)
            v = gpu_alloc(UInt64, kv_size)
            indices = gpu_alloc(UInt64, batch_size)

            fill!(k_cache, 0)
            fill!(v_cache, 0)
            fill!(r_k_cache, 0)
            fill!(r_v_cache, 0)

            hxd_size = num_layers * item_size
            row_size_bytes = elem_size * hxd_size
            kv_cache_stride = hxd_size
            kv_input_stride = hxd_size

            # std::iota + std::shuffle with std::mt19937{123} (libstdc++: one
            # uniform_int_distribution(0, i) draw per element at this size)
            gen = MT19937(123)
            for i in 1:cache_size
                h_indices[i] = i - 1
            end
            @assert (UInt64(typemax(UInt32)) ÷ UInt64(cache_size)) < UInt64(cache_size) "two-swaps-per-draw path of std::shuffle not implemented"
            for i in 1:(cache_size - 1)
                j = uniform_int(gen, 0, i)
                h_indices[i + 1], h_indices[j + 1] = h_indices[j + 1], h_indices[i + 1]
            end
            copyto!(indices, 1, h_indices, 1, batch_size)

            nd = NormalFloat()
            kvf = Float32(kv_size)
            # float -> uint64 of a negative value: x86-64 gcc truncates to int64 (cvttss2si)
            tou64(x) = reinterpret(UInt64, unsafe_trunc(Int64, x))
            for i in 1:kv_size
                h_k[i] = tou64(nd(gen) * kvf)
                h_v[i] = tou64(nd(gen) * kvf)
            end
            # reference
            for i in 0:(batch_size - 1), j in 1:hxd_size
                r_k_cache[h_indices[i + 1] * kv_cache_stride + j] = h_k[i * kv_input_stride + j]
                r_v_cache[h_indices[i + 1] * kv_cache_stride + j] = h_v[i * kv_input_stride + j]
            end

            copyto!(k, h_k)
            copyto!(v, h_v)

            kc2, vc2, k2, v2 = (reinterpret(U2, a) for a in (k_cache, v_cache, k, v))
            kc4, vc4, k4, v4 = (reinterpret(U4, a) for a in (k_cache, v_cache, k, v))
            run = function ()
                if row_size_bytes % (elem_size * WARP_SIZE * 4) == 0
                    items_per_warp = row_size_bytes ÷ (elem_size * WARP_SIZE * 4)
                    launch(store_256x1, batch_size, kc4, vc4, indices, k4, v4,
                           kv_cache_stride ÷ 4, kv_input_stride ÷ 4, items_per_warp)
                elseif row_size_bytes % (elem_size * WARP_SIZE * 2) == 0
                    items_per_warp = row_size_bytes ÷ (elem_size * WARP_SIZE * 2)
                    launch(store_256x1, batch_size, kc2, vc2, indices, k2, v2,
                           kv_cache_stride ÷ 2, kv_input_stride ÷ 2, items_per_warp)
                elseif row_size_bytes % (elem_size * WARP_SIZE) == 0
                    items_per_warp = row_size_bytes ÷ (elem_size * WARP_SIZE)
                    launch(store_256x1, batch_size, k_cache, v_cache, indices, k, v,
                           kv_cache_stride, kv_input_stride, items_per_warp)
                elseif row_size_bytes % (elem_size * WARP_SIZE ÷ 2) == 0
                    items_per_warp = row_size_bytes ÷ (elem_size * WARP_SIZE ÷ 2)
                    launch(store_128x2, batch_size, k_cache, v_cache, indices, k, v,
                           kv_cache_stride, kv_input_stride, items_per_warp)
                else
                    @printf("The last dimension size bytes of k and v must be divisible by %d at least, got: %d\n",
                            elem_size * WARP_SIZE ÷ 2, row_size_bytes)
                    return false
                end
                return true
            end

            @printf("item size %4d, batch size %6d : ", item_size, batch_size)
            run()  # JIT warm-up; the kernels are idempotent
            time = elapsed_ns() do
                for _ in 1:repeat
                    run() || break
                end
            end
            @printf("Average execution time of store cache kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

            ok = Array(k_cache) == r_k_cache && Array(v_cache) == r_v_cache
            println(ok ? "PASS" : "FAIL")

            finalize(k)
            finalize(v)
            finalize(indices)
            batch_size *= 2
        end
        finalize(k_cache)
        finalize(v_cache)
        GC.gc()
        item_size *= 2
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    store_kv_cache(parse(Int32, args[1]))
end

main(ARGS)
