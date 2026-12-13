# reshapeKVCache: vLLM reshape_and_cache, scattering key/value rows into the
# paged KV cache with FP8 E4M3 conversion (FP32 and BF16 inputs).
# Ported from reshapeKVCache-cuda (no -omp version). One work item per
# (token, head block) instead of a block-stride loop per token; FP8 E4M3 is
# cuda_fp8.hpp's software conversion (sm_86 path, from f8cast-jacc), shared by
# the kernel and the host reference (as in the original).
# Usage: julia --project=../jacc-common main.jl <number of tokens> <number of heads> <head size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cuda_fp8.hpp __nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3), the path
# __nv_cvt_float_to_fp8 takes below sm_89 (copied from f8cast-jacc)
@inline function cvt_double_to_e4m3_satfinite(x::Float64)
    xbits = reinterpret(UInt64, x)
    EXP_BIAS = UInt16(7); SIG = UInt64(4); MANT_MASK = 0x07
    MINDENORM_O2 = 0x3F50000000000000; OVERFLOW = 0x407D000000000000
    MAXNORM = 0x7e; MINNORM = 0x3F90000000000000
    DP_INF_BITS = 0x7FF0000000000000
    HALF_ULP = UInt64(1) << (UInt64(53) - SIG - UInt64(1))
    sign = ((xbits >> 63) << 7) % UInt8
    exp = (((xbits >> 52) % UInt16) & 0x07FF - UInt16(1023) + EXP_BIAS) % UInt8
    mantissa = (xbits >> (UInt64(53) - SIG)) % UInt8 & MANT_MASK
    absx = xbits & 0x7FFFFFFFFFFFFFFF
    if absx <= MINDENORM_O2
        res = 0x00
    elseif absx > DP_INF_BITS
        res = 0x7f
    elseif absx > OVERFLOW
        res = MAXNORM
    elseif absx >= MINNORM
        res = (exp << ((SIG - UInt64(1)) & 7)) | mantissa
        round = xbits & ((HALF_ULP << 1) - UInt64(1))
        if round > HALF_ULP || (round == HALF_ULP && (mantissa & 0x01) != 0)
            res += 0x01
        end
    else
        shift = 0x01 - exp
        mantissa |= 0x01 << ((SIG - UInt64(1)) & 7)
        res = mantissa >> (shift & 7)
        round = (xbits | (UInt64(1) << 52)) & ((HALF_ULP << ((shift + 0x01) & 63)) - UInt64(1))
        h = HALF_ULP << (shift & 63)
        if round > h || (round == h && (res & 0x01) != 0)
            res += 0x01
        end
    end
    return res | sign
end

@inline function cvt_float_to_e4m3(x::Float32)
    xbits = reinterpret(UInt32, x)
    if (xbits & 0x7FFFFFFF) > 0x7F800000
        xbits = 0x7FFFFFFF  # canonical NaN
    end
    return cvt_double_to_e4m3_satfinite(Float64(reinterpret(Float32, xbits)))
end

# scalar_t: Float32, or bf16 stored as UInt16
@inline tof(x::Float32) = x
@inline tof(u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
@inline function f2bf(f::Float32)  # __float2bfloat16 (round to nearest even)
    u = reinterpret(UInt32, f)
    isnan(f) && return 0x7fff
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end
to_scalar(::Type{Float32}, f::Float32) = f
to_scalar(::Type{UInt16}, f::Float32) = f2bf(f)

# CopyWithScaleOp<uint8_t, scalar_t, kFp8E4M3>
@inline scaled_convert(src, scale::Float32) = cvt_float_to_e4m3(tof(src) / scale)

# the x key bytes of one head block: byte by byte (host), or as one x-byte
# store into a UIntN view of the cache (device; key_dst is a multiple of x;
# eight byte stores per work item were 2x slower than CUDA's vector stores)
Base.@propagate_inbounds function store_key!(c::AbstractArray{UInt8}, dst, b::NTuple{N,UInt8}) where {N}
    for i in 1:N
        c[dst+i] = b[i]
    end
end
Base.@propagate_inbounds function store_key!(c::AbstractArray{T}, dst, b::NTuple{N,UInt8}) where {T,N}
    v = zero(T)
    for i in N:-1:1
        v = (v << 8) | T(b[i])
    end
    c[dst÷N+1] = v
end
const UINT_OF = Dict(1 => UInt8, 2 => UInt16, 4 => UInt32, 8 => UInt64)

# one (token, h_block_idx) pair of reshape_and_cache_kernel; the key copy's
# vectorize_with_alignment applies the same per-element op on every path
Base.@propagate_inbounds function reshape_one!(key, value, key_cache, value_cache,
        slot_idx::Int64, token_idx::Int64, h_block_idx::Int32, key_stride::Int32,
        value_stride::Int32, num_heads::Int32, head_size::Int32, block_size::Int32,
        ::Val{X}, k_scale::Float32, v_scale::Float32) where {X}
    x = Int32(X)
    block_idx = slot_idx ÷ block_size
    block_offset = slot_idx % block_size
    h_block_count = head_size ÷ x
    head_idx = h_block_idx ÷ h_block_count
    h_block = h_block_idx % h_block_count

    key_src = token_idx * key_stride + head_idx * head_size + h_block * x
    src_value_start = token_idx * value_stride + head_idx * head_size + h_block * x
    key_dst = block_idx * num_heads * h_block_count * block_size * x +
              head_idx * h_block_count * block_size * x + h_block * block_size * x +
              block_offset * x
    tgt_value_start = block_idx * num_heads * h_block_count * x * block_size +
                      head_idx * h_block_count * x * block_size + h_block * x * block_size +
                      block_offset
    kb = ntuple(i -> scaled_convert(key[key_src+i], k_scale), Val(X))
    store_key!(key_cache, key_dst, kb)
    for i in Int32(0):x-Int32(1)
        value_cache[tgt_value_start+i*block_size+1] = scaled_convert(value[src_value_start+i+1], v_scale)
    end
end

function reshape_and_cache_kernel(idx, key, value, key_cache, value_cache, slot_mapping,
                                  key_stride::Int32, value_stride::Int32, num_heads::Int32,
                                  head_size::Int32, block_size::Int32, xv::Val{X},
                                  k_scale::Float32, v_scale::Float32) where {X}
    x = Int32(X)
    nhb = num_heads * (head_size ÷ x)
    t = (idx - 1) % Int32
    token_idx = Int64(t ÷ nhb)
    h_block_idx = t % nhb
    @inbounds slot_idx = slot_mapping[token_idx+1]
    slot_idx < 0 && return nothing
    @inbounds reshape_one!(key, value, key_cache, value_cache, slot_idx, token_idx, h_block_idx,
                           key_stride, value_stride, num_heads, head_size, block_size, xv,
                           k_scale, v_scale)
    return nothing
end

function reference!(key, value, key_cache, value_cache, slot_mapping, key_stride, value_stride,
                    num_tokens, num_heads, head_size, block_size, x, k_scale, v_scale)
    for token_idx in Int64(0):num_tokens-1
        slot_idx = slot_mapping[token_idx+1]
        slot_idx < 0 && return
        h_block_count = head_size ÷ x
        for head_idx in Int32(0):num_heads-Int32(1), h_block in Int32(0):h_block_count-Int32(1)
            reshape_one!(key, value, key_cache, value_cache, slot_idx, token_idx,
                         head_idx * h_block_count + h_block, key_stride, value_stride,
                         num_heads, head_size, block_size, Val(Int(x)), k_scale, v_scale)
        end
    end
end

# std::shuffle (libstdc++) with std::mt19937 (from segment-reduce2-jacc)
function cpp_shuffle!(a, g)
    n = length(a)
    n == 0 && return a
    if typemax(UInt32) ÷ UInt64(n) < UInt64(n)
        for i in 1:n-1
            j = uniform_int(g, 0, i)
            a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        end
        return a
    end
    i = 1
    if n % 2 == 0
        j = uniform_int(g, 0, 1)
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        i += 1
    end
    while i != n
        swap_range = i + 1
        x = uniform_int(g, 0, swap_range * (swap_range + 1) - 1)
        j1, j2 = x ÷ (swap_range + 1), x % (swap_range + 1)
        a[i + 1], a[j1 + 1] = a[j1 + 1], a[i + 1]
        i += 1
        a[i + 1], a[j2 + 1] = a[j2 + 1], a[i + 1]
        i += 1
    end
    return a
end

function reshape_and_cache(::Type{T}, num_tokens, num_heads, head_size, block_size, x,
                           repeat) where {T}
    @assert head_size % x == 0
    key_stride = num_heads * head_size
    value_stride = key_stride
    headsize_div_x = head_size ÷ x
    key_size = UInt64(num_tokens) * key_stride
    value_size = key_size
    num_blocks = UInt64((num_tokens + block_size - 1) ÷ block_size)
    key_cache_size = Int(num_blocks * block_size * key_stride)
    value_cache_size = key_cache_size

    h_key = Vector{T}(undef, key_size)
    h_value = Vector{T}(undef, value_size)
    gen = MT19937(42)
    dist = NormalFloat()
    key_max = 0.0f0
    val_max = 0.0f0
    for i in 1:key_size
        h_key[i] = to_scalar(T, dist(gen))
        h_value[i] = to_scalar(T, dist(gen))
        key_max = max(key_max, tof(h_key[i]))
        val_max = max(val_max, tof(h_value[i]))
    end
    k_scale = key_max / 64.0f0
    v_scale = val_max / 64.0f0
    h_slot_mapping = collect(Int64(0):Int64(num_tokens - 1))
    cpp_shuffle!(h_slot_mapping, gen)

    d_key = JACC.array(h_key)
    d_value = JACC.array(h_value)
    d_key_cache = JACC.zeros(UInt8, key_cache_size)
    d_value_cache = JACC.zeros(UInt8, value_cache_size)
    d_slot_mapping = JACC.array(h_slot_mapping)

    nthreads = num_tokens * num_heads * headsize_div_x
    args = (d_key, d_value, reinterpret(UINT_OF[x], d_key_cache), d_value_cache, d_slot_mapping, Int32(key_stride),
            Int32(value_stride), Int32(num_heads), Int32(head_size), Int32(block_size),
            Val(Int(x)), k_scale, v_scale)
    launch() = JACC.parallel_for(range = nthreads, f = reshape_and_cache_kernel, args = args,
                                 sync = false, shmem_size = 0)

    for _ in 1:30  # warmup
        launch()
    end

    r_key_cache = zeros(UInt8, key_cache_size)
    r_value_cache = zeros(UInt8, value_cache_size)
    reference!(h_key, h_value, r_key_cache, r_value_cache, h_slot_mapping, Int32(key_stride),
               Int32(value_stride), num_tokens, Int32(num_heads), Int32(head_size),
               Int32(block_size), Int32(x), k_scale, v_scale)
    h_key_cache = Array(d_key_cache)
    h_value_cache = Array(d_value_cache)

    ok = true
    for i in 1:key_cache_size
        if r_key_cache[i] != h_key_cache[i]
            @printf("key %d: %d %d\n", i - 1, r_key_cache[i], h_key_cache[i])
            ok = false
            break
        end
    end
    for i in 1:value_cache_size
        if r_value_cache[i] != h_value_cache[i]
            @printf("value %d: %d %d\n", i - 1, r_value_cache[i], h_value_cache[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of reshape and cache kernel: %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)
    bytes = (key_cache_size + value_cache_size) + 8 * num_tokens + sizeof(T) * (key_size + value_size)
    @printf("Average bandwidth of reshape and cache kernel: %f (GB/s)\n", bytes * repeat * 1.0 / time)
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <number of tokens> <number of heads> <head size> <repeat>")
        return 1
    end
    num_tokens, num_heads, head_size, repeat = (something(tryparse(Int, a), 0) for a in args)
    block_size = 16
    while block_size <= 32
        x = 1
        while x <= 8
            @printf("Block size: %d, Head size divisor: %d\n", block_size, x)
            println("─────────────────────────────────────────────────────")
            println("Reshape FP32 -> FP8 KV cache")
            reshape_and_cache(Float32, num_tokens, num_heads, head_size, block_size, x, repeat)
            println("Reshape BF16 -> FP8 KV cache")
            reshape_and_cache(UInt16, num_tokens, num_heads, head_size, block_size, x, repeat)
            println("─────────────────────────────────────────────────────")
            x *= 2
        end
        block_size *= 2
    end
    return 0
end

exit(main(ARGS))
