# attentionMergeState: merge prefix/suffix attention states (FP32, FP16, BF16).
# Ported from attentionMergeState-cuda (128-bit packed loads per work item).
# Usage: julia --project=../jacc-common main.jl <number of tokens> <number of heads> <head size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# bfloat16 stored as UInt16 (__float2bfloat16: round to nearest even)
@inline bf2f(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
@inline function f2bf(x::Float32)
    u = reinterpret(UInt32, x)
    isnan(x) && return UInt16(0x7fc0)
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

@inline to_float(u::Float32) = u
@inline to_float(u::Float16) = Float32(u)
@inline to_float(u::UInt16) = bf2f(u)
@inline from_float(::Type{Float32}, s::Float32) = s
@inline from_float(::Type{Float16}, s::Float32) = Float16(s)
@inline from_float(::Type{UInt16}, s::Float32) = f2bf(s)

@inline function xorshift32(state::UInt32)
    state ⊻= state << 13
    state ⊻= state >> 17
    state ⊻= state << 5
    return state
end

@inline function uniform_fill_kernel(i, data::AbstractVector{T}, low, high, seed) where {T}
    idx = UInt64(i - 1)
    rng = seed ⊻ (idx % UInt32)
    r = xorshift32(rng)
    u = Float32(r >> 8) * Float32(0x1.0p-24)
    v = muladd(high - low, u, low)
    @inbounds data[i] = from_float(T, v)
    return nothing
end

@inline function merge_attn_states_kernel(i, output::AbstractVector{NTuple{P, VecElement{T}}},
        prefix_output, suffix_output, lse, prefix_lse, suffix_lse,
        num_heads::UInt32, head_size::UInt32) where {P, T}
    pack_size = UInt32(P)
    threads_per_head = Core.Intrinsics.udiv_int(head_size, pack_size)
    global_idx = (i - 1) % UInt32
    token_head_idx = Core.Intrinsics.udiv_int(global_idx, threads_per_head)
    pack_idx = Core.Intrinsics.urem_int(global_idx, threads_per_head)
    pack_offset = pack_idx * pack_size

    lse_offset = token_head_idx  # token_idx * num_heads + head_idx
    head_pack = lse_offset * threads_per_head  # head_offset / pack_size

    @inbounds begin
        p_lse = prefix_lse[lse_offset + 1]
        s_lse = suffix_lse[lse_offset + 1]
        p_lse = isinf(p_lse) ? -Inf32 : p_lse
        s_lse = isinf(s_lse) ? -Inf32 : s_lse

        max_lse = max(p_lse, s_lse)
        p_lse = p_lse - max_lse
        s_lse = s_lse - max_lse
        p_se = exp(p_lse)
        s_se = exp(s_lse)
        out_se = p_se + s_se
        p_scale = p_se / out_se
        s_scale = s_se / out_se

        if pack_offset < head_size
            p_out_pack = prefix_output[head_pack + pack_idx + 1]
            s_out_pack = suffix_output[head_pack + pack_idx + 1]
            o_out_pack = ntuple(Val(P)) do k
                p_out_f = to_float(p_out_pack[k].value)
                s_out_f = to_float(s_out_pack[k].value)
                VecElement(from_float(T, muladd(p_out_f, p_scale, s_out_f * s_scale)))
            end
            output[head_pack + pack_idx + 1] = o_out_pack
        end
        if pack_idx == 0
            lse[lse_offset + 1] = log(out_se) + max_lse
        end
    end
    return nothing
end

# reference.h (serial loop order; outer token loop threaded)
function reference(output::Vector{T}, prefix_output, suffix_output, lse, prefix_lse, suffix_lse,
                   num_tokens, num_heads, head_size) where {T}
    Threads.@threads for t in 0:num_tokens-1
        for h in 0:num_heads-1
            lse_idx = t * num_heads + h
            p_lse = prefix_lse[lse_idx + 1]
            s_lse = suffix_lse[lse_idx + 1]
            p_lse == Inf32 && (p_lse = -Inf32)
            s_lse == Inf32 && (s_lse = -Inf32)
            max_lse = max(p_lse, s_lse)
            p_exp = exp(p_lse - max_lse)
            s_exp = exp(s_lse - max_lse)
            out_se = p_exp + s_exp
            lse[lse_idx + 1] = log(out_se) + max_lse
            p_scale = p_exp / out_se
            s_scale = s_exp / out_se
            base = t * num_heads * head_size + h * head_size
            for d in 0:head_size-1
                s = to_float(prefix_output[base + d + 1]) * p_scale +
                    to_float(suffix_output[base + d + 1]) * s_scale
                output[base + d + 1] = from_float(T, s)
            end
        end
    end
end

function merge_attn_states_launcher(::Type{T}, repeat, num_tokens, num_heads, head_size) where {T}
    output_size = num_tokens * num_heads * head_size
    lse_size = num_tokens * num_heads

    h_prefix_output = Vector{T}(undef, output_size); h_suffix_output = similar(h_prefix_output)
    h_output = similar(h_prefix_output); r_output = similar(h_prefix_output)
    h_prefix_lse = Vector{Float32}(undef, lse_size); h_suffix_lse = similar(h_prefix_lse)
    h_lse = similar(h_prefix_lse); r_lse = similar(h_prefix_lse)

    d_prefix_output = JACC.array(T, output_size)
    d_suffix_output = JACC.array(T, output_size)
    d_output = JACC.array(T, output_size)
    d_prefix_lse = JACC.array(Float32, lse_size)
    d_suffix_lse = JACC.array(Float32, lse_size)
    d_lse = JACC.array(Float32, lse_size)

    threads = 256
    scale = 1.0f0 / sqrt(Float32(head_size))
    seed = UInt32(1234)
    for (d, n) in ((d_prefix_output, output_size), (d_suffix_output, output_size),
                   (d_prefix_lse, lse_size), (d_suffix_lse, lse_size))
        JACC.parallel_for(range = n, f = uniform_fill_kernel, args = (d, -scale, scale, seed),
                          threads = threads, shmem_size = 0)
    end
    copyto!(h_prefix_output, d_prefix_output)
    copyto!(h_suffix_output, d_suffix_output)
    copyto!(h_prefix_lse, d_prefix_lse)
    copyto!(h_suffix_lse, d_suffix_lse)

    reference(r_output, h_prefix_output, h_suffix_output, r_lse, h_prefix_lse, h_suffix_lse,
              num_tokens, num_heads, head_size)

    pack_size = 16 ÷ sizeof(T)
    if head_size % pack_size != 0
        @printf("headsize must be multiple of pack_size %d\n", pack_size)
        return
    end
    threads_per_head = head_size ÷ pack_size
    total_threads = num_tokens * num_heads * threads_per_head
    # global_idx is computed in UInt32 in the kernel
    @assert total_threads <= typemax(UInt32)

    PT = NTuple{pack_size, VecElement{T}}
    o = reinterpret(PT, d_output)
    p = reinterpret(PT, d_prefix_output)
    s = reinterpret(PT, d_suffix_output)
    launch() = JACC.parallel_for(range = total_threads, f = merge_attn_states_kernel,
        args = (o, p, s, d_lse, d_prefix_lse, d_suffix_lse, UInt32(num_heads), UInt32(head_size)),
        threads = 128, sync = false, shmem_size = 0)

    # warmup
    for _ in 1:100
        launch()
    end
    copyto!(h_output, d_output)
    copyto!(h_lse, d_lse)

    ok = true
    for i in 1:output_size
        if abs(to_float(h_output[i]) - to_float(r_output[i])) > 1.0f-3
            ok = false
            break
        end
    end
    for i in 1:lse_size
        if abs(h_lse[i] - r_lse[i]) > 1.0f-3
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of the kernel: %f (us)\n", (t * 1.0f-3) / repeat)

    foreach(finalize, (d_prefix_output, d_suffix_output, d_output, d_prefix_lse, d_suffix_lse, d_lse))
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <number of tokens> <number of heads> <head size>\n", PROGRAM_FILE)
        exit(1)
    end
    num_tokens = parse(Int, args[1])
    num_heads = parse(Int, args[2])
    head_size = parse(Int, args[3])
    repeat = parse(Int, args[4])

    @printf("\n#tokens %d, #heads %d, head dimension %d\n", num_tokens, num_heads, head_size)
    print("output dtype FP32: ")
    merge_attn_states_launcher(Float32, repeat, num_tokens, num_heads, head_size)
    print("output dtype FP16: ")
    merge_attn_states_launcher(Float16, repeat, num_tokens, num_heads, head_size)
    print("output dtype BF16: ")
    merge_attn_states_launcher(UInt16, repeat, num_tokens, num_heads, head_size)
    println("----------------------------------------------------")
end

main(ARGS)
