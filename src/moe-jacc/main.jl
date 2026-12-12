# moe: vLLM's MoE gating softmax followed by top-k expert selection.
# Ported from moe-cuda (block reductions as LANES items per token; moe-omp
# uses one item per token, 14x slower here).
# Usage: julia --project=../jacc-common main.jl <number of tokens> <number of experts> <top K> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const FLT_MAX = floatmax(Float32)

# cub::ArgMax / reference arg_max: larger value, ties to the lower key
@inline function arg_max(ak, av, bk, bv)
    if av > bv
        return ak, av
    elseif av == bv
        return min(ak, bk), av
    else
        return bk, bv
    end
end

# fmaxf(a, b) for non-NaN inputs
@inline fmaxf(a, b) = a > b ? a : b

# cub::BlockReduce over a token's row (256 threads) becomes LANES work items
# per token that write strided partial results to scratch arrays; later passes
# fold a token's LANES partials (served from cache), as in src/softmax-jacc.
const LANES = Int32(32)

@inline function row_max(pm, t)
    m = @inbounds pm[t * LANES + Int32(1)]
    for l in Int32(2):LANES
        @inbounds m = fmaxf(pm[t * LANES + l], m)
    end
    return m
end

@inline function row_sum(ps, t)
    s = 0.0f0
    for l in Int32(1):LANES
        @inbounds s += ps[t * LANES + l]
    end
    return s
end

@inline function partial_max_kernel(i, input, pm, num_cols::Int32)
    t, l = divrem((i - 1) % Int32, LANES)
    off = t * num_cols
    threadData = -FLT_MAX
    for ii in l:LANES:(num_cols - Int32(1))
        @inbounds threadData = fmaxf(input[off + ii + Int32(1)], threadData)
    end
    @inbounds pm[i] = threadData
    return nothing
end

@inline function partial_sum_kernel(i, input, pm, ps, num_cols::Int32)
    t, l = divrem((i - 1) % Int32, LANES)
    off = t * num_cols
    float_max = row_max(pm, t)
    threadData = 0.0f0
    for ii in l:LANES:(num_cols - Int32(1))
        @inbounds threadData += exp(input[off + ii + Int32(1)] - float_max)
    end
    @inbounds ps[i] = threadData
    return nothing
end

@inline function normalize_kernel(i, input, output, pm, ps, num_cols::Int32)
    t, l = divrem((i - 1) % Int32, LANES)
    off = t * num_cols
    float_max = row_max(pm, t)
    normalizing_factor = 1.0f0 / row_sum(ps, t)
    for ii in l:LANES:(num_cols - Int32(1))
        @inbounds output[off + ii + Int32(1)] = exp(input[off + ii + Int32(1)] - float_max) * normalizing_factor
    end
    return nothing
end

# cub::BlockReduce with cub::ArgMax: per k_idx, LANES items per token write
# partial (key, value) pairs, then one item per token folds them (argmax with
# ties to the lower key gives the same winner in any order).
@inline function partial_argmax_kernel(i, inputs, indices, pk, pv, num_experts::Int32, k::Int32, k_idx::Int32)
    token, l = divrem((i - 1) % Int32, LANES)
    off = token * num_experts
    bk, bv = Int32(0), -1.0f0  # This is OK because inputs are probabilities
    for expert in l:LANES:(num_experts - Int32(1))
        ik, iv = expert, @inbounds(inputs[off + expert + Int32(1)])
        for prior_k in Int32(0):(k_idx - Int32(1))
            if @inbounds(indices[k * token + prior_k + Int32(1)]) == expert
                ik, iv = bk, bv
            end
        end
        bk, bv = arg_max(ik, iv, bk, bv)
    end
    @inbounds pk[i] = bk
    @inbounds pv[i] = bv
    return nothing
end

@inline function topk_fold_kernel(t, pk, pv, output, indices, source_rows, num_tokens::Int32,
                                  num_experts::Int32, k::Int32, k_idx::Int32, start_expert::Int32, end_expert::Int32)
    token = (t - 1) % Int32
    base = token * LANES
    bk, bv = @inbounds pk[base + Int32(1)], pv[base + Int32(1)]
    for l in Int32(2):LANES
        bk, bv = arg_max(@inbounds(pk[base + l]), @inbounds(pv[base + l]), bk, bv)
    end
    node_uses_expert = bk >= start_expert && bk < end_expert
    idx = k * token + k_idx + Int32(1)
    @inbounds output[idx] = bv
    @inbounds indices[idx] = node_uses_expert ? (bk - start_expert) : num_experts
    @inbounds source_rows[idx] = k_idx * num_tokens + token
    return nothing
end

function moeSoftmax_reference(input, output, num_tokens, num_cols)
    for token in 0:(num_tokens - 1)
        off = token * num_cols
        threadData = -FLT_MAX
        for ii in 1:num_cols
            threadData = fmaxf(input[off + ii], threadData)
        end
        float_max = threadData
        s = 0.0f0
        for ii in 1:num_cols
            s += expf(input[off + ii] - float_max)
        end
        normalizing_factor = 1.0f0 / s
        for ii in 1:num_cols
            output[off + ii] = expf(input[off + ii] - float_max) * normalizing_factor
        end
    end
end

expf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)

function moeTopK_reference(inputs, weights, indices, source_rows, num_tokens, num_experts, K,
                           start_expert, end_expert)
    for token in 0:(num_tokens - 1)
        off = token * num_experts
        for k_idx in 0:(K - 1)
            bk, bv = Int32(0), -1.0f0
            for expert in 0:(num_experts - 1)
                ik, iv = Int32(expert), inputs[off + expert + 1]
                for prior_k in 0:(k_idx - 1)
                    if indices[K * token + prior_k + 1] == expert
                        ik, iv = bk, bv
                    end
                end
                bk, bv = arg_max(ik, iv, bk, bv)
            end
            node_uses_expert = bk >= start_expert && bk < end_expert
            idx = token * K + k_idx + 1
            weights[idx] = bv
            indices[idx] = node_uses_expert ? (bk - start_expert) : num_experts
            @assert indices[idx] >= 0
            source_rows[idx] = k_idx * num_tokens + token
        end
    end
end

function topk_softmax(num_tokens, num_experts, topk, repeat)
    index_size = num_tokens * topk
    output_size = num_tokens * num_experts

    topk_weights = Vector{Float32}(undef, index_size)
    topk_indices = Vector{Int32}(undef, index_size)
    token_expert_indices = Vector{Int32}(undef, index_size)
    gating_output = Vector{Float32}(undef, output_size)
    softmax_workspace = Vector{Float32}(undef, output_size)
    topk_weights_ref = Vector{Float32}(undef, index_size)
    topk_indices_ref = Vector{Int32}(undef, index_size)
    token_expert_indices_ref = Vector{Int32}(undef, index_size)

    gen = MT19937(19937)
    for i in 1:output_size
        gating_output[i] = uniform_int(gen, -100000, 100000)
    end
    for i in 0:(topk - 1), j in 0:(num_tokens - 1)
        topk_indices_ref[i * num_tokens + j + 1] =
            topk_indices[i * num_tokens + j + 1] = abs(uniform_int(gen, -100000, 100000)) % num_experts
    end

    moeSoftmax_reference(gating_output, softmax_workspace, num_tokens, num_experts)
    moeTopK_reference(softmax_workspace, topk_weights_ref, topk_indices_ref, token_expert_indices_ref,
                      num_tokens, num_experts, topk, 0, num_experts)

    d_topk_weights = JACC.array(Float32, index_size)
    d_topk_indices = JACC.array(topk_indices)
    d_token_expert_indices = JACC.array(Int32, index_size)
    d_gating_output = JACC.array(gating_output)
    d_softmax_workspace = JACC.array(Float32, output_size)

    nt, ne, k = Int32(num_tokens), Int32(num_experts), Int32(topk)
    np = num_tokens * Int(LANES)
    pm = JACC.array(Float32, np)
    ps = JACC.array(Float32, np)
    pk = JACC.array(Int32, np)
    pv = JACC.array(Float32, np)
    run = () -> begin
        JACC.parallel_for(range = np, f = partial_max_kernel,
                          args = (d_gating_output, pm, ne), sync = false, shmem_size = 0)
        JACC.parallel_for(range = np, f = partial_sum_kernel,
                          args = (d_gating_output, pm, ps, ne), sync = false, shmem_size = 0)
        JACC.parallel_for(range = np, f = normalize_kernel,
                          args = (d_gating_output, d_softmax_workspace, pm, ps, ne), sync = false, shmem_size = 0)
        for k_idx in Int32(0):(k - Int32(1))
            JACC.parallel_for(range = np, f = partial_argmax_kernel,
                              args = (d_softmax_workspace, d_topk_indices, pk, pv, ne, k, k_idx),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = num_tokens, f = topk_fold_kernel,
                              args = (pk, pv, d_topk_weights, d_topk_indices, d_token_expert_indices,
                                      nt, ne, k, k_idx, Int32(0), ne), sync = false, shmem_size = 0, threads = 256)
        end
    end
    run()

    copyto!(topk_weights, d_topk_weights)
    copyto!(topk_indices, d_topk_indices)
    copyto!(token_expert_indices, d_token_expert_indices)

    error = topk_indices == topk_indices_ref ? 0 : 1
    error += token_expert_indices == token_expert_indices_ref ? 0 : 1
    for i in 1:index_size
        if abs(topk_weights[i] - topk_weights_ref[i]) > 1.0f-3
            error = 1
            break
        end
    end
    println(error != 0 ? "FAIL" : "PASS")

    t = elapsed_ns() do
        for i in 1:repeat
            run()
        end
    end
    @printf("Average execution time of kernels: %f (us)\n", (t * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <number of tokens> <number of experts> <top K> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_tokens, num_experts, topk, repeat = parse.(Int, args)
    topk_softmax(num_tokens, num_experts, topk, repeat)
end

main(ARGS)
