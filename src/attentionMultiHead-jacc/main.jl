# attentionMultiHead: one decoding step of multi-head attention (beam search).
# Ported from attentionMultiHead-cuda (-omp is the same computation).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel runs one block per (candidate, head): threads < n_steps form
# the QK^T dot products, cub::BlockReduce gives the softmax max and sum, and
# threads < dim_per_head form the weighted sum over V. Without block
# cooperation this is two launches: NCH items per (candidate, head, step)
# write strided partial dot products (one item per step was latency-bound,
# 14 us; atomics into one value per step serialised, 6.7 us), then one item
# per output element sums them and forms the softmax and its weighted sum.
const NCH = Int32(8)
# n_steps is a constant (9) in main: the softmax values stay in registers
const N_STEPS = 9

@inline function qk_kernel(i, q, k, n_steps::Int32, qk_col::Int32, nhead::Int32, dp)
    dim_per_head = qk_col ÷ nhead
    bht, c = divrem((i - 1) % Int32, NCH)
    bh, t = divrem(bht, n_steps)
    candidate_id, head_id = divrem(bh, nhead)
    qbase = candidate_id * qk_col + head_id * dim_per_head
    kbase = candidate_id * qk_col * n_steps + head_id * dim_per_head + t * qk_col
    summ = 0.0f0
    for j in c + Int32(1):NCH:dim_per_head
        @inbounds summ += q[qbase + j] * k[kbase + j]
    end
    @inbounds dp[i] = summ
    return nothing
end

@inline function sv_kernel(i, v, dp, v_col::Int32, nhead::Int32,
                           dim_per_head::Int32, scale::Float32, THRESHOLD::Int32, dst)
    n_steps = Int32(N_STEPS)
    candidate_id, c = divrem((i - 1) % Int32, v_col)
    head_id, t = divrem(c, dim_per_head)
    base = (candidate_id * nhead + head_id) * n_steps * NCH
    Base.Cartesian.@nexprs 9 s -> begin
        local_i_s = 0.0f0
        for l in Int32(1):NCH
            @inbounds local_i_s += dp[base + Int32(s - 1) * NCH + l]
        end
        local_i_s *= scale
    end
    # threads >= n_steps contribute -1e-20 to the block max
    max_val = -1.0f-20
    Base.Cartesian.@nexprs 9 s -> (max_val = max(max_val, local_i_s))
    # float < int compares in float (an Int32 compare widened to Float64: 2.4x)
    th = Float32(-THRESHOLD)
    Base.Cartesian.@nexprs 9 s -> (local_o_s = exp(max(local_i_s - max_val, th)))
    s_sum = 0.0f0
    Base.Cartesian.@nexprs 9 s -> (s_sum += local_o_s)
    tid = candidate_id * v_col * n_steps + head_id * dim_per_head + t
    summ = 0.0f0
    Base.Cartesian.@nexprs 9 s -> (@inbounds summ += (local_o_s / s_sum) * v[tid + Int32(s - 1) * v_col + Int32(1)])
    @inbounds dst[i] = summ
    return nothing
end

function mha!(dq, dk, dv, dp, dst, beamsize, n_steps, qk_col, v_col, nhead, scaler, THRESHOLD)
    dim_per_head = qk_col ÷ nhead
    @assert n_steps == N_STEPS
    JACC.parallel_for(range = beamsize * nhead * n_steps * NCH, f = qk_kernel,
                      args = (dq, dk, n_steps, qk_col, nhead, dp),
                      sync = false, shmem_size = 0, threads = 64)
    JACC.parallel_for(range = beamsize * v_col, f = sv_kernel,
                      args = (dv, dp, v_col, nhead, dim_per_head, scaler, THRESHOLD, dst),
                      sync = false, shmem_size = 0, threads = dim_per_head)
end

# reference.h, serial
function mha_reference(q, k, v, beam_size, n_steps, qk_col, v_col, nhead, scale, THRESHOLD, dst)
    dim_per_head = qk_col ÷ nhead
    for candidate_id in 0:beam_size-1, head_id in 0:nhead-1
        sq = [q[candidate_id * qk_col + head_id * dim_per_head + t + 1] for t in 0:dim_per_head-1]
        dp = zeros(Float32, n_steps)
        for t in 0:n_steps-1
            summ = 0.0f0
            k2 = candidate_id * qk_col * n_steps + head_id * dim_per_head + t * qk_col
            for i in 0:dim_per_head-1
                summ += sq[i+1] * k[k2 + i + 1]
            end
            dp[t+1] = summ * scale
        end
        max_val = -1.0f-20
        for t in 1:n_steps
            max_val = max(max_val, dp[t])
        end
        val = 0.0f0
        for t in 1:n_steps
            dp[t] -= max_val
            if dp[t] < -THRESHOLD
                dp[t] = Float32(-THRESHOLD)
            end
            val += exp(dp[t])
        end
        logits = [exp(dp[t]) / val for t in 1:n_steps]
        for t in 0:dim_per_head-1
            summ = 0.0f0
            tid = candidate_id * v_col * n_steps + head_id * dim_per_head + t
            for i in 0:n_steps-1
                summ += logits[i+1] * v[tid + i * v_col + 1]
            end
            dst[candidate_id * v_col + head_id * dim_per_head + t + 1] = summ
        end
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    beamsize = Int32(4)
    nhead = Int32(16)
    dim_feature = nhead * Int32(256)
    n_steps = Int32(9)
    scaler = sqrt(nhead * 1.0f0 / dim_feature)
    qk_col = dim_feature
    v_col = dim_feature
    THRESHOLD = Int32(64)

    q_size = beamsize * dim_feature
    k_size = beamsize * dim_feature * n_steps
    v_size = beamsize * dim_feature * n_steps

    g = CRand(123)
    rf() = Float32(crand(g)) / Float32(2147483647)
    hq = [rf() for _ in 1:q_size]
    hk = [rf() for _ in 1:k_size]
    hv = [rf() for _ in 1:v_size]

    dq = JACC.array(hq)
    dk = JACC.array(hk)
    dv = JACC.array(hv)
    dst = JACC.array(Float32, q_size)
    dp = JACC.array(Float32, beamsize * nhead * n_steps * NCH)

    run!() = mha!(dq, dk, dv, dp, dst, beamsize, n_steps, qk_col, v_col, nhead, scaler, THRESHOLD)
    run!()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            run!()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    h_dst = Array(dst)
    r_dst = zeros(Float32, q_size)
    mha_reference(hq, hk, hv, beamsize, n_steps, qk_col, v_col, nhead, scaler, THRESHOLD, r_dst)

    ok = !any(abs(h_dst[i] - r_dst[i]) > 1.0f-3 for i in 1:q_size)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
