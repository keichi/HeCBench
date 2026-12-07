# logprob: log probability of the next token (log softmax of logits) per
# step, accumulated over each sequence. Ported from logprob-omp; output text
# follows logprob-cuda.
# Usage: julia --project=../jacc-common main.jl <max_seq_len> <batch_size> <vocab_size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The original reduces each (batch, step) row of logits across a block
# (blockReduceMax/Sum: warp shuffles + shared memory). Without block
# cooperation: LANES work items per row stride over the row (coalesced) and
# write partial max (then partial sum of exp) to scratch; one item per row
# folds the partials. The CUDA build uses -use_fast_math: @fastmath kernels.
const LANES = Int32(256)
const MAX_T_VAL = floatmax(Float32)

@inline active(lengths, bidx, step) = @inbounds step < lengths[bidx + Int32(1)] - Int32(1)

@inline @fastmath function partial_max_kernel(i, pm, logits, lengths, max_len::Int32,
                                              vocab_size::Int32, vpad::Int32)
    row, l = divrem((i - 1) % Int32, LANES)
    bidx, step = divrem(row, max_len - Int32(1))
    active(lengths, bidx, step) || return nothing
    base = (bidx * max_len + step) * vpad
    m = -MAX_T_VAL
    for k in l:LANES:(vocab_size - Int32(1))
        @inbounds m = max(m, logits[base + k + Int32(1)])
    end
    @inbounds pm[i] = m
    return nothing
end

@inline @fastmath function row_max_kernel(row, rmax, pm, lengths, max_len::Int32)
    bidx, step = divrem((row - 1) % Int32, max_len - Int32(1))
    active(lengths, bidx, step) || return nothing
    b = (row - 1) % Int32 * LANES
    m = -MAX_T_VAL
    for l in Int32(1):LANES
        @inbounds m = max(m, pm[b + l])
    end
    @inbounds rmax[row] = m
    return nothing
end

@inline @fastmath function partial_sum_kernel(i, ps, rmax, logits, lengths, max_len::Int32,
                                              vocab_size::Int32, vpad::Int32)
    row, l = divrem((i - 1) % Int32, LANES)
    bidx, step = divrem(row, max_len - Int32(1))
    active(lengths, bidx, step) || return nothing
    base = (bidx * max_len + step) * vpad
    @inbounds m = rmax[row + Int32(1)]
    s = 0.0f0
    for k in l:LANES:(vocab_size - Int32(1))
        @inbounds s += exp(logits[base + k + Int32(1)] - m)
    end
    @inbounds ps[i] = s
    return nothing
end

@inline @fastmath function log_probs_kernel(row, log_probs, ps, rmax, logits, ids, lengths,
                                            max_len::Int32, vpad::Int32)
    r = (row - 1) % Int32
    bidx, step = divrem(r, max_len - Int32(1))
    active(lengths, bidx, step) || return nothing
    s = 0.0f0
    for l in Int32(1):LANES
        @inbounds s += ps[r * LANES + l]
    end
    base = (bidx * max_len + step) * vpad
    token_idx = step + Int32(1) + bidx * max_len
    # idx = step + bidx * (max_input_length - 1) == r
    @inbounds log_probs[row] = logits[base + ids[token_idx + Int32(1)] + Int32(1)] - rmax[row] - log(s + 1.0f-9)
    return nothing
end

@inline function accumulate_kernel(b, cum_log_probs, log_probs, lengths, max_len::Int32)
    base = (b - 1) % Int32 * (max_len - Int32(1))
    accum = 0.0f0
    @inbounds len = lengths[b]
    for step in Int32(1):(len - Int32(1))
        @inbounds accum += log_probs[base + step]
    end
    @inbounds cum_log_probs[b] = accum
    return nothing
end

function kernels!(d, max_len::Int32, batch_size::Int32, vocab_size::Int32, vpad::Int32)
    rows = Int(batch_size) * (Int(max_len) - 1)
    JACC.parallel_for(range = rows * Int(LANES), f = partial_max_kernel,
                      args = (d.pm, d.logits, d.lengths, max_len, vocab_size, vpad), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows, f = row_max_kernel,
                      args = (d.rmax, d.pm, d.lengths, max_len), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows * Int(LANES), f = partial_sum_kernel,
                      args = (d.ps, d.rmax, d.logits, d.lengths, max_len, vocab_size, vpad), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows, f = log_probs_kernel,
                      args = (d.log_probs, d.ps, d.rmax, d.logits, d.ids, d.lengths, max_len, vpad), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(batch_size), f = accumulate_kernel,
                      args = (d.cum_log_probs, d.log_probs, d.lengths, max_len), sync = false, shmem_size = 0)
end

# log_probs_cpu (reference.h); the CUDA build has no -fopenmp, so its omp
# loops run serially. Steps are independent: threads over steps, then the
# accumulation in the original order.
function log_probs_cpu!(log_probs, logits, ids, lengths, max_len, batch_size, vocab_size, vpad, cum_log_probs)
    for bidx in 0:(batch_size - 1)
        Threads.@threads for step in 0:(lengths[bidx + 1] - 2)
            base = step * vpad + bidx * max_len * vpad
            max_val = -MAX_T_VAL
            for i in 1:vocab_size
                max_val = max(max_val, logits[base + i])
            end
            sum_exp = 0.0f0
            for i in 1:vocab_size
                sum_exp += exp(logits[base + i] - max_val)
            end
            idx = step + bidx * (max_len - 1)
            token_idx = step + 1 + bidx * max_len
            log_probs[idx + 1] = logits[base + ids[token_idx + 1] + 1] - max_val - log(sum_exp + 1.0f-9)
        end
        accum = 0.0f0
        for step in 0:(lengths[bidx + 1] - 2)
            accum += log_probs[step + bidx * (max_len - 1) + 1]
        end
        cum_log_probs[bidx + 1] = accum
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <maximum sequence length> <batch size> <vocabulary size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    max_length, batch_size, vocab_size, repeat = parse.(Int, args)
    vpad = (vocab_size + 31) ÷ 32 * 32
    logits_size = batch_size * max_length * vpad
    log_probs_size = batch_size * (max_length - 1)

    g = MinStdRand0(123)
    h_logits = Vector{Float32}(undef, logits_size)
    for i in 1:logits_size
        h_logits[i] = uniform_float(g, -6.0f0, 6.0f0)
    end

    r = CRand(123)
    h_lengths = fill(Int32(max_length), batch_size)
    h_ids = Int32[crand(r) % Int32(vocab_size) for _ in 1:(batch_size * max_length)]

    rows = log_probs_size
    d = (logits = JACC.array(h_logits), lengths = JACC.array(h_lengths), ids = JACC.array(h_ids),
         log_probs = JACC.zeros(Float32, log_probs_size), cum_log_probs = JACC.zeros(Float32, batch_size),
         pm = JACC.zeros(Float32, rows * Int(LANES)), ps = JACC.zeros(Float32, rows * Int(LANES)),
         rmax = JACC.zeros(Float32, rows))
    a = Int32.((max_length, batch_size, vocab_size, vpad))

    # warmup and verify
    kernels!(d, a...)

    h_log_probs_ref = zeros(Float32, log_probs_size)
    h_cum_log_probs_ref = zeros(Float32, batch_size)
    log_probs_cpu!(h_log_probs_ref, h_logits, h_ids, h_lengths, max_length, batch_size, vocab_size, vpad, h_cum_log_probs_ref)

    h_log_probs = Array(d.log_probs)
    h_cum_log_probs = Array(d.cum_log_probs)
    error = false
    for i in 1:log_probs_size
        if abs(h_log_probs[i] - h_log_probs_ref[i]) > 1.0f-3
            @printf("log_probs: @%d %f != %f\n", i - 1, h_log_probs[i], h_log_probs_ref[i])
            error = true
            break
        end
    end
    for i in 1:batch_size
        # relax error bound
        if abs(h_cum_log_probs[i] - h_cum_log_probs_ref[i]) > 1.0f-1
            error = true
            @printf("cum_log_probs: @%d %f != %f\n", i - 1, h_cum_log_probs[i], h_cum_log_probs_ref[i])
        end
    end
    println(error ? "FAIL" : "PASS")

    t = elapsed_ns() do
        for _ in 1:repeat
            kernels!(d, a...)
        end
    end
    @printf("Average execution time of kernels: %f (us)\n", Float32(t * 1.0f-3) / repeat)
end

main(ARGS)
