# scel: sigmoid cross entropy with logits, one mean per row. Ported from scel-cuda.
# Usage: julia --project=../jacc-common main.jl <outer size> <inner size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GPU_NUM_THREADS = Int32(256)

# reference.h helpers; ex/lg are exp/log (host) or their fast versions (the
# device code is built with -use_fast_math).
@inline ge0(lgt) = Float32(lgt >= 0.0f0)

@inline sigmoid_xent_forward(lgt, tgt, ex, lg) =
    lgt * (tgt - ge0(lgt)) - lg(1.0f0 + ex(lgt - 2.0f0 * lgt * ge0(lgt)))

@inline sigmoid_partition(lgt, ex, lg) =
    lgt * ge0(lgt) + lg(1.0f0 + ex(lgt - 2.0f0 * lgt * ge0(lgt)))

@inline sigmoid_xent_forward_with_log_d_trick(lgt, tgt, ex, lg) =
    (2.0f0 * tgt - 1.0f0) * (lgt - sigmoid_partition(lgt, ex, lg))

@inline unjoined_sigmoid_xent_forward(lgt, tgt, ex, lg) =
    lgt * tgt + (tgt - 1.0f0) * lgt * ge0(lgt) -
    (1.0f0 - tgt) * lg(1.0f0 + ex(lgt - 2.0f0 * lgt * ge0(lgt)))

@inline function xent(lgt, tgt, log_D_trick, unjoined_lr_loss, ex, lg)
    if unjoined_lr_loss
        return unjoined_sigmoid_xent_forward(lgt, tgt, ex, lg)
    else
        return log_D_trick ? sigmoid_xent_forward_with_log_d_trick(lgt, tgt, ex, lg) :
                             sigmoid_xent_forward(lgt, tgt, ex, lg)
    end
end

# cub::BlockReduce over 256 threads per row becomes two launches: one item per
# (row, thread) sums its strided elements into a partial, then one item per row
# sums the 256 partials.
@inline function partial_kernel(i, inner_size::Int32, log_D_trick::Bool, unjoined_lr_loss::Bool,
                                logits, targets, partial)
    row, t = divrem((i - 1) % Int32, GPU_NUM_THREADS)
    last_idx = (row + Int32(1)) * inner_size
    value = 0.0f0
    in_idx = row * inner_size + t
    while in_idx < last_idx
        @inbounds lgt = logits[in_idx + 1]
        @inbounds tgt = targets[in_idx + 1]
        value += xent(lgt, tgt, log_D_trick, unjoined_lr_loss,
                      Base.FastMath.exp_fast, Base.FastMath.log_fast)
        in_idx += GPU_NUM_THREADS
    end
    @inbounds partial[i] = value
    return nothing
end

@inline function finish_kernel(i, inner_size::Int32, partial, out)
    base = (i - 1) * Int(GPU_NUM_THREADS)
    sum = 0.0f0
    for t in 1:Int(GPU_NUM_THREADS)
        @inbounds sum += partial[base + t]
    end
    @inbounds out[i] = -sum / inner_size
    return nothing
end

function reference(outer_size, inner_size, log_D_trick, unjoined_lr_loss, logits, targets, out)
    for i in 0:outer_size-1
        value = 0.0f0
        for in_idx in i*inner_size:(i+1)*inner_size-1
            value += xent(logits[in_idx+1], targets[in_idx+1], log_D_trick, unjoined_lr_loss, exp, log)
        end
        out[i+1] = -value / inner_size
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <outer size> <inner_size> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    outer_size = parse(Int32, args[1])
    inner_size = parse(Int32, args[2])
    repeat = parse(Int, args[3])

    input_size = (outer_size + 1) * inner_size
    output_size = outer_size

    generator = MinStdRand0(123)
    distribution = NormalFloat()
    h_logits = Vector{Float32}(undef, input_size)
    h_targets = Vector{Float32}(undef, input_size)
    for i in 1:input_size
        h_logits[i] = distribution(generator)
        h_targets[i] = distribution(generator) + 1.0f0
    end
    h_out = Vector{Float32}(undef, output_size)
    r_out = Vector{Float32}(undef, output_size)

    d_logits = JACC.array(h_logits)
    d_targets = JACC.array(h_targets)
    d_out = JACC.array(Float32, Int(output_size))
    d_partial = JACC.array(Float32, Int(output_size) * Int(GPU_NUM_THREADS))

    run!(logD_trick, unjoined) = begin
        JACC.parallel_for(range = Int(outer_size) * Int(GPU_NUM_THREADS), f = partial_kernel,
            args = (inner_size, logD_trick, unjoined, d_logits, d_targets, d_partial),
            threads = Int(GPU_NUM_THREADS), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(outer_size), f = finish_kernel,
            args = (inner_size, d_partial, d_out), sync = false, shmem_size = 0)
    end

    ok = true
    for unjoined_lr_loss in (false, true)
        logD = unjoined_lr_loss ? 0 : 1
        for logD_trick in (false, true)[1:logD+1]
            run!(logD_trick, unjoined_lr_loss)  # JIT warm-up (not in the original)
            time = elapsed_ns() do
                for i in 1:repeat
                    run!(logD_trick, unjoined_lr_loss)
                end
            end
            @printf("Average execution time of SigmoidCrossEntropyWithLogits kernel: %f (us)\n",
                    (time * 1.0f-3) / repeat)

            copyto!(h_out, d_out)
            reference(outer_size, inner_size, logD_trick, unjoined_lr_loss, h_logits, h_targets, r_out)
            for i in 1:output_size
                if abs(r_out[i] - h_out[i]) > 1.0f-3
                    ok = false
                    break
                end
            end
        end
    end

    println(ok ? "PASS" : "FAIL")
    return 0
end

exit(main(ARGS))
