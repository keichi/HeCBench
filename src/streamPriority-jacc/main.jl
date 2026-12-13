# streamPriority: an ML-training-like loop (forward, backward, SGD on a
# "training" stream, data prefetch on a "background" stream), on the default
# stream and on two streams. Ported from streamPriority-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# kernel and host reference share these per-element bodies
@inline alt(iter, i) = isodd(iter + i) ? -1.0f0 : 1.0f0

@inline function forward_elem(x::Float32, i::Int32, scale::Float32)
    v = x * scale
    for iter in Int32(0):Int32(255)
        v = v + alt(iter, i)
    end
    return sin(v)
end

@inline function backward_elem(f::Float32, g::Float32, i::Int32)
    for iter in Int32(0):Int32(255)
        g = g + (isodd(iter + i) ? f : -f)
    end
    return sin(g) / cos(g)
end

@inline function prefetch_elem(i::Int32, batch_id::Int32)
    v = Float32(i + batch_id)
    for iter in Int32(0):Int32(255)
        v = v + alt(iter, i)
    end
    return v
end

@inline function forward_pass_kernel(i, in, out, scale)
    @inbounds out[i] = forward_elem(in[i], (i - 1) % Int32, scale)
    return nothing
end

@inline function backward_pass_kernel(i, fwd_out, grad_in, grad_out)
    @inbounds grad_out[i] = backward_elem(fwd_out[i], grad_in[i], (i - 1) % Int32)
    return nothing
end

@inline function data_prefetch_kernel(i, buf, batch_id)
    @inbounds buf[i] = prefetch_elem((i - 1) % Int32, batch_id)
    return nothing
end

@inline function sgd_update_kernel(i, weights, grads, lr)
    @inbounds weights[i] -= lr * grads[i]
    return nothing
end

# Host reference: the original's OpenMP loops (Julia's Float32 sin/cos; 1e-3 tolerance)
function reference!(prefetch_buf, act, grad_in, grad_out, weights, N, batches)
    for b in 0:batches-1
        Threads.@threads for i in 1:N
            @inbounds act[i] = forward_elem(prefetch_buf[i], Int32(i - 1), 1.0f0)
        end
        Threads.@threads for i in 1:N
            @inbounds grad_out[i] = backward_elem(act[i], grad_in[i], Int32(i - 1))
        end
        Threads.@threads for i in 1:N
            @inbounds weights[i] -= 0.01f0 * grad_out[i]
        end
        Threads.@threads for i in 1:N
            @inbounds prefetch_buf[i] = prefetch_elem(Int32(i - 1), Int32(b + 1))
        end
    end
end

launch(N, f, args, stream) =
    JACC.parallel_for(range = N, f = f, args = args, stream = stream, sync = false, shmem_size = 0)

function run_default!(d, N, batches)
    for b in 0:batches-1
        JACC.parallel_for(range = N, f = forward_pass_kernel, args = (d.prefetch, d.act, 1.0f0), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = backward_pass_kernel, args = (d.act, d.grad_in, d.grad_out), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = sgd_update_kernel, args = (d.weights, d.grad_out, 0.01f0), sync = false, shmem_size = 0)
        JACC.parallel_for(range = N, f = data_prefetch_kernel, args = (d.prefetch, Int32(b + 1)), sync = false, shmem_size = 0)
    end
    JACC.synchronize()
end

# JACC has no events: cudaStreamWaitEvent becomes a host synchronize of the
# recording stream (forward must finish before prefetch overwrites its
# input; prefetch must finish before the next forward reads it).
function run_streams!(d, N, batches, s_train, s_prefetch)
    for b in 0:batches-1
        JACC.synchronize(stream = s_prefetch)  # wait fetch_done
        launch(N, forward_pass_kernel, (d.prefetch, d.act, 1.0f0), s_train)
        JACC.synchronize(stream = s_train)     # wait fwd_done
        launch(N, backward_pass_kernel, (d.act, d.grad_in, d.grad_out), s_train)
        launch(N, sgd_update_kernel, (d.weights, d.grad_out, 0.01f0), s_train)
        launch(N, data_prefetch_kernel, (d.prefetch, Int32(b + 1)), s_prefetch)
    end
    JACC.synchronize(stream = s_train)
end

function check(d, grad_out)
    grad_out_dev = Array(d.grad_out)
    for i in eachindex(grad_out)
        if abs(grad_out_dev[i] - grad_out[i]) > 1.0f-3
            @printf("@%d: %f %f\n", i - 1, grad_out_dev[i], grad_out[i])
            return false
        end
    end
    return true
end

function reset!(d, N)
    fill!(d.prefetch, 0.0f0)
    copyto!(d.grad_in, ones(Float32, N))
    copyto!(d.weights, ones(Float32, N))
    JACC.synchronize()
end

function use_case_ml_training(batches)
    N = 1 << 24
    s_train = JACC.create_stream()
    s_prefetch = JACC.create_stream()

    prefetch_buf = zeros(Float32, N)
    weights = ones(Float32, N)
    grad_in = ones(Float32, N)
    act = Vector{Float32}(undef, N)
    grad_out = Vector{Float32}(undef, N)

    d = (act = JACC.array(Float32, N), grad_in = JACC.array(Float32, N),
         grad_out = JACC.array(Float32, N), prefetch = JACC.array(Float32, N),
         weights = JACC.array(Float32, N))

    # JIT warm-up of both paths (one batch each), untimed
    reset!(d, N)
    run_default!(d, N, 1)
    run_streams!(d, N, 1, s_train, s_prefetch)
    JACC.synchronize(stream = s_prefetch)
    reset!(d, N)

    reference!(prefetch_buf, act, grad_in, grad_out, weights, N, batches)

    println("Default stream (no priority)")
    JACC.synchronize()
    start = time_ns()
    run_default!(d, N, batches)
    time_default = time_ns() - start
    @printf("%s\n", check(d, grad_out) ? "PASS" : "FAIL")

    println("Priority stream")
    JACC.synchronize(stream = s_prefetch)
    reset!(d, N)
    start = time_ns()
    run_streams!(d, N, batches, s_train, s_prefetch)
    time_pri = time_ns() - start
    JACC.synchronize(stream = s_prefetch)
    @printf("%s\n", check(d, grad_out) ? "PASS" : "FAIL")

    @printf("  Default  streams: %.2f ms\n", time_default * 1e-6)
    @printf("  Priority streams: %.2f ms\n", time_pri * 1e-6)
    finalize(s_train)
    finalize(s_prefetch)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])
    # JACC streams have no priorities: both streams run at the default priority.
    println(stderr, "streamPriority-jacc: JACC streams have no priority; the 'Priority stream' run uses two equal-priority streams and host syncs instead of events")
    lo_pri = hi_pri = 0
    @printf("Stream priority range:  least=%d  greatest=%d\n", lo_pri, hi_pri)
    @printf("(greatest priority = numerically lowest value = %d)\n\n", hi_pri)
    use_case_ml_training(repeat)
    return 0
end

main(ARGS)
