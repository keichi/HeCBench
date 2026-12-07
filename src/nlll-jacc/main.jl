# nlll: forward pass of the negative log-likelihood loss over a minibatch.
# Ported from nlll-cuda. Usage: julia --project=../jacc-common main.jl <minibatch size> <number of classes> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel runs one block of NT threads: thread `tid` accumulates
# frames tid, tid + NT, ... into shared memory, then thread 0 sums the NT
# partials. JACC has no block-shared scratch. Here each of the NT work items
# adds its partial sums to `acc` with atomics, and the last work item to
# finish (counted with an atomic counter) writes the result and resets `acc`
# and the counter for the next launch. One launch, like the original; the
# partials are summed in arrival order instead of thread order (the check is
# a tolerance). FP16 partials are combined in a Float32 `acc`: atomicAdd on
# half serializes under contention here (up to 1.1 ms per launch at NT = 1024
# vs 9 us for Float32). Two launches (partials to scratch, then one work item summing
# them in order) took 1.3-2.8x longer.
@inline function nll_kernel(i, output, total_weight, acc, counter, input, target, weights,
                            size_average::Bool, nframe::Int32, kdim::Int32, ignore_index::Int32, NT::Int32)
    T = eltype(input)
    tid = (i - 1) % Int32
    s = zero(T)
    w = zero(T)
    for f in tid:NT:(nframe - Int32(1))
        @inbounds t = target[f + Int32(1)]
        if t != ignore_index
            @inbounds cur_weight = weights[t + Int32(1)]
            @inbounds s -= input[f * kdim + t + Int32(1)] * cur_weight
            w += cur_weight
        end
    end
    JACC.@atomic acc[1] += Float32(s)
    JACC.@atomic acc[2] += Float32(w)
    # seq_cst atomics: the last item sees every other item's additions
    if JACC.@atomic(counter[1] += Int32(1)) == NT  # `+=` returns the new value
        output_acc = T(JACC.@atomic acc[1])
        total_weight_acc = T(JACC.@atomic acc[2])
        @inbounds total_weight[1] = total_weight_acc
        @inbounds output[1] = size_average ? output_acc / total_weight_acc : output_acc
        JACC.@atomic acc[1] = 0.0f0
        JACC.@atomic acc[2] = 0.0f0
        JACC.@atomic counter[1] = Int32(0)
    end
    return nothing
end

function nll_forward!(d_output, d_total_weight, d_acc, d_counter, d_input, d_target, d_weights,
                      size_average, nframe, kdim, ignore_index, NT)
    JACC.parallel_for(range = Int(NT), f = nll_kernel,
                      args = (d_output, d_total_weight, d_acc, d_counter, d_input, d_target, d_weights,
                              size_average, nframe, kdim, ignore_index, NT),
                      sync = false, threads = Int(NT), shmem_size = 0)
end

# reference.h: FP32 accumulates in double, FP16 in half.
function reference(input::Vector{T}, target, weights, size_average, nframe, kdim, ignore_index) where {T}
    A = T == Float32 ? Float64 : T
    output_acc = zero(A)
    total_weight_acc = zero(A)
    for i in 0:(nframe - 1)
        t = target[i + 1]
        if t != ignore_index
            cur_weight = A(weights[t + 1])
            output_acc -= A(input[i * kdim + t + 1]) * cur_weight
            total_weight_acc += cur_weight
        end
    end
    total_weight = T(total_weight_acc)
    output = size_average ? T(output_acc / total_weight_acc) : T(output_acc)
    return output, total_weight
end

nll_tolerance(::Type{T}, r) where {T} = T == Float32 ? 1.0f-4 + 1.0f-2 * abs(r) : 1.0f0

function nll_results_match(::Type{T}, output, total_weight, ref_output, ref_total_weight) where {T}
    ho, ro = Float32(output), Float32(ref_output)
    hw, rw = Float32(total_weight), Float32(ref_total_weight)
    if abs(ho - ro) > nll_tolerance(T, ro) || abs(hw - rw) > nll_tolerance(T, rw)
        @printf("%f %f %f %f\n", ho, ro, hw, rw)
        return false
    end
    return true
end

function eval_nll(::Type{T}, NT, nframe, kdim, size_average, ignore_index,
                  r_output, r_total_weight, h_input, h_weights, h_target, repeat) where {T}
    d_input = JACC.array(h_input)
    d_weights = JACC.array(h_weights)
    d_target = JACC.array(h_target)
    d_total_weight = JACC.zeros(T, 1)
    d_output = JACC.zeros(T, 1)
    d_acc = JACC.zeros(Float32, 2)
    d_counter = JACC.zeros(Int32, 1)
    args = (d_output, d_total_weight, d_acc, d_counter, d_input, d_target, d_weights,
            size_average, Int32(nframe), Int32(kdim), Int32(ignore_index), Int32(NT))

    nll_forward!(args...)  # JIT warm-up (the CUDA version times its first launch)
    t = elapsed_ns() do
        for _ in 1:repeat
            nll_forward!(args...)
        end
    end
    @printf("\nThread block size: %d\n", NT)
    @printf("Average execution time of nll loss forward kernel: %f (us)\n", (t * 1.0f-3) / repeat)

    h_output = Array(d_output)[1]
    h_total_weight = Array(d_total_weight)[1]
    ok = nll_results_match(T, h_output, h_total_weight, r_output, r_total_weight)
    println(ok ? "PASS" : "FAIL")
end

function driver(::Type{T}, args) where {T}
    nframe = parse(Int, args[1])
    n_classes = parse(Int, args[2])
    repeat = parse(Int, args[3])

    input_size = nframe * n_classes
    g = MinStdRand0(123)
    h_input = Vector{T}(undef, input_size)
    h_weights = Vector{T}(undef, nframe)
    h_target = Vector{Int32}(undef, nframe)
    for i in 1:input_size
        h_input[i] = T(uniform_float(g, -1.0f0, 1.0f0))
    end
    for i in 1:nframe
        h_weights[i] = T(uniform_float(g, -1.0f0, 1.0f0))
    end
    for i in 1:nframe
        h_target[i] = uniform_int(g, 0, n_classes - 1)
    end

    size_average = true
    ignore_index = n_classes ÷ 2  # the index may not necessarily be in the class range

    r_output, r_total_weight = reference(h_input, h_target, h_weights, size_average,
                                         nframe, n_classes, ignore_index)
    for NT in (64, 128, 256, 512, 1024)
        eval_nll(T, NT, nframe, n_classes, size_average, ignore_index,
                 r_output, r_total_weight, h_input, h_weights, h_target, repeat)
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <minibatch size> <number of classes> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    println("=========== Data type is FP32 ==========")
    driver(Float32, args)
    println("=========== Data type is FP16 ==========")
    driver(Float16, args)
end

main(ARGS)
