# crossEntropy: backward pass of the NLL loss fused with log_softmax, in FP16,
# FP32 and FP64. Ported from crossEntropy-cuda. Usage: julia main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const tolerance = 4e-3
const threadX = 64
const bs = Int32(128)
const W = Int32(81)
const H = Int32(8732)
const PredictShape = Int(bs) * Int(W) * Int(H)
const TargetShape = Int(bs) * Int(H)
const OutputShape = Int(bs) * Int(H)

errors = 0  # accumulates over all data types, as in the original

# exponent(): __expf for float, exp for double, hexp for half
@inline expo(x::Float32) = @fastmath exp(x)
@inline expo(x::Float64) = exp(x)
@inline expo(x::Float16) = Float16(@fastmath exp(Float32(x)))
# h2f() in the half reference, identity otherwise
@inline hf(x::Float16) = Float32(x)
@inline hf(x) = x

@inline function loss_bwd(i, log_softmax::AbstractVector{T}, grad_output, grad_output_neg,
                          target, weight, mask, grad_predict) where {T}
    group_id_bs, linear_x_id = divrem((i - 1) % Int32, H)
    @inbounds begin
        offset2d = group_id_bs * H + linear_x_id + Int32(1)
        idx = target[offset2d] % Int32
        sum_offset = group_id_bs * W * H + idx * H + linear_x_id + Int32(1)
        tmp_grad = mask[offset2d] != 0 ? -(grad_output[offset2d] + grad_output_neg[offset2d]) :
                                         -grad_output[offset2d]
        tmp_grad = tmp_grad * weight[offset2d]
        sum_value = Float32(tmp_grad * log_softmax[sum_offset])
        for k in Int32(0):W - Int32(1)
            in_offset = group_id_bs * W * H + k * H + linear_x_id + Int32(1)
            tmp_sfm = Float32(expo(log_softmax[in_offset]) * sum_value)
            res = k == idx ? Float32(tmp_grad) - tmp_sfm : -tmp_sfm
            grad_predict[in_offset] = T(res)
        end
    end
    return nothing
end

function loss_bwd_kernel(log_softmax, grad_output, grad_output_neg, target, weight, mask, grad_predict)
    ns = elapsed_ns() do
        JACC.parallel_for(range = TargetShape, f = loss_bwd,
                          args = (log_softmax, grad_output, grad_output_neg, target, weight, mask, grad_predict),
                          sync = false, threads = threadX, shmem_size = 0)
    end
    return ns * 1e-6  # ms
end

function loss_bwd_cpu(predict::Vector{T}, target, weight, mask, grad_output, grad_output_neg, grad_predict) where {T}
    for i in 0:bs-1, k in 0:W-1, j in 0:H-1
        offset = i * H + j + 1
        idx = target[offset]
        predict_offset = i * W * H + k * H + j + 1
        if idx == k
            grad_predict[predict_offset] = T((-hf(grad_output[offset]) * hf(weight[offset])) +
                (mask[offset] != 0 ? -hf(grad_output_neg[offset]) * hf(weight[offset]) : zero(hf(weight[offset]))))
        else
            grad_predict[predict_offset] = zero(T)
        end
    end
    sum_value = Matrix{Float32}(undef, H, bs)
    for i in 0:bs-1, j in 0:H-1
        s = 0.0f0
        for k in 0:W-1
            offset = i * W * H + k * H + j + 1
            s = Float32(s + hf(grad_predict[offset]) * hf(predict[offset]))
        end
        sum_value[j+1, i+1] = s
    end
    for i in 0:bs-1, k in 0:W-1, j in 0:H-1
        offset = i * W * H + k * H + j + 1
        grad_predict[offset] = T(hf(grad_predict[offset]) - exp(hf(predict[offset])) * sum_value[j+1, i+1])
    end
end

function verify(output, output_device)
    count = 0
    for i in eachindex(output)
        a, b = hf(output[i]), hf(output_device[i])
        if abs(a - b) > tolerance
            count += 1
            if count < 10
                println("Error, output not equal, i=", i - 1, ", cpu_result = ", a,
                        ", device_result = ", b, ", gap = ", a - b)
            end
        end
    end
    global errors += count
end

function LossNLL_BWD(::Type{T}, iterations, g) where {T}
    durations = zeros(3)
    random_float() = crand(g) / Float64(2147483647)
    random_int(a, b) = crand(g) % (b - a) + a

    grad_predict = zeros(T, PredictShape)
    log_softmax = [T(random_float()) for _ in 1:PredictShape]
    grad_output = [T(random_float()) for _ in 1:OutputShape]
    grad_output_neg = [T(random_float()) for _ in 1:OutputShape]
    weight = [T(random_float()) for _ in 1:OutputShape]
    target = [Int64(random_int(0, W - 1)) for _ in 1:TargetShape]
    mask = [Int64(random_int(0, 1)) for _ in 1:TargetShape]

    local grad_predict_device, weight_device, target_device, mask_device,
          log_softmax_device, grad_output_device, grad_output_neg_device
    durations[1] += 1e-6 * elapsed_ns() do
        grad_predict_device = JACC.array(grad_predict)
        target_device = JACC.array(target)
        mask_device = JACC.array(mask)
        weight_device = JACC.array(weight)
        grad_output_device = JACC.array(grad_output)
        grad_output_neg_device = JACC.array(grad_output_neg)
        log_softmax_device = JACC.array(log_softmax)
    end

    warmup = 10
    for k in 0:warmup+iterations-1
        t = loss_bwd_kernel(log_softmax_device, grad_output_device, grad_output_neg_device,
                            target_device, weight_device, mask_device, grad_predict_device)
        k >= warmup && (durations[2] += t)
    end

    local grad_predict_device_host
    durations[1] += 1e-6 * elapsed_ns() do
        grad_predict_device_host = Array(grad_predict_device)
    end

    t0 = time_ns()
    loss_bwd_cpu(log_softmax, target, weight, mask, grad_output, grad_output_neg, grad_predict)
    durations[3] = (time_ns() - t0) * 1e-6

    verify(grad_predict, grad_predict_device_host)
    @printf("GPU device memory allocation and data transfer time (ms) : %g\n", durations[1] / iterations)
    @printf("Average GPU kernel time (ms) : %g\n", durations[2] / iterations)
    @printf("CPU serial time (ms) : %g\n", durations[3])
    allBytes = Float64(sizeof(T)) * (PredictShape * 2.0 + OutputShape * 3.0) +
               Float64(sizeof(Int64)) * (TargetShape * 2.0)
    @printf("BandWidth = %f (GB / s)\n", allBytes / (durations[2] / iterations / 1000) / 1e9)
    for a in (grad_predict_device, weight_device, target_device, mask_device,
              log_softmax_device, grad_output_device, grad_output_neg_device)
        finalize(a)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    @printf("Tensor size (BatchSize * Width * Height) = %d * %d * %d \n", bs, W, H)
    g = CRand(1)  # rand() without srand()
    for (T, name) in ((Float16, "FP16"), (Float32, "FP32"), (Float64, "FP64"))
        @printf("=========== Data type is %s ==========\n", name)
        LossNLL_BWD(T, repeat, g)
        println(errors == 0 ? "PASS" : "FAIL")
        GC.gc()
    end
end

main(ARGS)
