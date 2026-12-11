# pool: backward pass of 2D average pooling (NCHW). Ported from pool-cuda.
# Usage: julia --project=../jacc-common main.jl <batch> <input channels> <input height>
#        <input width> <output height> <output width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BSIZE = 256

# attr (template parameters in the original)
const KSIZE_H = Int32(11)
const KSIZE_W = Int32(11)
const STRIDE_H = Int32(4)
const STRIDE_W = Int32(4)
const PAD_H = Int32(1)
const PAD_W = Int32(1)
const EXCLUSIVE = true
# data_format is "NCHW" (channel_last = false) in the original; the NHWC branch is not ported.

# AvgPoolGrad::compute; `fma` selects the kernel's contracted form.
@inline function pool_grad(index::Int32, input_data, output_data, output_grad, channels::Int32,
                           input_height::Int32, input_width::Int32, output_height::Int32,
                           output_width::Int32, fma::Bool)
    w_offset = index % input_width + PAD_W
    tmp = index ÷ input_width
    h_offset = tmp % input_height + PAD_H
    tmp = tmp ÷ input_height
    offsetC = tmp % channels
    batch_idx = tmp ÷ channels

    phstart = h_offset < KSIZE_H ? Int32(0) : (h_offset - KSIZE_H) ÷ STRIDE_H + Int32(1)
    pwstart = w_offset < KSIZE_W ? Int32(0) : (w_offset - KSIZE_W) ÷ STRIDE_W + Int32(1)
    phend = min(h_offset ÷ STRIDE_H + Int32(1), output_height)
    pwend = min(w_offset ÷ STRIDE_W + Int32(1), output_width)

    gradient = 0.0f0
    output_stride = (batch_idx * channels + offsetC) * output_height * output_width

    for ph in phstart:(phend - Int32(1))
        for pw in pwstart:(pwend - Int32(1))
            hstart = ph * STRIDE_H - PAD_H
            wstart = pw * STRIDE_W - PAD_W
            hend = min(hstart + KSIZE_H, input_height)
            wend = min(wstart + KSIZE_W, input_width)
            hstart = max(hstart, Int32(0))
            wstart = max(wstart, Int32(0))
            pool_size = EXCLUSIVE ? (hend - hstart) * (wend - wstart) : KSIZE_H * KSIZE_W
            output_sub_idx = ph * output_width + pw
            @inbounds dy = output_grad[output_stride + output_sub_idx + 1]
            scale = 1.0f0 / pool_size
            gradient = fma ? muladd(scale, dy, gradient) : gradient + scale * dy
        end
    end
    return gradient
end

@inline function pool_kernel(i, input_data, output_data, output_grad, channels, input_height,
                             input_width, output_height, output_width, input_grad)
    @inbounds input_grad[i] = pool_grad((i - 1) % Int32, input_data, output_data, output_grad, channels,
                                        input_height, input_width, output_height, output_width, true)
    return nothing
end

function main(args)
    if length(args) != 7
        @printf("Usage: %s <batch> <input channels> <input height> ", PROGRAM_FILE)
        @printf("<input width> <output height> <output width> <repeat>\n")
        exit(1)
    end
    batch_size, input_channels, input_height, input_width, output_height, output_width =
        parse.(Int32, args[1:6])
    repeat = parse(Int, args[7])

    input_numel = batch_size * input_channels * input_height * input_width  # int arithmetic, as the original
    output_numel = batch_size * input_channels * output_height * output_width
    nthreads = Int(batch_size * input_channels * input_height * input_width)

    input = Vector{Float32}(undef, input_numel)
    output = Vector{Float32}(undef, output_numel)
    output_grad = Vector{Float32}(undef, output_numel)
    input_grad = zeros(Float32, input_numel)
    input_grad_ref = Vector{Float32}(undef, input_numel)

    g = CRand(123)
    for i in 1:input_numel
        input[i] = Float32(crand(g)) / Float32(typemax(Int32))
    end
    for i in 1:output_numel
        output[i] = Float32(crand(g)) / Float32(typemax(Int32))
        output_grad[i] = Float32(input_width * input_height)
    end

    input_data = JACC.array(input)
    input_grad_data = JACC.array(Float32, Int(input_numel))
    output_data = JACC.array(output)
    output_grad_data = JACC.array(output_grad)

    launch() = JACC.parallel_for(range = nthreads, f = pool_kernel,
                                 args = (input_data, output_data, output_grad_data, input_channels,
                                         input_height, input_width, output_height, output_width,
                                         input_grad_data),
                                 threads = BSIZE, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

    copyto!(input_grad, input_grad_data)

    # verify
    Threads.@threads for index in Int32(0):Int32(nthreads - 1)
        input_grad_ref[index + 1] = pool_grad(index, input, output, output_grad, input_channels,
                                              input_height, input_width, output_height, output_width, false)
    end

    ok = true
    for i in 1:input_numel
        if abs(input_grad[i] - input_grad_ref[i]) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
