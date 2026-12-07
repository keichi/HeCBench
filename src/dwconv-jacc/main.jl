# dwconv: depthwise 2D convolution forward, swept over depth multipliers and kernel sizes.
# Ported from dwconv-omp (checked against dwconv-cuda).
# Usage: julia --project=../jacc-common main.jl <batch size> <input channels> <height> <width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# kSize is the kernel extent when known at compile time (3 or 1), and zero otherwise.
@inline function conv_depthwise2d_forward_kernel(linearIndex, ::Val{kSize}, input, output, weight, bias,
        biasEnabled::Bool, outputChannels::Int32, depthwiseMultiplier::Int32,
        inputWidth::Int32, inputHeight::Int32, outputWidth::Int32, outputHeight::Int32,
        kernelWidth::Int32, kernelHeight::Int32, strideWidth::Int32, strideHeight::Int32,
        padWidth::Int32, padHeight::Int32, dilationWidth::Int32, dilationHeight::Int32) where {kSize}
    KW_LIMIT = kSize != 0 ? Int32(kSize) : kernelWidth
    KH_LIMIT = kSize != 0 ? Int32(kSize) : kernelHeight
    li = (linearIndex - 1) % Int32

    indtmp1 = li ÷ outputWidth
    w = li - indtmp1 * outputWidth
    indtmp2 = indtmp1 ÷ outputHeight
    h = indtmp1 - indtmp2 * outputHeight
    indtmp1 = indtmp2
    indtmp2 = indtmp1 ÷ outputChannels
    c = indtmp1 - indtmp2 * outputChannels
    n = indtmp2

    inputChannel = c
    inputChannels = outputChannels
    if depthwiseMultiplier != Int32(1)
        inputChannel ÷= depthwiseMultiplier
        inputChannels ÷= depthwiseMultiplier
    end

    weightOffset = c * kernelHeight * kernelWidth

    @inbounds value = biasEnabled ? bias[c + 1] : 0.0f0
    offset0 = (n * inputChannels + inputChannel) * inputHeight * inputWidth
    for kH in Int32(0):(KH_LIMIT - Int32(1))
        for kW in Int32(0):(KW_LIMIT - Int32(1))
            h_in = -padHeight + h * strideHeight + kH * dilationHeight
            w_in = -padWidth + w * strideWidth + kW * dilationWidth
            if h_in >= Int32(0) && h_in < inputHeight && w_in >= Int32(0) && w_in < inputWidth
                offset = offset0 + h_in * inputWidth + w_in
                @inbounds value = muladd(weight[weightOffset + 1], input[offset + 1], value)
            end
            weightOffset += Int32(1)
        end
    end
    @inbounds output[linearIndex] = value
    return nothing
end

function reference!(input, output, weight, bias, bias_enabled, batch_size, input_channels,
                    input_height, input_width, output_channels, output_height, output_width,
                    kernel_height, kernel_width, stride_height, stride_width, pad_height, pad_width,
                    dilation_height, dilation_width)
    depthwise_multiplier = output_channels ÷ input_channels
    # batches are independent
    Threads.@threads for n in 0:(batch_size - 1)
        for c in 0:(output_channels - 1)
            input_channel = c ÷ depthwise_multiplier
            for h in 0:(output_height - 1), w in 0:(output_width - 1)
                value = bias_enabled ? bias[c + 1] : 0.0f0
                for kh in 0:(kernel_height - 1)
                    input_h = -pad_height + h * stride_height + kh * dilation_height
                    for kw in 0:(kernel_width - 1)
                        input_w = -pad_width + w * stride_width + kw * dilation_width
                        if input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width
                            input_index = ((n * input_channels + input_channel) * input_height + input_h) * input_width + input_w
                            weight_index = (c * kernel_height + kh) * kernel_width + kw
                            value += weight[weight_index + 1] * input[input_index + 1]
                        end
                    end
                end
                output_index = ((n * output_channels + c) * output_height + h) * output_width + w
                output[output_index + 1] = value
            end
        end
    end
end

function dwconv2d_forward(m, n, input_channels, H, W, kH, kW, repeat;
                          padH = 1, padW = 1, strideH = 1, strideW = 1, dilateH = 1, dilateW = 1)
    output_channels = input_channels * m
    weight_size = output_channels * kH * kW
    input_size = n * input_channels * H * W
    bias_size = output_channels

    outputChannels = output_channels
    outputHeight = (H + 2 * padH - (dilateH * (kH - 1) + 1)) ÷ strideH + 1
    outputWidth = (W + 2 * padW - (dilateW * (kW - 1) + 1)) ÷ strideW + 1
    depthwiseMultiplier = outputChannels ÷ input_channels
    output_size = n * outputChannels * outputHeight * outputWidth

    g = CRand(123)
    h_input = [crand(g) / Float32(2147483647) for _ in 1:input_size]
    h_weight = [crand(g) / Float32(2147483647) for _ in 1:weight_size]
    h_bias = [crand(g) / Float32(2147483647) for _ in 1:bias_size]

    d_input = JACC.array(h_input)
    d_weight = JACC.array(h_weight)
    d_output = JACC.zeros(Float32, output_size)
    d_bias = JACC.array(h_bias)
    has_bias = true

    ks = (kW == 3 && kH == 3) ? Val(3) : (kW == 1 && kH == 1) ? Val(1) : Val(0)
    I = Int32
    args = (ks, d_input, d_output, d_weight, d_bias, has_bias, I(outputChannels), I(depthwiseMultiplier),
            I(W), I(H), I(outputWidth), I(outputHeight), I(kW), I(kH), I(strideW), I(strideH),
            I(padW), I(padH), I(dilateW), I(dilateH))
    launch(sync) = JACC.parallel_for(range = output_size, f = conv_depthwise2d_forward_kernel,
                                     args = args, threads = 256, shmem_size = 0, sync = sync)
    launch(true)  # JIT warm-up; the output does not depend on the number of launches

    t = elapsed_ns() do
        for _ in 1:repeat
            launch(false)
        end
    end
    @printf("Average execution time of dwconv2d_forward kernel: %f (ms)\n", Float32(t * 1.0f-6 / repeat))

    h_output = Array(d_output)
    h_reference = Vector{Float32}(undef, output_size)
    reference!(h_input, h_reference, h_weight, h_bias, has_bias, n, input_channels, H, W,
               outputChannels, outputHeight, outputWidth, kH, kW, strideH, strideW,
               padH, padW, dilateH, dilateW)

    errors = 0
    for i in 1:output_size
        tolerance = 1.0f-4 + 1.0f-4 * abs(h_reference[i])
        if !(abs(h_output[i] - h_reference[i]) <= tolerance)
            errors += 1
        end
    end
    @printf("%s\n", errors == 0 ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 5
        @printf("Usage: main.jl <batch size> <number of input channels> ")
        @printf("<input height> <input width> <repeat>\n")
        exit(1)
    end
    n, c, h, w, repeat = parse.(Int, args)

    # sweep over depth multipliers and kernel sizes
    for m in 1:4
        for k in 1:2:5
            @printf("batch = %d, input channel = %d, height = %d, width = %d, ", n, c, h, w)
            @printf("kernel size = %d, output channel = %d\n", k, m * c)
            dwconv2d_forward(m, n, c, h, w, k, k, repeat)
            GC.gc()
        end
    end
end

main(ARGS)
