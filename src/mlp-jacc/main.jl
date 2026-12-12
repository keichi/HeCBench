# Port of mlp-cuda (FP32 MLP forward pass). Each layer's cublasLtMatmul
# (op T, N with a BIAS / RELU / RELU_BIAS epilogue) is LinearAlgebra.mul! on
# JACC arrays (cuBLAS SGEMM on CUDA) followed by a separate JACC bias/ReLU
# kernel: the epilogue is not fused into the GEMM.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

mat(a, off, r, c) = reshape(view(a, off+1:off+r*c), r, c)

function mlp_fp(X, input_features, batch_size, W, num_layers, output_features,
                Bs, Y, reserved_space, use_bias, use_relu)
    off_x = -1  # -1: layer input is X
    off_y = 0
    for layer in 1:num_layers
        ifeat = layer == 1 ? input_features : output_features[layer-1]
        ofeat = output_features[layer]
        input = off_x < 0 ? mat(X, 0, ifeat, batch_size) : mat(reserved_space, off_x, ifeat, batch_size)
        outbuf = layer == num_layers ? Y : reserved_space
        output = mat(outbuf, layer == num_layers ? 0 : off_y, ofeat, batch_size)
        mul!(output, transpose(mat(W[layer], 0, ifeat, ofeat)), input)
        if use_bias || use_relu
            o = layer == num_layers ? 0 : off_y
            JACC.parallel_for(range = ofeat * batch_size, f = epilogue,
                              args = (outbuf, o, Bs[layer], Int32(ofeat), use_bias, use_relu),
                              sync = false, shmem_size = 0)
        end
        off_x = off_y
        off_y += ofeat * batch_size
    end
    return 0
end

# epilogue on the column-major ofeat x batch output at offset o: relu(x + bias)
@inline function epilogue(i, out, o, bias, ofeat, use_bias, use_relu)
    row = Core.Intrinsics.srem_int((i - 1) % Int32, ofeat)
    @inbounds begin
        v = out[o+i]
        use_bias && (v += bias[row+1])
        use_relu && (v = v < 0.0f0 ? 0.0f0 : v)
        out[o+i] = v
    end
    return nothing
end

# ---- CPU reference (reference.h), serial in the original's order ----
function gemm_w_transpose!(W, X, xo, C, co, ifeat, ofeat, batch_size)
    for col in 0:batch_size-1, row in 0:ofeat-1
        accum = 0.0f0
        for k in 0:ifeat-1
            accum += W[k+row*ifeat+1] * X[xo+k+col*ifeat+1]
        end
        C[co+row+col*ofeat+1] = accum
    end
end

function mlp_fp_cpu!(X, input_features, batch_size, W, num_layers, output_features,
                     Bs, Y, reserved, use_bias, use_relu)
    roff = 0
    for layer in 1:num_layers
        ifeat = layer == 1 ? input_features : output_features[layer-1]
        ofeat = output_features[layer]
        inp, io = layer == 1 ? (X, 0) : (reserved, roff - output_features[layer-1] * batch_size)
        out, oo = layer == num_layers ? (Y, 0) : (reserved, roff)
        gemm_w_transpose!(W[layer], inp, io, out, oo, ifeat, ofeat, batch_size)
        if use_bias
            for col in 0:batch_size-1, row in 0:ofeat-1
                out[oo+row+col*ofeat+1] += Bs[layer][row+1]
            end
        end
        if use_relu
            for col in 0:batch_size-1, row in 0:ofeat-1
                out[oo+row+col*ofeat+1] < 0.0f0 && (out[oo+row+col*ofeat+1] = 0.0f0)
            end
        end
        layer != num_layers && (roff += ofeat * batch_size)
    end
end

# inputs in the order main.cu (and reference.h) draws them
function make_inputs(num_layers, batch_size, input_features, output_features)
    g = MinStdRand0(123)
    distr() = uniform_float(g, -1.0f0, 1.0f0)
    input = [distr() for _ in 1:batch_size*input_features]
    W = Vector{Vector{Float32}}()
    for l in 1:num_layers
        size = (l == 1 ? input_features : output_features[l-1]) * output_features[l]
        push!(W, [distr() for _ in 1:size])
    end
    Bs = [[distr() for _ in 1:output_features[l]] for l in 1:num_layers]
    return input, W, Bs
end

function reference(num_layers, batch_size, input_features, output_features,
                   use_relu, use_bias, repeat)
    input, W, Bs = make_inputs(num_layers, batch_size, input_features, output_features)
    output = Vector{Float32}(undef, batch_size * output_features[end])
    reserved = zeros(Float32, sum(output_features[1:end-1]; init = 0) * batch_size)
    for r in 1:repeat
        mlp_fp_cpu!(input, input_features, batch_size, W, num_layers, output_features,
                    Bs, output, reserved, use_bias, use_relu)
    end
    return output
end

function main(args)
    if length(args) != 8
        print("Usage: main.jl <number of MLP layers> <batch size> <input feature size> ")
        print("<hidden dimension> <number of outputs> <use relu> <use bias> <repeat>\n")
        exit(1)
    end
    num_layers, batch_size, input_features, hidden_dim, num_outputs, use_relu_i,
        use_bias_i, repeat = parse.(Int, args)
    use_relu = use_relu_i == 1
    use_bias = use_bias_i == 1

    output_features = [l < num_layers ? hidden_dim : num_outputs for l in 1:num_layers]
    input, W, Bs = make_inputs(num_layers, batch_size, input_features, output_features)
    d_input = JACC.array(input)
    d_W = [JACC.array(w) for w in W]
    d_B = [JACC.array(b) for b in Bs]
    d_out = JACC.array(Float32, batch_size * num_outputs)
    reserved_space = JACC.array(Float32, sum(output_features) * batch_size)
    run() = mlp_fp(d_input, input_features, batch_size, d_W, num_layers, output_features,
                   d_B, d_out, reserved_space, use_bias, use_relu)

    # warmup required
    for i in 1:300
        run()
        JACC.synchronize()
    end

    out = Array(d_out)
    out_r = reference(num_layers, batch_size, input_features, output_features,
                      use_relu, use_bias, repeat)
    ok = true
    for i in 0:num_outputs-1
        for j in 0:batch_size-1
            if abs(out[j*num_outputs+i+1] - out_r[j*num_outputs+i+1]) > 1.0f-2
                @printf("%4d : %f %f\n", i, out[j*num_outputs+i+1], out_r[j*num_outputs+i+1])
                ok = false
                break
            end
        end
    end
    println(ok ? "PASS" : "FAIL")

    time = elapsed_ns() do
        for i in 1:repeat
            run()
        end
    end
    @printf("Average execution time of MLP: %f (us)\n", (time * 1e-3) / repeat)
end

main(ARGS)
