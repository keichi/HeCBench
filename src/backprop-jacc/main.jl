# backprop: one training iteration of a 3-layer perceptron (input layer on the device).
# Ported from backprop-cuda. Usage: julia --project=../jacc-common main.jl <number of input nodes>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Base.Cartesian: @nexprs

const WIDTH = 16
const HEIGHT = 16
const BLOCK_SIZE = 16
const ETA = 0.3f0
const MOMENTUM = 0.3f0

mutable struct BPNN
    input_n::Int
    hidden_n::Int
    output_n::Int
    input_units::Vector{Float32}
    hidden_units::Vector{Float32}
    output_units::Vector{Float32}
    hidden_delta::Vector{Float32}
    output_delta::Vector{Float32}
    target::Vector{Float32}
    input_weights::Vector{Vector{Float32}}
    hidden_weights::Vector{Vector{Float32}}
    input_prev_weights::Vector{Vector{Float32}}
    hidden_prev_weights::Vector{Vector{Float32}}
end

alloc_2d(m, n) = [zeros(Float32, n) for _ in 1:m]

function bpnn_create(g, n_in, n_hidden, n_out)
    rnd() = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    net = BPNN(n_in, n_hidden, n_out, zeros(Float32, n_in + 1), zeros(Float32, n_hidden + 1),
               zeros(Float32, n_out + 1), zeros(Float32, n_hidden + 1), zeros(Float32, n_out + 1),
               zeros(Float32, n_out + 1), alloc_2d(n_in + 1, n_hidden + 1), alloc_2d(n_hidden + 1, n_out + 1),
               alloc_2d(n_in + 1, n_hidden + 1), alloc_2d(n_hidden + 1, n_out + 1))
    for i in 1:(n_in + 1), j in 1:(n_hidden + 1)
        net.input_weights[i][j] = rnd()
    end
    for i in 1:(n_hidden + 1), j in 1:(n_out + 1)
        net.hidden_weights[i][j] = rnd()
    end
    fill!(net.target, 0.1f0)
    return net
end

function load!(g, net, layer_size)
    for k in 1:layer_size
        net.input_units[k + 1] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end
end

squash(x::Float32) = Float32(1.0 / (1.0 + exp(-x)))

function bpnn_layerforward(l1, l2, conn, n1, n2)
    l1[1] = 1.0f0
    for j in 1:n2
        sum = 0.0f0
        for k in 0:n1
            sum += conn[k + 1][j + 1] * l1[k + 1]
        end
        l2[j + 1] = squash(sum)
    end
end

function bpnn_output_error(delta, target, output, nj)
    errsum = 0.0f0
    for j in 1:nj
        o = output[j + 1]; t = target[j + 1]
        delta[j + 1] = Float32(o * (1.0 - o) * (t - o))
        errsum += abs(delta[j + 1])
    end
    return errsum
end

function bpnn_hidden_error(delta_h, nh, delta_o, no, who, hidden)
    errsum = 0.0f0
    for j in 1:nh
        h = hidden[j + 1]
        sum = 0.0f0
        for k in 1:no
            sum += delta_o[k + 1] * who[j + 1][k + 1]
        end
        delta_h[j + 1] = Float32(h * (1.0 - h) * sum)
        errsum += abs(delta_h[j + 1])
    end
    return errsum
end

function bpnn_adjust_weights(delta, ndelta, ly, nly, w, oldw)
    ly[1] = 1.0f0
    for j in 1:ndelta, k in 0:nly
        new_dw = (ETA * delta[j + 1] * ly[k + 1]) + (MOMENTUM * oldw[k + 1][j + 1])
        w[k + 1][j + 1] += new_dw
        oldw[k + 1][j + 1] = new_dw
    end
end

# The CUDA kernel_layerforward runs a 16x16 block per 16 input rows: it
# multiplies the weights by the inputs in shared memory and reduces each
# column with a tree over the rows (stage i = 1 doubles every value, as in
# the original), __syncthreads between stages. JACC has no block-shared
# memory, so here one work item per (block, column) runs the same tree over
# its 16 rows in registers; the arithmetic is identical. It writes the
# reduced column back to input_weights and the column sum (row 0) to
# hidden_partial_sum, as the original does.
@inline function kernel_layerforward(q, input, input_weights, hidden_partial_sum, hid::Int32)
    by, tx = divrem((q - 1) % Int32, Int32(WIDTH))
    @nexprs 16 ty -> begin
        index_ty = (hid + Int32(1)) * Int32(HEIGHT) * by + (hid + Int32(1)) * Int32(ty - 1) + tx + Int32(1) + (hid + Int32(1))
        @inbounds v_ty = input_weights[index_ty + Int32(1)] * input[Int32(HEIGHT) * by + Int32(ty - 1) + Int32(1) + Int32(1)]
    end
    @nexprs 16 ty -> (v_ty = v_ty + v_ty)                          # i = 1
    @nexprs 8 t -> (v_{2t - 1} = v_{2t - 1} + v_{2t})               # i = 2
    @nexprs 4 t -> (v_{4t - 3} = v_{4t - 3} + v_{4t - 1})           # i = 4
    @nexprs 2 t -> (v_{8t - 7} = v_{8t - 7} + v_{8t - 3})           # i = 8
    v_1 = v_1 + v_9                                                 # i = 16
    @nexprs 16 ty -> (@inbounds input_weights[index_ty + Int32(1)] = v_ty)
    @inbounds hidden_partial_sum[by * hid + tx + Int32(1)] = v_1
    return nothing
end

@inline function kernel_adjust_weights(q, ly, w, delta, oldw, hid::Int32)
    r, tx = divrem((q - 1) % Int32, Int32(WIDTH))
    by, ty = divrem(r, Int32(HEIGHT))
    index = (hid + Int32(1)) * Int32(HEIGHT) * by + (hid + Int32(1)) * ty + tx + Int32(1) + (hid + Int32(1))
    index_y = Int32(HEIGHT) * by + ty + Int32(1)
    index_x = tx + Int32(1)
    @inbounds d = delta[index_x + 1]
    @inbounds o = oldw[index + 1]
    @inbounds w[index + 1] += ((ETA * d * ly[index_y + 1]) + (MOMENTUM * o))
    @inbounds oldw[index + 1] = ((ETA * d * ly[index_y + 1]) + (MOMENTUM * o))
    if ty == 0 && by == 0
        @inbounds w[index_x + 1] += ((ETA * d) + (MOMENTUM * oldw[index_x + 1]))
        @inbounds oldw[index_x + 1] = ((ETA * d) + (MOMENTUM * oldw[index_x + 1]))
    end
    return nothing
end

# Host versions, in the reference's loop order.
function kernel_layerforward_ref(input, input_weights, hidden_partial_sum, num_blocks, hid)
    for by in 0:(num_blocks - 1)
        input_node = zeros(Float32, HEIGHT)
        wm = zeros(Float32, HEIGHT * WIDTH)
        for ty in 0:(BLOCK_SIZE - 1), tx in 0:(BLOCK_SIZE - 1)
            index = (hid + 1) * HEIGHT * by + (hid + 1) * ty + tx + 1 + (hid + 1)
            tx == 0 && (input_node[ty + 1] = input[HEIGHT * by + ty + 1 + 1])
            wm[ty * WIDTH + tx + 1] = input_weights[index + 1]
        end
        for ty in 0:(BLOCK_SIZE - 1), tx in 0:(BLOCK_SIZE - 1)
            wm[ty * WIDTH + tx + 1] = wm[ty * WIDTH + tx + 1] * input_node[ty + 1]
        end
        i = 1
        while i <= HEIGHT
            for ty in 0:(BLOCK_SIZE - 1), tx in 0:(BLOCK_SIZE - 1)
                if ty % i == 0
                    wm[ty * WIDTH + tx + 1] = wm[ty * WIDTH + tx + 1] + wm[(ty + i ÷ 2) * WIDTH + tx + 1]
                end
            end
            i *= 2
        end
        for ty in 0:(BLOCK_SIZE - 1), tx in 0:(BLOCK_SIZE - 1)
            index = (hid + 1) * HEIGHT * by + (hid + 1) * ty + tx + 1 + (hid + 1)
            input_weights[index + 1] = wm[ty * WIDTH + tx + 1]
        end
        for ty in 0:(BLOCK_SIZE - 1)
            hidden_partial_sum[by * hid + ty + 1] = wm[ty + 1]
        end
    end
end

function kernel_adjust_weights_ref(ly, w, delta, oldw, num_blocks, hid)
    for by in 0:(num_blocks - 1)
        for ty in 0:(BLOCK_SIZE - 1), tx in 0:(BLOCK_SIZE - 1)
            index = (hid + 1) * HEIGHT * by + (hid + 1) * ty + tx + 1 + (hid + 1)
            index_y = HEIGHT * by + ty + 1
            index_x = tx + 1
            w[index + 1] += ((ETA * delta[index_x + 1] * ly[index_y + 1]) + (MOMENTUM * oldw[index + 1]))
            oldw[index + 1] = ((ETA * delta[index_x + 1] * ly[index_y + 1]) + (MOMENTUM * oldw[index + 1]))
        end
        for tx in 0:(BLOCK_SIZE - 1)
            index_x = tx + 1
            w[index_x + 1] += ((ETA * delta[index_x + 1]) + (MOMENTUM * oldw[index_x + 1]))
            oldw[index_x + 1] = ((ETA * delta[index_x + 1]) + (MOMENTUM * oldw[index_x + 1]))
        end
    end
end

function hidden_from_partial!(net, partial_sum, num_blocks, hid)
    for j in 1:hid
        sum = 0.0f0
        for k in 0:(num_blocks - 1)
            sum += partial_sum[k * hid + j - 1 + 1]
        end
        sum += net.input_weights[1][j + 1]
        net.hidden_units[j + 1] = Float32(1.0 / (1.0 + exp(-sum)))
    end
end

function host_layers!(net, hid, out)
    bpnn_layerforward(net.hidden_units, net.output_units, net.hidden_weights, hid, out)
    bpnn_output_error(net.output_delta, net.target, net.output_units, out)
    bpnn_hidden_error(net.hidden_delta, hid, net.output_delta, out, net.hidden_weights, net.hidden_units)
    bpnn_adjust_weights(net.output_delta, out, net.hidden_units, hid, net.hidden_weights, net.hidden_prev_weights)
end

# The original's device offload, from allocation to the final copy back.
function offload!(net, w1d, wprev1d, partial_sum)
    in, hid, out = net.input_n, net.hidden_n, net.output_n
    num_blocks = in ÷ BLOCK_SIZE
    d_input = JACC.array(net.input_units)
    d_input_weights = JACC.array(w1d)
    d_hidden_partial_sum = JACC.zeros(Float32, num_blocks * WIDTH)
    JACC.parallel_for(range = num_blocks * WIDTH, f = kernel_layerforward,
                      args = (d_input, d_input_weights, d_hidden_partial_sum, Int32(hid)),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(partial_sum, Array(d_hidden_partial_sum))

    hidden_from_partial!(net, partial_sum, num_blocks, hid)
    host_layers!(net, hid, out)

    copyto!(d_input_weights, w1d)
    d_hidden_delta = JACC.array(net.hidden_delta)
    d_input_prev_weights = JACC.array(wprev1d)
    JACC.parallel_for(range = num_blocks * HEIGHT * WIDTH, f = kernel_adjust_weights,
                      args = (d_input, d_input_weights, d_hidden_delta, d_input_prev_weights, Int32(hid)),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(w1d, Array(d_input_weights))
    foreach(finalize, (d_input, d_input_weights, d_hidden_partial_sum, d_hidden_delta, d_input_prev_weights))
end

function flatten(net)
    in, hid = net.input_n, net.hidden_n
    w = Vector{Float32}(undef, (in + 1) * (hid + 1))
    wp = similar(w)
    m = 1
    for k in 1:(in + 1), j in 1:(hid + 1)
        w[m] = net.input_weights[k][j]
        wp[m] = net.input_prev_weights[k][j]
        m += 1
    end
    return w, wp
end

function reference(in, hid, out, net, w1d, wprev1d, partial_sum)
    print("Performing host execution \n")
    num_blocks = in ÷ BLOCK_SIZE
    h_input = copy(net.input_units)
    h_input_weights = copy(w1d)
    h_hidden_partial_sum = zeros(Float32, num_blocks * WIDTH)
    kernel_layerforward_ref(h_input, h_input_weights, h_hidden_partial_sum, num_blocks, hid)
    copyto!(partial_sum, h_hidden_partial_sum)
    hidden_from_partial!(net, partial_sum, num_blocks, hid)
    host_layers!(net, hid, out)
    h_input_weights = copy(w1d)
    h_hidden_delta = copy(net.hidden_delta)
    h_input_prev_weights = copy(wprev1d)
    kernel_adjust_weights_ref(h_input, h_input_weights, h_hidden_delta, h_input_prev_weights, num_blocks, hid)
    copyto!(w1d, h_input_weights)
end

function bpnn_train_kernel(net)
    in, hid, out = net.input_n, net.hidden_n, net.output_n
    num_blocks = in ÷ BLOCK_SIZE
    w1d, wprev1d = flatten(net)
    w1d_r = copy(w1d)
    partial_sum = zeros(Float32, num_blocks * WIDTH)

    print("Performing device offload\n")
    t = elapsed_ns(() -> offload!(net, w1d, wprev1d, partial_sum))
    @printf("Device offloading time = %f(s)\n", t * 1e-9)

    reference(in, hid, out, net, w1d_r, wprev1d, partial_sum)
    ok = true
    for i in eachindex(w1d)
        if abs(w1d[i] - w1d_r[i]) >= 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 1
        @printf(stderr, "Usage: %s <number of input nodes>\n", PROGRAM_FILE)
        exit(255)
    end
    layer_size = parse(Int, args[1])
    if layer_size % 16 != 0
        print(stderr, "The number of input nodes must be divided by 16\n")
        exit(255)
    end

    # JIT warm-up of the offload on a small, separate network
    wnet = bpnn_create(CRand(1), 16, 16, 1)
    w, wp = flatten(wnet)
    offload!(wnet, w, wp, zeros(Float32, WIDTH))

    seed = 7
    @printf("Random number generator seed: %d\n", seed)
    g = CRand(seed)
    net = bpnn_create(g, layer_size, 16, 1)  # (16, 1 can not be changed)
    @printf("Input layer size : %d\n", layer_size)
    load!(g, net, layer_size)
    print("Starting training kernel\n")
    bpnn_train_kernel(net)
    print("\nFinish the training for one iteration\n")
end

main(ARGS)
