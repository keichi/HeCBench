# mnist: train and test a small CNN (conv 5x5x6, subsample 4x4, fully connected 10)
# on MNIST, one image per step. Ported from mnist-cuda.
# Usage: julia --project=../jacc-common main.jl <data path> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const dt = 1.0f-1
const threshold = 1.0f-2

# The CUDA kernels split each loop over 64x64 threads and accumulate with
# atomicAdd into buffers zeroed by cudaMemset. Here each work item computes one
# output element (gathering its terms in registers) and stores it, so those
# memsets are dead and dropped. Long sums (fp_preact_f, bp_weight_c1, the
# bp_bias_* adds) are split into chunks of terms, summed in registers and
# added atomically; only fp_preact_f's preact and c1's d_weight keep their memset.

struct Layer
    M::Int32
    N::Int32
    O::Int32
    output::Any
    preact::Any
    bias::Any
    weight::Any
    d_output::Any
    d_preact::Any
    d_weight::Any
end

# Host initial values, drawn as in the C++ static constructors (before main's srand(123)).
function layer_init(g, M, N)
    bias = zeros(Float32, N)
    weight = zeros(Float32, N * M)  # [N][M]
    for i in 1:N
        bias[i] = 0.5f0 - Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
        for j in 1:M
            weight[(i - 1) * M + j] = 0.5f0 - Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
        end
    end
    return (M, N, bias, weight)
end

function Layer(init, O)
    M, N, bias, weight = init
    Layer(M, N, O, JACC.zeros(Float32, O), JACC.zeros(Float32, O), JACC.array(copy(bias)),
          JACC.array(copy(weight)), JACC.zeros(Float32, O), JACC.zeros(Float32, O),
          JACC.zeros(Float32, max(M * N, 1)))
end

@inline step_function(v) = 1.0f0 / (1.0f0 + exp(-v))

@inline function apply_step_function_k(i, input, output)
    @inbounds output[i] = step_function(input[i])
    nothing
end

@inline function makeError_k(i, err, output, Y::Int32)
    @inbounds err[i] = (Y == i - 1 ? 1.0f0 : 0.0f0) - output[i]
    nothing
end

@inline function apply_grad_k(i, output, grad)
    @inbounds output[i] += dt * grad[i]
    nothing
end

# preact[6][24][24] = sum weight[i3][i1][i2] * input[i4 + i1][i5 + i2]
@inline function fp_preact_c1_k(n, input, preact, weight)
    r, i5 = divrem((n - 1) % Int32, Int32(24))
    i3, i4 = divrem(r, Int32(24))
    s = 0.0f0
    for i2 in Int32(0):Int32(4), i1 in Int32(0):Int32(4)
        @inbounds s += weight[(i3 * 5 + i1) * 5 + i2 + 1] * input[(i4 + i1) * 28 + i5 + i2 + 1]
    end
    @inbounds preact[n] = s
    nothing
end

@inline function fp_bias_c1_k(n, preact, bias)
    @inbounds preact[n] += bias[(n - 1) % Int32 ÷ Int32(576) + 1]
    nothing
end

# preact[6][6][6] = sum weight[0][i1][i2] * input[i3][i4 * 4 + i1][i5 * 4 + i2]
@inline function fp_preact_s1_k(n, input, preact, weight)
    r, i5 = divrem((n - 1) % Int32, Int32(6))
    i3, i4 = divrem(r, Int32(6))
    s = 0.0f0
    for i2 in Int32(0):Int32(3), i1 in Int32(0):Int32(3)
        @inbounds s += weight[i1 * 4 + i2 + 1] * input[(i3 * 24 + i4 * 4 + i1) * 24 + i5 * 4 + i2 + 1]
    end
    @inbounds preact[n] = s
    nothing
end

@inline function fp_bias_s1_k(n, preact, bias)
    @inbounds preact[n] += bias[1]
    nothing
end

# preact[10] += sum weight[i1][216] * input[216]; one item per (i1, chunk of 36)
@inline function fp_preact_f_k(n, input, preact, weight)
    c, i1 = divrem((n - 1) % Int32, Int32(10))
    s = 0.0f0
    for k in (c * Int32(36) + Int32(1)):(c * Int32(36) + Int32(36))
        @inbounds s += weight[i1 * 216 + k] * input[k]
    end
    JACC.@atomic :monotonic preact[i1 + 1] += s
    nothing
end

@inline function fp_bias_f_k(i, preact, bias)
    @inbounds preact[i] += bias[i]
    nothing
end

@inline function bp_weight_f_k(n, d_weight, d_preact, p_output)
    i1, k = divrem((n - 1) % Int32, Int32(216))
    @inbounds d_weight[n] = d_preact[i1 + 1] * p_output[k + 1]
    nothing
end

@inline function bp_bias_f_k(i, bias, d_preact)
    @inbounds bias[i] += dt * d_preact[i]
    nothing
end

# d_output[216] = sum_i1 n_weight[i1][k] * nd_preact[i1]
@inline function bp_output_s1_k(k, d_output, n_weight, nd_preact)
    s = 0.0f0
    for i1 in Int32(0):Int32(9)
        @inbounds s += n_weight[i1 * 216 + k] * nd_preact[i1 + 1]
    end
    @inbounds d_output[k] = s
    nothing
end

@inline function bp_preact_k(n, d_preact, d_output, preact)
    @inbounds o = step_function(preact[n])
    @inbounds d_preact[n] = d_output[n] * o * (1 - o)
    nothing
end

# d_weight[0][i2][i3] = sum d_preact[i4][i5][i6] * p_output[i4][i5 * 4 + i2][i6 * 4 + i3]
@inline function bp_weight_s1_k(n, d_weight, d_preact, p_output)
    i2, i3 = divrem((n - 1) % Int32, Int32(4))
    s = 0.0f0
    for i6 in Int32(0):Int32(5), i5 in Int32(0):Int32(5), i4 in Int32(0):Int32(5)
        @inbounds s += d_preact[(i4 * 6 + i5) * 6 + i6 + 1] * p_output[(i4 * 24 + i5 * 4 + i2) * 24 + i6 * 4 + i3 + 1]
    end
    @inbounds d_weight[n] = s
    nothing
end

# one item per chunk of 6 terms
@inline function bp_bias_s1_k(c, bias, d_preact)
    d = 216.0f0
    s = 0.0f0
    for k in (c * 6 - 5):(c * 6)
        @inbounds s += dt * d_preact[k] / d
    end
    JACC.@atomic :monotonic bias[1] += s
    nothing
end

# d_output[i4][i5 * 4 + i2][i6 * 4 + i3] = n_weight[0][i2][i3] * nd_preact[i4][i5][i6] (each target once)
@inline function bp_output_c1_k(n, d_output, n_weight, nd_preact)
    r, x = divrem((n - 1) % Int32, Int32(24))
    i4, y = divrem(r, Int32(24))
    i5, i2 = divrem(y, Int32(4))
    i6, i3 = divrem(x, Int32(4))
    @inbounds d_output[n] = n_weight[i2 * 4 + i3 + 1] * nd_preact[(i4 * 6 + i5) * 6 + i6 + 1]
    nothing
end

# d_weight[6][5][5] += sum d_preact[i1][i4][i5] * p_output[i4 + i2][i5 + i3] / d; one item per (i4, weight)
@inline function bp_weight_c1_k(n, d_weight, d_preact, p_output)
    i4, w = divrem((n - 1) % Int32, Int32(150))
    r, i3 = divrem(w, Int32(5))
    i1, i2 = divrem(r, Int32(5))
    d = 576.0f0
    s = 0.0f0
    for i5 in Int32(0):Int32(23)
        @inbounds s += d_preact[(i1 * 24 + i4) * 24 + i5 + 1] * p_output[(i4 + i2) * 28 + i5 + i3 + 1] / d
    end
    JACC.@atomic :monotonic d_weight[w + 1] += s
    nothing
end

# one item per (i2, bias)
@inline function bp_bias_c1_k(n, bias, d_preact)
    i2, i1 = divrem((n - 1) % Int32, Int32(6))
    d = 576.0f0
    s = 0.0f0
    for i3 in Int32(0):Int32(23)
        @inbounds s += dt * d_preact[(i1 * 24 + i2) * 24 + i3 + 1] / d
    end
    JACC.@atomic :monotonic bias[i1 + 1] += s
    nothing
end

pf(n, f, args...) = JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0)

function forward_pass!(net, data, input)
    l_input, l_c1, l_s1, l_f = net
    input .= data  # double -> float
    copyto!(l_input.output, input)

    pf(3456, fp_preact_c1_k, l_input.output, l_c1.preact, l_c1.weight)
    pf(3456, fp_bias_c1_k, l_c1.preact, l_c1.bias)
    pf(3456, apply_step_function_k, l_c1.preact, l_c1.output)

    pf(216, fp_preact_s1_k, l_c1.output, l_s1.preact, l_s1.weight)
    pf(216, fp_bias_s1_k, l_s1.preact, l_s1.bias)
    pf(216, apply_step_function_k, l_s1.preact, l_s1.output)

    fill!(l_f.preact, 0.0f0)
    pf(60, fp_preact_f_k, l_s1.output, l_f.preact, l_f.weight)
    pf(10, fp_bias_f_k, l_f.preact, l_f.bias)
    pf(10, apply_step_function_k, l_f.preact, l_f.output)
end

function back_pass!(net)
    l_input, l_c1, l_s1, l_f = net
    pf(2160, bp_weight_f_k, l_f.d_weight, l_f.d_preact, l_s1.output)
    pf(10, bp_bias_f_k, l_f.bias, l_f.d_preact)

    pf(216, bp_output_s1_k, l_s1.d_output, l_f.weight, l_f.d_preact)
    pf(216, bp_preact_k, l_s1.d_preact, l_s1.d_output, l_s1.preact)
    pf(16, bp_weight_s1_k, l_s1.d_weight, l_s1.d_preact, l_c1.output)
    pf(36, bp_bias_s1_k, l_s1.bias, l_s1.d_preact)

    pf(3456, bp_output_c1_k, l_c1.d_output, l_s1.weight, l_s1.d_preact)
    pf(3456, bp_preact_k, l_c1.d_preact, l_c1.d_output, l_c1.preact)
    fill!(l_c1.d_weight, 0.0f0)
    pf(3600, bp_weight_c1_k, l_c1.d_weight, l_c1.d_preact, l_input.output)
    pf(144, bp_bias_c1_k, l_c1.bias, l_c1.d_preact)

    pf(2160, apply_grad_k, l_f.weight, l_f.d_weight)
    pf(16, apply_grad_k, l_s1.weight, l_s1.d_weight)
    pf(150, apply_grad_k, l_c1.weight, l_c1.d_weight)
end

# replaces cublasSnrm2 for n = 10 (host sum, as the original)
function snrm2(x, r)
    copyto!(r, x)
    s = 0.0f0
    for v in r
        s += v * v
    end
    return sqrt(s)
end

function learn(net, set, iter, input, r; nimages = length(set.labels), verbose = true)
    l_f = net[4]
    verbose && println("Learning")
    while iter < 0 || (iter -= 1) >= 0
        err = 0.0f0
        for i in 1:nimages
            forward_pass!(net, view(set.images, :, i), input)
            pf(10, makeError_k, l_f.d_preact, l_f.output, Int32(set.labels[i]))
            err += snrm2(l_f.d_preact, r)
            back_pass!(net)
        end
        err /= nimages
        verbose && @printf("error: %e\n", err)
        if err < threshold
            verbose && println("Training complete, error less than threshold\n")
            break
        end
    end
end

function classify(net, data, input, r)
    forward_pass!(net, data, input)
    copyto!(r, net[4].output)
    m = 1
    for i in 2:10
        if r[m] < r[i]
            m = i
        end
    end
    return m - 1
end

function test(net, set, input, r; nimages = length(set.labels), verbose = true)
    verbose && println("Testing")
    error = 0
    for i in 1:nimages
        if classify(net, view(set.images, :, i), input, r) != set.labels[i]
            error += 1
        end
    end
    verbose && @printf("Error Rate: %.2f%%\n", Float64(error) / Float64(nimages) * 100.0)
end

be32(v, o) = (UInt32(v[o]) << 24) | (UInt32(v[o + 1]) << 16) | (UInt32(v[o + 2]) << 8) | UInt32(v[o + 3])

# mnist.h loader: images as double / 255.0, one 784-column per image
function mnist_load(image_file, label_file)
    if !isfile(image_file) || !isfile(label_file)
        println(stderr, "Error: input images or labels not found.")
        return nothing
    end
    img = read(image_file)
    lab = read(label_file)
    if be32(img, 1) != 2051
        println(stderr, "Error: invalid input images.")
        return nothing
    end
    if be32(lab, 1) != 2049
        println(stderr, "Error: invalid input labels.")
        return nothing
    end
    cnt = Int(be32(img, 5))
    if cnt != be32(lab, 5)
        println(stderr, "Error: element counts of input files mismatch.")
        return nothing
    end
    if be32(img, 9) != 28 || be32(img, 13) != 28
        println(stderr, "Error: invalid input images.")
        return nothing
    end
    images = reshape(img[17:(16 + 784 * cnt)] ./ 255.0, 784, cnt)
    labels = Int.(reinterpret(Int8, lab[9:(8 + cnt)]))
    return (; images, labels)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <data path> <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    path = args[1]
    iter = parse(Int, args[2])

    # static Layer constructors run before main's srand(123): default seed 1
    g = CRand(1)
    init_c1 = layer_init(g, 25, 6)
    init_s1 = layer_init(g, 16, 1)
    init_f = layer_init(g, 216, 10)
    mknet() = (Layer((Int32(0), Int32(0), Float32[], Float32[]), 784), Layer(init_c1, 3456),
               Layer(init_s1, 216), Layer(init_f, 10))

    train_set = mnist_load(joinpath(path, "train-images.idx3-ubyte"), joinpath(path, "train-labels.idx1-ubyte"))
    test_set = mnist_load(joinpath(path, "t10k-images.idx3-ubyte"), joinpath(path, "t10k-labels.idx1-ubyte"))
    (train_set === nothing || test_set === nothing) && exit(1)

    input = zeros(Float32, 784)
    r = zeros(Float32, 10)
    # JIT warm-up on a separate network (the original's wall clock has no JIT)
    warm = mknet()
    learn(warm, train_set, 1, input, r; nimages = 2, verbose = false)
    test(warm, test_set, input, r; nimages = 2, verbose = false)
    @sprintf("error: %e\n", 0.0f0)

    net = mknet()
    JACC.synchronize()
    t1 = time_ns()
    learn(net, train_set, iter, input, r)
    test(net, test_set, input, r)
    t2 = time_ns()
    total_time = Float64((t2 - t1) ÷ 1000)
    @printf("Total time (learn + test) %f secs \n", total_time / 1.0e6)
end

main(ARGS)
