# clink: LSTM inference (5 hidden units) over N copies of a sample sequence.
# Ported from clink-omp (checked against clink-cuda). Usage: julia --project=../jacc-common main.jl <repeat>
# The input and weight files are read from ../clink-cuda (extracted from its data.tar.gz).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N = 8192
const WGS = 256
const SAMPLE_TEST_LEN = 20000

const DATA_DIR = joinpath(@__DIR__, "..", "clink-cuda")

sigmoid(v) = 1.0f0 / (1.0f0 + exp(-v))
plainfma(a, b, c) = a * b + c

# One gate: state[j] = act(inW[off+j] * x + sum_i h[i] * intW[off*5 + j*5 + i] + intB[off+j]).
# `madd` is muladd in the kernel (nvcc contracts to FMA) and a*b+c in the CPU reference.
# The weights are tuples loaded once per work item (nvcc keeps the __restrict__ weights in
# registers; reloading them every step made the kernel 3.8x slower).
@inline function gate(act, madd, inW, intW, intB, off::Int, x::Float32, h::NTuple{5, Float32})
    ntuple(Val(5)) do j
        s = inW[off + j] * x
        for i in 1:5
            s = madd(h[i], intW[off * 5 + (j - 1) * 5 + i], s)
        end
        s += intB[off + j]
        act(s)
    end
end

@inline loadtuple(a, ::Val{n}) where {n} = ntuple(k -> (@inbounds a[k]), Val(n))

# One sequence (0-based gid); shared by the device kernel and the CPU reference.
@inline function lstm_seq(madd, gid::Int32, x_arr, inW_a, intW_a, intB_a, outW_a, outB, y_arr)
    inW = loadtuple(inW_a, Val(20))
    intW = loadtuple(intW_a, Val(100))
    intB = loadtuple(intB_a, Val(20))
    outW = loadtuple(outW_a, Val(5))
    z = (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
    h_state = z
    c_state = z
    @inbounds ob = outB[1]
    base = gid * Int32(SAMPLE_TEST_LEN)
    for t in Int32(0):Int32(SAMPLE_TEST_LEN - 1)
        @inbounds x = x_arr[base + t + Int32(1)]
        i_state = gate(sigmoid, madd, inW, intW, intB, 0, x, h_state)
        f_state = gate(sigmoid, madd, inW, intW, intB, 5, x, h_state)
        o_state = gate(sigmoid, madd, inW, intW, intB, 10, x, h_state)
        g_state = gate(tanh, madd, inW, intW, intB, 15, x, h_state)
        c_state = map((c, f, g, ii) -> madd(c, f, g * ii), c_state, f_state, g_state, i_state)
        h_state = map((c, o) -> tanh(c) * o, c_state, o_state)
        y = ob
        for j in 1:5
            y = madd(h_state[j], outW[j], y)
        end
        @inbounds y_arr[base + t + Int32(1)] = y
    end
    return nothing
end

lstm_kernel(i, x, inW, intW, intB, outW, outB, y) =
    lstm_seq(muladd, (i - 1) % Int32, x, inW, intW, intB, outW, outB, y)

function readfloats(path, count)
    toks = split(read(path, String))
    return [parse(Float32, toks[k]) for k in 1:count]
end

function init(input_filename, weight_filename, sample_input)
    path = joinpath(DATA_DIR, input_filename)
    isfile(path) || (println("File $input_filename cannot be opened for read."); exit(-1))
    s = readfloats(path, SAMPLE_TEST_LEN)
    # duplicate the sample using the first sample
    for i in 0:(N - 1)
        copyto!(sample_input, i * SAMPLE_TEST_LEN + 1, s, 1, SAMPLE_TEST_LEN)
    end
    path = joinpath(DATA_DIR, weight_filename)
    isfile(path) || (println("File $weight_filename cannot be opened for read."); exit(-1))
    w = readfloats(path, 20 + 100 + 20 + 5 + 1)
    inW, intW, intB, outW = w[1:20], w[21:120], w[121:140], w[141:145]
    outB = w[146:146]
    return inW, intW, intB, outW, outB
end

function lstm_n5(x, inW, intW, intB, outW, outB, y)
    d_x = JACC.array(x)
    d_inW = JACC.array(inW)
    d_intW = JACC.array(intW)
    d_intB = JACC.array(intB)
    d_outW = JACC.array(outW)
    d_outB = JACC.array(outB)
    d_y = JACC.zeros(Float32, N * SAMPLE_TEST_LEN)
    t = elapsed_ns() do
        JACC.parallel_for(range = N, f = lstm_kernel, threads = WGS, shmem_size = 0, sync = false,
                          args = (d_x, d_inW, d_intW, d_intB, d_outW, d_outB, d_y))
    end
    copyto!(y, Array(d_y))
    return Int(t)
end

function reference(x, inW, intW, intB, outW, outB, d_y)
    h_y = Vector{Float32}(undef, N * SAMPLE_TEST_LEN)
    Threads.@threads for gid in Int32(0):Int32(N - 1)
        lstm_seq(plainfma, gid, x, inW, intW, intB, outW, outB, h_y)
    end
    ok = true
    for i in 1:(N * SAMPLE_TEST_LEN)
        if abs(h_y[i] - d_y[i]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

# JIT warm-up of the kernel on a small scratch problem (first sequence only)
function warmup()
    x = JACC.zeros(Float32, SAMPLE_TEST_LEN)
    w = JACC.zeros(Float32, 100)
    y = JACC.zeros(Float32, SAMPLE_TEST_LEN)
    JACC.parallel_for(range = 1, f = lstm_kernel, threads = WGS, shmem_size = 0, sync = true,
                      args = (x, w, w, w, w, w, y))
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    sample_input = Vector{Float32}(undef, N * SAMPLE_TEST_LEN)
    infer1_out = Vector{Float32}(undef, N * SAMPLE_TEST_LEN)
    infer2_out = Vector{Float32}(undef, N * SAMPLE_TEST_LEN)

    warmup()
    kernel_time = 0
    for n in 0:(repeat - 1)
        inW, intW, intB, outW, outB = init("input.hpp", "weight_1.hpp", sample_input)
        start = time_ns()
        kernel_time += lstm_n5(sample_input, inW, intW, intB, outW, outB, infer1_out)
        println("Device offload time: ", (time_ns() - start) ÷ 1000000, " ms")
        n == 0 && reference(sample_input, inW, intW, intB, outW, outB, infer1_out)

        inW, intW, intB, outW, outB = init("input.hpp", "weight_2.hpp", sample_input)
        start = time_ns()
        kernel_time += lstm_n5(sample_input, inW, intW, intB, outW, outB, infer2_out)
        println("Device offload time: ", (time_ns() - start) ÷ 1000000, " ms")
        n == 0 && reference(sample_input, inW, intW, intB, outW, outB, infer2_out)
    end
    @printf("Average kernel time: %g ms\n", kernel_time * 1e-6 / (2 * repeat))
    println("Processing complete.")
end

main(ARGS)
