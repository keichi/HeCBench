# permute: split a QKV tensor (B, T, 3, NH, HS) into Q, K, V of shape (B, NH, T, HS).
# Ported from permute-cuda (helpers from qkv-cuda/common.h, as the CUDA build uses).
# Usage: julia --project=../jacc-common main.jl <batch size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RAND_MAX = 2147483647

function make_random_float(g, N)
    arr = Vector{Float32}(undef, N)
    for i in 1:N
        arr[i] = crand(g) / Float32(RAND_MAX) * 2.0f0 - 1.0f0  # range -1..1
    end
    return arr
end

# CPU code reference
function permuate_cpu(inp, q, k, v, B, T, C, NH)
    i = 1
    for b in 0:(B - 1), n in 0:(NH - 1), t in 0:(T - 1)
        for c in (n * (C ÷ NH)):((n + 1) * (C ÷ NH) - 1)
            q[i] = inp[b * T * 3 * C + t * 3 * C + c + 1]
            k[i] = inp[b * T * 3 * C + t * 3 * C + C + c + 1]
            v[i] = inp[b * T * 3 * C + t * 3 * C + 2 * C + c + 1]
            i += 1
        end
    end
end

# Q, K and V are the three consecutive (B*T*C)-element parts of `out`.
@inline function permute_kernel(i, out, inp, B::Int32, T::Int32, NH::Int32, d::Int32)
    # this kernel wants Q,K,V to all be of shape (B, NH, T, d)
    # but instead, we have a single tensor QKV (inp) of shape (B, T, 3, NH, d)
    idx = (i - 1) % Int32
    # Q[b][nh_][n][d_] = inp[b][n][0][nh_][d_]
    C = NH * d
    b = idx ÷ (C * T)
    rest = idx % (C * T)
    nh_ = rest ÷ (T * d)
    rest = rest % (T * d)
    n = rest ÷ d
    d_ = rest % d

    inp_idx = (b * T * Int32(3) * C) + (n * Int32(3) * C) + (Int32(0) * C) + (nh_ * d) + d_

    S = B * T * C
    @inbounds out[idx + 1] = inp[inp_idx + 1]
    @inbounds out[S + idx + 1] = inp[inp_idx + C + 1]
    @inbounds out[2 * S + idx + 1] = inp[inp_idx + 2 * C + 1]
    return nothing
end

function permute(out, inp, B, T, C, NH, block_size)
    # inp is (B, T, 3C) QKV
    HS = C ÷ NH  # head size
    # permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
    total_threads = B * T * C
    JACC.parallel_for(range = Int(total_threads), f = permute_kernel,
        args = (out, inp, Int32(B), Int32(T), Int32(NH), Int32(HS)),
        threads = block_size, shmem_size = 0, sync = true)
end

function validate_result(d_out, offset, cpu_reference, name, num_elements, tolerance::Float32)
    out_gpu = Array(view(d_out, (offset + 1):(offset + num_elements)))
    nfaults = 0
    epsilon = eps(Float32)
    for i in 1:num_elements
        # Skip masked elements
        isfinite(cpu_reference[i]) || continue
        # effective tolerance is based on expected rounding error (epsilon),
        # plus any specified additional tolerance
        t_eff = tolerance + abs(cpu_reference[i]) * epsilon
        # ensure correctness for all elements.
        if abs(cpu_reference[i] - out_gpu[i]) > t_eff
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, cpu_reference[i], out_gpu[i])
            nfaults += 1
            nfaults >= 10 && exit(1)
        end
    end
    nfaults > 0 && exit(1)
end

function benchmark_kernel(repeats, kernel, args...)
    elapsed_time = 0.0f0
    for _ in 1:repeats
        start = time_ns()
        kernel(args...)
        stop = time_ns()
        elapsed_time += Float32((stop - start) * 1e-6)
    end
    return elapsed_time / repeats
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <batch size> <repeat>")
        exit(1)
    end
    B = parse(Int, args[1])
    repeat_times = parse(Int, args[2])

    T = 1024
    C = 768
    NH = 12

    S = B * T * C

    # create host memory of random numbers (out, q, k and v are drawn after inp
    # in the original and then overwritten, so only inp is generated)
    g = CRand(1)
    inp = make_random_float(g, S * 3)
    q = Vector{Float32}(undef, S)
    k = Vector{Float32}(undef, S)
    v = Vector{Float32}(undef, S)

    permuate_cpu(inp, q, k, v, B, T, C, NH)

    # move to GPU
    d_inp = JACC.array(inp)
    d_out = JACC.zeros(Float32, S * 3)

    block_sizes = (32, 64, 128, 256, 512, 1024)

    for block_size in block_sizes
        @printf("Checking block size %d.\n", block_size)
        permute(d_out, d_inp, B, T, C, NH, block_size)
        validate_result(d_out, 0, q, "q", S, 1.0f-6)
        validate_result(d_out, B * T * C, k, "k", S, 1.0f-6)
        validate_result(d_out, 2 * B * T * C, v, "v", S, 1.0f-6)
    end
    @printf("All results match. Starting benchmarks.\n\n")

    # benchmark speed of the kernel
    for block_size in block_sizes
        elapsed_time = benchmark_kernel(repeat_times, permute, d_out, d_inp, B, T, C, NH, block_size)
        @printf("block_size %4d | time %f ms\n", block_size, elapsed_time)
    end
end

main(ARGS)
