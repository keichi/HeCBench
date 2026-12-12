import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# LUT-GEMM (M = 1) with binary-coded quantized weights, from lut-gemm-cuda.
# The timed matmul runs nqmv_bias with K_TILE_SIZE = 32 (k_tile_idx 0). Its per-block
# __shared__ LUT (4 rows x 256 half entries per 32-wide K tile) is built by a separate
# launch into a global table (K/8 x 256 halves, L1/L2-resident), with the same half
# arithmetic; the main kernel is one item per (output pair, K tile) and adds its half2
# result with two Float16 atomics (atomicAdd on half2 in the original).
# Reference: cublasGemmEx (FP16 in/out, CUBLAS_COMPUTE_16F) -> LinearAlgebra.mul! on Float16
# matrices (CUDA.jl calls cublasGemmEx with COMPUTE_16F for Float16 = Float16 * Float16).

const RAND_MAX_ = 2147483647
const K_TILE_SIZE = 32
const M_TILE_SIZE = 2048

rand_bool(g) = crand(g) > (RAND_MAX_ ÷ 2)
function rand_fp64(g)
    s = rand_bool(g) ? 1.0 : -1.0
    r1 = crand(g)
    r2 = crand(g)
    return s * r1 / RAND_MAX_ * r2 / RAND_MAX_ * 1.0
end
rand_fp32(g) = Float32(rand_fp64(g) * 1.0f0)

@inline sgn(x, j) = Float16(Int32(2) * ((x >> j) & Int32(1)) - Int32(1))

# one item per (LUT row of 8 inputs, lut_x in 0..63): the original's lut_x_size is 64
# (256 threads / 4 rows), so entries 64..255 come from s = 6, 7 doubling steps
@inline function lut_kernel(i, lut, input)
    g = Int32(i - 1)
    row = g ÷ Int32(64)
    x = g - row * Int32(64)
    b = row * Int32(8)
    base = sgn(x, 0) * input[b+1] + sgn(x, 1) * input[b+2] + sgn(x, 2) * input[b+3] + sgn(x, 3) * input[b+4] +
           sgn(x, 4) * input[b+5] + sgn(x, 5) * input[b+6] + sgn(x, 6) * input[b+7] + sgn(x, 7) * input[b+8]
    v6 = Float16(2) * input[b+7]
    v7 = Float16(2) * input[b+8]
    o = row * Int32(256) + x + Int32(1)
    lut[o] = base
    e64 = base + v6
    lut[o+64] = e64
    lut[o+128] = base + v7
    lut[o+192] = e64 + v7
    return nothing
end

@inline function nqmv_bias_kernel(i, W, alpha, q_bias, lut, output, M, NUM_BITS, group_size)
    g = Int32(i - 1)
    half = M ÷ Int32(2)
    by = g ÷ half
    m = (g - by * half) * Int32(2)
    KT = Int32(K_TILE_SIZE ÷ 32)
    wbase = by * KT * NUM_BITS * M
    group_idx = (by * Int32(K_TILE_SIZE)) ÷ group_size
    lbase = by * Int32(K_TILE_SIZE ÷ 8) * Int32(256)

    reg_o0 = Float16(0)
    reg_o1 = Float16(0)
    let
        reg_a0 = q_bias[group_idx*M+m+1]
        reg_a1 = q_bias[group_idx*M+m+2]
        reg_t_o0 = Float16(0)
        reg_t_o1 = Float16(0)
        for kt in Int32(0):KT-Int32(1)
            l = lbase + kt * Int32(4) * Int32(256)
            reg_t_o0 += lut[l+256]; reg_t_o0 += lut[l+512]; reg_t_o0 += lut[l+768]; reg_t_o0 += lut[l+1024]
            reg_t_o1 += lut[l+256]; reg_t_o1 += lut[l+512]; reg_t_o1 += lut[l+768]; reg_t_o1 += lut[l+1024]
        end
        reg_o0 = muladd(reg_a0, reg_t_o0, reg_o0)
        reg_o1 = muladd(reg_a1, reg_t_o1, reg_o1)
    end
    for b in Int32(0):NUM_BITS-Int32(1)
        reg_t_o0 = Float16(0)
        reg_t_o1 = Float16(0)
        reg_a0 = alpha[group_idx*NUM_BITS*M+b*M+m+1]
        reg_a1 = alpha[group_idx*NUM_BITS*M+b*M+m+2]
        for kt in Int32(0):KT-Int32(1)
            l = lbase + kt * Int32(4) * Int32(256) + Int32(1)
            w = W[wbase+kt*NUM_BITS*M+b*M+m+1]
            reg_t_o0 += lut[l+Int32(w&0xff)]
            reg_t_o0 += lut[l+256+Int32((w>>8)&0xff)]
            reg_t_o0 += lut[l+512+Int32((w>>16)&0xff)]
            reg_t_o0 += lut[l+768+Int32((w>>24)&0xff)]
            w = W[wbase+kt*NUM_BITS*M+b*M+m+2]
            reg_t_o1 += lut[l+Int32(w&0xff)]
            reg_t_o1 += lut[l+256+Int32((w>>8)&0xff)]
            reg_t_o1 += lut[l+512+Int32((w>>16)&0xff)]
            reg_t_o1 += lut[l+768+Int32((w>>24)&0xff)]
        end
        reg_o0 = muladd(reg_a0, reg_t_o0, reg_o0)
        reg_o1 = muladd(reg_a1, reg_t_o1, reg_o1)
    end
    JACC.@atomic :monotonic output[m+1] += reg_o0
    JACC.@atomic :monotonic output[m+2] += reg_o1
    return nothing
end

# kernels.cu matmul: cudaMemset of the output, then nqmv_bias
function matmul!(output, input, q)
    fill!(output, Float16(0))
    JACC.parallel_for(range = q.K ÷ 8 * 64, f = lut_kernel, args = (q.lut, input), sync = false, shmem_size = 0)
    JACC.parallel_for(range = (q.M ÷ 2) * (q.K ÷ K_TILE_SIZE), f = nqmv_bias_kernel,
                      args = (q.bW, q.alpha, q.q_bias, q.lut, output, q.M, q.nb, q.group_size),
                      sync = false, threads = 256, shmem_size = 0)
    return nothing
end

function run_case(M, N, K, NUM_BITS, A_GROUP_SIZE, iter)
    num_groups = K ÷ A_GROUP_SIZE

    # makeRandomInput
    g = CRand(123)
    input = Vector{Float32}(undef, M * K)
    for m in 0:M-1, k in 0:K-1
        input[m*K+k+1] = rand_fp32(g)
    end

    # makeRandomWeight (qW = +-1 is not stored: dequantize reads the bits of bW)
    g = CRand(123)
    bW = Vector{UInt32}(undef, K ÷ 32 * NUM_BITS * N)
    for n in 0:N-1, b in 0:NUM_BITS-1, k in 0:32:K-1
        s = UInt32(0)
        for t in 0:31
            rand_bool(g) && (s |= UInt32(1) << t)
        end
        bW[k÷32*(NUM_BITS*N)+b*N+n+1] = s
    end

    # makeRandomAlpha
    g = CRand(123)
    alpha = Vector{Float32}(undef, num_groups * NUM_BITS * N)
    q_bias = Vector{Float32}(undef, num_groups * N)
    for gi in 0:num_groups-1, n in 0:N-1
        q_bias[gi*N+n+1] = rand_fp32(g) / Float32(1 << NUM_BITS)
        for b in 0:NUM_BITS-1
            alpha[gi*(NUM_BITS*N)+b*N+n+1] = rand_fp32(g) / Float32(1 << b)
        end
    end

    # dequantizeFrom_qW
    weight = Vector{Float32}(undef, K * N)
    Threads.@threads for n in 0:N-1
        for k in 0:K-1
            gi = k ÷ A_GROUP_SIZE
            w = q_bias[gi*N+n+1]
            for b in 0:NUM_BITS-1
                q = (bW[k÷32*(NUM_BITS*N)+b*N+n+1] >> (k % 32)) & 1 == 1 ? 1.0f0 : -1.0f0
                w += alpha[gi*(NUM_BITS*N)+b*N+n+1] * q
            end
            weight[k*N+n+1] = w
        end
    end

    d_input = JACC.array(Float16.(input))
    d_weight = JACC.array(Float16.(weight))
    d_cu_output = JACC.array(Float16, M * N)
    d_nq_output = JACC.array(Float16, M * N)

    # nqW.parsing (mSize = N, kSize = K)
    q = (bW = JACC.array(bW), alpha = JACC.array(Float16.(alpha)), q_bias = JACC.array(Float16.(q_bias)),
         lut = JACC.array(Float16, K ÷ 8 * 256), M = Int32(N), K = Int32(K), nb = Int32(NUM_BITS),
         group_size = Int32(K ÷ num_groups))
    JACC.synchronize()

    # checkErr: row-major C[M][N] = A[M][K] * W[K][N] is column-major C(N x M) = W(N x K) * A(K x M)
    mul!(reshape(d_cu_output, N, M), reshape(d_weight, N, K), reshape(d_input, K, M))
    fill!(d_nq_output, Float16(0))
    matmul!(d_nq_output, d_input, q)
    JACC.synchronize()
    o1 = Array(d_cu_output)
    o2 = Array(d_nq_output)
    err = 0.0
    for m in 0:M-1, n in 0:N-1
        err += abs(Float32(o1[m*N+n+1]) - Float32(o2[m*N+n+1]))
    end
    @printf("mean Error: %lf\n", err / (M * N))

    # lutgemm_latency
    matmul!(d_cu_output, d_input, q)
    JACC.synchronize()
    times = Float64[]
    for i in 1:iter
        t0 = time_ns()
        matmul!(d_cu_output, d_input, q)
        JACC.synchronize()
        push!(times, Float64(time_ns() - t0) * Float64(1.0f-6))  # double l = t * 1e-6f
    end
    @printf("latency min : %.5fms, max : %.5fms, avg:%.5f\n", minimum(times), maximum(times), sum(times) / length(times))

    foreach(finalize, (d_input, d_weight, d_cu_output, d_nq_output, q.bW, q.alpha, q.q_bias, q.lut))
    GC.gc()
end

function test_case(H, repeat)
    @printf("M = 1, N = %d, K = %d\n", 4 * H, H)
    @printf("LUT-GEMM [INT8, FP16, FP16]\t")
    run_case(1, H * 4, H, 8, 128, repeat)
    @printf("LUT-GEMM [INT4, FP16, FP16]\t")
    run_case(1, H * 4, H, 4, 128, repeat)
    @printf("LUT-GEMM [INT3, FP16, FP16]\t")
    run_case(1, H * 4, H, 3, 128, repeat)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <test case> <repeat>\n", PROGRAM_FILE)
        @printf("Case 0: K = 1024\n")
        @printf("Case 1: K = 4096\n")
        @printf("Default: K = 12288\n")
        return 1
    end
    option = parse(Int, args[1])
    repeat = parse(Int, args[2])
    if option == 0
        test_case(1024, repeat)
    elseif option == 1
        test_case(4096, repeat)
    else
        test_case(12288, repeat)
    end
    return 0
end

main(ARGS)
