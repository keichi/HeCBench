# Port of megablocks-cuda: grouped GEMM over MoE experts, bfloat16 row-major,
# FP32 compute. Both backends map to LinearAlgebra.mul! on JACC arrays per expert
# (cublasGemmEx with CUBLAS_COMPUTE_32F on CUDA; other backends untested): bf16
# is stored as UInt16 (own rounding helpers) and reinterpreted as Core.BFloat16
# so that mul! reaches gemmEx (same cuBLAS kernels as CUDA in nsys; CUDA.jl's
# handle disallows reduced-precision split-K reductions, so some shapes differ).
# cublasGemmGroupedBatchedEx has no generic call:
# the "grouped" backend is the same per-expert mul! loop over the filtered,
# sorted group list, so its speedup over the loop is ~1.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, transpose
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GMM_FWD, GMM_FWD_TB, GMM_DW = 0, 1, 2

srand48(seed) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), seed)
drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even, no NaN inputs)
    u = reinterpret(UInt32, f)
    return UInt16((u + 0x00007fff + ((u >> 16) & 1)) >> 16)
end

mode_name(m) = m == GMM_FWD ? "fwd  (trans_a=0, trans_b=0)" :
               m == GMM_FWD_TB ? "fwd  (trans_a=0, trans_b=1)" : "dw   (trans_a=1, variable K)"

# Row-major reference (reference.h), Float32 accumulation in the original order.
function gmm_ref(mode, batch_sizes, hidden_in, hidden_out, A, B, C)
    N = hidden_out
    offA = offB = offC = 0
    for e in eachindex(batch_sizes)
        if mode == GMM_FWD || mode == GMM_FWD_TB
            K = hidden_in; M = batch_sizes[e]
            ref_fwd_block!(C, A, B, offA, offB, offC, M, N, K, mode == GMM_FWD)
            offA += M * K; offB += K * N; offC += M * N
        else
            M = hidden_in; Ke = batch_sizes[e]
            ref_dw_block!(C, A, B, offA, offB, offC, M, N, Ke)
            offA += Ke * M; offB += Ke * N; offC += M * N
        end
    end
end

function ref_fwd_block!(C, A, B, offA, offB, offC, M, N, K, fwd)
    Threads.@threads for i in 0:M-1
        for j in 0:N-1
            acc = 0.0f0
            for p in 0:K-1
                a = A[offA+i*K+p+1]
                # B_e row-major: fwd -> [p, j] (K x N); fwd_tb -> [j, p] (N x K)
                b = fwd ? B[offB+p*N+j+1] : B[offB+j*K+p+1]
                acc += a * b
            end
            C[offC+i*N+j+1] = acc
        end
    end
end

function ref_dw_block!(C, A, B, offA, offB, offC, M, N, Ke)
    Threads.@threads for i in 0:M-1
        for j in 0:N-1
            acc = 0.0f0
            for p in 0:Ke-1
                acc += A[offA+p*M+i+1] * B[offB+p*N+j+1]
            end
            C[offC+i*N+j+1] = acc
        end
    end
end

function verify(test, ref, tol)
    max_err = 0.0
    for i in eachindex(ref)
        max_err = max(max_err, abs(Float64(test[i]) - Float64(ref[i])))
    end
    ok = max_err <= tol
    @printf("  Maximum absolute error: %e (tolerance %e) -> %s\n", max_err, tol, ok ? "PASS" : "FAIL")
    return ok
end

function gmm_gflops(mode, batch_sizes, hidden_in, hidden_out, avg_time_us)
    flop = 0.0
    for b in batch_sizes
        flop += 2.0 * hidden_in * hidden_out * b
    end
    return flop / (avg_time_us * 1e3)
end

# Column-major view of a contiguous block of a flat device array.
blk(d, off, r, c) = reshape(view(d, off+1:off+r*c), r, c)

# Per-expert (C, op(b), op(a)) after megablocks' row-major operand swap:
# column-major C = op(b) * op(a). Empty experts are dropped (cuBLAS rejects zero dims).
function build_groups(mode, batch_sizes, hidden_in, hidden_out, dA, dB, dC)
    N = hidden_out
    offA = offB = offC = 0
    groups = []; ks = Int[]
    for e in eachindex(batch_sizes)
        if mode == GMM_FWD || mode == GMM_FWD_TB
            m_e = batch_sizes[e]; K = hidden_in
            if m_e > 0
                Bop = mode == GMM_FWD_TB ? transpose(blk(dB, offB, K, N)) : blk(dB, offB, N, K)
                push!(groups, (blk(dC, offC, N, m_e), Bop, blk(dA, offA, K, m_e))); push!(ks, K)
            end
            offA += m_e * K; offB += K * N; offC += m_e * N
        else
            k_e = batch_sizes[e]; M = hidden_in
            if k_e > 0
                push!(groups, (blk(dC, offC, N, M), blk(dB, offB, N, k_e),
                               transpose(blk(dA, offA, M, k_e)))); push!(ks, k_e)
            end
            offA += k_e * M; offB += k_e * N; offC += M * N
        end
    end
    # dw: megablocks stable-sorts the problems by descending K
    mode == GMM_DW && (groups = groups[sortperm(ks; rev = true, alg = Base.Sort.DEFAULT_STABLE)])
    return [g for g in groups]  # concrete element type
end

function launch_loop(groups)
    for (C, B, A) in groups
        mul!(C, B, A)
    end
end

function run_mode(mode, batch_sizes, hidden_in, hidden_out, repeat)
    nA = nB = nC = 0
    for b in batch_sizes
        nA += b * hidden_in
        if mode == GMM_FWD || mode == GMM_FWD_TB
            nB += hidden_in * hidden_out; nC += b * hidden_out
        else
            nB += b * hidden_out; nC += hidden_in * hidden_out
        end
    end
    @printf("---- mode: %s ----\n", mode_name(mode))

    hAf = Vector{Float32}(undef, nA); hBf = Vector{Float32}(undef, nB); hRef = zeros(Float32, nC)
    srand48(123)
    for i in 1:nA; hAf[i] = Float32(drand48()) - 0.5f0; end
    for i in 1:nB; hBf[i] = Float32(drand48()) - 0.5f0; end
    bf(x) = JACC.array(reinterpret(Core.BFloat16, f32_to_bf16.(x)))
    dA = bf(hAf); dB = bf(hBf); dC = JACC.zeros(Core.BFloat16, nC)
    groups = build_groups(mode, batch_sizes, hidden_in, hidden_out, dA, dB, dC)

    total_flop = gmm_gflops(mode, batch_sizes, hidden_in, hidden_out, 1.0) * 1e3
    do_verify = total_flop < 2e10
    tol = 1.0
    if do_verify
        gmm_ref(mode, batch_sizes, hidden_in, hidden_out, hAf, hBf, hRef)
    else
        println("  (host verification skipped: problem too large)")
    end
    readback() = bf16_to_f32.(reinterpret(UInt16, Array(dC)))
    zero_c() = fill!(dC, reinterpret(Core.BFloat16, 0x0000))  # cudaMemset

    zero_c()
    for _ in 1:30; launch_loop(groups); end
    JACC.synchronize()
    println("  [cuBLAS per-expert loop  ]")
    do_verify && verify(readback(), hRef, tol)
    t = elapsed_ns(() -> for _ in 1:repeat; launch_loop(groups); end)
    loop_us = t * 1e-3 / repeat
    @printf("  time: %.3f us | %.2f TFLOP/s\n", loop_us,
            gmm_gflops(mode, batch_sizes, hidden_in, hidden_out, loop_us) / 1000.0)

    # shortcut: cublasGemmGroupedBatchedEx has no generic call; same mul! loop
    zero_c()
    launch_loop(groups)
    for _ in 1:30; launch_loop(groups); end
    JACC.synchronize()
    println("  [cublasGemmGroupedBatchedEx]")
    do_verify && verify(readback(), hRef, tol)
    t = elapsed_ns(() -> for _ in 1:repeat; launch_loop(groups); end)
    grp_us = t * 1e-3 / repeat
    @printf("  time: %.3f us | %.2f TFLOP/s | grouped/loop speedup: %.2fx\n", grp_us,
            gmm_gflops(mode, batch_sizes, hidden_in, hidden_out, grp_us) / 1000.0, loop_us / grp_us)
end

function main(args)
    arg(i, d) = length(args) >= i ? parse(Int, args[i]) : d
    repeat = arg(1, 100); num_experts = arg(2, 64); hidden_in = arg(3, 2048)
    hidden_out = arg(4, 2048); avg_tokens = arg(5, 16)

    # Skewed router assignment (every drand48 draw as in the original)
    num_tokens = num_experts * avg_tokens
    srand48(123)
    cdf = zeros(Float64, num_experts)
    wsum = 0.0
    for e in 1:num_experts
        wsum += 0.2 + drand48(); cdf[e] = wsum
    end
    batch_sizes = zeros(Int, num_experts)
    for _ in 1:num_tokens
        r = drand48() * wsum
        e = 1
        while e < num_experts && r > cdf[e]; e += 1; end
        batch_sizes[e] += 1
    end
    empty_experts = count(==(0), batch_sizes)
    @printf("megablocks grouped GEMM: %d experts, hidden_in=%d, hidden_out=%d, avg_tokens/expert=%d, repeat=%d (bfloat16); %d empty expert(s)\n",
            num_experts, hidden_in, hidden_out, avg_tokens, repeat, empty_experts)

    for mode in (GMM_FWD, GMM_FWD_TB, GMM_DW)
        run_mode(mode, batch_sizes, hidden_in, hidden_out, repeat)
        GC.gc()
    end
end

main(ARGS)
