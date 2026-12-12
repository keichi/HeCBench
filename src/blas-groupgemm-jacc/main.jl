# blas-groupgemm: MoE grouped GEMM, half in/out with FP32 compute.
# cublasGemmGroupedBatchedEx (one call) becomes one LinearAlgebra.mul! per
# group (cuBLAS gemmEx, Float16 x Float16 -> Float32, CUBLAS_COMPUTE_32F on
# CUDA) into a Float32 buffer, then one JACC launch rounding it to Float16:
# the same single rounding as the original's half output.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)
drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

@inline to_half(i, dst, src) = (dst[i] = Float16(src[i]); nothing)

function groupedGemm_ref(m, n, k, alpha, beta, A, B, C)
    Threads.@threads for g in eachindex(m)
        M, N, K = m[g], n[g], k[g]
        Ag, Bg, Cg = A[g], B[g], C[g]
        for j in 0:N-1, i in 0:M-1
            acc = 0.0f0
            for p in 0:K-1
                acc += Ag[i + p * M + 1] * Bg[p + j * K + 1]
            end
            Cg[i + j * M + 1] = alpha * acc + beta * Cg[i + j * M + 1]
        end
    end
end

function verify(test, ref, tol)
    max_err = 0.0
    for g in eachindex(ref), i in eachindex(ref[g])
        max_err = max(max_err, abs(Float64(test[g][i]) - Float64(ref[g][i])))
    end
    ok = max_err <= tol
    @printf("Maximum absolute error: %e (tolerance %e) -> %s\n", max_err, tol, ok ? "PASS" : "FAIL")
    return ok
end

function performance(m, n, k, avg_time_us)
    total_ops = sum(2.0 * m[g] * n[g] * k[g] for g in eachindex(m))
    perf = total_ops / (avg_time_us * 1e3)
    scale = "G"
    if perf >= 1000
        perf /= 1000; scale = "T"
    end
    @printf("Average execution time: %.3f (us) | performance: %.2f %sFLOP/s\n", avg_time_us, perf, scale)
end

function groupedGemm(name, ::Type{T}, m, n, k, repeat) where {T}
    println(">>>>>>>>>>>>>>> $name grouped GEMM >>>>>>>>>>>>>>>")
    groups = length(m)
    hAf = Vector{Vector{Float32}}(undef, groups); hBf = similar(hAf)
    hReff = [zeros(Float32, m[g] * n[g]) for g in 1:groups]
    srand48(123)
    for g in 1:groups
        hAf[g] = [Float32(drand48()) for _ in 1:m[g]*k[g]]
        hBf[g] = [Float32(drand48()) for _ in 1:k[g]*n[g]]
    end

    dA = [reshape(JACC.array(T.(hAf[g])), m[g], k[g]) for g in 1:groups]
    dB = [reshape(JACC.array(T.(hBf[g])), k[g], n[g]) for g in 1:groups]
    # all C matrices in one buffer, so the rounding to T is one launch
    coff = cumsum([0; m .* n])
    dC32 = JACC.array(Float32, coff[end])
    dC = JACC.array(T, coff[end])
    C32 = [reshape(view(dC32, coff[g]+1:coff[g+1]), m[g], n[g]) for g in 1:groups]
    alpha, beta = 1.0f0, 0.0f0

    launch() = begin
        for g in 1:groups
            mul!(C32[g], dA[g], dB[g], alpha, beta)
        end
        JACC.parallel_for(range = coff[end], f = to_half, args = (dC, dC32), sync = false, shmem_size = 0)
    end

    # Warmup and verify
    for r in 1:30
        launch()
    end
    JACC.synchronize()
    hC = Array(dC)
    hCf = [Float32.(hC[coff[g]+1:coff[g+1]]) for g in 1:groups]

    groupedGemm_ref(m, n, k, 1.0f0, 0.0f0, hAf, hBf, hReff)
    tol = T === Float16 ? 1.0 : (T === Float32 ? 1e-1 : 1e-3)
    verify(hCf, hReff, tol)

    # Benchmarking
    t = elapsed_ns() do
        for r in 1:repeat
            launch()
        end
    end
    performance(m, n, k, t * 1e-3 / repeat)
    foreach(finalize, dA); foreach(finalize, dB); finalize(dC32); finalize(dC)
end

function main(args)
    geti(i, d) = length(args) >= i ? parse(Int, args[i]) : d
    repeat = geti(1, 100)
    num_experts = geti(2, 64)
    hidden = geti(3, 2048)
    inter = geti(4, 2048)
    avg_tokens = geti(5, 16)

    num_tokens = num_experts * avg_tokens
    srand48(123)
    cdf = zeros(Float64, num_experts)
    wsum = 0.0
    for e in 1:num_experts
        wsum += 0.2 + drand48(); cdf[e] = wsum
    end
    m = zeros(Int, num_experts); n = fill(inter, num_experts); k = fill(hidden, num_experts)
    for t in 1:num_tokens
        r = drand48() * wsum
        e = 1
        while e < num_experts && r > cdf[e]
            e += 1
        end
        m[e] += 1
    end
    m[m .== 0] .= 1  # no empty groups

    @printf("MoE FFN grouped GEMM: %d experts, hidden(K)=%d, intermediate(N)=%d, repeat=%d\n",
            num_experts, hidden, inter, repeat)
    groupedGemm("Half precision", Float16, m, n, k, repeat)
end

main(ARGS)
