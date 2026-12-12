# Port of blas-gemm-cuda (followed over -omp, which has no check and prints a
# 2x2 block of C instead): C = alpha * B * A + beta * C with cublas<H|S|D>gemm,
# here LinearAlgebra.mul! on JACC arrays (cuBLAS on CUDA), checked bitwise
# against a simple GEMM kernel.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# M * K, K * N, row-major
@inline function matrix_mul(idx, a, b, c, M, K, N, alpha, beta)
    row, col = divrem((idx - 1) % Int32, N)
    s = zero(eltype(c))
    for k in Int32(0):K-Int32(1)
        s += a[row*K+k+1] * b[k*N+col+1]
    end
    c[row*N+col+1] = alpha * s + beta * c[row*N+col+1]
    return nothing
end

function rand_matrix!(g, M)
    for i in eachindex(M)  # row-major fill = linear order
        M[i] = crand(g) % 2
    end
end

function performance(m, n, k, avg_time)
    total_ops = Float64(m) * Float64(n) * Float64(k) * 2 + Float64(m) * Float64(n)
    @printf("Average GEMM execution time: %g (us), ", avg_time * 1e-3)
    perf = total_ops / avg_time
    scale = "G"
    if perf >= 1000
        perf /= 1000
        scale = "T"
    end
    @printf("%g %sFLOP/s\n", perf, scale)
end

function run_gemm_example(::Type{T}, m, k, n, repeat) where {T}
    alpha = T(2.0)
    beta = T(0.5)

    a = Vector{T}(undef, m * k)
    b = Vector{T}(undef, k * n)
    c = Vector{T}(undef, m * n)
    g = CRand(2)
    rand_matrix!(g, a)
    rand_matrix!(g, b)
    rand_matrix!(g, c)

    da = JACC.array(a); db = JACC.array(b)
    dc = JACC.array(c); dr = JACC.array(c)
    # cublasXgemm(N, N, n, m, k, B (ldb = n), A (lda = k), C (ldc = n)), column-major
    Bm = reshape(db, n, k); Am = reshape(da, k, m); Cm = reshape(dc, n, m)

    print("Checking BLAS GEMM.. ")
    JACC.parallel_for(range = m * n, f = matrix_mul,
                      args = (da, db, dr, Int32(m), Int32(k), Int32(n), alpha, beta),
                      sync = false, shmem_size = 0)
    mul!(Cm, Bm, Am, alpha, beta)
    c = Array(dc); r = Array(dr)
    println(reinterpret(UInt8, c) == reinterpret(UInt8, r) ? "PASS" : "FAIL")  # memcmp

    t = elapsed_ns() do
        for _ in 1:repeat
            mul!(Cm, Bm, Am, alpha, beta)
        end
    end
    performance(m, n, k, Float64(t) / repeat)
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <m> <k> <n> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    m, k, n, repeat = parse.(Int, args)

    println("\tRunning with half precision data type:")
    run_gemm_example(Float16, m, k, n, repeat)
    println("\tRunning with single precision data type:")
    run_gemm_example(Float32, m, k, n, repeat)
    println("\tRunning with double precision data type:")
    run_gemm_example(Float64, m, k, n, repeat)
end

main(ARGS)
