# wmma: D = alpha * (A x B) + beta * C with FP16 inputs and FP32 accumulation.
# Ported from wmma-cuda. NOT EXPRESSIBLE: the original measures WMMA tensor-core
# fragments (load_matrix_sync/mma_sync); JACC has no tensor cores, so each work
# item computes one output element with scalar FP32 FMAs instead.
# Usage: julia --project=../jacc-common main.jl <implementation> <M> <N> <K> <repeat> <verify>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WMMA_M = 16
const WMMA_N = 16
const WMMA_K = 16
const TILE_M = 64
const TILE_N = 64

# Matrix data initialization (srand(m * n) in the original has no effect)
function fill(::Type{T}, m, n) where {T}
    mat = Vector{T}(undef, m * n)
    for i in 0:m-1, j in 0:n-1
        value = (i * n + j) % 13
        mat[i * n + j + 1] = (value % 3) != 0 ? -T(value) : T(value)
    end
    return mat
end

# a and b are read as 16-byte vectors of 8 halves (lda = ldb = k, a multiple
# of 16): scalar 2-byte loads from 32 rows per warp were 60x slower.
const H8 = NTuple{8,VecElement{Float16}}

# impl0 re-reads C and recomputes D after every K step (as the original);
# impl1 does it once after the K loop. Both give the same result.
@inline function gemm_kernel(idx, cols::Int32, k::Int32, a, b, c, d, lda::Int32, ldb::Int32,
                             ldc::Int32, ldd::Int32, alpha::Float32, beta::Float32, per_step::Bool)
    i, j = divrem((idx - 1) % Int32, cols)  # i: row of D, j: column
    acc = 0.0f0
    out = 0.0f0
    n = Int32(0)
    @inbounds while n < k
        for h8 in n÷Int32(8):(n+Int32(WMMA_K))÷Int32(8)-Int32(1)
            va = a[(i * lda) ÷ Int32(8) + h8 + 1]
            vb = b[(j * ldb) ÷ Int32(8) + h8 + 1]
            for t in 1:8
                acc = muladd(Float32(va[t].value), Float32(vb[t].value), acc)
            end
        end
        if per_step
            out = alpha * acc + beta * c[i * ldc + j + 1]
        end
        n += Int32(WMMA_K)
    end
    if !per_step
        @inbounds out = alpha * acc + beta * c[i * ldc + j + 1]
    end
    @inbounds d[i * ldd + j + 1] = out
    return nothing
end

function gemm_cpu_h(m, n, k, a, b, c, d, lda, ldb, ldc, ldd, alpha, beta)
    for i in 0:m-1, j in 0:n-1
        accum = 0.0f0
        for h in 0:k-1
            accum += Float32(a[i * lda + h + 1]) * Float32(b[j * ldb + h + 1])
        end
        d[i * ldd + j + 1] = alpha * accum + beta * c[i * ldc + j + 1]
    end
end

function compareEqual(a, b, size, tolerance = 10.0)
    max_relative_error = 0.0
    for i in 1:size
        relative_error = abs(a[i] - b[i]) / (abs(a[i]) + abs(b[i]) + 1.0)
        if relative_error > max_relative_error || relative_error != relative_error
            max_relative_error = relative_error
        end
    end
    if max_relative_error != max_relative_error || max_relative_error > eps(Float32) * tolerance
        print("FAILED\n")
    else
        print("PASSED\n")
    end
    # std::cout prints NaN as nan
    println("Max relative error: ", isnan(max_relative_error) ? "nan" : @sprintf("%g", max_relative_error))
end

function gemm_wmma(impl, m, n, k, alpha::Float32, beta::Float32, repeat, verify)
    if impl == 0
        if m < WMMA_M || n < WMMA_N || k < WMMA_K || m % WMMA_M != 0 || n % WMMA_N != 0 || k % WMMA_K != 0
            print("Unsupported size!\n")
            return
        end
    else
        if m < TILE_M || n < TILE_N || k < WMMA_K || m % WMMA_M != 0 || n % WMMA_N != 0 || k % WMMA_K != 0 ||
           TILE_M ÷ WMMA_M * 32 * TILE_N ÷ WMMA_N > 1024
            print("Unsupported size!\n")
            return
        end
    end
    lda = k; ldb = k; ldc = n; ldd = ldc

    println("Initializing host data...")
    matrixA = fill(Float16, m, k)
    matrixB = fill(Float16, k, n)
    matrixC = fill(Float32, m, n)
    matrixD = Base.fill(NaN32, m * n)  # catches contamination

    println("Initializing device data...")
    d_a = JACC.array(matrixA)
    d_b = JACC.array(matrixB)
    d_c = JACC.array(matrixC)
    d_d = JACC.array(matrixD)

    a8 = reinterpret(H8, d_a)
    b8 = reinterpret(H8, d_b)
    println("Launching GEMM kernel...")
    # impl1's grid covers only whole 64 x 64 tiles
    rows, cols = impl == 0 ? (m, n) : (m ÷ TILE_M * TILE_M, n ÷ TILE_N * TILE_N)
    launch() = if impl == 0 || impl == 1
        JACC.parallel_for(range = rows * cols, f = gemm_kernel,
                          args = (Int32(cols), Int32(k), a8, b8, d_c, d_d, Int32(lda), Int32(ldb),
                                  Int32(ldc), Int32(ldd), alpha, beta, impl == 0),
                          sync = false, shmem_size = 0)
    end

    for w in 1:30  # warmup
        launch()
    end

    if verify != 0
        println("Validating result with reference...")
        copyto!(matrixD, d_d)
        matrixD_ref = Base.fill(NaN32, m * n)
        gemm_cpu_h(m, n, k, matrixA, matrixB, matrixC, matrixD_ref, lda, ldb, ldc, ldd, alpha, beta)
        compareEqual(matrixD, matrixD_ref, m * n)
    else
        println("Skip validating result with reference")
    end

    t = elapsed_ns() do
        for w in 1:repeat
            launch()
        end
    end
    elapsedTimeMs = Float64(t) * 1e-6
    gFlops = Float64(m) * n * (1.0 + 2.0 * k) * 1.0e-9
    tFlopsPerSec = gFlops * repeat / elapsedTimeMs

    println("BlkM, BlkN, BlkK, MatM, MatN, MatK, alpha, lda, ldb, beta, ldc, ldd, elapsedMs, Problem Size(GFlops), TFlops/s")
    @printf("%d, %d, %d, %d, %d, %d, %g, %d, %d, %g, %d, %d, %g, %g, %g\n", WMMA_M, WMMA_N, WMMA_K, m, n, k,
            alpha, lda, ldb, beta, ldc, ldd, elapsedTimeMs, gFlops, tFlopsPerSec)
    println("Finished!")
end

function main(args)
    if length(args) != 6
        println(" Incorrect parameters")
        print(" Usage: ", PROGRAM_FILE, "<implementation> <M> <N> <K> <repeat> <verify>\n\n")
        println("Dense matrix-matrix multiplication: D = alpha * (A * B) + beta * C")
        println("A: M * K, B: K * N, C: M * N, D: M * N")
        exit(-1)
    end
    impl, m, n, k, repeat, verify = parse.(Int, args)
    println(stderr, "wmma-jacc: tensor cores (WMMA) are not expressible in JACC; timing scalar FP32 FMAs instead")
    gemm_wmma(impl, m, n, k, 0.5f0, 2.0f0, repeat, verify)
end

main(ARGS)
