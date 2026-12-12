# blas-gemmBatched: <num> batched (size x size) * (size x 1) products.
# cublasXgemmBatched (pointer lists) becomes one JACC kernel, one item per
# (batch, row): the port measures a generic batched-GEMV kernel, not cuBLAS.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)
drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

# Hgemm computes in half (CUBLAS_COMPUTE_16F): accumulate in T.
@inline function gemv_batched(i, m::Int32, k::Int32, lda::Int32, ldb::Int32, ldc::Int32,
                              alpha, A, B, C, Aoff, Boff, Coff)
    p, r = divrem((i - 1) % Int32, m)
    ao = Aoff[p + 1]; bo = Boff[p + 1]
    acc = zero(eltype(C))
    for kk in Int32(0):k-Int32(1)
        acc += A[ao + r + kk * lda + 1] * B[bo + kk + 1]
    end
    C[Coff[p + 1] + r + 1] = alpha * acc   # beta = 0: C is not read
end

function gemmBatched_ref(num, upper, M, K, alpha, A, lda, B, ldb, C, ldc)
    Threads.@threads for p in 0:num-1
      for m in 0:M-1
        c = zero(eltype(C))
        for k in 0:K-1
            c += A[p * upper * upper + m + k * lda + 1] * B[p * upper + k + 1]
        end
        C[p * upper + m + 1] = alpha * c
      end
    end
end

function performance(m, n, k, avg_time)
    perf = Float64(m) * n * k * 2 / avg_time
    scale = "G"
    if perf >= 1000
        perf /= 1000; scale = "T"
    end
    @printf("%g %sFLOP/s\n", perf, scale)
end

function gemmBatched(::Type{T}, lower, upper, num, reps, verbose) where {T}
    verbose && println("initializing inputs")
    matrices = Vector{T}(undef, upper * upper * num)
    vectors = Vector{T}(undef, upper * num)
    srand48(48)
    for i in eachindex(matrices); matrices[i] = T(drand48()); end
    for i in eachindex(vectors); vectors[i] = T(drand48()); end

    verbose && println("allocating device variables")
    dM = JACC.array(matrices)
    dV = JACC.array(vectors)
    dR = JACC.array(T, upper * num)
    # pointer lists as element offsets
    dAo = JACC.array(Int32[upper * upper * i for i in 0:num-1])
    dBo = JACC.array(Int32[upper * i for i in 0:num-1])
    dCo = JACC.array(Int32[upper * i for i in 0:num-1])
    lda = ldb = ldc = Int32(upper)
    alpha = one(T)
    result = Vector{T}(undef, upper * num)
    result_ref = Vector{T}(undef, upper * num)

    for size in lower:upper
        verbose && println("running with <size x size> x <size x 1> ", size)
        m = Int32(size); n = 1; k = Int32(size)
        launch() = JACC.parallel_for(range = num * size, f = gemv_batched,
            args = (m, k, lda, ldb, ldc, alpha, dM, dV, dR, dAo, dBo, dCo),
            sync = false, shmem_size = 0)
        s = 0.0
        for rep in 0:reps
            elapsed = elapsed_ns(launch) * 1e-3
            rep != 0 && (s += elapsed)
            verbose && @printf("size %d: %g us; %g us per operation\n", size, elapsed, elapsed / num)
        end
        @printf("size %d average execution time: %g us; %g us per operation; floating-point operations per second: ",
                size, s / reps, s / reps / num)
        performance(m, n, k, 1e3 * (s / reps / num))

        if T === Float64
            copyto!(result, dR)
            gemmBatched_ref(num, upper, size, size, alpha, matrices, lda, vectors, ldb, result_ref, ldc)
            for i in 0:num-1
                for j in 0:m-1
                    a = result[i * upper + j + 1]; b = result_ref[i * upper + j + 1]
                    if abs(a - b) > 1e-6
                        @printf("Mismatch at batch index %d: %g!=%g\n", i, a, b)
                        break   # like the original: leaves the row loop only
                    end
                end
            end
        end
    end
    finalize(dM); finalize(dV); finalize(dR)
    GC.gc()
end

function main(args)
    lower, upper, num, reps, verbose = 2, 100, 25000, 10, false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-v"
            verbose = true; i += 1; continue
        end
        opt = a[1:2]; val = length(a) > 2 ? a[3:end] : args[i += 1]
        v = parse(Int, val)
        opt == "-l" ? (lower = v) : opt == "-u" ? (upper = v) : opt == "-n" ? (num = v) :
        opt == "-r" ? (reps = v) : (println(stderr, "invalid argument: ", a); exit(1))
        i += 1
    end
    println("running with lower: $lower upper: $upper num: $num reps: $reps")
    println(">>>>>>>>>>>>>>> Half precision gemmBatched >>>>>>>>>>>>>>> ")
    gemmBatched(Float16, lower, upper, num, reps, verbose)
    println(">>>>>>>>>>>>>>> Single precision gemmBatched >>>>>>>>>>>>>>> ")
    gemmBatched(Float32, lower, upper, num, reps, verbose)
    println(">>>>>>>>>>>>>>> Double precision gemmBatched >>>>>>>>>>>>>>> ")
    gemmBatched(Float64, lower, upper, num, reps, verbose)
end

main(ARGS)
