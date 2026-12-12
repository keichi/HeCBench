# gels: batched least squares (5x5, batch 2) for float, double and complex.
# cublasXgelsBatched becomes one JACC kernel, one item per batch matrix:
# Householder QR (LAPACK geqrf convention), Q^H b and back substitution in
# place, overwriting A and B like gels. The port measures this generic kernel,
# not cuBLAS (per-matrix qr! + ldiv! via cuSOLVER was ~8x slower: many
# launches and host syncs per 5x5 matrix).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One item per batch: A (m x n, column-major, lda) and b (ldb) at stride_a/b.
@inline function gels_kernel(p, m::Int32, n::Int32, lda::Int32, stride_a::Int32, stride_b::Int32, A, B)
    T = eltype(A)
    a0 = (p - 1) * stride_a; b0 = (p - 1) * stride_b
    for j in Int32(0):n-Int32(1)
        # Householder reflector H = I - tau v v^H with v[j] = 1 zeroing A[j+1:m, j]
        alpha = A[a0 + j + j * lda + 1]
        xnorm2 = zero(real(T))
        for i in j+Int32(1):m-Int32(1)
            xnorm2 += abs2(A[a0 + i + j * lda + 1])
        end
        if xnorm2 == 0 && imag(alpha) == 0
            continue  # tau = 0: H = I
        end
        beta = -copysign(sqrt(abs2(alpha) + xnorm2), real(alpha))
        tau = (beta - alpha) / beta
        scal = one(T) / (alpha - beta)
        for i in j+Int32(1):m-Int32(1)
            A[a0 + i + j * lda + 1] *= scal
        end
        A[a0 + j + j * lda + 1] = beta
        # apply H^H = I - conj(tau) v v^H to the remaining columns and to b
        for k in j+Int32(1):n-Int32(1)
            w = A[a0 + j + k * lda + 1]
            for i in j+Int32(1):m-Int32(1)
                w += conj(A[a0 + i + j * lda + 1]) * A[a0 + i + k * lda + 1]
            end
            w *= conj(tau)
            A[a0 + j + k * lda + 1] -= w
            for i in j+Int32(1):m-Int32(1)
                A[a0 + i + k * lda + 1] -= w * A[a0 + i + j * lda + 1]
            end
        end
        w = B[b0 + j + 1]
        for i in j+Int32(1):m-Int32(1)
            w += conj(A[a0 + i + j * lda + 1]) * B[b0 + i + 1]
        end
        w *= conj(tau)
        B[b0 + j + 1] -= w
        for i in j+Int32(1):m-Int32(1)
            B[b0 + i + 1] -= w * A[a0 + i + j * lda + 1]
        end
    end
    # back substitution R x = (Q^H b)[1:n]
    for j in n-Int32(1):Int32(-1):Int32(0)
        x = B[b0 + j + 1]
        for k in j+Int32(1):n-Int32(1)
            x -= A[a0 + j + k * lda + 1] * B[b0 + k + 1]
        end
        B[b0 + j + 1] = x / A[a0 + j + j * lda + 1]
    end
end

pr(x::Real) = @printf("%6.2f", x)
pr(x::Complex) = @printf("<%6.2f,%6.2f> ", real(x), imag(x))

function run_gels_batch_example(::Type{T}, repeat) where {T}
    m, n, nrhs = 5, 5, 1
    lda = m; stride_a = n * lda; ldb = m; stride_b = nrhs * ldb; batch_size = 2
    R = real(T)
    v(x) = T <: Complex ? T(0, R(x)) : T(R(x))

    A = v.([
        1.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.2, -0.4, -0.4, -0.8,
        1.0, 0.6, -0.2, 0.4, -1.2,
        1.0, 1.0, -1.0, 0.6, -0.8,
        1.0, 1.8, -0.6, 0.2, -0.6,

        0.2, -0.4, -0.4, -0.8, 0.0,
        0.4, 0.2, 0.8, -0.4, 0.0,
        0.4, -0.8, 0.2, 0.4, 0.0,
        0.8, 0.4, -0.4, 0.2, 0.0,
        0.0, 0.0, 0.0, 0.0, 1.0])
    B = v.([5.0, 3.6, -2.2, 0.8, -3.4,
            1.8, -0.6, 0.2, -0.6, 1.0])
    X = fill(one(T), 10)

    A_dev = JACC.array(T, stride_a * batch_size)
    B_dev = JACC.array(T, stride_b * batch_size)
    gels() = JACC.parallel_for(range = batch_size, f = gels_kernel,
        args = (Int32(m), Int32(n), Int32(lda), Int32(stride_a), Int32(stride_b), A_dev, B_dev),
        sync = false, shmem_size = 0)
    time = 0
    for i in 0:repeat
        copyto!(A_dev, A)
        copyto!(B_dev, B)
        t = elapsed_ns(gels)   # i = 0 is the untimed warm-up, as in the original
        i != 0 && (time += t)
    end
    @printf("Average kernel execution time : %f (us)\n", Float32(time * 1.0f-3) / repeat)

    copyto!(B, B_dev)
    bound = R === Float32 ? R(1e-6) : R(1e-8)
    passed = true
    println("Results:")
    for i in 0:batch_size-1
        for j in 0:n-1
            result = B[i * stride_b + j + 1]
            residual = result - X[j + i * m + 1]
            passed = passed && (result == result) && (sqrt(abs(real(residual * residual))) < bound)
            pr(result)
        end
        println()
    end
    finalize(A_dev); finalize(B_dev)

    if passed
        println("Calculations successfully finished")
    else
        println("ERROR: results mismatch!")
        println("Expected:")
        for i in 0:batch_size-1
            for j in 0:m-1
                pr(X[j + i * m + 1])
            end
            println()
        end
        return true
    end
    return false
end

function print_info()
    println()
    println("########################################################################")
    println("# Batched strided GELS example:")
    println("# ")
    println("# Computes least squares of a batch of matrices and right hand sides.")
    println("# Supported floating point type precisions:")
    println("#   float")
    println("#   double")
    println("#   std::complex<float>")
    println("#   std::complex<double>")
    println("# ")
    println("########################################################################")
    println()
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    print_info()
    failed = false
    println("Running with single precision real data type:")
    failed |= run_gels_batch_example(Float32, repeat)
    println("Running with single precision complex data type:")
    failed |= run_gels_batch_example(ComplexF32, repeat)
    println("Running with double precision real data type:")
    failed |= run_gels_batch_example(Float64, repeat)
    println("Running with double precision complex data type:")
    failed |= run_gels_batch_example(ComplexF64, repeat)
    exit(failed ? 1 : 0)
end

main(ARGS)
