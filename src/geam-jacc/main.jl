# Port of geam-cuda: matrix transpose with cublas<S|D>geam (C = A^T), here
# LinearAlgebra.transpose! on JACC arrays, which reaches cuBLAS geam on CUDA.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: transpose!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function transpose_test(::Type{T}, g, nrow, ncol, repeat) where {T}
    sz = nrow * ncol
    matrix = Vector{T}(undef, sz)
    for i in 1:sz
        matrix[i] = T(crand(g) % 13)
    end

    matrixT = Vector{T}(undef, sz)
    t0 = time_ns()
    for i in 0:nrow-1, j in 0:ncol-1
        matrixT[j*nrow+i+1] = matrix[i*ncol+j+1]
    end
    t = Float64(time_ns() - t0)
    @printf("Host: serial matrix transpose time = %f (ms)\n", t * 1.0f-6)

    d_matrix = JACC.array(matrix)
    d_matrixT = JACC.array(T, sz)
    # column-major views as cuBLAS sees them: A is ncol x nrow (lda = ncol), C is nrow x ncol
    A = reshape(d_matrix, ncol, nrow)
    C = reshape(d_matrixT, nrow, ncol)

    t = 0.0
    warmup = 4
    for i in 0:repeat+warmup-1
        dt = elapsed_ns(() -> transpose!(C, A))
        i >= warmup && (t += dt)
    end
    @printf("Device: average matrix transpose time = %f (ms)\n", (t * 1.0f-6) / repeat)

    h_matrixT = Array(d_matrixT)
    println(h_matrixT == matrixT ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 3
        @printf("Usage %s <matrix row> <matrix col> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nrow = parse(Int, args[1]); ncol = parse(Int, args[2]); repeat = parse(Int, args[3])
    if nrow <= 0 || ncol <= 0 || repeat < 0
        println("Error: invalid inputs")
        exit(1)
    end
    g = CRand(1)
    @printf("----------------FP32 transpose matrix (%d x %d)----------------\n", nrow, ncol)
    transpose_test(Float32, g, nrow, ncol, repeat)
    @printf("----------------FP64 transpose matrix (%d x %d)----------------\n", nrow, ncol)
    transpose_test(Float64, g, nrow, ncol, repeat)
end

main(ARGS)
