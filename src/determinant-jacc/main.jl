# Port of determinant-cuda: Cholesky factorisation of an 11x11 SPD matrix with
# cusolverDnSpotrf (lower) and the product of the factor's diagonal with
# thrust::reduce over a strided range. Here cholesky!(Hermitian(A, :L)) on a
# JACC array (cuSOLVER potrf on CUDA) and prod over a strided view of the
# diagonal (GPUArrays' generic mapreduce kernel, not thrust).
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: cholesky!, Hermitian
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    Nrows = 11
    Ncols = 11
    # symmetric, so row-major = column-major
    h_A = Float32[
         2  -2  -2  -2  -2  -2  -2  -2  -2  -2  -2
        -2   4   0   0   0   0   0   0   0   0   0
        -2   0   6   2   2   2   2   2   2   2   2
        -2   0   2   8   4   4   4   4   4   4   4
        -2   0   2   4  10  10  10  10  10  10  10
        -2   0   2   4  10  12  12  12  12  12  12
        -2   0   2   4  10  12  14  14  14  14  14
        -2   0   2   4  10  12  14  16  16  16  16
        -2   0   2   4  10  12  14  16  18  18  18
        -2   0   2   4  10  12  14  16  18  20  20
        -2   0   2   4  10  12  14  16  18  20  22]
    STRIDE = Nrows + 1

    d_A = JACC.array(h_A)
    diag = view(vec(d_A), 1:STRIDE:Nrows*Ncols)

    step() = (copyto!(d_A, h_A);
              cholesky!(Hermitian(d_A, :L); check = false);  # potrf, info not checked (as without -DDEBUG)
              prod(diag))

    det = step()  # warm-up (JIT); not in the original
    t = elapsed_ns() do
        for _ in 1:repeat
            det = step()
        end
    end
    @printf("Average execution time: %f (us)\n", (t * 1.0f-3) / repeat)

    result = det * det
    @printf("determinant = %f\n", result)
    println(abs(result - 2048) < 0.02f0 ? "PASS" : "FAIL")
end

main(ARGS)
