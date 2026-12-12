import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseAxpby (Y = alpha * X + beta * Y, X sparse) has no generic Julia call
# (axpby! on the backend's sparse vector falls back to scalar indexing): two
# JACC kernels, Y *= beta over the whole vector (skipped when beta == 1), then
# a scatter over the nonzeros. The port measures these kernels, not cuSPARSE.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# spaxpby-cuda/utils.h init_matrix. It reseeds srand(123) each call, so the
# shuffled d depends only on n: it is computed once for both matrices.
function shuffled(n)
    d = Vector{Float32}(undef, n)
    for i in 0:n-1
        d[i+1] = Float32(i)
    end
    g = CRand(123)
    for i in n:-1:1
        a = i - 1
        b = crand(g) % i
        if a != b
            d[a+1], d[b+1] = d[b+1], d[a+1]
        end
    end
    return d
end

function init_matrix(d, nnz)
    srand48(123)
    nz = Float32(nnz)
    matrix = Vector{Float32}(undef, length(d))
    for k in eachindex(d)
        matrix[k] = d[k] >= nz ? 0.0f0 : Float32(drand48() + 1)
    end
    return matrix
end

@inline function scale_kernel(i, y, beta)
    @inbounds y[i] = beta * y[i]
end

@inline function scatter_kernel(k, y, x_indices, x_values, alpha)
    @inbounds begin
        j = x_indices[k] + 1
        y[j] = alpha * x_values[k] + y[j]
    end
end

function axpby!(alpha, x_indices, x_values, beta, y, size, nnz)
    # beta == 1 leaves Y unchanged: skipped, as cuSPARSE does (nsys: only axpby_kernel, ~nnz time)
    if beta != one(beta)
        JACC.parallel_for(range = size, f = scale_kernel, args = (y, beta), sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = nnz, f = scatter_kernel, args = (y, x_indices, x_values, alpha),
                      sync = false, shmem_size = 0)
end

function main(args)
    if length(args) != 4
        print("The function computes the sum of a sparse vector and a dense vector ")
        print("in single-precision floating-point operations\n")
        print("for i=0 to n-1        \n")
        print("    Y[i] = beta * Y[i]\n")
        print("for i=0 to nnz-1      \n")
        print("    Y[X_indices[i]] += alpha * X_values[i]\n")
        print("\n")
        @printf("Usage %s <M> <N> <nnz> <repeat>\n", PROGRAM_FILE)
        print("The size of the vector (n) is M * N\n")
        print("nnz is the number of non-zero elements\n")
        return 1
    end
    m = parse(Int64, args[1])
    n = parse(Int64, args[2])
    nnz = parse(Int64, args[3])
    repeat = parse(Int32, args[4])
    size = m * n

    print("Initializing input matrices..\n")
    d = shuffled(size)
    hA = init_matrix(d, nnz)

    hA_indices = Vector{Int64}(undef, nnz)
    hA_values = Vector{Float32}(undef, nnz)
    k = 0
    for i in 1:size
        if hA[i] != 0
            k += 1
            hA_indices[k] = i - 1
            hA_values[k] = hA[i]
        end
    end

    hB = init_matrix(d, size)
    d = nothing
    print("Done\n")

    alpha = 1.0f0
    beta = 1.0f0

    dX_indices = JACC.array(hA_indices)
    dX_values = JACC.array(hA_values)
    # JIT warm-up on scratch arrays
    axpby!(alpha, JACC.array(Int64[0]), JACC.array(Float32[1]), beta, JACC.zeros(Float32, 1), 1, 1)
    dY = JACC.array(hB)

    time = elapsed_ns() do
        for i in 1:repeat
            axpby!(alpha, dX_indices, dX_values, beta, dY, size, nnz)
        end
    end
    @printf("Average execution time of SPAXPBY : %f (us)\n", (time * 1.0f-3) / repeat)

    hY = Array(dY)

    print("Computing the reference results..\n")
    # loops interchanged: each element's repeat updates are independent of the others
    Threads.@threads for i in 1:size
        b = hB[i]
        for r in 1:repeat
            b = alpha * hA[i] + beta * b
        end
        hB[i] = b
    end
    print("Done\n")

    correct = true
    for i in 1:size
        if abs(hY[i] - hB[i]) > 1.0f-2
            correct = false
            break
        end
    end
    if correct
        print("axpby_example test PASSED\n")
    else
        print("axpby_example test FAILED: wrong result\n")
    end
    return 0
end

exit(main(ARGS))
