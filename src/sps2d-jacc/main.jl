import JACC
JACC.@init_backend
using Printf
using SparseArrays, Adapt
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseSparseToDense of an M x N CSR matrix into a row-major dense matrix:
# the CSR arrays are the CSC arrays of the N x M transpose, adapted to the
# backend's CSC matrix; converting that to the backend's dense array type
# (CuArray(dS): cusparseSparseToDense on CUDA) gives the N x M column-major
# matrix, i.e. the M x N row-major one.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# spd2s-cuda/utils.h init_matrix
function init_matrix(num_rows, num_cols, nnz)
    n = num_rows * num_cols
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
    srand48(123)
    nz = Float32(nnz)
    matrix = Vector{Float32}(undef, n)
    for k in 1:n
        matrix[k] = d[k] >= nz ? 0.0f0 : Float32(drand48() + 1)
    end
    return matrix
end

# spd2s-cuda/utils.h init_csr, 1-based (Int32: the backend's CSC index type)
function init_csr(matrix, num_rows, num_cols, nnz)
    row_indices = Vector{Int32}(undef, num_rows + 1)
    values = Vector{Float32}(undef, nnz)
    col_indices = Vector{Int32}(undef, nnz)
    row_indices[1] = 1
    tmp = 0
    for i in 0:num_rows-1
        for j in 0:num_cols-1
            if matrix[i*num_cols+j+1] != 0
                tmp += 1
                values[tmp] = matrix[i*num_cols+j+1]
                col_indices[tmp] = j + 1
            end
        end
        row_indices[i+2] = tmp + 1
    end
    return row_indices, values, col_indices
end

function main(args)
    if length(args) != 4
        print("The function converts a sparse matrix into a MxN dense matrix\n")
        print("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <M> <N> <nnz> <repeat>\n", PROGRAM_FILE)
        print("nnz is the number of non-zero elements\n")
        return 1
    end
    m = parse(Int64, args[1])
    n = parse(Int64, args[2])
    h_nnz = parse(Int64, args[3])
    repeat = parse(Int32, args[4])
    num_rows, num_cols = m, n
    dense_size = m * n

    print("Initializing host matrices..\n")
    h_dense = init_matrix(num_rows, num_cols, h_nnz)
    offsets, values, columns = init_csr(h_dense, num_rows, num_cols, h_nnz)

    W = Base.typename(typeof(JACC.zeros(Float32, 1))).wrapper
    dS = adapt(W, SparseMatrixCSC(num_cols, num_rows, offsets, columns, values))

    d_dense = Ref(W(dS))  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            finalize(d_dense[])  # back to the pool before the next conversion
            d_dense[] = W(dS)
        end
    end
    @printf("Average execution time of SparseToDense_convert : %f (us)\n", (time * 1.0f-3) / repeat)

    h_dense_result = Array(d_dense[])
    correct = true
    nnz = 0
    for i in 1:dense_size
        if h_dense_result[i] != 0
            nnz += 1
        end
        if h_dense[i] != h_dense_result[i]
            @printf("@%d: %f != %f\n", i - 1, h_dense[i], h_dense_result[i])
            correct = false
            break
        end
    end
    if correct && nnz != h_nnz
        @printf("nnz: %d != %d\n", h_nnz, nnz)
        correct = false
    end
    if correct
        print("sparse2dense_csr_example test PASSED\n")
    else
        print("sparse2dense_csr_example test FAILED: wrong result\n")
    end
    return 0
end

exit(main(ARGS))
