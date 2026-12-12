import JACC
JACC.@init_backend
using Printf
using SparseArrays
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseDenseToSparse (row-major dense -> CSR) -> sparse(dAt): the row-major
# M x N matrix is the column-major N x M matrix A^T, whose CSC arrays are the
# CSR arrays of A; on CUDA, sparse() runs cusparseDenseToSparse (analysis +
# convert). Each call also allocates the result and reads nnz back to the
# host, which the original does once outside the timed loop.
# Indices are 1-based Int32 (the backend's sparse index type) instead of the
# original's 0-based int64; they are compared 0-based.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# spd2s-cuda/utils.h init_matrix (row-major)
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

# 0-based CSR arrays
function init_csr(matrix, num_rows, num_cols, nnz)
    offsets = Vector{Int64}(undef, num_rows + 1)
    cols = Vector{Int64}(undef, nnz)
    values = Vector{Float32}(undef, nnz)
    offsets[1] = 0
    tmp = 0
    for i in 0:num_rows-1
        for j in 0:num_cols-1
            v = matrix[i*num_cols+j+1]
            if v != 0
                tmp += 1
                values[tmp] = v
                cols[tmp] = j
            end
        end
        offsets[i+2] = tmp
    end
    return offsets, values, cols
end

function check(nnz, h_nnz, num_rows, offsets, cols, values, offsets_ref, cols_ref, values_ref)
    if h_nnz != nnz
        @printf("nnz: %ld != %ld\n", h_nnz, nnz)
        return false
    end
    for i in 1:num_rows+1
        if offsets[i] != offsets_ref[i]
            @printf("rowidx: @%ld %ld != %ld\n", i - 1, offsets[i], offsets_ref[i])
            return false
        end
    end
    # the routine does not guarantee the column indices to be sorted
    sort!(cols); sort!(values); sort!(cols_ref); sort!(values_ref)
    for i in 1:nnz
        if cols[i] != cols_ref[i]
            @printf("colidx: @%ld %ld != %ld\n", i - 1, cols[i], cols_ref[i])
            return false
        end
    end
    for i in 1:nnz
        if values[i] != values_ref[i]
            @printf("value: @%ld %f != %f\n", i - 1, values[i], values_ref[i])
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 4
        print("The function converts a dense MxN matrix into a sparse matrix\n")
        print("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <M> <N> <nnz> <repeat>\n", PROGRAM_FILE)
        print("nnz is the number of non-zero elements\n")
        return 1
    end
    m = parse(Int64, args[1])
    n = parse(Int64, args[2])
    h_nnz = parse(Int64, args[3])
    repeat = parse(Int32, args[4])

    print("Initializing host matrices..\n")
    h_dense = init_matrix(m, n, h_nnz)
    offsets_ref, values_ref, cols_ref = init_csr(h_dense, m, n, h_nnz)

    d_dense = JACC.array(h_dense)
    h_dense = nothing
    dAt = reshape(d_dense, n, m)  # row-major A = column-major A^T

    dS = Ref(sparse(dAt))  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            dS[] = sparse(dAt)
        end
    end
    @printf("Average execution time of DenseToSparse_convert : %f (us)\n", (time * 1.0f-3) / repeat)

    S = dS[]  # CSC of A^T = CSR of A
    nnz = length(nonzeros(S))
    offsets = Array(SparseArrays.getcolptr(S)) .- 1
    cols = Array(rowvals(S)) .- 1
    values = Array(nonzeros(S))

    if check(nnz, h_nnz, m, offsets, cols, values, offsets_ref, cols_ref, values_ref)
        print("dense2sparse_csr_example test PASSED\n")
    else
        print("dense2sparse_csr_example test FAILED: wrong result\n")
    end
    return 0
end

exit(main(ARGS))
