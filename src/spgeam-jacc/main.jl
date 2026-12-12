import JACC
JACC.@init_backend
using Printf
using SparseArrays, Adapt
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Despite its name this is cusparseCsr2cscEx2 (CSR A -> CSC A, i.e. the CSR
# arrays of A^T). The CSR arrays of A are the CSC arrays of A^T (dS), so
# copy(transpose(dS)) is the CSC matrix of A; on CUDA it runs
# cusparseCsr2cscEx2 (ALG1, as the original) after zero-filling three newly
# allocated output arrays each call (the original reuses its outputs).
# Indices are 1-based Int32 (the backend's sparse index type); compared 0-based.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())

# spgeam-sycl/utils.h init_matrix (row-major; drand48 never seeded)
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
    nz = Float32(nnz)
    matrix = Vector{Float32}(undef, n)
    for k in 1:n
        matrix[k] = d[k] >= nz ? 0.0f0 : Float32(drand48() + 1)
    end
    return matrix
end

# CSR arrays with index base `base`
function init_csr(matrix, num_rows, num_cols, nnz, base)
    offsets = Vector{Int32}(undef, num_rows + 1)
    cols = Vector{Int32}(undef, nnz)
    values = Vector{Float32}(undef, nnz)
    offsets[1] = base
    tmp = 0
    for i in 0:num_rows-1
        for j in 0:num_cols-1
            v = matrix[i*num_cols+j+1]
            if v != 0
                tmp += 1
                values[tmp] = v
                cols[tmp] = j + base
            end
        end
        offsets[i+2] = tmp + base
    end
    return offsets, values, cols
end

function transpose_dense(A, A_num_cols, A_num_rows)
    B = Vector{Float32}(undef, A_num_cols * A_num_rows)
    for i in 0:A_num_cols-1
        for j in 0:A_num_rows-1
            B[i*A_num_rows+j+1] = A[j*A_num_cols+i+1]
        end
    end
    return B
end

function main(args)
    if length(args) != 5
        print("The function performs an out-of-place transpose of a sparse matrix into a new one,")
        print("where the input sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <M> <K> <nnz> <repeat> <verify>\n", PROGRAM_FILE)
        print("Input matrix A: M * K\n")
        print("Output matrix B: K * M\n")
        return 1
    end
    m, k, a_nnz, repeat, verify = (parse(Int, a) for a in args)
    B_num_rows = k
    B_num_cols = m

    hA = init_matrix(m, k, a_nnz)
    offsets, values, cols = init_csr(hA, m, k, a_nnz, 1)

    dA_values = JACC.array(values)
    W = Base.typename(typeof(dA_values)).wrapper
    # CSR arrays of A (m x k) = CSC arrays of A^T (k x m)
    dS = adapt(W, SparseMatrixCSC(k, m, offsets, cols, values))
    dT = transpose(dS)

    dB = Ref(copy(dT))  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            dB[] = copy(dT)
        end
    end
    @printf("Average execution time of cuSparse csr2cscEx2 : %f (us)\n", (time * 1.0f-3) / repeat)

    if verify != 0
        print("Computing the reference results..\n")
        hB = transpose_dense(hA, k, m)
        hB_offsets, hB_values, hB_rows = init_csr(hB, B_num_rows, B_num_cols, a_nnz, 0)

        S = dB[]  # CSC of A = CSR of B = A^T
        hB_offsets_tmp = Array(SparseArrays.getcolptr(S)) .- Int32(1)
        hB_rows_tmp = Array(rowvals(S)) .- Int32(1)
        hB_values_tmp = Array(nonzeros(S))

        correct = true
        for i in 1:B_num_rows+1
            if hB_offsets_tmp[i] != hB_offsets[i]
                correct = false
                break
            end
        end
        for i in 1:a_nnz
            if hB_rows_tmp[i] != hB_rows[i] || abs(hB_values_tmp[i] - hB_values[i]) > 1.0f-2
                correct = false
                break
            end
        end
        if correct
            print("spgeam_example test PASSED\n")
        else
            print("spgeam_example test FAILED: wrong result\n")
        end
    end
    return 0
end

exit(main(ARGS))
