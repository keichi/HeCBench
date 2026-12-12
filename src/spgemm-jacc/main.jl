import JACC
JACC.@init_backend
using Printf
using LinearAlgebra, SparseArrays, Adapt
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Despite its name this is cusparseSpMM (sparse A * dense B into dense C, all
# row-major). CSR: the CSR arrays of A are the CSC arrays of A^T (dS), and
# row-major B, C are column-major B^T, C^T, so mul!(Ct, Bt, dS) computes
# C^T = B^T * A^T, which cuSPARSE.jl hands to cusparseSpMM as CSR A times
# row-major B (the original call; 32-bit indices as the original).
# COO has no generic call (SparseArrays has no COO type): a JACC kernel, one
# item per (column of C, chunk of nonzeros), adding each row run atomically.
# The COO time measures that kernel, not cuSPARSE.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())

# spgemm-cuda/utils.h init_matrix (row-major; srand(123) each call, drand48 never seeded)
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

# 0-based COO arrays in row-major order
function init_coo(matrix, num_rows, num_cols, nnz)
    rows = Vector{Int32}(undef, nnz)
    cols = Vector{Int32}(undef, nnz)
    values = Vector{Float32}(undef, nnz)
    tmp = 0
    for i in 0:num_rows-1, j in 0:num_cols-1
        v = matrix[i*num_cols+j+1]
        if v != 0
            tmp += 1
            values[tmp] = v
            rows[tmp] = i
            cols[tmp] = j
        end
    end
    return rows, values, cols
end

# 1-based CSR arrays (Int32: the backend's CSC index type)
function init_csr(matrix, num_rows, num_cols, nnz)
    offsets = Vector{Int32}(undef, num_rows + 1)
    cols = Vector{Int32}(undef, nnz)
    values = Vector{Float32}(undef, nnz)
    offsets[1] = 1
    tmp = 0
    for i in 0:num_rows-1
        for j in 0:num_cols-1
            v = matrix[i*num_cols+j+1]
            if v != 0
                tmp += 1
                values[tmp] = v
                cols[tmp] = j + 1
            end
        end
        offsets[i+2] = tmp + 1
    end
    return offsets, values, cols
end

# serial per element as the original (double sum of float products); rows threaded
function gemm(A, B, A_num_cols, C_num_rows, C_num_cols)
    C = Vector{Float32}(undef, C_num_rows * C_num_cols)
    Threads.@threads for i in 0:C_num_rows-1
        for j in 0:C_num_cols-1
            s = 0.0
            for k in 0:A_num_cols-1
                s += Float64(A[i*A_num_cols+k+1] * B[k*C_num_cols+j+1])
            end
            C[i*C_num_cols+j+1] = Float32(s)
        end
    end
    return C
end

function verify_result(hA, hB, hC_tmp, k, m, n)
    print("Computing the reference SPGEMM results..\n")
    hC = gemm(hA, hB, k, m, n)
    correct = true
    for i in eachindex(hC)
        if abs(hC_tmp[i] - hC[i]) > 1.0f-2
            @printf("@%d %f != %f\n", i - 1, hC_tmp[i], hC[i])
            correct = false
            break
        end
    end
    if correct
        print("spgemm_example test PASSED\n")
    else
        print("spgemm_example test FAILED: wrong result\n")
    end
end

const CHUNK = 16  # nonzeros per item

# item t: column j of C (consecutive items, coalesced) and a chunk of CHUNK
# consecutive nonzeros; each row run is added atomically (C zeroed first, beta = 0)
@inline function coo_kernel(t, nnz, n, rows, cols, values, B, C)
    c, j = divrem((t - 1) % Int32, n % Int32)
    first = Int64(c) * CHUNK + 1
    last = min(first + CHUNK - 1, nnz)
    @inbounds begin
        r = rows[first]
        acc = values[first] * B[Int64(cols[first])*n+j+1]
        for e in first+1:last
            re = rows[e]
            if re != r
                JACC.@atomic :monotonic C[Int64(r)*n+j+1] += acc
                r = re
                acc = 0.0f0
            end
            acc += values[e] * B[Int64(cols[e])*n+j+1]
        end
        JACC.@atomic :monotonic C[Int64(r)*n+j+1] += acc
    end
    return nothing
end

function coo_spmm!(dC, nnz, n, d_rows, d_cols, d_values, dB)
    fill!(dC, 0.0f0)  # beta = 0
    JACC.parallel_for(range = n * cld(nnz, CHUNK), f = coo_kernel,
                      args = (nnz, n, d_rows, d_cols, d_values, dB, dC),
                      sync = false, shmem_size = 0)
end

function COO(m, k, n, a_nnz, repeat, verify)
    hA = init_matrix(m, k, a_nnz)
    rows, values, cols = init_coo(hA, m, k, a_nnz)
    hB = init_matrix(k, n, k * n)

    d_rows = JACC.array(rows)
    d_cols = JACC.array(cols)
    d_values = JACC.array(values)
    dB = JACC.array(hB)
    dC = JACC.array(Float32, m * n)

    coo_spmm!(dC, a_nnz, n, d_rows, d_cols, d_values, dB)  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            coo_spmm!(dC, a_nnz, n, d_rows, d_cols, d_values, dB)
        end
    end
    @printf("Average execution time of SPGEMM (COO) compute: %f (us)\n", (time * 1.0f-3) / repeat)

    if verify != 0
        verify_result(hA, hB, Array(dC), k, m, n)
    end
end

function CSR(m, k, n, a_nnz, repeat, verify)
    hA = init_matrix(m, k, a_nnz)
    offsets, values, cols = init_csr(hA, m, k, a_nnz)
    hB = init_matrix(k, n, k * n)

    dB = JACC.array(hB)
    dC = JACC.array(Float32, m * n)
    W = Base.typename(typeof(dB)).wrapper
    # CSR arrays of A (m x k) = CSC arrays of A^T (k x m)
    dS = adapt(W, SparseMatrixCSC(k, m, offsets, cols, values))
    Bt = reshape(dB, n, k)  # row-major B = column-major B^T
    Ct = reshape(dC, n, m)

    mul!(Ct, Bt, dS)  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            mul!(Ct, Bt, dS)
        end
    end
    @printf("Average execution time of SPGEMM (CSR) compute: %f (us)\n", (time * 1.0f-3) / repeat)

    if verify != 0
        verify_result(hA, hB, Array(dC), k, m, n)
    end
end

function main(args)
    if length(args) != 6
        print("Single-precision sparse matrix-dense matrix multiplication into dense matrix,\n")
        print("where the sparse matrix is represented in COO and CSR storage format\n")
        @printf("Usage %s <M> <K> <N> <A_nnz> <repeat> <verify>\n", PROGRAM_FILE)
        print("SPMM (A, B, C) where (A: M * K, B: K * N, C: M * N)\n")
        return 1
    end
    m, k, n, a_nnz, repeat, verify = (parse(Int, a) for a in args)

    COO(m, k, n, a_nnz, repeat, verify)
    CSR(m, k, n, a_nnz, repeat, verify)
    return 0
end

exit(main(ARGS))
