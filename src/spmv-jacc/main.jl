import JACC
JACC.@init_backend
using Printf
using LinearAlgebra, SparseArrays, Adapt
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseSpMV with a CSR matrix -> mul!(y, transpose(dS), x), where dS is the
# backend's CSC matrix adapted from the CSC arrays of the transpose (= the CSR
# arrays; cusparseSpMV on CUDA, 32-bit indices instead of the original's 64-bit).
# cusparseSpMV with a COO matrix has no generic call (SparseArrays has no COO
# type): a JACC kernel over lane-strided tiles of 32 * CHUNK nonzeros, adding
# each row run atomically (coo_kernel).
# The COO time measures that kernel, not cuSPARSE.

const REAL = Float32

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

function init_vector(m)
    vector = Vector{REAL}(undef, m)
    for i in 1:m
        vector[i] = REAL(drand48())
    end
    return vector
end

function init_matrix(num_rows, nnz)
    n = num_rows * num_rows
    d = Vector{REAL}(undef, n)
    for i in 0:n-1
        d[i+1] = REAL(i)
    end
    g = CRand(123)
    for i in n:-1:1
        a = i - 1
        b = crand(g) % i
        if a != b
            d[a+1], d[b+1] = d[b+1], d[a+1]
        end
    end
    nz = REAL(nnz)
    matrix = Vector{REAL}(undef, n)
    for k in 1:n
        matrix[k] = d[k] >= nz ? zero(REAL) : REAL(drand48() + 1)
    end
    return matrix
end

# 1-based COO arrays in row-major order
function init_coo(matrix, num_rows, nnz)
    row_indices = Vector{Int64}(undef, nnz)
    col_indices = Vector{Int64}(undef, nnz)
    values = Vector{REAL}(undef, nnz)
    tmp = 0
    for i in 1:num_rows, j in 1:num_rows
        v = matrix[(i-1)*num_rows+j]
        if v != 0
            tmp += 1
            values[tmp] = v
            row_indices[tmp] = i
            col_indices[tmp] = j
        end
    end
    @assert tmp == nnz
    return row_indices, values, col_indices
end

# 1-based CSR arrays (Int32: the backend's CSC index type)
function init_csr(matrix, num_rows, nnz)
    row_indices = Vector{Int32}(undef, num_rows + 1)
    col_indices = Vector{Int32}(undef, nnz)
    values = Vector{REAL}(undef, nnz)
    row_indices[1] = 1
    tmp = 0
    for i in 1:num_rows
        for j in 1:num_rows
            v = matrix[(i-1)*num_rows+j]
            if v != 0
                tmp += 1
                values[tmp] = v
                col_indices[tmp] = j
            end
        end
        row_indices[i+1] = tmp + 1
    end
    @assert tmp == nnz
    return row_indices, values, col_indices
end

function check(A, B, n)
    diffsum = 0.0
    sum = 0.0
    for i in 1:n
        diffsum += abs(Float64(A[i]) - Float64(B[i]))
        sum += abs(Float64(B[i]))
    end
    return Float32(diffsum / sum)
end

# dense matrix vector multiply
@inline function mv_dense(i, num_rows, matrix, x, y)
    temp = zero(REAL)
    base = (i - 1) * num_rows
    @inbounds for j in 1:num_rows
        a = matrix[base+j]
        if a != zero(REAL)
            temp += a * x[j]
        end
    end
    @inbounds y[i] = temp
end

function reference(repeat, num_rows, x, matrix)
    d_x = JACC.array(x)
    d_matrix = JACC.array(matrix)
    d_y = JACC.array(REAL, num_rows)
    launch() = JACC.parallel_for(range = num_rows, f = mv_dense, args = (num_rows, d_matrix, d_x, d_y),
                                 threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    y = Array(d_y)
    finalize(d_matrix)
    return time, y
end

function spmv_csr(repeat, num_rows, x, nnz, matrix)
    row_indices, values, col_indices = init_csr(matrix, num_rows, nnz)
    d_x = JACC.array(x)
    d_y = JACC.array(REAL, num_rows)
    W = Base.typename(typeof(d_x)).wrapper
    # CSR arrays of A = CSC arrays of transpose(A)
    dS = adapt(W, SparseMatrixCSC(num_rows, num_rows, row_indices, col_indices, values))
    dA = transpose(dS)
    mul!(d_y, dA, d_x)  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            mul!(d_y, dA, d_x)
        end
    end
    return time, Array(d_y)
end

const CHUNK = 16  # nonzeros per item (8: 1.15-1.6 ms, 16: 1.0 ms, 64: 1.03 ms)

# Each group of 32 items covers a tile of 32 * CHUNK consecutive nonzeros,
# lane-strided (coalesced); each item adds each of its row runs atomically.
@inline function coo_kernel(t, nnz, rows, cols, values, x, y)
    w, lane = divrem((t - 1) % Int32, Int32(32))
    first = Int64(w) * (32 * CHUNK) + lane + 1
    if first <= nnz
        last = min(Int64(w + 1) * (32 * CHUNK), nnz)
        @inbounds begin
            r = rows[first]
            acc = values[first] * x[cols[first]]
            for k in first+32:32:last
                rk = rows[k]
                if rk != r
                    JACC.@atomic :monotonic y[r] += acc
                    r = rk
                    acc = zero(REAL)
                end
                acc += values[k] * x[cols[k]]
            end
            JACC.@atomic :monotonic y[r] += acc
        end
    end
    return nothing
end

function coo_spmv!(d_y, nnz, d_rows, d_cols, d_values, d_x)
    fill!(d_y, zero(REAL))  # beta = 0
    JACC.parallel_for(range = 32 * cld(nnz, 32 * CHUNK), f = coo_kernel,
                      args = (nnz, d_rows, d_cols, d_values, d_x, d_y),
                      sync = false, shmem_size = 0)
end

function spmv_coo(repeat, num_rows, x, nnz, matrix)
    row_indices, values, col_indices = init_coo(matrix, num_rows, nnz)
    d_rows = JACC.array(row_indices)
    d_cols = JACC.array(col_indices)
    d_values = JACC.array(values)
    d_x = JACC.array(x)
    d_y = JACC.array(REAL, num_rows)
    coo_spmv!(d_y, nnz, d_rows, d_cols, d_values, d_x)  # JIT warm-up
    time = elapsed_ns() do
        for i in 1:repeat
            coo_spmv!(d_y, nnz, d_rows, d_cols, d_values, d_x)
        end
    end
    return time, Array(d_y)
end

function main(args)
    if length(args) != 3
        @printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    nnz = parse(Int64, args[1])
    @assert nnz > 0
    num_rows = parse(Int64, args[2])
    @assert num_rows > 0
    repeat = parse(Int32, args[3])
    num_elems = num_rows * num_rows
    @assert nnz <= num_elems

    srand48(1 << 12)
    matrix = init_matrix(num_rows, nnz)
    x = init_vector(num_rows)
    elapsed, y_ref = reference(repeat, num_rows, x, matrix)
    @printf("Number of non-zero elements: %d\n", nnz)
    @printf("Number of rows in a square matrix: %d\n", num_rows)
    @printf("Sparsity: %f%%\n", (num_elems - nnz) * 1.0 / num_elems * 100.0)

    elapsed, y = spmv_csr(repeat, num_rows, x, nnz, matrix)
    @printf("Average kernel (CSR) execution time (ms): %f\n", elapsed * 1e-6 / repeat)
    @printf("Error rate: %f\n", check(y, y_ref, num_rows))

    elapsed, y = spmv_coo(repeat, num_rows, x, nnz, matrix)
    @printf("Average kernel (COO) execution time (ms): %f\n", elapsed * 1e-6 / repeat)
    @printf("Error rate: %f\n", check(y, y_ref, num_rows))
    return 0
end

exit(main(ARGS))
