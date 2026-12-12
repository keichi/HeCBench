import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseSDDMM (strided-batched CSR C = alpha * A * B + beta * C at C's
# nonzeros, row-major dense A, B) has no generic Julia call: a JACC kernel,
# one item per nonzero (row found by binary search in the CSR offsets),
# Float32 dot product over k. The port measures this kernel, not cuSPARSE.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())

# sddmm-batch-cuda/utils.h init_matrix reseeds srand(123) each call, so the
# shuffle depends only on n: cached per n. drand48 is never seeded.
const SHUFFLED = Dict{Int,Vector{Float32}}()

function shuffled(n)
    get!(SHUFFLED, n) do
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
        d
    end
end

function init_matrix!(matrix, num_rows, num_cols, nnz)
    d = shuffled(num_rows * num_cols)
    nz = Float32(nnz)
    for k in eachindex(d)
        matrix[k] = d[k] >= nz ? 0.0f0 : Float32(drand48() + 1)
    end
end

# 0-based CSR arrays
function init_csr!(offsets, values, cols, matrix, num_rows, num_cols)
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
end

# the original's sddmm computes the whole dense C = A * B (double sum of float
# products) and gathers C's nonzeros; only those entries are computed here,
# with the same per-entry arithmetic
function sddmm!(result, A, B, offsets, cols, A_num_cols, C_num_rows, C_num_cols)
    Threads.@threads for row in 0:C_num_rows-1
        for i in offsets[row+1]:offsets[row+2]-1
            col = cols[i+1]
            s = 0.0
            for k in 0:A_num_cols-1
                s += Float64(A[row*A_num_cols+k+1] * B[k*C_num_cols+col+1])
            end
            result[i+1] = Float32(s)
        end
    end
end

@inline function sddmm_kernel(t, nnz, m, k, n, A, B, offsets, cols, values, alpha, beta)
    bi, j = divrem((t - 1) % Int32, nnz % Int32)
    @inbounds begin
        # row: the last r with offsets[r] <= j, within this batch's m + 1 offsets
        ob = Int64(bi) * (m + 1)
        lo = Int32(0)
        hi = Int32(m)
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if offsets[ob+mid+1] <= j
                lo = mid
            else
                hi = mid
            end
        end
        col = cols[t]
        a0 = Int64(bi) * (m * k) + Int64(lo) * k
        b0 = Int64(bi) * (k * n) + col + 1
        s = 0.0f0
        for kk in 0:k-1
            s += A[a0+kk+1] * B[b0+Int64(kk)*n]
        end
        values[t] = alpha * s + beta * values[t]
    end
    return nothing
end

function main(args)
    if length(args) != 7
        print("Single-precision batched dense matrix - dense matrix multiplication into sparse matrix,\n")
        print("where the sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <number of batches> <M> <K> <N> <number of non-zero elements> <repeat> <verify>\n", PROGRAM_FILE)
        print("SDDM (A, B, C) where (A: M * K, B: K * N, C: M * N)\n")
        return 1
    end
    b, m, k, n, nnz, repeat, verify = (parse(Int, a) for a in args)
    A_size = m * k
    B_size = k * n
    C_size = m * n

    hA = Vector{Float32}(undef, b * A_size)
    hB = Vector{Float32}(undef, b * B_size)
    hC = Vector{Float32}(undef, C_size)  # one batch at a time: only its CSR arrays are used
    hC_values = Vector{Float32}(undef, b * nnz)
    hC_columns = Vector{Int32}(undef, b * nnz)
    hC_offsets = Vector{Int32}(undef, b * (m + 1))
    hC_result = Vector{Float32}(undef, b * nnz)

    for i in 0:b-1
        init_matrix!(view(hA, i*A_size+1:(i+1)*A_size), m, k, A_size)
        init_matrix!(view(hB, i*B_size+1:(i+1)*B_size), k, n, B_size)
        init_matrix!(hC, m, n, nnz)
        init_csr!(view(hC_offsets, i*(m+1)+1:(i+1)*(m+1)),
                  view(hC_values, i*nnz+1:(i+1)*nnz),
                  view(hC_columns, i*nnz+1:(i+1)*nnz), hC, m, n)
    end
    empty!(SHUFFLED)

    if verify != 0
        @printf("Computing the reference SDDMM results (batch size = %d)..\n", b)
        for i in 0:b-1
            sddmm!(view(hC_result, i*nnz+1:(i+1)*nnz),
                   view(hA, i*A_size+1:(i+1)*A_size),
                   view(hB, i*B_size+1:(i+1)*B_size),
                   view(hC_offsets, i*(m+1)+1:(i+1)*(m+1)),
                   view(hC_columns, i*nnz+1:(i+1)*nnz), k, m, n)
        end
        print("Done\n")
    end

    alpha = 1.0f0
    beta = 0.0f0
    dA = JACC.array(hA)
    dB = JACC.array(hB)
    dC_offsets = JACC.array(hC_offsets)
    dC_columns = JACC.array(hC_columns)
    dC_values = JACC.array(hC_values)

    launch(values) = JACC.parallel_for(range = b * nnz, f = sddmm_kernel,
                                       args = (nnz, m, k, n, dA, dB, dC_offsets, dC_columns, values, alpha, beta),
                                       sync = false, shmem_size = 0)
    launch(copy(dC_values))  # JIT warm-up on a scratch copy
    time = elapsed_ns() do
        for i in 1:repeat
            launch(dC_values)
        end
    end
    @printf("Average execution time of SDDMM: %f (us)\n", (time * 1.0f-3) / repeat)

    if verify != 0
        copyto!(hC_values, dC_values)
        correct = true
        for i in 0:b-1
            for j in 0:nnz-1
                v = hC_values[i*nnz+j+1]
                r = hC_result[i*nnz+j+1]
                if abs(v - r) > 1.0f-2
                    @printf("@batch%d index%d: %f != %f\n", i, j, v, r)
                    correct = false
                    break
                end
            end
            correct || break
        end
        if correct
            print("sddmm_csr_batched_example test PASSED\n")
        else
            print("sddmm_csr_batched_example test FAILED: wrong result\n")
        end
    end
    return 0
end

exit(main(ARGS))
