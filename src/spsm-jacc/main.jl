import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseSpSM (lower-triangular CSR, non-unit diagonal, row-major B and C with
# nrhs columns) has no generic Julia call: level scheduling instead. The
# analysis (levels of the dependency DAG) runs on the host before the timer,
# like cusparseSpSM_analysis; each solve is one JACC launch per level with one
# item per (row, right-hand side). The timing measures these kernels, not cuSPARSE.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# init_lower_triangular_matrix + init_csr from utils.h, built straight into
# 1-based CSR (the dense m*m host matrix is never formed). Row-major order:
# marked off-diagonal entries by ascending column, then the diagonal.
function init_lower_triangular_csr(num_rows, nnz)
    nnz = max(nnz, num_rows)
    lower_total = Int64(num_rows) * (num_rows + 1) ÷ 2
    nnz = min(nnz, lower_total)
    strict_lower = Int64(num_rows) * (num_rows - 1) ÷ 2
    extra = nnz - num_rows
    marked = [Int32[] for _ in 1:num_rows]  # 0-based columns per 0-based row
    g = CRand(123)
    k = Int64(0)
    while k < strict_lower && extra > 0
        if Int64(crand(g)) % (strict_lower - k) < extra
            r = trunc(Int, (1.0 + sqrt(1.0 + 8.0 * k)) / 2.0)
            if Int64(r) * (r - 1) ÷ 2 > k
                r -= 1
            end
            c = Int32(k - Int64(r) * (r - 1) ÷ 2)
            push!(marked[r+1], c)
            extra -= 1
        end
        k += 1
    end
    srand48(123)
    offsets = Vector{Int32}(undef, num_rows + 1)
    columns = Vector{Int32}(undef, nnz)
    values = Vector{Float32}(undef, nnz)
    t = 0
    offsets[1] = 1
    for i in 1:num_rows
        for c in marked[i]
            t += 1
            columns[t] = c + 1
            values[t] = Float32(drand48() + 1)
        end
        t += 1
        columns[t] = i
        values[t] = Float32(drand48() + 1)
        offsets[i+1] = t + 1
    end
    @assert t == nnz
    return nnz, offsets, columns, values
end

# init_matrix with nnz = num_rows * num_cols: every entry is drand48() + 1
# (the srand(123) shuffle only decides which entries are zero: none here)
function init_matrix(num_rows, num_cols)
    srand48(123)
    return [Float32(drand48() + 1) for _ in 1:num_rows*num_cols]
end

# spsm() from utils.h: B = A * C with A lower triangular, in double, k
# ascending. Only the stored entries are visited: the skipped products are
# +0.0 and leave the sum unchanged.
function spsm_ref(offsets, columns, values, C, num_rows, num_cols)
    B = Vector{Float32}(undef, num_rows * num_cols)
    Threads.@threads for i in 1:num_rows
        for j in 1:num_cols
            s = 0.0
            for p in offsets[i]:offsets[i+1]-1
                k = columns[p]
                s += Float64(values[p] * C[(k-1)*num_cols+j])
            end
            B[(i-1)*num_cols+j] = Float32(s)
        end
    end
    return B
end

# Host analysis: level of each row in the dependency DAG; rows grouped by level.
function analysis(offsets, columns, num_rows)
    level = zeros(Int32, num_rows)
    for i in 1:num_rows
        @assert columns[offsets[i+1]-1] == i  # diagonal stored last
        l = Int32(0)
        for p in offsets[i]:offsets[i+1]-2
            l = max(l, level[columns[p]])
        end
        level[i] = l + 1
    end
    nlevels = maximum(level)
    counts = zeros(Int32, nlevels)
    for l in level
        counts[l] += 1
    end
    level_ptr = Vector{Int32}(undef, nlevels + 1)
    level_ptr[1] = 0
    for l in 1:nlevels
        level_ptr[l+1] = level_ptr[l] + counts[l]
    end
    rows = Vector{Int32}(undef, num_rows)
    fill_ptr = level_ptr[1:nlevels] .+ Int32(1)
    for i in 1:num_rows
        l = level[i]
        rows[fill_ptr[l]] = i
        fill_ptr[l] += 1
    end
    return level_ptr, rows
end

# one item per (row of this level, right-hand side): C = alpha * B solved for C
@inline function spsm_level_kernel(t, first, nrhs, rows, offsets, columns, values,
                                   B, C, alpha)
    q, j = divrem((t - 1) % Int32, nrhs)
    @inbounds begin
        i = rows[first+q+1]
        p0 = offsets[i]
        pd = offsets[i+1] - Int32(1)
        s = alpha * B[(i-1)*nrhs+j+1]
        for p in p0:pd-Int32(1)
            s -= values[p] * C[(columns[p]-1)*nrhs+j+1]
        end
        C[(i-1)*nrhs+j+1] = s / values[pd]
    end
    return nothing
end

function spsm_solve!(level_ptr, nrhs, d_rows, d_offsets, d_columns, d_values, d_B, d_C, alpha)
    for l in 1:length(level_ptr)-1
        first = level_ptr[l]
        cnt = level_ptr[l+1] - first
        JACC.parallel_for(range = Int(cnt) * nrhs, f = spsm_level_kernel,
                          args = (first, nrhs, d_rows, d_offsets, d_columns, d_values,
                                  d_B, d_C, alpha),
                          sync = false, shmem_size = 0)
    end
end

function main(args)
    if length(args) != 5
        @printf("The function solves a system of linear equations whose ")
        @printf("coefficients are represented in a sparse triangular matrix.\n")
        @printf("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <M> <N> <A_nnz> <repeat> <verify>\n", PROGRAM_FILE)
        @printf("SPSM (A, B, C) where (A: M * M, C: M * N, B: M * N)\n")
        return 1
    end
    m = parse(Int32, args[1])
    n = parse(Int32, args[2])
    a_nnz = parse(Int, args[3])
    repeat = parse(Int, args[4])
    verify = parse(Int, args[5])

    A_num_rows = m
    C_num_cols = n
    nrhs = n

    @printf("Initializing host matrices..\n")
    A_nnz, hA_offsets, hA_columns, hA_values = init_lower_triangular_csr(A_num_rows, a_nnz)
    hC = init_matrix(A_num_rows, C_num_cols)
    # precompute hB
    hB = spsm_ref(hA_offsets, hA_columns, hA_values, hC, A_num_rows, C_num_cols)
    @printf("Done\n")

    alpha = 1.0f0

    d_offsets = JACC.array(hA_offsets)
    d_columns = JACC.array(hA_columns)
    d_values = JACC.array(hA_values)
    d_B = JACC.array(hB)
    d_C = JACC.array(hC)

    # analysis (untimed, like cusparseSpSM_analysis)
    level_ptr, rows = analysis(hA_offsets, hA_columns, A_num_rows)
    d_rows = JACC.array(rows)
    solve() = spsm_solve!(level_ptr, nrhs, d_rows, d_offsets, d_columns, d_values, d_B, d_C, alpha)
    solve()  # JIT warm-up (each solve overwrites C completely)

    time = elapsed_ns() do
        for i in 1:repeat
            solve()
        end
    end
    @printf("Average execution time of SpSM solve: %f (us)\n", (time * 1.0f-3) / repeat)

    if verify != 0
        @printf("Checking results..\n")
        hY = Array(d_C)
        hB2 = spsm_ref(hA_offsets, hA_columns, hA_values, hY, A_num_rows, C_num_cols)
        correct = true
        for i in 1:A_num_rows*C_num_cols
            if abs(hB[i] - hB2[i]) > 1.0f-2
                @printf("@%d %f != %f\n", i - 1, hB[i], hB2[i])
                correct = false
                break
            end
        end
        if correct
            @printf("spsm_csr_example test PASSED\n")
        else
            @printf("spsm_csr_example test FAILED: wrong result\n")
        end
    end
    return 0
end

exit(main(ARGS))
