import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Despite its name this benchmark is cusparseSpGEMM (sparse CSR x sparse CSR
# into sparse CSR), which has no generic Julia call: row-wise JACC kernels.
#   work estimation (untimed): upper bound of the products per row, scanned
#   compute (timed): one item per row of C builds its sorted, merged (col, value)
#     list in scratch (insertion for short rows, a dense row accumulator for
#     long ones), then a scan of the row counts
#   copy (untimed): one item per row copies its list into C's CSR arrays
# The timing measures these kernels, not cuSPARSE.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())

# spmm-cuda/utils.h init_matrix (srand(123) shuffle; drand48 is never seeded,
# so it continues from A into B) and init_csr, as 0-based CSR arrays.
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

function init_csr(matrix, num_rows, num_cols)
    offsets = Vector{Int32}(undef, num_rows + 1)
    columns = Int32[]
    values = Float32[]
    offsets[1] = 0
    for i in 1:num_rows
        for j in 1:num_cols
            v = matrix[(i-1)*num_cols+j]
            if v != 0
                push!(values, v)
                push!(columns, j - 1)
            end
        end
        offsets[i+1] = length(values)
    end
    return offsets, columns, values
end

# spmm() from utils.h: C = A * B in double, k ascending, then CSR of the
# nonzeros. Only stored entries are visited: the skipped products are +0.0
# and leave the sums unchanged.
function spmm_ref(Ao, Ac, Av, Bo, Bc, Bv, C_num_rows, C_num_cols)
    offsets = Vector{Int32}(undef, C_num_rows + 1)
    columns = Int32[]
    values = Float32[]
    offsets[1] = 0
    s = zeros(Float64, C_num_cols)
    hit = falses(C_num_cols)
    for i in 1:C_num_rows
        fill!(s, 0.0)
        fill!(hit, false)
        for p in Ao[i]+1:Ao[i+1]
            k = Ac[p]
            for q in Bo[k+1]+1:Bo[k+2]
                j = Bc[q] + 1
                s[j] += Float64(Av[p] * Bv[q])
                hit[j] = true
            end
        end
        for j in 1:C_num_cols
            c = Float32(s[j])
            if hit[j] && c != 0
                push!(values, c)
                push!(columns, j - 1)
            end
        end
        offsets[i+1] = length(values)
    end
    return offsets, columns, values
end

# work estimation: upper bound of the products of row i
@inline function bound_kernel(i, Ao, Ac, Bo, ub)
    @inbounds begin
        s = Int32(0)
        for p in Ao[i]+1:Ao[i+1]
            k = Ac[p]
            s += Bo[k+2] - Bo[k+1]
        end
        ub[i] = s
    end
    return nothing
end

# compute: one item per row of C writes its sorted, merged (col, value) list to
# its scratch slot; values of equal columns are added in A's column order (as
# a row-wise SpGEMM does). Rows with at most SHORT products insert into the
# sorted list; longer rows accumulate into a dense row of n values and flags
# (one per long row, set up in the work estimation) and scan it in column order.
# shortcut: one item per row; denser inputs than the Makefile's (5-50 nonzeros
# per row) were 2-3x cuSPARSE and the dense rows take n values each; use
# several items per row (hash accumulators) if those inputs matter.
const SHORT = 32

@inline function rowprod_kernel(i, n, Ao, Ac, Av, Bo, Bc, Bv, ub_off, slot, dvals, dflags,
                                scols, svals, cnt)
    @inbounds begin
        base = ub_off[i]
        len = Int32(0)
        if ub_off[i+1] - base <= SHORT
            for p in Ao[i]+1:Ao[i+1]
                k = Ac[p]
                a = Av[p]
                for q in Bo[k+1]+1:Bo[k+2]
                    c = Bc[q]
                    v = a * Bv[q]
                    pos = len
                    while pos > 0 && scols[base+pos] > c
                        pos -= Int32(1)
                    end
                    if pos > 0 && scols[base+pos] == c
                        svals[base+pos] += v
                    else
                        for r in len:-1:pos+1
                            scols[base+r+1] = scols[base+r]
                            svals[base+r+1] = svals[base+r]
                        end
                        scols[base+pos+1] = c
                        svals[base+pos+1] = v
                        len += Int32(1)
                    end
                end
            end
        else
            d0 = Int64(slot[i]) * n
            for p in Ao[i]+1:Ao[i+1]
                k = Ac[p]
                a = Av[p]
                for q in Bo[k+1]+1:Bo[k+2]
                    c = d0 + Bc[q] + 1
                    dvals[c] += a * Bv[q]
                    dflags[c] = 0x01
                end
            end
            for c in Int32(0):Int32(n - 1)
                if dflags[d0+c+1] != 0x00
                    len += Int32(1)
                    scols[base+len] = c
                    svals[base+len] = dvals[d0+c+1]
                    dvals[d0+c+1] = 0.0f0  # cleared for the next compute
                    dflags[d0+c+1] = 0x00
                end
            end
        end
        cnt[i] = len
    end
    return nothing
end

# copy: row i's list into C's CSR arrays
@inline function copy_kernel(i, ub_off, scols, svals, Co, Cc, Cv)
    @inbounds begin
        base = ub_off[i]
        o = Co[i]
        for r in 1:Co[i+1]-o
            Cc[o+r] = scols[base+r]
            Cv[o+r] = svals[base+r]
        end
    end
    return nothing
end

function main(args)
    if length(args) != 7
        @printf("Single-precision sparse matrix-matrix multiplication into sparse matrix,\n")
        @printf("where the sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n")
        @printf("Usage %s <M> <K> <N> <A_nnz> <B_nnz> <repeat> <verify>\n", PROGRAM_FILE)
        @printf("SPMM (A, B, C) where (A: M * K, B: K * N, C: M * N)\n")
        return 1
    end
    m, k, n, a_nnz, b_nnz, repeat, verify = (parse(Int, a) for a in args)

    A_num_rows, A_num_cols = m, k
    B_num_rows, B_num_cols = k, n

    hA = init_matrix(A_num_rows, A_num_cols, a_nnz)
    hA_offsets, hA_columns, hA_values = init_csr(hA, A_num_rows, A_num_cols)
    hB = init_matrix(B_num_rows, B_num_cols, b_nnz)
    hB_offsets, hB_columns, hB_values = init_csr(hB, B_num_rows, B_num_cols)

    dA_offsets = JACC.array(hA_offsets)
    dA_columns = JACC.array(hA_columns)
    dA_values = JACC.array(hA_values)
    dB_offsets = JACC.array(hB_offsets)
    dB_columns = JACC.array(hB_columns)
    dB_values = JACC.array(hB_values)
    dC_offsets = JACC.zeros(Int32, A_num_rows + 1)  # [1] stays 0

    # work estimation (untimed): scratch slot of each row
    d_ub = JACC.array(Int32, A_num_rows)
    JACC.parallel_for(range = A_num_rows, f = bound_kernel,
                      args = (dA_offsets, dA_columns, dB_offsets, d_ub), sync = false, shmem_size = 0)
    d_ub_off = JACC.zeros(Int32, A_num_rows + 1)
    accumulate!(+, view(d_ub_off, 2:A_num_rows+1), d_ub)
    total = Int(Array(view(d_ub_off, A_num_rows+1:A_num_rows+1))[1])
    ub = Array(d_ub)
    slot = fill(Int32(-1), A_num_rows)
    nlong = 0
    for i in 1:A_num_rows
        if ub[i] > SHORT
            slot[i] = nlong
            nlong += 1
        end
    end
    d_slot = JACC.array(slot)
    d_dvals = JACC.zeros(Float32, max(nlong * B_num_cols, 1))
    d_dflags = JACC.zeros(UInt8, max(nlong * B_num_cols, 1))
    d_scols = JACC.array(Int32, max(total, 1))
    d_svals = JACC.array(Float32, max(total, 1))
    d_cnt = JACC.array(Int32, A_num_rows)
    C_rows = view(dC_offsets, 2:A_num_rows+1)

    compute() = begin
        JACC.parallel_for(range = A_num_rows, f = rowprod_kernel,
                          args = (B_num_cols, dA_offsets, dA_columns, dA_values, dB_offsets, dB_columns,
                                  dB_values, d_ub_off, d_slot, d_dvals, d_dflags,
                                  d_scols, d_svals, d_cnt),
                          threads = 128, sync = false, shmem_size = 0)
        accumulate!(+, C_rows, d_cnt)
    end
    compute()  # JIT warm-up (the result does not depend on the repetitions)

    time = elapsed_ns() do
        for i in 1:repeat
            compute()
        end
    end
    @printf("Average execution time of SPMM compute: %f (us)\n", (time * 1.0f-3) / repeat)

    # copy the final products to the matrix C
    C_nnz1 = Int(Array(view(dC_offsets, A_num_rows+1:A_num_rows+1))[1])
    dC_columns = JACC.array(Int32, max(C_nnz1, 1))
    dC_values = JACC.array(Float32, max(C_nnz1, 1))
    JACC.parallel_for(range = A_num_rows, f = copy_kernel,
                      args = (d_ub_off, d_scols, d_svals, dC_offsets, dC_columns, dC_values),
                      sync = true, shmem_size = 0)

    if verify != 0
        @printf("Computing the reference SPMM results..\n")
        hC_offsets, hC_columns, hC_values = spmm_ref(hA_offsets, hA_columns, hA_values,
                                                     hB_offsets, hB_columns, hB_values,
                                                     A_num_rows, B_num_cols)
        C_nnz = length(hC_values)
        hC_offsets_tmp = Array(dC_offsets)
        # the original copies C_nnz (reference) entries back; at most C_nnz1 exist here
        nc = min(C_nnz, C_nnz1)
        hC_columns_tmp = Array(dC_columns)[1:nc]
        hC_values_tmp = Array(dC_values)[1:nc]
        correct = true
        for i in 1:A_num_rows+1
            if hC_offsets_tmp[i] != hC_offsets[i]
                correct = false
                break
            end
        end
        for i in 1:C_nnz
            if i > nc || hC_columns_tmp[i] != hC_columns[i] ||
               abs(hC_values_tmp[i] - hC_values[i]) > 1.0f-2
                correct = false
                break
            end
        end
        if correct
            @printf("spgemm_example test PASSED\n")
        else
            @printf("spgemm_example test FAILED: wrong result\n")
            return 1
        end
    end
    return 0
end

exit(main(ARGS))
