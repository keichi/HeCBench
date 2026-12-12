import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseXcsrsort + cusparseGather have no generic Julia call: the column sort
# is a JACC insertion sort per row when rows are short (<= SHORT_ROW), else
# Base.sortperm! on the key row * ncols + col; the permutations are JACC gathers.

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# spsort-sycl/utils.h init_matrix + init_csr, fused: the dense matrix is only
# scanned row-major for its nonzeros, so the CSR arrays are built directly.
function init_csr(g, nrows, ncols, nnz)
    n = Int32(nrows * ncols)
    d = Vector{Float32}(undef, n)
    for i in 0:n-1
        d[i+1] = Float32(i)
    end
    for i in n:-1:1
        a = i - 1
        b = crand(g) % i
        if a != b
            d[a+1], d[b+1] = d[b+1], d[a+1]
        end
    end
    srand48(123)
    ia = Vector{Int32}(undef, nrows + 1)
    ja = Vector{Int32}(undef, nnz)
    vals = Vector{Float32}(undef, nnz)
    tmp = 0
    ia[1] = 0
    for i in 0:nrows-1
        for j in 0:ncols-1
            if !(d[i*ncols+j+1] >= Float32(nnz))
                tmp += 1
                vals[tmp] = Float32(drand48() + 1)
                ja[tmp] = j
            end
        end
        ia[i+2] = tmp
    end
    ia[nrows+1] = nnz
    return ia, ja, vals
end

function shuffle_matrix_data!(g, ia, ja, a, nrows)
    for i in 0:nrows-1
        nnz_row = ia[i+2] - ia[i+1]
        for j in ia[i+1]:ia[i+2]-1
            q = ia[i+1] + crand(g) % nnz_row
            ja[q+1], ja[j+1] = ja[j+1], ja[q+1]
            a[q+1], a[j+1] = a[j+1], a[q+1]
        end
    end
end

@inline function key_kernel(r, key, rowptr, colind, ncols)
    @inbounds for k in rowptr[r]+1:rowptr[r+1]
        key[k] = Int64(r - 1) * ncols + colind[k]
    end
end

@inline function permute_kernel(i, col_out, perm_out, col_in, perm_in, p)
    @inbounds j = p[i]
    @inbounds col_out[i] = col_in[j]
    @inbounds perm_out[i] = perm_in[j]
end

@inline function gather_kernel(i, out, val, perm)
    @inbounds out[i] = val[perm[i]+1]
end

# Short rows (cub's DeviceSegmentedSort small-segment case): one item per row
# copies the row out and insertion-sorts it there.
@inline function rowsort_kernel(r, col_out, perm_out, col, perm, rowptr)
    @inbounds lo = rowptr[r] + 1
    @inbounds hi = rowptr[r+1]
    @inbounds for k in lo:hi
        c = col[k]; q = perm[k]
        j = k - 1
        while j >= lo && col_out[j] > c
            col_out[j+1] = col_out[j]; perm_out[j+1] = perm_out[j]
            j -= 1
        end
        col_out[j+1] = c; perm_out[j+1] = q
    end
end

const SHORT_ROW = 32  # longer rows: one global sortperm! (insertion sort 2.5x slower at 424/row)

function csrsort!(col_out, perm_out, col_in, perm_in, key, p, rowptr, nrows, ncols, nnz, short)
    if short
        JACC.parallel_for(range = nrows, f = rowsort_kernel,
                          args = (col_out, perm_out, col_in, perm_in, rowptr),
                          sync = false, shmem_size = 0, threads = 128)
        return
    end
    JACC.parallel_for(range = nrows, f = key_kernel, args = (key, rowptr, col_in, ncols),
                      sync = false, shmem_size = 0, threads = 256)
    sortperm!(p, key)
    JACC.parallel_for(range = nnz, f = permute_kernel,
                      args = (col_out, perm_out, col_in, perm_in, p),
                      sync = false, shmem_size = 0)
end

function sort_sparse_matrix(nrows, ncols, nnz, repeat)
    g = CRand(123)
    ia, ja, a = init_csr(g, nrows, ncols, nnz)
    ia_result = copy(ia)
    ja_result = copy(ja)
    a_result = copy(a)
    shuffle_matrix_data!(g, ia_result, ja_result, a_result, nrows)

    rowptr = JACC.array(ia_result)
    col = (JACC.array(ja_result), JACC.array(Int32, nnz))
    perm = (JACC.array(Int32.(0:nnz-1)), JACC.array(Int32, nnz))  # identity permutation
    val = JACC.array(a_result)
    val_sorted = JACC.array(Float32, nnz)
    key = JACC.array(Int64, nnz)
    p = JACC.array(Int32, nnz)

    println("\n\t\tBasic info of the sparse matrix:")
    ave = Float32(nnz) / nrows
    println("\t\t\tA_nrows = A_ncols = $nrows")
    println("\t\t\tA_nnz   = $nnz")
    max_nnz = 0
    min_nnz = nnz
    for row in 1:nrows
        l = ia[row+1] - ia[row]
        l > max_nnz && (max_nnz = l)
        l < min_nnz && (min_nnz = l)
    end
    println("\t\t\t\tmin_nnz_per_row = $min_nnz")
    @printf("\t\t\t\tave_nnz_per_row = %g\n", ave)
    println("\t\t\t\tmax_nnz_per_row = $max_nnz")
    println()
    short = max_nnz <= SHORT_ROW

    # ping-pong between the two column/permutation buffers, by iteration parity
    step!(r) = isodd(r) ?
        csrsort!(col[2], perm[2], col[1], perm[1], key, p, rowptr, nrows, ncols, nnz, short) :
        csrsort!(col[1], perm[1], col[2], perm[2], key, p, rowptr, nrows, ncols, nnz, short)
    gather!(r) = JACC.parallel_for(range = nnz, f = gather_kernel,
                                   args = (val_sorted, val, perm[isodd(r) ? 2 : 1]),
                                   sync = false, shmem_size = 0)

    # JIT warm-up on scratch copies (the sort updates the buffers in place)
    let c = (copy(col[1]), similar(col[1])), q = (copy(perm[1]), similar(perm[1]))
        csrsort!(c[2], q[2], c[1], q[1], key, p, rowptr, nrows, ncols, nnz, short)
        JACC.parallel_for(range = nnz, f = gather_kernel, args = (val_sorted, val, q[2]),
                          sync = false, shmem_size = 0)
        JACC.synchronize()
    end

    t = elapsed_ns() do
        for r in 1:repeat
            step!(r)
            gather!(r)
        end
    end
    @printf("Average execution time of CSR sort: %g us\n", Float32(t * 1.0f-3 / repeat))

    copyto!(ia_result, rowptr)
    copyto!(ja_result, col[isodd(repeat) ? 2 : 1])
    copyto!(a_result, val_sorted)

    err = false
    if ia_result != ia
        println("Error: row index arrays mismatch"); err = true
    elseif ja_result != ja
        println("Error: column index arrays mismatch"); err = true
    elseif reinterpret(UInt32, a_result) != reinterpret(UInt32, a)  # memcmp
        println("Error: value arrays mismatch"); err = true
    end
    println(err ? "csrsort_example test FAILED: wrong result" : "csrsort_example test PASSED")
    return 0
end

function main(args)
    if length(args) != 4
        println("The function sorts the column indices of each row in a sparse MxN matrix")
        println("The sparse matrix is represented in CSR (Compressed Sparse Row) storage format")
        println("Usage main.jl <M> <N> <nnz> <repeat>")
        println("nnz is the number of non-zero elements")
        return 1
    end
    m, n, nnz, repeat = (parse(Int32, x) for x in args)
    return sort_sparse_matrix(m, n, nnz, repeat)
end

exit(main(ARGS))
