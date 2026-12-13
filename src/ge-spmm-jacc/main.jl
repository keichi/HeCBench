# ge-spmm: sparse (CSR) x dense matrix multiply, four kernels that each give
# a lane 1, 2, 4 or 8 output columns (stride 32).
# Ported from ge-spmm-cuda. Usage: julia --project=../jacc-common main.jl <matrix file> <tile row> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels stage each row's 32 column indices and values in shared
# memory per warp (__syncwarp) only so the lanes can share them: here each
# work item reads them from global memory (one address per warp, a uniform
# load). Work item = (row, 32-column block group, lane), lanes consecutive.

# Matrix Market reader (util.hpp readMtx): 0-based COO sorted by (row, col);
# symmetric matrices are mirrored with self loops and duplicates removed.
function read_mtx(fname)
    isfile(fname) || (print("File $fname not found"); exit(1))
    open(fname) do f
        banner = lowercase(readline(f))
        startswith(banner, "%%matrixmarket") || (println("Could not process Matrix Market banner."); exit(1))
        symmetric = occursin("symmetric", banner)
        line = readline(f)
        while startswith(line, "%") || isempty(strip(line))
            line = readline(f)
        end
        nrows, ncols, nvals = parse.(Int, split(line)[1:3])
        rows = Vector{Int32}(undef, nvals); cols = Vector{Int32}(undef, nvals)
        for k in 1:nvals
            t = split(readline(f))
            rows[k] = parse(Int32, t[1]) - Int32(1)
            cols[k] = parse(Int32, t[2]) - Int32(1)
        end
        p = sortperm(collect(zip(rows, cols)))
        rows, cols = rows[p], cols[p]
        if symmetric
            off = rows .!= cols
            rows, cols = vcat(rows, cols[off]), vcat(cols, rows[off])
            p = sortperm(collect(zip(rows, cols)))
            rows, cols = rows[p], cols[p]
            keep = [rows[k] != cols[k] && (k == 1 || rows[k] != rows[k - 1] || cols[k] != cols[k - 1])
                    for k in eachindex(rows)]
            rows, cols = rows[keep], cols[keep]
        end
        return rows, cols, nrows, ncols, length(rows)
    end
end

@inline function accumulate(accs::NTuple{W,Float32}, v, B, off, nout) where {W}
    return ntuple(w -> Int32(w - 1) < nout ? accs[w] + v * @inbounds(B[off + Int32(32) * Int32(w - 1) + Int32(1)]) : accs[w], Val(W))
end

@inline function spmm_kernel(i, nrows::Int32, ncols::Int32, rowptr, colind, val, B, C,
                             nblk::Int32, ::Val{W}) where {W}
    idx = (i - 1) % Int32
    lane = idx & Int32(31)
    rest = idx >> 5
    cb = rest % nblk
    rid = rest ÷ nblk
    rid >= nrows && return nothing
    cid = cb * Int32(32 * W) + lane
    nout = (ncols - cid + Int32(31)) ÷ Int32(32)  # >= W except in the last column block
    @inbounds lb = rowptr[rid + Int32(1)]
    @inbounds hb = rowptr[rid + Int32(2)]
    accs = ntuple(_ -> 0.0f0, Val(W))
    for ptr in lb:(hb - Int32(1))
        @inbounds off = ncols * colind[ptr + Int32(1)] + cid
        @inbounds v = val[ptr + Int32(1)]
        accs = accumulate(accs, v, B, off, nout)
    end
    o = rid * ncols + cid
    for w in Int32(0):Int32(W - 1)
        w < nout && (@inbounds C[o + Int32(32) * w + Int32(1)] = accs[w + 1])
    end
    return nothing
end

# tile_row only shapes the CUDA grid (rows per block): it does not change the work.
function spmm!(method, nrows, ncols, rowptr, colind, val, B, C)
    W = 1 << (method - 1)
    nblk = (ncols + 32 * W - 1) ÷ (32 * W)
    JACC.parallel_for(range = Int(nrows) * nblk * 32, f = spmm_kernel,
                      args = (nrows, ncols, rowptr, colind, val, B, C, Int32(nblk), Val(W)),
                      sync = false, shmem_size = 0)
end

function golden!(golden, indptr, indices, data, B, nrows, max_ncols)
    Threads.@threads for i in 0:(nrows - 1)
        for k in 0:(max_ncols - 1)
            acc = 0.0f0
            for ptr in indptr[i + 1]:(indptr[i + 2] - 1)
                acc += data[ptr + 1] * B[max_ncols * indices[ptr + 1] + k + 1]
            end
            golden[max_ncols * i + k + 1] = acc
        end
    end
end

function first_mismatch(C, golden, nrows, ncols)
    for i in 0:(nrows - 1), j in 0:(ncols - 1)
        k = i * ncols + j + 1
        abs(C[k] - golden[k]) > 1.0f-2 && return k
    end
    return 0
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <matrix file> <tile row> <repeat>")
        exit(1)
    end
    max_ncols = 256

    println("reading data file ...")
    row_indices, col_indices, A_nrows, A_ncols, nnz = read_mtx(args[1])
    tile_row = parse(Int, args[2])
    repeat = parse(Int, args[3])

    # COO -> CSR (all values 1)
    A_indptr = zeros(Int32, A_nrows + 1)
    A_indices = Vector{Int32}(undef, nnz)
    A_data = Vector{Float32}(undef, nnz)
    for n in 1:nnz
        row = row_indices[n]
        row >= A_nrows && println(stderr, "out of bound row")
        A_indptr[row + 2] += 1
    end
    for n in 2:(A_nrows + 1)
        A_indptr[n] += A_indptr[n - 1]
    end
    for n in 1:nnz
        r = row_indices[n] + 1
        ptr = A_indptr[r]
        col_indices[n] > A_ncols && println(stderr, "out of bound column")
        A_indices[ptr + 1] = col_indices[n]
        A_data[ptr + 1] = 1
        A_indptr[r] = ptr + 1
    end
    for n in A_nrows:-1:2
        A_indptr[n] = A_indptr[n - 1]
    end
    A_indptr[1] = 0

    @printf("read file ok. N=%d nnz=%d\n", A_nrows, nnz)

    g = CRand(123)
    B = Vector{Float32}(undef, max_ncols * A_ncols)
    for i in eachindex(B)
        B[i] = Float32(crand(g) % 100 - 50) / 100
    end

    golden = Vector{Float32}(undef, A_nrows * max_ncols)
    golden!(golden, A_indptr, A_indices, A_data, B, A_nrows, max_ncols)

    d_indptr = JACC.array(A_indptr)
    d_indices = JACC.array(A_indices)
    d_data = JACC.array(A_data)
    d_B = JACC.array(B)
    d_C = JACC.array(Float32, max_ncols * A_nrows)
    C = Vector{Float32}(undef, A_nrows * max_ncols)
    nrows32 = Int32(A_nrows)

    ok = true
    B_ncols = 256
    while B_ncols <= max_ncols
        nc32 = Int32(B_ncols)
        for method in 1:4
            spmm!(method, nrows32, nc32, d_indptr, d_indices, d_data, d_B, d_C)  # JIT warm-up
            fill!(d_C, 0.0f0)
            t = elapsed_ns() do
                for _ in 1:repeat
                    spmm!(method, nrows32, nc32, d_indptr, d_indices, d_data, d_B, d_C)
                end
            end
            @printf("Average kernel (method %d) execution time %f (us)\n", method, (Float32(t) * 1.0f-3) / repeat)

            copyto!(C, 1, d_C, 1, A_nrows * B_ncols)
            k = first_mismatch(C, golden, A_nrows, B_ncols)
            if k != 0
                @printf("b_ncols %d kernel method %d: results mismatch %f %f\n", B_ncols, method, C[k], golden[k])
                ok = false
            end
        end
        B_ncols *= 2
    end

    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
