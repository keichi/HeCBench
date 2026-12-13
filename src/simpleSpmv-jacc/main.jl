# simpleSpmv: dense, scalar CSR and vector CSR matrix-vector products for block sizes 32..1024.
# Ported from simpleSpmv-cuda (-omp's vector kernel is an OpenMP reduction, not the
# shuffle-based vector CSR kernel that -cuda times).
# Usage: julia --project=../jacc-common main.jl <nnz> <number of rows> <repeat>
# The vector kernel's __shfl_down_sync tree becomes two launches: BS work items per row write
# their strided partial sums to scratch, then one work item per row folds them in the shuffle
# tree's order. Device arrays are allocated once, not per kernel call (outside the timed loops).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const REAL = Float32

drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

@inline function mv_csr(i, num_rows::Int32, row_indices, col_indices, values, x, y)
    if i <= num_rows
        @inbounds row_start = row_indices[i]
        @inbounds row_end = row_indices[i + 1]
        temp = zero(REAL)
        for n in row_start:row_end - 1
            @inbounds temp += values[n + 1] * x[col_indices[n + 1] + 1]
        end
        @inbounds y[i] = temp
    end
    return nothing
end

# Lane `lane` of row m: the strided part of vector_mv_csr before the shuffles.
@inline function vector_partials(i, ::Val{BS}, num_rows::Int32, row_indices, col_indices,
                                 values, x, partial) where {BS}
    m, lane = divrem((i - Int32(1)) % Int32, Int32(BS))
    temp = zero(REAL)
    if m < num_rows
        @inbounds row_start = row_indices[m + 1]
        @inbounds row_end = row_indices[m + 2]
        n = row_start + lane
        while n < row_end
            @inbounds temp += values[n + 1] * x[col_indices[n + 1] + 1]
            n += BS
        end
    end
    @inbounds partial[i] = temp
    return nothing
end

# __shfl_down_sync(temp, off, BS) for off = BS/2 .. 1: lane k adds lane k + off.
@inline shfl_tree(t::NTuple{1}) = t[1]
@inline shfl_tree(t::NTuple{N}) where {N} = shfl_tree(ntuple(k -> t[k] + t[k + N ÷ 2], Val(N ÷ 2)))

@inline function vector_fold(m, ::Val{BS}, partial, y) where {BS}
    base = ((m - Int32(1)) % Int32) * Int32(BS)
    @inbounds y[m] = shfl_tree(ntuple(k -> partial[base + k], Val(BS)))
    return nothing
end

@inline function mv_dense(i, num_rows::Int32, matrix, x, y)
    if i <= num_rows
        temp = zero(REAL)
        row = Int((i - Int32(1)) % Int32) * num_rows
        for j in 1:Int(num_rows)
            @inbounds a = matrix[row + j]
            if a != zero(REAL)
                @inbounds temp += a * x[j]
            end
        end
        @inbounds y[i] = temp
    end
    return nothing
end

function init_matrix(num_rows, nnz)
    n = num_rows * num_rows
    matrix = Vector{REAL}(undef, n)
    d = Vector{REAL}(undef, n)
    g = CRand(123)
    for i in 0:n-1
        d[i+1] = REAL(i)
    end
    for i in n:-1:1
        a = i - 1
        b = Int(crand(g)) % i
        if a != b
            d[a+1], d[b+1] = d[b+1], d[a+1]
        end
    end
    fnnz = REAL(nnz)  # C compares float d with size_t nnz as floats
    for i in 0:num_rows-1, j in 0:num_rows-1
        matrix[i*num_rows+j+1] = d[i*num_rows+j+1] >= fnnz ? zero(REAL) : REAL(drand48() + 1)
    end
    return matrix
end

function init_csr(matrix, num_rows, nnz)
    row_indices = zeros(Int64, num_rows + 1)
    values = Vector{REAL}(undef, nnz)
    col_indices = Vector{Int64}(undef, nnz)
    row_indices[num_rows+1] = nnz
    non_zero_elements = zeros(Int64, num_rows)
    tmp = 0
    for i in 0:num_rows-1
        nnz_per_row = 0
        for j in 0:num_rows-1
            v = matrix[i*num_rows+j+1]
            if v != 0
                values[tmp+1] = v
                col_indices[tmp+1] = j
                tmp += 1
                nnz_per_row += 1
            end
        end
        non_zero_elements[i+1] = nnz_per_row
    end
    @assert tmp == nnz
    for i in 1:num_rows-1
        row_indices[i+1] = row_indices[i] + non_zero_elements[i]
    end
    return row_indices, values, col_indices
end

function mv_csr_serial(num_rows, row_indices, col_indices, values, x, y)
    for row in 1:num_rows
        dot = zero(REAL)
        for i in row_indices[row]:row_indices[row+1]-1
            dot += values[i+1] * x[col_indices[i+1]+1]
        end
        y[row] = dot
    end
end

function check(A, B, n)
    diffsum = 0.0
    s = 0.0
    for i in 1:n
        diffsum += abs(A[i] - B[i])
        s += abs(B[i])
    end
    return Float32(diffsum / s)
end

function prevPowerOf2(v::UInt64)
    v -= 1
    v |= v >> 1
    v |= v >> 2
    v |= v >> 4
    v |= v >> 8
    v |= v >> 16
    v += 1
    return v >> 1
end

function timed(launch, repeat)
    launch()  # untimed JIT warm-up
    return Int(elapsed_ns(() -> for _ in 1:repeat
                              launch()
                          end))
end

function main(args)
    if length(args) != 3
        @printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nnz = parse(Int, args[1])
    num_rows = parse(Int, args[2])
    repeat = parse(Int, args[3])
    num_elems = num_rows * num_rows
    @assert nnz > 0
    @assert num_rows > 0
    @assert nnz <= num_elems

    srand48(1 << 12)
    matrix = init_matrix(num_rows, nnz)
    x = REAL[REAL(drand48()) for _ in 1:num_rows]
    row_indices, values, col_indices = init_csr(matrix, num_rows, nnz)
    y = [zeros(REAL, num_rows) for _ in 1:4]
    mv_csr_serial(num_rows, row_indices, col_indices, values, x, y[1])

    @printf("Number of non-zero elements: %d\n", nnz)
    @printf("Number of rows in a square matrix: %d\n", num_rows)
    @printf("Sparsity: %f%%\n", (num_elems - nnz) * 1.0 / num_elems * 100.0)

    d_matrix = JACC.array(matrix)
    d_x = JACC.array(x)
    d_y = JACC.array(REAL, num_rows)
    d_row = JACC.array(row_indices)
    d_col = JACC.array(col_indices)
    d_val = JACC.array(values)
    nr = Int32(num_rows)

    nnz_per_row = Int32(nnz ÷ num_rows)  # C int
    threads_per_row = Int(prevPowerOf2(UInt64(nnz_per_row) % UInt64))
    threads_per_row = min(threads_per_row, 32)
    BS = threads_per_row <= 2 ? 2 : threads_per_row <= 4 ? 4 : threads_per_row <= 8 ? 8 :
         threads_per_row <= 16 ? 16 : 32
    d_partial = JACC.array(REAL, num_rows * BS)

    elapsed = zeros(Int, 3)
    bs = 32
    while bs <= 1024
        @printf("\nThread block size: %d\n", bs)
        nblocks = cld(num_rows, bs)

        elapsed[1] = timed(() -> JACC.parallel_for(range = nblocks * bs, f = mv_dense,
                                                   args = (nr, d_matrix, d_x, d_y), sync = false,
                                                   threads = bs, shmem_size = 0), repeat)
        copyto!(y[2], d_y)

        elapsed[2] = timed(() -> JACC.parallel_for(range = nblocks * bs, f = mv_csr,
                                                   args = (nr, d_row, d_col, d_val, d_x, d_y),
                                                   sync = false, threads = bs, shmem_size = 0), repeat)
        copyto!(y[3], d_y)

        # CUDA's block is (threads_per_row, bs / threads_per_row); rows past num_rows are idle
        rows_per_block = max(bs ÷ threads_per_row, 1)
        vblocks = cld(num_rows, rows_per_block)
        elapsed[3] = timed(() -> begin
                               JACC.parallel_for(range = vblocks * rows_per_block * BS, f = vector_partials,
                                                 args = (Val(BS), nr, d_row, d_col, d_val, d_x, d_partial),
                                                 sync = false, threads = rows_per_block * BS, shmem_size = 0)
                               JACC.parallel_for(range = num_rows, f = vector_fold,
                                                 args = (Val(BS), d_partial, d_y), sync = false, shmem_size = 0)
                           end, repeat)
        copyto!(y[4], d_y)

        @printf("Average dense, sparse, and vector sparse kernel execution time (ms):")
        for i in 1:3
            @printf(" %f", elapsed[i] * 1e-6 / repeat)
        end
        @printf("\nError rate:")
        for i in 2:4
            @printf(" %f", check(y[1], y[i], num_rows))
        end
        @printf("\n")
        bs *= 2
    end
end

main(ARGS)
