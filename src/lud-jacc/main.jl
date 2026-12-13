# lud: blocked LU decomposition (Rodinia).
# Ported from lud-cuda (lud-omp is the same design; output text follows -cuda).
# Usage: julia --project=../jacc-common main.jl [-v] [-s matrix_size|-i input_file]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 16
const BS = Int32(BLOCK_SIZE)

# The kernels work in place on global memory: in each CUDA kernel every
# shared-memory element is updated by one thread only (between barriers), and
# the regions written in a launch are never read by another thread of it.

# m[r, c] of the tile at (offset, offset), 0-based, row-major
@inline at(dim, row, col) = Int64(row) * dim + col + 1

# lud_diagonal: one work item replays the 16 threads phase by phase
# (threads write disjoint elements within a phase, so the order is the same).
@inline function diagonal_kernel(_, m, dim::Int64, offset::Int32)
    @inbounds for i in Int32(0):(BS - Int32(2))
        for tx in (i + Int32(1)):(BS - Int32(1))
            v = m[at(dim, offset + tx, offset + i)]
            for j in Int32(0):(i - Int32(1))
                v -= m[at(dim, offset + tx, offset + j)] * m[at(dim, offset + j, offset + i)]
            end
            m[at(dim, offset + tx, offset + i)] = v / m[at(dim, offset + i, offset + i)]
        end
        for tx in (i + Int32(1)):(BS - Int32(1))
            v = m[at(dim, offset + i + Int32(1), offset + tx)]
            for j in Int32(0):i
                v -= m[at(dim, offset + i + Int32(1), offset + j)] * m[at(dim, offset + j, offset + tx)]
            end
            m[at(dim, offset + i + Int32(1), offset + tx)] = v
        end
    end
    return nothing
end

# lud_perimeter: work item (bx, tx), tx < 16 owns a column of peri_row,
# tx >= 16 a row of peri_col; dia is the diagonal tile.
@inline function perimeter_kernel(k, m, dim::Int64, offset::Int32)
    bx, tx = divrem((k - 1) % Int32, Int32(2) * BS)
    cb = offset + (bx + Int32(1)) * BS
    @inbounds if tx < BS
        idx = tx
        for i in Int32(1):(BS - Int32(1))
            v = m[at(dim, offset + i, cb + idx)]
            for j in Int32(0):(i - Int32(1))
                v -= m[at(dim, offset + i, offset + j)] * m[at(dim, offset + j, cb + idx)]
            end
            m[at(dim, offset + i, cb + idx)] = v
        end
    else
        idx = tx - BS
        for i in Int32(0):(BS - Int32(1))
            v = m[at(dim, cb + idx, offset + i)]
            for j in Int32(0):(i - Int32(1))
                v -= m[at(dim, cb + idx, offset + j)] * m[at(dim, offset + j, offset + i)]
            end
            m[at(dim, cb + idx, offset + i)] = v / m[at(dim, offset + i, offset + i)]
        end
    end
    return nothing
end

# lud_internal: one work item per trailing-matrix element, row-major over the
# whole trailing matrix (width w) so consecutive work items are consecutive columns.
@inline function internal_kernel(k, m, dim::Int64, offset::Int32, w::Int32)
    r, c = divrem((k - 1) % Int32, w)
    row = offset + BS + r
    col = offset + BS + c
    s = 0.0f0
    @inbounds for i in Int32(0):(BS - Int32(1))
        s += m[at(dim, row, offset + i)] * m[at(dim, offset + i, col)]
    end
    @inbounds m[at(dim, row, col)] -= s
    return nothing
end

function lud_kernels!(d_m, matrix_dim::Int)
    dim = Int64(matrix_dim)
    i = 0
    while i < matrix_dim - BLOCK_SIZE
        off = Int32(i)
        nb = (matrix_dim - i) ÷ BLOCK_SIZE - 1
        JACC.parallel_for(range = 1, f = diagonal_kernel, args = (d_m, dim, off), sync = false, shmem_size = 0)
        JACC.parallel_for(range = nb * 2 * BLOCK_SIZE, f = perimeter_kernel, args = (d_m, dim, off),
                          threads = 2 * BLOCK_SIZE, sync = false, shmem_size = 0)
        w = nb * BLOCK_SIZE
        JACC.parallel_for(range = w * w, f = internal_kernel, args = (d_m, dim, off, Int32(w)), sync = false, shmem_size = 0)
        i += BLOCK_SIZE
    end
    JACC.parallel_for(range = 1, f = diagonal_kernel, args = (d_m, dim, Int32(i)), sync = false, shmem_size = 0)
end

# Allocation, transfers and kernels, as timed by the original.
function lud_device!(m::Vector{Float32}, matrix_dim::Int, verbose::Bool)
    ktime = 0
    time = elapsed_ns() do
        d_m = JACC.array(m)
        verbose && @printf("WG size of kernel = %d X %d\n", BLOCK_SIZE, BLOCK_SIZE)
        ktime = elapsed_ns(() -> lud_kernels!(d_m, matrix_dim))
        verbose && @printf("Total kernel execution time : %f (s)\n", ktime * 1e-9)
        copyto!(m, d_m)
        finalize(d_m)
    end
    verbose && @printf("Device offloading time (s): %f\n", time * 1e-9)
end

cexpf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)

# Generate well-conditioned matrix internally (create_matrix in common.cpp)
function create_matrix(size::Int)
    lamda = -0.001f0
    coe = zeros(Float32, 2 * size - 1)
    for i in 0:(size - 1)
        coe_i = 10 * cexpf(lamda * Float32(i))
        coe[size - 1 + i + 1] = coe_i
        coe[size - 1 - i + 1] = coe_i
    end
    m = Vector{Float32}(undef, size * size)
    for i in 0:(size - 1), j in 0:(size - 1)
        m[i * size + j + 1] = coe[size - 1 - i + j + 1]
    end
    return m
end

function create_matrix_from_file(filename)
    toks = split(read(filename, String))
    size = parse(Int, toks[1])
    m = zeros(Float32, size * size)
    for k in 1:min(size * size, length(toks) - 1)
        m[k] = parse(Float32, toks[k + 1])
    end
    return m, size
end

function lud_verify(m, lu, matrix_dim)
    s = matrix_dim
    tmp = Vector{Float32}(undef, s * s)
    Threads.@threads for i in 0:(matrix_dim - 1)
        for j in 0:(matrix_dim - 1)
            sum = 0.0f0
            for k in 0:min(i, j)
                l = i == k ? 1.0f0 : lu[i * s + k + 1]
                u = lu[k * s + j + 1]
                sum += l * u
            end
            tmp[i * s + j + 1] = sum
        end
    end
    for i in 0:(matrix_dim - 1), j in 0:(matrix_dim - 1)
        if abs(m[i * s + j + 1] - tmp[i * s + j + 1]) > 0.0001
            @printf("mismatch at (%d, %d): (o)%f (n)%f\n", i, j, m[i * s + j + 1], tmp[i * s + j + 1])
        end
    end
end

function usage()
    @printf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n", PROGRAM_FILE)
    exit(1)
end

function main(args)
    matrix_dim = 32
    input_file = nothing
    do_verify = false
    isempty(args) && usage()
    k = 1
    while k <= length(args)
        a = args[k]
        if a in ("-v", "--verify")
            do_verify = true
        elseif a in ("-i", "--input", "-s", "--size")
            k == length(args) && (println(stderr, "missing argument"); usage())
            k += 1
            if a in ("-i", "--input")
                input_file = args[k]
            else
                matrix_dim = something(tryparse(Int, args[k]), 0)
                if matrix_dim <= 0
                    println("Matrix dimension must be positive!")
                    exit(1)
                end
                if matrix_dim % 16 != 0
                    @printf("Matrix dimension of %d not supported by the benchmark\n", matrix_dim)
                    exit(1)
                end
                @printf("Generate input matrix internally, size=%d\n", matrix_dim)
            end
        else
            usage()
        end
        k += 1
    end

    if input_file !== nothing
        @printf("Reading matrix from file %s\n", input_file)
        m, matrix_dim = create_matrix_from_file(input_file)
    else
        @printf("Creating matrix internally size=%d\n", matrix_dim)
        m = create_matrix(matrix_dim)
    end

    mm = nothing
    if do_verify
        println("Before LUD")
        mm = copy(m)
    end

    lud_device!(create_matrix(32), 32, false)  # JIT warm-up (same kernels, small size)
    lud_device!(m, matrix_dim, true)

    if do_verify
        println("After LUD")
        println(">>>Verify<<<<")
        lud_verify(mm, m, matrix_dim)
    end
end

main(ARGS)
