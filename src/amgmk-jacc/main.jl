import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# CUDA/HIP block size or OpenCL work-group size
const BLOCK_SIZE = 256

const testIter = 500

# CSR matrix (0-based I and J as in hypre); vectors are plain Vector{Float64}.
struct CSRMatrix
    i::Vector{Int32}
    j::Vector{Int32}
    data::Vector{Float64}
    num_rows::Int32
    num_cols::Int32
end

# Returns (A, rhs, x, sol), as hypre's GenerateSeqLaplacian.
function GenerateSeqLaplacian(nx, ny, nz, value)
    grid_size = nx * ny * nz
    A_i = zeros(Int32, grid_size + 1)
    x_data = zeros(grid_size)
    sol_data = zeros(grid_size)
    rhs_data = ones(grid_size)

    cnt = 1
    A_i[1] = 0
    for iz in 0:nz-1, iy in 0:ny-1, ix in 0:nx-1
        A_i[cnt+1] = A_i[cnt]
        A_i[cnt+1] += 1
        iz != 0 && (A_i[cnt+1] += 1)
        iy != 0 && (A_i[cnt+1] += 1)
        ix != 0 && (A_i[cnt+1] += 1)
        ix + 1 < nx && (A_i[cnt+1] += 1)
        iy + 1 < ny && (A_i[cnt+1] += 1)
        iz + 1 < nz && (A_i[cnt+1] += 1)
        cnt += 1
    end

    nnz = A_i[grid_size+1]
    A_j = zeros(Int32, nnz)
    A_data = zeros(nnz)
    row_index = Int32(0)
    cnt = 0
    function put(j, v)
        cnt += 1
        A_j[cnt] = j
        A_data[cnt] = v
    end
    for iz in 0:nz-1, iy in 0:ny-1, ix in 0:nx-1
        put(row_index, value[1])
        iz != 0 && put(row_index - nx * ny, value[4])
        iy != 0 && put(row_index - nx, value[3])
        ix != 0 && put(row_index - 1, value[2])
        ix + 1 < nx && put(row_index + 1, value[2])
        iy + 1 < ny && put(row_index + nx, value[3])
        iz + 1 < nz && put(row_index + nx * ny, value[4])
        row_index += 1
    end

    for i in 1:grid_size
        for j in A_i[i]+1:A_i[i+1]
            sol_data[i] += A_data[j]
        end
    end
    A = CSRMatrix(A_i, A_j, A_data, grid_size, grid_size)
    return A, rhs_data, x_data, sol_data
end

# y = alpha*A*x + beta*y on the host (the CUDA version runs it on the host too;
# num_rownnz == num_rows, so the rownnz path is never taken).
function hypre_CSRMatrixMatvec(alpha, A::CSRMatrix, x, beta, y)
    num_rows = A.num_rows
    if alpha == 0.0
        y .*= beta
        return 0
    end
    temp = beta / alpha
    if temp != 1.0
        if temp == 0.0
            fill!(y, 0.0)
        else
            y .*= temp
        end
    end
    @inbounds for i in 1:num_rows
        t = y[i]
        for jj in A.i[i]+1:A.i[i+1]
            t += A.data[jj] * x[A.j[jj]+1]
        end
        y[i] = t
    end
    if alpha != 1.0
        y .*= alpha
    end
    return 0
end

function hypre_SeqVectorAxpy(alpha, x, y)
    @inbounds for i in eachindex(y)
        y[i] += alpha * x[i]
    end
    return 0
end

function test_Matvec()
    nx = ny = nz = 50
    values = [6.0, -1.0, -1.0, -1.0]
    A, y, x, sol = GenerateSeqLaplacian(nx, ny, nz, values)
    fill!(x, 1)
    fill!(y, 0)

    hypre_CSRMatrixMatvec(1, A, x, 0, y) # JIT warm-up (idempotent: beta = 0)
    t0 = time_ns()
    for i in 1:testIter
        hypre_CSRMatrixMatvec(1, A, x, 0, y)
    end
    t1 = time_ns()

    error = 0.0
    for i in 1:nx*ny*nz
        diff = abs(y[i] - sol[i])
        diff > error && (error = diff)
    end
    error > 0 && @printf(" \n Matvec: error: %e\n", error)
    return (t1 - t0) * 1e-9
end

@inline function relax(i, A_diag_data, A_diag_i, A_diag_j, u_data, f_data)
    # If diagonal is nonzero, relax point i; otherwise, skip it.
    # Racy in place update as in the original; u = 1 is its fixed point.
    @inbounds if A_diag_data[A_diag_i[i]+1] != 0.0
        res = f_data[i]
        for jj in A_diag_i[i]+2:A_diag_i[i+1]
            ii = A_diag_j[jj]
            res -= A_diag_data[jj] * u_data[ii+1]
        end
        u_data[i] = res / A_diag_data[A_diag_i[i]+1]
    end
    return nothing
end

function test_Relax()
    nx = ny = nz = 50
    values = [6.0, -1.0, -1.0, -1.0]
    A, y, x, sol = GenerateSeqLaplacian(nx, ny, nz, values)
    fill!(x, 1)

    n = Int(A.num_rows)
    u_data = x
    f_data = sol
    d_A_diag_data = JACC.array(A.data)
    d_A_diag_i = JACC.array(A.i)
    d_A_diag_j = JACC.array(A.j)
    d_u_data = JACC.array(u_data)
    d_f_data = JACC.array(f_data)

    # JIT warm-up on a scratch copy of u.
    d_scratch = JACC.array(u_data)
    JACC.parallel_for(range = n, f = relax,
                      args = (d_A_diag_data, d_A_diag_i, d_A_diag_j, d_scratch, d_f_data),
                      threads = BLOCK_SIZE, shmem_size = 0)
    finalize(d_scratch)

    t = elapsed_ns() do
        for i in 1:testIter
            JACC.parallel_for(range = n, f = relax,
                              args = (d_A_diag_data, d_A_diag_i, d_A_diag_j, d_u_data, d_f_data),
                              threads = BLOCK_SIZE, shmem_size = 0, sync = false)
        end
    end

    copyto!(u_data, d_u_data)
    foreach(finalize, (d_A_diag_data, d_A_diag_i, d_A_diag_j, d_u_data, d_f_data))

    error = 0.0
    for i in 1:nx*ny*nz
        diff = abs(u_data[i] - 1)
        diff > error && (error = diff)
    end
    error > 0 && @printf(" \n Relax: error: %e\n", error)
    return t * 1e-9
end

function test_Axpy()
    alpha = 0.5
    nx = 125000
    x = fill(1.0, nx)
    y = fill(1.0, nx)
    hypre_SeqVectorAxpy(0.0, x, y) # JIT warm-up (adds 0)

    t0 = time_ns()
    for i in 1:testIter
        hypre_SeqVectorAxpy(alpha, x, y)
    end
    t1 = time_ns()

    error = 0.0
    for i in 1:nx
        diff = abs(y[i] - 1 - 0.5 * Float64(testIter))
        diff > error && (error = diff)
    end
    error > 0 && @printf(" \n Axpy: error: %e\n", error)
    return (t1 - t0) * 1e-9
end

function banner(name)
    print("\n//------------ \n// \n//   ", name, "\n// \n//------------ \n")
end

function main()
    println("**** Warning: OpenMP is disabled ****")
    print("\n//------------ \n// \n//  CORAL  AMGmk Benchmark Version 1.0 \n// \n//------------ \n")
    @printf("\n testIter   = %d \n\n", testIter)

    t0 = time_ns()

    totalWallTime = test_Matvec()
    banner("MATVEC")
    @printf("\nWall time = %f seconds. \n", totalWallTime)

    totalWallTime = test_Relax()
    banner("Relax")
    @printf("\nTotal kernel time = %f seconds. \n", totalWallTime)

    totalWallTime = test_Axpy()
    banner("Axpy")
    @printf("\nWall time = %f seconds. \n", totalWallTime)

    t1 = time_ns()
    @printf("\nTotal Wall time = %f seconds. \n", (t1 - t0) * 1e-9)
end

main()
