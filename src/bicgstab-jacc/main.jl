import JACC
JACC.@init_backend
using Printf
using LinearAlgebra, SparseArrays, Adapt
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Library calls -> Julia:
#   cusparseSpMV (CSR)          -> mul!(y, transpose(dS), x, alpha, beta): dS is the
#                                  backend's CSC matrix of the CSR arrays (cusparse csrmv)
#   cublasDdot/Daxpy/Dscal      -> dot / axpy! / rmul! (cuBLAS)
#   cublasDnrm2                 -> norm (GPUArrays' generic reduction, not nrm2)
#   cudaMemcpy D2D / cudaMemset -> copyto! / fill!
#   cusparseDcsrilu02 (ILU0) and cusparseSpSV (triangular solves) have no generic
#   call: JACC kernels. ILU0 (untimed) is level-scheduled, one launch per level
#   and one item per row; each SpSV solve is one sync-free launch (sptrsv_kernel).
#   The levels come from a host analysis; the SpSV analysis runs inside the
#   timed region, as cusparseSpSV_analysis does in the original. These no
#   longer measure cuSPARSE.
# The CMake (NDEBUG) build of the original expands `if (verbose) PRINT_INFO(x)` to
# `if (verbose)` guarding the next statement (X updates and the convergence
# breaks): this port follows the Makefile build (the algorithm as written).

const VERBOSE_INFO = true  # Makefile build: PRINT_INFO prints when verbose

#------------------------------------------------------------------------------
# utils.h: Matrix Market reader

function mtx_header(file_path)
    if !isfile(file_path)
        @printf("Error: unable to open the file %s\n", file_path)
        exit(1)
    end
    open(file_path) do f
        tokens = split(readline(f), ' ')
        if tokens[1] != "%%MatrixMarket"
            @printf("Unsupported file format. Only MTX format is supported")
            exit(1)
        end
        if tokens[4] != "real"
            @printf("Only real (double) matrices are supported")
            exit(1)
        end
        is_symmetric = strip(tokens[5]) == "symmetric"
        line = readline(f)
        while startswith(line, "%")
            line = readline(f)
        end
        num_rows, num_cols, num_lines = parse.(Int, split(line))
        nnz = is_symmetric ? num_lines * 2 : num_lines
        return num_lines, num_rows, num_cols, nnz, is_symmetric
    end
end

# 1-based CSR; entries sorted by row with a stable sort (glibc 2.35's qsort is
# a merge sort), mirrored off-diagonal entries appended after the file's
function mtx_parsing(file_path, num_lines, num_rows, nnz)
    rows = Vector{Int32}(undef, nnz)
    cols = Vector{Int32}(undef, nnz)
    vals = Vector{Float64}(undef, nnz)
    actual_nnz = num_lines
    open(file_path) do f
        line = readline(f)
        while startswith(line, "%")
            line = readline(f)
        end
        for i in 1:num_lines
            t = split(readline(f))
            row = parse(Int32, t[1])
            column = parse(Int32, t[2])
            value = parse(Float64, t[3])
            rows[i], cols[i], vals[i] = row, column, value
            if nnz != num_lines && row != column
                actual_nnz += 1
                rows[actual_nnz], cols[actual_nnz], vals[actual_nnz] = column, row, value
            end
        end
    end
    p = sortperm(view(rows, 1:actual_nnz); alg = Base.Sort.DEFAULT_STABLE)
    offsets = zeros(Int32, num_rows + 1)
    for i in 1:actual_nnz
        offsets[rows[i]+1] += 1
    end
    offsets[1] = 1
    for i in 1:num_rows
        offsets[i+1] += offsets[i]
    end
    return actual_nnz, offsets, cols[p], vals[p]
end

#------------------------------------------------------------------------------
# Level analysis on the host: rows grouped by level of the dependency DAG of the
# lower (forward) or upper (backward) triangle. Also the diagonal positions.

function levels(offsets, columns, m, lower)
    level = zeros(Int32, m)
    order = lower ? (1:m) : (m:-1:1)
    for i in order
        l = Int32(0)
        for p in offsets[i]:offsets[i+1]-1
            j = columns[p]
            if lower ? j < i : j > i
                l = max(l, level[j])
            end
        end
        level[i] = l + 1
    end
    nlevels = Int(maximum(level))
    ptr = zeros(Int32, nlevels + 1)
    for l in level
        ptr[l+1] += 1
    end
    for l in 1:nlevels
        ptr[l+1] += ptr[l]
    end
    rows = Vector{Int32}(undef, m)
    next = ptr[1:nlevels] .+ Int32(1)
    for i in order  # rows of a level in solve order
        rows[next[level[i]]] = i
        next[level[i]] += 1
    end
    return ptr, rows
end

function diag_positions(offsets, columns, m)
    diag = zeros(Int32, m)
    for i in 1:m, p in offsets[i]:offsets[i+1]-1
        if columns[p] == i
            diag[i] = p
        end
    end
    @assert all(!=(0), diag) "structural zero on the diagonal"
    return diag
end

#------------------------------------------------------------------------------
# ILU0 (csrilu02, in place on M's values): row i of a level, IKJ order
@inline function ilu0_kernel(t, first, rows, offsets, columns, diag, M)
    @inbounds begin
        i = rows[first+t]
        rend = offsets[i+1] - Int32(1)
        for p in offsets[i]:rend
            k = columns[p]
            k >= i && break
            mik = M[p] / M[diag[k]]
            M[p] = mik
            # M[i, j] -= M[i, k] * M[k, j] for j > k in both patterns (sorted merge)
            q = diag[k] + Int32(1)
            qend = offsets[k+1] - Int32(1)
            r = p + Int32(1)
            while q <= qend && r <= rend
                cq = columns[q]
                cr = columns[r]
                if cq == cr
                    M[r] -= mik * M[q]
                    q += Int32(1)
                    r += Int32(1)
                elseif cq < cr
                    q += Int32(1)
                else
                    r += Int32(1)
                end
            end
        end
    end
    return nothing
end

# Triangular solves (SpSV): one launch per solve, sync-free. NWORKERS persistent
# items repeatedly take the next row in level order from an atomic ticket and
# solve it once the rows it
# depends on are flagged done in this solve (ready[j] == epoch). Tickets are
# handed out in dependency order, so every row waited on belongs to an item
# that already runs: no launch order can deadlock. One launch per level (1363
# levels here) cost ~3x cuSPARSE in launch latency.
# shortcut: relies on independent thread scheduling (NVIDIA Volta+) for lanes
# waiting on rows of their own warp; untested on other backends.
# shortcut: worker count fixed for this GPU (28 SMs x 128; 1792-3584 were best,
# one item per row 1.8x slower); set NWORKERS on other GPUs.
const NWORKERS = parse(Int, get(ENV, "NWORKERS", "3584"))

@inline function sptrsv_kernel(t, m, upper, rows, offsets, columns, diag, M, b, x, ready,
                               ticket, epoch)
    @inbounds begin
        idx = JACC.@atomic :monotonic ticket[1] += Int32(1)
        started = false
        i = d = p = pend = Int32(0)
        s = zero(eltype(x))
        step = upper ? Int32(-1) : Int32(1)
        # one flat loop: lanes waiting on a row of their own warp reconverge with
        # its producer every iteration; the inner loop only consumes ready entries
        while idx <= m
            if !started
                i = rows[idx]
                d = diag[i]
                # upper rows run from the last column down, lower rows from the
                # first column up: the dependencies in the order they become ready
                p = upper ? offsets[i+1] - Int32(1) : offsets[i]
                pend = upper ? d + Int32(1) : d - Int32(1)
                s = b[i]
                started = true
            end
            while (upper ? p >= pend : p <= pend) &&
                  (JACC.@atomic :acquire ready[columns[p]]) == epoch
                s -= M[p] * x[columns[p]]
                p += step
            end
            if upper ? p < pend : p > pend
                x[i] = upper ? s / M[d] : s
                JACC.@atomic :release ready[i] = epoch
                started = false
                idx = JACC.@atomic :monotonic ticket[1] += Int32(1)
            end
        end
    end
    return nothing
end

function by_levels(kernel, ptr, args)
    for l in 1:length(ptr)-1
        first = ptr[l]
        JACC.parallel_for(range = Int(ptr[l+1] - first), f = kernel, args = (first, args...),
                          threads = 64, sync = false, shmem_size = 0)
    end
end

#------------------------------------------------------------------------------

function gpu_BiCGStab(verbose, m, h_offsets, h_columns, d_diag, A, d_offsets, d_columns, d_M,
                      d_B, d_X, d_R0, d_R, d_P, d_P_aux, d_S, d_S_aux, d_V, d_T, d_tmp,
                      maxIterations, tolerance)
    # SpSV analysis (lower: unit diagonal, upper: non-unit)
    ptrL, rowsL = levels(h_offsets, h_columns, m, true)
    ptrU, rowsU = levels(h_offsets, h_columns, m, false)
    d_rowsL = JACC.array(rowsL)
    d_rowsU = JACC.array(rowsU)
    d_ready = JACC.zeros(Int32, m)
    d_ticket = JACC.array(Int32, 1)
    epoch = Ref(Int32(0))
    function sptrsv!(upper, d_rows, x, b)
        epoch[] += Int32(1)
        fill!(d_ticket, Int32(0))
        JACC.parallel_for(range = min(m, NWORKERS), f = sptrsv_kernel,
                          args = (Int32(m), upper, d_rows, d_offsets, d_columns, d_diag, d_M, b, x,
                                  d_ready, d_ticket, epoch[]),
                          threads = 64, sync = false, shmem_size = 0)
    end
    solve_lower!(x, b) = sptrsv!(false, d_rowsL, x, b)
    solve_upper!(x, b) = sptrsv!(true, d_rowsU, x, b)
    #--------------------------------------------------------------------------
    # ### 1 ### R0 = b - A * X0 (using initial guess in X)
    copyto!(d_R0, d_B)
    mul!(d_R0, A, d_X, -1.0, 1.0)
    #--------------------------------------------------------------------------
    delta = dot(d_R0, d_R0)
    delta_prev = delta
    alpha = 0.0
    omega = 0.0
    copyto!(d_R, d_R0)
    nrm_R = norm(d_R0)
    threshold = tolerance * nrm_R
    verbose != 0 && @printf("  Initial Residual: Norm %e' threshold %e\n", nrm_R, threshold)
    #--------------------------------------------------------------------------
    # ### 2 ### repeat until convergence based on max iterations and relative residual
    for i in 1:maxIterations
        verbose != 0 && @printf("  Iteration = %d; Error Norm = %e\n", i, nrm_R)
        # ### 4, 7 ### P_i = R_i
        copyto!(d_P, d_R)
        if i > 1
            # ### 6 ### beta = (delta_i / delta_i-1) * (alpha / omega_i-1)
            delta = dot(d_R0, d_R)
            beta = (delta / delta_prev) * (alpha / omega)
            delta_prev = delta
            # ### 7 ### P = R + beta * (P - omega * V)
            axpy!(-omega, d_V, d_P)
            rmul!(d_P, beta)
            axpy!(1.0, d_R, d_P)
        end
        # ### 9 ### P_aux = M_U^-1 M_L^-1 P_i
        fill!(d_tmp, 0.0)
        fill!(d_P_aux, 0.0)
        solve_lower!(d_tmp, d_P)
        solve_upper!(d_P_aux, d_tmp)
        # ### 10 ### alpha = (R'0, R_i-1) / (R'0, A * P_aux)
        mul!(d_V, A, d_P_aux, 1.0, 0.0)
        denominator = dot(d_R0, d_V)
        alpha = delta / denominator
        verbose != 0 && VERBOSE_INFO && @printf("  delta: %f\n", delta)
        verbose != 0 && VERBOSE_INFO && @printf("  alpha: %f\n", alpha)
        # ### 11 ###  X_i = X_i-1 + alpha * P_aux
        axpy!(alpha, d_P_aux, d_X)
        # ### 12 ###  S = R_i-1 - alpha * (A * P_aux)
        copyto!(d_S, d_R)
        axpy!(-alpha, d_V, d_S)
        # ### 13 ###  check ||S|| < threshold
        nrm_S = norm(d_S)
        verbose != 0 && VERBOSE_INFO && @printf("  nrm_S: %f\n", nrm_S)
        nrm_S < threshold && break
        # ### 14 ### S_aux = M_U^-1 M_L^-1 S
        fill!(d_tmp, 0.0)
        fill!(d_S_aux, 0.0)
        solve_lower!(d_tmp, d_S)
        solve_upper!(d_S_aux, d_tmp)
        # ### 15 ### omega = (A * S_aux, s) / (A * S_aux, A * S_aux)
        mul!(d_T, A, d_S_aux, 1.0, 0.0)
        omega_num = dot(d_T, d_S)
        omega_den = dot(d_T, d_T)
        omega = omega_num / omega_den
        verbose != 0 && VERBOSE_INFO && @printf("  omega: %f\n", omega)
        # ### 16 ### X_i = X_i-1 + alpha * P_aux + omega * S_aux
        axpy!(omega, d_S_aux, d_X)
        # ### 17 ###  R_i+1 = S - omega * (A * S_aux)
        copyto!(d_R, d_S)
        axpy!(-omega, d_T, d_R)
        # ### 18 ###  check ||R_i|| < threshold
        nrm_R = norm(d_R)
        verbose != 0 && VERBOSE_INFO && @printf("  nrm_R: %f\n", nrm_R)
        nrm_R < threshold && break
    end
    #--------------------------------------------------------------------------
    verbose != 0 && @printf("Check Solution\n")  # ||R = b - A * X||
    copyto!(d_R, d_B)
    mul!(d_R, A, d_X, -1.0, 1.0)
    nrm_R = norm(d_R)
    foreach(finalize, (d_rowsL, d_rowsU, d_ready, d_ticket))
    return nrm_R
end

function main(args)
    tolerance = 0.0000000001
    if length(args) != 3
        @printf("Usage: %s <matrix.mtx> <maximum number of iterations> <verbose output>\n", PROGRAM_FILE)
        return 1
    end
    file_path = args[1]
    maxIterations = parse(Int, args[2])
    verbose = parse(Int, args[3])

    num_lines, num_rows, num_cols, nnz, is_symmetric = mtx_header(file_path)
    @printf("\nmatrix name: %s\nnum. rows:   %d\nnum. cols:   %d\nnnz:         %d\nstructure:   %s\n\n",
            file_path, num_rows, num_cols, nnz, is_symmetric ? "symmetric" : "unsymmetric")
    if num_rows != num_cols
        @printf("the input matrix must be square\n")
        return 1
    end
    if !is_symmetric
        @printf("the input matrix must be symmetric\n")
        return 1
    end
    m = num_rows
    @printf("Matrix parsing...\n")
    nnz, h_A_rows, h_A_columns, h_A_values = mtx_parsing(file_path, num_lines, num_rows, nnz)
    @printf("Testing BiCGStab\n")
    h_X = ones(Float64, m)

    d_A_rows = JACC.array(h_A_rows)
    d_A_columns = JACC.array(h_A_columns)
    d_M_values = JACC.array(h_A_values)
    d_X = JACC.array(h_X)
    d_B, d_R, d_R0, d_P, d_P_aux, d_S, d_S_aux, d_V, d_T, d_tmp = (JACC.array(Float64, m) for _ in 1:10)
    W = Base.typename(typeof(d_X)).wrapper
    # CSR arrays of A = CSC arrays of transpose(A)
    A = transpose(adapt(W, SparseMatrixCSC(m, m, h_A_rows, h_A_columns, h_A_values)))
    d_diag = JACC.array(diag_positions(h_A_rows, h_A_columns, m))

    # ### Preparation ### b = A * X
    mul!(d_B, A, d_X, 0.75, 0.0)
    # X0 = 0
    fill!(d_X, 0.0)
    # Incomplete-LU factorization of A (csrilu0) -> M_lower, M_upper
    ptrL, rowsL = levels(h_A_rows, h_A_columns, m, true)
    by_levels(ilu0_kernel, ptrL, (JACC.array(rowsL), d_A_rows, d_A_columns, d_diag, d_M_values))

    run(maxIt, verb) = gpu_BiCGStab(verb, m, h_A_rows, h_A_columns, d_diag, A, d_A_rows, d_A_columns,
                              d_M_values, d_B, d_X, d_R0, d_R, d_P, d_P_aux, d_S, d_S_aux, d_V,
                                    d_T, d_tmp, maxIt, tolerance)
    # JIT warm-up with two iterations (quietly), then X0 = 0 again
    run(min(maxIterations, 2), 0)
    fill!(d_X, 0.0)

    @printf("BiCGStab loop:\n")
    nrm_R = Ref(0.0)
    time = elapsed_ns() do
        nrm_R[] = run(maxIterations, verbose)
    end
    @printf("Total execution time of BiCGStab: %f (s)\n", time * 1.0f-9)
    @printf("Final error norm = %e\n", nrm_R[])
    return 0
end

exit(main(ARGS))
