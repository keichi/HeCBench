# schur-complement: HiOp's W += alpha * J * D^{-1} * J^T (diagonal block) and
# W += alpha * J1 * D^{-1} * J2^T (off-diagonal block), one work item per (i, j).
# Ported from schur-complement-cuda. Usage: julia --project=../jacc-common main.jl <rows> <nnz per row> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_X = Int32(32)
const BLOCK_Y = Int32(8)
const sdiv = Core.Intrinsics.sdiv_int
const srem = Core.Intrinsics.srem_int

# Each run of 256 items covers one 32x8 block of the original grid (gx blocks
# along j), j fastest, so the writes to W are coalesced and rows are reused.
@inline function block_ij(t1, gx)
    t = (t1 - 1) % Int32
    b = t >> 8
    l = t & Int32(255)
    j = srem(b, gx) * BLOCK_X + (l & Int32(31))
    i = sdiv(b, gx) * BLOCK_Y + (l >> 5)
    return i, j
end

@inline function mdinvmtrans_diag(t1, gx, nrows, row_start, jcol, values, D,
                                  row_dest_start, col_dest_start, alpha, W, m_W)
    i, j = block_ij(t1, gx)
    (i >= nrows || j >= nrows || j < i) && return nothing
    acc = 0.0
    @inbounds if i == j
        for k in row_start[i+1]:row_start[i+2]-Int32(1)
            acc = muladd(values[k+1] / D[jcol[k+1]+1], values[k+1], acc)
        end
    else
        ki = row_start[i+1]; kj = row_start[j+1]
        kie = row_start[i+2]; kje = row_start[j+2]
        while ki < kie && kj < kje
            ci = jcol[ki+1]; cj = jcol[kj+1]
            if ci == cj
                acc = muladd(values[ki+1] / D[ci+1], values[kj+1], acc)
                ki += Int32(1); kj += Int32(1)
            elseif ci < cj
                ki += Int32(1)
            else
                kj += Int32(1)
            end
        end
    end
    w = Int64(i + row_dest_start) * m_W + j + col_dest_start + 1
    @inbounds W[w] = muladd(alpha, acc, W[w])
    return nothing
end

@inline function mdinvntrans(t1, gx, m1, m2, rs1, jc1, v1, rs2, jc2, v2, D,
                             row_dest_start, col_dest_start, alpha, W, m_W)
    i, j = block_ij(t1, gx)
    (i >= m1 || j >= m2) && return nothing
    acc = 0.0
    @inbounds begin
        ki = rs1[i+1]; kj = rs2[j+1]
        kie = rs1[i+2]; kje = rs2[j+2]
        while ki < kie && kj < kje
            ci = jc1[ki+1]; cj = jc2[kj+1]
            if ci == cj
                acc = muladd(v1[ki+1] / D[ci+1], v2[kj+1], acc)
                ki += Int32(1); kj += Int32(1)
            elseif ci < cj
                ki += Int32(1)
            else
                kj += Int32(1)
            end
        end
        w = Int64(i + row_dest_start) * m_W + j + col_dest_start + 1
        W[w] = muladd(alpha, acc, W[w])
    end
    return nothing
end

# ---- reference.h ----

function valid_problem_size(m, nnz_row, repeat)
    return m > 0 && nnz_row > 0 && repeat > 0 &&
           m <= typemax(Int32) - 1024 &&
           nnz_row <= (typemax(Int32) - 1024) ÷ 8 &&
           Int64(m) * nnz_row <= typemax(Int32) &&
           UInt64(m) <= typemax(UInt64) ÷ 8 ÷ UInt64(m)
end

function gen_csr(m, nx, nnz_row, seed)
    nnz_row = min(nnz_row, nx)
    g = CRand(seed)
    row_start = Vector{Int32}(undef, m + 1)
    jcol = Vector{Int32}(undef, m * nnz_row)
    values = Vector{Float64}(undef, m * nnz_row)
    cols = collect(Int32(0):Int32(nx - 1))
    row_start[1] = 0
    for i in 0:m-1
        # partial Fisher-Yates: pick the first nnz_row distinct columns
        for k in 0:nnz_row-1
            r = k + crand(g) % Int32(nx - k)
            cols[k+1], cols[r+1] = cols[r+1], cols[k+1]
        end
        sort!(view(cols, 1:nnz_row))  # distinct values: same result as std::sort
        base = i * nnz_row
        for k in 0:nnz_row-1
            jcol[base+k+1] = cols[k+1]
            values[base+k+1] = 2.0 * (crand(g) / Float64(HeCBenchJACC.RAND_MAX)) - 1.0
        end
        row_start[i+2] = row_start[i+1] + nnz_row
    end
    return row_start, jcol, values
end

function gen_diag(nx, seed)
    g = CRand(seed)
    return [0.1 + crand(g) / Float64(HeCBenchJACC.RAND_MAX) for _ in 1:nx]
end

# rows are independent, so the outer loop runs on host threads
function reference_mdinvmtrans_diag(m, m_W, row_start, jcol, values, D,
                                    row_dest_start, col_dest_start, alpha, W)
    Threads.@threads for i in 0:m-1
        acc = 0.0
        for k in row_start[i+1]:row_start[i+2]-1
            acc += values[k+1] / D[jcol[k+1]+1] * values[k+1]
        end
        W[(i+row_dest_start)*m_W+i+col_dest_start+1] += alpha * acc
        for j in i+1:m-1
            acc = 0.0
            ki = row_start[i+1]; kj = row_start[j+1]
            while ki < row_start[i+2] && kj < row_start[j+2]
                if jcol[ki+1] == jcol[kj+1]
                    acc += values[ki+1] / D[jcol[ki+1]+1] * values[kj+1]
                    ki += 1; kj += 1
                elseif jcol[ki+1] < jcol[kj+1]
                    ki += 1
                else
                    kj += 1
                end
            end
            W[(i+row_dest_start)*m_W+j+col_dest_start+1] += alpha * acc
        end
    end
end

function reference_mdinvntrans(m1, m2, m_W, rs1, jc1, v1, rs2, jc2, v2, D,
                               row_dest_start, col_dest_start, alpha, W)
    Threads.@threads for i in 0:m1-1
        for j in 0:m2-1
            acc = 0.0
            ki = rs1[i+1]; kj = rs2[j+1]
            while ki < rs1[i+2] && kj < rs2[j+2]
                if jc1[ki+1] == jc2[kj+1]
                    acc += v1[ki+1] / D[jc1[ki+1]+1] * v2[kj+1]
                    ki += 1; kj += 1
                elseif jc1[ki+1] < jc2[kj+1]
                    ki += 1
                else
                    kj += 1
                end
            end
            W[(i+row_dest_start)*m_W+j+col_dest_start+1] += alpha * acc
        end
    end
end

close_enough(a, b, tol) = abs(a - b) <= tol * (1.0 + abs(b))

function main(args)
    if length(args) != 3
        println("Usage: main.jl <rows> <nnz per row> <repeat>")
        exit(1)
    end
    m = parse(Int, args[1])
    nnz_row = parse(Int, args[2])
    repeat = parse(Int, args[3])

    if !valid_problem_size(m, nnz_row, repeat)
        println("Invalid arguments: <rows>, <nnz per row> and <repeat> must be ",
                "positive, and all derived sizes must fit their integer types")
        exit(1)
    end

    nx = 8 * nnz_row + 1024
    alpha = -1.0
    w_elems = m * m

    h_rs1, h_jc1, h_v1 = gen_csr(m, nx, nnz_row, 123)
    h_rs2, h_jc2, h_v2 = gen_csr(m, nx, nnz_row, 456)
    h_D = gen_diag(nx, 789)
    h_W = Vector{Float64}(undef, w_elems)
    h_ref = Vector{Float64}(undef, w_elems)

    d_rs1 = JACC.array(h_rs1); d_jc1 = JACC.array(h_jc1); d_v1 = JACC.array(h_v1)
    d_rs2 = JACC.array(h_rs2); d_jc2 = JACC.array(h_jc2); d_v2 = JACC.array(h_v2)
    d_D = JACC.array(h_D)
    d_W = JACC.array(Float64, w_elems)

    gx = cld(m, BLOCK_X)
    nitems = gx * cld(m, BLOCK_Y) * Int(BLOCK_X * BLOCK_Y)
    mi = Int32(m)
    diag() = JACC.parallel_for(range = nitems, f = mdinvmtrans_diag,
        args = (Int32(gx), mi, d_rs1, d_jc1, d_v1, d_D, Int32(0), Int32(0), alpha, d_W, mi),
        sync = false, shmem_size = 0)
    offdiag() = JACC.parallel_for(range = nitems, f = mdinvntrans,
        args = (Int32(gx), mi, mi, d_rs1, d_jc1, d_v1, d_rs2, d_jc2, d_v2, d_D,
                Int32(0), Int32(0), alpha, d_W, mi),
        sync = false, shmem_size = 0)

    errors = 0

    # --- diagonal block: W += alpha * J D^{-1} J^T ---
    fill!(d_W, 0.0)
    diag()
    copyto!(h_W, d_W)
    fill!(h_ref, 0.0)
    reference_mdinvmtrans_diag(m, m, h_rs1, h_jc1, h_v1, h_D, 0, 0, alpha, h_ref)
    found = false
    for i in 0:m-1
        for j in i:m-1
            if !close_enough(h_W[i*m+j+1], h_ref[i*m+j+1], 1e-10)
                errors += 1; found = true; break
            end
        end
        found && break
    end

    fill!(d_W, 0.0)
    time = elapsed_ns() do
        for _ in 1:repeat
            diag()
        end
    end
    @printf("Average execution time of addMDinvMtrans (diag block): %f (us)\n", time * 1e-3 / repeat)

    # --- off-diagonal block: W += alpha * J1 D^{-1} J2^T ---
    fill!(d_W, 0.0)
    offdiag()
    copyto!(h_W, d_W)
    fill!(h_ref, 0.0)
    reference_mdinvntrans(m, m, m, h_rs1, h_jc1, h_v1, h_rs2, h_jc2, h_v2, h_D, 0, 0, alpha, h_ref)
    for k in 1:w_elems
        if !close_enough(h_W[k], h_ref[k], 1e-10)
            errors += 1; break
        end
    end

    fill!(d_W, 0.0)
    time = elapsed_ns() do
        for _ in 1:repeat
            offdiag()
        end
    end
    @printf("Average execution time of addMDinvNtrans (off-diag):   %f (us)\n", time * 1e-3 / repeat)

    println(errors == 0 ? "PASS" : "FAIL")
end

main(ARGS)
