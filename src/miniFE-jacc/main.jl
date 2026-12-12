import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# miniFE (CUDA build: MINIFE_SCALAR=double, int ordinals, CSR matrix, MINIFE_KERNELS=0),
# single process. Host stages (mesh, matrix structure, FE assembly, Dirichlet BCs,
# verification) are ported serially in the original's order (the CUDA build has no
# -fopenmp); the CG solve runs on the device. With one process every node id equals
# its row (map_id_to_row is the identity) and make_local_matrix only sets num_cols.
# Not ported: the YAML report file, input_file/load_imbalance/mv_overlap_comm_comp.

# ---------------------------------------------------------------- parameters
function parse_int_param(argstr, name, default::Int)
    r = findfirst(name, argstr)
    r === nothing && return default
    p = last(r) + 1
    p > lastindex(argstr) && return default
    while p <= lastindex(argstr) && argstr[p] in (' ', '=', ':')
        p += 1
    end
    m = match(r"^\s*([+-]?\d+)", argstr[p:end])
    m === nothing ? default : parse(Int, m[1])
end

# ---------------------------------------------------------------- Hex8 element
const X2 = 0.577350269
const GPTS = (-X2, X2)
const GWTS = (1.0, 1.0)

function hex8_gradients!(g, off, x0, x1, x2)
    u = 1.0 - x0; v = 1.0 - x1; w = 1.0 - x2
    up1 = 1.0 + x0; vp1 = 1.0 + x1; wp1 = 1.0 + x2
    g[off+1] = -0.125 * v * w;    g[off+2] = -0.125 * u * w;    g[off+3] = -0.125 * u * v
    g[off+4] = 0.125 * v * w;     g[off+5] = -0.125 * up1 * w;  g[off+6] = -0.125 * up1 * v
    g[off+7] = 0.125 * vp1 * w;   g[off+8] = 0.125 * up1 * w;   g[off+9] = -0.125 * up1 * vp1
    g[off+10] = -0.125 * vp1 * w; g[off+11] = 0.125 * u * w;    g[off+12] = -0.125 * u * vp1
    g[off+13] = -0.125 * v * wp1; g[off+14] = -0.125 * u * wp1; g[off+15] = 0.125 * u * v
    g[off+16] = 0.125 * v * wp1;  g[off+17] = -0.125 * up1 * wp1; g[off+18] = 0.125 * up1 * v
    g[off+19] = 0.125 * vp1 * wp1; g[off+20] = 0.125 * up1 * wp1; g[off+21] = 0.125 * up1 * vp1
    g[off+22] = -0.125 * vp1 * wp1; g[off+23] = 0.125 * u * wp1; g[off+24] = 0.125 * u * vp1
end

function hex8_shape_fns(x0, x1, x2)
    u = 1.0 - x0; v = 1.0 - x1; w = 1.0 - x2
    up1 = 1.0 + x0; vp1 = 1.0 + x1; wp1 = 1.0 + x2
    (0.125 * u * v * w, 0.125 * up1 * v * w, 0.125 * up1 * vp1 * w, 0.125 * u * vp1 * w,
     0.125 * u * v * wp1, 0.125 * up1 * v * wp1, 0.125 * up1 * vp1 * wp1, 0.125 * u * vp1 * wp1)
end

function compute_gradient_values()
    g = zeros(8 * 24)
    off = 0
    for ig in 1:2, jg in 1:2, kg in 1:2
        hex8_gradients!(g, off, GPTS[ig], GPTS[jg], GPTS[kg])
        off += 24
    end
    g
end

@inline function jacobian(c, g, go)
    J00 = J01 = J02 = J10 = J11 = J12 = J20 = J21 = J22 = 0.0
    k = 0
    for i in 1:8
        J00 += g[go+k+1] * c[k+1]; J01 += g[go+k+1] * c[k+2]; J02 += g[go+k+1] * c[k+3]
        J10 += g[go+k+2] * c[k+1]; J11 += g[go+k+2] * c[k+2]; J12 += g[go+k+2] * c[k+3]
        J20 += g[go+k+3] * c[k+1]; J21 += g[go+k+3] * c[k+2]; J22 += g[go+k+3] * c[k+3]
        k += 3
    end
    (J00, J01, J02, J10, J11, J12, J20, J21, J22)
end

function diffusion_matrix_symm!(em, c, g, dx, dy, dz)
    fill!(em, 0.0)
    k = 1.0
    gv_offset = 0
    for ig in 1:2
        wi = GWTS[ig]
        for jg in 1:2
            wi_wj = wi * GWTS[jg]
            for kg in 1:2
                wi_wj_wk = wi_wj * GWTS[kg]
                go = gv_offset
                gv_offset += 24
                J00, J01, J02, J10, J11, J12, J20, J21, J22 = jacobian(c, g, go)
                term0 = J22 * J11 - J21 * J12
                term1 = J22 * J01 - J21 * J02
                term2 = J12 * J01 - J11 * J02
                detJ = J00 * term0 - J10 * term1 + J20 * term2
                inv_detJ = 1.0 / detJ
                i0 = term0 * inv_detJ
                i1 = -term1 * inv_detJ
                i2 = term2 * inv_detJ
                i3 = -(J22 * J10 - J20 * J12) * inv_detJ
                i4 = (J22 * J00 - J20 * J02) * inv_detJ
                i5 = -(J12 * J00 - J10 * J02) * inv_detJ
                i6 = (J21 * J10 - J20 * J11) * inv_detJ
                i7 = -(J21 * J00 - J20 * J01) * inv_detJ
                i8 = (J11 * J00 - J10 * J01) * inv_detJ
                kdw = k * detJ * wi_wj_wk
                for i in 1:8
                    gv0 = g[go+1]; gv1 = g[go+2]; gv2 = g[go+3]
                    dx[i] = gv0 * i0 + gv1 * i1 + gv2 * i2
                    dy[i] = gv0 * i3 + gv1 * i4 + gv2 * i5
                    dz[i] = gv0 * i6 + gv1 * i7 + gv2 * i8
                    go += 3
                end
                offset = 1
                for m in 1:8
                    dxm = dx[m]; dym = dy[m]; dzm = dz[m]
                    em[offset] += kdw * ((dxm * dxm) + (dym * dym) + (dzm * dzm))
                    offset += 1
                    for n in m+1:8
                        em[offset] += kdw * ((dxm * dx[n]) + (dym * dy[n]) + (dzm * dz[n]))
                        offset += 1
                    end
                end
            end
        end
    end
end

function source_vector!(ev, c, g)
    fill!(ev, 0.0)
    Q = 1.0
    gv_offset = 0
    for ig in 1:2
        wi = GWTS[ig]
        for jg in 1:2
            wj = GWTS[jg]
            for kg in 1:2
                wk = GWTS[kg]
                psi = hex8_shape_fns(GPTS[ig], GPTS[jg], GPTS[kg])
                J00, J01, J02, J10, J11, J12, J20, J21, J22 = jacobian(c, g, gv_offset)
                gv_offset += 24
                term0 = J22 * J11 - J21 * J12
                term1 = J22 * J01 - J21 * J02
                term2 = J12 * J01 - J11 * J02
                detJ = J00 * term0 - J10 * term1 + J20 * term2
                term = Q * detJ * wi * wj * wk
                for i in 1:8
                    ev[i] += psi[i] * term
                end
            end
        end
    end
end

# ---------------------------------------------------------------- mesh / matrix
@inline function get_id(nx, ny, nz, x, y, z)
    (x < 0 || y < 0 || z < 0) && return Int32(-1)
    (x >= nx || y >= ny || z >= nz) && return Int32(-1)
    Int32(x + nx * y + nx * ny * z)
end

function generate_matrix_structure(nx1, ny1, nz1)
    nrows = nx1 * ny1 * nz1
    row_offsets = zeros(Int32, nrows + 1)
    for r in 0:nrows-1
        iz = r ÷ (nx1 * ny1); iy = (r ÷ nx1) % ny1; ix = r % nx1
        nnz = 0
        for sz in -1:1, sy in -1:1, sx in -1:1
            col = get_id(nx1, ny1, nz1, ix + sx, iy + sy, iz + sz)
            (col >= 0 && col < nrows) && (nnz += 1)
        end
        row_offsets[r+2] = nnz
    end
    for i in 1:nrows
        row_offsets[i+1] += row_offsets[i]
    end
    nnz = Int(row_offsets[end])
    cols = Vector{Int32}(undef, nnz)
    coefs = zeros(Float64, nnz)
    for r in 0:nrows-1
        iz = r ÷ (nx1 * ny1); iy = (r ÷ nx1) % ny1; ix = r % nx1
        off = Int(row_offsets[r+1])
        for sz in -1:1, sy in -1:1, sx in -1:1
            col = get_id(nx1, ny1, nz1, ix + sx, iy + sy, iz + sz)
            if col >= 0 && col < nrows
                off += 1
                cols[off] = col
            end
        end
        # columns come out ascending, so sort_if_needed never sorts
    end
    (; nrows, row_offsets, cols, coefs)
end

# sum_into_row for one entry: lower_bound in the row's sorted columns
@inline function sum_into!(A, row, col, val)
    lo = Int(A.row_offsets[row+1]) + 1
    hi = Int(A.row_offsets[row+2])
    while lo <= hi
        mid = (lo + hi) >>> 1
        if A.cols[mid] < col
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    if lo <= Int(A.row_offsets[row+2]) && A.cols[lo] == col
        A.coefs[lo] += val
    end
end

function assemble_FE_data!(A, b, nx, ny, nz)
    nx1, ny1, nz1 = nx + 1, ny + 1, nz + 1
    g = compute_gradient_values()
    c = zeros(24); em = zeros(36); ev = zeros(8)
    dx = zeros(8); dy = zeros(8); dz = zeros(8)
    ids = zeros(Int32, 8)
    hx = 1.0 / nx; hy = 1.0 / ny; hz = 1.0 / nz
    xdiv = nx1 > 1 ? nx1 - 1 : 1
    ydiv = ny1 > 1 ? ny1 - 1 : 1
    zdiv = nz1 > 1 ? nz1 - 1 : 1
    for ez in 0:nz-1, ey in 0:ny-1, ex in 0:nx-1
        node0 = get_id(nx1, ny1, nz1, ex, ey, ez)
        ids[1] = node0;              ids[2] = node0 + 1
        ids[3] = node0 + nx1 + 1;    ids[4] = node0 + nx1
        ids[5] = node0 + nx1 * ny1;  ids[6] = node0 + 1 + nx1 * ny1
        ids[7] = node0 + nx1 + nx1 * ny1 + 1; ids[8] = node0 + nx1 + nx1 * ny1
        z = (1.0 * (node0 ÷ (nx1 * ny1))) / zdiv
        y = 1.0 * ((node0 % (nx1 * ny1)) ÷ nx1) / ydiv
        x = 1.0 * (node0 % nx1) / xdiv
        c[1] = x;       c[2] = y;       c[3] = z
        c[4] = x + hx;  c[5] = y;       c[6] = z
        c[7] = x + hx;  c[8] = y + hy;  c[9] = z
        c[10] = x;      c[11] = y + hy; c[12] = z
        c[13] = x;      c[14] = y;      c[15] = z + hz
        c[16] = x + hx; c[17] = y;      c[18] = z + hz
        c[19] = x + hx; c[20] = y + hy; c[21] = z + hz
        c[22] = x;      c[23] = y + hy; c[24] = z + hz
        diffusion_matrix_symm!(em, c, g, dx, dy, dz)
        source_vector!(ev, c, g)
        # sum_in_symm_elem_matrix
        row_offset = 0
        for i in 0:7
            row = ids[i+1]
            for k in 0:7-i
                sum_into!(A, row, ids[i+k+1], em[row_offset+k+1])
            end
            row_offset += 8 - i
            offset = i
            for j in 0:i-1
                sum_into!(A, row, ids[j+1], em[offset+1])
                offset += 8 - (j + 1)
            end
        end
        for i in 1:8
            b[ids[i]+1] += ev[i]
        end
    end
end

function bc_rows(nx1, ny1, nz1)
    nrows = nx1 * ny1 * nz1
    bc0 = falses(nrows); bc1 = falses(nrows)
    for iz in 0:nz1-1, iy in 0:ny1-1   # x = 0
        bc0[get_id(nx1, ny1, nz1, 0, iy, iz)+1] = true
    end
    for iz in 0:nz1-1, ix in 0:nx1-1   # y = 0
        bc0[get_id(nx1, ny1, nz1, ix, 0, iz)+1] = true
    end
    for iy in 0:ny1-1, ix in 0:nx1-1   # z = 0
        bc0[get_id(nx1, ny1, nz1, ix, iy, 0)+1] = true
    end
    for iy in 0:ny1-1, iz in 0:nz1-1   # x = 1
        bc1[get_id(nx1, ny1, nz1, nx1 - 1, iy, iz)+1] = true
    end
    for ix in 0:nx1-1, iz in 0:nz1-1   # y = 1 (the original puts it in bc_rows_0)
        bc0[get_id(nx1, ny1, nz1, ix, ny1 - 1, iz)+1] = true
    end
    for ix in 0:nx1-1, iy in 0:ny1-1   # z = 1
        bc0[get_id(nx1, ny1, nz1, ix, iy, nz1 - 1)+1] = true
    end
    bc0, bc1
end

function impose_dirichlet!(val, A, b, bc)
    nrows = A.nrows
    for row in 0:nrows-1
        bc[row+1] || continue
        b[row+1] = val
        for j in A.row_offsets[row+1]+1:A.row_offsets[row+2]
            A.coefs[j] = A.cols[j] == row ? 1.0 : 0.0
        end
    end
    for i in 0:nrows-1
        bc[i+1] && continue
        s = 0.0
        for j in A.row_offsets[i+1]+1:A.row_offsets[i+2]
            if bc[A.cols[j]+1]
                s += A.coefs[j]
                A.coefs[j] = 0.0
            end
        end
        b[i+1] -= s * val
    end
end

# ---------------------------------------------------------------- verification
const PI_ = 3.141592653589793238462
const PI_SQR = PI_ * PI_
const TERM0 = 16.0 / PI_SQR
fcn_l(p, q) = sqrt((2p + 1) * (2p + 1) * PI_SQR + (2q + 1) * (2q + 1) * PI_SQR)
fcn(n, u) = (2n + 1) * PI_ * u
function soln(x, y, z, max_p, max_q)
    s = 0.0
    for p in 0:max_p
        sin_py = sin(fcn(p, y)) / (2p + 1)
        for q in 0:max_q
            sin_qz = sin(fcn(q, z)) / (2q + 1)
            l = fcn_l(p, q)
            tmp = (sinh(l * x) * sin_py) * (sin_qz / sinh(l))
            if tmp == tmp
                s += tmp
            else
                break
            end
        end
    end
    TERM0 * s
end

function verify_solution(nx1, ny1, nz1, x, tolerance)
    rows = Int[]; coords = NTuple{3,Float64}[]
    xdiv = nx1 > 1 ? nx1 - 1 : 1; ydiv = ny1 > 1 ? ny1 - 1 : 1; zdiv = nz1 > 1 ? nz1 - 1 : 1
    roffset = 0
    for iz in 0:nz1-1, iy in 0:ny1-1, ix in 0:nx1-1
        id = get_id(nx1, ny1, nz1, ix, iy, iz)
        zc = (1.0 * (id ÷ (nx1 * ny1))) / zdiv
        yc = 1.0 * ((id % (nx1 * ny1)) ÷ nx1) / ydiv
        xc = 1.0 * (id % nx1) / xdiv
        if abs(xc - 0.5) < 0.05 && abs(yc - 0.5) < 0.05 && abs(zc - 0.5) < 0.05
            push!(rows, roffset); push!(coords, (xc, yc, zc))
        end
        roffset += 1
    end
    num_terms = 300
    analytic = zeros(length(rows))
    Threads.@threads for i in eachindex(rows)   # independent points
        xc, yc, zc = coords[i]
        analytic[i] = if xc == 1.0
            1.0
        elseif xc == 0.0 || yc == 0.0 || zc == 0.0
            0.0
        elseif yc == 1.0 || zc == 1.0
            0.0
        else
            soln(xc, yc, zc, num_terms, num_terms)
        end
    end
    max_err = 0.0; max_comp = 0.0; max_an = 0.0; max_c = (0.0, 0.0, 0.0)
    for i in eachindex(rows)
        computed = x[rows[i]+1]
        err = abs(analytic[i] - computed)
        if err > max_err
            max_err = err; max_comp = computed; max_an = analytic[i]; max_c = coords[i]
        end
    end
    if max_err > tolerance
        @printf("max absolute error is %g:\n", max_err)
        @printf("   at position (%g,%g,%g), \n", max_c...)
        @printf("   computed solution: %g,  analytic solution: %g\n", max_comp, max_an)
    else
        @printf("solution matches analytic solution to within %g or better.\n", tolerance)
    end
    max_err > tolerance ? 1 : 0
end

# ---------------------------------------------------------------- device CG
@inline function matvec_kernel(row, ro, cols, coefs, x, y)
    @inbounds begin
        rs = ro[row] + 1
        re = ro[row+1]
        s = 0.0
        for i in rs:re
            s += coefs[i] * x[cols[i]+1]
        end
        y[row] = s
    end
end
matvec!(n, ro, cols, coefs, x, y) =
    JACC.parallel_for(range = n, f = matvec_kernel, args = (ro, cols, coefs, x, y), sync = false, threads = 256, shmem_size = 0)

@inline wx_kernel(i, x, w) = @inbounds w[i] = x[i]
@inline wax_kernel(i, a, x, w) = @inbounds w[i] = a * x[i]
@inline wxby_kernel(i, x, b, y, w) = @inbounds w[i] = x[i] + b * y[i]
@inline waxby_kernel(i, a, x, b, y, w) = @inbounds w[i] = a * x[i] + b * y[i]
@inline dyx_kernel(i, x, y) = @inbounds y[i] += x[i]
@inline dyax_kernel(i, a, x, y) = @inbounds y[i] += a * x[i]
@inline yxby_kernel(i, x, b, y) = @inbounds y[i] = x[i] + b * y[i]
@inline yaxby_kernel(i, a, x, b, y) = @inbounds y[i] = a * x[i] + b * y[i]
launch(n, f, args) = JACC.parallel_for(range = n, f = f, args = args, sync = false, threads = 256, shmem_size = 0)

function waxpby!(n, alpha, x, beta, y, w)
    if beta == 0.0
        alpha == 1.0 ? launch(n, wx_kernel, (x, w)) : launch(n, wax_kernel, (alpha, x, w))
    else
        alpha == 1.0 ? launch(n, wxby_kernel, (x, beta, y, w)) : launch(n, waxby_kernel, (alpha, x, beta, y, w))
    end
end

function daxpby!(n, alpha, x, beta, y)
    if alpha == 1.0 && beta == 1.0
        launch(n, dyx_kernel, (x, y))
    elseif beta == 1.0
        launch(n, dyax_kernel, (alpha, x, y))
    elseif alpha == 1.0
        launch(n, yxby_kernel, (x, beta, y))
    elseif beta == 0.0
        launch(n, wax_kernel, (alpha, x, y))
    else
        launch(n, yaxby_kernel, (alpha, x, beta, y))
    end
end

# dot_kernel + final_reduce (block 256, at most 256 blocks), same summation order:
# one item per CUDA thread for the grid-stride sums, then each block's shared-memory
# tree replayed serially by one item, then the final tree over the 256 block sums.
const DOT_BS = 256
const DOT_MAXB = 256
@inline function dot_partial_kernel(t, n, nthreads, x, y, part)
    @inbounds begin
        s = 0.0
        idx = t
        while idx <= n
            s += x[idx] * y[idx]
            idx += nthreads
        end
        part[t] = s
    end
end
@inline function tree256!(red, base)
    @inbounds begin
        s = DOT_BS ÷ 2
        while s > 0
            for t in 1:s
                red[base+t] = red[base+t] + red[base+t+s]
            end
            s ÷= 2
        end
    end
end
@inline function dot_block_kernel(b, nblocks, part, d)
    @inbounds if b <= nblocks
        tree256!(part, (b - 1) * DOT_BS)
        d[b] = part[(b-1)*DOT_BS+1]
    else
        d[b] = 0.0   # cudaMemset of the unused block slots
    end
end
@inline dot_final_kernel(i, d) = tree256!(d, 0)

function dot_dev(n, x, y, part, d, h)
    nblocks = min(DOT_MAXB, (n + DOT_BS - 1) ÷ DOT_BS)
    nthreads = nblocks * DOT_BS
    JACC.parallel_for(range = nthreads, f = dot_partial_kernel, args = (n, nthreads, x, y, part), sync = false, threads = DOT_BS, shmem_size = 0)
    JACC.parallel_for(range = DOT_MAXB, f = dot_block_kernel, args = (nblocks, part, d), sync = false, threads = 32, shmem_size = 0)
    JACC.parallel_for(range = 1, f = dot_final_kernel, args = (d,), sync = false, shmem_size = 0)
    copyto!(h, 1, d, 1, 1)
    h[1]
end

function cg_solve(io, ro_h, cols_h, coefs_h, b_h, x_h, nrows, max_iter, tolerance)
    total_time = time()
    n = nrows
    r_h = zeros(Float64, n); p_h = zeros(Float64, n); Ap_h = zeros(Float64, n)
    normr = 0.0
    rtrans = 0.0
    oldrtrans = 0.0
    print_freq = max_iter ÷ 10
    print_freq > 50 && (print_freq = 50)
    print_freq < 1 && (print_freq = 1)
    one_ = 1.0; zero_ = 0.0
    d_r = JACC.array(r_h); d_p = JACC.array(p_h); d_Ap = JACC.array(Ap_h)
    d_x = JACC.array(x_h); d_b = JACC.array(b_h)
    d_ro = JACC.array(ro_h); d_cols = JACC.array(cols_h); d_coefs = JACC.array(coefs_h)
    d_part = JACC.array(Float64, DOT_MAXB * DOT_BS)
    d_dot = JACC.array(Float64, DOT_MAXB)
    h = zeros(Float64, 1)

    waxpby!(n, one_, d_x, zero_, d_x, d_p)
    matvec!(n, d_ro, d_cols, d_coefs, d_p, d_Ap)
    waxpby!(n, one_, d_b, -one_, d_Ap, d_r)
    rtrans = dot_dev(n, d_r, d_r, d_part, d_dot, h)
    normr = sqrt(rtrans)
    @printf(io, "Initial Residual = %g\n", normr)

    brkdown_tol = eps(Float64)
    num_iters = 0
    k = 1
    while k <= max_iter && normr > tolerance
        if k == 1
            waxpby!(n, one_, d_r, zero_, d_r, d_p)
        else
            oldrtrans = rtrans
            rtrans = dot_dev(n, d_r, d_r, d_part, d_dot, h)
            beta = rtrans / oldrtrans
            daxpby!(n, one_, d_r, beta, d_p)
        end
        normr = sqrt(rtrans)
        if k % print_freq == 0 || k == max_iter
            @printf(io, "Iteration = %d   Residual = %g\n", k, normr)
        end
        matvec!(n, d_ro, d_cols, d_coefs, d_p, d_Ap)
        p_ap_dot = dot_dev(n, d_Ap, d_p, d_part, d_dot, h)
        if p_ap_dot < brkdown_tol
            vnorm = sqrt(dot_dev(n, d_Ap, d_Ap, d_part, d_dot, h))
            wnorm = sqrt(dot_dev(n, d_p, d_p, d_part, d_dot, h))
            if p_ap_dot < 0 || abs(p_ap_dot) <= 100 * vnorm * wnorm * eps(Float64)
                println(stderr, "miniFE::cg_solve ERROR, numerical breakdown!")
                return (num_iters, normr, time() - total_time)
            else
                brkdown_tol = 0.1 * p_ap_dot
            end
        end
        alpha = rtrans / p_ap_dot
        daxpby!(n, alpha, d_p, one_, d_x)
        daxpby!(n, -alpha, d_Ap, one_, d_r)
        num_iters = k
        k += 1
    end
    copyto!(x_h, 1, d_x, 1, n)
    (num_iters, normr, time() - total_time)
end

# JIT warm-up: the whole pipeline on a 4x4x4 mesh (several CG iterations), CG output to devnull.
function warmup()
    bc0, bc1 = bc_rows(5, 5, 5)
    A = generate_matrix_structure(5, 5, 5)
    b = zeros(A.nrows); x = zeros(A.nrows)
    assemble_FE_data!(A, b, 4, 4, 4)
    impose_dirichlet!(0.0, A, b, bc0)
    impose_dirichlet!(1.0, A, b, bc1)
    cg_solve(devnull, A.row_offsets, A.cols, A.coefs, b, x, A.nrows, 200, eps(Float64))
    @sprintf("%g", 1.0)
    JACC.synchronize()
end

function run_timed(msg, f, t_total)
    @printf("%30s", msg); flush(stdout)
    t0 = time()
    f()
    t_inc = time() - t0
    t_total += t_inc
    @printf("%gs, total time: %g\n", t_inc, t_total)
    t_inc, t_total
end

function main(args)
    argstr = join(["miniFE"; args], " ")
    for p in ("input_file", "load_imbalance", "mv_overlap_comm_comp")
        occursin(p, argstr) && println(stderr, "miniFE-jacc: parameter $p is not supported (ignored)")
    end
    nx = parse_int_param(argstr, "nx", 10)
    ny = parse_int_param(argstr, "ny", nx)
    nz = parse_int_param(argstr, "nz", ny)

    start_time = time()
    println("MiniFE Mini-App, OpenMP Peer Implementation")
    println("Creating OpenMP Thread Pool...")
    println("Counted: 8 threads.")
    println("Running MiniFE Mini-App...")
    nx1, ny1, nz1 = nx + 1, ny + 1, nz + 1

    warmup()

    @printf("%30s", "creating/filling mesh..."); flush(stdout)
    t_start = time()
    t0 = time()
    bc0, bc1 = bc_rows(nx1, ny1, nz1)
    mesh_fill = time() - t0
    t_total = time() - t_start
    @printf("%gs, total time: %g\n", mesh_fill, t_total)

    A = nothing
    _, t_total = run_timed("generating matrix structure...", () -> (A = generate_matrix_structure(nx1, ny1, nz1)), t_total)
    A = A::NamedTuple
    b = zeros(Float64, A.nrows)
    x = zeros(Float64, A.nrows)
    _, t_total = run_timed("assembling FE data...", () -> assemble_FE_data!(A, b, nx, ny, nz), t_total)
    _, t_total = run_timed("imposing Dirichlet BC...", () -> impose_dirichlet!(0.0, A, b, bc0), t_total)
    _, t_total = run_timed("imposing Dirichlet BC...", () -> impose_dirichlet!(1.0, A, b, bc1), t_total)
    _, t_total = run_timed("making matrix indices local...", () -> nothing, t_total)

    max_iters = 200
    tol = eps(Float64)
    println("Starting CG solver ... ")
    num_iters, rnorm, total = cg_solve(stdout, A.row_offsets, A.cols, A.coefs, b, x, A.nrows, max_iters, tol)
    @printf("Final Resid Norm: %g\n", rnorm)
    tolerance = 0.06
    println("verifying solution at ~ (0.5, 0.5, 0.5) ...")
    verify_result = verify_solution(nx1, ny1, nz1, x, tolerance)
    @printf("Average time per iteration: %g\n", total / num_iters)
    if get(ENV, "OUTPUT", "") == "yes"   # scratch comparison with a patched CUDA build
        write("x_jacc.bin", x); write("b_jacc.bin", b)
    end
    exit(verify_result)
end

main(ARGS)
