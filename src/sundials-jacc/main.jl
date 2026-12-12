import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const real = Float64
const IDXT = Int32
const DBL_MAX = floatmax(Float64)
const NP_FOLD = 64  # lanes per reduction slot in the fold launch

# ---------------------------------------------------------------------------
# Streaming vector kernels
# ---------------------------------------------------------------------------
@inline function k_setup(i, reltol, Sabstol, h, r, fract, uround, ycur, Vabstol, cflag, mm,
                         fpred, zn1, ypred, Min, ewt, ewtsv, tempv, save, ftemp, yform,
                         Mdiag, ybuild, Mupd)
    yc = ycur[i]
    w = 1.0 / (reltol * abs(yc) + Sabstol)
    ewt[i] = w
    ewtsv[i] = 1.0 / (reltol * abs(yc) + Vabstol[i])

    tmp = (abs(cflag[i]) >= 1.5) ? 1.0 : 0.0
    tmp = tmp * cflag[i] / w
    save[i] = -0.1 * tmp
    tempv[i] = (yc - 0.1 * tmp) * mm[i]

    ft = h * fpred[i] - zn1[i]
    ftemp[i] = ft
    yform[i] = r * ft + ypred[i]

    mval = fract * ft - h * (Min[i] - fpred[i])
    yv = ft * w
    test = abs(yv) >= uround
    bit = test ? 1.0 : 0.0
    bitcomp = test ? 0.0 : -1.0
    yv = fract * ft * bit - bitcomp
    md = mval / yv * bit - bitcomp
    Mdiag[i] = md
    ybuild[i] = yv

    Mupd[i] = r * (1.0 / md - 1.0) + 1.0
    return nothing
end

@inline function k_scaleInv(i, denom, a)
    a[i] = a[i] * (1.0 / denom[6])
    return nothing
end

# ---------------------------------------------------------------------------
# Reductions. The original's shuffle + shared block reduction and per-block
# atomics become: strided per-item partials (6 per item) in scratch, then a
# fold launch of NP_FOLD lanes per slot whose results combine atomically.
# ---------------------------------------------------------------------------
@inline function reduceAndAdvance(p, res, ewt, ycur, damp, part, n, P)
    sdot = 0.0; swl2 = 0.0; sl1 = 0.0
    smx = -DBL_MAX; smn = DBL_MAX; symx = -DBL_MAX
    i = p
    while i <= n
        rv = res[i]; q = rv * ewt[i]; a = abs(rv)
        sdot += q; swl2 += q * q; sl1 += a
        smx = max(a, smx); smn = min(rv, smn)
        yn = ycur[i] - damp * rv
        ycur[i] = yn
        symx = max(abs(yn), symx)
        i += P
    end
    part[p] = sdot
    part[P + p] = swl2
    part[2P + p] = smx
    part[3P + p] = sl1
    part[4P + p] = smn
    part[5P + p] = symx
    return nothing
end

@inline function foldRed(t, part, red, P)
    k, l = divrem(t - 1, NP_FOLD)   # slot k (0-based), lane l
    ismax = (k == 2) | (k == 5)
    ismin = k == 4
    v = ismax ? -DBL_MAX : (ismin ? DBL_MAX : 0.0)
    base = k * P
    j = l + 1
    while j <= P
        x = part[base + j]
        v = ismax ? max(v, x) : (ismin ? min(v, x) : v + x)
        j += NP_FOLD
    end
    if ismax
        red[k+1] < v && JACC.@atomic :monotonic red[k+1] max v
    elseif ismin
        red[k+1] > v && JACC.@atomic :monotonic red[k+1] min v
    else
        JACC.@atomic :monotonic red[k+1] += v
    end
    return nothing
end

@inline function k_resetRed(i, r)
    r[1] = 0.0; r[2] = 0.0; r[3] = -DBL_MAX
    r[4] = 0.0; r[5] = DBL_MAX; r[6] = -DBL_MAX
    return nothing
end

# ---------------------------------------------------------------------------
# Batched block-CSR kernels: one item per output row (block, row)
# ---------------------------------------------------------------------------
@inline function matvecResidBCSR(t, m, blocknnz, A, rowptr, colind, x, y, rl1, ngamma,
                                 zn1, ycor, res)
    block, row = divrem((t - 1) % IDXT, m)
    tmp = rowptr[row+1]
    rownnz = rowptr[row+2] - tmp
    idxl = tmp
    idxg = block * blocknnz + tmp
    rowg = block * m + row
    colg = block * m
    sum = 0.0
    for j in IDXT(0):rownnz-IDXT(1)
        sum += A[idxg+j+1] * x[colg+colind[idxl+j+1]+1]
    end
    y[rowg+1] = sum
    res[rowg+1] = ngamma * sum + (rl1 * zn1[rowg+1] + ycor[rowg+1])
    return nothing
end

@inline function scaleAddIKernelBCSR(t, m, blocknnz, c, src, dst, rowptr, colind)
    block, row = divrem((t - 1) % IDXT, m)
    tmp = rowptr[row+1]
    rownnz = rowptr[row+2] - tmp
    idxl = tmp
    idxg = block * blocknnz + tmp
    for j in IDXT(0):rownnz-IDXT(1)
        v = c * src[idxg+j+1]
        if colind[idxl+j+1] == row
            v += 1.0
        end
        dst[idxg+j+1] = v
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Host driver
# ---------------------------------------------------------------------------
function dev(a::Vector{T}) where {T}
    d = JACC.array(T, length(a))
    copyto!(d, a)
    return d
end

function sundials_miniapp(steps, newton, inp, out)
    m = inp.m; nblocks = inp.nblocks; blocknnz = inp.blocknnz
    n = Int(m) * nblocks
    nnz_total = Int(nblocks) * blocknnz

    d_rowptr = dev(inp.rowptr); d_colind = dev(inp.colind)
    d_ycur = dev(inp.ycur0); d_Vabstol = dev(inp.Vabstol); d_cflag = dev(inp.cflag)
    d_mm = dev(inp.mm); d_zn1 = dev(inp.zn1); d_ycor = dev(inp.ycor)
    d_fpred = dev(inp.fpred); d_ypred = dev(inp.ypred); d_Min = dev(inp.Min)
    d_J = dev(inp.Jvals)
    d_ewt = JACC.array(real, n); d_ewtsv = JACC.array(real, n); d_tempv = JACC.array(real, n)
    d_save = JACC.array(real, n); d_ftemp = JACC.array(real, n); d_yform = JACC.array(real, n)
    d_Mdiag = JACC.array(real, n); d_ybuild = JACC.array(real, n); d_Mupd = JACC.array(real, n)
    d_res = JACC.array(real, n); d_Mbcsr = JACC.array(real, nnz_total); d_Ax = JACC.array(real, n)
    d_red = JACC.array(real, 6)
    P = NP_FOLD * cld(min(n, 40960), NP_FOLD)  # partials per slot
    d_part = JACC.array(real, 6P)

    reltol = inp.reltol; Sabstol = inp.Sabstol; rl1 = inp.rl1; ngamma = inp.ngamma
    h = inp.h; r = inp.r; fract = inp.fract; uround = inp.uround; c = -inp.gamma; damp = inp.damp
    nrows = Int(m) * nblocks

    work = () -> begin
        for s in 1:steps
            JACC.parallel_for(range = n, f = k_setup,
                              args = (reltol, Sabstol, h, r, fract, uround, d_ycur, d_Vabstol,
                                      d_cflag, d_mm, d_fpred, d_zn1, d_ypred, d_Min, d_ewt,
                                      d_ewtsv, d_tempv, d_save, d_ftemp, d_yform, d_Mdiag,
                                      d_ybuild, d_Mupd),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = nrows, f = scaleAddIKernelBCSR,
                              args = (m, blocknnz, c, d_J, d_Mbcsr, d_rowptr, d_colind),
                              sync = false, shmem_size = 0)
            for it in 1:newton
                JACC.parallel_for(range = nrows, f = matvecResidBCSR,
                                  args = (m, blocknnz, d_Mbcsr, d_rowptr, d_colind, d_ycur,
                                          d_Ax, rl1, ngamma, d_zn1, d_ycor, d_res),
                                  sync = false, shmem_size = 0)
            end
            JACC.parallel_for(range = 1, f = k_resetRed, args = (d_red,), sync = false, shmem_size = 0)
            JACC.parallel_for(range = P, f = reduceAndAdvance,
                              args = (d_res, d_ewt, d_ycur, damp, d_part, n, P),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = 6 * NP_FOLD, f = foldRed, args = (d_part, d_red, P),
                              threads = NP_FOLD, sync = false, shmem_size = 0)
            JACC.parallel_for(range = n, f = k_scaleInv, args = (d_red, d_ycur),
                              sync = false, shmem_size = 0)
        end
    end
    ns_total = elapsed_ns(work)

    hred = Array(d_red)
    out.scal .= (hred[1], hred[2], hred[3], hred[4], hred[5])
    copyto!(out.ewt, d_ewt); copyto!(out.ewtsv, d_ewtsv); copyto!(out.tempv, d_tempv)
    copyto!(out.ftemp, d_ftemp); copyto!(out.Mdiag, d_Mdiag); copyto!(out.Mupd, d_Mupd)
    copyto!(out.res, d_res); copyto!(out.Mbcsr, d_Mbcsr); copyto!(out.Ax, d_Ax)
    copyto!(out.ycur, d_ycur)
    return ns_total
end

# Host reference: identical serial sequence (utils.cpp)
function reference(steps, newton, inp, out)
    m = inp.m; nblocks = inp.nblocks; blocknnz = inp.blocknnz
    n = Int(m) * nblocks
    nnz_total = Int(nblocks) * blocknnz
    reltol = inp.reltol; Sabstol = inp.Sabstol; rl1 = inp.rl1; ngamma = inp.ngamma
    h = inp.h; r = inp.r; fract = inp.fract; uround = inp.uround; c = -inp.gamma; damp = inp.damp
    rowptr = inp.rowptr; colind = inp.colind
    Vabstol = inp.Vabstol; cflag = inp.cflag; mm = inp.mm; fpred = inp.fpred; zn1 = inp.zn1
    ypred = inp.ypred; Min = inp.Min; ycor = inp.ycor; Jvals = inp.Jvals

    ycur = copy(inp.ycur0)
    yform = zeros(n); ybuild = zeros(n); save = zeros(n)
    ewt = out.ewt; ewtsv = out.ewtsv; tempv = out.tempv; ftemp = out.ftemp
    Mdiag = out.Mdiag; Mupd = out.Mupd; res = out.res; Mbcsr = out.Mbcsr; Ax = out.Ax

    for s in 1:steps
        @inbounds for i in 1:n
            ewt[i] = 1.0 / (reltol * abs(ycur[i]) + Sabstol)
            ewtsv[i] = 1.0 / (reltol * abs(ycur[i]) + Vabstol[i])
        end
        @inbounds for i in 1:n
            tmp = (abs(cflag[i]) >= 1.5) ? 1.0 : 0.0
            tmp = tmp * cflag[i]
            tmp = tmp / ewt[i]
            save[i] = -0.1 * tmp
            tmp = ycur[i] - 0.1 * tmp
            tempv[i] = tmp * mm[i]
        end
        @inbounds for i in 1:n
            ftemp[i] = h * fpred[i] - zn1[i]
            yform[i] = r * ftemp[i] + ypred[i]
        end
        @inbounds for i in 1:n
            mval = fract * ftemp[i] - h * (Min[i] - fpred[i])
            yv = ftemp[i] * ewt[i]
            test = abs(yv) >= uround
            bit = test ? 1.0 : 0.0
            bitcomp = test ? 0.0 : -1.0
            yv = fract * ftemp[i] * bit - bitcomp
            Mdiag[i] = mval / yv * bit - bitcomp
            ybuild[i] = yv
        end
        @inbounds for i in 1:n
            Mupd[i] = r * (1.0 / Mdiag[i] - 1.0) + 1.0
        end

        copyto!(Mbcsr, Jvals)
        @inbounds for block in 0:nblocks-1, row in 0:m-1
            tmp = rowptr[row+1]
            rownnz = rowptr[row+2] - tmp
            idxg = block * blocknnz + tmp
            for j in 0:rownnz-1
                if colind[tmp+j+1] == row
                    Mbcsr[idxg+j+1] = c * Mbcsr[idxg+j+1] + 1.0
                else
                    Mbcsr[idxg+j+1] = c * Mbcsr[idxg+j+1]
                end
            end
        end

        for it in 1:newton
            @inbounds for block in 0:nblocks-1, row in 0:m-1
                tmp = rowptr[row+1]
                rownnz = rowptr[row+2] - tmp
                idxg = block * blocknnz + tmp
                colg = block * m
                sum = 0.0
                for j in 0:rownnz-1
                    sum += Mbcsr[idxg+j+1] * ycur[colg+colind[tmp+j+1]+1]
                end
                Ax[block*m+row+1] = sum
            end
            @inbounds for i in 1:n
                res[i] = ngamma * Ax[i] + (rl1 * zn1[i] + ycor[i])
            end
        end

        dot = 0.0; wl2 = 0.0; l1 = 0.0; mx = 0.0; mn = res[1]
        @inbounds for i in 1:n
            p = res[i] * ewt[i]
            dot += p
            wl2 += p * p
            a = abs(res[i])
            l1 += a
            if a > mx; mx = a; end
            if res[i] < mn; mn = res[i]; end
        end
        out.scal .= (dot, wl2, mx, l1, mn)

        @inbounds for i in 1:n
            ycur[i] = ycur[i] - damp * res[i]
        end
        nrm = 0.0
        @inbounds for i in 1:n
            a = abs(ycur[i])
            if a > nrm; nrm = a; end
        end
        @inbounds for i in 1:n
            ycur[i] = ycur[i] * (1.0 / nrm)
        end
    end
    out.ycur .= ycur
    return nothing
end

# ---------------------------------------------------------------------------
# Inputs (utils.cpp)
# ---------------------------------------------------------------------------
srand48(seed) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), seed)
drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

function init_pattern(m, nnz_per_row, rowptr, colind)
    nnz_per_row > m && (nnz_per_row = m)
    g = CRand(1234)
    idx = 0
    used = zeros(Bool, m)
    for row in 0:m-1
        rowptr[row+1] = idx
        fill!(used, false)
        used[row+1] = true
        count = 1
        while count < nnz_per_row
            col = crand(g) % m
            if !used[col+1]
                used[col+1] = true
                count += 1
            end
        end
        for j in 0:m-1
            if used[j+1]
                colind[idx+1] = j
                idx += 1
            end
        end
    end
    rowptr[m+1] = idx
    return IDXT(idx)
end

function init_values(n, seed)
    srand48(seed)
    return [0.5 + drand48() for _ in 1:n]
end

function init_data(n, seed, lo, hi)
    srand48(seed)
    return [lo + (hi - lo) * drand48() for _ in 1:n]
end

function check(a, b)
    diff = 0.0; sum = 0.0
    for i in eachindex(a)
        diff += abs(a[i] - b[i])
        sum += abs(b[i])
    end
    return sum > 0 ? diff / sum : diff
end

function rel_err(a, b)
    d = abs(a - b)
    s = abs(b)
    return s > 0 ? d / s : d
end

alloc_out(n, nnz_total) = (ewt = zeros(n), ewtsv = zeros(n), tempv = zeros(n), ftemp = zeros(n),
                           Mdiag = zeros(n), Mupd = zeros(n), res = zeros(n), Ax = zeros(n),
                           ycur = zeros(n), Mbcsr = zeros(nnz_total), scal = zeros(5))

function main(args)
    if length(args) < 4 || length(args) > 5
        @printf("Usage: %s <block dim m> <number of blocks> <nnz per row> <time steps> [newton iters]\n",
                PROGRAM_FILE)
        return 1
    end
    m = parse(IDXT, args[1])
    nblocks = parse(IDXT, args[2])
    nnz_per_row = parse(IDXT, args[3])
    steps = parse(Int, args[4])
    newton = length(args) == 5 ? parse(Int, args[5]) : 3
    if m <= 0 || nblocks <= 0 || nnz_per_row <= 0 || steps <= 0 || newton <= 0
        println("Error: all arguments must be positive")
        return 1
    end

    rowptr = zeros(IDXT, m + 1)
    colind = zeros(IDXT, Int(m) * nnz_per_row)
    blocknnz = init_pattern(m, nnz_per_row, rowptr, colind)
    n = Int(m) * nblocks
    nnz_total = Int(nblocks) * blocknnz

    Jvals = init_values(nnz_total, 11)
    inp = (m = m, nblocks = nblocks, nnz_per_row = nnz_per_row, blocknnz = blocknnz,
           rowptr = rowptr, colind = colind, Jvals = Jvals,
           ycur0 = init_data(n, 1, -2.0, 2.0), Vabstol = init_data(n, 2, 1e-9, 1e-7),
           cflag = init_data(n, 3, -2.0, 2.0), mm = init_data(n, 4, 0.0, 1.0),
           zn1 = init_data(n, 5, -1.0, 1.0), ycor = init_data(n, 6, -1.0, 1.0),
           fpred = init_data(n, 7, 0.5, 1.5), ypred = init_data(n, 8, -1.0, 1.0),
           Min = init_data(n, 9, 0.5, 1.5),
           reltol = 1e-2, Sabstol = 1e-3, rl1 = 0.5, ngamma = -0.1, h = 1e-3, r = 0.75,
           fract = 0.1, uround = 1e-13, gamma = 0.1, damp = 0.1)

    println("SUNDIALS implicit-integration miniapp")
    @printf("Batch: %d systems of size %d  (vector length n = %d)\n", nblocks, m, n)
    @printf("Block-CSR: %d nonzeros/block (%d per row), %d total nonzeros\n",
            blocknnz, blocknnz ÷ m, nnz_total)
    @printf("Time steps: %d, Newton iterations/step: %d\n\n", steps, newton)

    devo = alloc_out(n, nnz_total)
    ref = alloc_out(n, nnz_total)

    sundials_miniapp(2, newton, inp, devo)  # warm-up (results discarded)
    GC.gc()
    ns_total = sundials_miniapp(steps, newton, inp, devo)
    reference(steps, newton, inp, ref)

    @printf("Total step-loop time: %.4f ms  (%.4f ms/step)\n\n", ns_total * 1e-6,
            ns_total * 1e-6 / steps)

    tol = 1e-6
    pass = true
    arr = [("ewtSetSS", check(devo.ewt, ref.ewt)),
           ("ewtSetSV", check(devo.ewtsv, ref.ewtsv)),
           ("checkConstraints", check(devo.tempv, ref.tempv)),
           ("diagSetupFormY", check(devo.ftemp, ref.ftemp)),
           ("diagSetupBuildM", check(devo.Mdiag, ref.Mdiag)),
           ("diagSolveUpdateM", check(devo.Mupd, ref.Mupd)),
           ("nlsResid", check(devo.res, ref.res)),
           ("scaleAddI", check(devo.Mbcsr, ref.Mbcsr)),
           ("matvec", check(devo.Ax, ref.Ax)),
           ("state (ycur)", check(devo.ycur, ref.ycur)),
           ("dotProd", rel_err(devo.scal[1], ref.scal[1])),
           ("wL2NormSquare", rel_err(devo.scal[2], ref.scal[2])),
           ("maxNorm", rel_err(devo.scal[3], ref.scal[3])),
           ("L1Norm", rel_err(devo.scal[4], ref.scal[4])),
           ("findMin", rel_err(devo.scal[5], ref.scal[5]))]

    @printf("%-22s %14s %8s\n", "kernel", "rel err", "status")
    for (name, err) in arr
        p = err <= tol
        pass = pass && p
        @printf("%-22s %14.3e %8s\n", name, err, p ? "PASS" : "FAIL")
    end
    @printf("\n%s\n", pass ? "PASS" : "FAIL")
    return pass ? 0 : 1
end

exit(main(ARGS))
