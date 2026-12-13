# Port of HeCBench xlqc (src/xlqc-cuda) to Julia + JACC.jl: RHF/SCF of H2O
# with J and K matrices from Rys-quadrature ERIs on the device ("sp" or "dp").
# The Rys root tables in roots.jl are generated from the CUDA sources by gen_roots.py.
# Dense linear algebra (symmetric eigensolver, DIIS LU solve; Eigen in the
# original) uses the LinearAlgebra stdlib. Inputs are read from
# ../xlqc-cuda/example; the original's intermediate basis_<El>.dat and
# basis_all.dat files are built in memory instead of written there.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
@inline cpow(x, y) = x^y   # C pow/powf in the generated roots
include(joinpath(@__DIR__, "roots.jl"))

const EXAMPLE = joinpath(@__DIR__, "..", "xlqc-cuda", "example")
const BLOCKSIZE = Int32(8)
const SCREEN_THR = 1.0e-16
const MAX_DIIS_DIM = 6
const BOHR2ANGSTROM = 0.5291772086
const HARTREE2EV = 27.2113839
const ITMAX = 100
const EPS = 1.0e-9
const FPMIN = 1.0e-30
const SMALL = 1.0e-11

lgamma_c(x::Float64) = ccall((:lgamma, "libm.so.6"), Float64, (Float64,), x)

ij2intindex(i, j) = i < j ? ij2intindex(j, i) : i * (i + 1) ÷ 2 + j
fact(n) = n <= 1 ? 1 : n * fact(n - 1)
fact2(n) = n <= 1 ? 1 : n * fact2(n - 2)
binomial_c(a, b) = fact(a) ÷ (fact(b) * fact(a - b))

# ---------------------------------------------------------------- device ERI
@inline function dfact(n::Int32)
    r = Int32(1)
    for i in Int32(2):n
        r *= i
    end
    return r
end
@inline dbinomial(a::Int32, b::Int32) = dfact(a) ÷ (dfact(b) * dfact(a - b))
@inline dij2intindex(i::Int32, j::Int32) = i < j ? j * (j + Int32(1)) ÷ Int32(2) + i : i * (i + Int32(1)) ÷ Int32(2) + j
@inline gidx(a, b) = Int32(a) * Int32(7) + Int32(b) + Int32(1)   # G[a][b], MAXROOTS = 7

@inline function droots(norder::Int32, X::T) where {T}
    if norder <= Int32(3)
        return root123(norder, X)
    elseif norder == Int32(4)
        return root4(X)
    elseif norder == Int32(5)
        return root5(X)
    end
    z = ntuple(_ -> zero(T), Val(5))   # Root6 is not implemented in the original either
    return z, z
end

@inline function int1d(i::Int32, j::Int32, k::Int32, l::Int32, xi::T, xj::T, xk::T, xl::T,
                       alpha_ij_A::T, alpha_kl_B::T, sqrt_AB::T, A::T, B::T, Px::T, Qx::T,
                       inv_t1::T, B00::T, B1::T, B1p::T, Gp::Ptr{T}) where {T}
    n = i + j
    m = k + l
    xij = xi - xj
    xkl = xk - xl
    C = (Px - xi) * inv_t1 + (B * (Qx - xi) + A * (Px - xi)) * B00 * T(2)
    Cp = (Qx - xk) * inv_t1 + (B * (Qx - xk) + A * (Px - xk)) * B00 * T(2)
    G(a, b) = unsafe_load(Gp, gidx(a, b))
    setG(v, a, b) = unsafe_store!(Gp, T(v), gidx(a, b))
    g00 = T(3.14159265358979323846) * exp(-alpha_ij_A * xij * xij - alpha_kl_B * xkl * xkl) / sqrt_AB
    setG(g00, 0, 0)
    n > 0 && setG(C * G(0, 0), 1, 0)
    m > 0 && setG(Cp * G(0, 0), 0, 1)
    for a in Int32(2):n
        setG(B1 * (a - Int32(1)) * G(a - 2, 0) + C * G(a - 1, 0), a, 0)
    end
    for b in Int32(2):m
        setG(B1p * (b - Int32(1)) * G(0, b - 2) + Cp * G(0, b - 1), 0, b)
    end
    if m > 0 && n > 0
        for a in Int32(1):n
            # explicit fma where LLVM contracted the previous (tuple) version, keeping its sp results
            setG(fma(a * B00, G(a - 1, 0), Cp * G(a, 0)), a, 1)
            for b in Int32(2):m
                setG(fma(a * B00, G(a - 1, b - 1), B1p * (b - Int32(1)) * G(a, b - 2)) + Cp * G(a, b - 1), a, b)
            end
        end
    end
    ijkl = zero(T)
    for mm in Int32(0):l
        ijm0 = zero(T)
        for nn in Int32(0):j
            ijm0 += dbinomial(j, nn) * xij^T(j - nn) * G(nn + i, mm + k)
        end
        ijkl += dbinomial(l, mm) * xkl^T(l - mm) * ijm0
    end
    return ijkl
end

# cuda_rys_pbf(_dp): ERI over 4 primitives, arithmetic in T (Float32 for sp)
@inline function rys_pbf(::Type{T}, x, pi_, pj, pk, pl) where {T}
    @inbounds begin
        xa = T(x[pi_+1]); ya = T(x[pi_+2]); za = T(x[pi_+3])
        la = unsafe_trunc(Int32, x[pi_+4]); ma = unsafe_trunc(Int32, x[pi_+5]); na = unsafe_trunc(Int32, x[pi_+6])
        alphaa = T(x[pi_+7]); norma = T(x[pi_+8])
        xb = T(x[pj+1]); yb = T(x[pj+2]); zb = T(x[pj+3])
        lb = unsafe_trunc(Int32, x[pj+4]); mb = unsafe_trunc(Int32, x[pj+5]); nb = unsafe_trunc(Int32, x[pj+6])
        alphab = T(x[pj+7]); normb = T(x[pj+8])
        xc = T(x[pk+1]); yc = T(x[pk+2]); zc = T(x[pk+3])
        lc = unsafe_trunc(Int32, x[pk+4]); mc = unsafe_trunc(Int32, x[pk+5]); nc = unsafe_trunc(Int32, x[pk+6])
        alphac = T(x[pk+7]); normc = T(x[pk+8])
        xd = T(x[pl+1]); yd = T(x[pl+2]); zd = T(x[pl+3])
        ld = unsafe_trunc(Int32, x[pl+4]); md = unsafe_trunc(Int32, x[pl+5]); nd = unsafe_trunc(Int32, x[pl+6])
        alphad = T(x[pl+7]); normd = T(x[pl+8])
    end
    norder = (la + ma + na + lb + nb + mb + lc + mc + nc + ld + md + nd) ÷ Int32(2) + Int32(1)
    A = alphaa + alphab
    B = alphac + alphad
    xp = (alphaa * xa + alphab * xb) / A
    yp = (alphaa * ya + alphab * yb) / A
    zp = (alphaa * za + alphab * zb) / A
    xq = (alphac * xc + alphad * xd) / B
    yq = (alphac * yc + alphad * yd) / B
    zq = (alphac * zc + alphad * zd) / B
    rho = A * B / (A + B)
    X = rho * ((xp - xq) * (xp - xq) + (yp - yq) * (yp - yq) + (zp - zq) * (zp - zq))
    alpha_ab_A = alphaa * alphab / A
    alpha_cd_B = alphac * alphad / B
    sqrt_AB = sqrt(A * B)
    roots, weights = droots(norder, X)
    Gr = Ref{NTuple{49,T}}()   # per-thread G[7][7], stack (local memory) like the original's array
    s = zero(T)
    GC.@preserve Gr for q in Int32(1):norder
        Gp = Ptr{T}(pointer_from_objref(Gr))
        t = roots[q]
        inv_t1 = one(T) / (one(T) + t)
        B00 = T(0.5) * t / (A + B) * inv_t1
        B1 = T(0.5) / A * inv_t1 + B00
        B1p = T(0.5) / B * inv_t1 + B00
        Ix = int1d(la, lb, lc, ld, xa, xb, xc, xd, alpha_ab_A, alpha_cd_B, sqrt_AB, A, B, xp, xq, inv_t1, B00, B1, B1p, Gp)
        Iy = int1d(ma, mb, mc, md, ya, yb, yc, yd, alpha_ab_A, alpha_cd_B, sqrt_AB, A, B, yp, yq, inv_t1, B00, B1, B1p, Gp)
        Iz = int1d(na, nb, nc, nd, za, zb, zc, zd, alpha_ab_A, alpha_cd_B, sqrt_AB, A, B, zp, zq, inv_t1, B00, B1, B1p, Gp)
        s = s + Ix * Iy * Iz * weights[q]
    end
    return (T === Float32 ? 1.12837916709551255856f0 : 1.12837916709551255856) * sqrt(rho) * norma * normb * normc * normd * s
end

# 1-thread-1-primitive-integral J and K: one 8x8 block per primitive pair, partial
# sums in shared memory summed by thread 0 in the original's order
function k_mat_J(i, ::Type{T}, xlec, p2c, n_pbf::Int32, D, J_PI, Q) where {T}
    i0 = Int32(i) - Int32(1)
    tid = i0 % Int32(64)
    blk = i0 ÷ Int32(64)
    tx = tid % BLOCKSIZE
    ty = tid ÷ BLOCKSIZE
    bi = blk % n_pbf
    bj = blk ÷ n_pbf
    elem = shared_inline(SharedZeros{Float64,64}())
    bj > bi && return nothing
    @inbounds begin
        ij = dij2intindex(bi, bj)
        ab = dij2intindex(p2c[bi+1], p2c[bj+1])
        acc = 0.0
        k = tx
        while k < n_pbf
            c = p2c[k+1]
            l = ty
            while l <= k
                cd = dij2intindex(c, p2c[l+1])
                if !(abs(Q[ab+1] * Q[cd+1] * D[cd+1]) < SCREEN_THR)
                    this_eri = Float64(rys_pbf(T, xlec, bi * Int32(8), bj * Int32(8), k * Int32(8), l * Int32(8)))
                    acc += this_eri * D[cd+1] * (k == l ? 1.0 : 2.0)
                end
                l += BLOCKSIZE
            end
            k += BLOCKSIZE
        end
        elem[tx*BLOCKSIZE+ty+1] = acc
        JACC.sync_workgroup()
        if tid == Int32(0)
            s = 0.0
            for q in 1:64
                s += elem[q]
            end
            J_PI[ij+1] = s
        end
    end
    return nothing
end

function k_mat_K(i, ::Type{T}, xlec, p2c, n_pbf::Int32, D, K_PI, Q) where {T}
    i0 = Int32(i) - Int32(1)
    tid = i0 % Int32(64)
    blk = i0 ÷ Int32(64)
    tx = tid % BLOCKSIZE
    ty = tid ÷ BLOCKSIZE
    bi = blk % n_pbf
    bk = blk ÷ n_pbf
    elem = shared_inline(SharedZeros{Float64,64}())
    bk > bi && return nothing
    @inbounds begin
        ik = dij2intindex(bi, bk)
        a = p2c[bi+1]
        c = p2c[bk+1]
        acc = 0.0
        j = tx
        while j < n_pbf
            b = p2c[j+1]
            ab = dij2intindex(a, b)
            l = ty
            while l < n_pbf
                d = p2c[l+1]
                cd = dij2intindex(c, d)
                bd = dij2intindex(b, d)
                if !(abs(Q[ab+1] * Q[cd+1] * D[bd+1]) < SCREEN_THR)
                    this_eri = Float64(rys_pbf(T, xlec, bi * Int32(8), j * Int32(8), bk * Int32(8), l * Int32(8)))
                    acc += this_eri * D[bd+1]
                end
                l += BLOCKSIZE
            end
            j += BLOCKSIZE
        end
        elem[tx*BLOCKSIZE+ty+1] = acc
        JACC.sync_workgroup()
        if tid == Int32(0)
            s = 0.0
            for q in 1:64
                s += elem[q]
            end
            K_PI[ik+1] = s
        end
    end
    return nothing
end

launch_JK(f, T, xlec, p2c, n_pbf, D, out, Q) = JACC.parallel_for(range = n_pbf * n_pbf * 64, f = f,
    args = (T, xlec, p2c, Int32(n_pbf), D, out, Q), threads = 64, sync = false, shmem_size = 64 * 8)

# closures with T as a compile-time constant (a captured DataType made every launch dispatch dynamically)
make_runs(::Type{T}, xlec, p2c, n_pbf, D, J_PI, K_PI, Q) where {T} =
    (() -> launch_JK(k_mat_J, T, xlec, p2c, n_pbf, D, J_PI, Q), () -> launch_JK(k_mat_K, T, xlec, p2c, n_pbf, D, K_PI, Q))

# ---------------------------------------------------------------- host integrals (int_lib)
norm_factor(alpha1, l1, m1, n1) = sqrt((2.0^(1.5 + 2 * (l1 + m1 + n1)) * alpha1^(1.5 + (l1 + m1 + n1))) /
    (pi^1.5 * (fact2(2 * l1 - 1) * fact2(2 * m1 - 1) * fact2(2 * n1 - 1))))
dist2(x1, y1, z1, x2, y2, z2) = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2)
product_center_1D(aa, xa, ab, xb) = (aa * xa + ab * xb) / (aa + ab)

function binomial_prefactor(s, ia, ib, xpa, xpb)
    acc = 0.0
    for t in 0:s
        if s - ia <= t && t <= ib
            acc += binomial_c(ia, s - t) * binomial_c(ib, t) * xpa^Float64(ia - s + t) * xpb^Float64(ib - t)
        end
    end
    return acc
end

function overlap_1D(l1, l2, PAx, PBx, gamma)
    acc = 0.0
    i = 0
    while i < 1 + floor(0.5 * (l1 + l2))
        acc += binomial_prefactor(2i, l1, l2, PAx, PBx) * fact2(2i - 1) / (2 * gamma)^Float64(i)
        i += 1
    end
    return acc
end

function overlap(alpha1, l1, m1, n1, xa, ya, za, alpha2, l2, m2, n2, xb, yb, zb)
    rab2 = dist2(xa, ya, za, xb, yb, zb)
    gamma = alpha1 + alpha2
    xp = product_center_1D(alpha1, xa, alpha2, xb)
    yp = product_center_1D(alpha1, ya, alpha2, yb)
    zp = product_center_1D(alpha1, za, alpha2, zb)
    pre = (pi / gamma)^1.5 * exp(-alpha1 * alpha2 * rab2 / gamma)
    wx = overlap_1D(l1, l2, xp - xa, xp - xb, gamma)
    wy = overlap_1D(m1, m2, yp - ya, yp - yb, gamma)
    wz = overlap_1D(n1, n2, zp - za, zp - zb, gamma)
    return pre * wx * wy * wz
end

function kinetic(alpha1, l1, m1, n1, xa, ya, za, alpha2, l2, m2, n2, xb, yb, zb)
    ov(l, m, n) = overlap(alpha1, l1, m1, n1, xa, ya, za, alpha2, l, m, n, xb, yb, zb)
    term0 = alpha2 * (2 * (l2 + m2 + n2) + 3) * ov(l2, m2, n2)
    term1 = -2 * alpha2^2.0 * (ov(l2 + 2, m2, n2) + ov(l2, m2 + 2, n2) + ov(l2, m2, n2 + 2))
    term2 = -0.5 * (l2 * (l2 - 1) * ov(l2 - 2, m2, n2) + m2 * (m2 - 1) * ov(l2, m2 - 2, n2) +
                    n2 * (n2 - 1) * ov(l2, m2, n2 - 2))
    return term0 + term1 + term2
end

function gser(a, x)
    gln = lgamma_c(a)
    @assert x >= 0.0
    x <= 0.0 && return 0.0, gln
    ap = a
    del = sm = 1.0 / a
    for _ in 1:ITMAX
        ap += 1
        del *= x / ap
        sm += del
        abs(del) < abs(sm) * EPS && return sm * exp(-x + a * log(x) - gln), gln
    end
    print("a too large, ITMAX too small in routine gser")
    return 0.0, gln   # shortcut: the original returns an unset value here; never reached for these inputs
end

function gcf(a, x)
    gln = lgamma_c(a)
    b = x + 1.0 - a
    c = 1.0 / FPMIN
    d = 1.0 / b
    h = d
    i = 1
    while i <= ITMAX
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        abs(d) < FPMIN && (d = FPMIN)
        c = b + an / c
        abs(c) < FPMIN && (c = FPMIN)
        d = 1.0 / d
        del = d * c
        h *= del
        abs(del - 1.0) < EPS && break
        i += 1
    end
    @assert i <= ITMAX
    return exp(-x + a * log(x) - gln) * h, gln
end

function gamm_inc(a, x)
    @assert x >= 0.0
    @assert a > 0.0
    if x < a + 1.0
        gamser, gln = gser(a, x)
        return exp(gln) * gamser
    else
        gammcf, gln = gcf(a, x)
        return exp(gln) * (1.0 - gammcf)
    end
end

function Fgamma(m, x)
    abs(x) < SMALL && (x = SMALL)
    return 0.5 * x^(-m - 0.5) * gamm_inc(m + 0.5, x)
end

A_term(i, r, u, l1, l2, PAx, PBx, CPx, gamma) = (-1.0)^Float64(i) * binomial_prefactor(i, l1, l2, PAx, PBx) *
    (-1.0)^Float64(u) * fact(i) * CPx^Float64(i - 2r - 2u) * (0.25 / gamma)^Float64(r + u) / fact(r) / fact(u) / fact(i - 2r - 2u)

function A_array(l1, l2, PA, PB, CP, g)
    Imax = l1 + l2 + 1
    A = zeros(Imax)
    for i in 0:Imax-1
        r = 0
        while r < floor(i / 2) + 1     # floor of an int division, as in C
            u = 0
            while u < floor((i - 2r) / 2.0) + 1
                I = i - 2r - u
                A[I+1] += A_term(i, r, u, l1, l2, PA, PB, CP, g)
                u += 1
            end
            r += 1
        end
    end
    return A
end

function nuclear_attraction(x1, y1, z1, norm1, l1, m1, n1, alpha1, x2, y2, z2, norm2, l2, m2, n2, alpha2, x3, y3, z3)
    gamma = alpha1 + alpha2
    xp = product_center_1D(alpha1, x1, alpha2, x2)
    yp = product_center_1D(alpha1, y1, alpha2, y2)
    zp = product_center_1D(alpha1, z1, alpha2, z2)
    rab2 = dist2(x1, y1, z1, x2, y2, z2)
    rcp2 = dist2(x3, y3, z3, xp, yp, zp)
    Ax = A_array(l1, l2, xp - x1, xp - x2, xp - x3, gamma)
    Ay = A_array(m1, m2, yp - y1, yp - y2, yp - y3, gamma)
    Az = A_array(n1, n2, zp - z1, zp - z2, zp - z3, gamma)
    s = 0.0
    for I in 0:l1+l2, J in 0:m1+m2, K in 0:n1+n2
        s += Ax[I+1] * Ay[J+1] * Az[K+1] * Fgamma(Float64(I + J + K), rcp2 * gamma)
    end
    return -norm1 * norm2 * 2 * pi / gamma * exp(-alpha1 * alpha2 * rab2 / gamma) * s
end

# host Int1d / rys_coulomb_repulsion (int_lib/crys.cc), used for the Schwarz matrix Q
function int1d_host(t, i, j, k, l, xi, xj, xk, xl, alphai, alphaj, alphak, alphal, G)
    n = i + j
    m = k + l
    A = alphai + alphaj
    B = alphak + alphal
    Px = (alphai * xi + alphaj * xj) / A
    Qx = (alphak * xk + alphal * xl) / B
    xij = xi - xj
    xkl = xk - xl
    inv_t1 = 1.0 / (1 + t)
    fff = t / (A + B) * inv_t1
    B00 = 0.5 * fff
    B1 = 0.5 / A * inv_t1 + B00
    B1p = 0.5 / B * inv_t1 + B00
    C = (Px - xi) * inv_t1 + (B * (Qx - xi) + A * (Px - xi)) * fff
    Cp = (Qx - xk) * inv_t1 + (B * (Qx - xk) + A * (Px - xk)) * fff
    G[1, 1] = pi * exp(-alphai * alphaj * xij * xij / A - alphak * alphal * xkl * xkl / B) / sqrt(A * B)
    n > 0 && (G[2, 1] = C * G[1, 1])
    m > 0 && (G[1, 2] = Cp * G[1, 1])
    for a in 2:n
        G[a+1, 1] = B1 * (a - 1) * G[a-1, 1] + C * G[a, 1]
    end
    for b in 2:m
        G[1, b+1] = B1p * (b - 1) * G[1, b-1] + Cp * G[1, b]
    end
    if m > 0 && n > 0
        for a in 1:n
            G[a+1, 2] = a * B00 * G[a, 1] + Cp * G[a+1, 1]
            for b in 2:m
                G[a+1, b+1] = B1p * (b - 1) * G[a+1, b-1] + a * B00 * G[a, b] + Cp * G[a+1, b]
            end
        end
    end
    ijkl = 0.0
    for mm in 0:l
        ijm0 = 0.0
        for nn in 0:j
            ijm0 += binomial_c(j, nn) * xij^Float64(j - nn) * G[nn+i+1, mm+k+1]
        end
        ijkl += binomial_c(l, mm) * xkl^Float64(l - mm) * ijm0
    end
    return ijkl
end

function rys_coulomb_repulsion(xa, ya, za, norma, la, ma, na, alphaa, xb, yb, zb, normb, lb, mb, nb, alphab,
                               xc, yc, zc, normc, lc, mc, nc, alphac, xd, yd, zd, normd, ld, md, nd, alphad)
    norder = (la + ma + na + lb + nb + mb + lc + mc + nc + ld + md + nd) ÷ 2 + 1
    A = alphaa + alphab
    B = alphac + alphad
    rho = A * B / (A + B)
    xp = product_center_1D(alphaa, xa, alphab, xb)
    yp = product_center_1D(alphaa, ya, alphab, yb)
    zp = product_center_1D(alphaa, za, alphab, zb)
    xq = product_center_1D(alphac, xc, alphad, xd)
    yq = product_center_1D(alphac, yc, alphad, yd)
    zq = product_center_1D(alphac, zc, alphad, zd)
    X = dist2(xp, yp, zp, xq, yq, zq) * rho
    norder > 5 && (println(stderr, "Root6 not implemented yet"); exit(1))
    roots, weights = droots(Int32(norder), X)   # host crys.cc roots are the same code
    G = zeros(la + lb + ma + mb + na + nb + 1, 7)
    s = 0.0
    for q in 1:norder
        t = roots[q]
        Ix = int1d_host(t, la, lb, lc, ld, xa, xb, xc, xd, alphaa, alphab, alphac, alphad, G)
        Iy = int1d_host(t, ma, mb, mc, md, ya, yb, yc, yd, alphaa, alphab, alphac, alphad, G)
        Iz = int1d_host(t, na, nb, nc, nd, za, zb, zc, zd, alphaa, alphab, alphac, alphad, G)
        s = s + Ix * Iy * Iz * weights[q]
    end
    return 2 * sqrt(rho / pi) * norma * normb * normc * normd * s
end

# ---------------------------------------------------------------- basis
struct Basis
    expon::Vector{Vector{Float64}}
    coef::Vector{Vector{Float64}}
    norm::Vector{Vector{Float64}}
    lx::Vector{Vector{Int}}
    ly::Vector{Vector{Int}}
    lz::Vector{Vector{Int}}
    xbas::Vector{Float64}
    ybas::Vector{Float64}
    zbas::Vector{Float64}
end
nbasis(b::Basis) = length(b.xbas)
nprims(b::Basis, a) = length(b.expon[a])

const PERIODIC = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb",
    "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra"]
function get_nuc_chg(el)
    z = findfirst(==(el), PERIODIC)
    z === nothing && (@printf(stderr, "Error in get_nuc_chg: cannot find element %s!\n", el); exit(1))
    return z
end

function read_geom()
    lines = readlines(joinpath(EXAMPLE, "geom.xyz"))
    natoms = parse(Int, split(lines[1])[1])
    names = String[]; pos = Vector{Vector{Float64}}(); chg = Int[]
    for k in 1:natoms
        t = split(lines[2+k])
        push!(names, t[1])
        push!(pos, [parse(Float64, t[d+1]) / BOHR2ANGSTROM for d in 1:3])
        push!(chg, get_nuc_chg(t[1]))
    end
    return names, pos, chg
end

# parse_basis + read_basis; blocks per element kept in memory
function read_basis(names, pos, chg, use_5d)
    elems = Dict{Int,Vector{Tuple{String,Vector{NTuple{3,Float64}}}}}()
    lines = readlines(joinpath(EXAMPLE, "basis.dat"))
    k = 1
    while k <= length(lines)
        t = split(lines[k]); k += 1
        isempty(t) && break
        el = String(t[1])
        int_num = parse(Int, t[2])
        int_num != 0 && (@printf(stderr, "Error: int_num=%d is not zero!\n", int_num); exit(1))
        z = get_nuc_chg(el)
        blocks = Tuple{String,Vector{NTuple{3,Float64}}}[]
        nb = 0
        while k <= length(lines)
            t = split(lines[k]); k += 1
            t[1] == "****" && break
            cart, np, dbl = String(t[1]), parse(Int, t[2]), parse(Float64, t[3])
            dbl != 1.00 && (@printf(stderr, "Error: dbl_num=%.2f is not 1.00!\n", dbl); exit(1))
            nb += cart == "S" ? 1 : cart == "SP" ? 4 : cart == "P" ? 3 : cart == "D" ? (use_5d ? 5 : 6) :
                  (@printf(stderr, "Error: Cartesian type %s not supported!\n", cart); exit(1))
            prims = NTuple{3,Float64}[]
            for _ in 1:np
                v = parse.(Float64, split(lines[k])); k += 1
                push!(prims, (v[1], v[2], length(v) > 2 ? v[3] : 0.0))
            end
            push!(blocks, (cart, prims))
        end
        @printf("Element %s   Nbasis %d\n", el, nb)
        elems[z] = blocks
    end
    s_lmn = [(0, 0, 0)]
    sp_lmn = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    p_lmn = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    d_lmn = [(1, 1, 0), (0, 1, 1), (0, 0, 2), (1, 0, 1), (2, 0, 0)]
    d_lmn_cart = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
    b = Basis([], [], [], [], [], [], [], [], [])
    for (iatom, z) in enumerate(chg)
        haskey(elems, z) || (@printf(stderr, "Error: no basis function for atom %d (%s)!\n", iatom, names[iatom]); exit(1))
        for (cart, prims) in elems[z]
            lmn = cart == "S" ? s_lmn : cart == "SP" ? sp_lmn : cart == "P" ? p_lmn : use_5d ? d_lmn : d_lmn_cart
            for (ii, (l, m, n)) in enumerate(lmn)
                ex = Float64[]; cf = Float64[]; lx = Int[]; ly = Int[]; lz = Int[]
                push5(e, c, a, bb, cc) = (push!(ex, e); push!(cf, c); push!(lx, a); push!(ly, bb); push!(lz, cc))
                np = length(prims)
                if use_5d && length(lmn) == 5 && ii == 3        # D 0 = -0.5*XX-0.5*YY+ZZ
                    for (e, c1, _) in prims; push5(e, -0.5 * c1, 2, 0, 0); end
                    for (e, c1, _) in prims; push5(e, -0.5 * c1, 0, 2, 0); end
                    for (e, c1, _) in prims; push5(e, c1, 0, 0, 2); end
                elseif use_5d && length(lmn) == 5 && ii == 5    # D+2 = sqrt(3)/2*(XX-YY)
                    prefac = sqrt(3.0) / 2.0
                    for (e, c1, _) in prims; push5(e, prefac * c1, 2, 0, 0); end
                    for (e, c1, _) in prims; push5(e, -prefac * c1, 0, 2, 0); end
                else
                    for (e, c1, c2) in prims
                        push5(e, (cart == "SP" && ii > 1) ? c2 : c1, l, m, n)
                    end
                end
                push!(b.expon, ex); push!(b.coef, cf); push!(b.lx, lx); push!(b.ly, ly); push!(b.lz, lz)
                push!(b.norm, [norm_factor(ex[q], lx[q], ly[q], lz[q]) for q in eachindex(ex)])
                push!(b.xbas, pos[iatom][1]); push!(b.ybas, pos[iatom][2]); push!(b.zbas, pos[iatom][3])
            end
        end
    end
    return b
end

function contr(f, b::Basis, a, c)
    val = 0.0
    for i in 1:nprims(b, a), j in 1:nprims(b, c)
        val += b.coef[a][i] * b.coef[c][j] * b.norm[a][i] * b.norm[c][j] *
               f(b.expon[a][i], b.lx[a][i], b.ly[a][i], b.lz[a][i], b.xbas[a], b.ybas[a], b.zbas[a],
                 b.expon[c][j], b.lx[c][j], b.ly[c][j], b.lz[c][j], b.xbas[c], b.ybas[c], b.zbas[c])
    end
    return val
end

function calc_int_nuc_attr(b::Basis, a, c, pos, chg)
    val = 0.0
    for i in 1:nprims(b, a), j in 1:nprims(b, c), n in eachindex(chg)
        val += b.coef[a][i] * b.coef[c][j] * chg[n] *
               nuclear_attraction(b.xbas[a], b.ybas[a], b.zbas[a], b.norm[a][i], b.lx[a][i], b.ly[a][i], b.lz[a][i], b.expon[a][i],
                                  b.xbas[c], b.ybas[c], b.zbas[c], b.norm[c][j], b.lx[c][j], b.ly[c][j], b.lz[c][j], b.expon[c][j],
                                  pos[n][1], pos[n][2], pos[n][3])
    end
    return val
end

function calc_int_eri_rys(bs::Basis, a, b, c, d)
    val = 0.0
    for i in 1:nprims(bs, a), j in 1:nprims(bs, b), k in 1:nprims(bs, c), l in 1:nprims(bs, d)
        val += bs.coef[a][i] * bs.coef[b][j] * bs.coef[c][k] * bs.coef[d][l] *
               rys_coulomb_repulsion(
                   bs.xbas[a], bs.ybas[a], bs.zbas[a], bs.norm[a][i], bs.lx[a][i], bs.ly[a][i], bs.lz[a][i], bs.expon[a][i],
                   bs.xbas[b], bs.ybas[b], bs.zbas[b], bs.norm[b][j], bs.lx[b][j], bs.ly[b][j], bs.lz[b][j], bs.expon[b][j],
                   bs.xbas[c], bs.ybas[c], bs.zbas[c], bs.norm[c][k], bs.lx[c][k], bs.ly[c][k], bs.lz[c][k], bs.expon[c][k],
                   bs.xbas[d], bs.ybas[d], bs.zbas[d], bs.norm[d][l], bs.lx[d][l], bs.ly[d][l], bs.lz[d][l], bs.expon[d][l])
    end
    return val
end

# ---------------------------------------------------------------- SCF helpers (scf.cc)
function my_eigen_symmv(A)
    e = eigen(Symmetric(A))
    return e.values, e.vectors
end

function diag_overlap(S)
    eig_S, LS = my_eigen_symmv(S)
    return (LS * Diagonal(1.0 ./ sqrt.(eig_S))) * LS'
end

function Fock_to_Coef(Fock, S_invsqrt)
    Fock_p = (S_invsqrt * Fock) * S_invsqrt
    emo, Coef_p = my_eigen_symmv(Fock_p)
    return S_invsqrt * Coef_p, emo
end

function Coef_to_Dens!(D, n_occ, Coef)
    nb = size(D, 1)
    for row in 1:nb, col in 1:nb
        val = 0.0
        for m in 1:n_occ
            val += Coef[row, m] * Coef[col, m]
        end
        D[row, col] = 2.0 * val
    end
end

function get_elec_ene(D, H_core, Fock)
    e = 0.0
    nb = size(D, 1)
    for row in 1:nb, col in 1:nb
        e += 0.5 * D[row, col] * (H_core[row, col] + Fock[row, col])
    end
    return e
end

mutable struct DIIS
    dim::Int
    index::Int
    err::Vector{Matrix{Float64}}
    fock::Vector{Matrix{Float64}}
end

function update_Fock_DIIS!(dd::DIIS, Fock, D_prev, S)
    nb = size(Fock, 1)
    dd.dim < MAX_DIIS_DIM && (dd.dim = dd.index + 1)
    FDS = (Fock * D_prev) * S
    SDF = (S * D_prev) * Fock
    delta = 0.0
    for row in 1:nb, col in 1:nb
        err = FDS[row, col] - SDF[row, col]
        dd.err[dd.index+1][row, col] = err
        dd.fock[dd.index+1][row, col] = Fock[row, col]
        delta += err * err
    end
    delta = sqrt(delta)
    if dd.dim > 1
        n = dd.dim
        B = zeros(n + 1, n + 1)
        bb = zeros(n + 1)
        for row in 1:n, col in 1:n
            acc = 0.0
            for r in 1:nb, c in 1:nb
                acc += dd.err[row][r, c] * dd.err[col][r, c]
            end
            B[row, col] = acc
        end
        for i in 1:n
            B[n+1, i] = -1.0; B[i, n+1] = -1.0; bb[i] = 0.0
        end
        B[n+1, n+1] = 0.0
        bb[n+1] = -1.0
        cc = lu(B) \ bb
        fill!(Fock, 0.0)
        for i in 1:n, row in 1:nb, col in 1:nb
            Fock[row, col] += cc[i] * dd.fock[i][row, col]
        end
    end
    dd.index += 1
    dd.index == MAX_DIIS_DIM && (dd.index = 0)
    return delta
end

# ---------------------------------------------------------------- main
usec(ns) = Float64(Float32(ns) * 1.0f-3)   # time * 1e-3f in the original

function main(args)
    use_5d = true
    use_dp = true
    for a in args
        a == "sp" && (use_dp = false)
        a == "dp" && (use_dp = true)
        a == "6d" && (use_5d = false)
        a == "5d" && (use_5d = true)
    end
    T = use_dp ? Float64 : Float32
    time_txt = ""
    time_total = 0.0
    time_mat_J = 0.0
    time_mat_K = 0.0
    start = time_ns()

    names, pos, chg = read_geom()
    @printf("Natoms = %d\n", length(names))
    println("Coordinates in atomic unit:")
    for i in eachindex(names)
        @printf("%s (%.1f)  %.10f  %.10f  %.10f\n", names[i], Float64(chg[i]), pos[i][1], pos[i][2], pos[i][3])
    end
    ene_nucl = 0.0
    for a in eachindex(chg), b in a+1:length(chg)
        dx = pos[a][1] - pos[b][1]; dy = pos[a][2] - pos[b][2]; dz = pos[a][3] - pos[b][3]
        ene_nucl += Float64(chg[a]) * Float64(chg[b]) / sqrt(dx * dx + dy * dy + dz * dz)
    end
    @printf("Nuclear repulsion = %-20.10f\n", ene_nucl)
    bs = read_basis(names, pos, chg, use_5d)
    nb = nbasis(bs)
    @printf("System Nbasis = %d\n", nb)
    t = usec(time_ns() - start)
    time_txt *= "Time_Basis    = " * @sprintf("%f", t) * " usec\n"
    time_total += t

    start = time_ns()
    S = zeros(nb, nb); Tm = zeros(nb, nb); V = zeros(nb, nb)
    for a in 1:nb, b in 1:a
        s = contr(overlap, bs, a, b)
        tk = contr(kinetic, bs, a, b)
        v = calc_int_nuc_attr(bs, a, b, pos, chg)
        S[a, b] = s; Tm[a, b] = tk; V[a, b] = v
        if a != b
            S[b, a] = s; Tm[b, a] = tk; V[b, a] = v
        end
    end
    t = usec(time_ns() - start)
    time_txt *= "Time_1e_Ints  = " * @sprintf("%f", t) * " usec\n"
    time_total += t

    start = time_ns()
    n_pbf = sum(nprims(bs, a) for a in 1:nb)
    n_pbf_combi = n_pbf * (n_pbf + 1) ÷ 2
    h_pbf_xlec = Float64[]
    h_pbf_to_cbf = Int32[]
    for a in 1:nb, i in 1:nprims(bs, a)
        push!(h_pbf_to_cbf, a - 1)
        append!(h_pbf_xlec, (bs.xbas[a], bs.ybas[a], bs.zbas[a], Float64(bs.lx[a][i]), Float64(bs.ly[a][i]),
                             Float64(bs.lz[a][i]), bs.expon[a][i], bs.coef[a][i] * bs.norm[a][i]))
    end
    @assert length(h_pbf_xlec) == n_pbf * 8
    n_combi = nb * (nb + 1) ÷ 2
    h_mat_D = zeros(n_combi); h_mat_J = zeros(n_combi); h_mat_K = zeros(n_combi); h_mat_Q = zeros(n_combi)
    h_mat_J_PI = zeros(n_pbf_combi); h_mat_K_PI = zeros(n_pbf_combi)
    mem = 8 * n_pbf * 8 + 4 * n_pbf + 8 * n_pbf_combi * 2 + 8 * n_combi * 2
    print("Mem_on_Device = ")
    mem > 1000000000 ? @printf("%d GB\n", mem ÷ 1000000000) : mem > 1000000 ? @printf("%d MB\n", mem ÷ 1000000) :
        mem > 1000 ? @printf("%d KB\n", mem ÷ 1000) : @printf("%d B\n", mem)
    t = usec(time_ns() - start)
    time_txt *= "Time_2e_Prep  = " * @sprintf("%f", t) * " usec\n"
    time_total += t

    start = time_ns()
    n_elec = sum(chg)
    n_elec % 2 != 0 && @printf(stderr, "Error: Number of electrons (%d) is not even!\n", n_elec)
    n_occ = n_elec ÷ 2
    H_core = Tm + V
    S_invsqrt = diag_overlap(S)
    D = zeros(nb, nb); D_prev = zeros(nb, nb)
    ene_prev = 0.0
    Fock = zeros(nb, nb)
    for mu in 1:nb, nu in 1:nb
        Fock[mu, nu] = S[mu, nu] * (H_core[mu, mu] + H_core[nu, nu]) / 2.0
    end
    Coef, emo = Fock_to_Coef(Fock, S_invsqrt)
    Coef_to_Dens!(D_prev, n_occ, Coef)
    D_diff = copy(D_prev)
    Fock_prev = copy(Fock)
    dd = DIIS(0, 0, [zeros(nb, nb) for _ in 1:MAX_DIIS_DIM], [zeros(nb, nb) for _ in 1:MAX_DIIS_DIM])
    delta_DIIS = 0.0
    for a in 1:nb, b in 1:a
        h_mat_Q[ij2intindex(a - 1, b - 1)+1] = calc_int_eri_rys(bs, a, b, a, b)
    end
    dev_pbf_xlec = JACC.array(h_pbf_xlec)
    dev_pbf_to_cbf = JACC.array(h_pbf_to_cbf)
    dev_mat_J_PI = JACC.array(Float64, n_pbf_combi)
    dev_mat_K_PI = JACC.array(Float64, n_pbf_combi)
    dev_mat_D = JACC.array(Float64, n_combi)
    dev_mat_Q = JACC.array(h_mat_Q)
    @printf("%5s %20s %20s %20s %20s\n", "Iter", "E_total", "delta_E", "rms_D", "delta_DIIS")
    t = usec(time_ns() - start)
    time_txt *= "Time_SCF_Init = " * @sprintf("%f", t) * " usec\n"
    time_total += t

    # JIT warm-up of both kernels (they overwrite every J_PI/K_PI element each iteration)
    runJ, runK = make_runs(T, dev_pbf_xlec, dev_pbf_to_cbf, n_pbf, dev_mat_D, dev_mat_J_PI, dev_mat_K_PI, dev_mat_Q)
    copyto!(dev_mat_D, h_mat_D)
    elapsed_ns(runJ)
    elapsed_ns(runK)

    start = time_ns()
    iter = 0
    ene_total = 0.0
    J = zeros(nb, nb); K = zeros(nb, nb)
    while true
        use_incr_fock = iter != 0
        use_diis = nb > 5 && iter != 0
        for a in 1:nb, b in 1:a
            h_mat_D[ij2intindex(a - 1, b - 1)+1] = use_incr_fock ? D_diff[a, b] : D_prev[a, b]
        end
        copyto!(dev_mat_D, h_mat_D)
        time_mat_J += usec(elapsed_ns(runJ))
        copyto!(h_mat_J_PI, dev_mat_J_PI)
        time_mat_K += usec(elapsed_ns(runK))
        copyto!(h_mat_K_PI, dev_mat_K_PI)
        fill!(h_mat_J, 0.0); fill!(h_mat_K, 0.0)
        for i in 0:n_pbf-1
            a = h_pbf_to_cbf[i+1]
            for j in 0:n_pbf-1
                b = h_pbf_to_cbf[j+1]
                a < b && continue
                ab = ij2intindex(a, b) + 1
                ij = ij2intindex(i, j) + 1
                h_mat_J[ab] += h_mat_J_PI[ij]
                h_mat_K[ab] += h_mat_K_PI[ij]
            end
        end
        for a in 1:nb, b in 1:nb
            J[a, b] = h_mat_J[ij2intindex(a - 1, b - 1)+1]
            K[a, b] = h_mat_K[ij2intindex(a - 1, b - 1)+1]
        end
        Fock = (use_incr_fock ? Fock_prev : H_core) + J - 0.5 * K
        Fock_prev = copy(Fock)
        if use_diis
            delta_DIIS = update_Fock_DIIS!(dd, Fock, D_prev, S)
        end
        Coef, emo = Fock_to_Coef(Fock, S_invsqrt)
        Coef_to_Dens!(D, n_occ, Coef)
        ene_elec = get_elec_ene(D, H_core, Fock)
        ene_total = ene_nucl + ene_elec
        delta_E = ene_total - ene_prev
        rms_D = 0.0
        dd_max = 0.0
        for mu in 1:nb, nu in 1:nb
            d = D[mu, nu] - D_prev[mu, nu]
            D_diff[mu, nu] = d
            rms_D += d * d
            abs(d) > dd_max && (dd_max = abs(d))
        end
        rms_D = sqrt(rms_D) / nb
        @printf("%5d %20.10f", iter, ene_total)
        iter > 0 && @printf(" %20.10f %20.10f", delta_E, rms_D)
        (use_diis && iter > 1) && @printf(" %20.10f", delta_DIIS)
        println()
        (abs(delta_E / ene_total) < 1.0e-9 && rms_D < 1.0e-7 && dd_max < 1.0e-6) && break
        ene_prev = ene_total
        D_prev .= D
        iter += 1
    end
    t = usec(time_ns() - start)
    time_txt *= "Time_SCF_Conv = " * @sprintf("%f", t) * " usec\n"
    time_total += t

    @printf("SCF converged! E_total = %20.10f\n", ene_total)
    ref_energy = use_dp ? -74.9629229672 : -74.9629154055
    tol = use_dp ? 1.0e-6 : 1.0e-4
    err = abs(ene_total - ref_energy)
    status = 0
    if err < tol
        @printf("PASS: E_total error %.2e within tolerance %.0e\n", err, tol)
        @printf("%5s %10s %15s %12s\n", "MO", "State", "E(Eh)", "E(eV)")
        for ib in 1:nb
            @printf("%5d %10s %15.5f %12.2f\n", ib, ib <= n_occ ? "occ." : "virt.", emo[ib], emo[ib] * HARTREE2EV)
        end
    else
        @printf(stderr, "FAIL: E_total = %.10f, expected %.10f (error %.2e > tol %.0e)\n", ene_total, ref_energy, err, tol)
        status = 1
    end
    start = time_ns()
    t = usec(time_ns() - start)
    time_txt *= "Time_Finalize = " * @sprintf("%f", t) * " usec\n"
    time_total += t
    print(time_txt)
    println("Total time: ", @sprintf("%g", time_total), " usec")
    println("Total kernel Mat_J time: ", @sprintf("%g", time_mat_J), " usec")
    println("Total kernel Mat_K time: ", @sprintf("%g", time_mat_K), " usec")
    exit(status)
end

main(ARGS)
