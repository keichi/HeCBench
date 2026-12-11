# wenofv: portUrb 9th-order WENO finite-volume tendency (acoustic + advective
# upwinding, flux divergence) with immersed boundaries; 7 kernels per step.
# Ported from wenofv-cuda. Usage: julia --project=../jacc-common main.jl <nx> <ny> <nz> <repeat>
# The CUDA build uses -fmad=false (see nc() below); the CPU reference runs the
# same Julia functions as the kernels (as the original shares kernels.h).
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @ntuple
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ORD = 9
const HS = Int32(5)
const NUM_STATE = Int32(5)
const idR = Int32(0); const idU = Int32(1); const idV = Int32(2)
const idW = Int32(3); const idT = Int32(4); const idP = Int32(5)
const NV = 6
const IMM_TH = 0.5f0

struct Grid
    nx::Int32; ny::Int32; nz::Int32
    px::Int32; py::Int32; pz::Int32
    cs::Float32; grav::Float32
    r_dx::Float32; r_dy::Float32; r_dz::Float32
    z::UInt32   # always 0: run-time operand of nc()
end

# The CUDA build uses -fmad=false, but CUDA.jl compiles with -nvptx-fma-level=1
# and contracts a * b + c into FMA like nvcc's default. nc() passes a product
# through an integer OR with a run-time zero, so no back end can fuse it.
@inline nc(x::Float32, z::UInt32) = reinterpret(Float32, reinterpret(UInt32, x) | z)

# 0-based index helpers as in kernels.h (+1 at the array access)
@inline fidx(v, k, j, i, g) = (((v * g.pz + k) * g.py + j) * g.px + i)
@inline pidx(k, j, i, g) = ((k * g.py + j) * g.px + i)
@inline x3(k, j, i, Y, X) = ((k * Y + j) * X + i)
@inline x4(v, k, j, i, Z, Y, X) = (((v * Z + k) * Y + j) * X + i)

# ---- WENO limiter (verbatim from kernels.h, generated from its text) ----
@inline function weno9_tv(v, z)
    TV0 =
      nc(4.4956349206349206f0 * v[1] * v[1], z) - nc(41.369246031746032f0 * v[1] * v[2], z) +
      nc(72.393452380952381f0 * v[1] * v[3], z) - nc(57.144246031746032f0 * v[1] * v[4], z) +
      nc(17.128769841269841f0 * v[1] * v[5], z) + nc(95.825992063492063f0 * v[2] * v[2], z) -
      nc(338.17380952380952f0 * v[2] * v[3], z) + nc(269.53531746031746f0 * v[2] * v[4], z) -
      nc(81.644246031746032f0 * v[2] * v[5], z) + nc(301.86369047619048f0 * v[3] * v[3], z) -
      nc(488.50714285714286f0 * v[3] * v[4], z) + nc(150.56011904761905f0 * v[3] * v[5], z) +
      nc(202.49265873015873f0 * v[4] * v[4], z) - nc(128.86924603174603f0 * v[4] * v[5], z) +
      nc(21.412301587301587f0 * v[5] * v[5], z)
    TV1 =
      nc(1.3706349206349206f0 * v[2] * v[2], z) - nc(12.077579365079365f0 * v[2] * v[3], z) +
      nc(19.685119047619048f0 * v[2] * v[4], z) - nc(13.935912698412698f0 * v[2] * v[5], z) +
      nc(3.5871031746031746f0 * v[2] * v[6], z) + nc(27.492658730158730f0 * v[3] * v[3], z) -
      nc(92.257142857142857f0 * v[3] * v[4], z) + nc(66.868650793650794f0 * v[3] * v[5], z) -
      nc(17.519246031746032f0 * v[3] * v[6], z) + nc(80.613690476190476f0 * v[4] * v[4], z) -
      nc(121.42380952380952f0 * v[4] * v[5], z) + nc(32.768452380952381f0 * v[4] * v[6], z) +
      nc(48.159325396825397f0 * v[5] * v[5], z) - nc(27.827579365079365f0 * v[5] * v[6], z) +
      nc(4.4956349206349206f0 * v[6] * v[6], z)
    TV2 =
      nc(1.3706349206349206f0 * v[3] * v[3], z) - nc(10.119246031746032f0 * v[3] * v[4], z) +
      nc(13.476785714285714f0 * v[3] * v[5], z) - nc(7.7275793650793651f0 * v[3] * v[6], z) +
      nc(1.6287698412698413f0 * v[3] * v[7], z) + nc(20.825992063492063f0 * v[4] * v[4], z) -
      nc(59.340476190476190f0 * v[4] * v[5], z) + nc(35.535317460317460f0 * v[4] * v[6], z) -
      nc(7.7275793650793651f0 * v[4] * v[7], z) + nc(45.863690476190476f0 * v[5] * v[5], z) -
      nc(59.340476190476190f0 * v[5] * v[6], z) + nc(13.476785714285714f0 * v[5] * v[7], z) +
      nc(20.825992063492063f0 * v[6] * v[6], z) - nc(10.119246031746032f0 * v[6] * v[7], z) +
      nc(1.3706349206349206f0 * v[7] * v[7], z)
    TV3 =
      nc(4.4956349206349206f0 * v[4] * v[4], z) - nc(27.827579365079365f0 * v[4] * v[5], z) +
      nc(32.768452380952381f0 * v[4] * v[6], z) - nc(17.519246031746032f0 * v[4] * v[7], z) +
      nc(3.5871031746031746f0 * v[4] * v[8], z) + nc(48.159325396825397f0 * v[5] * v[5], z) -
      nc(121.42380952380952f0 * v[5] * v[6], z) + nc(66.868650793650794f0 * v[5] * v[7], z) -
      nc(13.935912698412698f0 * v[5] * v[8], z) + nc(80.613690476190476f0 * v[6] * v[6], z) -
      nc(92.257142857142857f0 * v[6] * v[7], z) + nc(19.685119047619048f0 * v[6] * v[8], z) +
      nc(27.492658730158730f0 * v[7] * v[7], z) - nc(12.077579365079365f0 * v[7] * v[8], z) +
      nc(1.3706349206349206f0 * v[8] * v[8], z)
    TV4 =
      nc(21.412301587301587f0 * v[5] * v[5], z) - nc(128.86924603174603f0 * v[5] * v[6], z) +
      nc(150.56011904761905f0 * v[5] * v[7], z) - nc(81.644246031746032f0 * v[5] * v[8], z) +
      nc(17.128769841269841f0 * v[5] * v[9], z) + nc(202.49265873015873f0 * v[6] * v[6], z) -
      nc(488.50714285714286f0 * v[6] * v[7], z) + nc(269.53531746031746f0 * v[6] * v[8], z) -
      nc(57.144246031746032f0 * v[6] * v[9], z) + nc(301.86369047619048f0 * v[7] * v[7], z) -
      nc(338.17380952380952f0 * v[7] * v[8], z) + nc(72.393452380952381f0 * v[7] * v[9], z) +
      nc(95.825992063492063f0 * v[8] * v[8], z) - nc(41.369246031746032f0 * v[8] * v[9], z) +
      nc(4.4956349206349206f0 * v[9] * v[9], z)
    return TV0, TV1, TV2, TV3, TV4
end

@inline function weno9_Lpoly(v, z)
    L0 = -nc(0.050000000000000000f0 * v[1], z) + nc(0.28333333333333333f0 * v[2], z) -
               nc(0.71666666666666667f0 * v[3], z) + nc(1.2833333333333333f0 * v[4], z) +
               nc(0.20000000000000000f0 * v[5], z)
    L1 = nc(0.033333333333333333f0 * v[2], z) - nc(0.21666666666666667f0 * v[3], z) +
               nc(0.78333333333333333f0 * v[4], z) + nc(0.45000000000000000f0 * v[5], z) -
               nc(0.050000000000000000f0 * v[6], z)
    L2 = -nc(0.050000000000000000f0 * v[3], z) + nc(0.45000000000000000f0 * v[4], z) +
               nc(0.78333333333333333f0 * v[5], z) - nc(0.21666666666666667f0 * v[6], z) +
               nc(0.033333333333333333f0 * v[7], z)
    L3 = nc(0.20000000000000000f0 * v[4], z) + nc(1.2833333333333333f0 * v[5], z) -
               nc(0.71666666666666667f0 * v[6], z) + nc(0.28333333333333333f0 * v[7], z) -
               nc(0.050000000000000000f0 * v[8], z)
    L4 = nc(2.2833333333333333f0 * v[5], z) - nc(2.7166666666666667f0 * v[6], z) +
               nc(2.2833333333333333f0 * v[7], z) - nc(1.0500000000000000f0 * v[8], z) +
               nc(0.20000000000000000f0 * v[9], z)
    return L0, L1, L2, L3, L4
end

@inline function weno9_Rpoly(v, z)
    R0 = nc(0.20000000000000000f0 * v[1], z) - nc(1.0500000000000000f0 * v[2], z) +
               nc(2.2833333333333333f0 * v[3], z) - nc(2.7166666666666667f0 * v[4], z) +
               nc(2.2833333333333333f0 * v[5], z)
    R1 = -nc(0.050000000000000000f0 * v[2], z) + nc(0.28333333333333333f0 * v[3], z) -
               nc(0.71666666666666667f0 * v[4], z) + nc(1.2833333333333333f0 * v[5], z) +
               nc(0.20000000000000000f0 * v[6], z)
    R2 = nc(0.033333333333333333f0 * v[3], z) - nc(0.21666666666666667f0 * v[4], z) +
               nc(0.78333333333333333f0 * v[5], z) + nc(0.45000000000000000f0 * v[6], z) -
               nc(0.050000000000000000f0 * v[7], z)
    R3 = -nc(0.050000000000000000f0 * v[4], z) + nc(0.45000000000000000f0 * v[5], z) +
               nc(0.78333333333333333f0 * v[6], z) - nc(0.21666666666666667f0 * v[7], z) +
               nc(0.033333333333333333f0 * v[8], z)
    R4 = nc(0.20000000000000000f0 * v[5], z) + nc(1.2833333333333333f0 * v[6], z) -
               nc(0.71666666666666667f0 * v[7], z) + nc(0.28333333333333333f0 * v[8], z) -
               nc(0.050000000000000000f0 * v[9], z)
    return R0, R1, R2, R3, R4
end

# weno9_impl<NeedL, NeedR>: smoothness indicators shared, one edge computed.
@inline function weno9_edge(v, immL::Bool, immR::Bool, z::UInt32, ::Val{LEFT}) where {LEFT}
    TV0, TV1, TV2, TV3, TV4 = weno9_tv(v, z)
    TV0 = abs(TV0); TV1 = abs(TV1); TV2 = abs(TV2); TV3 = abs(TV3); TV4 = abs(TV4)
    r_sm = 1.0f0 / max(1.0f-20, TV0 + TV1 + TV2 + TV3 + TV4)
    TV0 *= r_sm; TV1 *= r_sm; TV2 *= r_sm; TV3 *= r_sm; TV4 *= r_sm
    if TV0 == 0
        TV0 = min(TV1, min(TV2, min(TV3, TV4)))
    end
    if TV4 == 0
        TV4 = min(TV0, min(TV1, min(TV2, TV3)))
    end
    if immL
        TV4 = max(TV0, max(TV1, max(TV2, max(TV3, TV4))))
    end
    if immR
        TV0 = max(TV0, max(TV1, max(TV2, max(TV3, TV4))))
    end
    TV0 = nc(TV0 * TV0, z); TV1 = nc(TV1 * TV1, z); TV2 = nc(TV2 * TV2, z); TV3 = nc(TV3 * TV3, z); TV4 = nc(TV4 * TV4, z)
    if LEFT
        w0 = 0.039682539682539683f0 / (TV0 + 1.0f-20)
        w1 = 0.31746031746031746f0 / (TV1 + 1.0f-20)
        w2 = 0.47619047619047619f0 / (TV2 + 1.0f-20)
        w3 = 0.15873015873015873f0 / (TV3 + 1.0f-20)
        w4 = 0.0079365079365079365f0 / (TV4 + 1.0f-20)
        p0, p1, p2, p3, p4 = weno9_Lpoly(v, z)
    else
        w0 = 0.0079365079365079365f0 / (TV0 + 1.0f-20)
        w1 = 0.15873015873015873f0 / (TV1 + 1.0f-20)
        w2 = 0.47619047619047619f0 / (TV2 + 1.0f-20)
        w3 = 0.31746031746031746f0 / (TV3 + 1.0f-20)
        w4 = 0.039682539682539683f0 / (TV4 + 1.0f-20)
        p0, p1, p2, p3, p4 = weno9_Rpoly(v, z)
    end
    rw = 1.0f0 / max(1.0f-20, w0 + w1 + w2 + w3 + w4)
    w0 *= rw; w1 *= rw; w2 *= rw; w3 *= rw; w4 *= rw
    return nc(w0 * p0, z) + nc(w1 * p1, z) + nc(w2 * p2, z) + nc(w3 * p3, z) + nc(w4 * p4, z)
end
@inline weno9_left(v, immL, immR, z) = weno9_edge(v, immL, immR, z, Val(true))
@inline weno9_right(v, immL, immR, z) = weno9_edge(v, immL, immR, z, Val(false))

# modify_stencil_immersed_der0: from the first immersed cell outward from the
# centre (index 5), replicate the last in-domain value.
@inline function der0(s, m)
    m[5] && return s
    c = s[5]; stop = false
    stop |= m[6]; r6 = stop ? c : s[6]; c = r6
    stop |= m[7]; r7 = stop ? c : s[7]; c = r7
    stop |= m[8]; r8 = stop ? c : s[8]; c = r8
    stop |= m[9]; r9 = stop ? c : s[9]
    c = s[5]; stop = false
    stop |= m[4]; l4 = stop ? c : s[4]; c = l4
    stop |= m[3]; l3 = stop ? c : s[3]; c = l3
    stop |= m[2]; l2 = stop ? c : s[2]; c = l2
    stop |= m[1]; l1 = stop ? c : s[1]
    return (l1, l2, l3, l4, s[5], r6, r7, r8, r9)
end

# acoustic_x/y/z in one: the stencil starts at padded cell p0 (0-based pidx)
# with stride st; hy_dens index starts at hk0 with stride hst (z only);
# vel is idU/idV/idW. Returns (p, rmom) at the edge.
@inline function acoustic(g, fields, hy_dens, immp, p0::Int32, st::Int32, hk0::Int32, hst::Int32, vel::Int32)
    nf = g.pz * g.py * g.px
    @inbounds begin
        imm = @ntuple 9 q -> immp[p0 + (q - 1) * st + 1] > IMM_TH
        immL = imm[4]; immR = imm[6]
        s = @ntuple 9 q -> fields[idP * nf + p0 + (q - 1) * st + 1]
        pL = weno9_right(der0(s, imm), false, false, g.z)
        s = @ntuple 9 q -> (fields[idR * nf + p0 + (q - 1) * st + 1] + hy_dens[hk0 + (q - 1) * hst + 1]) *
                           fields[vel * nf + p0 + (q - 1) * st + 1]
        ruL = weno9_right(s, immL, immR, g.z)
        p1 = p0 + st; hk1 = hk0 + hst
        imm = @ntuple 9 q -> immp[p1 + (q - 1) * st + 1] > IMM_TH
        immL = imm[4]; immR = imm[6]
        s = @ntuple 9 q -> fields[idP * nf + p1 + (q - 1) * st + 1]
        pR = weno9_left(der0(s, imm), false, false, g.z)
        s = @ntuple 9 q -> (fields[idR * nf + p1 + (q - 1) * st + 1] + hy_dens[hk1 + (q - 1) * hst + 1]) *
                           fields[vel * nf + p1 + (q - 1) * st + 1]
        ruR = weno9_left(s, immL, immR, g.z)
    end
    return 0.5f0 * (pL + pR - nc(g.cs * (ruR - ruL), g.z)), 0.5f0 * (ruL + ruR - (pR - pL) / g.cs)
end

# advect_x/y/z in one: e is the edge's x3 index, nE the edge count (flux
# field stride), th the hydrostatic theta added to idT, vel the normal velocity.
@inline function advect(g, fields, immp, p0::Int32, st::Int32, vel::Int32, th, ru, pe, flux, e::Int32, nE::Int32)
    nf = g.pz * g.py * g.px
    pos = ru > 0
    pb = pos ? p0 : p0 + st
    @inbounds begin
        imm = @ntuple 9 q -> immp[pb + (q - 1) * st + 1] > IMM_TH
        for l in idU:Int32(NUM_STATE - 1)
            s = @ntuple 9 q -> fields[l * nf + pb + (q - 1) * st + 1]
            immL = imm[4]; immR = imm[6]
            if l != vel && l != idT
                s = der0(s, imm)
                immL = false; immR = false
            end
            val = pos ? weno9_right(s, immL, immR, g.z) : weno9_left(s, immL, immR, g.z)
            if l == idT
                val += th
            end
            f = nc(ru * val, g.z)
            if l == vel
                f += pe
            end
            flux[l * nE + e + 1] = f
        end
        flux[idR * nE + e + 1] = ru
    end
    return nothing
end

@inline function tendency(l, k, j, i, g, fields, flux_x, flux_y, flux_z)
    Xx = g.nx + Int32(1); Yy = g.ny
    Xy = g.nx; Yy2 = g.ny + Int32(1)
    o = Int32(1)
    @inbounds begin
        t = nc(-(flux_x[x4(l, k, j, i + o, g.nz, Yy, Xx) + 1] - flux_x[x4(l, k, j, i, g.nz, Yy, Xx) + 1]) * g.r_dx, g.z) -
            nc((flux_y[x4(l, k, j + o, i, g.nz, Yy2, Xy) + 1] - flux_y[x4(l, k, j, i, g.nz, Yy2, Xy) + 1]) * g.r_dy, g.z) -
            nc((flux_z[x4(l, k + o, j, i, g.nz + o, g.ny, g.nx) + 1] - flux_z[x4(l, k, j, i, g.nz + o, g.ny, g.nx) + 1]) * g.r_dz, g.z)
        if l == idW
            t += nc(-g.grav * fields[fidx(idR, HS + k, HS + j, HS + i, g) + 1], g.z)
        end
    end
    return t
end

# ---- per-point drivers (kernel bodies; the reference loops over them) ----
@inline function pt_acoustic_x(k, j, i, g, fields, hy_dens, immp, p_x, ru_x)
    p, r = acoustic(g, fields, hy_dens, immp, pidx(HS + k, HS + j, i, g), Int32(1), HS + k, Int32(0), idU)
    e = x3(k, j, i, g.ny, g.nx + Int32(1)) + 1
    @inbounds p_x[e] = p; @inbounds ru_x[e] = r
end
@inline function pt_acoustic_y(k, j, i, g, fields, hy_dens, immp, p_y, rv_y)
    p, r = acoustic(g, fields, hy_dens, immp, pidx(HS + k, j, HS + i, g), g.px, HS + k, Int32(0), idV)
    e = x3(k, j, i, g.ny + Int32(1), g.nx) + 1
    @inbounds p_y[e] = p; @inbounds rv_y[e] = r
end
@inline function pt_acoustic_z(k, j, i, g, fields, hy_dens, immp, p_z, rw_z)
    p, r = acoustic(g, fields, hy_dens, immp, pidx(k, HS + j, HS + i, g), g.py * g.px, k, Int32(1), idW)
    e = x3(k, j, i, g.ny, g.nx) + 1
    @inbounds p_z[e] = p; @inbounds rw_z[e] = r
end
@inline function pt_advect_x(k, j, i, g, fields, hy_tc, immp, ru_x, p_x, flux_x)
    e = x3(k, j, i, g.ny, g.nx + Int32(1))
    advect(g, fields, immp, pidx(HS + k, HS + j, i, g), Int32(1), idU, @inbounds(hy_tc[HS + k + 1]),
           @inbounds(ru_x[e + 1]), @inbounds(p_x[e + 1]), flux_x, e, g.nz * g.ny * (g.nx + Int32(1)))
end
@inline function pt_advect_y(k, j, i, g, fields, hy_tc, immp, rv_y, p_y, flux_y)
    e = x3(k, j, i, g.ny + Int32(1), g.nx)
    advect(g, fields, immp, pidx(HS + k, j, HS + i, g), g.px, idV, @inbounds(hy_tc[HS + k + 1]),
           @inbounds(rv_y[e + 1]), @inbounds(p_y[e + 1]), flux_y, e, g.nz * (g.ny + Int32(1)) * g.nx)
end
@inline function pt_advect_z(k, j, i, g, fields, hy_te, immp, rw_z, p_z, flux_z)
    e = x3(k, j, i, g.ny, g.nx)
    advect(g, fields, immp, pidx(k, HS + j, HS + i, g), g.py * g.px, idW, @inbounds(hy_te[k + 1]),
           @inbounds(rw_z[e + 1]), @inbounds(p_z[e + 1]), flux_z, e, (g.nz + Int32(1)) * g.ny * g.nx)
end

# ---- kernels: t -> (k, j, i) with the original's decomposition ----
@inline function split3(t, X, Y)
    r, i = divrem((t - 1) % Int32, X)
    k, j = divrem(r, Y)
    return k, j, i
end
@inline function k_acoustic_x(t, g, fields, hy_dens, immp, a, b)
    k, j, i = split3(t, g.nx + Int32(1), g.ny); pt_acoustic_x(k, j, i, g, fields, hy_dens, immp, a, b)
end
@inline function k_acoustic_y(t, g, fields, hy_dens, immp, a, b)
    k, j, i = split3(t, g.nx, g.ny + Int32(1)); pt_acoustic_y(k, j, i, g, fields, hy_dens, immp, a, b)
end
@inline function k_acoustic_z(t, g, fields, hy_dens, immp, a, b)
    k, j, i = split3(t, g.nx, g.ny); pt_acoustic_z(k, j, i, g, fields, hy_dens, immp, a, b)
end
@inline function k_advect_x(t, g, fields, hy, immp, ru, p, flux)
    k, j, i = split3(t, g.nx + Int32(1), g.ny); pt_advect_x(k, j, i, g, fields, hy, immp, ru, p, flux)
end
@inline function k_advect_y(t, g, fields, hy, immp, ru, p, flux)
    k, j, i = split3(t, g.nx, g.ny + Int32(1)); pt_advect_y(k, j, i, g, fields, hy, immp, ru, p, flux)
end
@inline function k_advect_z(t, g, fields, hy, immp, ru, p, flux)
    k, j, i = split3(t, g.nx, g.ny); pt_advect_z(k, j, i, g, fields, hy, immp, ru, p, flux)
end
@inline function k_tendency(t, g, fields, fx, fy, fz, tend)
    r, i = divrem((t - 1) % Int32, g.nx)
    r, j = divrem(r, g.ny)
    l, k = divrem(r, g.nz)
    @inbounds tend[t] = tendency(l, k, j, i, g, fields, fx, fy, fz)
end

function reference!(tend, g, fields, hy_dens, hy_tc, hy_te, immp)
    nx, ny, nz = g.nx, g.ny, g.nz
    o = Int32(1)
    nex = nz * ny * (nx + o); ney = nz * (ny + o) * nx; nez = (nz + o) * ny * nx
    p_x = zeros(Float32, nex); ru_x = zeros(Float32, nex)
    p_y = zeros(Float32, ney); rv_y = zeros(Float32, ney)
    p_z = zeros(Float32, nez); rw_z = zeros(Float32, nez)
    fx = zeros(Float32, NUM_STATE * nex); fy = zeros(Float32, NUM_STATE * ney); fz = zeros(Float32, NUM_STATE * nez)
    # points are independent within each stage: threads over k
    Threads.@threads for k in Int32(0):nz-o
        for j in Int32(0):ny-o, i in Int32(0):nx
            pt_acoustic_x(k, j, i, g, fields, hy_dens, immp, p_x, ru_x)
        end
        for j in Int32(0):ny, i in Int32(0):nx-o
            pt_acoustic_y(k, j, i, g, fields, hy_dens, immp, p_y, rv_y)
        end
    end
    Threads.@threads for k in Int32(0):nz
        for j in Int32(0):ny-o, i in Int32(0):nx-o
            pt_acoustic_z(k, j, i, g, fields, hy_dens, immp, p_z, rw_z)
        end
    end
    Threads.@threads for k in Int32(0):nz-o
        for j in Int32(0):ny-o, i in Int32(0):nx
            pt_advect_x(k, j, i, g, fields, hy_tc, immp, ru_x, p_x, fx)
        end
        for j in Int32(0):ny, i in Int32(0):nx-o
            pt_advect_y(k, j, i, g, fields, hy_tc, immp, rv_y, p_y, fy)
        end
    end
    Threads.@threads for k in Int32(0):nz
        for j in Int32(0):ny-o, i in Int32(0):nx-o
            pt_advect_z(k, j, i, g, fields, hy_te, immp, rw_z, p_z, fz)
        end
    end
    Threads.@threads for l in Int32(0):NUM_STATE-o
        for k in Int32(0):nz-o, j in Int32(0):ny-o, i in Int32(0):nx-o
            tend[x4(l, k, j, i, nz, ny, nx)+1] = tendency(l, k, j, i, g, fields, fx, fy, fz)
        end
    end
end

expf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)

function main(args)
    if length(args) != 5 - 1
        @printf("Usage: %s <nx> <ny> <nz> <repeat>\n", PROGRAM_FILE)
        @printf("  e.g. %s 256 256 64 100\n", PROGRAM_FILE)
        exit(1)
    end
    nx, ny, nz = Int32.(parse.(Int, args[1:3]))
    repeat = parse(Int, args[4])
    dx = 20.0f0
    g = Grid(nx, ny, nz, nx + 2HS, ny + 2HS, nz + 2HS, 350.0f0, 9.81f0, 1.0f0 / dx, 1.0f0 / dx, 1.0f0 / dx, UInt32(0))
    @printf("Grid: %d x %d x %d (interior), WENO order %d, halo %d\n", nx, ny, nz, ORD, HS)

    nfields = NV * Int(g.pz) * g.py * g.px
    ntend = Int(NUM_STATE) * nz * ny * nx
    nprop = Int(g.pz) * g.py * g.px
    h_fields = Vector{Float32}(undef, nfields)
    h_hy_dens = zeros(Float32, g.pz); h_hy_tc = zeros(Float32, g.pz); h_hy_te = zeros(Float32, nz + 1)
    h_imm = zeros(Float32, nprop)
    h_tend = zeros(Float32, ntend); h_tend_ref = zeros(Float32, ntend)

    rng = MT19937(123)
    n = 1
    for v in 0:NV-1, _ in 1:nprop    # (v, k, j, i) row-major = storage order
        h_fields[n] = v == idR ? uniform_float(rng, -0.1f0, 0.1f0) :
                      v <= idW ? uniform_float(rng, -8.0f0, 8.0f0) :
                      v == idT ? uniform_float(rng, -2.0f0, 2.0f0) : uniform_float(rng, -200.0f0, 200.0f0)
        n += 1
    end
    for k in 0:g.pz-1
        z = (k - HS) * dx
        h_hy_dens[k+1] = 1.2f0 * expf(-max(0.0f0, z) / 8000.0f0)
        h_hy_tc[k+1] = 300.0f0 + 0.01f0 * z
    end
    for k in 0:nz
        h_hy_te[k+1] = 300.0f0 + 0.01f0 * (k * dx)
    end

    bx0 = nx ÷ 2 - nx ÷ 8; bx1 = nx ÷ 2 + nx ÷ 8
    by0 = ny ÷ 2 - ny ÷ 8; by1 = ny ÷ 2 + ny ÷ 8
    bz1 = nz ÷ 4
    nimm = 0
    for k in Int32(0):nz-1, j in Int32(0):ny-1, i in Int32(0):nx-1
        if i >= bx0 && i < bx1 && j >= by0 && j < by1 && k < bz1
            h_imm[pidx(HS + k, HS + j, HS + i, g)+1] = 1.0f0
            nimm += 1
        end
    end
    ncell = Int(nx) * ny * nz
    @printf("Immersed building: %d / %d cells (%.1f%%)\n", nimm, Int32(ncell % Int32), 100.0 * nimm / ncell)

    reference!(h_tend_ref, g, h_fields, h_hy_dens, h_hy_tc, h_hy_te, h_imm)

    o = Int32(1)
    nex = Int(nz) * ny * (nx + o); ney = Int(nz) * (ny + o) * nx; nez = Int(nz + o) * ny * nx
    d_fields = JACC.array(h_fields); d_hy_dens = JACC.array(h_hy_dens)
    d_hy_tc = JACC.array(h_hy_tc); d_hy_te = JACC.array(h_hy_te); d_imm = JACC.array(h_imm)
    d_px = JACC.array(Float32, nex); d_rux = JACC.array(Float32, nex)
    d_py = JACC.array(Float32, ney); d_rvy = JACC.array(Float32, ney)
    d_pz = JACC.array(Float32, nez); d_rwz = JACC.array(Float32, nez)
    d_fx = JACC.array(Float32, NUM_STATE * nex); d_fy = JACC.array(Float32, NUM_STATE * ney)
    d_fz = JACC.array(Float32, NUM_STATE * nez); d_tend = JACC.array(Float32, ntend)

    function step()
        JACC.parallel_for(range = nex, f = k_acoustic_x, args = (g, d_fields, d_hy_dens, d_imm, d_px, d_rux), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = ney, f = k_acoustic_y, args = (g, d_fields, d_hy_dens, d_imm, d_py, d_rvy), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = nez, f = k_acoustic_z, args = (g, d_fields, d_hy_dens, d_imm, d_pz, d_rwz), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = nex, f = k_advect_x, args = (g, d_fields, d_hy_tc, d_imm, d_rux, d_px, d_fx), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = ney, f = k_advect_y, args = (g, d_fields, d_hy_tc, d_imm, d_rvy, d_py, d_fy), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = nez, f = k_advect_z, args = (g, d_fields, d_hy_te, d_imm, d_rwz, d_pz, d_fz), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = ntend, f = k_tendency, args = (g, d_fields, d_fx, d_fy, d_fz, d_tend), sync = false, shmem_size = 0, threads = 256)
    end

    for _ in 1:100   # warmup, as the original
        step()
    end
    ns = elapsed_ns() do
        for _ in 1:repeat
            step()
        end
    end
    @printf("Average execution time of compute_tendencies (7 kernels): %f (us)\n", ns * 1e-3 / repeat)

    copyto!(h_tend, d_tend)

    max_rel = 0.0
    nbad = 0
    for n in 1:ntend
        a = Float64(h_tend[n]); b = Float64(h_tend_ref[n])
        denom = max(1e-4, max(abs(a), abs(b)))
        rel = abs(a - b) / denom
        rel > max_rel && (max_rel = rel)
        rel > 1e-2 && (nbad += 1)
    end
    @printf("Max relative error: %e (%d / %d elements exceed 1e-2)\n", max_rel, nbad, ntend)
    println(nbad == 0 ? "PASS" : "FAIL")
end

main(ARGS)
