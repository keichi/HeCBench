# LULESH 2.0: Livermore unstructured Lagrangian explicit shock hydrodynamics
# (Sedov blast, single domain). Ported from lulesh-cuda (same kernels as
# lulesh-omp; the time constraints run on the host after copying vdov,
# arealg and ss back every cycle, as in both originals).
# Usage: julia --project=../jacc-common main.jl -i 100 -s 128 -r 11 -b 1 -c 1
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Real_t = Float64
const Index_t = Int32
const NT = 2
const THREADS = 256

const VolumeError = -1
const QStopError = -2

const XI_M        = 0x00007
const XI_M_SYMM   = 0x00001
const XI_M_FREE   = 0x00002
const XI_M_COMM   = 0x00004
const XI_P        = 0x00038
const XI_P_SYMM   = 0x00008
const XI_P_FREE   = 0x00010
const XI_P_COMM   = 0x00020
const ETA_M       = 0x001c0
const ETA_M_SYMM  = 0x00040
const ETA_M_FREE  = 0x00080
const ETA_M_COMM  = 0x00100
const ETA_P       = 0x00e00
const ETA_P_SYMM  = 0x00200
const ETA_P_FREE  = 0x00400
const ETA_P_COMM  = 0x00800
const ZETA_M      = 0x07000
const ZETA_M_SYMM = 0x01000
const ZETA_M_FREE = 0x02000
const ZETA_M_COMM = 0x04000
const ZETA_P      = 0x38000
const ZETA_P_SYMM = 0x08000
const ZETA_P_FREE = 0x10000
const ZETA_P_COMM = 0x20000

const ZERO  = 0.0
const HALF  = 0.5
const ONE   = 1.0
const THREE = 3.0
const FOUR  = 4.0
const C1    = .1111111e-36
const C2    = .3333333e-18
const SEVEN = 7.0
const EIGHT = 8.0
const C1S   = 2.0 / 3.0
const SIXTH = 1.0 / 6.0
const PTINY = 1e-36

# hourglass modes (d_gamma in the original, 32 doubles read from global memory)
const GAMMA = (1., 1., -1., -1., -1., -1., 1., 1.,
               1., -1., -1., 1., -1., 1., 1., -1.,
               1., -1., 1., -1., 1., -1., 1., -1.,
               -1., 1., -1., 1., 1., -1., 1., -1.)

# C sqrt (NaN for negative input instead of DomainError)
@inline csqrt(x::Float64) = Base.Math.sqrt_llvm(x)
# glibc cbrt for the host (initial deltatime), libdevice cbrt in kernels
host_cbrt(x::Float64) = ccall((:cbrt, "libm.so.6"), Float64, (Float64,), x)
@inline fmax(a::Float64, b::Float64) = isnan(a) ? b : (isnan(b) ? a : (a > b ? a : b))

const T8 = NTuple{8, Float64}

#=============================== element helpers ===============================#

@inline function load8(a, n::NTuple{8, Index_t})
    @inbounds return (a[n[1] + 1], a[n[2] + 1], a[n[3] + 1], a[n[4] + 1],
                      a[n[5] + 1], a[n[6] + 1], a[n[7] + 1], a[n[8] + 1])
end

@inline function elem_nodes(nodelist, k::Index_t)
    b = Index_t(8) * k
    @inbounds return (nodelist[b + 1], nodelist[b + 2], nodelist[b + 3], nodelist[b + 4],
                      nodelist[b + 5], nodelist[b + 6], nodelist[b + 7], nodelist[b + 8])
end

@inline function face_normal(x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3)
    bisectX0 = 0.5 * (x3 + x2 - x1 - x0)
    bisectY0 = 0.5 * (y3 + y2 - y1 - y0)
    bisectZ0 = 0.5 * (z3 + z2 - z1 - z0)
    bisectX1 = 0.5 * (x2 + x1 - x3 - x0)
    bisectY1 = 0.5 * (y2 + y1 - y3 - y0)
    bisectZ1 = 0.5 * (z2 + z1 - z3 - z0)
    areaX = 0.25 * (bisectY0 * bisectZ1 - bisectZ0 * bisectY1)
    areaY = 0.25 * (bisectZ0 * bisectX1 - bisectX0 * bisectZ1)
    areaZ = 0.25 * (bisectX0 * bisectY1 - bisectY0 * bisectX1)
    return areaX, areaY, areaZ
end

# returns (b[0], b[1], b[2], volume)
@inline function CalcElemShapeFunctionDerivatives(x::T8, y::T8, z::T8)
    x0, x1, x2, x3, x4, x5, x6, x7 = x
    y0, y1, y2, y3, y4, y5, y6, y7 = y
    z0, z1, z2, z3, z4, z5, z6, z7 = z

    fjxxi = .125 * ((x6 - x0) + (x5 - x3) - (x7 - x1) - (x4 - x2))
    fjxet = .125 * ((x6 - x0) - (x5 - x3) + (x7 - x1) - (x4 - x2))
    fjxze = .125 * ((x6 - x0) + (x5 - x3) + (x7 - x1) + (x4 - x2))

    fjyxi = .125 * ((y6 - y0) + (y5 - y3) - (y7 - y1) - (y4 - y2))
    fjyet = .125 * ((y6 - y0) - (y5 - y3) + (y7 - y1) - (y4 - y2))
    fjyze = .125 * ((y6 - y0) + (y5 - y3) + (y7 - y1) + (y4 - y2))

    fjzxi = .125 * ((z6 - z0) + (z5 - z3) - (z7 - z1) - (z4 - z2))
    fjzet = .125 * ((z6 - z0) - (z5 - z3) + (z7 - z1) - (z4 - z2))
    fjzze = .125 * ((z6 - z0) + (z5 - z3) + (z7 - z1) + (z4 - z2))

    cjxxi = (fjyet * fjzze) - (fjzet * fjyze)
    cjxet = -(fjyxi * fjzze) + (fjzxi * fjyze)
    cjxze = (fjyxi * fjzet) - (fjzxi * fjyet)

    cjyxi = -(fjxet * fjzze) + (fjzet * fjxze)
    cjyet = (fjxxi * fjzze) - (fjzxi * fjxze)
    cjyze = -(fjxxi * fjzet) + (fjzxi * fjxet)

    cjzxi = (fjxet * fjyze) - (fjyet * fjxze)
    cjzet = -(fjxxi * fjyze) + (fjyxi * fjxze)
    cjzze = (fjxxi * fjyet) - (fjyxi * fjxet)

    b00 = -cjxxi - cjxet - cjxze
    b01 = cjxxi - cjxet - cjxze
    b02 = cjxxi + cjxet - cjxze
    b03 = -cjxxi + cjxet - cjxze
    b10 = -cjyxi - cjyet - cjyze
    b11 = cjyxi - cjyet - cjyze
    b12 = cjyxi + cjyet - cjyze
    b13 = -cjyxi + cjyet - cjyze
    b20 = -cjzxi - cjzet - cjzze
    b21 = cjzxi - cjzet - cjzze
    b22 = cjzxi + cjzet - cjzze
    b23 = -cjzxi + cjzet - cjzze

    volume = 8.0 * (fjxet * cjxet + fjyet * cjyet + fjzet * cjzet)
    return ((b00, b01, b02, b03, -b02, -b03, -b00, -b01),
            (b10, b11, b12, b13, -b12, -b13, -b10, -b11),
            (b20, b21, b22, b23, -b22, -b23, -b20, -b21), volume)
end

@inline s3(a, b, c) = ((0.0 + a) + b) + c

# CalcElemNodeNormals: each node sums its three faces in face order
@inline function CalcElemNodeNormals(x::T8, y::T8, z::T8)
    x0, x1, x2, x3, x4, x5, x6, x7 = x
    y0, y1, y2, y3, y4, y5, y6, y7 = y
    z0, z1, z2, z3, z4, z5, z6, z7 = z
    a1x, a1y, a1z = face_normal(x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3)  # 0 1 2 3
    a2x, a2y, a2z = face_normal(x0, y0, z0, x4, y4, z4, x5, y5, z5, x1, y1, z1)  # 0 4 5 1
    a3x, a3y, a3z = face_normal(x1, y1, z1, x5, y5, z5, x6, y6, z6, x2, y2, z2)  # 1 5 6 2
    a4x, a4y, a4z = face_normal(x2, y2, z2, x6, y6, z6, x7, y7, z7, x3, y3, z3)  # 2 6 7 3
    a5x, a5y, a5z = face_normal(x3, y3, z3, x7, y7, z7, x4, y4, z4, x0, y0, z0)  # 3 7 4 0
    a6x, a6y, a6z = face_normal(x4, y4, z4, x7, y7, z7, x6, y6, z6, x5, y5, z5)  # 4 7 6 5
    pfx = (s3(a1x, a2x, a5x), s3(a1x, a2x, a3x), s3(a1x, a3x, a4x), s3(a1x, a4x, a5x),
           s3(a2x, a5x, a6x), s3(a2x, a3x, a6x), s3(a3x, a4x, a6x), s3(a4x, a5x, a6x))
    pfy = (s3(a1y, a2y, a5y), s3(a1y, a2y, a3y), s3(a1y, a3y, a4y), s3(a1y, a4y, a5y),
           s3(a2y, a5y, a6y), s3(a2y, a3y, a6y), s3(a3y, a4y, a6y), s3(a4y, a5y, a6y))
    pfz = (s3(a1z, a2z, a5z), s3(a1z, a2z, a3z), s3(a1z, a3z, a4z), s3(a1z, a4z, a5z),
           s3(a2z, a5z, a6z), s3(a2z, a3z, a6z), s3(a3z, a4z, a6z), s3(a4z, a5z, a6z))
    return pfx, pfy, pfz
end

@inline function VoluDer(x0, x1, x2, x3, x4, x5, y0, y1, y2, y3, y4, y5, z0, z1, z2, z3, z4, z5)
    twelfth = 1.0 / 12.0
    dvdx = (y1 + y2) * (z0 + z1) - (y0 + y1) * (z1 + z2) +
           (y0 + y4) * (z3 + z4) - (y3 + y4) * (z0 + z4) -
           (y2 + y5) * (z3 + z5) + (y3 + y5) * (z2 + z5)
    dvdy = -(x1 + x2) * (z0 + z1) + (x0 + x1) * (z1 + z2) -
           (x0 + x4) * (z3 + z4) + (x3 + x4) * (z0 + z4) +
           (x2 + x5) * (z3 + z5) - (x3 + x5) * (z2 + z5)
    dvdz = -(y1 + y2) * (x0 + x1) + (y0 + y1) * (x1 + x2) -
           (y0 + y4) * (x3 + x4) + (y3 + y4) * (x0 + x4) +
           (y2 + y5) * (x3 + x5) - (y3 + y5) * (x2 + x5)
    return dvdx * twelfth, dvdy * twelfth, dvdz * twelfth
end

# node j uses VoluDer with the permutation P[j] (0-based node numbers)
@inline vd(x::T8, y::T8, z::T8, a, b, c, d, e, f) =
    VoluDer(x[a + 1], x[b + 1], x[c + 1], x[d + 1], x[e + 1], x[f + 1],
            y[a + 1], y[b + 1], y[c + 1], y[d + 1], y[e + 1], y[f + 1],
            z[a + 1], z[b + 1], z[c + 1], z[d + 1], z[e + 1], z[f + 1])

@inline function CalcElemVolumeDerivative(x::T8, y::T8, z::T8)
    d0 = vd(x, y, z, 1, 2, 3, 4, 5, 7)
    d3 = vd(x, y, z, 0, 1, 2, 7, 4, 6)
    d2 = vd(x, y, z, 3, 0, 1, 6, 7, 5)
    d1 = vd(x, y, z, 2, 3, 0, 5, 6, 4)
    d4 = vd(x, y, z, 7, 6, 5, 0, 3, 1)
    d5 = vd(x, y, z, 4, 7, 6, 1, 0, 2)
    d6 = vd(x, y, z, 5, 4, 7, 2, 1, 3)
    d7 = vd(x, y, z, 6, 5, 4, 3, 2, 0)
    return ((d0[1], d1[1], d2[1], d3[1], d4[1], d5[1], d6[1], d7[1]),
            (d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], d6[2], d7[2]),
            (d0[3], d1[3], d2[3], d3[3], d4[3], d5[3], d6[3], d7[3]))
end

@inline triple_product(x1, y1, z1, x2, y2, z2, x3, y3, z3) =
    ((x1) * ((y2) * (z3) - (z2) * (y3)) + (x2) * ((z1) * (y3) - (y1) * (z3)) + (x3) * ((y1) * (z2) - (z1) * (y2)))

# shared by the host (Domain setup) and the kernels, as in the original
@inline function CalcElemVolume(x::T8, y::T8, z::T8)
    x0, x1, x2, x3, x4, x5, x6, x7 = x
    y0, y1, y2, y3, y4, y5, y6, y7 = y
    z0, z1, z2, z3, z4, z5, z6, z7 = z
    twelveth = 1.0 / 12.0

    dx61 = x6 - x1; dy61 = y6 - y1; dz61 = z6 - z1
    dx70 = x7 - x0; dy70 = y7 - y0; dz70 = z7 - z0
    dx63 = x6 - x3; dy63 = y6 - y3; dz63 = z6 - z3
    dx20 = x2 - x0; dy20 = y2 - y0; dz20 = z2 - z0
    dx50 = x5 - x0; dy50 = y5 - y0; dz50 = z5 - z0
    dx64 = x6 - x4; dy64 = y6 - y4; dz64 = z6 - z4
    dx31 = x3 - x1; dy31 = y3 - y1; dz31 = z3 - z1
    dx72 = x7 - x2; dy72 = y7 - y2; dz72 = z7 - z2
    dx43 = x4 - x3; dy43 = y4 - y3; dz43 = z4 - z3
    dx57 = x5 - x7; dy57 = y5 - y7; dz57 = z5 - z7
    dx14 = x1 - x4; dy14 = y1 - y4; dz14 = z1 - z4
    dx25 = x2 - x5; dy25 = y2 - y5; dz25 = z2 - z5

    volume = triple_product(dx31 + dx72, dx63, dx20, dy31 + dy72, dy63, dy20, dz31 + dz72, dz63, dz20) +
             triple_product(dx43 + dx57, dx64, dx70, dy43 + dy57, dy64, dy70, dz43 + dz57, dz64, dz70) +
             triple_product(dx14 + dx25, dx61, dx50, dy14 + dy25, dy61, dy50, dz14 + dz25, dz61, dz50)
    volume *= twelveth
    return volume
end

@inline function AreaFace(x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3)
    fx = (x2 - x0) - (x3 - x1)
    fy = (y2 - y0) - (y3 - y1)
    fz = (z2 - z0) - (z3 - z1)
    gx = (x2 - x0) + (x3 - x1)
    gy = (y2 - y0) + (y3 - y1)
    gz = (z2 - z0) + (z3 - z1)
    return (fx * fx + fy * fy + fz * fz) * (gx * gx + gy * gy + gz * gz) -
           (fx * gx + fy * gy + fz * gz) * (fx * gx + fy * gy + fz * gz)
end

@inline af(x::T8, y::T8, z::T8, a, b, c, d) =
    AreaFace(x[a + 1], x[b + 1], x[c + 1], x[d + 1], y[a + 1], y[b + 1], y[c + 1], y[d + 1],
             z[a + 1], z[b + 1], z[c + 1], z[d + 1])

@inline function CalcElemCharacteristicLength(x::T8, y::T8, z::T8, volume)
    charLength = 0.0
    charLength = fmax(af(x, y, z, 0, 1, 2, 3), charLength)
    charLength = fmax(af(x, y, z, 4, 5, 6, 7), charLength)
    charLength = fmax(af(x, y, z, 0, 1, 5, 4), charLength)
    charLength = fmax(af(x, y, z, 1, 2, 6, 5), charLength)
    charLength = fmax(af(x, y, z, 2, 3, 7, 6), charLength)
    charLength = fmax(af(x, y, z, 3, 0, 4, 7), charLength)
    return 4.0 * volume / csqrt(charLength)
end

# d[0], d[1], d[2] of the original (d[3..5] are never used)
@inline function CalcElemVelocityGradient(xvel::T8, yvel::T8, zvel::T8, pfx::T8, pfy::T8, pfz::T8, detJ)
    inv_detJ = 1.0 / detJ
    d0 = inv_detJ * (pfx[1] * (xvel[1] - xvel[7]) + pfx[2] * (xvel[2] - xvel[8]) +
                     pfx[3] * (xvel[3] - xvel[5]) + pfx[4] * (xvel[4] - xvel[6]))
    d1 = inv_detJ * (pfy[1] * (yvel[1] - yvel[7]) + pfy[2] * (yvel[2] - yvel[8]) +
                     pfy[3] * (yvel[3] - yvel[5]) + pfy[4] * (yvel[4] - yvel[6]))
    d2 = inv_detJ * (pfz[1] * (zvel[1] - zvel[7]) + pfz[2] * (zvel[2] - zvel[8]) +
                     pfz[3] * (zvel[3] - zvel[5]) + pfz[4] * (zvel[4] - zvel[6]))
    return d0, d1, d2
end

#=================================== kernels ===================================#

@inline function fill_sig(i, sigxx, sigyy, sigzz, p, q)
    @inbounds begin
        s = -p[i] - q[i]
        sigxx[i] = s; sigyy[i] = s; sigzz[i] = s
    end
    return nothing
end

@inline function integrateStress(i, fx_elem, fy_elem, fz_elem, x, y, z, nodelist, sigxx, sigyy, sigzz, determ)
    k = (i - 1) % Index_t
    nd = elem_nodes(nodelist, k)
    xl = load8(x, nd); yl = load8(y, nd); zl = load8(z, nd)
    _, _, _, vol = CalcElemShapeFunctionDerivatives(xl, yl, zl)
    @inbounds determ[i] = vol
    # the original overwrites B with the node normals
    bx, by, bz = CalcElemNodeNormals(xl, yl, zl)
    @inbounds sxx, syy, szz = sigxx[i], sigyy[i], sigzz[i]
    b = Index_t(8) * k
    @inbounds for j in 1:8
        fx_elem[b + j] = -(sxx * bx[j])
        fy_elem[b + j] = -(syy * by[j])
        fz_elem[b + j] = -(szz * bz[j])
    end
    return nothing
end

# acc_final_force (accumulate = false) and collect_final_force (true)
@inline function final_force(gnode, fx_elem, fy_elem, fz_elem, fx, fy, fz, nodeElemStart, nodeElemCornerList,
                             ::Val{ACC}) where {ACC}
    @inbounds begin
        s = nodeElemStart[gnode]
        count = nodeElemStart[gnode + 1] - s
        fx_tmp = 0.0; fy_tmp = 0.0; fz_tmp = 0.0
        for j in Index_t(1):count
            elem = nodeElemCornerList[s + j]
            fx_tmp += fx_elem[elem + 1]
            fy_tmp += fy_elem[elem + 1]
            fz_tmp += fz_elem[elem + 1]
        end
        if ACC
            fx[gnode] += fx_tmp; fy[gnode] += fy_tmp; fz[gnode] += fz_tmp
        else
            fx[gnode] = fx_tmp; fy[gnode] = fy_tmp; fz[gnode] = fz_tmp
        end
    end
    return nothing
end

@inline function hgc(i, dvdx, dvdy, dvdz, x8n, y8n, z8n, determ, x, y, z, nodelist, volo, v, vol_error)
    k = (i - 1) % Index_t
    nd = elem_nodes(nodelist, k)
    x1 = load8(x, nd); y1 = load8(y, nd); z1 = load8(z, nd)
    pfx, pfy, pfz = CalcElemVolumeDerivative(x1, y1, z1)
    b = Index_t(8) * k
    @inbounds for j in 1:8
        dvdx[b + j] = pfx[j]
        dvdy[b + j] = pfy[j]
        dvdz[b + j] = pfz[j]
        x8n[b + j] = x1[j]
        y8n[b + j] = y1[j]
        z8n[b + j] = z1[j]
    end
    @inbounds determ[i] = volo[i] * v[i]
    @inbounds if v[i] <= 0.0
        vol_error[1] = k
    end
    return nothing
end

@inline load8s(a, b) = @inbounds (a[b + 1], a[b + 2], a[b + 3], a[b + 4], a[b + 5], a[b + 6], a[b + 7], a[b + 8])
@inline dot8(a::T8, b::T8) =
    a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6] + a[7] * b[7] + a[8] * b[8]

# column i1 of hourgam[8][4]
@inline function hourgam_col(i1, x8, y8, z8, dx, dy, dz, volinv)
    g = (GAMMA[i1 * 8 + 1], GAMMA[i1 * 8 + 2], GAMMA[i1 * 8 + 3], GAMMA[i1 * 8 + 4],
         GAMMA[i1 * 8 + 5], GAMMA[i1 * 8 + 6], GAMMA[i1 * 8 + 7], GAMMA[i1 * 8 + 8])
    hourmodx = dot8(x8, g)
    hourmody = dot8(y8, g)
    hourmodz = dot8(z8, g)
    return ntuple(j -> g[j] - volinv * (dx[j] * hourmodx + dy[j] * hourmody + dz[j] * hourmodz), Val(8))
end

@inline hgforce(c, h0, h1, h2, h3, v::T8) = begin
    hx0 = dot8(h0, v); hx1 = dot8(h1, v); hx2 = dot8(h2, v); hx3 = dot8(h3, v)
    ntuple(j -> c * (h0[j] * hx0 + h1[j] * hx1 + h2[j] * hx2 + h3[j] * hx3), Val(8))
end

@inline function fb(i2, dvdx, dvdy, dvdz, x8n, y8n, z8n, determ, xd, yd, zd, ss, elemMass, nodelist,
                    fx_elem, fy_elem, fz_elem, hgcoef)
    k = (i2 - 1) % Index_t
    i3 = Index_t(8) * k
    @inbounds volinv = ONE / determ[i2]
    x8 = load8s(x8n, i3); y8 = load8s(y8n, i3); z8 = load8s(z8n, i3)
    dx = load8s(dvdx, i3); dy = load8s(dvdy, i3); dz = load8s(dvdz, i3)
    h0 = hourgam_col(0, x8, y8, z8, dx, dy, dz, volinv)
    h1 = hourgam_col(1, x8, y8, z8, dx, dy, dz, volinv)
    h2 = hourgam_col(2, x8, y8, z8, dx, dy, dz, volinv)
    h3 = hourgam_col(3, x8, y8, z8, dx, dy, dz, volinv)

    @inbounds ss1 = ss[i2]
    @inbounds mass1 = elemMass[i2]
    @inbounds volume13 = cbrt(determ[i2])

    nd = elem_nodes(nodelist, k)
    xd1 = load8(xd, nd); yd1 = load8(yd, nd); zd1 = load8(zd, nd)

    coefficient = hgcoef * (-0.01) * ss1 * mass1 / volume13

    hgfx = hgforce(coefficient, h0, h1, h2, h3, xd1)
    hgfy = hgforce(coefficient, h0, h1, h2, h3, yd1)
    hgfz = hgforce(coefficient, h0, h1, h2, h3, zd1)
    @inbounds for j in 1:8
        fx_elem[i3 + j] = hgfx[j]
        fy_elem[i3 + j] = hgfy[j]
        fz_elem[i3 + j] = hgfz[j]
    end
    return nothing
end

@inline function accelerationForNode(i, fx, fy, fz, nodalMass, xdd, ydd, zdd)
    @inbounds begin
        one_over_nMass = 1.0 / nodalMass[i]
        xdd[i] = fx[i] * one_over_nMass
        ydd[i] = fy[i] * one_over_nMass
        zdd[i] = fz[i] * one_over_nMass
    end
    return nothing
end

@inline function applyAccelerationBoundaryConditionsForNodes(i, symmX, symmY, symmZ, xdd, ydd, zdd,
                                                             s1::Index_t, s2::Index_t, s3::Index_t)
    @inbounds begin
        s1 == 0 && (xdd[symmX[i] + 1] = 0.0)
        s2 == 0 && (ydd[symmY[i] + 1] = 0.0)
        s3 == 0 && (zdd[symmZ[i] + 1] = 0.0)
    end
    return nothing
end

@inline function calcVelocityForNodes(i, xd, yd, zd, xdd, ydd, zdd, deltaTime, u_cut)
    @inbounds begin
        xdtmp = xd[i] + xdd[i] * deltaTime
        abs(xdtmp) < u_cut && (xdtmp = 0.0)
        xd[i] = xdtmp
        ydtmp = yd[i] + ydd[i] * deltaTime
        abs(ydtmp) < u_cut && (ydtmp = 0.0)
        yd[i] = ydtmp
        zdtmp = zd[i] + zdd[i] * deltaTime
        abs(zdtmp) < u_cut && (zdtmp = 0.0)
        zd[i] = zdtmp
    end
    return nothing
end

@inline function calcPositionForNodes(i, x, y, z, xd, yd, zd, deltaTime)
    @inbounds begin
        x[i] += xd[i] * deltaTime
        y[i] += yd[i] * deltaTime
        z[i] += zd[i] * deltaTime
    end
    return nothing
end

@inline function calcKinematicsForElems(i, xd, yd, zd, x, y, z, nodeList, volo, v, delv, arealg,
                                        dxx, dyy, dzz, vnew, deltaTime)
    k = (i - 1) % Index_t
    nd = elem_nodes(nodeList, k)
    xl = load8(x, nd); yl = load8(y, nd); zl = load8(z, nd)

    volume = CalcElemVolume(xl, yl, zl)
    @inbounds relativeVolume = volume / volo[i]
    @inbounds vnew[i] = relativeVolume
    @inbounds delv[i] = relativeVolume - v[i]

    @inbounds arealg[i] = CalcElemCharacteristicLength(xl, yl, zl, volume)

    xdl = load8(xd, nd); ydl = load8(yd, nd); zdl = load8(zd, nd)

    dt2 = 0.5 * deltaTime
    xh = ntuple(j -> xl[j] - dt2 * xdl[j], Val(8))
    yh = ntuple(j -> yl[j] - dt2 * ydl[j], Val(8))
    zh = ntuple(j -> zl[j] - dt2 * zdl[j], Val(8))

    bx, by, bz, detJ = CalcElemShapeFunctionDerivatives(xh, yh, zh)
    d0, d1, d2 = CalcElemVelocityGradient(xdl, ydl, zdl, bx, by, bz, detJ)
    @inbounds dxx[i] = d0
    @inbounds dyy[i] = d1
    @inbounds dzz[i] = d2
    return nothing
end

@inline function calcStrainRates(k, dxx, dyy, dzz, vnew, vdov, vol_error)
    @inbounds begin
        vvdov = dxx[k] + dyy[k] + dzz[k]
        vdovthird = vvdov / 3.0
        vdov[k] = vvdov
        dxx[k] -= vdovthird
        dyy[k] -= vdovthird
        dzz[k] -= vdovthird
        if vnew[k] <= 0.0
            vol_error[1] = (k - 1) % Int32
        end
    end
    return nothing
end

@inline function calcMonotonicQGradientsForElems(i, xd, yd, zd, x, y, z, nodelist, volo, delv_eta, delx_eta,
                                                 delv_zeta, delx_zeta, delv_xi, delx_xi, vnew)
    nd = elem_nodes(nodelist, (i - 1) % Index_t)
    x0, x1, x2, x3, x4, x5, x6, x7 = load8(x, nd)
    y0, y1, y2, y3, y4, y5, y6, y7 = load8(y, nd)
    z0, z1, z2, z3, z4, z5, z6, z7 = load8(z, nd)
    xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7 = load8(xd, nd)
    yv0, yv1, yv2, yv3, yv4, yv5, yv6, yv7 = load8(yd, nd)
    zv0, zv1, zv2, zv3, zv4, zv5, zv6, zv7 = load8(zd, nd)

    @inbounds vol = volo[i] * vnew[i]
    norm = 1.0 / (vol + PTINY)

    dxj = -0.25 * ((x0 + x1 + x5 + x4) - (x3 + x2 + x6 + x7))
    dyj = -0.25 * ((y0 + y1 + y5 + y4) - (y3 + y2 + y6 + y7))
    dzj = -0.25 * ((z0 + z1 + z5 + z4) - (z3 + z2 + z6 + z7))

    dxi = 0.25 * ((x1 + x2 + x6 + x5) - (x0 + x3 + x7 + x4))
    dyi = 0.25 * ((y1 + y2 + y6 + y5) - (y0 + y3 + y7 + y4))
    dzi = 0.25 * ((z1 + z2 + z6 + z5) - (z0 + z3 + z7 + z4))

    dxk = 0.25 * ((x4 + x5 + x6 + x7) - (x0 + x1 + x2 + x3))
    dyk = 0.25 * ((y4 + y5 + y6 + y7) - (y0 + y1 + y2 + y3))
    dzk = 0.25 * ((z4 + z5 + z6 + z7) - (z0 + z1 + z2 + z3))

    # zeta: i cross j
    ax = dyi * dzj - dzi * dyj
    ay = dzi * dxj - dxi * dzj
    az = dxi * dyj - dyi * dxj
    @inbounds delx_zeta[i] = vol / csqrt(ax * ax + ay * ay + az * az + PTINY)
    ax *= norm; ay *= norm; az *= norm
    dxv = 0.25 * ((xv4 + xv5 + xv6 + xv7) - (xv0 + xv1 + xv2 + xv3))
    dyv = 0.25 * ((yv4 + yv5 + yv6 + yv7) - (yv0 + yv1 + yv2 + yv3))
    dzv = 0.25 * ((zv4 + zv5 + zv6 + zv7) - (zv0 + zv1 + zv2 + zv3))
    @inbounds delv_zeta[i] = ax * dxv + ay * dyv + az * dzv

    # xi: j cross k
    ax = dyj * dzk - dzj * dyk
    ay = dzj * dxk - dxj * dzk
    az = dxj * dyk - dyj * dxk
    @inbounds delx_xi[i] = vol / csqrt(ax * ax + ay * ay + az * az + PTINY)
    ax *= norm; ay *= norm; az *= norm
    dxv = 0.25 * ((xv1 + xv2 + xv6 + xv5) - (xv0 + xv3 + xv7 + xv4))
    dyv = 0.25 * ((yv1 + yv2 + yv6 + yv5) - (yv0 + yv3 + yv7 + yv4))
    dzv = 0.25 * ((zv1 + zv2 + zv6 + zv5) - (zv0 + zv3 + zv7 + zv4))
    @inbounds delv_xi[i] = ax * dxv + ay * dyv + az * dzv

    # eta: k cross i
    ax = dyk * dzi - dzk * dyi
    ay = dzk * dxi - dxk * dzi
    az = dxk * dyi - dyk * dxi
    @inbounds delx_eta[i] = vol / csqrt(ax * ax + ay * ay + az * az + PTINY)
    ax *= norm; ay *= norm; az *= norm
    dxv = -0.25 * ((xv0 + xv1 + xv5 + xv4) - (xv3 + xv2 + xv6 + xv7))
    dyv = -0.25 * ((yv0 + yv1 + yv5 + yv4) - (yv3 + yv2 + yv6 + yv7))
    dzv = -0.25 * ((zv0 + zv1 + zv5 + zv4) - (zv3 + zv2 + zv6 + zv7))
    @inbounds delv_eta[i] = ax * dxv + ay * dyv + az * dzv
    return nothing
end

# delvm/delvp of one direction from the boundary mask
@inline function bc_neighbor(bcMask, M, M_COMM, M_SYMM, M_FREE, delv, lm, i)
    c = bcMask & M
    @inbounds if c == M_COMM || c == 0
        return delv[lm[i] + 1]
    elseif c == M_SYMM
        return delv[i]
    else  # M_FREE, and the original's error default
        return 0.0
    end
end

@inline function limiter(delv, i, bcMask, Mm, Mm_COMM, Mm_SYMM, Mm_FREE, lm, Mp, Mp_COMM, Mp_SYMM, Mp_FREE, lp,
                         monoq_limiter_mult, monoq_max_slope)
    @inbounds norm = 1.0 / (delv[i] + PTINY)
    delvm = bc_neighbor(bcMask, Mm, Mm_COMM, Mm_SYMM, Mm_FREE, delv, lm, i)
    delvp = bc_neighbor(bcMask, Mp, Mp_COMM, Mp_SYMM, Mp_FREE, delv, lp, i)
    delvm = delvm * norm
    delvp = delvp * norm
    phi = .5 * (delvm + delvp)
    delvm *= monoq_limiter_mult
    delvp *= monoq_limiter_mult
    delvm < phi && (phi = delvm)
    delvp < phi && (phi = delvp)
    phi < 0.0 && (phi = 0.0)
    phi > monoq_max_slope && (phi = monoq_max_slope)
    return phi
end

@inline function calcMonotonicQForElems(i, elemBC, elemMass, ql, qq, vdov, volo, delv_eta, delx_eta,
                                        delv_zeta, delx_zeta, delv_xi, delx_xi, lxim, lxip, lzetam, lzetap,
                                        letap, letam, vnew, monoq_limiter_mult, monoq_max_slope,
                                        qlc_monoq, qqc_monoq)
    @inbounds bcMask = elemBC[i]
    phixi = limiter(delv_xi, i, bcMask, XI_M, XI_M_COMM, XI_M_SYMM, XI_M_FREE, lxim,
                    XI_P, XI_P_COMM, XI_P_SYMM, XI_P_FREE, lxip, monoq_limiter_mult, monoq_max_slope)
    phieta = limiter(delv_eta, i, bcMask, ETA_M, ETA_M_COMM, ETA_M_SYMM, ETA_M_FREE, letam,
                     ETA_P, ETA_P_COMM, ETA_P_SYMM, ETA_P_FREE, letap, monoq_limiter_mult, monoq_max_slope)
    phizeta = limiter(delv_zeta, i, bcMask, ZETA_M, ZETA_M_COMM, ZETA_M_SYMM, ZETA_M_FREE, lzetam,
                      ZETA_P, ZETA_P_COMM, ZETA_P_SYMM, ZETA_P_FREE, lzetap, monoq_limiter_mult, monoq_max_slope)

    @inbounds if vdov[i] > 0.0
        qlin = 0.0
        qquad = 0.0
    else
        delvxxi = delv_xi[i] * delx_xi[i]
        delvxeta = delv_eta[i] * delx_eta[i]
        delvxzeta = delv_zeta[i] * delx_zeta[i]
        delvxxi > 0.0 && (delvxxi = 0.0)
        delvxeta > 0.0 && (delvxeta = 0.0)
        delvxzeta > 0.0 && (delvxzeta = 0.0)

        rho = elemMass[i] / (volo[i] * vnew[i])

        qlin = -qlc_monoq * rho *
               (delvxxi * (1.0 - phixi) +
                delvxeta * (1.0 - phieta) +
                delvxzeta * (1.0 - phizeta))
        qquad = qqc_monoq * rho *
                (delvxxi * delvxxi * (1.0 - phixi * phixi) +
                 delvxeta * delvxeta * (1.0 - phieta * phieta) +
                 delvxzeta * delvxzeta * (1.0 - phizeta * phizeta))
    end
    @inbounds qq[i] = qquad
    @inbounds ql[i] = qlin
    return nothing
end

@inline function sound_speed(pbvc, e_new, vv, bvc, p_new, rho0)
    ssc = (pbvc * e_new + vv * vv * bvc * p_new) / rho0
    return ssc <= C1 ? C2 : csqrt(ssc)
end

@inline function applyMaterialPropertiesForElems(elem, ql, qq, delv, elemRep, elemElem, q, p, e, ss, v, vnewc,
                                                 e_cut, p_cut, q_cut, v_cut, eosvmax, eosvmin, pmin, emin, rho0)
    @inbounds rep = elemRep[elem]

    @inbounds if eosvmin != ZERO
        vnewc[elem] < eosvmin && (vnewc[elem] = eosvmin)
    end
    @inbounds if eosvmax != ZERO
        vnewc[elem] > eosvmax && (vnewc[elem] = eosvmax)
    end

    # unused result, kept as in the original
    @inbounds vc = v[elem]
    if eosvmin != ZERO
        vc < eosvmin && (vc = eosvmin)
    end
    if eosvmax != ZERO
        vc > eosvmax && (vc = eosvmax)
    end

    @inbounds begin
        vnewc_t = vnewc[elem]
        e_temp = e[elem]
        delv_temp = delv[elem]
        p_temp = p[elem]
        q_temp = q[elem]
        qq_temp = qq[elem]
        ql_temp = ql[elem]
    end

    p_new = ZERO; q_new = ZERO; e_new = ZERO; bvc = ZERO; pbvc = ZERO  # rep >= 1
    for j in Index_t(1):rep
        e_old = e_temp
        delvc = delv_temp
        p_old = p_temp
        q_old = q_temp
        qq_old = qq_temp
        ql_old = ql_temp

        compression = ONE / vnewc_t - ONE
        vchalf = vnewc_t - delvc * HALF
        compHalfStep = ONE / vchalf - ONE
        if vnewc_t <= eosvmin
            compHalfStep = compression
        end
        if vnewc_t >= eosvmax
            p_old = ZERO
            compression = ZERO
            compHalfStep = ZERO
        end
        work = ZERO

        e_new = e_old - HALF * delvc * (p_old + q_old) + HALF * work
        e_new < emin && (e_new = emin)

        bvc = C1S * (compHalfStep + ONE)
        pbvc = C1S

        pHalfStep = bvc * e_new
        abs(pHalfStep) < p_cut && (pHalfStep = ZERO)
        vnewc_t >= eosvmax && (pHalfStep = ZERO)
        pHalfStep < pmin && (pHalfStep = pmin)

        vhalf = ONE / (ONE + compHalfStep)

        if delvc > ZERO
            q_new = ZERO
        else
            ssc = sound_speed(pbvc, e_new, vhalf, bvc, pHalfStep, rho0)
            q_new = (ssc * ql_old + qq_old)
        end

        e_new = e_new + HALF * delvc * (THREE * (p_old + q_old) - FOUR * (pHalfStep + q_new))
        e_new += HALF * work
        abs(e_new) < e_cut && (e_new = ZERO)
        e_new < emin && (e_new = emin)

        bvc = C1S * (compression + ONE)
        pbvc = C1S

        p_new = bvc * e_new
        abs(p_new) < p_cut && (p_new = ZERO)
        vnewc_t >= eosvmax && (p_new = ZERO)
        p_new < pmin && (p_new = pmin)

        if delvc > ZERO
            q_tilde = ZERO
        else
            ssc = sound_speed(pbvc, e_new, vnewc_t, bvc, p_new, rho0)
            q_tilde = (ssc * ql_old + qq_old)
        end

        e_new = e_new - (SEVEN * (p_old + q_old) - EIGHT * (pHalfStep + q_new) + (p_new + q_tilde)) * delvc * SIXTH
        abs(e_new) < e_cut && (e_new = ZERO)
        e_new < emin && (e_new = emin)

        bvc = C1S * (compression + ONE)
        pbvc = C1S

        p_new = bvc * e_new
        abs(p_new) < p_cut && (p_new = ZERO)
        vnewc_t >= eosvmax && (p_new = ZERO)
        p_new < pmin && (p_new = pmin)
        if delvc <= ZERO
            ssc = sound_speed(pbvc, e_new, vnewc_t, bvc, p_new, rho0)
            q_new = (ssc * ql_old + qq_old)
            abs(q_new) < q_cut && (q_new = ZERO)
        end
    end

    @inbounds begin
        p[elem] = p_new
        e[elem] = e_new
        q[elem] = q_new
        ss[elem] = sound_speed(pbvc, e_new, vnewc_t, bvc, p_new, rho0)
        abs(vnewc_t - ONE) < v_cut && (vnewc_t = ONE)
        v[elem] = vnewc_t
    end
    return nothing
end

#==================================== domain ===================================#

mutable struct Domain
    # node-centered
    x::Vector{Real_t}; y::Vector{Real_t}; z::Vector{Real_t}
    xd::Vector{Real_t}; yd::Vector{Real_t}; zd::Vector{Real_t}
    xdd::Vector{Real_t}; ydd::Vector{Real_t}; zdd::Vector{Real_t}
    fx::Vector{Real_t}; fy::Vector{Real_t}; fz::Vector{Real_t}
    nodalMass::Vector{Real_t}
    symmX::Vector{Index_t}; symmY::Vector{Index_t}; symmZ::Vector{Index_t}
    # regions
    numReg::Int; cost::Int
    regElemSize::Vector{Index_t}; regNumList::Vector{Index_t}; regElemlist::Vector{Vector{Index_t}}
    # element-centered
    nodelist::Vector{Index_t}
    lxim::Vector{Index_t}; lxip::Vector{Index_t}; letam::Vector{Index_t}; letap::Vector{Index_t}
    lzetam::Vector{Index_t}; lzetap::Vector{Index_t}; elemBC::Vector{Index_t}
    e::Vector{Real_t}; p::Vector{Real_t}; q::Vector{Real_t}; ql::Vector{Real_t}; qq::Vector{Real_t}
    v::Vector{Real_t}; volo::Vector{Real_t}; delv::Vector{Real_t}; vdov::Vector{Real_t}
    arealg::Vector{Real_t}; ss::Vector{Real_t}; elemMass::Vector{Real_t}
    elemRep::Vector{Index_t}; elemElem::Vector{Index_t}
    nodeElemStart::Vector{Index_t}; nodeElemCornerList::Vector{Index_t}
    # parameters
    e_cut::Real_t; p_cut::Real_t; q_cut::Real_t; v_cut::Real_t; u_cut::Real_t
    hgcoef::Real_t; ss4o3::Real_t; qstop::Real_t; monoq_max_slope::Real_t; monoq_limiter_mult::Real_t
    qlc_monoq::Real_t; qqc_monoq::Real_t; qqc::Real_t; eosvmax::Real_t; eosvmin::Real_t
    pmin::Real_t; emin::Real_t; dvovmax::Real_t; refdens::Real_t
    # state
    dtcourant::Real_t; dthydro::Real_t; cycle::Int32; dtfixed::Real_t; time::Real_t; deltatime::Real_t
    deltatimemultlb::Real_t; deltatimemultub::Real_t; dtmax::Real_t; stoptime::Real_t
    numRanks::Int; colLoc::Int; rowLoc::Int; planeLoc::Int; tp::Int
    sizeX::Int; sizeY::Int; sizeZ::Int; numElem::Int; numNode::Int
    rowMin::Int; rowMax::Int; colMin::Int; colMax::Int; planeMin::Int; planeMax::Int
    Domain() = new()
end

function Domain(numRanks, colLoc, rowLoc, planeLoc, nx, tp, nr, balance, cost)
    d = Domain()
    d.e_cut = 1.0e-7; d.p_cut = 1.0e-7; d.q_cut = 1.0e-7; d.v_cut = 1.0e-10; d.u_cut = 1.0e-7
    d.hgcoef = 3.0; d.ss4o3 = 4.0 / 3.0; d.qstop = 1.0e+12; d.monoq_max_slope = 1.0
    d.monoq_limiter_mult = 2.0; d.qlc_monoq = 0.5; d.qqc_monoq = 2.0 / 3.0; d.qqc = 2.0
    d.eosvmax = 1.0e+9; d.eosvmin = 1.0e-9; d.pmin = 0.0; d.emin = -1.0e+15; d.dvovmax = 0.1
    d.refdens = 1.0

    edgeElems = nx
    edgeNodes = edgeElems + 1
    d.cost = cost
    d.tp = tp
    d.numRanks = numRanks
    d.colLoc = colLoc; d.rowLoc = rowLoc; d.planeLoc = planeLoc
    d.sizeX = d.sizeY = d.sizeZ = edgeElems
    numElem = d.numElem = edgeElems * edgeElems * edgeElems
    numNode = d.numNode = edgeNodes * edgeNodes * edgeNodes

    d.regNumList = zeros(Index_t, numElem)

    # AllocateElemPersistent (std::vector::resize zero-fills)
    d.nodelist = zeros(Index_t, 8 * numElem)
    d.lxim, d.lxip, d.letam, d.letap, d.lzetam, d.lzetap, d.elemBC =
        (zeros(Index_t, numElem) for _ in 1:7)
    d.e, d.p, d.q, d.ql, d.qq, d.v, d.volo, d.delv, d.vdov, d.arealg, d.ss, d.elemMass =
        (zeros(Real_t, numElem) for _ in 1:12)
    d.elemRep = zeros(Index_t, numElem); d.elemElem = zeros(Index_t, numElem)

    # AllocateNodePersistent
    d.x, d.y, d.z, d.xd, d.yd, d.zd, d.xdd, d.ydd, d.zdd, d.fx, d.fy, d.fz, d.nodalMass =
        (zeros(Real_t, numNode) for _ in 1:13)

    SetupCommBuffers!(d, edgeNodes)

    fill!(d.v, 1.0)  # v initializes to 1.0, other fields to 0.0

    BuildMesh!(d, nx, edgeNodes, edgeElems)
    SetupThreadSupportStructures!(d)
    CreateRegionIndexSets!(d, nr, balance)
    SetupSymmetryPlanes!(d, edgeNodes)
    SetupElementConnectivities!(d, edgeElems)
    SetupBoundaryConditions!(d, edgeElems)

    d.dtfixed = -1.0e-6
    d.stoptime = 1.0e-2
    d.deltatimemultlb = 1.1
    d.deltatimemultub = 1.2
    d.dtcourant = 1.0e+20
    d.dthydro = 1.0e+20
    d.dtmax = 1.0e-2
    d.time = 0.0
    d.cycle = 0

    for i in 0:numElem-1
        nd = ntuple(j -> d.nodelist[8 * i + j], Val(8))
        volume = CalcElemVolume(load8(d.x, nd), load8(d.y, nd), load8(d.z, nd))
        d.volo[i + 1] = volume
        d.elemMass[i + 1] = volume
        for j in 1:8
            d.nodalMass[nd[j] + 1] += volume / 8.0
        end
    end

    ebase = 3.948746e+7
    scale = (nx * d.tp) / 45.0
    einit = ebase * scale * scale * scale
    if d.rowLoc + d.colLoc + d.planeLoc == 0
        d.e[1] = einit
    end
    d.deltatime = (0.5 * host_cbrt(d.volo[1])) / sqrt(2.0 * einit)
    return d
end

function BuildMesh!(d::Domain, nx, edgeNodes, edgeElems)
    meshEdgeElems = d.tp * nx
    nidx = 0
    tz = 1.125 * Real_t(d.planeLoc * nx) / Real_t(meshEdgeElems)
    for plane in 0:edgeNodes-1
        ty = 1.125 * Real_t(d.rowLoc * nx) / Real_t(meshEdgeElems)
        for row in 0:edgeNodes-1
            tx = 1.125 * Real_t(d.colLoc * nx) / Real_t(meshEdgeElems)
            for col in 0:edgeNodes-1
                d.x[nidx + 1] = tx
                d.y[nidx + 1] = ty
                d.z[nidx + 1] = tz
                nidx += 1
                tx = 1.125 * Real_t(d.colLoc * nx + col + 1) / Real_t(meshEdgeElems)
            end
            ty = 1.125 * Real_t(d.rowLoc * nx + row + 1) / Real_t(meshEdgeElems)
        end
        tz = 1.125 * Real_t(d.planeLoc * nx + plane + 1) / Real_t(meshEdgeElems)
    end

    zidx = 0
    nidx = 0
    for plane in 0:edgeElems-1, row in 0:edgeElems-1
        for col in 0:edgeElems-1
            b = 8 * zidx
            nl = d.nodelist
            nl[b + 1] = nidx
            nl[b + 2] = nidx + 1
            nl[b + 3] = nidx + edgeNodes + 1
            nl[b + 4] = nidx + edgeNodes
            nl[b + 5] = nidx + edgeNodes * edgeNodes
            nl[b + 6] = nidx + edgeNodes * edgeNodes + 1
            nl[b + 7] = nidx + edgeNodes * edgeNodes + edgeNodes + 1
            nl[b + 8] = nidx + edgeNodes * edgeNodes + edgeNodes
            zidx += 1
            nidx += 1
        end
        nidx += 1
        row == edgeElems - 1 && (nidx += edgeNodes)
    end
end

function SetupThreadSupportStructures!(d::Domain)
    # NT = 2 > 1: node-centered indexing of elements
    numNode, numElem = d.numNode, d.numElem
    nodeElemCount = zeros(Index_t, numNode)
    for i in 0:numElem-1, j in 1:8
        nodeElemCount[d.nodelist[8 * i + j] + 1] += 1
    end
    d.nodeElemStart = zeros(Index_t, numNode + 1)
    for i in 1:numNode
        d.nodeElemStart[i + 1] = d.nodeElemStart[i] + nodeElemCount[i]
    end
    d.nodeElemCornerList = zeros(Index_t, d.nodeElemStart[numNode + 1])
    fill!(nodeElemCount, 0)
    for i in 0:numElem-1, j in 0:7
        m = d.nodelist[8 * i + j + 1]
        k = i * 8 + j
        offset = d.nodeElemStart[m + 1] + nodeElemCount[m + 1]
        d.nodeElemCornerList[offset + 1] = k
        nodeElemCount[m + 1] += 1
    end
    for clv in d.nodeElemCornerList
        if clv < 0 || clv > numElem * 8
            println(stderr, "AllocateNodeElemIndexes(): nodeElemCornerList entry out of range!")
            exit(-1)
        end
    end
end

const CACHE_COHERENCE_PAD_REAL = 128 ÷ sizeof(Real_t)

function SetupCommBuffers!(d::Domain, edgeNodes)
    d.rowMin = d.rowLoc == 0 ? 0 : 1
    d.rowMax = d.rowLoc == d.tp - 1 ? 0 : 1
    d.colMin = d.colLoc == 0 ? 0 : 1
    d.colMax = d.colLoc == d.tp - 1 ? 0 : 1
    d.planeMin = d.planeLoc == 0 ? 0 : 1
    d.planeMax = d.planeLoc == d.tp - 1 ? 0 : 1
    d.symmX = d.colLoc == 0 ? zeros(Index_t, edgeNodes * edgeNodes) : Index_t[]
    d.symmY = d.rowLoc == 0 ? zeros(Index_t, edgeNodes * edgeNodes) : Index_t[]
    d.symmZ = d.planeLoc == 0 ? zeros(Index_t, edgeNodes * edgeNodes) : Index_t[]
end

function CreateRegionIndexSets!(d::Domain, nr, balance)
    g = CRand(0)
    myRank = 0
    d.numReg = nr
    d.regElemSize = zeros(Index_t, nr)
    nextIndex = 0
    numElem = d.numElem
    if nr == 1
        while nextIndex < numElem
            d.regNumList[nextIndex + 1] = 1
            nextIndex += 1
        end
        d.regElemSize[1] = 0
    else
        lastReg = -1
        costDenominator = Int32(0)
        regBinEnd = zeros(Int32, nr)
        for i in 0:nr-1
            d.regElemSize[i + 1] = 0
            costDenominator = unsafe_trunc(Int32, costDenominator + Float64(i + 1)^balance)  # int += pow()
            regBinEnd[i + 1] = costDenominator
        end
        while nextIndex < numElem
            regionVar = crand(g) % costDenominator
            i = 0
            while regionVar >= regBinEnd[i + 1]
                i += 1
            end
            regionNum = ((i + myRank) % nr) + 1
            while regionNum == lastReg
                regionVar = crand(g) % costDenominator
                i = 0
                while regionVar >= regBinEnd[i + 1]
                    i += 1
                end
                regionNum = ((i + myRank) % nr) + 1
            end
            binSize = crand(g) % 1000
            elements = if binSize < 773
                crand(g) % 15 + 1
            elseif binSize < 937
                crand(g) % 16 + 16
            elseif binSize < 970
                crand(g) % 32 + 32
            elseif binSize < 974
                crand(g) % 64 + 64
            elseif binSize < 978
                crand(g) % 128 + 128
            elseif binSize < 981
                crand(g) % 256 + 256
            else
                crand(g) % 1537 + 512
            end
            runto = elements + nextIndex
            while nextIndex < runto && nextIndex < numElem
                d.regNumList[nextIndex + 1] = regionNum
                nextIndex += 1
            end
            lastReg = regionNum
        end
    end
    for i in 1:numElem
        d.regElemSize[d.regNumList[i]] += 1
    end
    d.regElemlist = [zeros(Index_t, d.regElemSize[r]) for r in 1:nr]
    fill!(d.regElemSize, 0)
    for i in 0:numElem-1
        r = d.regNumList[i + 1]
        d.regElemSize[r] += 1
        d.regElemlist[r][d.regElemSize[r]] = i
    end
end

function SetupSymmetryPlanes!(d::Domain, edgeNodes)
    nidx = 0
    for i in 0:edgeNodes-1
        planeInc = i * edgeNodes * edgeNodes
        rowInc = i * edgeNodes
        for j in 0:edgeNodes-1
            d.planeLoc == 0 && (d.symmZ[nidx + 1] = rowInc + j)
            d.rowLoc == 0 && (d.symmY[nidx + 1] = planeInc + j)
            d.colLoc == 0 && (d.symmX[nidx + 1] = planeInc + j * edgeNodes)
            nidx += 1
        end
    end
end

function SetupElementConnectivities!(d::Domain, edgeElems)
    numElem = d.numElem
    d.lxim[1] = 0
    for i in 1:numElem-1
        d.lxim[i + 1] = i - 1
        d.lxip[i] = i
    end
    d.lxip[numElem] = numElem - 1
    for i in 0:edgeElems-1
        d.letam[i + 1] = i
        d.letap[numElem - edgeElems + i + 1] = numElem - edgeElems + i
    end
    for i in edgeElems:numElem-1
        d.letam[i + 1] = i - edgeElems
        d.letap[i - edgeElems + 1] = i
    end
    for i in 0:edgeElems*edgeElems-1
        d.lzetam[i + 1] = i
        d.lzetap[numElem - edgeElems * edgeElems + i + 1] = numElem - edgeElems * edgeElems + i
    end
    for i in edgeElems*edgeElems:numElem-1
        d.lzetam[i + 1] = i - edgeElems * edgeElems
        d.lzetap[i - edgeElems * edgeElems + 1] = i
    end
end

function SetupBoundaryConditions!(d::Domain, edgeElems)
    numElem = d.numElem
    fill!(d.elemBC, 0)
    ghostIdx = fill(typemin(Int32), 6)
    pidx = numElem
    if d.planeMin != 0
        ghostIdx[1] = pidx; pidx += d.sizeX * d.sizeY
    end
    if d.planeMax != 0
        ghostIdx[2] = pidx; pidx += d.sizeX * d.sizeY
    end
    if d.rowMin != 0
        ghostIdx[3] = pidx; pidx += d.sizeX * d.sizeZ
    end
    if d.rowMax != 0
        ghostIdx[4] = pidx; pidx += d.sizeX * d.sizeZ
    end
    if d.colMin != 0
        ghostIdx[5] = pidx; pidx += d.sizeY * d.sizeZ
    end
    if d.colMax != 0
        ghostIdx[6] = pidx
    end
    bc, ee = d.elemBC, edgeElems
    for i in 0:ee-1
        planeInc = i * ee * ee
        rowInc = i * ee
        for j in 0:ee-1
            if d.planeLoc == 0
                bc[rowInc + j + 1] |= ZETA_M_SYMM
            else
                bc[rowInc + j + 1] |= ZETA_M_COMM
                d.lzetam[rowInc + j + 1] = ghostIdx[1] + rowInc + j
            end
            if d.planeLoc == d.tp - 1
                bc[rowInc + j + numElem - ee * ee + 1] |= ZETA_P_FREE
            else
                bc[rowInc + j + numElem - ee * ee + 1] |= ZETA_P_COMM
                d.lzetap[rowInc + j + numElem - ee * ee + 1] = ghostIdx[2] + rowInc + j
            end
            if d.rowLoc == 0
                bc[planeInc + j + 1] |= ETA_M_SYMM
            else
                bc[planeInc + j + 1] |= ETA_M_COMM
                d.letam[planeInc + j + 1] = ghostIdx[3] + rowInc + j
            end
            if d.rowLoc == d.tp - 1
                bc[planeInc + j + ee * ee - ee + 1] |= ETA_P_FREE
            else
                bc[planeInc + j + ee * ee - ee + 1] |= ETA_P_COMM
                d.letap[planeInc + j + ee * ee - ee + 1] = ghostIdx[4] + rowInc + j
            end
            if d.colLoc == 0
                bc[planeInc + j * ee + 1] |= XI_M_SYMM
            else
                bc[planeInc + j * ee + 1] |= XI_M_COMM
                d.lxim[planeInc + j * ee + 1] = ghostIdx[5] + rowInc + j
            end
            if d.colLoc == d.tp - 1
                bc[planeInc + j * ee + ee - 1 + 1] |= XI_P_FREE
            else
                bc[planeInc + j * ee + ee - 1 + 1] |= XI_P_COMM
                d.lxip[planeInc + j * ee + ee - 1 + 1] = ghostIdx[6] + rowInc + j
            end
        end
    end
end

function InitMeshDecomp(numRanks, myRank)
    testProcs = trunc(Int32, cbrt(Float64(numRanks)) + 0.5)
    if testProcs * testProcs * testProcs != numRanks
        println("Num processors must be a cube of an integer (1, 8, 27, ...)")
        exit(-1)
    end
    dx = dy = dz = testProcs
    if dx * dy * dz != numRanks
        println("error -- must have as many domains as procs")
        exit(-1)
    end
    remainder = dx * dy * dz % numRanks
    myDom = myRank < remainder ? myRank * (1 + (dx * dy * dz ÷ numRanks)) :
            remainder * (1 + (dx * dy * dz ÷ numRanks)) + (myRank - remainder) * (dx * dy * dz ÷ numRanks)
    return myDom % dx, (myDom ÷ dx) % dy, myDom ÷ (dx * dy), testProcs
end

#================================ host routines ================================#

function TimeIncrement(d::Domain)
    targetdt = d.stoptime - d.time
    if d.dtfixed <= 0.0 && d.cycle != 0
        olddt = d.deltatime
        gnewdt = 1.0e+20
        if d.dtcourant < gnewdt
            gnewdt = d.dtcourant / 2.0
        end
        if d.dthydro < gnewdt
            gnewdt = d.dthydro * 2.0 / 3.0
        end
        newdt = gnewdt
        ratio = newdt / olddt
        if ratio >= 1.0
            if ratio < d.deltatimemultlb
                newdt = olddt
            elseif ratio > d.deltatimemultub
                newdt = olddt * d.deltatimemultub
            end
        end
        if newdt > d.dtmax
            newdt = d.dtmax
        end
        d.deltatime = newdt
    end
    if targetdt > d.deltatime && targetdt < (4.0 * d.deltatime / 3.0)
        targetdt = 2.0 * d.deltatime / 3.0
    end
    if targetdt < d.deltatime
        d.deltatime = targetdt
    end
    d.time += d.deltatime
    d.cycle += 1
end

# The original runs the element loop NT times serially, carrying the minimum.
function CalcCourantConstraintForElems(ss, vdov, arealg, regElemlist, qqc, dtcourant)
    per_thread_dt = zeros(Real_t, NT)
    per_thread_elem = zeros(Index_t, NT)
    qqc2 = 64.0 * qqc * qqc
    dtcourant_tmp = dtcourant
    courant_elem = Index_t(-1)
    for thread_num in 1:NT
        @inbounds for indx in regElemlist
            dtf = ss[indx + 1] * ss[indx + 1]
            if vdov[indx + 1] < 0.0
                dtf = dtf + qqc2 * arealg[indx + 1] * arealg[indx + 1] * vdov[indx + 1] * vdov[indx + 1]
            end
            dtf = sqrt(dtf)
            dtf = arealg[indx + 1] / dtf
            if vdov[indx + 1] != 0.0
                if dtf < dtcourant_tmp
                    dtcourant_tmp = dtf
                    courant_elem = indx
                end
            end
        end
        per_thread_dt[thread_num] = dtcourant_tmp
        per_thread_elem[thread_num] = courant_elem
    end
    for i in 2:NT
        if per_thread_dt[i] < per_thread_dt[1]
            per_thread_dt[1] = per_thread_dt[i]
            per_thread_elem[1] = per_thread_elem[i]
        end
    end
    return per_thread_elem[1] != -1 ? per_thread_dt[1] : dtcourant
end

function CalcHydroConstraintForElems(vdov, regElemlist, dvovmax, dthydro)
    per_thread_dt = zeros(Real_t, NT)
    per_thread_elem = zeros(Index_t, NT)
    dthydro_tmp = dthydro
    hydro_elem = Index_t(-1)
    for thread_num in 1:NT
        @inbounds for indx in regElemlist
            if vdov[indx + 1] != 0.0
                dtdvov = dvovmax / (abs(vdov[indx + 1]) + 1.e-20)
                if dthydro_tmp > dtdvov
                    dthydro_tmp = dtdvov
                    hydro_elem = indx
                end
            end
        end
        per_thread_dt[thread_num] = dthydro_tmp
        per_thread_elem[thread_num] = hydro_elem
    end
    for i in 2:NT
        if per_thread_dt[i] < per_thread_dt[1]
            per_thread_dt[1] = per_thread_dt[i]
            per_thread_elem[1] = per_thread_elem[i]
        end
    end
    return per_thread_elem[1] != -1 ? per_thread_dt[1] : dthydro
end

function CalcTimeConstraintsForElems(d::Domain)
    d.dtcourant = 1.0e+20
    d.dthydro = 1.0e+20
    for r in 1:d.numReg
        d.dtcourant = CalcCourantConstraintForElems(d.ss, d.vdov, d.arealg, d.regElemlist[r], d.qqc, d.dtcourant)
        d.dthydro = CalcHydroConstraintForElems(d.vdov, d.regElemlist[r], d.dvovmax, d.dthydro)
    end
end

#=============================== options / output ==============================#

mutable struct CmdLineOpts
    its::Int32; nx::Int32; numReg::Int32; numFiles::Int32; showProg::Int32; quiet::Int32
    viz::Int32; cost::Int32; balance::Int32; iteration_cap::Int32
end

function PrintCommandLineOptions(execname)
    @printf("Usage: %s [opts]\n", execname)
    println(" where [opts] is one or more of:")
    println(" -q              : quiet mode - suppress all stdout")
    println(" -i <iterations> : number of cycles to run")
    println(" -s <size>       : length of cube mesh along side")
    println(" -r <numregions> : Number of distinct regions (def: 11)")
    println(" -b <balance>    : Load balance between regions of a domain (def: 1)")
    println(" -c <cost>       : Extra cost of more expensive regions (def: 1)")
    println(" -f <numfiles>   : Number of files to split viz dump into (def: (np+10)/9)")
    println(" -p              : Print out progress")
    println(" -v              : Output viz file (requires compiling with -DVIZ_MESH")
    println(" -h              : This message")
    print("\n\n")
end

function ParseError(message)
    println(message)
    exit(-1)
end

function ParseCommandLineOptions(args, opts::CmdLineOpts)
    int_arg(i, name) = begin
        i + 1 > length(args) && ParseError("Missing integer argument to $name")
        v = tryparse(Int32, args[i + 1])
        v === nothing && ParseError("Parse Error on option $name integer value required after argument\n")
        v
    end
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-i"
            opts.its = int_arg(i, "-i"); i += 2
        elseif a == "-s"
            opts.nx = int_arg(i, "-s"); i += 2
        elseif a == "-r"
            opts.numReg = int_arg(i, "-r"); i += 2
        elseif a == "-f"
            opts.numFiles = int_arg(i, "-f"); i += 2
        elseif a == "-p"
            opts.showProg = 1; i += 1
        elseif a == "-q"
            opts.quiet = 1; i += 1
        elseif a == "-b"
            opts.balance = int_arg(i, "-b"); i += 2
        elseif a == "-c"
            opts.cost = int_arg(i, "-c"); i += 2
        elseif a == "-v"
            ParseError("Use of -v requires compiling with -DVIZ_MESH\n")  # VIZ_MESH is not defined
        elseif a == "-z"
            v = i + 1 <= length(args) ? tryparse(Int32, args[i + 1]) : nothing
            v !== nothing && (opts.iteration_cap = v)
            i += 2
        elseif a == "-h"
            PrintCommandLineOptions(PROGRAM_FILE)
            exit(0)
        else
            PrintCommandLineOptions(PROGRAM_FILE)
            ParseError("ERROR: Unknown command line argument: $a\n")
        end
    end
end

function VerifyAndWriteFinalOutput(elapsed_time, d::Domain, nx, numRanks)
    grindTime1 = ((elapsed_time * 1e6) / d.cycle) / (nx * nx * nx)
    grindTime2 = ((elapsed_time * 1e6) / d.cycle) / (nx * nx * nx * numRanks)
    ElemId = 0
    println("Run completed:  ")
    @printf("   Problem size        =  %d \n", nx)
    @printf("   MPI tasks           =  %d \n", numRanks)
    @printf("   Iteration count     =  %d \n", d.cycle)
    @printf("   Final Origin Energy = %12.6e \n", d.e[ElemId + 1])

    MaxAbsDiff = 0.0
    TotalAbsDiff = 0.0
    MaxRelDiff = 0.0
    for j in 0:nx-1, k in j+1:nx-1
        AbsDiff = abs(d.e[j * nx + k + 1] - d.e[k * nx + j + 1])
        TotalAbsDiff += AbsDiff
        MaxAbsDiff < AbsDiff && (MaxAbsDiff = AbsDiff)
        RelDiff = AbsDiff / d.e[k * nx + j + 1]
        MaxRelDiff < RelDiff && (MaxRelDiff = RelDiff)
    end

    println("   Testing Plane 0 of Energy Array on rank 0:")
    @printf("        MaxAbsDiff   = %12.6e\n", MaxAbsDiff)
    @printf("        TotalAbsDiff = %12.6e\n", TotalAbsDiff)
    @printf("        MaxRelDiff   = %12.6e\n\n", MaxRelDiff)

    @printf("\nElapsed time         = %10.2f (s)\n", elapsed_time)
    @printf("Grind time (us/z/c)  = %10.8g (per dom)  (%10.8g overall)\n", grindTime1, grindTime2)
    @printf("FOM                  = %10.8g (z/s)\n\n", 1000.0 / grindTime2)
end

#==================================== driver ===================================#

dev(a) = JACC.array(a)  # cudaMalloc + cudaMemcpy

launch(n, f, args...) =
    JACC.parallel_for(range = n, f = f, args = args, threads = THREADS, sync = false, shmem_size = 0)

# Everything the original times: from the elemRep setup after the Domain
# constructor to the final copy of e. Returns the elapsed seconds.
function run_simulation(locDom::Domain, opts::CmdLineOpts, verify::Bool)
    myRank = 0
    start = time_ns()

    k = 0
    for r in 0:locDom.numReg-1
        numElemReg = locDom.regElemSize[r + 1]
        regElemList = locDom.regElemlist[r + 1]
        rep = if r < locDom.numReg ÷ 2
            1
        elseif r < (locDom.numReg - (locDom.numReg + 15) ÷ 20)
            1 + locDom.cost
        else
            10 * (1 + locDom.cost)
        end
        for e in 1:numElemReg
            locDom.elemRep[regElemList[e] + 1] = rep
            locDom.elemElem[k + 1] = regElemList[e]
            k += 1
        end
    end

    numNode = locDom.numNode
    numElem = locDom.numElem
    numElem8 = numElem * 8

    @printf("numNode=%d numElem=%d\n", numNode, numElem)
    verify && @assert numElem > 0

    d_x = dev(locDom.x); d_y = dev(locDom.y); d_z = dev(locDom.z)
    d_fx = dev(locDom.fx); d_fy = dev(locDom.fy); d_fz = dev(locDom.fz)
    d_xd = dev(locDom.xd); d_yd = dev(locDom.yd); d_zd = dev(locDom.zd)
    d_xdd = dev(locDom.xdd); d_ydd = dev(locDom.ydd); d_zdd = dev(locDom.zdd)
    d_nodelist = dev(locDom.nodelist)

    d_determ = JACC.array(Real_t, numElem)
    d_fx_elem = JACC.array(Real_t, numElem8); d_fy_elem = JACC.array(Real_t, numElem8)
    d_fz_elem = JACC.array(Real_t, numElem8)
    d_dvdx = JACC.array(Real_t, numElem8); d_dvdy = JACC.array(Real_t, numElem8)
    d_dvdz = JACC.array(Real_t, numElem8)
    d_x8n = JACC.array(Real_t, numElem8); d_y8n = JACC.array(Real_t, numElem8)
    d_z8n = JACC.array(Real_t, numElem8)
    d_sigxx = JACC.array(Real_t, numElem); d_sigyy = JACC.array(Real_t, numElem)
    d_sigzz = JACC.array(Real_t, numElem)
    d_delv_xi = JACC.array(Real_t, numElem); d_delx_xi = JACC.array(Real_t, numElem)
    d_delv_eta = JACC.array(Real_t, numElem); d_delx_eta = JACC.array(Real_t, numElem)
    d_delv_zeta = JACC.array(Real_t, numElem); d_delx_zeta = JACC.array(Real_t, numElem)
    d_vol_error = JACC.array(Int32, 1)

    d_nodeElemStart = dev(locDom.nodeElemStart)
    d_nodeElemCornerList = dev(locDom.nodeElemCornerList)

    d_ss = dev(locDom.ss); d_elemMass = dev(locDom.elemMass); d_nodalMass = dev(locDom.nodalMass)
    d_p = dev(locDom.p); d_q = dev(locDom.q); d_volo = dev(locDom.volo)

    numNodeBC = (locDom.sizeX + 1) * (locDom.sizeX + 1)
    d_symmX = isempty(locDom.symmX) ? JACC.array(Index_t, numNodeBC) : dev(locDom.symmX)
    d_symmY = isempty(locDom.symmY) ? JACC.array(Index_t, numNodeBC) : dev(locDom.symmY)
    d_symmZ = isempty(locDom.symmZ) ? JACC.array(Index_t, numNodeBC) : dev(locDom.symmZ)

    d_vdov = dev(locDom.vdov); d_delv = dev(locDom.delv); d_arealg = dev(locDom.arealg)
    d_vnew = JACC.array(Real_t, numElem)
    d_lzetam = dev(locDom.lzetam); d_lzetap = dev(locDom.lzetap)
    d_letap = dev(locDom.letap); d_letam = dev(locDom.letam)
    d_lxip = dev(locDom.lxip); d_lxim = dev(locDom.lxim)
    d_elemBC = dev(locDom.elemBC)
    d_ql = JACC.array(Real_t, numElem); d_qq = JACC.array(Real_t, numElem)
    d_e = dev(locDom.e)
    d_elemRep = dev(locDom.elemRep); d_elemElem = dev(locDom.elemElem)
    d_v = dev(locDom.v)

    determ = Vector{Real_t}(undef, numElem)

    # AllocateStrains: zero-filled host vectors copied to the device
    d_dxx = dev(zeros(Real_t, numElem)); d_dyy = dev(zeros(Real_t, numElem))
    d_dzz = dev(zeros(Real_t, numElem))

    vol_error = Int32[-1]

    while locDom.time < locDom.stoptime && locDom.cycle < opts.its
        TimeIncrement(locDom)
        deltaTime = locDom.deltatime
        u_cut = locDom.u_cut
        hgcoef = locDom.hgcoef

        launch(numElem, fill_sig, d_sigxx, d_sigyy, d_sigzz, d_p, d_q)
        launch(numElem, integrateStress, d_fx_elem, d_fy_elem, d_fz_elem, d_x, d_y, d_z, d_nodelist,
               d_sigxx, d_sigyy, d_sigzz, d_determ)
        launch(numNode, final_force, d_fx_elem, d_fy_elem, d_fz_elem, d_fx, d_fy, d_fz,
               d_nodeElemStart, d_nodeElemCornerList, Val(false))

        if verify
            copyto!(determ, d_determ)
            for k in 0:numElem-1
                if determ[k + 1] <= 0.0
                    @printf("determError: negative determ value @%d %f\n", k, determ[k + 1])
                end
            end
        end

        vol_error[1] = -1
        copyto!(d_vol_error, vol_error)

        launch(numElem, hgc, d_dvdx, d_dvdy, d_dvdz, d_x8n, d_y8n, d_z8n, d_determ, d_x, d_y, d_z,
               d_nodelist, d_volo, d_v, d_vol_error)

        if verify
            copyto!(vol_error, d_vol_error)
            if vol_error[1] >= 0
                println("VolumeError: negative volumn")
                exit(VolumeError)
            end
        end

        if hgcoef > 0.0
            launch(numElem, fb, d_dvdx, d_dvdy, d_dvdz, d_x8n, d_y8n, d_z8n, d_determ, d_xd, d_yd, d_zd,
                   d_ss, d_elemMass, d_nodelist, d_fx_elem, d_fy_elem, d_fz_elem, hgcoef)
            launch(numNode, final_force, d_fx_elem, d_fy_elem, d_fz_elem, d_fx, d_fy, d_fz,
                   d_nodeElemStart, d_nodeElemCornerList, Val(true))
        end

        launch(numNode, accelerationForNode, d_fx, d_fy, d_fz, d_nodalMass, d_xdd, d_ydd, d_zdd)

        s1 = Index_t(isempty(locDom.symmX))
        s2 = Index_t(isempty(locDom.symmY))
        s3 = Index_t(isempty(locDom.symmZ))
        launch(numNodeBC, applyAccelerationBoundaryConditionsForNodes, d_symmX, d_symmY, d_symmZ,
               d_xdd, d_ydd, d_zdd, s1, s2, s3)

        launch(numNode, calcVelocityForNodes, d_xd, d_yd, d_zd, d_xdd, d_ydd, d_zdd, deltaTime, u_cut)
        launch(numNode, calcPositionForNodes, d_x, d_y, d_z, d_xd, d_yd, d_zd, deltaTime)

        launch(numElem, calcKinematicsForElems, d_xd, d_yd, d_zd, d_x, d_y, d_z, d_nodelist, d_volo, d_v,
               d_delv, d_arealg, d_dxx, d_dyy, d_dzz, d_vnew, deltaTime)

        vol_error[1] = -1
        copyto!(d_vol_error, vol_error)

        launch(numElem, calcStrainRates, d_dxx, d_dyy, d_dzz, d_vnew, d_vdov, d_vol_error)

        if verify
            copyto!(vol_error, d_vol_error)
            vol_error[1] >= 0 && println("VolumeError: negative volumn")
        end

        copyto!(locDom.vdov, d_vdov)

        launch(numElem, calcMonotonicQGradientsForElems, d_xd, d_yd, d_zd, d_x, d_y, d_z, d_nodelist, d_volo,
               d_delv_eta, d_delx_eta, d_delv_zeta, d_delx_zeta, d_delv_xi, d_delx_xi, d_vnew)

        launch(numElem, calcMonotonicQForElems, d_elemBC, d_elemMass, d_ql, d_qq, d_vdov, d_volo,
               d_delv_eta, d_delx_eta, d_delv_zeta, d_delx_zeta, d_delv_xi, d_delx_xi,
               d_lxim, d_lxip, d_lzetam, d_lzetap, d_letap, d_letam, d_vnew,
               locDom.monoq_limiter_mult, locDom.monoq_max_slope, locDom.qlc_monoq, locDom.qqc_monoq)

        if verify
            # reads the host q, which the original never updates
            idx = -1
            for i in 1:numElem
                if locDom.q[i] > locDom.qstop
                    idx = i - 1
                    break
                end
            end
            idx >= 0 && println("QStopError")
        end

        launch(numElem, applyMaterialPropertiesForElems, d_ql, d_qq, d_delv, d_elemRep, d_elemElem,
               d_q, d_p, d_e, d_ss, d_v, d_vnew,
               locDom.e_cut, locDom.p_cut, locDom.q_cut, locDom.v_cut,
               locDom.eosvmax, locDom.eosvmin, locDom.pmin, locDom.emin, locDom.refdens)

        copyto!(locDom.arealg, d_arealg)
        copyto!(locDom.ss, d_ss)

        CalcTimeConstraintsForElems(locDom)

        if opts.showProg != 0 && opts.quiet == 0 && myRank == 0
            @printf("cycle = %d, time = %e, dt=%e\n", locDom.cycle, locDom.time, locDom.deltatime)
        end
        opts.iteration_cap == 1 && break
        opts.iteration_cap -= 1
    end

    copyto!(locDom.e, d_e)
    return (time_ns() - start) * 1e-9
end

function main(args)
    numRanks = 1
    myRank = 0
    opts = CmdLineOpts(9999999, 30, 11, (numRanks + 10) ÷ 9, 0, 0, 0, 1, 1, 0)
    ParseCommandLineOptions(args, opts)
    verify = get(ENV, "VERIFY", "no") == "yes"  # -DVERIFY is off in the Makefile

    if myRank == 0 && opts.quiet == 0
        @printf("Running problem size %d^3 per domain until completion\n", opts.nx)
        @printf("Num processors: %d\n", numRanks)
        @printf("Num threads (hardcoded): %d\n", NT)
        @printf("Total number of elements: %d\n\n", numRanks * opts.nx * opts.nx * opts.nx)
        println("To run other sizes, use -s <integer>.")
        println("To run a fixed number of iterations, use -i <integer>.")
        println("To run a more or less balanced region set, use -b <integer>.")
        println("To change the relative costs of regions, use -c <integer>.")
        println("To print out progress, use -p")
        println("To write an output file for VisIt, use -v")
        println("To only execute the first iteration, use -z (used when profiling: nvprof --metrics all)")
        print("See help (-h) for more options\n\n")
    end

    col, row, plane, side = InitMeshDecomp(numRanks, myRank)

    # untimed JIT warm-up: a 4^3 run of 2 cycles compiles every kernel and the
    # host routines (its output goes to devnull)
    wopts = CmdLineOpts(2, 4, opts.numReg, opts.numFiles, 0, 1, 0, opts.balance, opts.cost, 0)
    redirect_stdout(devnull) do
        run_simulation(Domain(numRanks, col, row, plane, 4, side, opts.numReg, opts.balance, opts.cost),
                       wopts, verify)
    end
    GC.gc()

    locDom = Domain(numRanks, col, row, plane, opts.nx, side, opts.numReg, opts.balance, opts.cost)

    elapsed_timeG = run_simulation(locDom, opts, verify)

    if myRank == 0 && opts.quiet == 0
        VerifyAndWriteFinalOutput(elapsed_timeG, locDom, opts.nx, numRanks)
    end
    return 0
end

main(ARGS)
