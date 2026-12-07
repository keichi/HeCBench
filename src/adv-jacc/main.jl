# adv: advection operator on hexahedral spectral elements with cubature
# (interpolate 8^3 -> 16^3, flux divergence, project back), double precision.
# Ported from adv-cuda. Usage: julia --project=../jacc-common main.jl N cubN numElements [nRepetitions]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const dfloat = Float64
const p_IJWID = 6
const p_JWID = 5
const p_Np = 512
const p_Nvgeo = 12
const p_RXID = 0
const p_RYID = 1
const p_RZID = 7
const p_SXID = 2
const p_SYID = 3
const p_SZID = 8
const p_TXID = 9
const p_TYID = 10
const p_TZID = 11
const p_cubNp = 4096
# The kernel and the reference hard-code these sizes whatever N and cubN are.
const Nq = 8
const cQ = 16

const I32 = Int32
@inline g(a, i) = @inbounds a[i]

# The CUDA kernel runs one 16x16 block per element and passes the sweeps
# through shared memory between __syncthreads. Without block cooperation,
# each data exchange between threads becomes a launch with global scratch:
#   interp1: U1[c][b][i] = sum_a I[a][i] U[c][b][a]           (r-sweep)
#   interp2: per (j, i) column, cU[k][j][i] for all k        (s-sweep, t-sweep)
#   flux:    per (j, i) column, the flux divergence at each k and its
#            t-projection tproj[c][j][i] (needed for j, i < 8 only)
#   project: per solution node, the s- and r-projections times IJW
# with each sum in the kernel's order (nvcc contracts them into FMAs).

@inline function interp1(t, cubInterpT, offset::Int32, U, U1, n1::Int32)
    e, r = divrem((t - 1) % I32, I32(1024))
    c, r2 = divrem(r, I32(128))
    b, i = divrem(r2, I32(16))
    id = e * I32(p_Np) + c * I32(64) + b * I32(8) + I32(1)
    U1v = 0.0; V1v = 0.0; W1v = 0.0
    for a in I32(0):I32(7)
        Iia = g(cubInterpT, a * I32(cQ) + i + I32(1))
        U1v = muladd(Iia, g(U, id + a), U1v)
        V1v = muladd(Iia, g(U, id + a + offset), V1v)
        W1v = muladd(Iia, g(U, id + a + I32(2) * offset), W1v)
    end
    o = e * I32(1024) + r + I32(1)
    @inbounds U1[o] = U1v
    @inbounds U1[o + n1] = V1v
    @inbounds U1[o + I32(2) * n1] = W1v
    return nothing
end

@inline function interp2(t, cubInterpT, U1, n1::Int32, cU, n2::Int32)
    e, r = divrem((t - 1) % I32, I32(256))
    j, i = divrem(r, I32(16))
    Base.Cartesian.@nexprs 16 k -> (rU_k = 0.0; rV_k = 0.0; rW_k = 0.0)
    for c in I32(0):I32(7)
        U2 = 0.0; V2 = 0.0; W2 = 0.0
        for b in I32(0):I32(7)
            Ijb = g(cubInterpT, b * I32(cQ) + j + I32(1))
            idx = e * I32(1024) + c * I32(128) + b * I32(16) + i + I32(1)
            U2 = muladd(Ijb, g(U1, idx), U2)
            V2 = muladd(Ijb, g(U1, idx + n1), V2)
            W2 = muladd(Ijb, g(U1, idx + I32(2) * n1), W2)
        end
        Base.Cartesian.@nexprs 16 k -> begin
            Ikc = g(cubInterpT, c * I32(cQ) + I32(k))
            rU_k = muladd(Ikc, U2, rU_k)
            rV_k = muladd(Ikc, V2, rV_k)
            rW_k = muladd(Ikc, W2, rW_k)
        end
    end
    o = e * I32(p_cubNp) + r + I32(1)
    Base.Cartesian.@nexprs 16 k -> begin
        @inbounds cU[o + I32((k - 1) * 256)] = rU_k
        @inbounds cU[o + I32((k - 1) * 256) + n2] = rV_k
        @inbounds cU[o + I32((k - 1) * 256) + I32(2) * n2] = rW_k
    end
    return nothing
end

@inline function flux(t, cubvgeo, cubD, cubInterpT, cU, n2::Int32, tproj, n3::Int32)
    e, r = divrem((t - 1) % I32, I32(256))
    # The 64 columns with j, i < 8 (which also project) come first, in two
    # whole warps; then the rest.
    if r < I32(64)
        j, i = r >> 3, r & I32(7)
    elseif r < I32(128)
        j, i = (r - I32(64)) >> 3, I32(8) + (r & I32(7))
    else
        j, i = I32(8) + ((r - I32(128)) >> 4), r & I32(15)
    end
    proj = r < I32(64)
    eb = e * I32(p_cubNp) + I32(1)
    col = eb + j * I32(16) + i
    Base.Cartesian.@nexprs 16 n -> begin
        Ud_n = g(cU, col + I32((n - 1) * 256))
        Vd_n = g(cU, col + I32((n - 1) * 256) + n2)
        Wd_n = g(cU, col + I32((n - 1) * 256) + I32(2) * n2)
    end
    Base.Cartesian.@nexprs 8 c -> (tU_c = 0.0; tV_c = 0.0; tW_c = 0.0)
    for k in I32(0):I32(15)
        Udr = 0.0; Vdr = 0.0; Wdr = 0.0
        Uds = 0.0; Vds = 0.0; Wds = 0.0
        Udt = 0.0; Vdt = 0.0; Wdt = 0.0
        kb = eb + k * I32(256)
        for n in I32(0):I32(15)
            Din = g(cubD, i * I32(cQ) + n + I32(1))
            x = kb + j * I32(16) + n
            Udr = muladd(Din, g(cU, x), Udr)
            Vdr = muladd(Din, g(cU, x + n2), Vdr)
            Wdr = muladd(Din, g(cU, x + I32(2) * n2), Wdr)
        end
        for n in I32(0):I32(15)
            Djn = g(cubD, j * I32(cQ) + n + I32(1))
            x = kb + n * I32(16) + i
            Uds = muladd(Djn, g(cU, x), Uds)
            Vds = muladd(Djn, g(cU, x + n2), Vds)
            Wds = muladd(Djn, g(cU, x + I32(2) * n2), Wds)
        end
        Base.Cartesian.@nexprs 16 n -> begin
            Dkn = g(cubD, k * I32(cQ) + I32(n))
            Udt = muladd(Dkn, Ud_n, Udt)
            Vdt = muladd(Dkn, Vd_n, Vdt)
            Wdt = muladd(Dkn, Wd_n, Wdt)
        end
        gid = e * I32(p_cubNp * p_Nvgeo) + k * I32(256) + j * I32(16) + i + I32(1)
        drdx = g(cubvgeo, gid + I32(p_RXID * p_cubNp))
        drdy = g(cubvgeo, gid + I32(p_RYID * p_cubNp))
        drdz = g(cubvgeo, gid + I32(p_RZID * p_cubNp))
        dsdx = g(cubvgeo, gid + I32(p_SXID * p_cubNp))
        dsdy = g(cubvgeo, gid + I32(p_SYID * p_cubNp))
        dsdz = g(cubvgeo, gid + I32(p_SZID * p_cubNp))
        dtdx = g(cubvgeo, gid + I32(p_TXID * p_cubNp))
        dtdy = g(cubvgeo, gid + I32(p_TYID * p_cubNp))
        dtdz = g(cubvgeo, gid + I32(p_TZID * p_cubNp))
        JW = g(cubvgeo, gid + I32(p_JWID * p_cubNp))
        x = kb + j * I32(16) + i
        Un = g(cU, x); Vn = g(cU, x + n2); Wn = g(cU, x + I32(2) * n2)
        Uhat = JW * muladd(Wn, drdz, muladd(Vn, drdy, Un * drdx))
        Vhat = JW * muladd(Wn, dsdz, muladd(Vn, dsdy, Un * dsdx))
        What = JW * muladd(Wn, dtdz, muladd(Vn, dtdy, Un * dtdx))
        rU = muladd(What, Udt, muladd(Vhat, Uds, Uhat * Udr))
        rV = muladd(What, Vdt, muladd(Vhat, Vds, Uhat * Vdr))
        rW = muladd(What, Wdt, muladd(Vhat, Wds, Uhat * Wdr))
        if proj
            Base.Cartesian.@nexprs 8 c -> begin
                Ikc = g(cubInterpT, I32((c - 1) * cQ) + k + I32(1))
                tU_c = muladd(Ikc, rU, tU_c)
                tV_c = muladd(Ikc, rV, tV_c)
                tW_c = muladd(Ikc, rW, tW_c)
            end
        end
    end
    if proj
        o = e * I32(p_Np) + j * I32(8) + i + I32(1)
        Base.Cartesian.@nexprs 8 c -> begin
            @inbounds tproj[o + I32((c - 1) * 64)] = tU_c
            @inbounds tproj[o + I32((c - 1) * 64) + n3] = tV_c
            @inbounds tproj[o + I32((c - 1) * 64) + I32(2) * n3] = tW_c
        end
    end
    return nothing
end

@inline function project(t, vgeo, cubInterpT, tproj, n3::Int32, offset::Int32, NU)
    e, r = divrem((t - 1) % I32, I32(p_Np))
    c, r2 = divrem(r, I32(64))
    j, i = divrem(r2, I32(8))
    cb = e * I32(p_Np) + c * I32(64) + I32(1)
    rhsU = 0.0; rhsV = 0.0; rhsW = 0.0
    for kk in I32(0):I32(7)
        sU = 0.0; sV = 0.0; sW = 0.0
        for k2 in I32(0):I32(7)
            Ijb = g(cubInterpT, j * I32(cQ) + k2 + I32(1))
            x = cb + k2 * I32(8) + kk
            sU = muladd(Ijb, g(tproj, x), sU)
            sV = muladd(Ijb, g(tproj, x + n3), sV)
            sW = muladd(Ijb, g(tproj, x + I32(2) * n3), sW)
        end
        Iia = g(cubInterpT, i * I32(cQ) + kk + I32(1))
        rhsU = muladd(Iia, sU, rhsU)
        rhsV = muladd(Iia, sV, rhsV)
        rhsW = muladd(Iia, sW, rhsW)
    end
    gid = e * I32(p_Np * p_Nvgeo) + r + I32(1)
    IJW = g(vgeo, gid + I32(p_IJWID * p_Np))
    id = e * I32(p_Np) + r + I32(1)
    @inbounds NU[id] = IJW * rhsU
    @inbounds NU[id + offset] = IJW * rhsV
    @inbounds NU[id + I32(2) * offset] = IJW * rhsW
    return nothing
end

function advCubatureHex3D(Nelements, vgeo, cubvgeo, cubD, cubInterpT, offset, U, NU, U1, cU, tproj)
    n1, n2, n3 = I32(1024 * Nelements), I32(p_cubNp * Nelements), I32(p_Np * Nelements)
    JACC.parallel_for(range = 1024 * Nelements, f = interp1, args = (cubInterpT, offset, U, U1, n1),
                      sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = 256 * Nelements, f = interp2, args = (cubInterpT, U1, n1, cU, n2),
                      sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = 256 * Nelements, f = flux, args = (cubvgeo, cubD, cubInterpT, cU, n2, tproj, n3),
                      sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = p_Np * Nelements, f = project, args = (vgeo, cubInterpT, tproj, n3, offset, NU),
                      sync = false, threads = 256, shmem_size = 0)
end

# reference.h, element by element (threaded over elements, which are independent)
function reference(Nelements, vgeo, cubvgeo, cubD, cubInterpT, offset, U, NU)
    cNp, cQ2, Nq2 = p_cubNp, cQ * cQ, Nq * Nq
    Threads.@threads for e in 0:(Nelements - 1)
        cf3 = (zeros(dfloat, cNp), zeros(dfloat, cNp), zeros(dfloat, cNp))
        rU, rV, rW = zeros(dfloat, cNp), zeros(dfloat, cNp), zeros(dfloat, cNp)
        tmp1 = zeros(dfloat, cQ^3)
        tmp2 = zeros(dfloat, cQ^3)
        for field in 0:2
            Uf = field * offset + e * p_Np  # 0-based offset into U
            cf = cf3[field + 1]
            for c in 0:(Nq - 1), j in 0:(Nq - 1), i in 0:(cQ - 1)
                val = 0.0
                for a in 0:(Nq - 1)
                    val += cubInterpT[a * cQ + i + 1] * U[Uf + c * Nq2 + j * Nq + a + 1]
                end
                tmp1[c * Nq * cQ + j * cQ + i + 1] = val
            end
            for c in 0:(Nq - 1), j in 0:(cQ - 1), i in 0:(cQ - 1)
                val = 0.0
                for b in 0:(Nq - 1)
                    val += cubInterpT[b * cQ + j + 1] * tmp1[c * Nq * cQ + b * cQ + i + 1]
                end
                tmp2[c * cQ2 + j * cQ + i + 1] = val
            end
            for k in 0:(cQ - 1), j in 0:(cQ - 1), i in 0:(cQ - 1)
                val = 0.0
                for c in 0:(Nq - 1)
                    val += cubInterpT[c * cQ + k + 1] * tmp2[c * cQ2 + j * cQ + i + 1]
                end
                cf[k * cQ2 + j * cQ + i + 1] = val
            end
        end
        cU, cV, cW = cf3

        for k in 0:(cQ - 1), j in 0:(cQ - 1), i in 0:(cQ - 1)
            Udr = Vdr = Wdr = 0.0
            for n in 0:(cQ - 1)
                Din = cubD[i * cQ + n + 1]
                x = k * cQ2 + j * cQ + n + 1
                Udr += Din * cU[x]; Vdr += Din * cV[x]; Wdr += Din * cW[x]
            end
            Uds = Vds = Wds = 0.0
            for n in 0:(cQ - 1)
                Djn = cubD[j * cQ + n + 1]
                x = k * cQ2 + n * cQ + i + 1
                Uds += Djn * cU[x]; Vds += Djn * cV[x]; Wds += Djn * cW[x]
            end
            Udt = Vdt = Wdt = 0.0
            for n in 0:(cQ - 1)
                Dkn = cubD[k * cQ + n + 1]
                x = n * cQ2 + j * cQ + i + 1
                Udt += Dkn * cU[x]; Vdt += Dkn * cV[x]; Wdt += Dkn * cW[x]
            end
            gid = e * p_cubNp * p_Nvgeo + k * cQ2 + j * cQ + i + 1
            drdx = cubvgeo[gid + p_RXID * p_cubNp]
            drdy = cubvgeo[gid + p_RYID * p_cubNp]
            drdz = cubvgeo[gid + p_RZID * p_cubNp]
            dsdx = cubvgeo[gid + p_SXID * p_cubNp]
            dsdy = cubvgeo[gid + p_SYID * p_cubNp]
            dsdz = cubvgeo[gid + p_SZID * p_cubNp]
            dtdx = cubvgeo[gid + p_TXID * p_cubNp]
            dtdy = cubvgeo[gid + p_TYID * p_cubNp]
            dtdz = cubvgeo[gid + p_TZID * p_cubNp]
            JW = cubvgeo[gid + p_JWID * p_cubNp]
            cidx = k * cQ2 + j * cQ + i + 1
            Un, Vn, Wn = cU[cidx], cV[cidx], cW[cidx]
            Uhat = JW * (Un * drdx + Vn * drdy + Wn * drdz)
            Vhat = JW * (Un * dsdx + Vn * dsdy + Wn * dsdz)
            What = JW * (Un * dtdx + Vn * dtdy + Wn * dtdz)
            rU[cidx] = Uhat * Udr + Vhat * Uds + What * Udt
            rV[cidx] = Uhat * Vdr + Vhat * Vds + What * Vdt
            rW[cidx] = Uhat * Wdr + Vhat * Wds + What * Wdt
        end

        t_projU, t_projV, t_projW = zeros(8, 8), zeros(8, 8), zeros(8, 8)  # [i + 1, j + 1]
        s_projU, s_projV, s_projW = zeros(8, 8), zeros(8, 8), zeros(8, 8)
        for c in 0:(Nq - 1)
            for j in 0:7, i in 0:7
                vU = vV = vW = 0.0
                for k in 0:(cQ - 1)
                    Ikc = cubInterpT[c * cQ + k + 1]
                    x = k * cQ2 + j * cQ + i + 1
                    vU += Ikc * rU[x]; vV += Ikc * rV[x]; vW += Ikc * rW[x]
                end
                t_projU[i + 1, j + 1] = vU; t_projV[i + 1, j + 1] = vV; t_projW[i + 1, j + 1] = vW
            end
            for j in 0:(Nq - 1), i in 0:7
                vU = vV = vW = 0.0
                for k in 0:7
                    Ijb = cubInterpT[j * cQ + k + 1]
                    vU += Ijb * t_projU[i + 1, k + 1]; vV += Ijb * t_projV[i + 1, k + 1]; vW += Ijb * t_projW[i + 1, k + 1]
                end
                s_projU[i + 1, j + 1] = vU; s_projV[i + 1, j + 1] = vV; s_projW[i + 1, j + 1] = vW
            end
            for j in 0:(Nq - 1), i in 0:(Nq - 1)
                vU = vV = vW = 0.0
                for k in 0:7
                    Iia = cubInterpT[i * cQ + k + 1]
                    vU += Iia * s_projU[k + 1, j + 1]; vV += Iia * s_projV[k + 1, j + 1]; vW += Iia * s_projW[k + 1, j + 1]
                end
                gid = e * p_Np * p_Nvgeo + c * Nq2 + j * Nq + i + 1
                IJW = vgeo[gid + p_IJWID * p_Np]
                id = e * p_Np + c * Nq2 + j * Nq + i + 1
                NU[id] = IJW * vU
                NU[id + offset] = IJW * vV
                NU[id + 2 * offset] = IJW * vW
            end
        end
    end
end

drandAlloc(N) = dfloat[ccall(:drand48, Cdouble, ()) for _ in 1:N]

function main(args)
    if length(args) < 3
        @printf("Usage: ./adv N cubN numElements [nRepetitions]\n")
        exit(-1)
    end
    N = parse(Int32, args[1])
    cubN = parse(Int32, args[2])
    Nelements = parse(Int32, args[3])
    Ntests = length(args) >= 4 ? parse(Int, args[4]) : 1

    Nq_ = N + 1
    cubNq = cubN + 1
    Np = Int(Nq_)^3
    cubNp = Int(cubNq)^3
    offset = Int32(Nelements * Np)

    @printf("Data type in bytes: %d\n", sizeof(dfloat))

    ccall(:srand48, Cvoid, (Clong,), 123)
    vgeo = drandAlloc(Np * Nelements * p_Nvgeo)
    cubvgeo = drandAlloc(cubNp * Nelements * p_Nvgeo)
    cubDiffInterpT = drandAlloc(3 * cubNp * Nelements)
    cubInterpT = drandAlloc(Np * cubNp)
    u = drandAlloc(3 * Np * Nelements)
    adv = drandAlloc(3 * Np * Nelements)
    adv_ref = drandAlloc(3 * Np * Nelements)

    d_vgeo = JACC.array(vgeo)
    d_cubvgeo = JACC.array(cubvgeo)
    d_cubDiffInterpT = JACC.array(cubDiffInterpT)
    d_cubInterpT = JACC.array(cubInterpT)
    d_u = JACC.array(u)
    d_adv = JACC.array(adv)
    d_U1 = JACC.zeros(dfloat, 3 * 1024 * Nelements)
    d_cU = JACC.zeros(dfloat, 3 * p_cubNp * Nelements)
    d_tproj = JACC.zeros(dfloat, 3 * p_Np * Nelements)
    a = (Nelements, d_vgeo, d_cubvgeo, d_cubDiffInterpT, d_cubInterpT, offset, d_u, d_adv, d_U1, d_cU, d_tproj)

    advCubatureHex3D(a...)  # JIT warm-up (the result does not depend on the launch count)
    t = elapsed_ns() do
        for _ in 1:Ntests
            advCubatureHex3D(a...)
        end
    end
    elapsed = Float64(Int64(t) ÷ Ntests)

    adv = Array(d_adv)

    reference(Nelements, vgeo, cubvgeo, cubDiffInterpT, cubInterpT, offset, u, adv_ref)

    ok = true
    for i in 1:(3 * Np * Nelements)
        if abs(adv[i] - adv_ref[i]) > 1e-4
            @printf("%d : %g != %g\n", i - 1, adv[i], adv_ref[i])
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")

    GDOFPerSecond = (N * N * N) * Nelements / elapsed
    @printf(" NRepetitions=%d N=%d cubN=%d Nelements=%d elapsed time=%g GDOF/s=%g\n",
            Ntests, N, cubN, Nelements, elapsed, GDOFPerSecond)
end

main(ARGS)
