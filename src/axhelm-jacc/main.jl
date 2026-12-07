# axhelm: Helmholtz operator on hexahedral spectral elements (N = 7).
# Ported from axhelm-cuda. Usage: julia --project=../jacc-common main.jl Ndim numElements [nRepetitions]
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const dfloat = Float32
const POLYNOMIAL_DEGREE = 7
const p_Nggeo = 7
const p_G00ID = 1
const p_G01ID = 2
const p_G02ID = 3
const p_G11ID = 4
const p_G12ID = 5
const p_G22ID = 6
const p_GWJID = 0

# ------------------------------------------------------------ operators (host)
# meshJacobiGQ and meshDmatrix1D for alpha = beta = 0: LAPACK's dgeev/dgesv
# become LinearAlgebra's eigen and solve (both in double, stored as float).
function meshJacobiGQ(N)
    J = zeros(dfloat, N + 1, N + 1)
    h1 = [dfloat(2n) for n in 0:N]
    for n in 0:N
        J[n + 1, n + 1] += dfloat(-0.5 * 0 / ((h1[n + 1] + 2) * h1[n + 1]) * 2)
        if n < N
            v = dfloat((2.0 / (h1[n + 1] + 2.0)) * sqrt((n + 1) * (n + 1) * (n + 1) * (n + 1) / ((h1[n + 1] + 1) * (h1[n + 1] + 3))))
            J[n + 1, n + 2] += v
            J[n + 2, n + 1] += v
        end
    end
    J[1, 1] = 0
    return dfloat.(sort(eigvals(Symmetric(Float64.(J)))))
end

function meshJacobiP(a::dfloat, alpha::dfloat, beta::dfloat, N)
    P = zeros(dfloat, N + 1)
    gamma0 = dfloat(2.0^(alpha + beta + 1) / (alpha + beta + 1) * gamma(1 + alpha) * gamma(1 + beta) / gamma(1 + alpha + beta))
    p0 = dfloat(1.0 / sqrt(gamma0))
    N == 0 && return p0
    P[1] = p0
    gamma1 = (alpha + 1) * (beta + 1) / (alpha + beta + 3) * gamma0
    p1 = ((alpha + beta + 2) * a / 2 + (alpha - beta) / 2) / sqrt(gamma1)
    N == 1 && return p1
    P[2] = p1
    aold = dfloat(2 / (2 + alpha + beta) * sqrt((alpha + 1.0) * (beta + 1.0) / (alpha + beta + 3.0)))
    for i in 1:(N - 1)
        h1 = 2.0 * i + alpha + beta
        anew = dfloat(2.0 / (h1 + 2.0) * sqrt((i + 1.0) * (i + 1.0 + alpha + beta) * (i + 1 + alpha) * (i + 1 + beta) / (h1 + 1) / (h1 + 3)))
        bnew = dfloat(-(alpha * alpha - beta * beta) / h1 / (h1 + 2))
        P[i + 2] = dfloat(1.0 / anew * (-aold * P[i] + (a - bnew) * P[i + 1]))
        aold = anew
    end
    return P[N + 1]
end
gamma(x) = x == 1 ? 1.0 : x == 2 ? 1.0 : x == 3 ? 2.0 : error("gamma($x) not needed")

meshGradJacobiP(a, alpha, beta, N) =
    N > 0 ? dfloat(sqrt(N * (N + alpha + beta + 1.0)) * meshJacobiP(a, alpha + 1.0f0, beta + 1.0f0, N - 1)) : 0.0f0

# D[i*Nq + m], with D * V = Vr
function meshDmatrix1D(N, r)
    Np = N + 1
    V = [meshJacobiP(r[n], 0.0f0, 0.0f0, i) for n in 1:Np, i in 0:N]
    Vr = [meshGradJacobiP(r[n], 0.0f0, 0.0f0, i) for n in 1:Np, i in 0:N]
    D = dfloat.(Float64.(Vr) / Float64.(V))
    return vec(permutedims(D))  # row-major
end

# drand48(): 48-bit linear congruential generator, default seed
mutable struct Drand48
    x::UInt64
end
Drand48() = Drand48(0x1234ABCD330E)
function (g::Drand48)()
    g.x = (0x5DEECE66D * g.x + 0xB) & 0xFFFFFFFFFFFF
    return g.x / 281474976710656.0
end

# ------------------------------------------------------------ CPU reference
function axhelmReference(Nq, numElements, lambda, ggeo, D, solIn, solOut, off)
    Nq3 = Nq^3
    Gqr = zeros(dfloat, Nq, Nq, Nq)  # [i, j, k]
    Gqs = similar(Gqr)
    Gqt = similar(Gqr)
    ijk(i, j, k) = i + j * Nq + k * Nq * Nq
    for e in 0:(numElements - 1)
        q = e * Nq3 + off
        for k in 0:(Nq - 1), j in 0:(Nq - 1), i in 0:(Nq - 1)
            qr = 0.0f0; qs = 0.0f0; qt = 0.0f0
            for n in 0:(Nq - 1)
                qr += D[n + i * Nq + 1] * solIn[q + ijk(n, j, k) + 1]
                qs += D[n + j * Nq + 1] * solIn[q + ijk(i, n, k) + 1]
                qt += D[n + k * Nq + 1] * solIn[q + ijk(i, j, n) + 1]
            end
            gbase = e * p_Nggeo * Nq3 + ijk(i, j, k) + 1
            G00 = ggeo[gbase + p_G00ID * Nq3]; G01 = ggeo[gbase + p_G01ID * Nq3]
            G02 = ggeo[gbase + p_G02ID * Nq3]; G11 = ggeo[gbase + p_G11ID * Nq3]
            G12 = ggeo[gbase + p_G12ID * Nq3]; G22 = ggeo[gbase + p_G22ID * Nq3]
            Gqr[i + 1, j + 1, k + 1] = G00 * qr + G01 * qs + G02 * qt
            Gqs[i + 1, j + 1, k + 1] = G01 * qr + G11 * qs + G12 * qt
            Gqt[i + 1, j + 1, k + 1] = G02 * qr + G12 * qs + G22 * qt
        end
        for k in 0:(Nq - 1), j in 0:(Nq - 1), i in 0:(Nq - 1)
            gbase = e * p_Nggeo * Nq3 + ijk(i, j, k) + 1
            lapq = lambda * ggeo[gbase + p_GWJID * Nq3] * solIn[q + ijk(i, j, k) + 1]
            for n in 0:(Nq - 1)
                lapq += D[i + n * Nq + 1] * Gqr[n + 1, j + 1, k + 1]
                lapq += D[j + n * Nq + 1] * Gqs[i + 1, n + 1, k + 1]
                lapq += D[k + n * Nq + 1] * Gqt[i + 1, j + 1, n + 1]
            end
            solOut[q + ijk(i, j, k) + 1] = lapq
        end
    end
end

# ------------------------------------------------------------ kernels
# The CUDA kernels run one 8x8 block per element, sweeping the 8 layers k:
# each layer's q values and the geometric products Gqr/Gqs go through shared
# memory between __syncthreads, and the t-direction terms accumulate in
# registers (r_Aq[8]). JACC has no block-shared memory, so the operator
# is split into two launches with global scratch: axhelm_grad computes
# Gqr, Gqs, Gqt for every node (reading the neighbouring q values from
# global memory), and axhelm_div applies the transposed derivatives to them.
# For Ndim = 3 (axhelm_n3) each launch loops over the three fields, so the
# geometric factors are loaded once per node as in the original. The sums
# follow the reference's order, with nvcc's FMA contraction (muladd).
@inline function axhelm_grad(t, ggeo, D, lambda, Q, Gqr, Gqs, Gqt, offset::Int32, Ndim::Int32)
    id = (t - 1) % Int32
    e, p = divrem(id, Int32(512))
    k, r = divrem(p, Int32(64))
    j, i = divrem(r, Int32(8))
    eb = e * Int32(512)
    gbase = e * Int32(p_Nggeo * 512) + p + Int32(1)
    @inbounds begin
        G00 = ggeo[gbase + p_G00ID * 512]; G01 = ggeo[gbase + p_G01ID * 512]
        G02 = ggeo[gbase + p_G02ID * 512]; G11 = ggeo[gbase + p_G11ID * 512]
        G12 = ggeo[gbase + p_G12ID * 512]; G22 = ggeo[gbase + p_G22ID * 512]
        lam0 = lambda[id + 1]
    end
    # the D rows this node needs, loaded once for all fields (shared memory in CUDA)
    Base.Cartesian.@nexprs 8 m1 -> begin
        @inbounds Di_m1 = D[i * Int32(8) + Int32(m1)]
        @inbounds Dj_m1 = D[j * Int32(8) + Int32(m1)]
        @inbounds Dk_m1 = D[k * Int32(8) + Int32(m1)]
    end
    for d in Int32(0):(Ndim - Int32(1))
        q = d * offset + eb + Int32(1)
        qr = 0.0f0; qs = 0.0f0; qt = 0.0f0
        Base.Cartesian.@nexprs 8 m1 -> begin
            m = Int32(m1 - 1)
            @inbounds qr = muladd(Di_m1, Q[q + k * Int32(64) + j * Int32(8) + m], qr)
            @inbounds qs = muladd(Dj_m1, Q[q + k * Int32(64) + m * Int32(8) + i], qs)
            @inbounds qt = muladd(Dk_m1, Q[q + m * Int32(64) + j * Int32(8) + i], qt)
        end
        o = d * offset + id + Int32(1)
        @inbounds Gqr[o] = lam0 * muladd(G00, qr, muladd(G01, qs, G02 * qt))
        @inbounds Gqs[o] = lam0 * muladd(G01, qr, muladd(G11, qs, G12 * qt))
        @inbounds Gqt[o] = lam0 * muladd(G02, qr, muladd(G12, qs, G22 * qt))
    end
    return nothing
end

@inline function axhelm_div(t, ggeo, D, lambda, Q, Gqr, Gqs, Gqt, Aq, offset::Int32, Ndim::Int32)
    id = (t - 1) % Int32
    e, p = divrem(id, Int32(512))
    k, r = divrem(p, Int32(64))
    j, i = divrem(r, Int32(8))
    eb = e * Int32(512)
    @inbounds GwJlam1 = ggeo[e * Int32(p_Nggeo * 512) + p + p_GWJID * 512 + Int32(1)] * lambda[id + offset + 1]
    Base.Cartesian.@nexprs 8 m1 -> begin
        @inbounds Dmi_m1 = D[Int32(m1 - 1) * Int32(8) + i + Int32(1)]
        @inbounds Dmj_m1 = D[Int32(m1 - 1) * Int32(8) + j + Int32(1)]
        @inbounds Dmk_m1 = D[Int32(m1 - 1) * Int32(8) + k + Int32(1)]
    end
    for d in Int32(0):(Ndim - Int32(1))
        g = d * offset + eb + Int32(1)
        @inbounds lapq = GwJlam1 * Q[d * offset + id + Int32(1)]
        Base.Cartesian.@nexprs 8 m1 -> begin
            m = Int32(m1 - 1)
            @inbounds lapq = muladd(Dmi_m1, Gqr[g + k * Int32(64) + j * Int32(8) + m], lapq)
            @inbounds lapq = muladd(Dmj_m1, Gqs[g + k * Int32(64) + m * Int32(8) + i], lapq)
            @inbounds lapq = muladd(Dmk_m1, Gqt[g + m * Int32(64) + j * Int32(8) + i], lapq)
        end
        @inbounds Aq[d * offset + id + Int32(1)] = lapq
    end
    return nothing
end

# Device offload: allocation, copies in, Ntests applications, copy out, free.
function offload!(q, ggeo, DrV, lambda, Ndim, Nelements, Ntests)
    Np = 512
    offset = Nelements * Np
    o_ggeo = JACC.array(ggeo)
    o_q = JACC.array(q)
    o_Aq = JACC.zeros(dfloat, Ndim * offset)
    o_DrV = JACC.array(DrV)
    o_lambda = JACC.array(lambda)
    o_Gqr = JACC.zeros(dfloat, Ndim * offset)
    o_Gqs = JACC.zeros(dfloat, Ndim * offset)
    o_Gqt = JACC.zeros(dfloat, Ndim * offset)
    for test in 1:Ntests
        JACC.parallel_for(range = offset, f = axhelm_grad,
                          args = (o_ggeo, o_DrV, o_lambda, o_q, o_Gqr, o_Gqs, o_Gqt, Int32(offset), Int32(Ndim)),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = offset, f = axhelm_div,
                          args = (o_ggeo, o_DrV, o_lambda, o_q, o_Gqr, o_Gqs, o_Gqt, o_Aq, Int32(offset), Int32(Ndim)),
                          sync = false, threads = 256, shmem_size = 0)
    end
    copyto!(q, Array(o_Aq))
    foreach(finalize, (o_ggeo, o_q, o_Aq, o_DrV, o_lambda, o_Gqr, o_Gqs, o_Gqt))
end

fmtg(x) = Printf.format(Printf.Format("%g"), x)

function main(args)
    if length(args) < 3
        print("Usage: ./axhelm Ndim numElements [nRepetitions]\n")
        exit(1)
    end
    Ndim = parse(Int, args[1])
    Nelements = parse(Int, args[2])
    Ntests = length(args) >= 3 ? parse(Int, args[3]) : 1

    Nq = POLYNOMIAL_DEGREE + 1
    Np = Nq * Nq * Nq
    offset = Nelements * Np

    rV = meshJacobiGQ(POLYNOMIAL_DEGREE)
    DrV = meshDmatrix1D(POLYNOMIAL_DEGREE, rV)
    print("word size: ", sizeof(dfloat), " bytes\n")

    g = Drand48()
    ggeo = [dfloat(g()) for _ in 1:(Np * Nelements * p_Nggeo)]
    q = [dfloat(g()) for _ in 1:(Ndim * Np * Nelements)]
    Aq = [dfloat(g()) for _ in 1:(Ndim * Np * Nelements)]

    lambda1 = dfloat(1.1)
    lambda = zeros(dfloat, 2 * offset)
    lambda[1:offset] .= 1.0f0
    lambda[(offset + 1):end] .= lambda1

    for n in 0:(Ndim - 1)
        axhelmReference(Nq, Nelements, lambda1, ggeo, DrV, q, Aq, n * offset)
    end

    # JIT warm-up with one element
    offload!(q[1:(Ndim * Np)], ggeo[1:(Np * p_Nggeo)], DrV, vcat(lambda[1:Np], lambda[(offset + 1):(offset + Np)]),
             Ndim, 1, 1)

    t = elapsed_ns(() -> offload!(q, ggeo, DrV, lambda, Ndim, Nelements, Ntests))
    elapsed = Float64(Int64(t) ÷ Ntests)

    maxDiff = 0.0f0
    for n in 1:(Ndim * Np * Nelements)
        diff = abs(q[n] - Aq[n])
        maxDiff = maxDiff < diff ? diff : maxDiff
    end
    print("Correctness check: maxError = ", fmtg(maxDiff), "\n")

    GDOFPerSecond = dfloat(Ndim * POLYNOMIAL_DEGREE^3 * Nelements / elapsed)
    bytesMoved = (Ndim * 2 * Np + 7 * Np + 2 * Np) * sizeof(dfloat)
    bw = bytesMoved * Nelements / elapsed
    flopCount = Float64(Ndim * Np * 12 * Nq)
    Ndim == 1 && (flopCount += 22 * Np)
    Ndim == 3 && (flopCount += 69 * Np)
    gflops = flopCount * Nelements / elapsed
    print(" NRepetitions=", Ntests, " Ndim=", Ndim, " N=", POLYNOMIAL_DEGREE, " Nelements=", Nelements,
          " elapsed time=", fmtg(elapsed), " GDOF/s=", fmtg(GDOFPerSecond), " GB/s=", fmtg(bw),
          " GFLOPS/s=", fmtg(gflops), "\n")
end

main(ARGS)
