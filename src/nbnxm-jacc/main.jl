# nbnxm: GROMACS NBNXM nonbonded (LJ + Ewald) force kernel on synthetic data.
# Ported from nbnxm-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Base.Cartesian: @nexprs

const NCL = 8                    # c_nbnxnGpuNumClusterPerSupercluster
const CLSIZE = 8                 # c_clSize
const JGROUP = 4                 # c_nbnxnGpuJgroupSize
const EXCL_SIZE = 32             # c_nbnxnGpuExclSize
const SPLIT_CLSIZE = 4           # c_splitClSize
const PRUNED_PAIR = CLSIZE * SPLIT_CLSIZE
const NUM_IVECS = 45             # c_numIvecs
const CENTRAL_SHIFT = Int32(22)  # c_centralShiftIndex
const MIN_DIST2 = 3.82f-7        # c_nbnxnMinDistanceSquared
const GRID_Z = 3199
const NUM_ATOMS = (GRID_Z * NCL + 8) * CLSIZE + 8
const NUM_CJ4 = 56881
const NUM_SCI = 4806
const NUM_EXCL = 19205

plain_fma(a, b, c) = a * b + c

# Shared by the kernel (fma = muladd, as nvcc contracts) and the reference (plain).
@inline function pmeCorrF(z2::Float32, fma)
    FN6 = -1.7357322914161492954f-8
    FN5 = 1.4703624142580877519f-6
    FN4 = -0.000053401640219807709149f0
    FN3 = 0.0010054721316683106153f0
    FN2 = -0.019278317264888380590f0
    FN1 = 0.069670166153766424023f0
    FN0 = -0.75225204789749321333f0
    FD4 = 0.0011193462567257629232f0
    FD3 = 0.014866955030185295499f0
    FD2 = 0.11583842382862377919f0
    FD1 = 0.50736591960530292870f0
    FD0 = 1.0f0
    z4 = z2 * z2
    polyFD0 = fma(FD4, z4, FD2)
    polyFD1 = fma(FD3, z4, FD1)
    polyFD0 = fma(polyFD0, z4, FD0)
    polyFD0 = fma(polyFD1, z2, polyFD0)
    polyFD0 = 1.0f0 / polyFD0
    polyFN0 = fma(FN6, z4, FN4)
    polyFN1 = fma(FN5, z4, FN3)
    polyFN0 = fma(polyFN0, z4, FN2)
    polyFN1 = fma(polyFN1, z4, FN1)
    polyFN0 = fma(polyFN0, z4, FN0)
    polyFN0 = fma(polyFN1, z2, polyFN0)
    return polyFN0 * polyFD0
end

# One work item per (block, tidxi) of the CUDA kernel; it loops over the 8 tidxj
# threads itself, so the i-force reduction over tidxj (shared-memory tree) and
# the per-block shift-force sum happen in registers. The j-force warp shuffle
# reduction over tidxi becomes one atomic add per item.
@inline function nbnxm_kernel(idx, xq, f, shiftVec, fShift, cj, imask, exclInd, sciA, excl,
                              atomTypes, nbfp, numTypes::Int32, rCoulombSq::Float32,
                              ewaldBeta::Float32, epsFac::Float32, calcShift::Bool)
    bidx, tidxi = divrem((idx - 1) % Int32, Int32(CLSIZE))
    @inbounds sci, shift, cij4Start, cij4End = sciA[bidx + 1]
    beta2 = ewaldBeta * ewaldBeta
    beta3 = ewaldBeta * ewaldBeta * ewaldBeta
    @inbounds sh = shiftVec[shift + 1]
    @nexprs 8 c -> begin
        ai_c = (sci * Int32(NCL) + Int32(c - 1)) * Int32(CLSIZE) + tidxi
        @inbounds xqi_c = xq[ai_c + 1]
        xi_c = xqi_c[1] + sh[1]
        yi_c = xqi_c[2] + sh[2]
        zi_c = xqi_c[3] + sh[3]
        qi_c = (xqi_c[4] + 0.0f0) * epsFac
        @inbounds ti_c = atomTypes[ai_c + 1]
        fx_c = 0.0f0
        fy_c = 0.0f0
        fz_c = 0.0f0
        hit_c = false
    end
    for j4 in cij4Start:(cij4End - Int32(1))
        for tidxj in Int32(0):Int32(CLSIZE - 1)
            tidx = tidxj * Int32(CLSIZE) + tidxi
            imeiIdx = tidx ÷ Int32(PRUNED_PAIR)
            @inbounds im = imask[j4 * 2 + imeiIdx + 1]
            im == 0 && continue
            @inbounds wexclIdx = exclInd[j4 * 2 + imeiIdx + 1]
            @inbounds wexcl = excl[wexclIdx * EXCL_SIZE + (tidx & Int32(PRUNED_PAIR - 1)) + 1]
            nonSelf = !((shift == CENTRAL_SHIFT) & (tidxj <= tidxi))
            for jm in Int32(0):Int32(JGROUP - 1)
                (im & (0x000000ff << (jm * NCL))) == 0 && continue
                maskJI = UInt32(1) << (jm * NCL)
                @inbounds cjv = cj[j4 * JGROUP + jm + 1]
                aj = cjv * Int32(CLSIZE) + tidxj
                @inbounds xqj = xq[aj + 1]
                @inbounds tj = atomTypes[aj + 1]
                fjx = 0.0f0
                fjy = 0.0f0
                fjz = 0.0f0
                hit = false
                @nexprs 8 c -> begin
                    if (im & maskJI) != 0
                        ci = sci * Int32(NCL) + Int32(c - 1)
                        rvx = xi_c - xqj[1]
                        rvy = yi_c - xqj[2]
                        rvz = zi_c - xqj[3]
                        r2 = muladd(rvz, rvz, muladd(rvy, rvy, rvx * rvx))
                        pairExclMask = (wexcl & maskJI) != 0 ? 1.0f0 : 0.0f0
                        notExcluded = nonSelf | (ci != cjv)
                        if (r2 < rCoulombSq) & notExcluded
                            @inbounds c6, c12 = nbfp[numTypes * ti_c + tj + 1]
                            r2 = max(r2, MIN_DIST2)
                            rInv = 1.0f0 / sqrt(r2)
                            r2Inv = rInv * rInv
                            r6Inv = r2Inv * r2Inv * r2Inv
                            r6Inv *= pairExclMask
                            fInvR = r6Inv * muladd(c12, r6Inv, -c6) * r2Inv
                            fInvR = muladd(qi_c * xqj[4],
                                           muladd(pairExclMask * r2Inv, rInv, pmeCorrF(beta2 * r2, muladd) * beta3),
                                           fInvR)
                            fcx = rvx * fInvR
                            fcy = rvy * fInvR
                            fcz = rvz * fInvR
                            fjx -= fcx
                            fjy -= fcy
                            fjz -= fcz
                            hit = true
                            fx_c += fcx
                            fy_c += fcy
                            fz_c += fcz
                            hit_c = true
                        end
                    end
                    maskJI += maskJI
                end
                if hit  # adding zero changes nothing: skip the atomics
                    JACC.@atomic :monotonic f[3 * aj + 1] += fjx
                    JACC.@atomic :monotonic f[3 * aj + 2] += fjy
                    JACC.@atomic :monotonic f[3 * aj + 3] += fjz
                end
            end
        end
    end
    @nexprs 8 c -> if hit_c
        JACC.@atomic :monotonic f[3 * ai_c + 1] += fx_c
        JACC.@atomic :monotonic f[3 * ai_c + 2] += fy_c
        JACC.@atomic :monotonic f[3 * ai_c + 3] += fz_c
    end
    if calcShift && shift != CENTRAL_SHIFT
        sx = 0.0f0
        sy = 0.0f0
        sz = 0.0f0
        @nexprs 8 c -> (sx += fx_c; sy += fy_c; sz += fz_c)
        JACC.@atomic :monotonic fShift[3 * shift + 1] += sx
        JACC.@atomic :monotonic fShift[3 * shift + 2] += sy
        JACC.@atomic :monotonic fShift[3 * shift + 3] += sz
    end
    return nothing
end

function launch(d, calcShift::Bool)
    JACC.parallel_for(range = GRID_Z * CLSIZE, f = nbnxm_kernel,
                      args = (d.xq, d.f, d.shiftVec, d.fShift, d.cj, d.imask, d.exclInd, d.sci,
                              d.excl, d.atomTypes, d.nbfp, Int32(32), Float32(1), 3.12341f0,
                              138.935f0, calcShift),
                      sync = false, shmem_size = 0)
end

# CPU reference (reference.h): force contribution of one launch.
function compute_delta(h, calcShift::Bool, numTypes, rCoulombSq, ewaldBeta, epsFac)
    dF = zeros(Float32, 3 * NUM_ATOMS)
    dFS = zeros(Float32, 3 * NUM_IVECS)
    beta2 = ewaldBeta * ewaldBeta
    beta3 = ewaldBeta * ewaldBeta * ewaldBeta
    for bidx in 0:(GRID_Z - 1)
        sciIdx, shift, cij4Start, cij4End = h.sci[bidx + 1]
        doCalcShift = calcShift && shift != CENTRAL_SHIFT
        for j4 in cij4Start:(cij4End - 1), jm in 0:(JGROUP - 1)
            cjv = h.cj[j4 * JGROUP + jm + 1]
            for tidxj in 0:(CLSIZE - 1)
                aj = cjv * CLSIZE + tidxj
                imeiIdx = tidxj ÷ SPLIT_CLSIZE
                im = h.imask[j4 * 2 + imeiIdx + 1]
                (im & (UInt32(0xff) << (jm * NCL))) == 0 && continue
                wexclIdx = h.exclInd[j4 * 2 + imeiIdx + 1]
                xj, yj, zj, qj = h.xq[aj + 1]
                for tidxi in 0:(CLSIZE - 1)
                    tidx = tidxi + tidxj * CLSIZE
                    wexcl = h.excl[wexclIdx * EXCL_SIZE + (tidx & (PRUNED_PAIR - 1)) + 1]
                    nonSelf = !(shift == CENTRAL_SHIFT && tidxj <= tidxi)
                    for i in 0:(NCL - 1)
                        maskJI = UInt32(1) << (jm * NCL + i)
                        (im & maskJI) == 0 && continue
                        ci = sciIdx * NCL + i
                        ai = ci * CLSIZE + tidxi
                        sv = h.shiftVec[shift + 1]
                        xr = h.xq[ai + 1]
                        xi = xr[1] + sv[1]
                        yi = xr[2] + sv[2]
                        zi = xr[3] + sv[3]
                        qi = xr[4] * epsFac
                        rvx = xi - xj; rvy = yi - yj; rvz = zi - zj
                        r2 = rvx * rvx + rvy * rvy + rvz * rvz
                        pairExclMask = (wexcl & maskJI) != 0 ? 1.0f0 : 0.0f0
                        notExcluded = nonSelf || (ci != cjv)
                        (!(r2 < rCoulombSq) || !notExcluded) && continue
                        c6, c12 = h.nbfp[numTypes * h.atomTypes[ai + 1] + h.atomTypes[aj + 1] + 1]
                        r2 = max(r2, MIN_DIST2)
                        rInv = 1.0f0 / sqrt(r2)
                        r2Inv = rInv * rInv
                        r6Inv = r2Inv * r2Inv * r2Inv
                        r6Inv *= pairExclMask
                        fInvR = r6Inv * (c12 * r6Inv - c6) * r2Inv
                        fInvR += qi * qj * (pairExclMask * r2Inv * rInv + pmeCorrF(beta2 * r2, plain_fma) * beta3)
                        fx = rvx * fInvR; fy = rvy * fInvR; fz = rvz * fInvR
                        dF[3ai + 1] += fx; dF[3ai + 2] += fy; dF[3ai + 3] += fz
                        dF[3aj + 1] -= fx; dF[3aj + 2] -= fy; dF[3aj + 3] -= fz
                        if doCalcShift
                            dFS[3shift + 1] += fx; dFS[3shift + 2] += fy; dFS[3shift + 3] += fz
                        end
                    end
                end
            end
        end
    end
    return dF, dFS
end

function validate(gf, gfs, dF, dFS, launchCount, absTol, label; relTol = 1.0f-3, maxReported = 10)
    ok = true
    reported = 0
    init = (1.0f0, 0.5f0, 0.25f0)
    within(got, ex) = abs(got - ex) <= absTol + relTol * max(abs(got), abs(ex))
    for (name, g, d, n) in (("a_f", gf, dF, NUM_ATOMS), ("fShift", gfs, dFS, NUM_IVECS))
        for i in 0:(n - 1)
            ex = ntuple(k -> init[k] + Float32(launchCount) * d[3i + k], 3)
            gv = (g[3i + 1], g[3i + 2], g[3i + 3])
            if !all(within.(gv, ex))
                ok = false
                if reported < maxReported
                    @printf("[%s] %s[%d] mismatch: got (%f, %f, %f) expected (%f, %f, %f)\n",
                            label, name, i, gv..., ex...)
                    reported += 1
                end
            end
        end
    end
    @printf("[%s] validation: %s\n", label, ok ? "PASS" : "FAIL")
    return ok
end

init_forces(n) = repeat(Float32[1.0, 0.5, 0.25], n)

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat_ = parse(Int, args[1])

    rng = MT19937(1337)
    pos() = uniform_float(rng, -20.0f0, 20.0f0)
    xq = Vector{NTuple{4, Float32}}(undef, NUM_ATOMS)
    for i in 1:NUM_ATOMS
        # gcc evaluates make_float4's arguments right to left
        w = uniform_float(rng, -1.0f0, 1.0f0); z = pos(); y = pos(); x = pos()
        xq[i] = (x, y, z, w)
    end
    shiftVec = Vector{NTuple{3, Float32}}(undef, NUM_IVECS)
    for i in 1:NUM_IVECS
        z = pos() * 0.1f0; y = pos() * 0.1f0; x = pos() * 0.1f0
        shiftVec[i] = (x, y, z)
    end
    cj = Vector{Int32}(undef, 4 * NUM_CJ4)
    imask = fill(0xFFFFFFFF, 2 * NUM_CJ4)
    exclInd = Vector{Int32}(undef, 2 * NUM_CJ4)
    for i in 0:(NUM_CJ4 - 1)
        id = i % 200
        for k in 0:3
            cj[4i + k + 1] = k + id
        end
        exclInd[2i + 1] = exclInd[2i + 2] = id % 19205
    end
    sci = [(Int32(i % 400), Int32(i % NUM_IVECS), Int32((2i) % 200), Int32((2i) % 200 + 1)) for i in 0:(NUM_SCI - 1)]
    excl = Vector{UInt32}(undef, EXCL_SIZE * NUM_EXCL)
    for i in 0:(NUM_EXCL - 1)
        g = MT19937(i)
        for k in 1:EXCL_SIZE
            excl[EXCL_SIZE * i + k] = g()
        end
    end
    atomTypes = Int32[i % 32 for i in 0:(NUM_ATOMS - 1)]
    nbfp = fill((0.5f0, 0.25f0), 1024)
    h = (; xq, shiftVec, cj, imask, exclInd, sci, excl, atomTypes, nbfp)

    d = (xq = JACC.array(xq), f = JACC.array(init_forces(NUM_ATOMS)), shiftVec = JACC.array(shiftVec),
         fShift = JACC.array(init_forces(NUM_IVECS)), cj = JACC.array(cj), imask = JACC.array(imask),
         exclInd = JACC.array(exclInd), sci = JACC.array(sci), excl = JACC.array(excl),
         atomTypes = JACC.array(atomTypes), nbfp = JACC.array(nbfp))
    hf = Vector{Float32}(undef, 3 * NUM_ATOMS)
    hfs = Vector{Float32}(undef, 3 * NUM_IVECS)

    launch(d, false)  # warming-up
    t = elapsed_ns() do
        for _ in 1:repeat_
            launch(d, false)
        end
    end
    @printf("Average kernel execution time (w/o shift): %f (us)\n", (t * 1.0f-3) / repeat_)
    copyto!(hf, d.f); copyto!(hfs, d.fShift)
    dF, dFS = compute_delta(h, false, Int32(32), 1.0f0, 3.12341f0, 138.935f0)
    validate(hf, hfs, dF, dFS, repeat_ + 1, 1.0f-3, "w/o shift")

    copyto!(d.f, init_forces(NUM_ATOMS)); copyto!(d.fShift, init_forces(NUM_IVECS))
    t = elapsed_ns() do
        for _ in 1:repeat_
            launch(d, true)
        end
    end
    @printf("Average kernel execution time (w/ shift): %f (us)\n", (t * 1.0f-3) / repeat_)
    copyto!(hf, d.f); copyto!(hfs, d.fShift)
    dF, dFS = compute_delta(h, true, Int32(32), 1.0f0, 3.12341f0, 138.935f0)
    validate(hf, hfs, dF, dFS, repeat_, 1.0f-3, "w/ shift")
end

main(ARGS)
