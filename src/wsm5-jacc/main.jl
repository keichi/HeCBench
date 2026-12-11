# wsm5: WRF single-moment 5-class microphysics (WSM5), one column per work item.
# Ported from wsm5-cuda (kernel.h, constants.h, spt.h). Usage: julia --project=../jacc-common main.jl <repeat>
#
# Types follow the C code exactly: the #define constants and constants.h are
# double, so mixed expressions are evaluated in FP64 and rounded on assignment
# to float variables (typed Float32 locals here); expf/logf/sqrtf convert their
# argument to float as C does. MAX/MIN are the C macros (no NaN handling).
# Per-thread arrays float x[MKX] are 4-tuples indexed by the run-time level k.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MKX = 4

# --- WSM5 #define constants (double) ---
const t0c = 0.273149993896484E+03
const qmin = 0.100000000362749E-14
const ep2 = 0.621750414371490E+00
const psat = 0.610780029296875E+03
const alpha = 0.120000000000000E+00
const n0smax = 0.100000000000000E+12
const n0s = 0.200000000000000E+07
const n0r = 0.800000000000000E+07
const qcrmin = 0.100000000000000E-08
const avtr = 0.841900000000000E+03
const bvtr = 0.800000000000000E+00
const g4pbr = 0.178173289058329E+02
const g3pbr = 0.469078683336385E+01
const g5pbro2 = 0.182658695197891E+01
const avts = 0.117200000000000E+02
const bvts = 0.410000000000000E+00
const g3pbs = 0.301156382231086E+01
const g4pbs = 0.102654190601850E+02
const g5pbso2 = 1.550308
const r0 = 0.800000000000000E-05
const peaut = 0.550000000000000E+00
const xncr = 0.300000000000000E+09
const xmyu = 0.171800000000000E-04
const lamdarmax = 0.800000000000000E+05
const PI = 0.314159265358979E+01
const dicon = 0.119000000000000E+02
const dimax = 0.500000000000000E-03
const pfrz1 = 0.100000000000000E+03
const pfrz2 = 0.660000000000000E+00
const eacrr = 0.100000000000000E+01
const eacrc = 0.100000000000000E+01
const r_d = 287.0
const dens = 100.0   # rhosnow
const rv = 0.461600006103516E+03
const cice = 0.210600000000000E+04
const cliq = 0.419000000000000E+04
const denr = 0.100000000000000E+04
const den0 = 0.127999997138977E+01
const xlf0 = 0.350000000000000E+06
const xlv0 = 0.250000000000000E+07
const xls = 0.285000000000000E+07
const hsub = xls
const hvap = xlv0

# --- constants.h (double locals of the kernel; computed once here) ---
const cpv = 4.0 * rv
const cp = 7.0 * r_d / 2.0
const cv = cp - r_d
const cpd = cp
const cvap = cpv
const pvtr = avtr * g4pbr / 6.0
const pvts = avts * g4pbs / 6.0
const xlv1 = cliq - cv
const rslopermax = 1.0 / lamdarmax
const rslopesmax = 0.10000000000000001e-04
const rsloperbmax = 0.11954406247375457E-03
const rslopesbmax = 0.89125093813374589e-02
const rsloper2max = rslopermax * rslopermax
const rslopes2max = rslopesmax * rslopesmax
const rsloper3max = rsloper2max * rslopermax
const rslopes3max = rslopes2max * rslopesmax
const pidn0r = PI * denr * n0r
const pidn0s = PI * dens * n0s
const precs1 = 4.0 * n0s * 0.65
const precs2 = 4.0 * n0s * 0.44 * sqrt(avts) * g5pbso2
const qc0 = 4.0 / 3.0 * PI * denr * (r0 * r0 * r0) * xncr / den0
const qck1 = 0.104 * 9.8 * peaut / ((xncr * denr)^(1.0 / 3.0)) / xmyu * den0^(4.0 / 3.0)
const precr1 = 2.0 * PI * n0r * 0.78
const precr2 = 2.0 * PI * n0r * 0.31 * sqrt(avtr) * g5pbro2
const pacrr = PI * n0r * avtr * g3pbr * 0.25 * eacrr
const pacrc = PI * n0s * avts * g3pbs * 0.25 * eacrc
const roqimax = 2.08e22 * dimax^8.0

# --- C float math (argument converted to float) and the MAX/MIN macros ---
@inline expf(x) = exp(Float32(x))
@inline logf(x) = log(Float32(x))
@inline sqrtf(x) = Base.Math.sqrt_llvm(Float32(x))   # C sqrtf: NaN, not DomainError
@inline rsqrtf(x) = @fastmath 1.0f0 / sqrtf(x)
@inline powf(x, y) = Float32(x)^Float32(y)
@inline MAX(x, y) = (ab = promote(x, y); ab[1] > ab[2] ? ab[1] : ab[2])
@inline MIN(x, y) = (ab = promote(x, y); ab[1] < ab[2] ? ab[1] : ab[2])
@inline ctrunc(x::Float32) = unsafe_trunc(Int32, x)   # (int)trunc(float)

@inline CPMCAL(x) = cpd * (1.0f0 - MAX(x, qmin)) + MAX(x, qmin) * cpv
@inline XLCAL(x) = xlv0 - xlv1 * ((x) - t0c)
@inline DIFFUS(x, y) = 8.794f-5 * expf(logf(x) * (1.81f0)) / (y)
@inline VISCOS(x, y) = 1.496f-6 * ((x) * sqrtf(x)) / ((x) + 120.0f0) / (y)
@inline XKA(x, y) = 1.414f3 * VISCOS((x), (y)) * (y)
@inline DIFFAC(a, b, c, d, e) = (d) * (a) * (a) / (XKA((c), (d)) * rv * (c) * (c)) + 1.0f0 / ((e) * DIFFUS((c), (b)))
@inline VENFAC(a, b, c) = expf(logf((VISCOS((b), (c)) / DIFFUS((b), (a)))) * ((0.3333333f0))) * rsqrtf(VISCOS((b), (c))) * sqrtf(sqrtf(den0 / (c)))
@inline LAMDAR(x, y) = sqrtf(sqrtf(pidn0r / ((x) * (y))))
@inline LAMDAS(x, y, z) = sqrtf(sqrtf(pidn0s * (z) / ((x) * (y))))

# float a[MKX] as a tuple: a[k] -> gk(a, k), a[k] = v -> a = sk(a, k, v)
@inline gk(a, k) = @inbounds a[k+1]
@inline sk(a::NTuple{MKX, Float32}, k, v) = (fv = Float32(v); ntuple(j -> j == k + 1 ? fv : a[j], Val(MKX)))
const Z4 = ntuple(_ -> 0.0f0, MKX)

@inline function wsm(idx, th, pii, q, qc, qi, qr, qs, den, p, delz, rain, rainncv, sr, snow, snowncv,
                     delt::Float32, bounds)
    # the 18 int bounds come as one tuple: JACC splats the arguments, and 34
    # of them exceed Julia's splat limit on the device (jl_f__apply_iterate)
    ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe = bounds
    # spt.h: ig = ti + bi*bx + ips - ims; one work item per (ig, jg)
    nxi = ide - ids + Int32(1)
    jg, ig = divrem((idx - 1) % Int32, nxi)
    jg < jde - jds + Int32(1) || return nothing
    ix = ime - ims + Int32(1); kx = kme - kms + Int32(1)
    @inline P3(k) = ig + k * ix + jg * ix * kx + 1
    P2 = ig + jg * ix + 1

    xlf::Float32 = 0; xmi::Float32 = 0; acrfac::Float32 = 0; vt2i::Float32 = 0; vt2s::Float32 = 0
    supice::Float32 = 0; diameter::Float32 = 0; roqi0::Float32 = 0; xni0::Float32 = 0; qimax::Float32 = 0
    value::Float32 = 0; source::Float32 = 0; factor::Float32 = 0; xlwork2::Float32 = 0
    t_k::Float32 = 0; q_k::Float32 = 0; qr_k::Float32 = 0; qc_k::Float32 = 0; qs_k::Float32 = 0
    qi_k::Float32 = 0; qs1_k::Float32 = 0; qs2_k::Float32 = 0; cpm_k::Float32 = 0; xl_k::Float32 = 0
    w1_k::Float32 = 0; w2_k::Float32 = 0; w3_k::Float32 = 0
    ttp::Float32 = 0; dldt::Float32 = 0; xa::Float32 = 0; xb::Float32 = 0
    dldti::Float32 = 0; xai::Float32 = 0; xbi::Float32 = 0
    qs1 = Z4; qs2 = Z4; rh1 = Z4; rh2 = Z4
    t = Z4; cpm = Z4; xl = Z4

    @inbounds begin
        for k in kps-Int32(1):kpe-Int32(1)
            t = sk(t, k, th[P3(k)] * pii[P3(k)])
        end
        for k in kps-Int32(1):kpe-Int32(1)
            if qc[P3(k)] < 0.0f0; qc[P3(k)] = 0.0f0; end
            if qi[P3(k)] < 0.0f0; qi[P3(k)] = 0.0f0; end
            if qr[P3(k)] < 0.0f0; qr[P3(k)] = 0.0f0; end
            if qs[P3(k)] < 0.0f0; qs[P3(k)] = 0.0f0; end
        end
        for k in kps-Int32(1):kpe-Int32(1)
            cpm = sk(cpm, k, CPMCAL(q[P3(k)]))
            xl = sk(xl, k, XLCAL(gk(t, k)))
        end

        dtcldcr::Float32 = 120.0f0
        loops = ctrunc(delt / dtcldcr + 0.5f0)
        loops = MAX(loops, Int32(1))
        dtcld::Float32 = delt / loops
        if delt <= dtcldcr; dtcld = delt; end

        for loop in Int32(1):loops
            mstep = Int32(1)
            ttp = t0c + 0.01f0
            dldt = cvap - cliq
            xa = -dldt / rv
            xb = xa + hvap / (rv * ttp)
            dldti = cvap - cice
            xai = -dldti / rv
            xbi = xai + hsub / (rv * ttp)

            tr::Float32 = 0; ltr::Float32 = 0; tt::Float32 = 0; pp::Float32 = 0; qq::Float32 = 0
            for k in kps-Int32(1):kpe-Int32(1)
                pp = p[P3(k)]
                tt = gk(t, k)
                tr = ttp / tt
                ltr = logf(tr)
                qq = psat * expf(ltr * (xa) + xb * (1.0f0 - tr))
                qq = ep2 * qq / (pp - qq)
                qs1 = sk(qs1, k, MAX(qq, qmin))
                rh1 = sk(rh1, k, MAX(q[P3(k)] / gk(qs1, k), qmin))
                if tt < ttp
                    qq = psat * expf(ltr * (xai) + xbi * (1.0f0 - tr))
                else
                    qq = psat * expf(ltr * (xa) + xb * (1.0f0 - tr))
                end
                qq = ep2 * qq / (pp - qq)
                qs2 = sk(qs2, k, MAX(qq, qmin))
                rh2 = sk(rh2, k, MAX(q[P3(k)] / gk(qs2, k), qmin))
            end

            prevp_reg::Float32 = 0; psdep_reg::Float32 = 0; praut_reg::Float32 = 0; psaut_reg::Float32 = 0
            pracw_reg::Float32 = 0; psaci_reg::Float32 = 0; psacw_reg::Float32 = 0; pigen_reg::Float32 = 0
            pidep_reg::Float32 = 0; pcond_reg::Float32 = 0; psmlt_reg::Float32 = 0; psevp_reg::Float32 = 0
            xni = Z4
            for k in kps-Int32(1):kpe-Int32(1)
                xni = sk(xni, k, 1.0f3)
            end

            rsloper = Z4; rslopebr = Z4; rslope2r = Z4; rslope3r = Z4
            rslopes = Z4; rslopebs = Z4; rslope2s = Z4; rslope3s = Z4
            denfac = Z4; n0sfac = Z4; w1 = Z4; w2 = Z4; w3 = Z4
            w::Float32 = 0; rmstep::Float32 = 0
            numdt = Int32(0)
            for k in kps-Int32(1):kpe-Int32(1)
                supcol::Float32 = t0c - gk(t, k)
                n0sfac = sk(n0sfac, k, MAX(MIN(expf(alpha * supcol), n0smax / n0s), 1.0f0))
                if qr[P3(k)] <= qcrmin
                    rsloper = sk(rsloper, k, rslopermax)
                    rslopebr = sk(rslopebr, k, rsloperbmax)
                    rslope2r = sk(rslope2r, k, rsloper2max)
                    rslope3r = sk(rslope3r, k, rsloper3max)
                else
                    rsloper = sk(rsloper, k, 1.0f0 / LAMDAR(qr[P3(k)], den[P3(k)]))
                    rslopebr = sk(rslopebr, k, expf(logf(gk(rsloper, k)) * bvtr))
                    rslope2r = sk(rslope2r, k, gk(rsloper, k) * gk(rsloper, k))
                    rslope3r = sk(rslope3r, k, gk(rslope2r, k) * gk(rsloper, k))
                end
                if qs[P3(k)] <= qcrmin
                    rslopes = sk(rslopes, k, rslopesmax)
                    rslopebs = sk(rslopebs, k, rslopesbmax)
                    rslope2s = sk(rslope2s, k, rslopes2max)
                    rslope3s = sk(rslope3s, k, rslopes3max)
                else
                    rslopes = sk(rslopes, k, 1.0f0 / LAMDAS(qs[P3(k)], den[P3(k)], gk(n0sfac, k)))
                    rslopebs = sk(rslopebs, k, expf(logf(gk(rslopes, k)) * bvts))
                    rslope2s = sk(rslope2s, k, gk(rslopes, k) * gk(rslopes, k))
                    rslope3s = sk(rslope3s, k, gk(rslope2s, k) * gk(rslopes, k))
                end
                denfac = sk(denfac, k, sqrtf(den0 / den[P3(k)]))
                w1 = sk(w1, k, pvtr * gk(rslopebr, k) * gk(denfac, k) / delz[P3(k)])
                w2 = sk(w2, k, pvts * gk(rslopebs, k) * gk(denfac, k) / delz[P3(k)])

                w = MAX(gk(w1, k), gk(w2, k))
                numdt = MAX(ctrunc(w * dtcld + 0.5f0 + 0.5f0), Int32(1))
                if numdt >= mstep; mstep = numdt; end
                temp::Float32 = (den[P3(k)] * MAX(qi[P3(k)], qmin))
                temp = sqrtf(sqrtf(temp * temp * temp))
                xni = sk(xni, k, MIN(MAX(5.38f7 * temp, 1.0f3), 1.0f6))
            end
            rmstep = 1.0f0 / mstep

            dtcldden::Float32 = 0; coeres::Float32 = 0; rdelz::Float32 = 0
            den_k::Float32 = 0; falk1_k::Float32 = 0; falk1_kp1::Float32 = 0; fall1_k::Float32 = 0
            delz_k::Float32 = 0; delz_kp1::Float32 = 0
            falk2_k::Float32 = 0; falk2_kp1::Float32 = 0; fall2_k::Float32 = 0

            for n in Int32(1):mstep
                k = kpe - Int32(1)
                den_k = den[P3(k)]
                falk1_kp1 = den_k * qr[P3(k)] * gk(w1, k) * rmstep
                falk2_kp1 = den_k * qs[P3(k)] * gk(w2, k) * rmstep
                dtcldden = dtcld / den_k
                qr[P3(k)] = MAX(qr[P3(k)] - falk1_kp1 * dtcldden, 0.0f0)
                qs[P3(k)] = MAX(qs[P3(k)] - falk2_kp1 * dtcldden, 0.0f0)
                delz_kp1 = delz[P3(k)]
                k = kpe - Int32(2)
                while k >= kps - Int32(1)
                    den_k = den[P3(k)]
                    falk1_k = den_k * qr[P3(k)] * gk(w1, k) * rmstep
                    fall1_k = falk1_k
                    falk2_k = den_k * qs[P3(k)] * gk(w2, k) * rmstep
                    fall2_k = falk2_k
                    dtcldden = dtcld / den_k
                    delz_k = delz[P3(k)]
                    rdelz = 1.0f0 / delz_k
                    qr[P3(k)] = MAX(qr[P3(k)] - (falk1_k - falk1_kp1 * delz_kp1 * rdelz) * dtcldden, 0.0f0)
                    qs[P3(k)] = MAX(qs[P3(k)] - (falk2_k - falk2_kp1 * delz_kp1 * rdelz) * dtcldden, 0.0f0)
                    delz_kp1 = delz_k
                    falk1_kp1 = falk1_k
                    falk2_kp1 = falk2_k
                    k -= Int32(1)
                end

                k = kpe - Int32(1)
                while k >= kps - Int32(1)
                    if gk(t, k) > t0c && qs[P3(k)] > 0.0f0
                        xlf = xlf0
                        w3 = sk(w3, k, VENFAC(p[P3(k)], gk(t, k), den[P3(k)]))
                        coeres = gk(rslope2s, k) * sqrtf(gk(rslopes, k) * gk(rslopebs, 2))
                        psmlt_reg = XKA(gk(t, k), den[P3(k)]) / xlf * (t0c - gk(t, k)) * PI / 2.0f0 *
                                    gk(n0sfac, k) * (precs1 * gk(rslope2s, k) + precs2 * gk(w3, k) * coeres)
                        psmlt_reg = MIN(MAX(psmlt_reg * dtcld * rmstep, -qs[P3(k)] * rmstep), 0.0f0)
                        qs[P3(k)] += psmlt_reg
                        qr[P3(k)] -= psmlt_reg
                        t = sk(t, k, gk(t, k) + xlf / CPMCAL(q[P3(k)]) * psmlt_reg)
                    end
                    k -= Int32(1)
                end
            end

            # Vice: fallout of ice crystal
            mstep = Int32(1)
            numdt = Int32(1)
            k = kpe - Int32(1)
            while k >= kps - Int32(1)
                if qi[P3(k)] <= 0.0f0
                    w2 = sk(w2, k, 0.0f0)
                else
                    xmi = den[P3(k)] * qi[P3(k)] / gk(xni, k)
                    diameter = MAX(MIN(dicon * sqrtf(xmi), dimax), 1.0f-25)
                    w1 = sk(w1, k, 1.49f4 * expf(logf(diameter) * (1.31f0)))
                    w2 = sk(w2, k, gk(w1, k) / delz[P3(k)])
                end
                numdt = MAX(ctrunc(gk(w2, k) * dtcld + 0.5f0 + 0.5f0), Int32(1))
                if numdt > mstep; mstep = numdt; end
                k -= Int32(1)
            end
            rmstep = 1.0f0 / mstep

            falkc_k::Float32 = 0; falkc_kp1::Float32 = 0; fallc_k::Float32 = 0; fallc_kp1::Float32 = 0
            for n in Int32(1):mstep
                k = kpe - Int32(1)
                den_k = den[P3(k)]
                falkc_kp1 = den_k * qi[P3(k)] * gk(w2, k) * rmstep
                fallc_kp1 = fallc_kp1 + falkc_kp1
                qi[P3(k)] = MAX(qi[P3(k)] - falkc_kp1 * dtcld / den_k, 0.0f0)
                delz_kp1 = delz[P3(k)]
                k = kpe - Int32(2)
                while k >= kps - Int32(1)
                    den_k = den[P3(k)]
                    falkc_k = den_k * qi[P3(k)] * gk(w2, k) * rmstep
                    fallc_k = fallc_k + falkc_k
                    delz_k = delz[P3(k)]
                    qi[P3(k)] = MAX(qi[P3(k)] - (falkc_k - falkc_kp1 * delz_kp1 / delz_k) * dtcld / den_k, 0.0f0)
                    delz_kp1 = delz_k
                    falkc_kp1 = falkc_k
                    fallc_kp1 = fallc_k
                    k -= Int32(1)
                end
            end
            fallsum::Float32 = fall1_k + fall2_k + fallc_k
            fallsum_qsi::Float32 = fall2_k + fallc_k

            rainncv[P2] = 0.0f0
            if fallsum > 0.0f0
                rainncv[P2] = fallsum * delz[P3(1)] / denr * dtcld * 1000.0f0
                rain[P2] = fallsum * delz[P3(1)] / denr * dtcld * 1000.0f0 + rain[P2]
            end
            snowncv[P2] = 0.0f0
            if fallsum_qsi > 0.0f0
                snowncv[P2] = fallsum_qsi * delz[P3(0)] / denr * dtcld * 1000.0f0
                snow[P2] = fallsum_qsi * delz[P3(0)] / denr * dtcld * 1000.0f0 + snow[P2]
            end
            sr[P2] = 0.0f0
            if fallsum > 0.0f0
                sr[P2] = fallsum_qsi * delz[P3(0)] / denr * dtcld * 1000.0f0 / (rainncv[P2] + 1.0f-12)
            end

            for k in kps-Int32(1):kpe-Int32(1)
                prevp_reg = 0; psdep_reg = 0; praut_reg = 0; psaut_reg = 0; pracw_reg = 0; psaci_reg = 0
                psacw_reg = 0; pigen_reg = 0; pidep_reg = 0; pcond_reg = 0; psevp_reg = 0

                q_k = q[P3(k)]
                t_k = gk(t, k)
                qr_k = qr[P3(k)]
                qc_k = qc[P3(k)]
                qs_k = qs[P3(k)]
                qi_k = qi[P3(k)]
                qs1_k = gk(qs1, k)
                qs2_k = gk(qs2, k)
                cpm_k = gk(cpm, k)
                xl_k = gk(xl, k)

                supcol2::Float32 = t0c - t_k
                xlf = xls - xl_k
                if supcol2 < 0.0f0; xlf = xlf0; end
                if supcol2 < 0.0f0 && qi_k > 0.0f0
                    qc_k = qc_k + qi_k
                    t_k = t_k - xlf / cpm_k * qi_k
                    qi_k = 0.0f0
                end
                # pihmf
                if supcol2 > 40.0f0 && qc_k > 0.0f0
                    qi_k = qi_k + qc_k
                    t_k = t_k + xlf / cpm_k * qc_k
                    qc_k = 0.0f0
                end
                # pihtf
                if supcol2 > 0.0f0 && qc_k > 0.0f0
                    pfrzdtc::Float32 = MIN(pfrz1 * (expf(pfrz2 * supcol2) - 1.0f0) *
                                           den[P3(k)] / denr / xncr * qc_k * qc_k * dtcld, qc_k)
                    qi_k = qi_k + pfrzdtc
                    t_k = t_k + xlf / cpm_k * pfrzdtc
                    qc_k = qc_k - pfrzdtc
                end
                # psfrz
                if supcol2 > 0.0f0 && qr_k > 0.0f0
                    temp7::Float32 = gk(rsloper, k)
                    temp7 = temp7 * temp7 * temp7 * temp7 * temp7 * temp7 * temp7
                    pfrzdtr::Float32 = MIN(20.0f0 * (PI * PI) * pfrz1 * n0r * denr / den[P3(k)] *
                                           (expf(pfrz2 * supcol2) - 1.0f0) * temp7 * dtcld, qr_k)
                    qs_k = qs_k + pfrzdtr
                    t_k = t_k + xlf / cpm_k * pfrzdtr
                    qr_k = qr_k - pfrzdtr
                end

                n0sfac = sk(n0sfac, k, MAX(MIN(expf(alpha * supcol2), n0smax / n0s), 1.0f0))
                if qr_k <= qcrmin
                    rsloper = sk(rsloper, k, rslopermax)
                    rslopebr = sk(rslopebr, k, rsloperbmax)
                    rslope2r = sk(rslope2r, k, rsloper2max)
                    rslope3r = sk(rslope3r, k, rsloper3max)
                else
                    rsloper = sk(rsloper, k, 1.0f0 / (sqrtf(sqrtf(pidn0r / ((qr_k) * (den[P3(k)]))))))
                    rslopebr = sk(rslopebr, k, expf(logf(gk(rsloper, k)) * bvtr))
                    rslope2r = sk(rslope2r, k, gk(rsloper, k) * gk(rsloper, k))
                    rslope3r = sk(rslope3r, k, gk(rslope2r, k) * gk(rsloper, k))
                end
                if qs_k <= qcrmin
                    rslopes = sk(rslopes, k, rslopesmax)
                    rslopebs = sk(rslopebs, k, rslopesbmax)
                    rslope2s = sk(rslope2s, k, rslopes2max)
                    rslope3s = sk(rslope3s, k, rslopes3max)
                else
                    rslopes = sk(rslopes, k, 1.0f0 / (sqrtf(sqrtf(pidn0s * (gk(n0sfac, k)) / ((qs_k) * (den[P3(k)]))))))
                    rslopebs = sk(rslopebs, k, expf(logf(gk(rslopes, k)) * bvts))
                    rslope2s = sk(rslope2s, k, gk(rslopes, k) * gk(rslopes, k))
                    rslope3s = sk(rslope3s, k, gk(rslope2s, k) * gk(rslopes, k))
                end

                w1_k = DIFFAC(xl_k, p[P3(k)], t_k, den[P3(k)], qs1_k)
                w2_k = DIFFAC(xls, p[P3(k)], t_k, den[P3(k)], qs2_k)
                w3_k = VENFAC(p[P3(k)], t_k, den[P3(k)])

                # warm rain processes
                supsat::Float32 = MAX(q_k, qmin) - qs1_k
                satdt::Float32 = supsat / dtcld
                # praut
                if qc_k > qc0
                    praut_reg = qck1 * expf(logf(qc_k) * ((7.0f0 / 3.0f0)))
                    praut_reg = MIN(praut_reg, qc_k / dtcld)
                end
                # pracw
                if qr_k > qcrmin && qc_k > qmin
                    pracw_reg = MIN(pacrr * gk(rslope3r, k) * gk(rslopebr, k) * qc_k * gk(denfac, k), qc_k / dtcld)
                end
                # prevp
                if qr_k > 0.0f0
                    coeres = gk(rslope2r, k) * sqrtf(gk(rsloper, k) * gk(rslopebr, k))
                    prevp_reg = (gk(rh1, k) - 1.0f0) * (precr1 * gk(rslope2r, k) + precr2 * w3_k * coeres) / w1_k
                    if prevp_reg < 0.0f0
                        prevp_reg = MAX(prevp_reg, -qr_k / dtcld)
                        prevp_reg = MAX(prevp_reg, satdt / 2.0f0)
                    else
                        prevp_reg = MIN(prevp_reg, satdt / 2.0f0)
                    end
                end

                # cold rain processes
                rdtcld::Float32 = 1.0f0 / dtcld
                supsat = MAX(q_k, qmin) - qs2_k
                satdt = supsat / dtcld
                ifsat = Int32(0)
                temp2::Float32 = (den[P3(k)] * MAX(qi_k, qmin))
                temp2 = sqrtf(sqrtf(temp2 * temp2 * temp2))
                xni = sk(xni, k, MIN(MAX(5.38f7 * temp2, 1.0f3), 1.0f6))
                eacrs::Float32 = expf(0.07f0 * (-supcol2))
                # psacw
                if qs_k > qcrmin && qc_k > qmin
                    psacw_reg = MIN(pacrc * gk(n0sfac, k) * gk(rslope3s, k) * gk(rslopebs, k) * qc_k * gk(denfac, k),
                                    qc_k * rdtcld)
                end
                if supcol2 > 0
                    if qs_k > qcrmin && qi_k > qmin
                        xmi = den[P3(k)] * qi_k / gk(xni, k)
                        diameter = MIN(dicon * sqrtf(xmi), dimax)
                        vt2i = 1.49f4 * powf(diameter, 1.31f0)
                        vt2s = pvts * gk(rslopebs, k) * gk(denfac, k)
                        # psaci
                        acrfac = 2.0f0 * gk(rslope3s, k) + 2.0f0 * diameter * gk(rslope2s, k) +
                                 diameter * diameter * gk(rslopes, k)
                        psaci_reg = PI * qi_k * eacrs * n0s * gk(n0sfac, k) * abs(vt2s - vt2i) * acrfac * 0.25f0
                    end
                    # pidep
                    if qi_k > 0 && ifsat != 1
                        xmi = den[P3(k)] * qi_k / gk(xni, k)
                        diameter = dicon * sqrtf(xmi)
                        pidep_reg = 4.0f0 * diameter * gk(xni, k) * (gk(rh2, k) - 1.0f0) / w2_k
                        supice = satdt - prevp_reg
                        if pidep_reg < 0.0f0
                            pidep_reg = MAX(MAX(pidep_reg, satdt * 0.5f0), supice)
                            pidep_reg = MAX(pidep_reg, -qi_k * rdtcld)
                        else
                            pidep_reg = MIN(MIN(pidep_reg, satdt * 0.5f0), supice)
                        end
                        if abs(prevp_reg + pidep_reg) >= abs(satdt); ifsat = Int32(1); end
                    end
                    # psdep
                    if qs_k > 0.0f0 && ifsat != 1
                        coeres = gk(rslope2s, k) * sqrtf(gk(rslopes, k) * gk(rslopebs, k))
                        psdep_reg = (gk(rh2, k) - 1.0f0) * gk(n0sfac, k) *
                                    (precs1 * gk(rslope2s, k) + precs2 * w3_k * coeres) / w2_k
                        supice = satdt - prevp_reg - pidep_reg
                        if psdep_reg < 0.0f0
                            psdep_reg = MAX(psdep_reg, -qs_k * rdtcld)
                            psdep_reg = MAX(MAX(psdep_reg, satdt * 0.5f0), supice)
                        else
                            psdep_reg = MIN(MIN(psdep_reg, satdt * 0.5f0), supice)
                        end
                        if abs(prevp_reg + pidep_reg + psdep_reg) >= abs(satdt); ifsat = Int32(1); end
                    end
                    # pigen
                    if supsat > 0 && ifsat != 1
                        supice = satdt - prevp_reg - pidep_reg - psdep_reg
                        xni0 = 1.0f3 * expf(0.1f0 * supcol2)
                        roqi0 = 4.92f-11 * expf(logf(xni0) * (1.33f0))
                        pigen_reg = MAX(0.0f0, (roqi0 / den[P3(k)] - MAX(qi_k, 0.0f0)) * rdtcld)
                        pigen_reg = MIN(MIN(pigen_reg, satdt), supice)
                    end
                    # psaut
                    if qi_k > 0.0f0
                        qimax = roqimax / den[P3(k)]
                        psaut_reg = MAX(0.0f0, (qi_k - qimax) * rdtcld)
                    end
                end
                # psevp
                if supcol2 < 0.0f0
                    if qs_k > 0.0f0 && gk(rh1, k) < 1.0f0
                        psevp_reg = psdep_reg * w2_k / w1_k
                    end
                    psevp_reg = MIN(MAX(psevp_reg, -qs_k * rdtcld), 0.0f0)
                end

                # mass conservation and feedback to the large scale
                if t_k <= t0c
                    value = MAX(qmin, qc_k)
                    source = (praut_reg + pracw_reg + psacw_reg) * dtcld
                    if source > value
                        factor = value / source
                        praut_reg = praut_reg * factor
                        pracw_reg = pracw_reg * factor
                        psacw_reg = psacw_reg * factor
                    end
                    value = MAX(qmin, qi_k)
                    source = (psaut_reg + psaci_reg - pigen_reg - pidep_reg) * dtcld
                    if source > value
                        factor = value / source
                        psaut_reg = psaut_reg * factor
                        psaci_reg = psaci_reg * factor
                        pigen_reg = pigen_reg * factor
                        pidep_reg = pidep_reg * factor
                    end
                    value = MAX(qmin, qr_k)
                    source = (-praut_reg + pracw_reg - prevp_reg) * dtcld
                    if source > value
                        factor = value / source
                        praut_reg = praut_reg * factor
                        pracw_reg = pracw_reg * factor
                        prevp_reg = prevp_reg * factor
                    end
                    value = MAX(qmin, qs_k)
                    source = (-psdep_reg + psaut_reg - psaci_reg - psacw_reg) * dtcld
                    if source > value
                        factor = value / source
                        psdep_reg = psdep_reg * factor
                        psaut_reg = psaut_reg * factor
                        psaci_reg = psaci_reg * factor
                        psacw_reg = psacw_reg * factor
                    end
                    w3_k = -(prevp_reg + psdep_reg + pigen_reg + pidep_reg)
                    q_k = q_k + w3_k * dtcld
                    qc_k = MAX(qc_k - (praut_reg + pracw_reg + psacw_reg) * dtcld, 0.0f0)
                    qr_k = MAX(qr_k + (praut_reg + pracw_reg + prevp_reg) * dtcld, 0.0f0)
                    qi_k = MAX(qi_k - (psaut_reg + psaci_reg - pigen_reg - pidep_reg) * dtcld, 0.0f0)
                    qs_k = MAX(qs_k + (psdep_reg + psaut_reg + psaci_reg + psacw_reg) * dtcld, 0.0f0)
                    xlf = xls - xl_k
                    xlwork2 = -xls * (psdep_reg + pidep_reg + pigen_reg) - xl_k * prevp_reg - xlf * psacw_reg
                    t_k = t_k - xlwork2 / cpm_k * dtcld
                else
                    value = MAX(qmin, qc_k)
                    source = (praut_reg + pracw_reg + psacw_reg) * dtcld
                    if source > value
                        factor = value / source
                        praut_reg = praut_reg * factor
                        pracw_reg = pracw_reg * factor
                        psacw_reg = psacw_reg * factor
                    end
                    value = MAX(qmin, qr_k)
                    source = (-praut_reg - pracw_reg - prevp_reg - psacw_reg) * dtcld
                    if source > value
                        factor = value / source
                        praut_reg = praut_reg * factor
                        pracw_reg = pracw_reg * factor
                        prevp_reg = prevp_reg * factor
                        psacw_reg = psacw_reg * factor
                    end
                    value = MAX(qcrmin, qs_k)
                    source = (-psevp_reg) * dtcld
                    if source > value
                        factor = value / source
                        psevp_reg = psevp_reg * factor
                    end
                    w3_k = -(prevp_reg + psevp_reg)
                    q_k = q_k + w3_k * dtcld
                    qc_k = MAX(qc_k - (praut_reg + pracw_reg + psacw_reg) * dtcld, 0.0f0)
                    qr_k = MAX(qr_k + (praut_reg + pracw_reg + prevp_reg + psacw_reg) * dtcld, 0.0f0)
                    qs_k = MAX(qs_k + psevp_reg * dtcld, 0.0f0)
                    xlf = xls - xl_k
                    xlwork2 = -xl_k * (prevp_reg + psevp_reg)
                    t_k = t_k - xlwork2 / cpm_k * dtcld
                end
                # inline expansion for fpvs
                ttp = t0c + 0.01f0
                dldt = cvap - cliq
                xa = -dldt / rv
                xb = xa + hvap / (rv * ttp)
                dldti = cvap - cice
                xai = -dldti / rv
                xbi = xai + hsub / (rv * ttp)
                tr = ttp / t_k
                qs1_k = psat * expf(logf(tr) * (xa)) * expf(xb * (1.0f0 - tr))
                qs1_k = ep2 * qs1_k / (p[P3(k)] - qs1_k)
                qs1_k = MAX(qs1_k, qmin)

                # pcond
                w1_k = ((MAX(q_k, qmin) - (qs1_k)) /
                        (1.0f0 + (xl_k) * (xl_k) / (rv * (cpm_k)) * (qs1_k) / ((t_k) * (t_k))))
                pcond_reg = MIN(MAX(w1_k / dtcld, 0.0f0), MAX(q_k, 0.0f0) / dtcld)
                if qc_k > 0.0f0 && w1_k < 0.0f0
                    pcond_reg = MAX(w1_k, -qc_k) / dtcld
                end
                q_k = q_k - pcond_reg * dtcld
                qc_k = MAX(qc_k + pcond_reg * dtcld, 0.0f0)
                t_k = t_k + pcond_reg * xl_k / cpm_k * dtcld

                # padding for small values
                if qc_k <= qmin; qc_k = 0.0f0; end
                if qi_k <= qmin; qi_k = 0.0f0; end

                q[P3(k)] = q_k
                t = sk(t, k, t_k)
                qr[P3(k)] = qr_k
                qc[P3(k)] = qc_k
                qs[P3(k)] = qs_k
                qi[P3(k)] = qi_k
                qs1 = sk(qs1, k, qs1_k)
            end
        end

        for k in kps-Int32(1):kpe-Int32(1)
            th[P3(k)] = gk(t, k) / pii[P3(k)]
        end
    end
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    delt = 10.0f0
    ims = 0; ime = 59; jms = 0; jme = 45; kms = 0; kme = 2
    ips = 0; ipe = 59; jps = 0; jpe = 45; kps = 0; kpe = 2
    d3 = (ime - ims + 1) * (jme - jms + 1) * (kme - kms + 1)
    d2 = (ime - ims + 1) * (jme - jms + 1)
    dipe = Int32(ipe - ips + 1); djpe = Int32(jpe - jps + 1); dkpe = Int32(kpe - kps + 1)
    o = Int32(1)
    # kernel bounds as in main.cu: (dips+1, dipe), ... for ids/ims/ips alike
    bounds = (o, dipe, o, djpe, o, dkpe, o, dipe, o, djpe, o, dkpe, o, dipe, o, djpe, o, dkpe)
    nitems = Int(dipe) * Int(djpe)
    v0 = Float32(0.001)   # TODEV: A[i] = 0.001

    run(a) = JACC.parallel_for(range = nitems, f = wsm, args = (a..., delt, bounds),
                               sync = false, shmem_size = 0, threads = 64)  # 8x8 blocks
    newarrays() = (ntuple(_ -> JACC.array(fill(v0, d3)), 10)..., ntuple(_ -> JACC.array(fill(v0, d2)), 5)...)
    # JIT warm-up on scratch arrays (the original times its first, cold launch)
    w = newarrays(); run(w); JACC.synchronize(); foreach(finalize, w)

    rain_sum = 0.0f0; snow_sum = 0.0f0
    time = 0
    rain = Vector{Float32}(undef, d2); snow = Vector{Float32}(undef, d2)
    for _ in 1:repeat
        # th, pii, q, qc, qi, qr, qs, den, p, delz (d3); rain, rainncv, sr, snow, snowncv (d2)
        a = newarrays()
        time += elapsed_ns(() -> run(a))
        copyto!(rain, a[11]); copyto!(snow, a[14])
        rain_sum = snow_sum = 0.0f0
        for i in 1:d2
            rain_sum += rain[i]
            snow_sum += snow[i]
        end
        foreach(finalize, a)
    end
    @printf("Average kernel execution time: %f (ms)\n", (time * 1e-6) / repeat)
    @printf("Checksum: rain = %f snow = %f\n", rain_sum, snow_sum)
end

main(ARGS)
