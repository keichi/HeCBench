# testSNAP: prototype of the SNAP force kernel (bispectrum components and their
# derivatives) on the 2J14_W reference data, ported from testSNAP-cuda (same
# kernels as testSNAP-omp). Usage: julia --project=../jacc-common main.jl [--nsteps N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA build compiles with -DREFDATA_TWOJ=14; the header is parsed at run time.
const REFDATA = joinpath(@__DIR__, "..", "testSNAP-omp", "refdata_2J14_W.h")

const MY_PI = 3.14159265358979323846
const RFAC0 = 0.99363
const RMIN0 = 0.0
const NMAXFACTORIAL = 167

const NFAC_TABLE = [
    1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800,
    479001600, 6227020800, 87178291200, 1307674368000, 20922789888000,
    355687428096000, 6.402373705728e+15, 1.21645100408832e+17,
    2.43290200817664e+18, 5.10909421717094e+19, 1.12400072777761e+21,
    2.5852016738885e+22, 6.20448401733239e+23, 1.5511210043331e+25,
    4.03291461126606e+26, 1.08888694504184e+28, 3.04888344611714e+29,
    8.8417619937397e+30, 2.65252859812191e+32, 8.22283865417792e+33,
    2.63130836933694e+35, 8.68331761881189e+36, 2.95232799039604e+38,
    1.03331479663861e+40, 3.71993326789901e+41, 1.37637530912263e+43,
    5.23022617466601e+44, 2.03978820811974e+46]  # nmaxfactorial = 39

function factorial_tab(n)
    (n < 0 || n > NMAXFACTORIAL) && exit(1)
    return Float64(NFAC_TABLE[n + 1])
end

function deltacg(j1, j2, j)
    sfaccg = factorial_tab((j1 + j2 + j) ÷ 2 + 1)
    return sqrt(factorial_tab((j1 + j2 - j) ÷ 2) * factorial_tab((j1 - j2 + j) ÷ 2) *
                factorial_tab((-j1 + j2 + j) ÷ 2) / sfaccg)
end

function compute_ncoeff(twojmax)
    ncount = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        j >= j1 && (ncount += 1)
    end
    return ncount
end

# --- reference data (C designated initialiser in refdata_2J14_W.h) ---
function read_refdata(path)
    txt = read(path, String)
    def(name) = parse(Int, match(Regex("#define REFDATA_$name (\\d+)"), txt)[1])
    function block(name, T)
        m = match(Regex("\\.$name = \\{([^}]*)\\}"), txt)
        return [parse(T, s) for s in split(m[1], r"[\s,]+"; keepempty = false)]
    end
    return (ninside = def("NINSIDE"), ncoeff = def("NCOEFF"), nlocal = def("NLOCAL"),
            nghost = def("NGHOST"),
            twojmax = parse(Int, match(r"\.twojmax = (\d+)", txt)[1]),
            rcutfac = parse(Float64, match(r"\.rcutfac = ([^,\s]+)", txt)[1]),
            coeff = block("coeff", Float64), jlist = block("jlist", Int),
            rij = block("rij", Float64), fj = block("fj", Float64))
end

# COMPLEX arrays are interleaved Float64 (re, im) so each part is an atomic element.
@inline cre(k::Int32) = k + k + Int32(1)
@inline cim(k::Int32) = k + k + Int32(2)

@inline function compute_sfac(r, rcut, switch_flag::Int32)
    switch_flag == Int32(0) && return 1.0
    if switch_flag == Int32(1)
        if r <= RMIN0
            return 1.0
        elseif r > rcut
            return 0.0
        else
            rcutfac = MY_PI / (rcut - RMIN0)
            return 0.5 * (cos((r - RMIN0) * rcutfac) + 1.0)
        end
    end
    return 0.0
end

@inline function compute_dsfac(r, rcut, switch_flag::Int32)
    switch_flag == Int32(0) && return 0.0
    if switch_flag == Int32(1)
        if r <= RMIN0
            return 0.0
        elseif r > rcut
            return 0.0
        else
            rcutfac = MY_PI / (rcut - RMIN0)
            return -0.5 * sin((r - RMIN0) * rcutfac) * rcutfac
        end
    end
    return 0.0
end

@inline zero_kernel(i, a) = (@inbounds a[i] = 0.0; nothing)

@inline function set_ulisttot_kernel(i, ulisttot, idxu_block, num_atoms::Int32, twojmax::Int32, wself::Float64)
    natom = (i - 1) % Int32
    @inbounds for j in Int32(0):twojmax
        jju = idxu_block[j + 1]
        for ma in Int32(0):j
            k = natom + num_atoms * jju
            ulisttot[cre(k)] = wself
            ulisttot[cim(k)] = 0.0
            jju += j + Int32(2)
        end
    end
    return nothing
end

# One work item per (natom, nbor), natom fastest (CUDA's threadIdx.x).
@inline function update_ulisttot_kernel(i, rij, rcutij, wj, ulist_parity, idxu_block, rootpqarray,
                                        ulist, ulisttot, num_atoms::Int32, num_nbor::Int32,
                                        switch_flag::Int32, twojmax::Int32, jdimpq::Int32)
    nbor, natom = divrem((i - 1) % Int32, num_atoms)
    nn = num_atoms * num_nbor
    base = natom + num_atoms * nbor           # ULIST_INDEX(natom, nbor, 0)
    i2 = natom + num_atoms * nbor             # INDEX_2D(natom, nbor)
    UL(jju) = base + nn * jju
    RP(a, b) = a + jdimpq * b + Int32(1)
    @inbounds begin
        x = rij[base + Int32(1)]
        y = rij[base + nn + Int32(1)]
        z = rij[base + Int32(2) * nn + Int32(1)]
        rsq = x * x + y * y + z * z
        r = sqrt(rsq)
        theta0 = (r - RMIN0) * RFAC0 * MY_PI / (rcutij[i2 + Int32(1)] - RMIN0)
        z0 = r / tan(theta0)

        r0inv = 1.0 / sqrt(r * r + z0 * z0)
        a_r = r0inv * z0
        a_i = -r0inv * z
        b_r = r0inv * y
        b_i = -r0inv * x

        ulist[cre(UL(Int32(0)))] = 1.0
        ulist[cim(UL(Int32(0)))] = 0.0

        jju = Int32(1)
        for j in Int32(1):twojmax
            deljju = j + Int32(1)
            mb = Int32(0)
            while Int32(2) * mb <= j
                ulist[cre(UL(jju))] = 0.0
                ulist[cim(UL(jju))] = 0.0
                jju += deljju
                mb += Int32(1)
            end
            ncolhalf = deljju ÷ Int32(2)
            jju += deljju * ncolhalf
        end

        jju = Int32(1)
        jjup = Int32(0)
        for j in Int32(1):twojmax
            deljju = j + Int32(1)
            deljjup = j
            mb_max = (j + Int32(1)) ÷ Int32(2)
            ma_max = j
            m_max = ma_max * mb_max
            for m_iter in Int32(0):(m_max - Int32(1))
                mb, ma = divrem(m_iter, ma_max)
                kp = UL(jjup)
                up_r = ulist[cre(kp)]
                up_i = ulist[cim(kp)]

                k = UL(jju)
                rootpq = rootpqarray[RP(j - ma, j - mb)]
                ulist[cre(k)] += rootpq * (a_r * up_r + a_i * up_i)
                ulist[cim(k)] += rootpq * (a_r * up_i - a_i * up_r)

                k1 = UL(jju + Int32(1))
                rootpq = rootpqarray[RP(ma + Int32(1), j - mb)]
                ulist[cre(k1)] = -rootpq * (b_r * up_r + b_i * up_i)
                ulist[cim(k1)] = -rootpq * (b_r * up_i - b_i * up_r)

                if Int32(2) * (mb + Int32(1)) == j
                    k2 = UL(jju + deljju)
                    rootpq = rootpqarray[RP(j - ma, mb + Int32(1))]
                    ulist[cre(k2)] += rootpq * (b_r * up_r - b_i * up_i)
                    ulist[cim(k2)] += rootpq * (b_r * up_i + b_i * up_r)

                    k3 = UL(jju + deljju + Int32(1))
                    rootpq = rootpqarray[RP(ma + Int32(1), mb + Int32(1))]
                    ulist[cre(k3)] = rootpq * (a_r * up_r - a_i * up_i)
                    ulist[cim(k3)] = rootpq * (a_r * up_i + a_i * up_r)
                end

                jju += Int32(1)
                jjup += Int32(1)
                ma == ma_max - Int32(1) && (jju += Int32(1))
            end

            # copy left side to right side with inversion symmetry VMK 4.4(2)
            jjui = idxu_block[j + Int32(1)]
            jjuip = jjui + (j + Int32(1)) * (j + Int32(1)) - Int32(1)
            mb = Int32(0)
            while Int32(2) * mb < j
                for ma in Int32(0):j
                    par = ulist_parity[jjui + Int32(1)]
                    ks = UL(jjui)
                    kd = UL(jjuip)
                    ulist[cre(kd)] = par * ulist[cre(ks)]
                    ulist[cim(kd)] = par * -ulist[cim(ks)]
                    jjui += Int32(1)
                    jjuip -= Int32(1)
                end
                mb += Int32(1)
            end

            j % Int32(2) == Int32(0) && (jju += deljju)
            ncolhalf = deljju ÷ Int32(2)
            jju += deljju * ncolhalf
            ncolhalfp = deljjup ÷ Int32(2)
            jjup += deljjup * ncolhalfp
        end

        sfac = compute_sfac(r, rcutij[i2 + Int32(1)], switch_flag)
        sfac *= wj[i2 + Int32(1)]

        for j in Int32(0):twojmax
            jju = idxu_block[j + Int32(1)]
            for mb in Int32(0):j, ma in Int32(0):j
                k = UL(jju)
                kt = natom + num_atoms * jju
                JACC.@atomic :monotonic ulisttot[cre(kt)] += sfac * ulist[cre(k)]
                JACC.@atomic :monotonic ulisttot[cim(kt)] += sfac * ulist[cim(k)]
                jju += Int32(1)
            end
        end
    end
    return nothing
end

# One work item per (natom, jjz), natom fastest.
@inline function compute_yi_kernel(i, idxz, idxzbeta, cglist, idxcg_block, idxu_block, idxdu_block,
                                   ulisttot, ylist, num_atoms::Int32, idxz_max::Int32, jdim::Int32)
    jjz, natom = divrem((i - 1) % Int32, num_atoms)
    IZ(b) = jjz + idxz_max * b + Int32(1)
    U2(jju) = natom + num_atoms * jju
    @inbounds begin
        j1 = idxz[IZ(Int32(0))]
        j2 = idxz[IZ(Int32(1))]
        j = idxz[IZ(Int32(2))]
        ma1min = idxz[IZ(Int32(3))]
        ma2max = idxz[IZ(Int32(4))]
        na = idxz[IZ(Int32(5))]
        mb1min = idxz[IZ(Int32(6))]
        mb2max = idxz[IZ(Int32(7))]
        nb = idxz[IZ(Int32(8))]

        betaj = idxzbeta[jjz + Int32(1)]
        cgoff = idxcg_block[j1 + jdim * j2 + jdim * jdim * j + Int32(1)] + Int32(1)

        mb = (Int32(2) * (mb1min + mb2max) - j1 - j2 + j) ÷ Int32(2)
        ma = (Int32(2) * (ma1min + ma2max) - j1 - j2 + j) ÷ Int32(2)
        jjdu = idxdu_block[j + Int32(1)] + (j + Int32(1)) * mb + ma

        jju1 = idxu_block[j1 + Int32(1)] + (j1 + Int32(1)) * mb1min
        jju2 = idxu_block[j2 + Int32(1)] + (j2 + Int32(1)) * mb2max
        icgb = mb1min * (j2 + Int32(1)) + mb2max

        ztmp_r = 0.0
        ztmp_i = 0.0
        for ib in Int32(0):(nb - Int32(1))
            suma1_r = 0.0
            suma1_i = 0.0
            ma1 = ma1min
            ma2 = ma2max
            icga = ma1min * (j2 + Int32(1)) + ma2max
            for ia in Int32(0):(na - Int32(1))
                k1 = U2(jju1 + ma1)
                k2 = U2(jju2 + ma2)
                u1r = ulisttot[cre(k1)]; u1i = ulisttot[cim(k1)]
                u2r = ulisttot[cre(k2)]; u2i = ulisttot[cim(k2)]
                cg = cglist[cgoff + icga]
                suma1_r += cg * (u1r * u2r - u1i * u2i)
                suma1_i += cg * (u1r * u2i + u1i * u2r)
                ma1 += Int32(1)
                ma2 -= Int32(1)
                icga += j2
            end
            cgb = cglist[cgoff + icgb]
            ztmp_r += cgb * suma1_r
            ztmp_i += cgb * suma1_i
            jju1 += j1 + Int32(1)
            jju2 -= j2 + Int32(1)
            icgb += j2
        end

        ky = U2(jjdu)
        JACC.@atomic :monotonic ylist[cre(ky)] += betaj * ztmp_r
        JACC.@atomic :monotonic ylist[cim(ky)] += betaj * ztmp_i
    end
    return nothing
end

@inline function compute_duidrj_kernel(i, wj, rij, rcutij, rootpqarray, ulist, dulist,
                                       num_atoms::Int32, num_nbor::Int32, twojmax::Int32,
                                       idxdu_max::Int32, jdimpq::Int32, switch_flag::Int32)
    nbor, natom = divrem((i - 1) % Int32, num_atoms)
    nn = num_atoms * num_nbor
    base = natom + num_atoms * nbor
    i2 = natom + num_atoms * nbor
    UL(jju) = base + nn * jju
    DU(jjdu, k) = base + nn * jjdu + nn * idxdu_max * k   # k 0-based
    RP(a, b) = a + jdimpq * b + Int32(1)
    @inbounds begin
        wj_in = wj[i2 + Int32(1)]
        rcut = rcutij[i2 + Int32(1)]
        x = rij[base + Int32(1)]
        y = rij[base + nn + Int32(1)]
        z = rij[base + Int32(2) * nn + Int32(1)]
        rsq = x * x + y * y + z * z
        r = sqrt(rsq)
        rscale0 = RFAC0 * MY_PI / (rcut - RMIN0)
        theta0 = (r - RMIN0) * rscale0
        cs = cos(theta0)
        sn = sin(theta0)
        z0 = r * cs / sn
        dz0dr = z0 / r - (r * rscale0) * (rsq + z0 * z0) / rsq

        # compute_duarray
        rinv = 1.0 / r
        ux = x * rinv
        uy = y * rinv
        uz = z * rinv

        r0inv = 1.0 / sqrt(r * r + z0 * z0)
        a_r = z0 * r0inv
        a_i = -z * r0inv
        b_r = y * r0inv
        b_i = -x * r0inv

        dr0invdr = -(r0inv^3.0) * (r + z0 * dz0dr)
        dr0inv = (dr0invdr * ux, dr0invdr * uy, dr0invdr * uz)
        dz0 = (dz0dr * ux, dz0dr * uy, dz0dr * uz)
        da_r = (dz0[1] * r0inv + z0 * dr0inv[1], dz0[2] * r0inv + z0 * dr0inv[2],
                dz0[3] * r0inv + z0 * dr0inv[3])
        da_i = (-z * dr0inv[1], -z * dr0inv[2], -z * dr0inv[3] + -r0inv)
        db_r = (y * dr0inv[1], y * dr0inv[2] + r0inv, y * dr0inv[3])
        db_i = (-x * dr0inv[1] + -r0inv, -x * dr0inv[2], -x * dr0inv[3])

        for k in Int32(0):Int32(2)
            d = DU(Int32(0), k)
            dulist[cre(d)] = 0.0
            dulist[cim(d)] = 0.0
        end

        jju = Int32(1)
        jjdu = Int32(1)
        for j in Int32(1):twojmax
            deljju = j + Int32(1)
            mb = Int32(0)
            while Int32(2) * mb <= j
                for k in Int32(0):Int32(2)
                    d = DU(jjdu, k)
                    dulist[cre(d)] = 0.0
                    dulist[cim(d)] = 0.0
                end
                jju += deljju
                jjdu += deljju
                mb += Int32(1)
            end
            ncolhalf = deljju ÷ Int32(2)
            jju += deljju * ncolhalf
        end

        jju = Int32(1)
        jjdu = Int32(1)
        jjup = Int32(0)
        jjdup = Int32(0)
        for j in Int32(1):twojmax
            deljju = j + Int32(1)
            deljjup = j
            mb = Int32(0)
            while Int32(2) * mb < j
                for ma in Int32(0):(j - Int32(1))
                    kp = UL(jjup)
                    up_r = ulist[cre(kp)]
                    up_i = ulist[cim(kp)]

                    rootpq = rootpqarray[RP(j - ma, j - mb)]
                    for k in Int32(0):Int32(2)
                        dp = DU(jjdup, k)
                        d = DU(jjdu, k)
                        dpr = dulist[cre(dp)]; dpi = dulist[cim(dp)]
                        dulist[cre(d)] += rootpq * (da_r[k + 1] * up_r + da_i[k + 1] * up_i +
                                                    a_r * dpr + a_i * dpi)
                        dulist[cim(d)] += rootpq * (da_r[k + 1] * up_i - da_i[k + 1] * up_r +
                                                    a_r * dpi - a_i * dpr)
                    end

                    rootpq = rootpqarray[RP(ma + Int32(1), j - mb)]
                    for k in Int32(0):Int32(2)
                        dp = DU(jjdup, k)
                        d = DU(jjdu + Int32(1), k)
                        dpr = dulist[cre(dp)]; dpi = dulist[cim(dp)]
                        dulist[cre(d)] = -rootpq * (db_r[k + 1] * up_r + db_i[k + 1] * up_i +
                                                    b_r * dpr + b_i * dpi)
                        dulist[cim(d)] = -rootpq * (db_r[k + 1] * up_i - db_i[k + 1] * up_r +
                                                    b_r * dpi - b_i * dpr)
                    end

                    if Int32(2) * (mb + Int32(1)) == j
                        rootpq = rootpqarray[RP(j - ma, mb + Int32(1))]
                        for k in Int32(0):Int32(2)
                            dp = DU(jjdup, k)
                            d = DU(jjdu + deljju, k)
                            dpr = dulist[cre(dp)]; dpi = dulist[cim(dp)]
                            dulist[cre(d)] += rootpq * (db_r[k + 1] * up_r - db_i[k + 1] * up_i +
                                                        b_r * dpr - b_i * dpi)
                            dulist[cim(d)] += rootpq * (db_r[k + 1] * up_i + db_i[k + 1] * up_r +
                                                        b_r * dpi + b_i * dpr)
                        end

                        rootpq = rootpqarray[RP(ma + Int32(1), mb + Int32(1))]
                        for k in Int32(0):Int32(2)
                            dp = DU(jjdup, k)
                            d = DU(jjdu + Int32(1) + deljju, k)
                            dpr = dulist[cre(dp)]; dpi = dulist[cim(dp)]
                            dulist[cre(d)] = rootpq * (da_r[k + 1] * up_r - da_i[k + 1] * up_i +
                                                       a_r * dpr - a_i * dpi)
                            dulist[cim(d)] = rootpq * (da_r[k + 1] * up_i + da_i[k + 1] * up_r +
                                                       a_r * dpi + a_i * dpr)
                        end
                    end

                    jju += Int32(1)
                    jjup += Int32(1)
                    jjdu += Int32(1)
                    jjdup += Int32(1)
                end
                jju += Int32(1)
                jjdu += Int32(1)
                mb += Int32(1)
            end
            if j % Int32(2) == Int32(0)
                jju += deljju
                jjdu += deljju
            end
            ncolhalf = deljju ÷ Int32(2)
            jju += deljju * ncolhalf
            ncolhalfp = deljjup ÷ Int32(2)
            jjup += deljjup * ncolhalfp
        end

        sfac = compute_sfac(r, rcut, switch_flag) * wj_in
        dsfac = compute_dsfac(r, rcut, switch_flag) * wj_in
        uu = (ux, uy, uz)
        jju = Int32(0)
        jjdu = Int32(0)
        for j in Int32(0):twojmax
            deljju = j + Int32(1)
            mb = Int32(0)
            while Int32(2) * mb <= j
                for ma in Int32(0):j
                    ku = UL(jju)
                    ur = ulist[cre(ku)]; ui = ulist[cim(ku)]
                    for k in Int32(0):Int32(2)
                        d = DU(jjdu, k)
                        dulist[cre(d)] = dsfac * ur * uu[k + 1] + sfac * dulist[cre(d)]
                        dulist[cim(d)] = dsfac * ui * uu[k + 1] + sfac * dulist[cim(d)]
                    end
                    jju += Int32(1)
                    jjdu += Int32(1)
                end
                mb += Int32(1)
            end
            ncolhalf = deljju ÷ Int32(2)
            jju += deljju * ncolhalf
        end
    end
    return nothing
end

@inline function compute_deidrj_kernel(i, idxdu_block, dulist, ylist, dedr, num_atoms::Int32,
                                       num_nbor::Int32, twojmax::Int32, idxdu_max::Int32)
    nbor, natom = divrem((i - 1) % Int32, num_atoms)
    nn = num_atoms * num_nbor
    base = natom + num_atoms * nbor
    DU(jjdu, k) = base + nn * jjdu + nn * idxdu_max * k
    @inbounds begin
        e0 = 0.0; e1 = 0.0; e2 = 0.0   # dedr[k] accumulated in registers, same order
        for j in Int32(0):twojmax
            jjdu = idxdu_block[j + Int32(1)]
            mb = Int32(0)
            while Int32(2) * mb < j
                for ma in Int32(0):j
                    ky = natom + num_atoms * jjdu
                    yr = ylist[cre(ky)]; yi = ylist[cim(ky)]
                    d0 = DU(jjdu, Int32(0)); d1 = DU(jjdu, Int32(1)); d2 = DU(jjdu, Int32(2))
                    e0 += dulist[cre(d0)] * yr + dulist[cim(d0)] * yi
                    e1 += dulist[cre(d1)] * yr + dulist[cim(d1)] * yi
                    e2 += dulist[cre(d2)] * yr + dulist[cim(d2)] * yi
                    jjdu += Int32(1)
                end
                mb += Int32(1)
            end
            if j % Int32(2) == Int32(0)
                mb = j ÷ Int32(2)
                for ma in Int32(0):(mb - Int32(1))
                    ky = natom + num_atoms * jjdu
                    yr = ylist[cre(ky)]; yi = ylist[cim(ky)]
                    d0 = DU(jjdu, Int32(0)); d1 = DU(jjdu, Int32(1)); d2 = DU(jjdu, Int32(2))
                    e0 += dulist[cre(d0)] * yr + dulist[cim(d0)] * yi
                    e1 += dulist[cre(d1)] * yr + dulist[cim(d1)] * yi
                    e2 += dulist[cre(d2)] * yr + dulist[cim(d2)] * yi
                    jjdu += Int32(1)
                end
                ky = natom + num_atoms * jjdu
                yr = ylist[cre(ky)]; yi = ylist[cim(ky)]
                d0 = DU(jjdu, Int32(0)); d1 = DU(jjdu, Int32(1)); d2 = DU(jjdu, Int32(2))
                e0 += (dulist[cre(d0)] * yr + dulist[cim(d0)] * yi) * 0.5
                e1 += (dulist[cre(d1)] * yr + dulist[cim(d1)] * yi) * 0.5
                e2 += (dulist[cre(d2)] * yr + dulist[cim(d2)] * yi) * 0.5
                jjdu += Int32(1)
            end
        end
        dedr[base + Int32(1)] = e0 * 2.0
        dedr[base + nn + Int32(1)] = e1 * 2.0
        dedr[base + Int32(2) * nn + Int32(1)] = e2 * 2.0
    end
    return nothing
end

function main(args)
    nsteps = 1
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-h" || a == "--help"
            print("TestSNAP 1.0 (stand-alone SNAP force kernel)\n\n")
            print("The following optional command-line switches override default values\n")
            print("-ns, --nsteps <val>: set the number of force calls to val (default 1)\n")
            exit(0)
        elseif a == "-ns" || a == "--nsteps"
            i += 1
            nsteps = something(tryparse(Int, args[i]), 0)
        else
            @printf("ERROR: Unknown command line argument: %s\n", a)
            exit(1)
        end
        i += 1
    end

    refdata = read_refdata(REFDATA)
    switch_flag = Int32(1)
    ninside = refdata.ninside
    ncoeff = refdata.ncoeff
    nlocal = refdata.nlocal
    nghost = refdata.nghost
    ntotal = nlocal + nghost
    twojmax = refdata.twojmax
    rcutfac = refdata.rcutfac
    wself = 1.0
    num_atoms = nlocal
    num_nbor = ninside

    beta = refdata.coeff[2:end]   # omit beta0
    jdim = twojmax + 1

    idxcg_block = zeros(Int32, jdim^3)
    idxcg_count = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        idxcg_block[j1 + j2 * jdim + jdim * jdim * j + 1] = idxcg_count
        idxcg_count += (j1 + 1) * (j2 + 1)
    end
    idxcg_max = idxcg_count

    idxu_block = zeros(Int32, jdim)
    idxu_count = 0
    for j in 0:twojmax
        idxu_block[j + 1] = idxu_count
        idxu_count += (j + 1) * (j + 1)
    end
    idxu_max = idxu_count

    ulist_parity = zeros(Int32, idxu_max)
    idxu_count = 0
    for j in 0:twojmax
        mbpar = 1
        for mb in 0:j
            mapar = mbpar
            for ma in 0:j
                ulist_parity[idxu_count + 1] = mapar
                mapar = -mapar
                idxu_count += 1
            end
            mbpar = -mbpar
        end
    end

    idxdu_block = zeros(Int32, jdim)
    idxdu_count = 0
    for j in 0:twojmax
        idxdu_block[j + 1] = idxdu_count
        idxdu_count += (j ÷ 2 + 1) * (j + 1)
    end
    idxdu_max = idxdu_count

    idxb_block = zeros(Int, jdim^3)
    idxb_count = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        j < j1 && continue
        idxb_block[j1 * jdim * jdim + j2 * jdim + j + 1] = idxb_count
        idxb_count += 1
    end

    idxz_count = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        idxz_count += (j ÷ 2 + 1) * (j + 1)
    end
    idxz_max = idxz_count
    idxz = zeros(Int32, idxz_max * 9)
    idxzbeta = zeros(Float64, idxz_max)
    IZ(a, b) = a + idxz_max * b + 1
    idxz_count = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        if j >= j1
            jjb = idxb_block[j1 * jdim * jdim + j2 * jdim + j + 1]
            if j1 == j
                betaj = j2 == j ? 3 * beta[jjb + 1] : 2 * beta[jjb + 1]
            else
                betaj = beta[jjb + 1]
            end
        elseif j >= j2
            jjb = idxb_block[j * jdim * jdim + j2 * jdim + j1 + 1]
            betaj = j2 == j ? 2 * beta[jjb + 1] * (j1 + 1) / (j + 1.0) :
                              beta[jjb + 1] * (j1 + 1) / (j + 1.0)
        else
            jjb = idxb_block[j2 * jdim * jdim + j * jdim + j1 + 1]
            betaj = beta[jjb + 1] * (j1 + 1) / (j + 1.0)
        end
        for mb in 0:(j ÷ 2), ma in 0:j
            idxz[IZ(idxz_count, 0)] = j1
            idxz[IZ(idxz_count, 1)] = j2
            idxz[IZ(idxz_count, 2)] = j
            ma1min = max(0, (2 * ma - j - j2 + j1) ÷ 2)
            idxz[IZ(idxz_count, 3)] = ma1min
            idxz[IZ(idxz_count, 4)] = (2 * ma - j - (2 * ma1min - j1) + j2) ÷ 2
            idxz[IZ(idxz_count, 5)] = min(j1, (2 * ma - j + j2 + j1) ÷ 2) - ma1min + 1
            mb1min = max(0, (2 * mb - j - j2 + j1) ÷ 2)
            idxz[IZ(idxz_count, 6)] = mb1min
            idxz[IZ(idxz_count, 7)] = (2 * mb - j - (2 * mb1min - j1) + j2) ÷ 2
            idxz[IZ(idxz_count, 8)] = min(j1, (2 * mb - j + j2 + j1) ÷ 2) - mb1min + 1
            idxzbeta[idxz_count + 1] = betaj
            idxz_count += 1
        end
    end

    if compute_ncoeff(twojmax) != ncoeff
        print("ERROR: ncoeff from SNA does not match reference data\n")
        exit(1)
    end

    na_nb = num_atoms * num_nbor
    rij = zeros(Float64, na_nb * 3)
    inside = zeros(Float64, na_nb)
    wj = zeros(Float64, na_nb)
    rcutij = zeros(Float64, na_nb)
    jdimpq = twojmax + 2
    # p = 0 / q = 0 entries are never read (uninitialised in the original)
    rootpqarray = zeros(Float64, jdimpq * jdimpq)
    for p in 1:twojmax, q in 1:twojmax
        rootpqarray[p + jdimpq * q + 1] = sqrt(Float64(p) / q)
    end

    # init_clebsch_gordan()
    cglist = zeros(Float64, idxcg_max)
    idxcg_count = 0
    for j1 in 0:twojmax, j2 in 0:j1, j in abs(j1 - j2):2:min(twojmax, j1 + j2)
        for m1 in 0:j1
            aa2 = 2 * m1 - j1
            for m2 in 0:j2
                bb2 = 2 * m2 - j2
                m = (aa2 + bb2 + j) ÷ 2
                if m < 0 || m > j
                    cglist[idxcg_count + 1] = 0.0
                    idxcg_count += 1
                    continue
                end
                s = 0.0
                for z in max(0, max(-(j - j2 + aa2) ÷ 2, -(j - j1 - bb2) ÷ 2)):min((j1 + j2 - j) ÷ 2, min((j1 - aa2) ÷ 2, (j2 + bb2) ÷ 2))
                    ifac = z % 2 != 0 ? -1 : 1
                    s += ifac / (factorial_tab(z) * factorial_tab((j1 + j2 - j) ÷ 2 - z) *
                                 factorial_tab((j1 - aa2) ÷ 2 - z) *
                                 factorial_tab((j2 + bb2) ÷ 2 - z) *
                                 factorial_tab((j - j2 + aa2) ÷ 2 + z) *
                                 factorial_tab((j - j1 - bb2) ÷ 2 + z))
                end
                cc2 = 2 * m - j
                dcg = deltacg(j1, j2, j)
                sfaccg = sqrt(factorial_tab((j1 + aa2) ÷ 2) * factorial_tab((j1 - aa2) ÷ 2) *
                              factorial_tab((j2 + bb2) ÷ 2) * factorial_tab((j2 - bb2) ÷ 2) *
                              factorial_tab((j + cc2) ÷ 2) * factorial_tab((j - cc2) ÷ 2) * (j + 1))
                cglist[idxcg_count + 1] = s * dcg * sfaccg
                idxcg_count += 1
            end
        end
    end

    f = zeros(Float64, ntotal * 3)
    dedr = zeros(Float64, na_nb * 3)

    d_idxu_block = JACC.array(idxu_block)
    d_ulist_parity = JACC.array(ulist_parity)
    d_rootpqarray = JACC.array(rootpqarray)
    d_idxz = JACC.array(idxz)
    d_idxzbeta = JACC.array(idxzbeta)
    d_idxcg_block = JACC.array(idxcg_block)
    d_idxdu_block = JACC.array(idxdu_block)
    d_cglist = JACC.array(cglist)
    d_dulist = JACC.array(Float64, na_nb * 3 * idxdu_max * 2)
    d_ulist = JACC.array(Float64, na_nb * idxu_max * 2)
    d_dedr = JACC.array(Float64, na_nb * 3)
    d_ulisttot = JACC.array(Float64, num_atoms * idxu_max * 2)
    d_ylist = JACC.array(Float64, num_atoms * idxdu_max * 2)
    d_rij = JACC.array(Float64, na_nb * 3)
    d_rcutij = JACC.array(Float64, na_nb)
    d_wj = JACC.array(Float64, na_nb)

    na32, nb32, tj32 = Int32(num_atoms), Int32(num_nbor), Int32(twojmax)
    jdimpq32, idxdu32, idxz32, jdim32 = Int32(jdimpq), Int32(idxdu_max), Int32(idxz_max), Int32(jdim)

    ui = () -> begin
        JACC.parallel_for(range = num_atoms * idxu_max * 2, f = zero_kernel, args = (d_ulisttot,),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_atoms, f = set_ulisttot_kernel,
                          args = (d_ulisttot, d_idxu_block, na32, tj32, wself),
                          sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = na_nb, f = update_ulisttot_kernel,
                          args = (d_rij, d_rcutij, d_wj, d_ulist_parity, d_idxu_block, d_rootpqarray,
                                  d_ulist, d_ulisttot, na32, nb32, switch_flag, tj32, jdimpq32),
                          sync = false, shmem_size = 0, threads = 256)
    end
    yi = () -> begin
        JACC.parallel_for(range = num_atoms * idxdu_max * 2, f = zero_kernel, args = (d_ylist,),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_atoms * idxz_max, f = compute_yi_kernel,
                          args = (d_idxz, d_idxzbeta, d_cglist, d_idxcg_block, d_idxu_block,
                                  d_idxdu_block, d_ulisttot, d_ylist, na32, idxz32, jdim32),
                          sync = false, shmem_size = 0, threads = 256)
    end
    duidrj = () -> JACC.parallel_for(range = na_nb, f = compute_duidrj_kernel,
                                     args = (d_wj, d_rij, d_rcutij, d_rootpqarray, d_ulist, d_dulist,
                                             na32, nb32, tj32, idxdu32, jdimpq32, switch_flag),
                                     sync = false, shmem_size = 0, threads = 256)
    deidrj = () -> JACC.parallel_for(range = na_nb, f = compute_deidrj_kernel,
                                     args = (d_idxdu_block, d_dulist, d_ylist, d_dedr, na32, nb32,
                                             tj32, idxdu32),
                                     sync = false, shmem_size = 0, threads = 256)

    times = zeros(4)   # ui, yi, duidrj, deidrj in seconds
    sumsqferr = Ref(0.0)

    function step!(acc)
        fill!(f, 0.0)
        jt = 0; jjt = 0
        for natom in 0:(num_atoms - 1), nbor in 0:(num_nbor - 1)
            b = natom + num_atoms * nbor
            rij[b + 1] = refdata.rij[jt + 1]
            rij[b + na_nb + 1] = refdata.rij[jt + 2]
            rij[b + 2 * na_nb + 1] = refdata.rij[jt + 3]
            jt += 3
            inside[b + 1] = refdata.jlist[jjt + 1]
            jjt += 1
            wj[b + 1] = 1.0
            rcutij[b + 1] = rcutfac
        end
        copyto!(d_rij, rij)
        copyto!(d_rcutij, rcutij)
        copyto!(d_wj, wj)

        t1 = elapsed_ns(ui)
        t2 = elapsed_ns(yi)
        t3 = elapsed_ns(duidrj)
        t4 = elapsed_ns(deidrj)
        copyto!(dedr, d_dedr)

        for natom in 0:(num_atoms - 1), nbor in 0:(num_nbor - 1)
            b = natom + num_atoms * nbor
            j = unsafe_trunc(Int, inside[b + 1])
            for k in 0:2
                f[natom + ntotal * k + 1] += dedr[b + na_nb * k + 1]
                f[j + ntotal * k + 1] -= dedr[b + na_nb * k + 1]
            end
        end
        s = 0.0
        jt = 0
        for j in 0:(ntotal - 1)
            ferrx = f[j + 1] - refdata.fj[jt + 1]
            ferry = f[j + ntotal + 1] - refdata.fj[jt + 2]
            ferrz = f[j + 2 * ntotal + 1] - refdata.fj[jt + 3]
            jt += 3
            s += ferrx * ferrx + ferry * ferry + ferrz * ferrz
        end
        if acc
            times[1] += t1 * 1e-9; times[2] += t2 * 1e-9
            times[3] += t3 * 1e-9; times[4] += t4 * 1e-9
            sumsqferr[] += s
        end
        return nothing
    end

    step!(false)   # JIT warm-up, not counted

    tb = time_ns()
    for istep in 1:nsteps
        step!(true)
    end
    duration = (time_ns() - tb) * 1e-9

    elapsed_ui, elapsed_yi, elapsed_duidrj, elapsed_deidrj = times
    @printf("-----------------------\n")
    @printf("Summary of TestSNAP run\n")
    @printf("-----------------------\n")
    @printf("natoms = %d \n", nlocal)
    @printf("nghostatoms = %d \n", nghost)
    @printf("nsteps = %d \n", nsteps)
    @printf("nneighs = %d \n", ninside)
    @printf("twojmax = %d \n", twojmax)
    @printf("duration = %g [sec]\n", duration)
    ktime = elapsed_ui + elapsed_yi + elapsed_duidrj + elapsed_deidrj
    @printf("step time = %g [msec/step]\n", 1000.0 * duration / nsteps)
    @printf("\n Individual kernel timings for each step\n")
    @printf("   compute_ui = %g [msec/step]\n", 1000.0 * elapsed_ui / nsteps)
    @printf("   compute_yi = %g [msec/step]\n", 1000.0 * elapsed_yi / nsteps)
    @printf("   compute_duidrj = %g [msec/step]\n", 1000.0 * elapsed_duidrj / nsteps)
    @printf("   compute_deidrj = %g [msec/step]\n", 1000.0 * elapsed_deidrj / nsteps)
    @printf("   Total kernel time = %g [msec/step]\n", 1000.0 * ktime / nsteps)
    @printf("   Percentage of step time = %g%%\n\n", ktime / duration * 100.0)
    @printf("grind time = %g [msec/atom-step]\n", 1000.0 * duration / (nlocal * nsteps))
    @printf("RMS |Fj| deviation %g [eV/A]\n", sqrt(sumsqferr[] / (ntotal * nsteps)))
end

main(ARGS)
