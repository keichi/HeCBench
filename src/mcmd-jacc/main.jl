# mcmd: the GPU force stage of MCMD (Monte Carlo / molecular dynamics), LJ + Ewald
# electrostatics pair forces with atomics. Ported from mcmd-cuda (force_kernel.cu, kernels.cpp).
# Usage: main.jl <path>/mcmd.inp   (input_atoms is read relative to the .inp's directory)
# Only the input path that feeds the kernel is ported (mcmd.inp keys that set its
# arguments, the .pqr reader, centering, box basis, cutoff and Ewald alpha). The MD
# integrator, thermostat and energies are not: the kernel runs once per MD step
# (floor(md_ft/md_dt)+1 times, as the original's time loop) on the initial positions.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const M_PI = 3.14159265358979323846
const E2REDUCED = 408.7816  # e -> sqrt(K*A)

libm_cos(x::Float64) = ccall((:cos, "libm.so.6"), Float64, (Float64,), x)
libm_sin(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)

# erfc from fdlibm (s_erf.c, as in glibc/newlib); Base has no erfc for device code
const ERF_erx = 8.45062911510467529297e-01
const ERF_pp0 = 1.28379167095512558561e-01
const ERF_pp1 = -3.25042107247001499370e-01
const ERF_pp2 = -2.84817495755985104766e-02
const ERF_pp3 = -5.77027029648944159157e-03
const ERF_pp4 = -2.37630166566501626084e-05
const ERF_qq1 = 3.97917223959155352819e-01
const ERF_qq2 = 6.50222499887672944485e-02
const ERF_qq3 = 5.08130628187576562776e-03
const ERF_qq4 = 1.32494738004321644526e-04
const ERF_qq5 = -3.96022827877536812320e-06
const ERF_pa0 = -2.36211856075265944077e-03
const ERF_pa1 = 4.14856118683748331666e-01
const ERF_pa2 = -3.72207876035701323847e-01
const ERF_pa3 = 3.18346619901161753674e-01
const ERF_pa4 = -1.10894694282396677476e-01
const ERF_pa5 = 3.54783043256182359371e-02
const ERF_pa6 = -2.16637559486879084300e-03
const ERF_qa1 = 1.06420880400844228286e-01
const ERF_qa2 = 5.40397917702171048937e-01
const ERF_qa3 = 7.18286544141962662868e-02
const ERF_qa4 = 1.26171219808761642112e-01
const ERF_qa5 = 1.36370839120290507362e-02
const ERF_qa6 = 1.19844998467991074170e-02
const ERF_ra0 = -9.86494403484714822705e-03
const ERF_ra1 = -6.93858572707181764372e-01
const ERF_ra2 = -1.05586262253232909814e+01
const ERF_ra3 = -6.23753324503260060396e+01
const ERF_ra4 = -1.62396669462573470355e+02
const ERF_ra5 = -1.84605092906711035994e+02
const ERF_ra6 = -8.12874355063065934246e+01
const ERF_ra7 = -9.81432934416914548592e+00
const ERF_sa1 = 1.96512716674392571292e+01
const ERF_sa2 = 1.37657754143519042600e+02
const ERF_sa3 = 4.34565877475229228821e+02
const ERF_sa4 = 6.45387271733267880336e+02
const ERF_sa5 = 4.29008140027567833386e+02
const ERF_sa6 = 1.08635005541779435134e+02
const ERF_sa7 = 6.57024977031928170135e+00
const ERF_sa8 = -6.04244152148580987438e-02
const ERF_rb0 = -9.86494292470009928597e-03
const ERF_rb1 = -7.99283237680523006574e-01
const ERF_rb2 = -1.77579549177547519889e+01
const ERF_rb3 = -1.60636384855821916062e+02
const ERF_rb4 = -6.37566443368389627722e+02
const ERF_rb5 = -1.02509513161107724954e+03
const ERF_rb6 = -4.83519191608651397019e+02
const ERF_sb1 = 3.03380607434824582924e+01
const ERF_sb2 = 3.25792512996573918826e+02
const ERF_sb3 = 1.53672958608443695994e+03
const ERF_sb4 = 3.19985821950859553908e+03
const ERF_sb5 = 2.55305040643316442583e+03
const ERF_sb6 = 4.74528541206955367215e+02
const ERF_sb7 = -2.24409524465858183362e+01

@inline function fd_erfc(x::Float64)
    hx = (reinterpret(UInt64, x) >> 32) % Int32
    ix = hx & Int32(0x7fffffff)
    if ix >= Int32(0x7ff00000)  # erfc(nan)=nan, erfc(+-inf)=0,2
        return Float64((hx % UInt32) >> 31 << 1) + 1.0 / x
    end
    if ix < Int32(0x3feb0000)  # |x|<0.84375
        ix < Int32(0x3c700000) && return 1.0 - x  # |x|<2**-56
        z = x * x
        r = ERF_pp0 + z * (ERF_pp1 + z * (ERF_pp2 + z * (ERF_pp3 + z * ERF_pp4)))
        s = 1.0 + z * (ERF_qq1 + z * (ERF_qq2 + z * (ERF_qq3 + z * (ERF_qq4 + z * ERF_qq5))))
        y = r / s
        if hx < Int32(0x3fd00000)  # x<1/4
            return 1.0 - (x + x * y)
        else
            r = x * y
            r += (x - 0.5)
            return 0.5 - r
        end
    end
    if ix < Int32(0x3ff40000)  # 0.84375 <= |x| < 1.25
        s = abs(x) - 1.0
        P = ERF_pa0 + s * (ERF_pa1 + s * (ERF_pa2 + s * (ERF_pa3 + s * (ERF_pa4 + s * (ERF_pa5 + s * ERF_pa6)))))
        Q = 1.0 + s * (ERF_qa1 + s * (ERF_qa2 + s * (ERF_qa3 + s * (ERF_qa4 + s * (ERF_qa5 + s * ERF_qa6)))))
        if hx >= 0
            z = 1.0 - ERF_erx; return z - P / Q
        else
            z = ERF_erx + P / Q; return 1.0 + z
        end
    end
    if ix < Int32(0x403c0000)  # |x|<28
        x = abs(x)
        s = 1.0 / (x * x)
        if ix < Int32(0x4006DB6D)  # |x| < 1/.35
            R = ERF_ra0 + s * (ERF_ra1 + s * (ERF_ra2 + s * (ERF_ra3 + s * (ERF_ra4 + s * (
                ERF_ra5 + s * (ERF_ra6 + s * ERF_ra7))))))
            S = 1.0 + s * (ERF_sa1 + s * (ERF_sa2 + s * (ERF_sa3 + s * (ERF_sa4 + s * (
                ERF_sa5 + s * (ERF_sa6 + s * (ERF_sa7 + s * ERF_sa8)))))))
        else  # |x| >= 1/.35
            (hx < 0 && ix >= Int32(0x40180000)) && return 2.0 - 1e-300  # x < -6
            R = ERF_rb0 + s * (ERF_rb1 + s * (ERF_rb2 + s * (ERF_rb3 + s * (ERF_rb4 + s * (
                ERF_rb5 + s * ERF_rb6)))))
            S = 1.0 + s * (ERF_sb1 + s * (ERF_sb2 + s * (ERF_sb3 + s * (ERF_sb4 + s * (
                ERF_sb5 + s * (ERF_sb6 + s * ERF_sb7))))))
        end
        z = reinterpret(Float64, reinterpret(UInt64, x) & 0xffffffff00000000)
        r = exp(-z * z - 0.5625) * exp((z - x) * (z + x) + R / S)
        return hx > 0 ? r / x : 2.0 - r / x
    else
        return hx > 0 ? 0.0 : 2.0 - 1e-300
    end
end

@inline csqrt(x::Float64) = Base.Math.sqrt_llvm(x)

# nearest image of d: returns (rimg, rsq, dimg)
@inline function nearest_image(d0, d1, d2, basis, rb)
    @inbounds begin
        i0 = 0.0; i0 += rb[1] * d0; i0 += rb[2] * d1; i0 += rb[3] * d2; i0 = round(i0)
        i1 = 0.0; i1 += rb[4] * d0; i1 += rb[5] * d1; i1 += rb[6] * d2; i1 = round(i1)
        i2 = 0.0; i2 += rb[7] * d0; i2 += rb[8] * d1; i2 += rb[9] * d2; i2 = round(i2)
        e0 = 0.0; e0 += basis[1] * i0; e0 += basis[2] * i1; e0 += basis[3] * i2
        e1 = 0.0; e1 += basis[4] * i0; e1 += basis[5] * i1; e1 += basis[6] * i2
        e2 = 0.0; e2 += basis[7] * i0; e2 += basis[8] * i1; e2 += basis[9] * i2
    end
    di0 = d0 - e0; di1 = d1 - e1; di2 = d2 - e2
    r2 = 0.0; ri2 = 0.0
    r2 += d0 * d0; ri2 += di0 * di0
    r2 += d1 * d1; ri2 += di1 * di1
    r2 += d2 * d2; ri2 += di2 * di2
    r = csqrt(r2)
    ri = csqrt(ri2)
    if ri != ri
        return r, r2, d0, d1, d2
    else
        return ri, ri2, di0, di1, di2
    end
end

@inline function calculateForceKernel(gi, N::Int32, cutoff::Float64, basis, rb, pform::Int32,
                                      alpha::Float64, kmax::Int32, kspace::Int32,
                                      pos, eps_, sig_, chg, molid, frozen, f)
    o = Int32(1)
    i = (gi - 1) % Int32
    @inbounds begin
        ax = pos[3i + o]; ay = pos[3i + Int32(2)]; az = pos[3i + Int32(3)]
        aeps = eps_[i + o]; asig = sig_[i + o]; achg = chg[i + o]
        amol = molid[i + o]; afroz = frozen[i + o]
        sqrtPI = csqrt(M_PI)

        # if LJ
        if pform == 0 || pform == 1 || pform == 2
            af0 = 0.0; af1 = 0.0; af2 = 0.0
            for j in i + o:N - o
                amol == molid[j + o] && continue  # skip same molecule
                (afroz != 0 && frozen[j + o] != 0) && continue  # skip frozens
                # LB mixing
                sig = asig
                sig != sig_[j + o] && (sig = 0.5 * (sig + sig_[j + o]))
                eps = aeps
                eps != eps_[j + o] && (eps = csqrt(eps * eps_[j + o]))
                (sig == 0 || eps == 0) && continue

                rimg, rsq, x, y, z = nearest_image(ax - pos[3j + o], ay - pos[3j + Int32(2)],
                                                   az - pos[3j + Int32(3)], basis, rb)
                if rimg <= cutoff
                    r6 = rsq * rsq * rsq
                    s6 = sig * sig
                    s6 *= s6 * s6
                    Base.Cartesian.@nexprs 3 n -> begin
                        dn_n = n == 1 ? x : n == 2 ? y : z
                        holder = 24.0 * dn_n * eps * (2 * (s6 * s6) / (r6 * r6 * rsq) - s6 / (r6 * rsq))
                        JACC.@atomic :monotonic f[3j + Int32(n)] += -holder
                        hl_n = holder
                    end
                    af0 += hl_1; af1 += hl_2; af2 += hl_3
                end
            end
            JACC.@atomic :monotonic f[3i + o] += af0
            JACC.@atomic :monotonic f[3i + Int32(2)] += af1
            JACC.@atomic :monotonic f[3i + Int32(3)] += af2
        end

        # electrostatics
        if pform == 1 || pform == 2
            af0 = 0.0; af1 = 0.0; af2 = 0.0
            fourPI = 4.0 * M_PI
            invV = basis[1] * (basis[5] * basis[9] - basis[8] * basis[6])
            invV += basis[4] * (basis[8] * basis[3] - basis[2] * basis[9])
            invV += basis[7] * (basis[2] * basis[6] - basis[6] * basis[3])
            invV = 1.0 / invV

            for j in Int32(0):N - o
                (afroz != 0 && frozen[j + o] != 0) && continue
                (achg == 0 || chg[j + o] == 0) && continue
                i == j && continue

                rimg, rsq, x, y, z = nearest_image(ax - pos[3j + o], ay - pos[3j + Int32(2)],
                                                   az - pos[3j + Int32(3)], basis, rb)
                # real-space
                if rimg <= cutoff && amol < molid[j + o]
                    chargeprod = achg * chg[j + o]
                    u0 = x / rimg; u1 = y / rimg; u2 = z / rimg
                    Base.Cartesian.@nexprs 3 n -> begin
                        un_n = n == 1 ? u0 : n == 2 ? u1 : u2
                        holder = -((-2.0 * chargeprod * alpha * exp(-alpha * alpha * rsq)) / (sqrtPI * rimg) -
                                   (chargeprod * fd_erfc(alpha * rimg) / rsq)) * un_n
                        JACC.@atomic :monotonic f[3j + Int32(n)] += -holder
                        hr_n = holder
                    end
                    af0 += hr_1; af1 += hr_2; af2 += hr_3
                end
                # k-space
                if kspace != 0 && amol < molid[j + o]
                    chargeprod = achg * chg[j + o]
                    for n in Int32(0):Int32(2)
                        for l0 in Int32(0):kmax
                            for l1 in (l0 == 0 ? Int32(0) : -kmax):kmax
                                for l2 in ((l0 == 0 && l1 == 0) ? Int32(1) : -kmax):kmax
                                    l0 * l0 + l1 * l1 + l2 * l2 > kmax * kmax && continue
                                    k0 = 0.0; k0 += 2.0 * M_PI * rb[1] * l0; k0 += 2.0 * M_PI * rb[4] * l1; k0 += 2.0 * M_PI * rb[7] * l2
                                    k1 = 0.0; k1 += 2.0 * M_PI * rb[2] * l0; k1 += 2.0 * M_PI * rb[5] * l1; k1 += 2.0 * M_PI * rb[8] * l2
                                    k2 = 0.0; k2 += 2.0 * M_PI * rb[3] * l0; k2 += 2.0 * M_PI * rb[6] * l1; k2 += 2.0 * M_PI * rb[9] * l2
                                    k_sq = k0 * k0 + k1 * k1 + k2 * k2
                                    kn = n == 0 ? k0 : n == 1 ? k1 : k2
                                    holder = chargeprod * invV * fourPI * kn *
                                             exp(-k_sq / (4 * alpha * alpha)) *
                                             sin(k0 * x + k1 * y + k2 * z) / k_sq * 2  # half-Ewald sphere
                                    if n == 0
                                        af0 += holder
                                    elseif n == 1
                                        af1 += holder
                                    else
                                        af2 += holder
                                    end
                                    JACC.@atomic :monotonic f[3j + n + o] += -holder
                                end
                            end
                        end
                    end
                end
            end
            JACC.@atomic :monotonic f[3i + o] += af0
            JACC.@atomic :monotonic f[3i + Int32(2)] += af1
            JACC.@atomic :monotonic f[3i + Int32(3)] += af2
        end
    end
    return nothing
end

# force_kernel(): device allocation, copies, kernel, copy back (all inside the timed region)
function force_kernel(N, block_size, pform, cutoff, ea, kmax, kspace, h_basis, h_rbasis,
                      pos, eps_, sig_, chg, molid, frozen, f)
    d_basis = JACC.array(h_basis)
    d_rbasis = JACC.array(h_rbasis)
    d_pos = JACC.array(pos); d_eps = JACC.array(eps_); d_sig = JACC.array(sig_)
    d_chg = JACC.array(chg); d_molid = JACC.array(molid); d_frozen = JACC.array(frozen)
    d_f = JACC.array(f)
    JACC.parallel_for(range = N, f = calculateForceKernel,
                      args = (Int32(N), cutoff, d_basis, d_rbasis, Int32(pform), ea, Int32(kmax),
                              Int32(kspace), d_pos, d_eps, d_sig, d_chg, d_molid, d_frozen, d_f),
                      threads = block_size, sync = false, shmem_size = 0)
    copyto!(f, d_f)
    foreach(finalize, (d_basis, d_rbasis, d_pos, d_eps, d_sig, d_chg, d_molid, d_frozen, d_f))
end

function main(args)
    length(args) == 1 || (println(stderr, "usage: main.jl <input file>"); exit(1))
    inpdir = dirname(args[1])
    println(stderr, "note: only the GPU force stage of MCMD and the input path that feeds it are ported; " *
                    "the kernel runs once per MD step on the initial positions (no integrator, energies or output files)")

    # --- input parameters (keys that set the force kernel's arguments) ---
    atom_file = ""
    pform = 0  # lj
    ewald_kmax = 7.0
    kspace_option = 1
    manual_cutoff = 0.0
    block_size = 256
    md_dt = 0.1
    md_ft = 10000.0
    a = b = c = 0.0
    al = be = ga = 0.0
    gpu = false
    md_pbc = false
    mode = ""
    for line in eachline(args[1])
        lc = split(line)
        (isempty(lc) || startswith(lc[1], "!")) && continue
        key = lowercase(lc[1])
        val = length(lc) > 1 ? lc[2] : ""
        if key == "input_atoms"
            atom_file = val
        elseif key == "mode"
            mode = lowercase(val)
        elseif key == "gpu"
            gpu = lowercase(val) == "on"
        elseif key == "md_pbc"
            md_pbc = lowercase(val) == "on"
        elseif key == "potential_form"
            pf = lowercase(val)
            if pf == "lj"
                pform = 0
            elseif pf == "ljes"
                pform = 1
            else
                println(stderr, "ERROR: potential_form $pf is not ported (ljespolar needs the CPU Thole dipole solver)")
                exit(1)
            end
        elseif key == "ewald_kmax"
            ewald_kmax = parse(Float64, val)
        elseif key == "kspace_option"
            lowercase(val) == "off" && (kspace_option = 0)
        elseif key == "manual_cutoff"
            manual_cutoff = parse(Float64, val)
        elseif key == "device_block_size"
            block_size = parse(Int, val)
        elseif key == "md_dt"
            md_dt = parse(Float64, val)
        elseif key == "md_ft"
            v = parse(Float64, val)
            u = length(lc) < 3 || lc[3] == "!" ? "fs" : lowercase(lc[3])
            md_ft = v * get(Dict("s" => 1e15, "ms" => 1e12, "us" => 1e9, "ns" => 1e6, "ps" => 1e3), u, 1.0)
        elseif key == "carbasis"
            a, b, c, al, be, ga = (parse(Float64, lc[k]) for k in 2:7)
        elseif key in ("sig_override", "eps_override", "charge_override", "lj_uff", "scale_charges",
                       "autocenter", "input_atoms_xyz", "basis1", "basis2", "basis3", "crystalbuild")
            println(stderr, "ERROR: input option $key is not ported")
            exit(1)
        end
    end
    if mode != "md" || !gpu || !md_pbc || a == 0.0
        println(stderr, "ERROR: only `mode md`, `gpu on`, `md_pbc on` with a carbasis are ported")
        exit(1)
    end

    # --- atoms (readInAtoms) ---
    pos = Float64[]; eps_ = Float64[]; sig_ = Float64[]; chg = Float64[]
    molid = Int32[]; frozen = Int32[]
    cur_mol = typemin(Int); mol_counter = -1
    for line in eachline(joinpath(inpdir, atom_file))
        v = split(line)
        (isempty(v) || v[1] != "ATOM") && continue
        (v[3] == "X" && v[4] == "BOX") && continue  # skip box vertices
        if length(v) < 14 || v[13] == "default" || v[14] == "default"
            println(stderr, "ERROR: default LJ parameters (element table) are not ported")
            exit(1)
        end
        m = parse(Int, v[6])
        if m != cur_mol
            mol_counter += 1
            cur_mol = m
        end
        push!(molid, mol_counter)
        push!(frozen, v[5] == "F" ? 1 : 0)
        append!(pos, (parse(Float64, v[7]), parse(Float64, v[8]), parse(Float64, v[9])))
        push!(chg, parse(Float64, v[11]) * E2REDUCED)
        push!(eps_, parse(Float64, v[13]))
        push!(sig_, parse(Float64, v[14]))
    end
    N = length(eps_)

    # --- centerCoordinates ---
    for n in 1:3
        mx = maximum(@view pos[n:3:end]); mn = minimum(@view pos[n:3:end])
        for i in 0:N-1
            pos[3i+n] = pos[3i+n] - (mn + (mx - mn) / 2.0)
        end
    end

    # --- box: calcNormalBasis, calcVolume, calcRecip, calcCutoff ---
    b0 = [a, b * libm_cos(M_PI / 180.0 * ga), c * libm_cos(M_PI / 180.0 * be)]
    b1 = [0.0, b * libm_sin(M_PI / 180.0 * ga), 0.0]
    b1[3] = ((b * c * libm_cos(M_PI / 180.0 * al)) - (b0[2] * b0[3])) / b1[2]
    b2 = [0.0, 0.0, sqrt(c * c - b0[3] * b0[3] - b1[3] * b1[3])]
    B = [b0[1] b1[1] b2[1]; b0[2] b1[2] b2[2]; b0[3] b1[3] b2[3]]  # B[p,q] = basis[p][q]
    vol = B[1,1] * (B[2,2] * B[3,3] - B[2,3] * B[3,2])
    vol += B[1,2] * (B[2,3] * B[3,1] - B[2,1] * B[3,3])
    vol += B[1,3] * (B[2,1] * B[3,2] - B[2,2] * B[3,1])
    iv = 1.0 / vol
    R = zeros(3, 3)
    R[1,1] = iv * (B[2,2] * B[3,3] - B[2,3] * B[3,2])
    R[1,2] = iv * (B[1,3] * B[3,2] - B[1,2] * B[3,3])
    R[1,3] = iv * (B[1,2] * B[2,3] - B[1,3] * B[2,2])
    R[2,1] = iv * (B[2,3] * B[3,1] - B[2,1] * B[3,3])
    R[2,2] = iv * (B[1,1] * B[3,3] - B[1,3] * B[3,1])
    R[2,3] = iv * (B[1,3] * B[2,1] - B[1,1] * B[2,3])
    R[3,1] = iv * (B[2,1] * B[3,2] - B[2,2] * B[3,1])
    R[3,2] = iv * (B[1,2] * B[3,1] - B[1,1] * B[3,2])
    R[3,3] = iv * (B[1,1] * B[2,2] - B[1,2] * B[2,1])
    short_mag = 1e40
    for i in -5:5, j in -5:5, k in -5:5
        (i == 0 && j == 0 && k == 0) && continue
        cv = [i * B[1,p] + j * B[2,p] + k * B[3,p] for p in 1:3]
        m = sqrt(cv[1] * cv[1] + cv[2] * cv[2] + cv[3] * cv[3])
        m < short_mag && (short_mag = m)
    end
    cutoff = 0.5 * short_mag
    ewald_alpha = 3.5 / cutoff
    manual_cutoff != 0.0 && (cutoff = manual_cutoff)

    # kernel layout: basis[3*q+p] = pbc.basis[p][q]
    h_basis = [B[p, q] for p in 1:3 for q in 1:3]
    h_rbasis = [R[p, q] for p in 1:3 for q in 1:3]
    kmax = unsafe_trunc(Int32, ewald_kmax)
    f = zeros(3N)

    # JIT warm-up on a small system (same kernel)
    nw = min(N, 64)
    force_kernel(nw, block_size, pform, cutoff, ewald_alpha, kmax, kspace_option, h_basis, h_rbasis,
                 pos[1:3nw], eps_[1:nw], sig_[1:nw], chg[1:nw], molid[1:nw], frozen[1:nw], zeros(3nw))

    t = 0.0
    step = 0
    while t <= md_ft
        fill!(f, 0.0)
        time = elapsed_ns() do
            force_kernel(N, block_size, pform, cutoff, ewald_alpha, kmax, kspace_option, h_basis,
                         h_rbasis, pos, eps_, sig_, chg, molid, frozen, f)
        end
        @printf("Device offload time: %f (s)\n", Float32(time) * 1.0f-9)
        if step == 0
            @printf("Step 0: N_atoms = %d; sum |F| = %.6e; F[1] = (%.6e, %.6e, %.6e)\n",
                    N, sum(abs, f), f[1], f[2], f[3])
            if get(ENV, "OUTPUT", "no") == "yes"
                open("forces.txt", "w") do io
                    for i in 0:N-1
                        @printf(io, "%.17g %.17g %.17g\n", f[3i+1], f[3i+2], f[3i+3])
                    end
                end
            end
        end
        t = t + md_dt
        step += 1
    end
end

main(ARGS)
