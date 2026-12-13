# stiff-ode: isothermal constant-density backward Euler at the size of the
# detailed n-heptane mechanism (560 species, 2500 reactions): analytic
# Jacobian, modified Newton, dense 560x560 LU with partial pivoting.
# Ported from stiff-ode-omp (the team-shared design without warp shuffles),
# output text and checks as stiff-ode-cuda.
# Usage: julia main.jl [--zones N] [--iters N] [--steps N] [--warmup N] [--dt SEC]
#
# One zone is one block of 512 work items. The LU tile, pivot partials,
# Newton scalars and the row interchanges are one shared array (42768 B).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NS = 560
const NR = 2500
const NE = 5
const N_EFF = 1
const kSynthBase = 11
const kDefaultZones = 2048
const kCanonZones = 45
const kSynthComp = Int32[0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 2, 0, 0, 0,
                         0, 4, 1, 0, 0, 1, 0, 1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1]
const ID_H2, ID_H, ID_O, ID_O2, ID_OH, ID_CH4, ID_N2 = 0, 1, 2, 3, 4, 6, 9

const kRerg = 8.31446261815324e7
const kRcal = 1.98720425864083
const kPstd = 1.01325e6
const kLn10 = 2.3025850929940457
const kNewtonMax = 12
const kNewtonTol = 1e-8
const kRelTol = 1e-12
const kJacTol = 1e-4

const kRxTerms = 10
const kBlock = 256  # CUDA: 512 (__launch_bounds__ caps it at 128 registers; JACC has no maxregs)
const kPanel = 40
const kSub = 8
const kRowGroup = 32
const kScanLanes = 16
const kSolveRows = 16
tile_ld(width) = width | 1
const kTileLd = tile_ld(kSub)
const kTileWords = kTileLd * NS               # 5040 doubles, 40320 B
const SH_SREL = kTileWords                    # shared layout (0-based, Float64 words)
const SH_PIVV = SH_SREL + 1
const SH_INTS = SH_PIVV + kScanLanes          # Int32 part starts at this Float64 word
const SI_SFAIL = 2 * SH_INTS                  # Int32 indices
const SI_PIVI = SI_SFAIL + 1
const SI_PERM = SI_PIVI + kScanLanes
const SH_WORDS = SH_INTS + (1 + kScanLanes + NS + 1) ÷ 2

# ------------------------------------------------- kinetics (host and device)

@inline function arrhenius(A::Float64, b::Float64, Ea::Float64, T::Float64)
    !(A > 0.0) && return 0.0
    return exp(log(A) + b * log(T) - Ea / (kRcal * T))
end

@inline function species_G_RT(tab, sp, T::Float64)
    @inbounds begin
        lo = T <= tab.tmid[sp + 1]
        a = lo ? tab.nasa_lo : tab.nasa_hi
        o = sp * 7
        t2 = T * T
        t3 = t2 * T
        t4 = t3 * T
        Hrt = a[o + 1] + a[o + 2] * T / 2.0 + a[o + 3] * t2 / 3.0 + a[o + 4] * t3 / 4.0 +
              a[o + 5] * t4 / 5.0 + a[o + 6] / T
        Sr = a[o + 1] * log(T) + a[o + 2] * T + a[o + 3] * t2 / 2.0 + a[o + 4] * t3 / 3.0 +
             a[o + 5] * t4 / 4.0 + a[o + 7]
    end
    return Hrt - Sr
end

@inline function reaction_logKc(tab, r, T::Float64)
    dG = 0.0
    dn = 0.0
    @inbounds for j in 0:tab.nreact[r + 1] - 1
        sp = tab.r_idx[r * 3 + j + 1]
        nu = Float64(tab.r_nu[r * 3 + j + 1])
        dG -= nu * species_G_RT(tab, sp, T)
        dn -= nu
    end
    @inbounds for j in 0:tab.nprod[r + 1] - 1
        sp = tab.p_idx[r * 3 + j + 1]
        nu = Float64(tab.p_nu[r * 3 + j + 1])
        dG += nu * species_G_RT(tab, sp, T)
        dn += nu
    end
    return -dG + dn * log(kPstd / (kRerg * T))
end

@inline function prepare_one(tab, r, T::Float64)
    @inbounds begin
        kf = arrhenius(tab.A_high[r + 1], tab.B_high[r + 1], tab.Ea_high[r + 1], T)
        k0 = arrhenius(tab.A_low[r + 1], tab.B_low[r + 1], tab.Ea_low[r + 1], T)
        logKc = tab.reversible[r + 1] != 0 ? reaction_logKc(tab, r, T) : 0.0
    end
    return kf, k0, logKc
end

@inline function net_nu(tab, r, sp)
    nu = Int32(0)
    @inbounds for j in 0:tab.nreact[r + 1] - 1
        tab.r_idx[r * 3 + j + 1] == sp && (nu -= tab.r_nu[r * 3 + j + 1])
    end
    @inbounds for j in 0:tab.nprod[r + 1] - 1
        tab.p_idx[r * 3 + j + 1] == sp && (nu += tab.p_nu[r * 3 + j + 1])
    end
    return nu
end

@inline function third_body_M(tab, r, C)
    M = 0.0
    @inbounds for i in 1:NS
        M += C[i]
    end
    @inbounds begin
        off = tab.eff_off[r + 1]
        for e in 0:tab.eff_len[r + 1] - 1
            M += (tab.eff_eps[off + e + 1] - 1.0) * C[tab.eff_sp[off + e + 1] + 1]
        end
    end
    return M
end

@inline function troe_F(troe, o, T::Float64, Pr::Float64)
    @inbounds a, T3, T1, T2 = troe[o + 1], troe[o + 2], troe[o + 3], troe[o + 4]
    Fcent = (1.0 - a) * exp(-T / T3) + a * exp(-T / T1) + exp(-T2 / T)
    Fcent < 1e-300 && (Fcent = 1e-300)
    log10Fcent = log(Fcent) / kLn10
    c = -0.4 - 0.67 * log10Fcent
    n = 0.75 - 1.27 * log10Fcent
    log10Pr = log(Pr) / kLn10
    f1 = log10Pr + c
    den = n - 0.14 * f1
    if den > -1e-30 && den < 1e-30
        den = den < 0.0 ? -1e-30 : 1e-30
    end
    f2 = f1 / den
    log10F = log10Fcent / (1.0 + f2 * f2)
    return exp(kLn10 * log10F)
end

@inline function falloff_k(rtype, kinf, k0, M, troe, o, T)
    (!(kinf > 0.0) || !(k0 > 0.0) || !(M > 0.0)) && return 0.0
    Pr = (k0 / kinf) * M
    k = kinf * (Pr / (1.0 + Pr))
    rtype == 3 && (k *= troe_F(troe, o, T, Pr))
    return k
end

@inline function falloff_dk_dM(rtype, kinf, k0, M, troe, o, T)
    (!(kinf > 0.0) || !(k0 > 0.0)) && return 0.0
    if rtype == 2
        Pr = (k0 / kinf) * M
        d = 1.0 + Pr
        return k0 / (d * d)
    end
    base = M > 0.0 ? M : 0.0
    h = (base > 0.0 ? base : 1e-30) * 1e-6
    Mp = base + h
    Mm = base - h
    Mm < 0.0 && (Mm = 0.0)
    denom = Mp - Mm
    !(denom > 0.0) && return 0.0
    kp = falloff_k(rtype, kinf, k0, Mp, troe, o, T)
    km = falloff_k(rtype, kinf, k0, Mm, troe, o, T)
    return (kp - km) / denom
end

@inline side_c(idx, nu, o, j, C) = (@inbounds c = C[idx[o + j + 1] + 1]; @inbounds nu[o + j + 1] == 1 ? c : c * c)

# prod = Π C^ν and d(prod)/dC per slot (0 beyond n)
@inline function side_prod(idx, nu, o, n, C)
    prod = 1.0
    for j in 0:n - 1
        prod *= side_c(idx, nu, o, j, C)
    end
    dprod = ntuple(Val(3)) do jj
        j = jj - 1
        j < n || return 0.0
        others = 1.0
        for i in 0:n - 1
            i == j && continue
            others *= side_c(idx, nu, o, i, C)
        end
        @inbounds nu[o + j + 1] == 1 ? others : 2.0 * C[idx[o + j + 1] + 1] * others
    end
    return prod, dprod
end

struct RxTerms
    rt::Int32
    nf::Int32
    np::Int32
    k_f::Float64
    k_r::Float64
    dkf_dM::Float64
    dkr_dM::Float64
    prod_f::Float64
    prod_r::Float64
    dpf::NTuple{3,Float64}
    dpr::NTuple{3,Float64}
end

@inline function reaction_terms(tab, r, C, kf, k0, logKc, T::Float64, ::Val{kJac}) where {kJac}
    @inbounds begin
        rt = tab.rtype[r + 1]
        kinf = kf[r + 1]
        klow = k0[r + 1]
        M = 0.0
        k_f = 0.0
        dkf_dM = 0.0
        if rt == 0
            k_f = kinf
        elseif rt == 1
            M = third_body_M(tab, r, C)
            k_f = kinf * M
            dkf_dM = kinf
        else
            M = third_body_M(tab, r, C)
            k_f = falloff_k(rt, kinf, klow, M, tab.troe, r * 4, T)
            kJac && (dkf_dM = falloff_dk_dM(rt, kinf, klow, M, tab.troe, r * 4, T))
        end
        k_r = 0.0
        dkr_dM = 0.0
        rev = tab.reversible[r + 1] != 0
        if rev
            lkc = logKc[r + 1]
            if k_f > 0.0
                log_kr = log(k_f) - lkc
                k_r = (log_kr > -700.0 && log_kr < 700.0) ? exp(log_kr) : (log_kr >= 700.0 ? exp(700.0) : 0.0)
            end
            if kJac && dkf_dM != 0.0
                sgn = dkf_dM > 0.0 ? 1.0 : -1.0
                log_d = log(abs(dkf_dM)) - lkc
                mag = (log_d > -700.0 && log_d < 700.0) ? exp(log_d) : (log_d >= 700.0 ? exp(700.0) : 0.0)
                dkr_dM = sgn * mag
            end
        end
        nf = tab.nreact[r + 1]
        np = tab.nprod[r + 1]
        prod_f, dpf = side_prod(tab.r_idx, tab.r_nu, r * 3, nf, C)
        prod_r = 0.0
        dpr = (0.0, 0.0, 0.0)
        if rev && (k_r != 0.0 || dkr_dM != 0.0)
            prod_r, dpr = side_prod(tab.p_idx, tab.p_nu, r * 3, np, C)
        end
    end
    return RxTerms(rt, nf, np, k_f, k_r, dkf_dM, dkr_dM, prod_f, prod_r, dpf, dpr)
end

# ------------------------------------------------------------- host-only code

function reaction_row_update!(tab, r, i, C, kf, k0, logKc, T, J, jo, w, kJac::Bool)
    nu_i = net_nu(tab, r, i)
    nu_i == 0 && return
    nu = Float64(nu_i)
    t = reaction_terms(tab, r, C, kf, k0, logKc, T, Val(kJac))
    w[i + 1] += nu * (t.k_f * t.prod_f - t.k_r * t.prod_r)
    kJac || return
    for j in 0:t.nf - 1
        J[jo + tab.r_idx[r * 3 + j + 1] + 1] += nu * t.k_f * t.dpf[j + 1]
    end
    if t.k_r != 0.0
        for j in 0:t.np - 1
            J[jo + tab.p_idx[r * 3 + j + 1] + 1] -= nu * t.k_r * t.dpr[j + 1]
        end
    end
    if t.rt != 0
        scale = nu * (t.dkf_dM * t.prod_f - t.dkr_dM * t.prod_r)
        for s in 1:NS
            J[jo + s] += scale
        end
        off = tab.eff_off[r + 1]
        for e in 0:tab.eff_len[r + 1] - 1
            J[jo + tab.eff_sp[off + e + 1] + 1] += scale * (tab.eff_eps[off + e + 1] - 1.0)
        end
    end
end

function assemble_all!(tab, C, kf, k0, logKc, T, row_off, row_reac, J, w; kJac = true)
    for i in 0:NS - 1
        jo = i * NS
        kJac && fill!(view(J, jo + 1:jo + NS), 0.0)
        w[i + 1] = 0.0
        for p in row_off[i + 1]:row_off[i + 2] - 1
            reaction_row_update!(tab, row_reac[p + 1], i, C, kf, k0, logKc, T, J, jo, w, kJac)
        end
    end
end

function prepare_all!(tab, T, kf, k0, logKc)
    for r in 0:NR - 1
        kf[r + 1], k0[r + 1], logKc[r + 1] = prepare_one(tab, r, T)
    end
end

function lu_factor!(A, perm)
    n = NS
    for i in 1:n
        perm[i] = i - 1
    end
    @inbounds for col in 0:n - 1
        piv = col
        maxa = abs(A[col * n + col + 1])
        for row in col + 1:n - 1
            v = abs(A[row * n + col + 1])
            if v > maxa
                maxa = v
                piv = row
            end
        end
        !(maxa > 1e-20) && return false
        if piv != col
            for k in 1:n
                A[col * n + k], A[piv * n + k] = A[piv * n + k], A[col * n + k]
            end
            perm[col + 1], perm[piv + 1] = perm[piv + 1], perm[col + 1]
        end
        diag = A[col * n + col + 1]
        for row in col + 1:n - 1
            f = A[row * n + col + 1] / diag
            A[row * n + col + 1] = f
            for k in col + 1:n - 1
                A[row * n + k + 1] -= f * A[col * n + k + 1]
            end
        end
    end
    return true
end

function lu_solve!(A, b)
    n = NS
    @inbounds for col in 0:n - 2
        bc = b[col + 1]
        for row in col + 1:n - 1
            b[row + 1] -= A[row * n + col + 1] * bc
        end
    end
    @inbounds for row in n - 1:-1:0
        x = b[row + 1] / A[row * n + row + 1]
        b[row + 1] = x
        for i in 0:row - 1
            b[i + 1] -= A[i * n + row + 1] * x
        end
    end
end

function apply_newton!(C, C0, w, J, rhs, perm, dt, factor)
    n = NS
    if factor
        for i in 0:n - 1, k in 0:n - 1
            a = -dt * J[i * n + k + 1]
            i == k && (a += 1.0)
            J[i * n + k + 1] = a
        end
        lu_factor!(J, perm) || return -1.0
    end
    for i in 1:n
        p = perm[i] + 1
        rhs[i] = C0[p] - C[p] + dt * w[p]
    end
    lu_solve!(J, rhs)
    rel = 0.0
    for i in 1:n
        old = C[i]
        nxt = old + rhs[i]
        nxt < 0.0 && (nxt = 0.0)
        C[i] = nxt
        r = abs(nxt - old) / (abs(old) + abs(nxt) + 1e-20)
        (r > rel || r != r) && (rel = r)
    end
    return rel
end

function init_zone!(zone, C)
    T = 1400.0 + 50.0 * (zone % 9)
    phi = 0.8 + 0.05 * (zone % 5)
    n_ch4 = 1.0
    n_o2 = 2.0 / phi
    n_n2 = 3.76 * n_o2
    ntot = n_ch4 + n_o2 + n_n2
    ctot = kPstd / (kRerg * T)
    fill!(C, 0.0)
    C[ID_CH4 + 1] = n_ch4 / ntot * ctot
    C[ID_O2 + 1] = n_o2 / ntot * ctot
    C[ID_N2 + 1] = n_n2 / ntot * ctot
    seed = 1e-6 * ctot
    C[ID_H + 1] += seed
    C[ID_O + 1] += seed
    C[ID_OH + 1] += seed
    C[ID_H2 + 1] += seed
    return T
end

struct StepResult
    code::Int
    rel::Float64
    iters::Int
end

mutable struct HostWork
    kf::Vector{Float64}; k0::Vector{Float64}; logKc::Vector{Float64}
    C0::Vector{Float64}; w::Vector{Float64}; rhs::Vector{Float64}; J::Vector{Float64}; perm::Vector{Int32}
end
HostWork() = HostWork(zeros(NR), zeros(NR), zeros(NR), zeros(NS), zeros(NS), zeros(NS), zeros(NS * NS), zeros(Int32, NS))

function host_step!(tab, C, hw::HostWork, T, dt, row_off, row_reac)
    copyto!(hw.C0, C)
    for it in 0:kNewtonMax - 1
        factor = it == 0
        assemble_all!(tab, C, hw.kf, hw.k0, hw.logKc, T, row_off, row_reac, hw.J, hw.w; kJac = factor)
        rel = apply_newton!(C, hw.C0, hw.w, hw.J, hw.rhs, hw.perm, dt, factor)
        !(rel >= 0.0) && return StepResult(1, rel, it + 1)
        rel < kNewtonTol && return StepResult(0, rel, it + 1)
    end
    return StepResult(2, 1.0, kNewtonMax)  # s.rel keeps the last value in C; unused
end

function host_zone!(tab, Cz, T, steps, dt, row_off, row_reac)
    hw = HostWork()
    prepare_all!(tab, T, hw.kf, hw.k0, hw.logKc)
    for _ in 1:steps
        host_step!(tab, Cz, hw, T, dt, row_off, row_reac).code != 0 && return 1
    end
    return 0
end

# integrates the canonical zones (one per thread) and copies them to the rest
function host_reference_canonical!(tab, temps, C, steps, dt, row_off, row_reac)
    zones = length(temps)
    n = min(zones, kCanonZones)
    Cc = C[1:n * NS]
    bad = zeros(Int, n)
    Threads.@threads :dynamic for z in 0:n - 1
        bad[z + 1] = host_zone!(tab, view(Cc, z * NS + 1:(z + 1) * NS), temps[z + 1], steps, dt, row_off, row_reac)
    end
    for z in 0:zones - 1
        c = z % kCanonZones
        C[z * NS + 1:(z + 1) * NS] = view(Cc, c * NS + 1:(c + 1) * NS)
    end
    return sum(bad)
end

function element_residual(w, comp)
    elem = zeros(NE)
    scale = 0.0
    for i in 0:NS - 1
        scale = max(scale, abs(w[i + 1]))
        for e in 0:NE - 1
            elem[e + 1] += Float64(comp[i * NE + e + 1]) * w[i + 1]
        end
    end
    err = 0.0
    for e in 1:NE
        err = max(err, abs(elem[e]))
    end
    return err / max(scale, 1e-30)
end

function element_drift(C0, C1, comp)
    a = zeros(NE)
    b = zeros(NE)
    scale = 0.0
    for i in 0:NS - 1
        for e in 0:NE - 1
            n = Float64(comp[i * NE + e + 1])
            a[e + 1] += n * C0[i + 1]
            b[e + 1] += n * C1[i + 1]
        end
        scale = max(scale, abs(C0[i + 1]))
    end
    err = 0.0
    for e in 1:NE
        err = max(err, abs(b[e] - a[e]))
    end
    enorm = 0.0
    for e in 1:NE
        enorm = max(enorm, abs(a[e]))
    end
    return err / max(enorm, 1e-30)
end

function jacobian_fd_error(tab, C, kf, k0, logKc, T, row_off, row_reac, Jexact)
    saved = copy(C)
    J = zeros(NS * NS)
    wp = zeros(NS)
    wm = zeros(NS)
    maxj = 0.0
    for v in Jexact
        maxj = max(maxj, abs(v))
    end
    worst = 0.0
    ncols = NS <= 64 ? NS : 4
    for k in 0:ncols - 1
        h = max(1e-7 * abs(saved[k + 1]), 1e-14)
        copyto!(C, saved)
        C[k + 1] = saved[k + 1] + h
        assemble_all!(tab, C, kf, k0, logKc, T, row_off, row_reac, J, wp)
        copyto!(C, saved)
        C[k + 1] = saved[k + 1] - h
        assemble_all!(tab, C, kf, k0, logKc, T, row_off, row_reac, J, wm)
        for i in 0:NS - 1
            fd = (wp[i + 1] - wm[i + 1]) / (2.0 * h)
            an = Jexact[i * NS + k + 1]
            mag = max(abs(an), abs(fd))
            mag < 1e-8 * max(maxj, 1.0) && continue
            worst = max(worst, abs(an - fd) / mag)
        end
    end
    copyto!(C, saved)
    return worst
end

function compare_buf(a, b)
    max_rel = 0.0
    finite = true
    for i in 1:min(length(a), length(b))
        if !isfinite(a[i]) || !isfinite(b[i])
            finite = false
            continue
        end
        diff = abs(a[i] - b[i])
        den = max(abs(a[i]), abs(b[i]))
        rel = den == 0.0 ? (diff == 0.0 ? 0.0 : 1.0) : diff / den
        rel > max_rel && (max_rel = rel)
    end
    return max_rel, finite
end

# ------------------------------------------------------------- device solver

# Every work item folds the kScanLanes partials as a tree: largest |a|, on a
# tie the lowest row. Work item 0 records the interchange. -1 on failure.
@inline function pfold(b::NTuple{N,Float64}, i::NTuple{N,Int32}) where {N}
    N == 1 && return b, i
    h = N ÷ 2
    take = ntuple(a -> (b[a + h] > b[a]) | ((b[a + h] == b[a]) & (i[a + h] < i[a])), Val(N ÷ 2))
    return pfold(ntuple(a -> take[a] ? b[a + h] : b[a], Val(N ÷ 2)),
                 ntuple(a -> take[a] ? i[a + h] : i[a], Val(N ÷ 2)))
end

@inline function pivot_pick(col, sh, shi, tid)
    @inbounds begin
        b = ntuple(a -> sh[SH_PIVV + a], Val(kScanLanes))
        i = ntuple(a -> shi[SI_PIVI + a], Val(kScanLanes))
    end
    bad = false
    for a in 1:kScanLanes
        bad |= i[a] < 0
    end
    bb, ii = pfold(b, i)
    (bad || !(bb[1] > 1e-20)) && return Int32(-1)
    p = ii[1]
    @inbounds if tid == 0 && p != col
        shi[SI_PERM + col + 1], shi[SI_PERM + p + 1] = shi[SI_PERM + p + 1], shi[SI_PERM + col + 1]
    end
    return p
end

@inline function stage_rows!(A, ao, tile, ld, rb, re, c0, w, tid, stride)
    tot = (re - rb) * w
    e = tid
    @inbounds while e < tot
        q = e ÷ w
        j = e - q * w
        tile[q * ld + j + 1] = A[ao + (rb + q) * NS + c0 + j + 1]
        e += stride
    end
end

# update_cols (stiff-ode-omp): columns kb..ke-1 take the factored columns
# p0..p0+pw-1; each work item keeps its column's Width U entries in
# registers (generated straight-line code, u_0..u_{Width-1}).
function gen_update_cols(Width, kStaged)
    fname = Symbol(:update_cols_, Width, kStaged ? :_staged : :_flat)
    u = [Symbol(:u_, i) for i in 0:Width - 1]
    uinit = Expr[]
    for i in 0:Width - 1
        body = Any[:(a = A[ao + (p0 + $i) * n + col + 1])]
        for c in 0:i - 1
            push!(body, :(a -= tile[$i * ld + $c + 1] * $(u[c + 1])))
        end
        push!(uinit, :($(u[i + 1]) = (active && $i < pw) ? (@inbounds begin; $(body...); a; end) : 0.0))
    end
    ustore = [:($i < pw && (@inbounds A[ao + (p0 + $i) * n + col + 1] = $(u[i + 1]))) for i in 1:Width - 1]
    four = Expr[]
    for c in 0:Width - 1
        push!(four, :(if $c < pw
            uc = $(u[c + 1])
            a0 -= tile[f0 + $c + 1] * uc
            a1 -= tile[f1 + $c + 1] * uc
            a2 -= tile[f2 + $c + 1] * uc
            a3 -= tile[f3 + $c + 1] * uc
        end))
    end
    one = [:($c < pw && (a -= tile[fr + $c + 1] * $(u[c + 1]))) for c in 0:Width - 1]
    quote
        @inline function $fname(A, ao, tile, ld::Int32, cap::Int32, p0::Int32, pw::Int32, kb::Int32, ke::Int32,
                                tid::Int32, stride::Int32)
            n = Int32(NS)
            W = ke - kb
            p1 = p0 + pw
            R = $kStaged ? cap ÷ ld : n
            base = stride >= W ? stride ÷ W : Int32(1)
            extra = stride >= W ? stride - base * W : Int32(0)
            nthr = stride >= W ? stride : W
            t0 = Int32(0)
            while t0 < nthr
                t = t0 + tid
                active = t < nthr
                if t < (base + Int32(1)) * extra
                    kk = t % extra
                    g = t ÷ extra
                    G = base + Int32(1)
                else
                    t1 = t - (base + Int32(1)) * extra
                    kk = extra + t1 % (W - extra)
                    g = t1 ÷ (W - extra)
                    G = base
                end
                col = kb + kk
                rb = p0
                re = $kStaged ? min(p0 + R, n) : n
                if $kStaged
                    JACC.sync_workgroup()
                    stage_rows!(A, ao, tile, ld, rb, re, p0, pw, tid, stride)
                    JACC.sync_workgroup()
                end
                $(uinit...)
                JACC.sync_workgroup()
                if active && g == 0
                    $(ustore...)
                end
                r = p1 + g
                while true
                    if active
                        @inbounds while r + Int32(3) * G < re
                            f0 = (r - rb) * ld
                            f1 = (r + G - rb) * ld
                            f2 = (r + Int32(2) * G - rb) * ld
                            f3 = (r + Int32(3) * G - rb) * ld
                            a0 = A[ao + r * n + col + 1]
                            a1 = A[ao + (r + G) * n + col + 1]
                            a2 = A[ao + (r + Int32(2) * G) * n + col + 1]
                            a3 = A[ao + (r + Int32(3) * G) * n + col + 1]
                            $(four...)
                            A[ao + r * n + col + 1] = a0
                            A[ao + (r + G) * n + col + 1] = a1
                            A[ao + (r + Int32(2) * G) * n + col + 1] = a2
                            A[ao + (r + Int32(3) * G) * n + col + 1] = a3
                            r += Int32(4) * G
                        end
                        @inbounds while r < re
                            fr = (r - rb) * ld
                            a = A[ao + r * n + col + 1]
                            $(one...)
                            A[ao + r * n + col + 1] = a
                            r += G
                        end
                    end
                    (!$kStaged || re >= n) && break
                    rb = re
                    re = min(rb + R, n)
                    JACC.sync_workgroup()
                    stage_rows!(A, ao, tile, ld, rb, re, p0, pw, tid, stride)
                    JACC.sync_workgroup()
                end
                t0 += stride
            end
            JACC.sync_workgroup()
        end
    end
end
eval(gen_update_cols(kSub, false))
eval(gen_update_cols(kPanel, true))

# lu_factor_tiled: panels of kPanel columns, each factored kSub columns at a
# time in the shared tile, then the trailing columns updated in one pass.
@inline function lu_factor_tiled(A, ao, sh, shi, tid::Int32, stride::Int32)
    n = Int32(NS)
    ld = Int32(kTileLd)
    tile = sh
    c0 = Int32(0)
    while c0 < n
        c1 = min(c0 + Int32(kPanel), n)
        s0 = c0
        while s0 < c1
            bw = min(c1 - s0, Int32(kSub))
            s1 = s0 + bw
            prow = n - s0
            e = tid
            @inbounds while e < prow * bw
                q = e ÷ bw
                j = e - q * bw
                tile[q * ld + j + 1] = A[ao + (s0 + q) * n + s0 + j + 1]
                e += stride
            end
            JACC.sync_workgroup()
            for col in s0:s1 - Int32(1)
                lc = col - s0
                if tid < kScanLanes
                    lane = tid
                    best = -1.0; bi = n
                    best2 = -1.0; bi2 = n
                    r = col + lane
                    @inbounds while r + Int32(kScanLanes) < n
                        v = abs(tile[(r - s0) * ld + lc + 1])
                        v2 = abs(tile[(r + Int32(kScanLanes) - s0) * ld + lc + 1])
                        take = v > best
                        best = take ? v : best
                        bi = take ? r : bi
                        take2 = v2 > best2
                        best2 = take2 ? v2 : best2
                        bi2 = take2 ? r + Int32(kScanLanes) : bi2
                        r += Int32(2 * kScanLanes)
                    end
                    if r < n
                        @inbounds v = abs(tile[(r - s0) * ld + lc + 1])
                        take = v > best
                        best = take ? v : best
                        bi = take ? r : bi
                    end
                    take = (best2 > best) | ((best2 == best) & (bi2 < bi))
                    best = take ? best2 : best
                    bi = take ? bi2 : bi
                    if lane == 0
                        @inbounds d = abs(tile[lc * ld + lc + 1])
                        d != d && (bi = Int32(-1))
                    end
                    @inbounds sh[SH_PIVV + lane + 1] = best
                    @inbounds shi[SI_PIVI + lane + 1] = bi
                end
                JACC.sync_workgroup()
                piv = pivot_pick(col, sh, shi, tid)
                piv < 0 && return false
                if piv != col
                    k = tid
                    @inbounds while k < n
                        if k >= s0 && k < s1
                            j = k - s0
                            tile[lc * ld + j + 1], tile[(piv - s0) * ld + j + 1] =
                                tile[(piv - s0) * ld + j + 1], tile[lc * ld + j + 1]
                        else
                            A[ao + col * n + k + 1], A[ao + piv * n + k + 1] =
                                A[ao + piv * n + k + 1], A[ao + col * n + k + 1]
                        end
                        k += stride
                    end
                    JACC.sync_workgroup()
                end
                pr = lc * ld
                @inbounds diag = tile[pr + lc + 1]
                r = col + Int32(1) + tid
                @inbounds while r < n
                    tr = (r - s0) * ld
                    f = tile[tr + lc + 1] / diag
                    for j in lc + Int32(1):bw - Int32(1)
                        tile[tr + j + 1] -= f * tile[pr + j + 1]
                    end
                    tile[tr + lc + 1] = f
                    r += stride
                end
                JACC.sync_workgroup()
            end
            e = tid
            @inbounds while e < prow * bw
                q = e ÷ bw
                j = e - q * bw
                A[ao + (s0 + q) * n + s0 + j + 1] = tile[q * ld + j + 1]
                e += stride
            end
            JACC.sync_workgroup()
            if s1 < c1
                update_cols_8_flat(A, ao, tile, ld, n * ld, s0, bw, s1, c1, tid, stride)
            end
            s0 += Int32(kSub)
        end
        if c1 < n
            update_cols_40_staged(A, ao, tile, Int32(tile_ld(kPanel)), n * ld, c0, c1 - c0, c1, n, tid, stride)
        end
        c0 += Int32(kPanel)
    end
    return true
end

# lu_solve across the block, blocked by kSolveRows rows; x lives in the tile
# (sx), each diagonal block is staged after it (sd) and work item 0
# substitutes it in place.
@inline function lu_solve_block(A, ao, b, bo, out, sh, tid::Int32, stride::Int32)
    n = Int32(NS)
    nb = Int32(kSolveRows)
    sd = n  # offset of sd in sh
    i = tid
    @inbounds while i < n
        sh[i + 1] = b[bo + i + 1]
        i += stride
    end
    c0 = Int32(0)
    while c0 < n
        bw = min(n - c0, nb)
        c1 = c0 + bw
        e = tid
        @inbounds while e < bw * bw
            q = e ÷ bw
            j = e - q * bw
            sh[sd + e + 1] = A[ao + (c0 + q) * n + c0 + j + 1]
            e += stride
        end
        JACC.sync_workgroup()
        if tid == 0
            @inbounds for j in Int32(0):nb - Int32(2), l in j + Int32(1):nb - Int32(1)
                sh[c0 + l + 1] -= sh[sd + l * nb + j + 1] * sh[c0 + j + 1]
            end
        end
        JACC.sync_workgroup()
        r = c1 + tid
        @inbounds while r < n
            xr = sh[r + 1]
            for col in c0:c1 - Int32(1)
                xr -= A[ao + r * n + col + 1] * sh[col + 1]
            end
            sh[r + 1] = xr
            r += stride
        end
        c0 += nb
    end
    c1 = n
    while c1 > 0
        bw = min(c1, nb)
        c0 = c1 - bw
        e = tid
        @inbounds while e < bw * bw
            q = e ÷ bw
            j = e - q * bw
            sh[sd + e + 1] = A[ao + (c0 + q) * n + c0 + j + 1]
            e += stride
        end
        JACC.sync_workgroup()
        if tid == 0
            @inbounds for j in nb - Int32(1):Int32(-1):Int32(0)
                x = sh[c0 + j + 1] / sh[sd + j * nb + j + 1]
                sh[c0 + j + 1] = x
                for l in Int32(0):j - Int32(1)
                    sh[c0 + l + 1] -= sh[sd + l * nb + j + 1] * x
                end
            end
        end
        JACC.sync_workgroup()
        r = tid
        @inbounds while r < c0
            xr = sh[r + 1]
            for col in c1 - Int32(1):Int32(-1):c0
                xr -= A[ao + r * n + col + 1] * sh[col + 1]
            end
            sh[r + 1] = xr
            r += stride
        end
        c1 -= nb
    end
    JACC.sync_workgroup()
    i = tid
    @inbounds while i < n
        out[bo + i + 1] = sh[i + 1]
        i += stride
    end
end

# returns false (uniformly) when the factorization failed
@inline function newton_block(C, C0, w, J, rhs, zo, jo, dt::Float64, factor::Bool, sh, shi, tid::Int32, stride::Int32)
    n = Int32(NS)
    if factor
        i = tid
        @inbounds while i < n
            shi[SI_PERM + i + 1] = i
            i += stride
        end
        JACC.sync_workgroup()
        ok = lu_factor_tiled(J, jo, sh, shi, tid, stride)
        if !ok
            if tid == 0
                @inbounds shi[SI_SFAIL + 1] = 1
                @inbounds sh[SH_SREL + 1] = -1.0
            end
            JACC.sync_workgroup()
            return
        end
    end
    i = tid
    @inbounds while i < n
        p = shi[SI_PERM + i + 1]
        rhs[zo + i + 1] = C0[zo + p + 1] - C[zo + p + 1] + dt * w[zo + p + 1]
        i += stride
    end
    JACC.sync_workgroup()
    lu_solve_block(J, jo, rhs, zo, w, sh, tid, stride)
    JACC.sync_workgroup()
    i = tid
    @inbounds while i < n
        old = C[zo + i + 1]
        nxt = old + w[zo + i + 1]
        nxt < 0.0 && (nxt = 0.0)
        C[zo + i + 1] = nxt
        rhs[zo + i + 1] = abs(nxt - old) / (abs(old) + abs(nxt) + 1e-20)
        i += stride
    end
    JACC.sync_workgroup()
    if tid == 0
        m = 0.0
        @inbounds for i in 1:NS
            v = rhs[zo + i]
            (v > m || v != v) && (m = v)
        end
        @inbounds sh[SH_SREL + 1] = m
    end
    JACC.sync_workgroup()
end

# Split assembly: each reaction to one work item (terms into rx), then each
# species row to a group of kRowGroup work items, lane l taking the columns
# k % 32 == l and lane n % 32 the rate.
@inline function split_assemble(tab, C, kf, k0, logKc, T::Float64, row_off, row_reac, rx, J, w,
                                zo, ro, xo, jo, factor::Bool, dt::Float64, tid::Int32, bdim::Int32)
    n = Int32(NS)
    nr = NR
    Cz = view(C, zo + 1:zo + NS)
    kfz = view(kf, ro + 1:ro + NR)
    k0z = view(k0, ro + 1:ro + NR)
    lkz = view(logKc, ro + 1:ro + NR)
    kF, kR, F, G, dpf, dpr = xo, xo + nr, xo + 2nr, xo + 3nr, xo + 4nr, xo + 7nr
    r = tid
    @inbounds while r < nr
        if factor
            t = reaction_terms(tab, r, Cz, kfz, k0z, lkz, T, Val(true))
            rx[kF + r + 1] = t.k_f
            rx[kR + r + 1] = t.k_r
            rx[G + r + 1] = t.dkf_dM * t.prod_f - t.dkr_dM * t.prod_r
            for j in 0:2
                rx[dpf + j * nr + r + 1] = j < t.nf ? t.dpf[j + 1] : 0.0
                rx[dpr + j * nr + r + 1] = t.dpr[j + 1]
            end
        else
            t = reaction_terms(tab, r, Cz, kfz, k0z, lkz, T, Val(false))
        end
        rx[F + r + 1] = t.k_f * t.prod_f - t.k_r * t.prod_r
        r += bdim
    end
    JACC.sync_workgroup()
    if !factor
        i = tid
        @inbounds while i < n
            wi = 0.0
            for p in row_off[i + 1]:row_off[i + 2] - Int32(1)
                rr = row_reac[p + 1]
                wi += Float64(net_nu(tab, rr, i)) * rx[F + rr + 1]
            end
            w[zo + i + 1] = wi
            i += bdim
        end
        return
    end
    ws = Int32(kRowGroup)
    lane = tid & (ws - Int32(1))
    ngroup = bdim ÷ ws
    i = tid < ngroup * ws ? tid ÷ ws : n
    @inbounds while i < n
        pb = row_off[i + 1]
        pe = row_off[i + 2]
        jr = jo + i * n
        wi = 0.0
        k = lane
        while k < n
            J[jr + k + 1] = 0.0
            k += ws
        end
        for p in pb:pe - Int32(1)
            rr = row_reac[p + 1]
            nu = Float64(net_nu(tab, rr, i))
            (n % ws) == lane && (wi += nu * rx[F + rr + 1])
            tf = nu * rx[kF + rr + 1]
            for j in 0:tab.nreact[rr + 1] - 1
                sp = tab.r_idx[rr * 3 + j + 1]
                (sp % ws) == lane && (J[jr + sp + 1] += tf * rx[dpf + j * nr + rr + 1])
            end
            kr = rx[kR + rr + 1]
            if kr != 0.0
                trr = nu * kr
                for j in 0:tab.nprod[rr + 1] - 1
                    sp = tab.p_idx[rr * 3 + j + 1]
                    (sp % ws) == lane && (J[jr + sp + 1] -= trr * rx[dpr + j * nr + rr + 1])
                end
            end
            if tab.rtype[rr + 1] != 0
                scale = nu * rx[G + rr + 1]
                off = tab.eff_off[rr + 1]
                len = tab.eff_len[rr + 1]
                k = lane
                while k < n
                    J[jr + k + 1] += scale
                    for e in 0:len - 1
                        tab.eff_sp[off + e + 1] == k && (J[jr + k + 1] += scale * (tab.eff_eps[off + e + 1] - 1.0))
                    end
                    k += ws
                end
            end
        end
        (n % ws) == lane && (w[zo + i + 1] = wi)
        k = lane
        while k < n
            a = -dt * J[jr + k + 1]
            k == i && (a += 1.0)
            J[jr + k + 1] = a
            k += ws
        end
        i += ngroup
    end
end

@inline function solver_kernel(gi, tab, row_off, row_reac, Tzone, gC, gC0, gW, gRhs, gJ, gKf, gK0, gLogKc,
                               steps::Int32, dt::Float64, status, niters, gPart)
    sh = shared_inline(SharedZeros{Float64,SH_WORDS}())
    shi = reinterpret(Int32, sh)
    w0 = (gi - 1) % Int32
    zone = w0 ÷ Int32(kBlock)
    tid = w0 - zone * Int32(kBlock)
    bdim = Int32(kBlock)
    zo = Int(zone) * NS
    ro = Int(zone) * NR
    jo = Int(zone) * NS * NS
    xo = Int(zone) * kRxTerms * NR
    @inbounds begin
        T = Tzone[zone + 1]
        r = tid
        while r < NR
            gKf[ro + r + 1], gK0[ro + r + 1], gLogKc[ro + r + 1] = prepare_one(tab, r, T)
            r += bdim
        end
        JACC.sync_workgroup()
        if tid == 0
            sh[SH_SREL + 1] = 1.0
            shi[SI_SFAIL + 1] = 0
        end
        JACC.sync_workgroup()
        for step in 1:steps
            shi[SI_SFAIL + 1] != 0 && break
            i = tid
            while i < NS
                gC0[zo + i + 1] = gC[zo + i + 1]
                i += bdim
            end
            JACC.sync_workgroup()
            for it in 0:kNewtonMax - 1
                factor = it == 0
                split_assemble(tab, gC, gKf, gK0, gLogKc, T, row_off, row_reac, gPart, gJ, gW,
                               zo, ro, xo, jo, factor, dt, tid, bdim)
                JACC.sync_workgroup()
                newton_block(gC, gC0, gW, gJ, gRhs, zo, jo, dt, factor, sh, shi, tid, bdim)
                JACC.sync_workgroup()
                if tid == 0
                    done = Int32(it + 1)
                    done > niters[zone + 1] && (niters[zone + 1] = done)
                end
                JACC.sync_workgroup()
                (shi[SI_SFAIL + 1] != 0 || sh[SH_SREL + 1] < kNewtonTol) && break
            end
            if shi[SI_SFAIL + 1] != 0
                tid == 0 && (status[zone + 1] = 1)
                break
            end
            if !(sh[SH_SREL + 1] < kNewtonTol)
                tid == 0 && (status[zone + 1] = 2)
                break
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------- driver

function build_synthetic()
    comp = Int32[kSynthComp[(s % kSynthBase) * NE + e + 1] for s in 0:NS - 1 for e in 0:NE - 1]
    slots = (NS - 1) ÷ kSynthBase
    r_idx = zeros(Int32, NR * 3); r_nu = zeros(Int32, NR * 3)
    p_idx = zeros(Int32, NR * 3); p_nu = zeros(Int32, NR * 3)
    A_high = zeros(NR); Ea_high = zeros(NR)
    for r in 0:NR - 1
        base = r % kSynthBase
        slot = 1 + (r ÷ kSynthBase) % slots
        prod = base + slot * kSynthBase
        prod >= NS && (prod = base + kSynthBase)
        r_idx[r * 3 + 1] = base
        r_nu[r * 3 + 1] = 1
        p_idx[r * 3 + 1] = prod
        p_nu[r * 3 + 1] = 1
        A_high[r + 1] = 1.0e7 * (1.0 + (r % 5))
        Ea_high[r + 1] = 8000.0 + 250.0 * (r % 17)
    end
    nasa = zeros(NS * 7)
    for s in 0:NS - 1
        nasa[s * 7 + 1] = 3.5
        nasa[s * 7 + 6] = -1.0e3
    end
    tab = (rtype = zeros(Int32, NR), reversible = ones(Int32, NR), nreact = ones(Int32, NR),
           nprod = ones(Int32, NR), r_idx = r_idx, r_nu = r_nu, p_idx = p_idx, p_nu = p_nu,
           eff_off = zeros(Int32, NR), eff_len = zeros(Int32, NR), eff_sp = zeros(Int32, N_EFF),
           eff_eps = ones(N_EFF), troe = zeros(NR * 4), A_high = A_high, B_high = zeros(NR),
           Ea_high = Ea_high, A_low = zeros(NR), B_low = zeros(NR), Ea_low = zeros(NR),
           nasa_lo = nasa, nasa_hi = copy(nasa), tmid = fill(1000.0, NS))
    return tab, comp
end

function run(zones, iters, steps, warmup, dt_user)
    zones <= 0 && (zones = kDefaultZones)
    tab, comp = build_synthetic()

    tmp = [Int32[] for _ in 1:NS]
    for r in 0:NR - 1, s in 0:NS - 1
        net_nu(tab, r, s) != 0 && push!(tmp[s + 1], r)
    end
    row_off = Int32[0; cumsum(Int32.(length.(tmp)))]
    row_reac = reduce(vcat, tmp)
    max_row = maximum(length.(tmp))

    println("device: JACC backend ", JACC.backend)
    @printf("species: %d  reactions: %d  csr: %d  max_row: %d\n", NS, NR, length(row_reac), max_row)
    @printf("block: %d  panel: %d  sub: %d  smem: %d\n", kBlock, kPanel, kSub, kTileWords * 8)
    @printf("zones: %d  iters: %d  steps: %d  warmup: %d  newton_max: %d\n", zones, iters, steps,
            warmup, kNewtonMax)

    ncanon = kCanonZones
    Ccan = zeros(ncanon * NS)
    Tcan = zeros(ncanon)
    for z in 0:ncanon - 1
        Tcan[z + 1] = init_zone!(z, view(Ccan, z * NS + 1:(z + 1) * NS))
    end
    kf, k0, logKc = zeros(NR), zeros(NR), zeros(NR)
    w = zeros(NS)
    J = zeros(NS * NS)
    lam = 0.0
    ilam = 0
    elem_w = 0.0
    for z in 0:ncanon - 1
        prepare_all!(tab, Tcan[z + 1], kf, k0, logKc)
        assemble_all!(tab, view(Ccan, z * NS + 1:(z + 1) * NS), kf, k0, logKc, Tcan[z + 1], row_off, row_reac, J, w)
        ez = element_residual(w, comp)
        (z == 0 || ez > elem_w) && (elem_w = ez)
        for i in 0:NS - 1
            diag = -J[i * NS + i + 1]
            if diag > lam
                lam = diag
                ilam = z
            end
        end
    end
    prepare_all!(tab, Tcan[1], kf, k0, logKc)
    C0view = view(Ccan, 1:NS)
    assemble_all!(tab, C0view, kf, k0, logKc, Tcan[1], row_off, row_reac, J, w)
    jac_err = jacobian_fd_error(tab, C0view, kf, k0, logKc, Tcan[1], row_off, row_reac, J)
    kinetics_ok = elem_w < 1e-9 && jac_err < kJacTol && isfinite(jac_err)
    @printf("element_w: %.3e  jac_fd: %.3e  %s\n", elem_w, jac_err, kinetics_ok ? "ok" : "FAIL")
    kinetics_ok || return 1
    if !(lam > 0.0)
        println(stderr, "Jacobian diagonal is not stiff")
        return 1
    end
    dt = dt_user > 0.0 ? dt_user : 5.0 / lam
    dt_cfl = 5.0 / lam
    hw = HostWork()
    function try_step(z, step_dt)
        prepare_all!(tab, Tcan[z + 1], hw.kf, hw.k0, hw.logKc)
        Cwork = Ccan[z * NS + 1:(z + 1) * NS]
        return host_step!(tab, Cwork, hw, Tcan[z + 1], step_dt, row_off, row_reac)
    end
    probe = try_step(ilam, dt)
    if dt_user <= 0.0
        shrinks = 0
        while probe.code != 0 && shrinks < 12
            dt *= 0.5
            shrinks += 1
            probe = try_step(ilam, dt)
        end
    end
    explicit_min = 1e300
    istiff = 0
    prepare_all!(tab, Tcan[ilam + 1], kf, k0, logKc)
    Cl = view(Ccan, ilam * NS + 1:(ilam + 1) * NS)
    assemble_all!(tab, Cl, kf, k0, logKc, Tcan[ilam + 1], row_off, row_reac, J, w)
    for i in 0:NS - 1
        explicit_min = min(explicit_min, Cl[i + 1] + dt * w[i + 1])
        -J[i * NS + i + 1] >= lam * (1.0 - 1e-12) && (istiff = i)
    end
    explicit_amp = 1.0 + dt_cfl * J[istiff * NS + istiff + 1]
    explicit_march = 0.0
    Ce = collect(Cl)
    Ce[istiff + 1] *= 2.0
    for _ in 1:8
        assemble_all!(tab, Ce, kf, k0, logKc, Tcan[ilam + 1], row_off, row_reac, J, w)
        for i in 1:NS
            Ce[i] += dt_cfl * w[i]
            explicit_march = min(explicit_march, Ce[i])
        end
        explicit_march < 0.0 && break
    end
    @printf("stiffness: %.6e  dt: %.6e  cfl: %.3f  newton_probe: %d iters %d rel %.3e\n", lam, dt,
            lam * dt, probe.code, probe.iters, probe.rel)
    @printf("explicit_min: %.6e  explicit_amp: %.3f  explicit_march: %.6e\n", explicit_min,
            explicit_amp, explicit_march)
    if probe.code != 0
        println(stderr, "backward Euler did not converge during the dt search")
        return 1
    end
    if !(explicit_amp < 0.0) || !(explicit_march < 0.0)
        println(stderr, "explicit Euler at CFL 5 did not show the stiff mode")
        return 1
    end

    state0 = zeros(zones * NS)
    temps = zeros(zones)
    for z in 0:zones - 1
        temps[z + 1] = init_zone!(z, view(state0, z * NS + 1:(z + 1) * NS))
    end

    dtab = map(JACC.array, tab)
    d_row_off = JACC.array(row_off)
    d_row_reac = JACC.array(row_reac)
    d_T = JACC.array(temps)
    nz = length(state0)
    d_C, d_C0, d_w, d_rhs = (JACC.array(Float64, nz) for _ in 1:4)
    d_J = JACC.array(Float64, nz * NS)
    d_kf, d_k0, d_logKc = (JACC.array(Float64, zones * NR) for _ in 1:3)
    d_status = JACC.zeros(Int32, zones)
    d_niters = JACC.zeros(Int32, zones)
    d_part = JACC.array(Float64, zones * kRxTerms * NR)
    zeros_i = zeros(Int32, zones)
    launch(nsteps) = JACC.parallel_for(range = zones * kBlock, f = solver_kernel,
        args = (dtab, d_row_off, d_row_reac, d_T, d_C, d_C0, d_w, d_rhs, d_J, d_kf, d_k0, d_logKc,
                Int32(nsteps), dt, d_status, d_niters, d_part),
        sync = false, threads = kBlock, shmem_size = SH_WORDS * sizeof(Float64))

    # untimed launches, then timed ones, all continuing from state0
    function exec(untimed, timed)
        copyto!(d_C, state0)
        copyto!(d_status, zeros_i)
        copyto!(d_niters, zeros_i)
        for _ in 1:untimed
            launch(steps)
        end
        t = elapsed_ns() do
            for _ in 1:timed
                launch(steps)
            end
        end
        st = Array(d_status)
        ni = Array(d_niters)
        newton_bad = count(!=(0), st)
        states = Array(d_C)
        newton_bad > 0 && @printf("newton_fail full zones %d\n", newton_bad)
        return (seconds = t * 1e-9 / timed, newton_bad = newton_bad, max_iters = maximum(ni), states = states)
    end

    # JIT warm-up: one step from state0 (exec reloads state0 before each use)
    launch(1)
    elapsed_ns(() -> nothing)

    check = exec(0, 1)
    drift = element_drift(state0, check.states, comp)
    @printf("element_drift: %.3e\n", drift)
    @printf("zone0 T %.1f CH4 %.6e O2 %.6e H %.6e OH %.6e\n", temps[1], check.states[ID_CH4 + 1],
            check.states[ID_O2 + 1], check.states[ID_H + 1], check.states[ID_OH + 1])
    @printf("newton_iters_max: %d\n", check.max_iters)

    ref = copy(state0)
    t_cpu0 = time_ns()
    cpu_bad = host_reference_canonical!(tab, temps, ref, steps, dt, row_off, row_reac)
    cpu_seconds = (time_ns() - t_cpu0) * 1e-9
    @printf("RESULT cpu %.6f s %s\n", cpu_seconds, cpu_bad != 0 ? "FAIL" : "PASS")
    cpu_bad != 0 && @printf("newton_fail cpu zones %d\n", cpu_bad)
    max_rel, finite = compare_buf(ref, check.states)
    if !(cpu_bad == 0 && check.newton_bad == 0 && finite && max_rel <= kRelTol)
        @printf("relative-error %.3e FAIL\n", max_rel)
        @printf("stiff-ode: FAIL\n")
        return 1
    end

    timed = exec(warmup, iters)
    pass = timed.newton_bad == 0
    @printf("RESULT block-size %d %.6f s relative-error %.3e %s\n", kBlock, timed.seconds, max_rel,
            pass ? "PASS" : "FAIL")
    @printf("speedup_vs_cpu: %.3fx\n", cpu_seconds / timed.seconds)
    @printf("stiff-ode: %s\n", pass ? "PASS" : "FAIL")
    return pass ? 0 : 1
end

function main(args)
    zones, iters, steps, warmup, dt_user = 0, 10, 100, 5, 0.0
    i = 1
    function need(flag)
        if i + 1 > length(args)
            println(stderr, "missing value for ", flag)
            exit(1)
        end
        i += 1
        return args[i]
    end
    atoi(s) = something(tryparse(Int, s), 0)
    while i <= length(args)
        a = args[i]
        if a == "--zones"; zones = atoi(need(a))
        elseif a == "--iters"; iters = atoi(need(a))
        elseif a == "--steps"; steps = atoi(need(a))
        elseif a == "--warmup"; warmup = atoi(need(a))
        elseif a == "--dt"; dt_user = something(tryparse(Float64, need(a)), 0.0)
        elseif a == "--help" || a == "-h"
            println(stderr, "usage: main.jl [--zones N] [--iters N] [--steps N] [--warmup N] [--dt SEC]")
            return 0
        else
            println(stderr, "unknown argument ", a)
            println(stderr, "usage: main.jl [--zones N] [--iters N] [--steps N] [--warmup N] [--dt SEC]")
            return 1
        end
        i += 1
    end
    if iters < 1 || steps < 1 || warmup < 0
        println(stderr, "iters and steps must be positive and warmup non-negative")
        return 1
    end
    return run(zones, iters, steps, warmup, dt_user)
end

exit(main(ARGS))
