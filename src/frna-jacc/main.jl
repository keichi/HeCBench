# Ported from frna-cuda (built with -DINT -use_fast_math): minimum free energy
# fill of RNA folding (RNAstructure recursions), one launch per kernel and
# fragment length d.
# Usage: DATAPATH=/abs/path/to/prna-cuda/data_tables main.jl <sequence or file> <output file>
# The kernels with 256-thread blocks and a shared-memory min reduction
# (calc_V_bulge_internal, calc_coaxial, calc_WM, calc_wl_coax,
# calc_w5_and_w3) keep CUDA's groups and reduction (JACC.shared); the
# <<<n,1>>> kernels are one work item per i. The parameter tables are packed
# into one Int32 device array (offsets below).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const A_, C_, G_, U_ = Int32(0), Int32(1), Int32(2), Int32(3)
const INF = Int32(14000)
const NOT_A_NUMBER = Int32(14000)
const LOOP_MIN = Int32(3)
const LOOP_MAX = Int32(30)
const LOOKUP_TABLE_MAX = 120
const RT = 1.987213e-3 * 310.15
const NTHREAD = 256

# packed parameter layout (0-based offsets into P)
const T_COAXIAL = Int32(0)
const T_COAXSTACK = Int32(256)
const T_STACK = Int32(512)
const T_TSTACK = Int32(768)
const T_TSTACKCOAX = Int32(1024)
const T_TSTACKH = Int32(1280)
const T_TSTACKI = Int32(1536)
const T_TSTACKI1N = Int32(1792)
const T_TSTACKI23 = Int32(2048)
const T_TSTACKM = Int32(2304)
const ILI = Int32(2560)   # internal_loop_initiation[31]
const BLI = Int32(2591)   # bulge_loop_initiation[31]
const HLI = Int32(2622)   # hairpin_loop_initiation[31]
const SC = Int32(2653)    # scalars
const S_EXTRAP, S_MAXCORR, S_FM1, S_A, S_B, S_C, S_A2C, S_A2B2C, S_TAU, S_GGG, S_CSLOPE, S_CINTER, S_C3, S_SINGLEC,
      S_NTRI, S_NTL, S_NHEXA = ntuple(k -> SC + Int32(k - 1), 17)
const TRI = Int32(2672)   # 120 x (5 bases, val)
const TL = Int32(3392)    # 120 x (6 bases, val)
const HEXA = Int32(4232)  # 120 x (8 bases, val)
const D3P = Int32(5312)
const D5P = Int32(5376)
const INT11 = Int32(5440)
const INT22 = Int32(9536)
const INT21 = Int32(75072)
const PSIZE = 91456

function die(msg)
    println(stderr, msg)
    exit(1)
end

############################ device helpers (0-based indices) ############################

@inline sb(s, i) = @inbounds s[i+Int32(1)]
@inline pv(P, k) = @inbounds P[k+Int32(1)]
@inline t3(P, base, a, b, c) = pv(P, base + (a * Int32(4) + b) * Int32(4) + c)
@inline t4(P, base, a, b, c, d) = pv(P, base + ((a * Int32(4) + b) * Int32(4) + c) * Int32(4) + d)
@inline ind(i, j, n) = i * n + j

@inline is_cp(i, j) = (i == A_ && j == U_) || (i == C_ && j == G_) || (i == G_ && j == U_)
@inline is_canonical_pair(i, j) = is_cp(i, j) || is_cp(j, i)
@inline cp(i, j, s) = j - i - Int32(1) >= LOOP_MIN && is_canonical_pair(sb(s, i), sb(s, j))

@inline function can_pair(i, j, n, s)
    if j < i
        i, j = j, i
    end
    return cp(i, j, s) && ((i > 0 && j < n - Int32(1) && cp(i - Int32(1), j + Int32(1), s)) || cp(i + Int32(1), j - Int32(1), s))
end

@inline function not_isolated(i, j, n, s)
    if j < i
        i, j = j, i
    end
    return is_canonical_pair(sb(s, i), sb(s, j)) &&
           ((i > 0 && j < n - Int32(1) && cp(i - Int32(1), j + Int32(1), s)) || cp(i + Int32(1), j - Int32(1), s))
end

@inline wrap(i, n) = i >= n ? i - n : i

# array_val: (pairable?, a[ind(i,j,n)])
@inline function array_val(a, i, j, n, s)
    can_pair(i, j, n, s) || return (false, Int32(0))
    return (true, @inbounds a[ind(i, j, n)+Int32(1)])
end

@inline terminal_U_penalty(s, i, j, P) = (sb(s, i) == U_ || sb(s, j) == U_) ? pv(P, S_TAU) : Int32(0)
@inline dangle_3p_energy(s, i, j, ip1, P) = t3(P, D3P, sb(s, i), sb(s, j), sb(s, ip1)) + terminal_U_penalty(s, i, j, P)
@inline dangle_5p_energy(s, i, j, jm1, P) = t3(P, D5P, sb(s, i), sb(s, j), sb(s, jm1)) + terminal_U_penalty(s, i, j, P)
@inline terminal_stack(s, i, j, ip1, jm1, P) =
    t4(P, T_TSTACK, sb(s, i), sb(s, j), sb(s, ip1), sb(s, jm1)) + terminal_U_penalty(s, i, j, P)
@inline terminal_stack_multibranch(s, i, j, ip1, jm1, P) =
    t4(P, T_TSTACKM, sb(s, i), sb(s, j), sb(s, ip1), sb(s, jm1)) + terminal_U_penalty(s, i, j, P)

@inline function contains_only_base(b, n, s, off)
    for k in Int32(0):n-Int32(1)
        sb(s, off + k) != b && return false
    end
    return true
end

# lookup_find(&s[i], d): (found, val)
@inline function lookup_find(s, i, d, P)
    if d == 3
        base, cnt, w = TRI, pv(P, S_NTRI), Int32(6)
    elseif d == 4
        base, cnt, w = TL, pv(P, S_NTL), Int32(7)
    elseif d == 6
        base, cnt, w = HEXA, pv(P, S_NHEXA), Int32(9)
    else
        return (false, Int32(0))
    end
    for k in Int32(0):cnt-Int32(1)
        e = base + k * w
        m = true
        for q in Int32(0):d+Int32(1)
            if sb(s, i + q) != pv(P, e + q)
                m = false
                break
            end
        end
        m && return (true, pv(P, e + w - Int32(1)))
    end
    return (false, Int32(0))
end

@inline function hairpin_loop_energy(s, i, j, d, P, prelog::Float32)
    found, val = lookup_find(s, i, d, P)
    found && return val
    if d > LOOP_MAX
        e = unsafe_trunc(Int32, @fastmath(Float32(pv(P, HLI + LOOP_MAX)) + prelog * log(Float32(d) / Float32(LOOP_MAX))))
    else
        e = pv(P, HLI + d)
    end
    if d == 3
        if contains_only_base(C_, d, s, i + Int32(1))
            e += pv(P, S_C3)
        end
        e += terminal_U_penalty(s, i, j, P)
    else
        e += t4(P, T_TSTACKH, sb(s, i), sb(s, j), sb(s, i + Int32(1)), sb(s, j - Int32(1)))
        if contains_only_base(C_, d, s, i + Int32(1))
            e += pv(P, S_CSLOPE) * d + pv(P, S_CINTER)
        end
    end
    if sb(s, i) == G_ && sb(s, j) == U_ && i > 1 && sb(s, i - Int32(1)) == G_ && sb(s, i - Int32(2)) == G_
        e += pv(P, S_GGG)
    end
    return e
end

@inline function alternative_bulge_loop_correction(n, s, i, ip)
    count = Int32(1)
    if i != n - Int32(1)
        k = i
        while k >= 0 && sb(s, k) == sb(s, i + Int32(1))
            count += Int32(1)
            k -= Int32(1)
        end
        k = ip
        while k <= n - Int32(1) && sb(s, k) == sb(s, i + Int32(1))
            count += Int32(1)
            k += Int32(1)
        end
    end
    # -1.0f * RT * conversion_factor * log((float)count): double, with the fast float log
    return unsafe_trunc(Int32, -1.0 * RT * 100.0 * Float64(@fastmath log(Float32(count))))
end

@inline function internal_loop_energy(s, n, i, j, ip, jp, d1, d2, P)
    o = Int32(1)
    if d1 == 0 || d2 == 0
        e = pv(P, BLI + d1 + d2)
        if d1 == 1 || d2 == 1
            e += t4(P, T_STACK, sb(s, i), sb(s, j), sb(s, ip), sb(s, jp))
            if d1 == 0
                e += alternative_bulge_loop_correction(n, s, jp, j)
            else
                e += alternative_bulge_loop_correction(n, s, i, ip)
            end
            if (d1 == 1 && sb(s, i + o) == C_ && (sb(s, i) == C_ || sb(s, i + Int32(2)) == C_)) ||
               (d2 == 1 && sb(s, j - o) == C_ && (sb(s, j) == C_ || sb(s, j - Int32(2)) == C_))
                e += pv(P, S_SINGLEC)
            end
        else
            e += terminal_U_penalty(s, i, j, P)
            e += terminal_U_penalty(s, ip, jp, P)
        end
        return e
    end
    if d1 == 1 && d2 == 1
        return pv(P, INT11 + (((((sb(s, i) * Int32(4) + sb(s, i + o)) * Int32(4) + sb(s, i + Int32(2))) * Int32(4) +
                              sb(s, j - Int32(2))) * Int32(4) + sb(s, j - o)) * Int32(4) + sb(s, j)))
    end
    if d1 == 2 && d2 == 2
        return pv(P, INT22 + (((((((sb(s, i) * Int32(4) + sb(s, ip)) * Int32(4) + sb(s, j)) * Int32(4) + sb(s, jp)) * Int32(4) +
                                sb(s, i + o)) * Int32(4) + sb(s, i + Int32(2))) * Int32(4) + sb(s, j - o)) * Int32(4) + sb(s, j - Int32(2))))
    end
    if d1 == 1 && d2 == 2
        return pv(P, INT21 + ((((((sb(s, i) * Int32(4) + sb(s, j)) * Int32(4) + sb(s, i + o)) * Int32(4) + sb(s, j - o)) * Int32(4) +
                               sb(s, jp + o)) * Int32(4) + sb(s, ip)) * Int32(4) + sb(s, jp)))
    end
    if d1 == 2 && d2 == 1
        return pv(P, INT21 + ((((((sb(s, jp) * Int32(4) + sb(s, ip)) * Int32(4) + sb(s, jp + o)) * Int32(4) + sb(s, ip - o)) * Int32(4) +
                               sb(s, i + o)) * Int32(4) + sb(s, j)) * Int32(4) + sb(s, i)))
    end
    if d1 == 1 || d2 == 1
        sp = T_TSTACKI1N
    elseif (d1 == 2 && d2 == 3) || (d1 == 3 && d2 == 2)
        sp = T_TSTACKI23
    else
        sp = T_TSTACKI
    end
    return pv(P, ILI + d1 + d2) + min(pv(P, S_FM1) * abs(d1 - d2), pv(P, S_MAXCORR)) +
           t4(P, sp, sb(s, i), sb(s, j), sb(s, i + o), sb(s, j - o)) +
           t4(P, sp, sb(s, jp), sb(s, ip), sb(s, jp + o), sb(s, ip - o))
end

@inline coaxial_flush(s, i, j, ip, jp, P) =
    terminal_U_penalty(s, i, j, P) + terminal_U_penalty(s, ip, jp, P) + t4(P, T_COAXIAL, sb(s, i), sb(s, j), sb(s, ip), sb(s, jp))

@inline coaxial_mismatch1(s, i, j, ip, jp, P) =
    terminal_U_penalty(s, i, j, P) + terminal_U_penalty(s, ip, jp, P) +
    t4(P, T_TSTACKCOAX, sb(s, j), sb(s, i), sb(s, j + Int32(1)), sb(s, i - Int32(1))) +
    t4(P, T_COAXSTACK, sb(s, j + Int32(1)), sb(s, i - Int32(1)), sb(s, ip), sb(s, jp))

@inline coaxial_mismatch2(s, i, j, ip, jp, P) =
    terminal_U_penalty(s, i, j, P) + terminal_U_penalty(s, ip, jp, P) +
    t4(P, T_TSTACKCOAX, sb(s, jp), sb(s, ip), sb(s, jp + Int32(1)), sb(s, ip - Int32(1))) +
    t4(P, T_COAXSTACK, sb(s, j), sb(s, i), sb(s, j + Int32(1)), sb(s, jp + Int32(1)))

@inline vget(a, k) = @inbounds a[k+Int32(1)]
@inline function vmin!(a, k, b)
    @inbounds if a[k+Int32(1)] > b
        a[k+Int32(1)] = b
    end
end
# w5 is indexed from -1, w3 from 0
@inline w5get(w5, k) = @inbounds w5[k+Int32(2)]
@inline w3get(w3, k) = @inbounds w3[k+Int32(1)]

# free_energy_min_reduce over a 256-item group; the result is valid in tid 0
@inline function min_reduce(sh, x, tid)
    @inbounds sh[tid+1] = x
    nt = Int32(NTHREAD) ÷ Int32(2)
    JACC.sync_workgroup()
    while nt > 0
        if tid < nt
            @inbounds if sh[tid+1] > sh[tid+nt+1]
                sh[tid+1] = sh[tid+nt+1]
            end
        end
        nt ÷= Int32(2)
        JACC.sync_workgroup()
    end
    return tid == 0 ? (@inbounds sh[1]) : x
end

############################ kernels ############################

function calc_V_hairpin_and_V_stack(idx, d::Int32, n::Int32, s, v, P, prelog::Float32)
    i = (idx - 1) % Int32
    j = wrap(i + d + Int32(1), n)
    if (i < j && !can_pair(i, j, n, s)) || (j < i && !is_canonical_pair(sb(s, i), sb(s, j)))
        @inbounds v[ind(i, j, n)+1] = INF
        return nothing
    end
    vij = INF
    if i != n - 1 && j != 0
        if i < j
            vij = hairpin_loop_energy(s, i, j, d, P, prelog)
        end
        if can_pair(i + Int32(1), j - Int32(1), n, s) && !(i < j && d <= LOOP_MIN - Int32(2))
            e = t4(P, T_STACK, sb(s, i), sb(s, j), sb(s, i + Int32(1)), sb(s, j - Int32(1))) +
                vget(v, ind(i + Int32(1), j - Int32(1), n))
            vij = min(vij, e)
        end
    end
    @inbounds v[ind(i, j, n)+1] = vij
    return nothing
end

function calc_V_bulge_internal(idx, d::Int32, n::Int32, s, v, P)
    sh = shared_inline(SharedZeros{Int32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    tx = tid ÷ Int32(16)   # threadIdx.x of the 16x16 block
    ty = tid % Int32(16)   # threadIdx.y
    j = wrap(i + d + Int32(1), n)
    if (j < i && i - j <= LOOP_MIN) || (i < j && d <= LOOP_MIN + Int32(2)) || !can_pair(i, j, n, s)
        return nothing     # uniform over the group
    end
    vij = INF
    dmax = min(LOOP_MAX, d - Int32(2))
    d1max = min(dmax, n - i - Int32(2))
    d1 = tx
    while d1 <= d1max
        ip = i + d1 + Int32(1)
        d2max = min(dmax - d1, j - Int32(1))
        d2 = d1 > 0 ? ty : ty + Int32(1)
        while d2 <= d2max
            jp = j - d2 - Int32(1)
            if can_pair(ip, jp, n, s)
                vij = min(vij, internal_loop_energy(s, n, i, j, ip, jp, d1, d2, P) + vget(v, ind(ip, jp, n)))
            end
            d2 += Int32(16)
        end
        d1 += Int32(16)
    end
    vij = min_reduce(sh, vij, tid)
    tid == 0 && vmin!(v, ind(i, j, n), vij)
    return nothing
end

function calc_V_multibranch(idx, d::Int32, n::Int32, s, v, wm, P)
    i = (idx - 1) % Int32
    j = wrap(i + d + Int32(1), n)
    if (j < i && i - j <= LOOP_MIN) || !can_pair(i, j, n, s)
        return nothing
    end
    o = Int32(1)
    vij = INF
    a, b, c = pv(P, S_A), pv(P, S_B), pv(P, S_C)
    if d > Int32(2) * LOOP_MIN + Int32(3) && i != n - o && j != 0
        vij = min(vij, vget(wm, ind(i + o, j - o, n)) + terminal_U_penalty(s, i, j, P) + a + c)
        if i != n - Int32(2)
            vij = min(vij, vget(wm, ind(i + Int32(2), j - o, n)) + dangle_3p_energy(s, i, j, i + o, P) + a + b + c)
        end
        if j != 1
            vij = min(vij, vget(wm, ind(i + o, j - Int32(2), n)) + dangle_5p_energy(s, i, j, j - o, P) + a + b + c)
        end
        if i != n - Int32(2) && j != 1
            vij = min(vij, vget(wm, ind(i + Int32(2), j - Int32(2), n)) +
                           terminal_stack_multibranch(s, i, j, i + o, j - o, P) + a + Int32(2) * b + c)
        end
    end
    vmin!(v, ind(i, j, n), vij)
    return nothing
end

function calc_V_exterior(idx, d::Int32, n::Int32, s, v, w5, w3, P)
    i = (idx - 1) % Int32
    j = wrap(i + d + Int32(1), n)
    i < j && return nothing
    o = Int32(1)
    vij = INF
    if is_canonical_pair(sb(s, i), sb(s, j)) && not_isolated(i, j, n, s)
        vij = min(vij, w3get(w3, i + o) + w5get(w5, j - o) + terminal_U_penalty(s, i, j, P))
        if i != n - o
            vij = min(vij, w3get(w3, i + Int32(2)) + w5get(w5, j - o) + dangle_3p_energy(s, i, j, i + o, P))
        end
        if j != 0
            vij = min(vij, w3get(w3, i + o) + w5get(w5, j - Int32(2)) + dangle_5p_energy(s, i, j, j - o, P))
        end
        if i != n - o && j != 0
            vij = min(vij, w3get(w3, i + Int32(2)) + w5get(w5, j - Int32(2)) + terminal_stack(s, i, j, i + o, j - o, P))
        end
    end
    vmin!(v, ind(i, j, n), vij)
    return nothing
end

function calc_coaxial(idx, d::Int32, n::Int32, s, v, w, w5, w3, P)
    sh = shared_inline(SharedZeros{Int32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if (j < i && i - j <= LOOP_MIN) || !can_pair(i, j, n, s)
        return nothing
    end
    kinc = Int32(NTHREAD)
    vij = INF
    if j < i
        k = tid
        while k < j - LOOP_MIN
            ok, v1 = array_val(v, k, j - o, n, s)
            if ok
                vij = min(vij, w3get(w3, i + o) + w5get(w5, k - o) + coaxial_flush(s, k, j - o, j, i, P) + v1)
            end
            if j - Int32(2) >= 0
                if i < n - o
                    ok, v1 = array_val(v, k, j - Int32(2), n, s)
                    if ok
                        vij = min(vij, w3get(w3, i + Int32(2)) + w5get(w5, k - o) + coaxial_mismatch2(s, k, j - Int32(2), j, i, P) + v1)
                    end
                end
                ok, v1 = array_val(v, k + o, j - Int32(2), n, s)
                if ok
                    vij = min(vij, w3get(w3, i + o) + w5get(w5, k - o) + coaxial_mismatch1(s, k + o, j - Int32(2), j, i, P) + v1)
                end
            end
            k += kinc
        end
        k = i + LOOP_MIN + o + tid
        while k < n
            ok, v1 = array_val(v, i + o, k, n, s)
            if ok
                vij = min(vij, w3get(w3, k + o) + w5get(w5, j - o) + coaxial_flush(s, j, i, i + o, k, P) + v1)
            end
            if j > 0
                ok, v1 = array_val(v, i + Int32(2), k, n, s)
                if ok
                    vij = min(vij, w3get(w3, k + o) + w5get(w5, j - Int32(2)) + coaxial_mismatch1(s, j, i, i + Int32(2), k, P) + v1)
                end
            end
            ok, v1 = array_val(v, i + Int32(2), k - o, n, s)
            if ok
                vij = min(vij, w3get(w3, k + o) + w5get(w5, j - o) + coaxial_mismatch2(s, j, i, i + Int32(2), k - o, P) + v1)
            end
            k += kinc
        end
    end
    if d > Int32(2) * LOOP_MIN + Int32(3) && i != n - o && j != 0
        a2c = pv(P, S_A2C)
        a2b2c = pv(P, S_A2B2C)
        ktmp = i + Int32(2) + tid
        while ktmp < jtmp - Int32(2)
            k = wrap(ktmp, n)
            if k != n - o
                ok, v1 = array_val(v, i + o, k, n, s)
                if ok
                    vij = min(vij, coaxial_flush(s, j, i, i + o, k, P) + v1 + a2c + vget(w, ind(k + o, j - o, n)))
                end
                if ktmp + Int32(2) < jtmp - o && i + o != n - o && k + o != n - o
                    ok, v1 = array_val(v, i + Int32(2), k, n, s)
                    if ok
                        tmp = v1 + a2b2c
                        vij = min(vij, coaxial_mismatch2(s, j, i, i + Int32(2), k, P) + tmp + vget(w, ind(k + Int32(2), j - o, n)))
                        if j != 1
                            vij = min(vij, coaxial_mismatch1(s, j, i, i + Int32(2), k, P) + tmp + vget(w, ind(k + o, j - Int32(2), n)))
                        end
                    end
                end
            end
            ktmp += kinc
        end
        ktmp = i + Int32(3) + tid
        while ktmp < jtmp - o
            k = wrap(ktmp, n)
            if k != 0
                ok, v1 = array_val(v, k, j - o, n, s)
                if ok
                    vij = min(vij, coaxial_flush(s, k, j - o, j, i, P) + v1 + a2c + vget(w, ind(i + o, k - o, n)))
                end
                if j != 1 && ktmp > i + Int32(3)
                    ok, v1 = array_val(v, k, j - Int32(2), n, s)
                    if ok
                        tmp = v1 + a2b2c
                        if k != 1
                            vij = min(vij, coaxial_mismatch1(s, k, j - Int32(2), j, i, P) + tmp + vget(w, ind(i + o, k - Int32(2), n)))
                        end
                        if i != n - Int32(2)
                            vij = min(vij, coaxial_mismatch2(s, k, j - Int32(2), j, i, P) + tmp + vget(w, ind(i + Int32(2), k - o, n)))
                        end
                    end
                end
            end
            ktmp += kinc
        end
    end
    vij = min_reduce(sh, vij, tid)
    tid == 0 && vmin!(v, ind(i, j, n), vij)
    return nothing
end

function calc_W(idx, d::Int32, n::Int32, s, v, w, P)
    i = (idx - 1) % Int32
    o = Int32(1)
    j = wrap(i + d + o, n)
    b, c = pv(P, S_B), pv(P, S_C)
    wij = INF
    if d > 0
        if i != n - o
            wij = min(wij, vget(w, ind(i + o, j, n)) + b)
        end
        if j != 0
            wij = min(wij, vget(w, ind(i, j - o, n)) + b)
        end
    end
    if i < j && d > LOOP_MIN - o
        ok, vt = array_val(v, i, j, n, s)
        wij = min(wij, (ok ? vt : INF) + terminal_U_penalty(s, i, j, P) + c)
        if j != 0
            ok, vt = array_val(v, i, j - o, n, s)
            wij = min(wij, (ok ? vt : INF) + dangle_3p_energy(s, j - o, i, j, P) + b + c)
        end
        if i != n - o
            ok, vt = array_val(v, i + o, j, n, s)
            wij = min(wij, (ok ? vt : INF) + dangle_5p_energy(s, j, i + o, i, P) + b + c)
        end
        if i != n - o && j != 0
            ok, vt = array_val(v, i + o, j - o, n, s)
            wij = min(wij, (ok ? vt : INF) + terminal_stack_multibranch(s, j - o, i + o, j, i, P) + Int32(2) * b + c)
        end
    end
    if j < i
        wij = min(wij, vget(v, ind(i, j, n)) + terminal_U_penalty(s, i, j, P) + c)
        if j != 0
            wij = min(wij, vget(v, ind(i, j - o, n)) + dangle_3p_energy(s, j - o, i, j, P) + b + c)
        end
        if i != n - o
            wij = min(wij, vget(v, ind(i + o, j, n)) + dangle_5p_energy(s, j, i + o, i, P) + b + c)
        end
        if i != n - o && j != 0
            wij = min(wij, vget(v, ind(i + o, j - o, n)) + terminal_stack_multibranch(s, j - o, i + o, j, i, P) + Int32(2) * b + c)
        end
    end
    @inbounds w[ind(i, j, n)+1] = wij
    return nothing
end

function calc_WM(idx, d::Int32, n::Int32, s, w, wm, P)
    sh = shared_inline(SharedZeros{Int32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if i < j && j - i - o <= Int32(2) * LOOP_MIN + Int32(2)
        tid == 0 && (@inbounds wm[ind(i, j, n)+1] = INF)
        return nothing
    end
    tmp = INF
    ktmp = i + tid
    while ktmp < jtmp
        if ktmp != n - o
            k = wrap(ktmp, n)
            tmp = min(tmp, vget(w, ind(i, k, n)) + vget(w, ind(k + o, j, n)))
        end
        ktmp += Int32(NTHREAD)
    end
    b = pv(P, S_B)
    if d > 0
        if i != n - o
            tmp = min(tmp, vget(wm, ind(i + o, j, n)) + b)
        end
        if j != 0
            tmp = min(tmp, vget(wm, ind(i, j - o, n)) + b)
        end
    end
    tmp = min_reduce(sh, tmp, tid)
    if tid == 0
        @inbounds wm[ind(i, j, n)+1] = tmp
        vmin!(w, ind(i, j, n), tmp)
    end
    return nothing
end

function calc_wl_coax(idx, d::Int32, n::Int32, s, v, w, wm, P, wca)
    sh = shared_inline(SharedZeros{Int32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if (j < i && i - j <= LOOP_MIN) || (i < j && d <= Int32(2) * LOOP_MIN + o)
        return nothing
    end
    tmp1 = INF
    tmp2 = INF
    ktmp = i + LOOP_MIN + o + tid
    while ktmp < jtmp - LOOP_MIN - o
        k = wrap(ktmp, n)
        if k != n - o
            ok1, v1 = array_val(v, i, k, n, s)
            if ok1
                ok2, v2 = array_val(v, k + o, j, n, s)
                if ok2
                    tmp1 = min(tmp1, v1 + v2 + coaxial_flush(s, i, k, k + o, j, P))
                end
            end
            if !(j == 0 || k + o == n - o)
                if i != n - o
                    ok1, v1 = array_val(v, i + o, k, n, s)
                    if ok1
                        ok2, v2 = array_val(v, k + Int32(2), j, n, s)
                        if ok2
                            tmp2 = min(tmp2, v1 + v2 + coaxial_mismatch1(s, i + o, k, k + Int32(2), j, P))
                        end
                    end
                end
                ok1, v1 = array_val(v, i, k, n, s)
                if ok1
                    ok2, v2 = array_val(v, k + Int32(2), j - o, n, s)
                    if ok2
                        tmp2 = min(tmp2, v1 + v2 + coaxial_mismatch2(s, i, k, k + Int32(2), j - o, P))
                    end
                end
            end
        end
        ktmp += Int32(NTHREAD)
    end
    tmp1 = min_reduce(sh, tmp1, tid)
    tmp2 = min_reduce(sh, tmp2, tid)
    if tid == 0
        b, c = pv(P, S_B), pv(P, S_C)
        k = ind(i, j, n)
        @inbounds wca[k+1] = min(tmp1, tmp2)
        vmin!(wm, k, tmp1 + Int32(2) * c)
        vmin!(wm, k, tmp2 + Int32(2) * b + Int32(2) * c)
        vmin!(w, k, vget(wm, k))
    end
    return nothing
end

function calc_w5_and_w3(idx, d::Int32, n::Int32, s, v, w5, w3, P, wca)
    sh = shared_inline(SharedZeros{Int32,NTHREAD}())
    tid = (idx - 1) % Int32
    o = Int32(1)
    w5tmp = Int32(0)
    w3tmp = Int32(0)
    i = tid
    while i + LOOP_MIN <= d
        ok, vt = array_val(v, i, d + o, n, s)
        if ok
            w5tmp = min(w5tmp, w5get(w5, i - o) + vt + terminal_U_penalty(s, d + o, i, P))
        end
        if d - i > LOOP_MIN
            ok, vt = array_val(v, i, d, n, s)
            if ok
                w5tmp = min(w5tmp, w5get(w5, i - o) + vt + dangle_3p_energy(s, d, i, d + o, P))
            end
            ok, vt = array_val(v, i + o, d + o, n, s)
            if ok
                w5tmp = min(w5tmp, w5get(w5, i - o) + vt + dangle_5p_energy(s, d + o, i + o, i, P))
            end
            w5tmp = min(w5tmp, w5get(w5, i - o) + vget(wca, ind(i, d + o, n)))
        end
        if d - i > LOOP_MIN + o
            ok, vt = array_val(v, i + o, d, n, s)
            if ok
                w5tmp = min(w5tmp, w5get(w5, i - o) + vt + terminal_stack(s, d, i + o, d + o, i, P))
            end
        end
        a, b = n - d - Int32(2), n - i - o
        ok, vt = array_val(v, a, b, n, s)
        if ok
            w3tmp = min(w3tmp, w3get(w3, n - i) + vt + terminal_U_penalty(s, b, a, P))
        end
        ok, vt = array_val(v, a, n - i - Int32(2), n, s)
        if ok
            w3tmp = min(w3tmp, w3get(w3, n - i) + vt + dangle_3p_energy(s, n - i - Int32(2), a, b, P))
        end
        if n - d - o != 0
            ok, vt = array_val(v, n - d - o, b, n, s)
            if ok
                w3tmp = min(w3tmp, w3get(w3, n - i) + vt + dangle_5p_energy(s, b, n - d - o, a, P))
            end
        end
        if n - i - Int32(2) != n - o && n - d - o != 0
            ok, vt = array_val(v, n - d - o, n - i - Int32(2), n, s)
            if ok
                w3tmp = min(w3tmp, w3get(w3, n - i) + vt + terminal_stack(s, n - i - Int32(2), n - d - o, b, a, P))
            end
        end
        w3tmp = min(w3tmp, w3get(w3, n - i) + vget(wca, ind(a, b, n)))
        i += Int32(NTHREAD)
    end
    w5tmp = min_reduce(sh, w5tmp, tid)
    w3tmp = min_reduce(sh, w3tmp, tid)
    if tid == 0
        @inbounds begin
            w5[d+o+Int32(2)] = w5[d+Int32(2)]
            w3[n-d-Int32(2)+o] = w3[n-d-o+o]
            if w5[d+o+Int32(2)] > w5tmp
                w5[d+o+Int32(2)] = w5tmp
            end
            if w3[n-d-Int32(2)+o] > w3tmp
                w3[n-d-Int32(2)+o] = w3tmp
            end
        end
    end
    return nothing
end

# init_w5_and_w3<<<n,1>>>(n+1, w5-1, w3): entries w5[-1..n-2], w3[0..n-1]
function init_w5_and_w3(idx, w5, w3)
    @inbounds w5[idx] = Int32(0)
    @inbounds w3[idx] = Int32(0)
    return nothing
end

############################ fill driver (frna_new) ############################

function launch_n(f, n, args...)
    JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0)
end
function launch_g(f, groups, args...)
    JACC.parallel_for(range = groups * NTHREAD, f = f, args = args, sync = false, threads = NTHREAD,
                      shmem_size = NTHREAD * 4)
end

function fill_mfe!(dv, dw, dwm, dw5, dw3, dwca, ds, dP, n, prelog)
    N = Int32(n)
    launch_n(init_w5_and_w3, n, dw5, dw3)
    for d in Int32(0):N-Int32(2)
        launch_n(calc_V_hairpin_and_V_stack, n, d, N, ds, dv, dP, prelog)
        launch_g(calc_V_bulge_internal, n, d, N, ds, dv, dP)
        launch_n(calc_V_exterior, n, d, N, ds, dv, dw5, dw3, dP)
        launch_n(calc_V_multibranch, n, d, N, ds, dv, dwm, dP)
        launch_g(calc_coaxial, n, d, N, ds, dv, dw, dw5, dw3, dP)
        launch_n(calc_W, n, d, N, ds, dv, dw, dP)
        launch_g(calc_WM, n, d, N, ds, dw, dwm, dP)
        launch_g(calc_wl_coax, n, d, N, ds, dv, dw, dwm, dP, dwca)
        launch_g(calc_w5_and_w3, 1, d, N, ds, dv, dw5, dw3, dP, dwca)
    end
end

# returns (v, w, wm, w5 (index k+2 for w5[k]), w3) on the host; times the fill
function frna_new(seq::Vector{Int32}, P::Vector{Int32}, prelog::Float32, timed::Bool)
    n = length(seq)
    v = fill(INF, n * n)
    w = fill(INF, n * n)
    wm = fill(INF, n * n)
    dv = JACC.array(v)
    dw = JACC.array(w)
    dwm = JACC.array(wm)
    # wca is never copied to the device in CUDA (cudaMalloc contents); INF here
    dwca = JACC.array(fill(INF, n * n))
    # w5[n-1] and w3[n] are left unset by init_w5_and_w3 in CUDA; zero here
    dw5 = JACC.zeros(Int32, n + 1)
    dw3 = JACC.zeros(Int32, n + 1)
    dP = JACC.array(P)
    ds = JACC.array(seq)
    t = elapsed_ns() do
        fill_mfe!(dv, dw, dwm, dw5, dw3, dwca, ds, dP, n, prelog)
    end
    timed && @printf("Total kernel execution time %f (s)\n", Float32(t) * 1.0f-9)
    copyto!(v, dv)
    copyto!(w, dw)
    copyto!(wm, dwm)
    w5 = Array(dw5)
    w3 = Array(dw3)
    return v, w, wm, w5, w3
end

############################ output (frna_write) ############################

function put_int!(buf::Vector{UInt8}, pos::Int, x::Integer)
    if x < 0
        buf[pos+=1] = UInt8('-')
        x = -x
    end
    x = Int(x)
    start = pos + 1
    while true
        buf[pos+=1] = UInt8('0') + UInt8(x % 10)
        x ÷= 10
        x == 0 && break
    end
    reverse!(view(buf, start:pos))
    return pos
end

function frna_write(fn, seqchars, v, w, wm, w5, w3)
    n = length(seqchars)
    f = try
        open(fn, "w")
    catch
        @printf("failed to open output file %s", fn)
        return
    end
    @printf(f, "n: %d\n", n)
    print(f, "seq: ", seqchars, "\n")
    print(f, "i\tj\tV:\tW:\tWM:\tV':\tW':\tWM':\n")
    buf = Vector{UInt8}(undef, 1 << 20)
    pos = 0
    for j in 0:n-1
        for i in 0:j-1
            if pos > length(buf) - 200
                write(f, view(buf, 1:pos))
                pos = 0
            end
            for x in (i + 1, j + 1, v[i*n+j+1], w[i*n+j+1], wm[i*n+j+1], v[j*n+i+1], w[j*n+i+1])
                pos = put_int!(buf, pos, x)
                buf[pos+=1] = UInt8('\t')
            end
            pos = put_int!(buf, pos, wm[j*n+i+1])
            buf[pos+=1] = UInt8('\n')
        end
    end
    write(f, view(buf, 1:pos))
    print(f, "\n\n\ni\tw5[i]\tw3[i]\n")
    print(f, "0\t0\t0\n")
    for i in 0:n-1
        @printf(f, "%d\t%d\t%d\n", i + 1, w5[i+2], w3[i+1])
    end
    close(f)
end

############################ parameters (fparam.c) ############################

const WS = (' ', '\f', '\n', '\r', '\t', '\v')

function fbase_from_char(c::Char)
    c == 'A' && return A_
    c == 'C' && return C_
    c == 'G' && return G_
    (c == 'U' || c == 'T') && return U_
    die("fbase_from_char: unknown base: \"$c\"")
end
fbase_as_char(b) = ('A', 'C', 'G', 'U')[b+1]

# strtof on a token: longest numeric prefix, 0 if none
function strtof(tok::AbstractString)
    x = tryparse(Float32, tok)
    x !== nothing && return x
    m = match(r"^\s*[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?)", tok)
    return m === nothing ? 0.0f0 : parse(Float32, m.match)
end
value_from_string(s) = s == "." ? NOT_A_NUMBER : Int32(floor(Float64(strtof(s) * 100.0f0 + 0.5f0)))

tokens(l) = split(l, WS; keepempty = false)

mutable struct LineFile
    lines::Vector{String}  # with their newline, as fgets returns them
    pos::Int
end
function fparfile(path, name, dna)
    fn = joinpath(path, dna ? "dna$(name).dat" : "$(name).dat")
    isfile(fn) || die("safe_fopen: could not open file '$fn'")
    LineFile(collect(eachline(fn; keep = true)), 0)
end
fgets(f::LineFile) = f.pos < length(f.lines) ? f.lines[f.pos+=1] : nothing

function look_for_line_containing(f, s)
    while (l = fgets(f)) !== nothing
        occursin(s, l) && return
    end
    die("look_for_line_starting_with: couldn't find $s")
end
function expect_line_containing(f, s)
    l = fgets(f)
    (l !== nothing && occursin(s, l)) || die("expect_line_containing: did not find $s")
end
function read_next_line(f)
    l = fgets(f)
    l === nothing && die("read_next_line: error reading file")
    return l
end
next_value(f) = (look_for_arrow(f); value_from_string(tokens(read_next_line(f))[1]))
look_for_arrow(f) = look_for_line_containing(f, "-->")
look_for_dashes(f) = look_for_line_containing(f, "--------")
read_next_values(f, n) = (t = tokens(read_next_line(f)); [value_from_string(t[k]) for k in 1:n])
is_only_whitespace(l) = all(isspace, l)

# sscanf with only ' ' (skip whitespace), %c and literal characters; returns the %c captures
function scanc(buf::AbstractString, fmt::AbstractString)
    out = Char[]
    b = collect(buf)
    p = 1
    fs = collect(fmt)
    q = 1
    while q <= length(fs)
        if isspace(fs[q])
            while p <= length(b) && isspace(b[p]); p += 1; end
            q += 1
        elseif fs[q] == '%' && q < length(fs) && fs[q+1] == 'c'
            p <= length(b) || break
            push!(out, b[p]); p += 1; q += 2
        else
            (p <= length(b) && b[p] == fs[q]) || break
            p += 1; q += 1
        end
    end
    return out
end

# P index helpers (0-based tables, row-major like the C arrays)
tix(base, idx...) = base + foldl((a, x) -> a * 4 + x, idx; init = 0) + 1

function read_stack!(P, path, name, base, dna)
    for k in 0:255; P[base+k+1] = NOT_A_NUMBER; end
    coaxial = name == "coaxial"
    f = fparfile(path, name, dna)
    look_for_line_containing(f, "STACKING ENERGIES")
    i = 0; k = 0
    while (l = fgets(f)) !== nothing
        occursin('.', l) || continue
        j = 0; m = 0
        for b in tokens(l)
            if coaxial
                P[tix(base, j, i, k, m)] = value_from_string(b)
            else
                P[tix(base, i, j, k, m)] = value_from_string(b)
            end
            m += 1
            if m == 4
                j += 1; m = 0
            end
        end
        k += 1
        if k == 4
            i += 1; k = 0
        end
    end
end

function read_loop!(P, path, dna)
    f = fparfile(path, "loop", dna)
    look_for_dashes(f)
    for i in 0:LOOP_MAX
        P[ILI+i+1] = P[BLI+i+1] = P[HLI+i+1] = NOT_A_NUMBER
    end
    while (l = fgets(f)) !== nothing
        t = tokens(l)
        length(t) >= 4 || die("read_loop: could not find 4 fields")
        i = something(tryparse(Int, match(r"^[+-]?\d*", t[1]).match), 0)
        (i <= 0 || i > LOOP_MAX) && die("read_loop: index out of range")
        P[ILI+i+1] = value_from_string(t[2])
        P[BLI+i+1] = value_from_string(t[3])
        P[HLI+i+1] = value_from_string(t[4])
    end
end

function read_miscloop!(P, path, dna)
    f = fparfile(path, "miscloop", dna)
    sc(k) = SC + k + 1
    P[S_EXTRAP+1] = next_value(f)
    P[S_MAXCORR+1] = next_value(f)
    P[S_FM1+1] = next_value(f)
    look_for_arrow(f)
    a, b, c = read_next_values(f, 3)
    P[S_A+1], P[S_B+1], P[S_C+1] = a, b, c
    P[S_A2C+1] = a + 2c
    P[S_A2B2C+1] = a + 2b + 2c
    look_for_arrow(f); look_for_arrow(f); look_for_arrow(f)
    P[S_TAU+1] = next_value(f)
    P[S_GGG+1] = next_value(f)
    P[S_CSLOPE+1] = next_value(f)
    P[S_CINTER+1] = next_value(f)
    P[S_C3+1] = next_value(f)
    look_for_arrow(f)
    P[S_SINGLEC+1] = next_value(f)
end

function read_small_loop!(P, path, dna, name, base, nb, cntidx)
    f = fparfile(path, name, dna)
    look_for_dashes(f)
    n = 0
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        t = tokens(l)
        e = base + n * (nb + 1)
        for q in 1:nb
            P[e+q] = fbase_from_char(t[1][q])
        end
        P[e+nb+1] = value_from_string(t[2])
        n += 1
        n > LOOKUP_TABLE_MAX && die("read_$(name): more than $LOOKUP_TABLE_MAX entries, need to increase LOOKUP_TABLE_MAX")
    end
    P[cntidx+1] = n
end

function read_four_bases(buf)
    fmt = occursin('X', buf) ? " %cX %cX %cX %cX" : " %c %c %c %c"
    a = scanc(buf, fmt)
    length(a) == 4 || die("read_four_bases: error")
    return [fbase_from_char(c) for c in a]
end

function read_dangle!(P, path, dna)
    for k in 0:63; P[D3P+k+1] = NOT_A_NUMBER; P[D5P+k+1] = NOT_A_NUMBER; end
    f = fparfile(path, "dangle", dna)
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        look_for_line_containing(f, "5' --> 3'")
        buf = read_next_line(f)
        base = occursin('X', buf) ? D3P : D5P
        a = read_four_bases(buf)
        b = read_four_bases(read_next_line(f))
        expect_line_containing(f, "3' <-- 5'")
        val = read_next_values(f, 16)
        for i in 0:3, j in 0:3
            P[tix(base, a[i+1], b[i+1], j)] = val[4i+j+1]
        end
    end
end

function read_twelve_bases(buf)
    a = scanc(buf, " %c %c %c %c %c %c %c %c %c %c %c %c")
    length(a) == 12 || die("read_twelve_bases: error")
    return [fbase_from_char(c) for c in a]
end

function read_int11!(P, path, dna)
    for k in 0:4095; P[INT11+k+1] = NOT_A_NUMBER; end
    f = fparfile(path, "int11", dna)
    look_for_line_containing(f, "5' --> 3'")
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        look_for_line_containing(f, "5' --> 3'")
        expect_line_containing(f, "X")
        b1 = read_twelve_bases(read_next_line(f))
        b2 = read_twelve_bases(read_next_line(f))
        expect_line_containing(f, "Y")
        expect_line_containing(f, "3' <-- 5'")
        for i in 0:3
            val = read_next_values(f, 24)
            for j in 0:5, k in 0:3
                P[tix(INT11, b1[2j+1], i, b1[2j+2], b2[2j+2], k, b2[2j+1])] = val[4j+k+1]
            end
        end
    end
end

function read_int22!(P, path, dna)
    for k in 0:65535; P[INT22+k+1] = NOT_A_NUMBER; end
    f = fparfile(path, "int22", dna)
    look_for_line_containing(f, "5' ------> 3'")
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        look_for_line_containing(f, "5' ------> 3'")
        l1 = fgets(f)
        c1 = l1 === nothing ? Char[] : scanc(l1, " %c \\/ \\_/ %c")
        length(c1) == 2 || die("read_int22: couldn't read first line")
        l2 = fgets(f)
        c2 = l2 === nothing ? Char[] : scanc(l2, " %c /\\  |  %c")
        length(c2) == 2 || die("read_int22: couldn't read second line")
        expect_line_containing(f, "3' <------ 5'")
        b = [fbase_from_char(c) for c in (c1[1], c1[2], c2[1], c2[2])]
        for i in 0:3, j in 0:3
            val = read_next_values(f, 16)
            for k in 0:3, m in 0:3
                P[tix(INT22, b[1], b[2], b[3], b[4], i, k, j, m)] = val[4k+m+1]
            end
        end
    end
end

function read_six_bases(buf)
    a = scanc(buf, " Y%c Y%c Y%c Y%c Y%c Y%c")
    length(a) == 6 || die("read_six_bases: error")
    return [fbase_from_char(c) for c in a]
end

function read_int21!(P, path, dna)
    for k in 0:16383; P[INT21+k+1] = NOT_A_NUMBER; end
    f = fparfile(path, "int21", dna)
    look_for_line_containing(f, "5' --> 3'")
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        look_for_line_containing(f, "5' --> 3'")
        expect_line_containing(f, "X")
        b1 = read_twelve_bases(read_next_line(f))
        b2 = read_twelve_bases(read_next_line(f))
        b3 = read_six_bases(read_next_line(f))
        expect_line_containing(f, "3' <-- 5'")
        for i in 0:3
            val = read_next_values(f, 24)
            for j in 0:5, k in 0:3
                P[tix(INT21, b1[2j+1], b2[2j+1], i, k, b3[j+1], b1[2j+2], b2[2j+2])] = val[4j+k+1]
            end
        end
    end
end

function fparam_read_from_text(path, dna)
    isdir(path) || die("fparam_read_from_text: cannot change directories to $path")
    P = zeros(Int32, PSIZE)
    for (name, base) in (("coaxial", T_COAXIAL), ("coaxstack", T_COAXSTACK), ("stack", T_STACK), ("tstack", T_TSTACK),
                         ("tstackcoax", T_TSTACKCOAX), ("tstackh", T_TSTACKH), ("tstacki", T_TSTACKI),
                         ("tstacki1n", T_TSTACKI1N), ("tstacki23", T_TSTACKI23), ("tstackm", T_TSTACKM))
        read_stack!(P, path, name, base, dna)
    end
    read_loop!(P, path, dna)
    read_miscloop!(P, path, dna)
    read_small_loop!(P, path, dna, "triloop", TRI, 5, S_NTRI)
    read_small_loop!(P, path, dna, "tloop", TL, 6, S_NTL)
    read_small_loop!(P, path, dna, "hexaloop", HEXA, 8, S_NHEXA)
    read_dangle!(P, path, dna)
    read_int11!(P, path, dna)
    read_int22!(P, path, dna)
    read_int21!(P, path, dna)
    return P, 10.79f0   # prelog
end

############################ sequence input (fbase.c) ############################

function fsequence_from_file(fn)
    isfile(fn) || die("safe_fopen: could not open file '$fn'")
    data = read(fn)
    p = 1
    getc() = p <= length(data) ? Char(data[(p+=1)-1]) : nothing
    function read_line()
        while (c = getc()) !== nothing && c != '\n'; end
    end
    extra = false
    c = getc()
    while c == ';' || c == '>'
        extra = c == ';'
        read_line()
        c = getc()
    end
    c !== nothing && (p -= 1)  # ungetc
    extra && read_line()
    out = Char[]
    while (c = getc()) !== nothing && c != '1'
        isspace(c) || push!(out, c)
    end
    return String(out)
end

contains_only_valid_bases(s) = all(c -> c in ('A', 'C', 'G', 'U', 'T'), s)
fsequence(arg) = contains_only_valid_bases(arg) ? String(arg) : fsequence_from_file(arg)

const USAGE = """Usage: %s [options] <sequence, or file containing one> <output file>

options:
-h:        show this message
-d:        use DNA parameters
the output file is a fold save file
to perform traceback for structures, run the refold program on this file"""

function main(args)
    cmd = "main.jl"
    usage() = die(replace(USAGE, "%s" => cmd))
    use_dna = false
    pos = String[]
    k = 1
    # getopt "h:d:v": -h and -d take an argument; options stop at the first non-option
    while k <= length(args)
        a = args[k]
        if startswith(a, "-") && length(a) >= 2
            o = a[2]
            if o == 'h' || o == 'd'
                length(a) == 2 && (k += 1; k > length(args) && usage())
                o == 'h' && usage()
                use_dna = true
            else
                usage()
            end
            k += 1
        else
            break
        end
    end
    pos = args[k:end]
    length(pos) == 2 || usage()
    seqstr = fsequence(pos[1])
    outfile = pos[2]
    path = get(ENV, "DATAPATH", nothing)
    path === nothing && die("$cmd: need to set environment variable \$DATAPATH")
    P, prelog = fparam_read_from_text(path, use_dna)
    seq = Int32[fbase_from_char(c) for c in seqstr]

    frna_new(seq[1:min(length(seq), 64)], P, prelog, false)  # JIT warm-up on a short prefix
    v, w, wm, w5, w3 = frna_new(seq, P, prelog, true)
    frna_write(outfile, String([fbase_as_char(b) for b in seq]), v, w, wm, w5, w3)
end

main(ARGS)
