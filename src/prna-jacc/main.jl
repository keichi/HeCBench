# Ported from prna-cuda (built with -DFLOAT -use_fast_math): partition function
# of RNA secondary structure (RNAstructure recursions), one launch per kernel
# and diagonal d, then ProbKnot on the host.
# Usage: DATAPATH=/abs/path/to/prna-cuda/data_tables main.jl [options] <sequence or file>
# The kernels with 128-thread blocks and a shared-memory free-energy sum
# (calc_internal, calc_coaxial, calc_xl, calc_z, calc_w5_and_w3) keep CUDA's
# groups and tree reduction (JACC.shared); the <<<n,1>>> kernels are one work
# item per i. The parameters live in one Float32 device array laid out exactly
# like CUDA's struct param (int fields stored as their bits).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const X_, A_, C_, G_, U_ = Int32(0), Int32(1), Int32(2), Int32(3), Int32(4)
const NBASE = 5
const LOOP_MIN = Int32(3)
const LOOP_MAX = Int32(30)
const LOOKUP_TABLE_MAX = 120
const T37 = 310.15
const RT = 1.987213e-3 * 310.15
const INF = Inf32               # -LOG(0)
const NOT_A_NUMBER = NaN32      # LOG(-1)
const LN2 = Float32(log(2.0))   # LOG(2)
const NTHREAD = 128

# struct param layout (0-based word offsets); every field is 4 bytes, no padding
const O_DNA, O_ENTH, O_TEMP = 0, 1, 2
const TAB4 = NBASE^4
const T_COAXIAL, T_COAXSTACK, T_STACK, T_TSTACK, T_TSTACKCOAX, T_TSTACKH, T_TSTACKI, T_TSTACKI1N, T_TSTACKI23, T_TSTACKM =
    ntuple(k -> Int32(3 + (k - 1) * TAB4), 10)
const ILI = Int32(3 + 10 * TAB4)
const BLI = ILI + Int32(31)
const HLI = BLI + Int32(31)
const SC = HLI + Int32(31)
const S_EXTRAP, S_MAXCORR, S_FM1, S_A, S_MLO, S_B, S_MLPN, S_C, S_MLHP, S_A2C, S_A2B2C, S_TAU, S_GGG, S_CSLOPE, S_CINTER, S_C3,
      S_SINGLEC = ntuple(k -> SC + Int32(k - 1), 17)
const NTRI = SC + Int32(17)
const TRI = NTRI + Int32(1)                       # 120 x (5 bases, val)
const NTL = TRI + Int32(LOOKUP_TABLE_MAX * 6)
const TL = NTL + Int32(1)                         # 120 x (6 bases, val)
const NHEXA = TL + Int32(LOOKUP_TABLE_MAX * 7)
const HEXA = NHEXA + Int32(1)                     # 120 x (8 bases, val)
const D3P = HEXA + Int32(LOOKUP_TABLE_MAX * 9)
const D5P = D3P + Int32(NBASE^3)
const INT11 = D5P + Int32(NBASE^3)
const INT22 = INT11 + Int32(NBASE^6)
const INT21 = INT22 + Int32(NBASE^8)
const PSIZE = Int(INT21) + NBASE^7

function die(msg)
    println(stderr, msg)
    exit(1)
end

############################ device helpers (0-based indices) ############################

@inline sb(s, i) = @inbounds s[i+Int32(1)]
@inline pv(P, k) = @inbounds P[k+Int32(1)]
@inline pint(P, k) = reinterpret(Int32, pv(P, k))
@inline tix(idx...) = foldl((a, x) -> a * Int32(NBASE) + x, idx; init = Int32(0))
@inline t3(P, base, a, b, c) = pv(P, base + tix(a, b, c))
@inline t4(P, base, a, b, c, d) = pv(P, base + tix(a, b, c, d))
@inline ind(i, j, n) = i * n + j
@inline upper_triangle_index(i, j) = (j * (j - Int32(1))) ÷ Int32(2) + i

@inline is_cp(i, j) = (i == A_ && j == U_) || (i == C_ && j == G_) || (i == G_ && j == U_)
@inline is_canonical_pair(i, j) = is_cp(i, j) || is_cp(j, i)

@inline function can_pair(i, j, n, bcp)
    if i >= 0 && j <= n - Int32(1) && i != j && j >= 0 && i <= n - Int32(1)
        return @inbounds (i < j ? bcp[upper_triangle_index(i, j)+1] : bcp[upper_triangle_index(j, i)+1]) != 0
    end
    return false
end

@inline wrap(i, n) = i >= n ? i - n : i
@inline is_exterior(i, j) = j < i
@inline is_interior(i, j) = i < j

# array_val: (pairable?, a[ind(i,j,n)])
@inline function array_val(a, i, j, n, bcp)
    can_pair(i, j, n, bcp) || return (false, 0.0f0)
    return (true, @inbounds a[ind(i, j, n)+Int32(1)])
end

@inline terminal_U_penalty(s, i, j, P) = (sb(s, i) == U_ || sb(s, j) == U_) ? pv(P, S_TAU) : 0.0f0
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
        base, cnt, w = TRI, pint(P, NTRI), Int32(6)
    elseif d == 4
        base, cnt, w = TL, pint(P, NTL), Int32(7)
    elseif d == 6
        base, cnt, w = HEXA, pint(P, NHEXA), Int32(9)
    else
        return (false, 0.0f0)
    end
    for k in Int32(0):cnt-Int32(1)
        e = base + k * w
        m = true
        for q in Int32(0):d+Int32(1)
            if sb(s, i + q) != pint(P, e + q)
                m = false
                break
            end
        end
        m && return (true, pv(P, e + w - Int32(1)))
    end
    return (false, 0.0f0)
end

# -use_fast_math: logf/expf are __logf/__expf; log1pf stays the libdevice function
@inline function hairpin_loop_energy(s, i, j, d, P)
    found, val = lookup_find(s, i, d, P)
    found && return val
    if d > LOOP_MAX
        e = pv(P, HLI + LOOP_MAX) + pv(P, S_EXTRAP) * Base.FastMath.log_fast(Float32(d) / Float32(LOOP_MAX))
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
            e += pv(P, S_CSLOPE) * Float32(d) + pv(P, S_CINTER)
        end
    end
    if sb(s, i) == G_ && sb(s, j) == U_ && i > 1 && sb(s, i - Int32(1)) == G_ && sb(s, i - Int32(2)) == G_
        e += pv(P, S_GGG)
    end
    return e
end

@inline real_min(a, b) = a < b ? a : b

@inline function internal_loop_energy(s, i, j, ip, jp, d1, d2, P)
    o = Int32(1)
    if d1 == 0 || d2 == 0
        e = pv(P, BLI + d1 + d2)
        if d1 == 1 || d2 == 1
            e += t4(P, T_STACK, sb(s, i), sb(s, j), sb(s, ip), sb(s, jp))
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
        return pv(P, INT11 + tix(sb(s, i), sb(s, i + o), sb(s, i + Int32(2)), sb(s, j - Int32(2)), sb(s, j - o), sb(s, j)))
    end
    if d1 == 2 && d2 == 2
        return pv(P, INT22 + tix(sb(s, i), sb(s, ip), sb(s, j), sb(s, jp), sb(s, i + o), sb(s, i + Int32(2)),
                                 sb(s, j - o), sb(s, j - Int32(2))))
    end
    if d1 == 1 && d2 == 2
        return pv(P, INT21 + tix(sb(s, i), sb(s, j), sb(s, i + o), sb(s, j - o), sb(s, jp + o), sb(s, ip), sb(s, jp)))
    end
    if d1 == 2 && d2 == 1
        return pv(P, INT21 + tix(sb(s, jp), sb(s, ip), sb(s, jp + o), sb(s, ip - o), sb(s, i + o), sb(s, j), sb(s, i)))
    end
    if d1 == 1 || d2 == 1
        sp = T_TSTACKI1N
    elseif (d1 == 2 && d2 == 3) || (d1 == 3 && d2 == 2)
        sp = T_TSTACKI23
    else
        sp = T_TSTACKI
    end
    return pv(P, ILI + d1 + d2) + real_min(pv(P, S_FM1) * Float32(abs(d1 - d2)), pv(P, S_MAXCORR)) +
           t4(P, sp, sb(s, i), sb(s, j), sb(s, i + o), sb(s, j - o)) +
           t4(P, sp, sb(s, jp), sb(s, ip), sb(s, jp + o), sb(s, ip - o))
end

# return -ln(e^-a + e^-b)
@inline function free_energy_sum(a::Float32, b::Float32)
    if a < b
        return a - log1p(Base.FastMath.exp_fast(a - b))
    elseif b < a
        return b - log1p(Base.FastMath.exp_fast(b - a))
    else
        return a - LN2
    end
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
@inline vset!(a, k, x) = (@inbounds a[k+Int32(1)] = x; nothing)
@inline fe_acc!(a, k, b) = vset!(a, k, free_energy_sum(vget(a, k), b))
# w5 is indexed from -1, w3 from 0
@inline w5get(w5, k) = @inbounds w5[k+Int32(2)]
@inline w3get(w3, k) = @inbounds w3[k+Int32(1)]

# free_energy_reduce over a group of nt work items; the result is valid in tid 0
@inline function fe_reduce(sh, x, tid, nt)
    @inbounds sh[tid+1] = x
    nt ÷= Int32(2)
    JACC.sync_workgroup()
    while nt > 0
        if tid < nt
            @inbounds sh[tid+1] = free_energy_sum(sh[tid+1], sh[tid+nt+1])
        end
        nt ÷= Int32(2)
        JACC.sync_workgroup()
    end
    return tid == 0 ? (@inbounds sh[1]) : x
end

############################ kernels ############################

function calc_hairpin_stack_exterior_multibranch(idx, d::Int32, n::Int32, s, bcp, v, x, w5, w3, P)
    i = (idx - 1) % Int32
    o = Int32(1)
    j = wrap(i + d + o, n)
    if (is_exterior(i, j) && i - j <= LOOP_MIN) || !can_pair(i, j, n, bcp)
        return nothing
    end
    vij = INF
    if i != n - o && j != 0
        if is_interior(i, j)
            vij = hairpin_loop_energy(s, i, j, d, P)
        end
        if can_pair(i + o, j - o, n, bcp) && !(is_interior(i, j) && d <= LOOP_MIN - Int32(2))
            vij = free_energy_sum(vij, t4(P, T_STACK, sb(s, i), sb(s, j), sb(s, i + o), sb(s, j - o)) + vget(v, ind(i + o, j - o, n)))
        end
    end
    if is_exterior(i, j)
        vij = free_energy_sum(vij, w3get(w3, i + o) + w5get(w5, j - o) + terminal_U_penalty(s, i, j, P))
        if i != n - o
            vij = free_energy_sum(vij, w3get(w3, i + Int32(2)) + w5get(w5, j - o) + dangle_3p_energy(s, i, j, i + o, P))
        end
        if j != 0
            vij = free_energy_sum(vij, w3get(w3, i + o) + w5get(w5, j - Int32(2)) + dangle_5p_energy(s, i, j, j - o, P))
        end
        if i != n - o && j != 0
            vij = free_energy_sum(vij, w3get(w3, i + Int32(2)) + w5get(w5, j - Int32(2)) + terminal_stack(s, i, j, i + o, j - o, P))
        end
    end
    if d > Int32(2) * LOOP_MIN + Int32(3) && i != n - o && j != 0
        a, b, c = pv(P, S_A), pv(P, S_B), pv(P, S_C)
        vij = free_energy_sum(vij, vget(x, ind((d - Int32(2)) % Int32(5), i + o, n)) + terminal_U_penalty(s, i, j, P) + a + c)
        if i != n - Int32(2)
            vij = free_energy_sum(vij, vget(x, ind((d - Int32(3)) % Int32(5), i + Int32(2), n)) + dangle_3p_energy(s, i, j, i + o, P) + a + b + c)
        end
        if j != 1
            vij = free_energy_sum(vij, vget(x, ind((d - Int32(3)) % Int32(5), i + o, n)) + dangle_5p_energy(s, i, j, j - o, P) + a + b + c)
        end
        if i != n - Int32(2) && j != 1
            vij = free_energy_sum(vij, vget(x, ind((d - Int32(4)) % Int32(5), i + Int32(2), n)) +
                                       terminal_stack_multibranch(s, i, j, i + o, j - o, P) + a + Int32(2) * b + c)
        end
    end
    vset!(v, ind(i, j, n), vij)
    return nothing
end

function calc_internal(idx, d::Int32, n::Int32, s, bcp, v, P)
    sh = shared_inline(SharedZeros{Float32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)   # threadIdx.x * blockDim.y + threadIdx.y of the 8x16 block
    tx = tid ÷ Int32(16)
    ty = tid % Int32(16)
    j = wrap(i + d + Int32(1), n)
    if (is_exterior(i, j) && i - j <= LOOP_MIN) || (is_interior(i, j) && d <= LOOP_MIN + Int32(2)) || !can_pair(i, j, n, bcp)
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
            if can_pair(ip, jp, n, bcp)
                vij = free_energy_sum(vij, internal_loop_energy(s, i, j, ip, jp, d1, d2, P) + vget(v, ind(ip, jp, n)))
            end
            d2 += Int32(16)
        end
        d1 += Int32(8)
    end
    vij = fe_reduce(sh, vij, tid, Int32(NTHREAD))
    tid == 0 && fe_acc!(v, ind(i, j, n), vij)
    return nothing
end

function calc_coaxial(idx, d::Int32, n::Int32, s, bcp, v, y, w5, w3, P)
    sh = shared_inline(SharedZeros{Float32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if (is_exterior(i, j) && i - j <= LOOP_MIN) || !can_pair(i, j, n, bcp)
        return nothing
    end
    kinc = Int32(NTHREAD)
    vij = INF
    if is_exterior(i, j)
        k = tid
        while k < j - LOOP_MIN
            ok, v1 = array_val(v, k, j - o, n, bcp)
            if ok
                vij = free_energy_sum(vij, w3get(w3, i + o) + w5get(w5, k - o) + coaxial_flush(s, k, j - o, j, i, P) + v1)
            end
            if j - Int32(2) >= 0
                if i < n - o
                    ok, v1 = array_val(v, k, j - Int32(2), n, bcp)
                    if ok
                        vij = free_energy_sum(vij, w3get(w3, i + Int32(2)) + w5get(w5, k - o) + coaxial_mismatch2(s, k, j - Int32(2), j, i, P) + v1)
                    end
                end
                ok, v1 = array_val(v, k + o, j - Int32(2), n, bcp)
                if ok
                    vij = free_energy_sum(vij, w3get(w3, i + o) + w5get(w5, k - o) + coaxial_mismatch1(s, k + o, j - Int32(2), j, i, P) + v1)
                end
            end
            k += kinc
        end
        k = i + LOOP_MIN + o + tid
        while k < n
            ok, v1 = array_val(v, i + o, k, n, bcp)
            if ok
                vij = free_energy_sum(vij, w3get(w3, k + o) + w5get(w5, j - o) + coaxial_flush(s, j, i, i + o, k, P) + v1)
            end
            if j > 0
                ok, v1 = array_val(v, i + Int32(2), k, n, bcp)
                if ok
                    vij = free_energy_sum(vij, w3get(w3, k + o) + w5get(w5, j - Int32(2)) + coaxial_mismatch1(s, j, i, i + Int32(2), k, P) + v1)
                end
            end
            ok, v1 = array_val(v, i + Int32(2), k - o, n, bcp)
            if ok
                vij = free_energy_sum(vij, w3get(w3, k + o) + w5get(w5, j - o) + coaxial_mismatch2(s, j, i, i + Int32(2), k - o, P) + v1)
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
                ok, v1 = array_val(v, i + o, k, n, bcp)
                if ok
                    vij = free_energy_sum(vij, coaxial_flush(s, j, i, i + o, k, P) + v1 + a2c + vget(y, ind(k + o, j - o, n)))
                end
                if ktmp + Int32(2) < jtmp - o && i + o != n - o && k + o != n - o
                    ok, v1 = array_val(v, i + Int32(2), k, n, bcp)
                    if ok
                        tmp = v1 + a2b2c
                        vij = free_energy_sum(vij, coaxial_mismatch2(s, j, i, i + Int32(2), k, P) + tmp + vget(y, ind(k + Int32(2), j - o, n)))
                        if j != 1
                            vij = free_energy_sum(vij, coaxial_mismatch1(s, j, i, i + Int32(2), k, P) + tmp + vget(y, ind(k + o, j - Int32(2), n)))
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
                ok, v1 = array_val(v, k, j - o, n, bcp)
                if ok
                    vij = free_energy_sum(vij, coaxial_flush(s, k, j - o, j, i, P) + v1 + a2c + vget(y, ind(i + o, k - o, n)))
                end
                if j != 1 && ktmp > i + Int32(3)
                    ok, v1 = array_val(v, k, j - Int32(2), n, bcp)
                    if ok
                        tmp = v1 + a2b2c
                        if k != 1
                            vij = free_energy_sum(vij, coaxial_mismatch1(s, k, j - Int32(2), j, i, P) + tmp + vget(y, ind(i + o, k - Int32(2), n)))
                        end
                        if i != n - Int32(2)
                            vij = free_energy_sum(vij, coaxial_mismatch2(s, k, j - Int32(2), j, i, P) + tmp + vget(y, ind(i + Int32(2), k - o, n)))
                        end
                    end
                end
            end
            ktmp += kinc
        end
    end
    vij = fe_reduce(sh, vij, tid, Int32(NTHREAD))
    tid == 0 && fe_acc!(v, ind(i, j, n), vij)
    return nothing
end

function calc_wl(idx, d::Int32, n::Int32, s, bcp, v, z, wq, w, wl, P)
    i = (idx - 1) % Int32
    o = Int32(1)
    j = wrap(i + d + o, n)
    if is_exterior(i, j) && i - j <= LOOP_MIN
        return nothing
    end
    b, c = pv(P, S_B), pv(P, S_C)
    wqtmp = INF
    wltmp = INF
    ok, v1 = array_val(v, i, j, n, bcp)
    if ok
        tmp = v1 + terminal_U_penalty(s, i, j, P)
        wqtmp = free_energy_sum(wqtmp, tmp)
        wltmp = free_energy_sum(wltmp, tmp + c)
    end
    if i != n - o
        ok, v1 = array_val(v, i + o, j, n, bcp)
        if ok
            tmp = v1 + dangle_5p_energy(s, j, i + o, i, P)
            wqtmp = free_energy_sum(wqtmp, tmp)
            wltmp = free_energy_sum(wltmp, tmp + b + c)
        end
    end
    if j != 0
        ok, v1 = array_val(v, i, j - o, n, bcp)
        if ok
            tmp = v1 + dangle_3p_energy(s, j - o, i, j, P)
            wqtmp = free_energy_sum(wqtmp, tmp)
            wltmp = free_energy_sum(wltmp, tmp + b + c)
        end
    end
    if i != n - o && j != 0
        ok, v1 = array_val(v, i + o, j - o, n, bcp)
        if ok
            tmp = v1 + terminal_stack_multibranch(s, j - o, i + o, j, i, P)
            wqtmp = free_energy_sum(wqtmp, tmp)
            wltmp = free_energy_sum(wltmp, tmp + Int32(2) * b + c)
        end
    end
    if is_interior(i, j)
        vset!(wq, upper_triangle_index(i, j), wqtmp)
    end
    cur = ind(d % Int32(2), i, n)
    vset!(z, ind(i, j, n), wltmp)
    vset!(wl, cur, wltmp)
    if i != n - o && d > 0
        fe_acc!(wl, cur, vget(wl, ind((d - o) % Int32(2), i + o, n)) + b)
    end
    vset!(w, cur, vget(wl, cur))
    if j != 0 && d > 0
        fe_acc!(w, cur, vget(w, ind((d - o) % Int32(2), i, n)) + b)
    end
    return nothing
end

function calc_xl(idx, d::Int32, n::Int32, z, yl, xl)
    sh = shared_inline(SharedZeros{Float32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if is_exterior(i, j) && i - j <= LOOP_MIN
        return nothing
    end
    cur = ind(d % Int32(2), i, n)
    tid == 0 && vset!(xl, cur, INF)
    if is_interior(i, j) && d <= Int32(2) * LOOP_MIN + o
        return nothing
    end
    tmp = INF
    ktmp = i + o + tid
    while ktmp < jtmp - o
        if ktmp != n - o
            k = wrap(ktmp, n)
            tmp = free_energy_sum(tmp, vget(z, ind(i, k, n)) + vget(yl, ind(k + o, j, n)))
        end
        ktmp += Int32(NTHREAD)
    end
    tmp = fe_reduce(sh, tmp, tid, Int32(NTHREAD))
    tid == 0 && fe_acc!(xl, cur, tmp)
    return nothing
end

function calc_z(idx, d::Int32, n::Int32, s, bcp, v, z, xl, wq, P)
    sh = shared_inline(SharedZeros{Float32,NTHREAD}())
    t = (idx - 1) % Int32
    i = t ÷ Int32(NTHREAD)
    tid = t % Int32(NTHREAD)
    o = Int32(1)
    jtmp = i + d + o
    j = wrap(jtmp, n)
    if (is_exterior(i, j) && i - j <= LOOP_MIN) || (is_interior(i, j) && d <= Int32(2) * LOOP_MIN + o)
        return nothing
    end
    tmp1 = INF
    tmp2 = INF
    ktmp = i + LOOP_MIN + o + tid
    while ktmp < jtmp - LOOP_MIN - o
        k = wrap(ktmp, n)
        if k != n - o
            ok1, v1 = array_val(v, i, k, n, bcp)
            if ok1
                ok2, v2 = array_val(v, k + o, j, n, bcp)
                if ok2
                    tmp1 = free_energy_sum(tmp1, v1 + v2 + coaxial_flush(s, i, k, k + o, j, P))
                end
            end
            if !(j == 0 || k + o == n - o)
                if i != n - o
                    ok1, v1 = array_val(v, i + o, k, n, bcp)
                    if ok1
                        ok2, v2 = array_val(v, k + Int32(2), j, n, bcp)
                        if ok2
                            tmp2 = free_energy_sum(tmp2, v1 + v2 + coaxial_mismatch1(s, i + o, k, k + Int32(2), j, P))
                        end
                    end
                end
                ok1, v1 = array_val(v, i, k, n, bcp)
                if ok1
                    ok2, v2 = array_val(v, k + Int32(2), j - o, n, bcp)
                    if ok2
                        tmp2 = free_energy_sum(tmp2, v1 + v2 + coaxial_mismatch2(s, i, k, k + Int32(2), j - o, P))
                    end
                end
            end
        end
        ktmp += Int32(NTHREAD)
    end
    tmp1 = fe_reduce(sh, tmp1, tid, Int32(NTHREAD))
    tmp2 = fe_reduce(sh, tmp2, tid, Int32(NTHREAD))
    if tid == 0
        b, c = pv(P, S_B), pv(P, S_C)
        if is_interior(i, j)
            fe_acc!(wq, upper_triangle_index(i, j), free_energy_sum(tmp1, tmp2))
        end
        wcoax = free_energy_sum(tmp1 + Int32(2) * c, tmp2 + Int32(2) * b + Int32(2) * c)
        fe_acc!(z, ind(i, j, n), wcoax)
        fe_acc!(xl, ind(d % Int32(2), i, n), wcoax)
    end
    return nothing
end

function calc_x(idx, d::Int32, n::Int32, yl, y, w, wl, xl, x, P)
    i = (idx - 1) % Int32
    o = Int32(1)
    j = wrap(i + d + o, n)
    if is_exterior(i, j) && i - j <= LOOP_MIN
        return nothing
    end
    cur2 = ind(d % Int32(2), i, n)
    cur5 = ind(d % Int32(5), i, n)
    vset!(x, cur5, INF)
    if d > Int32(2) * LOOP_MIN + o || is_exterior(i, j)
        b = pv(P, S_B)
        if i != n - o
            fe_acc!(xl, cur2, vget(xl, ind((d - o) % Int32(2), i + o, n)) + b)
        end
        vset!(x, cur5, vget(xl, cur2))
        if j != 0
            fe_acc!(x, cur5, vget(x, ind((d - o) % Int32(5), i, n)) + b)
        end
    end
    vset!(yl, ind(i, j, n), free_energy_sum(vget(wl, cur2), vget(xl, cur2)))
    vset!(y, ind(i, j, n), free_energy_sum(vget(w, cur2), vget(x, cur5)))
    return nothing
end

function calc_w5_and_w3(idx, d::Int32, n::Int32, w5, w3, wq)
    sh = shared_inline(SharedZeros{Float32,NTHREAD}())
    tid = (idx - 1) % Int32
    o = Int32(1)
    w5tmp = INF
    w3tmp = INF
    i = tid
    while i + LOOP_MIN <= d
        w5tmp = free_energy_sum(w5tmp, w5get(w5, i - o) + vget(wq, upper_triangle_index(i, d + o)))
        w3tmp = free_energy_sum(w3tmp, w3get(w3, n - i) + vget(wq, upper_triangle_index(n - d - Int32(2), n - i - o)))
        i += Int32(NTHREAD)
    end
    w5tmp = fe_reduce(sh, w5tmp, tid, Int32(NTHREAD))
    w3tmp = fe_reduce(sh, w3tmp, tid, Int32(NTHREAD))
    if tid == 0
        @inbounds begin
            w5[d+o+Int32(2)] = w5[d+Int32(2)]
            w3[n-d-Int32(2)+o] = w3[n-d-o+o]
            w5[d+o+Int32(2)] = free_energy_sum(w5[d+o+Int32(2)], w5tmp)
            w3[n-d-Int32(2)+o] = free_energy_sum(w3[n-d-Int32(2)+o], w3tmp)
        end
    end
    return nothing
end

############################ fill driver (prna_new) ############################

launch_n(f, n, args...) = JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0)
launch_g(f, groups, args...) =
    JACC.parallel_for(range = groups * NTHREAD, f = f, args = args, sync = false, threads = NTHREAD, shmem_size = NTHREAD * 4)

function fill_pf!(N::Int32, ds, dbcp, v, w5, w3, z, yl, y, wq, w, wl, xl, x, dP)
    n = Int(N)
    for d in Int32(0):N-Int32(2)
        launch_n(calc_hairpin_stack_exterior_multibranch, n, d, N, ds, dbcp, v, x, w5, w3, dP)
        launch_g(calc_internal, n, d, N, ds, dbcp, v, dP)
        launch_g(calc_coaxial, n, d, N, ds, dbcp, v, y, w5, w3, dP)
        launch_n(calc_wl, n, d, N, ds, dbcp, v, z, wq, w, wl, dP)
        launch_g(calc_xl, n, d, N, z, yl, xl)
        launch_g(calc_z, n, d, N, ds, dbcp, v, z, xl, wq, dP)
        launch_n(calc_x, n, d, N, yl, y, w, wl, xl, x, dP)
        launch_g(calc_w5_and_w3, 1, d, N, w5, w3, wq)
    end
    JACC.synchronize()
end

struct Prna
    n::Int
    seq::Vector{Int32}
    bcp::Vector{Int32}
    v::Vector{Float32}
    w5::Vector{Float32}   # w5[k] at index k+2
    w3::Vector{Float32}   # w3[k] at index k+1
end

function prna_new(s::String, P::Vector{Float32}, bcp::Vector{Int32}; quiet = false)
    n = length(s)
    quiet || @printf("sequence length = %d\n", n)
    seq = sequence_from_string(s)
    quiet || print("Performing Calculation on GPU\n")
    nn = n * n
    # cudaMalloc leaves these uninitialised; every element read is written first
    v = JACC.zeros(Float32, nn)
    w5 = JACC.zeros(Float32, n + 1)   # init_w5_and_w3: w5[-1] = w5[0] = w3[n-1] = w3[n] = 0
    w3 = JACC.zeros(Float32, n + 1)
    z = JACC.zeros(Float32, nn)
    yl = JACC.zeros(Float32, nn)
    y = JACC.zeros(Float32, nn)
    wq = JACC.zeros(Float32, max(n * (n - 1) ÷ 2, 1))
    w = JACC.zeros(Float32, 2n)
    wl = JACC.zeros(Float32, 2n)
    xl = JACC.zeros(Float32, 2n)
    x = JACC.zeros(Float32, 5n)
    dP = JACC.array(P)
    ds = JACC.array(seq)
    dbcp = JACC.array(isempty(bcp) ? Int32[0] : bcp)
    fill_pf!(Int32(n), ds, dbcp, v, w5, w3, z, yl, y, wq, w, wl, xl, x, dP)
    hv = Array(v)
    hw5 = Array(w5)
    hw3 = Array(w3)
    for a in (v, w5, w3, z, yl, y, wq, w, wl, xl, x, dP, ds, dbcp)
        finalize(a)
    end
    return Prna(n, seq, bcp, hv, hw5, hw3)
end

############################ host side (prna.cu output functions) ############################

@inline function hcan_pair(i, j, n, bcp)
    if i >= 0 && j <= n - 1 && i != j && j >= 0 && i <= n - 1
        return (i < j ? bcp[(j*(j-1))÷2+i+1] : bcp[(i*(i-1))÷2+j+1]) != 0
    end
    return false
end

function free_energy_of_pair(p::Prna, i, j)
    n = p.n
    if hcan_pair(i, j, n, p.bcp)
        return p.v[i*n+j+1] + p.v[j*n+i+1] - p.w3[1]
    else
        return INF
    end
end

# glibc exp(double) of the float energy, stored as float
probability_of_pair(p::Prna, i, j) = Float32(ccall((:exp, "libm.so.6"), Float64, (Float64,), Float64(-free_energy_of_pair(p, i, j))))

# printf("%.6g") as glibc prints it, including inf/nan
function cg(x::Real)
    if isnan(x)
        return signbit(x) ? "-nan" : "nan"
    elseif isinf(x)
        return x > 0 ? "inf" : "-inf"
    end
    return @sprintf("%.6g", x)
end

function prna_write_neg_log10_probabilities(p::Prna, fn)
    f = c_fopen(fn)
    @printf(f, "%d\n%-8s%-8s-log10(probability)\n", p.n, "i", "j")
    ln10 = Float32(log(10.0))   # logf(10), folded by gcc
    for i in 0:p.n-1, j in i+1:p.n-1
        if hcan_pair(i, j, p.n, p.bcp)
            @printf(f, "%-8d%-8d%s\n", i + 1, j + 1, cg(free_energy_of_pair(p, i, j) / ln10))
        end
    end
    close(f)
end

function prna_write_probability_matrix(p::Prna, fn)
    f = c_fopen(fn)
    n = p.n
    for i in 0:n-1
        for j in 0:n-1
            print(f, cg(hcan_pair(i, j, n, p.bcp) ? probability_of_pair(p, i, j) : 0.0f0), " ")
        end
        print(f, "\n")
    end
    close(f)
end

function prna_show(p::Prna)
    n = p.n
    @printf("n: %d\n", n)
    print("seq: ", String([base_as_char(b) for b in p.seq]), "\n")
    io = IOBuffer()
    for i in 0:n-1
        @printf(io, "%s%4d: ", "v", i + 1)
        for j in 0:n-1
            a = hcan_pair(i, j, n, p.bcp) ? Float64(p.v[i*n+j+1]) * RT : Float64(INF)
            print(io, cg(a), " ")
        end
        print(io, "\n")
    end
    write(stdout, take!(io))
    print("w5: ")
    for i in 0:n-1
        print(cg(Float64(p.w5[i+2]) * RT), " ")
    end
    print("\n")
    print("w3: ")
    for i in 0:n-1
        print(cg(Float64(p.w3[i+1]) * RT), " ")
    end
    print("\n")
end

function write_ct_structure(f, s, n, pair)
    ns = max(length(string(n)) + 1, 5)
    io = IOBuffer()
    for i in 0:n-1
        print(io, lpad(i + 1, ns), lpad(s[i+1], 2), "   ", lpad(i, ns), lpad(i == n - 1 ? 0 : i + 2, ns),
              lpad(pair[i+1] == i ? 0 : pair[i+1] + 1, ns), lpad(i + 1, ns), "\n")
    end
    write(f, take!(io))
end

# pair is 0-based; reads past either end (the C code reads pair[n], pair[-1]) return -1
function remove_helices_shorter_than(min_helix_length, pair, n)
    pg(k) = 0 <= k < n ? pair[k+1] : -1
    unpair(k) = (jj = pair[k+1]; pair[k+1] = k; pair[jj+1] = jj)
    is_paired(k) = pair[k+1] != k
    i = 0
    while i < n - 2
        j = pair[i+1]
        if j <= i
            i += 1
            continue
        end
        npair = 1
        while pg(i + 1) == j - 1 || pg(i + 2) == j - 1 || pg(i + 1) == j - 2
            if pg(i + 1) == j - 1
            elseif pg(i + 2) == j - 1
                if is_paired(i + 1)
                    unpair(i + 1)
                end
                i += 1
            else
                j -= 1
            end
            i += 1
            j -= 1
            npair += 1
        end
        if npair < min_helix_length
            unpair(i)
            if i >= 2
                while pg(i - 1) == j + 1 || pg(i - 2) == j + 1 || pg(i - 1) == j + 2
                    if pg(i - 1) == j + 1
                        unpair(i - 1)
                    elseif pg(i - 2) == j + 1
                        unpair(i - 2)
                        i -= 1
                    else
                        unpair(i - 1)
                        j += 1
                    end
                    i -= 1
                    j += 1
                end
            elseif i == 1
                while pg(i - 1) == j + 1 || pg(i - 1) == j + 2
                    if pg(i - 1) == j + 1
                        unpair(i - 1)
                    else
                        unpair(i - 1)
                        j += 1
                    end
                    i -= 1
                    j += 1
                end
            end
        end
        i += 1
    end
end

function prna_write_probknot(p::Prna, fn, s, min_helix_length)
    n = p.n
    pair = zeros(Int, n)
    for i in 0:n-1
        pair[i+1] = i
        best = free_energy_of_pair(p, i, i)
        for j in 0:n-1
            e = free_energy_of_pair(p, i, j)
            if e < best
                pair[i+1] = j
                best = e
            end
        end
    end
    for i in 0:n-1
        if pair[pair[i+1]+1] != i
            pair[i+1] = i
        end
    end
    if min_helix_length > 1
        remove_helices_shorter_than(min_helix_length, pair, n)
    end
    if fn !== nothing
        f = c_fopen(fn)
        write_ct_structure(f, s, n, pair)
        close(f)
    else
        write_ct_structure(stdout, s, n, pair)
    end
end

function generate_bcp(s::String)
    len = length(s)
    seq = sequence_from_string(s)
    bcp = zeros(Int32, len * (len - 1) ÷ 2)
    for i in 0:len-1, j in i+1:len-1
        if j - i < LOOP_MIN + 1 || !isuppercase(s[i+1]) || !isuppercase(s[j+1])
            bcp[(j*(j-1))÷2+i+1] = 0
        else
            si, sj = seq[i+1], seq[j+1]
            bcp[(j*(j-1))÷2+i+1] = is_canonical_pair(si, sj) &&
                                   ((i > 0 && j < len - 1 && is_canonical_pair(seq[i], seq[j+2])) ||
                                    (j - i >= LOOP_MIN + 3 && is_canonical_pair(seq[i+2], seq[j])))
        end
    end
    return bcp
end

c_fopen(fn) = try
    open(fn, "w")
catch
    die("safe_fopen: could not open file '$fn'")
end

############################ bases and sequence input (base.c) ############################

function base_from_char(c::Char)
    c == 'X' && return X_
    (c == 'A' || c == 'a') && return A_
    (c == 'C' || c == 'c') && return C_
    (c == 'G' || c == 'g') && return G_
    (c == 'U' || c == 'u' || c == 'T' || c == 't') && return U_
    die("base_from_char: unknown base: \"$c\"")
end
base_as_char(b) = ('X', 'A', 'C', 'G', 'U')[b+1]
sequence_from_string(s) = Int32[base_from_char(c) for c in s]

function sequence_from_file(fn)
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

contains_only_valid_bases(s) = all(c -> c in "XAaCcGgUuTt", s)
sequence(arg) = contains_only_valid_bases(arg) ? String(arg) : sequence_from_file(arg)

############################ parameters (param.c) ############################

const WS = (' ', '\f', '\n', '\r', '\t', '\v')
tokens(l) = split(l, WS; keepempty = false)

# strtof: longest numeric prefix, 0 if none
function strtof(tok::AbstractString)
    m = match(r"^\s*[+-]?((\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|inf(inity)?|nan)"i, tok)
    m === nothing && return 0.0f0
    t = lowercase(strip(m.match))
    occursin("inf", t) && return startswith(t, "-") ? -Inf32 : Inf32
    occursin("nan", t) && return NaN32
    return parse(Float32, t)
end
# STR_TO_REAL(s,0) / RT: a float divided by a double, stored as float
value_from_string(s) = s == "." ? NOT_A_NUMBER : Float32(Float64(strtof(s)) / RT)

mutable struct LineFile
    lines::Vector{String}  # with their newline, as fgets returns them
    pos::Int
end
function parfile(path, name, dna)
    fn = joinpath(path, (dna ? "dna" : "rna") * ".$(name).dg")
    isfile(fn) || die("safe_fopen: could not open file '$(basename(fn))'")
    LineFile(collect(eachline(fn; keep = true)), 0)
end
fgets(f::LineFile) = f.pos < length(f.lines) ? f.lines[f.pos+=1] : nothing
is_only_whitespace(l) = all(isspace, l)

function look_for_line_containing(f, s)
    while (l = fgets(f)) !== nothing
        occursin(s, l) && return
    end
    die("look_for_line_starting_with: couldn't find $s")
end
look_for_dashes(f) = look_for_line_containing(f, "--------")
look_for_arrow(f) = look_for_line_containing(f, "-->")

# skips comment ('#' first) and blank lines; nothing at end of file
function read_next_line(f)
    while (l = fgets(f)) !== nothing
        (startswith(l, "#") || is_only_whitespace(l)) && continue
        return l
    end
    return nothing
end
function expect_line_containing(f, s)
    l = read_next_line(f)
    (l !== nothing && occursin(s, l)) || die("expect_line_containing: did not find $s")
end
nextfields(f) = (l = read_next_line(f); l === nothing ? SubString{String}[] : tokens(l))
function split_expecting(f, nf)
    t = nextfields(f)
    length(t) == nf || die("split_expecting: found $(length(t)) fields, expected $nf")
    return t
end

pidx(base, idx...) = Int(base) + foldl((a, x) -> a * NBASE + Int(x), idx; init = 0) + 1

# init_tabN(t, Xval): Xval where any index is X, NaN elsewhere
function init_tab!(P, base, k, Xval)
    for lin in 0:NBASE^k-1
        hasX = false
        r = lin
        for _ in 1:k
            hasX |= r % NBASE == 0
            r ÷= NBASE
        end
        P[Int(base)+lin+1] = hasX ? Xval : NOT_A_NUMBER
    end
end

function read_stack!(P, path, name, base, dna)
    init_tab!(P, base, 4, 0.0f0)
    f = parfile(path, name, dna)
    coaxial = name == "coaxial"
    i = j = X_
    y = zeros(Int32, NBASE)
    while (l = read_next_line(f)) !== nothing
        fld = tokens(l)
        nf = length(fld)
        if nf == 1
            c2 = length(fld[1]) >= 2 ? fld[1][2] : '\0'
            if c2 == 'X'
                i = base_from_char(fld[1][1])
            elseif c2 == 'Y'
                j = base_from_char(fld[1][1])
            else
                die("read_stack: expecting BX or BY, found $l")
            end
        elseif nf == NBASE - 1
            for ib in 1:NBASE-1
                y[ib] = base_from_char(fld[ib][1])
            end
        elseif nf == NBASE
            k = base_from_char(fld[1][1])
            for ib in 1:NBASE-1
                val = value_from_string(fld[ib+1])
                if coaxial
                    P[pidx(base, j, i, k, y[ib])] = val
                else
                    P[pidx(base, i, j, k, y[ib])] = val
                end
            end
        else
            die("read_stack: found $nf fields (expecting 1, $(NBASE-1), or $NBASE) in $l")
        end
    end
end

function read_loop!(P, path, dna)
    f = parfile(path, "loop", dna)
    look_for_dashes(f)
    for i in 0:LOOP_MAX
        P[ILI+i+1] = P[BLI+i+1] = P[HLI+i+1] = NOT_A_NUMBER
    end
    while (l = fgets(f)) !== nothing
        t = tokens(l)
        length(t) >= 4 || die("read_loop: could not find 4 fields")
        m = match(r"^[+-]?\d+", t[1])
        i = m === nothing ? 0 : parse(Int, m.match)   # atoi
        (i <= 0 || i > LOOP_MAX) && die("read_loop: index out of range")
        P[ILI+i+1] = value_from_string(t[2])
        P[BLI+i+1] = value_from_string(t[3])
        P[HLI+i+1] = value_from_string(t[4])
    end
end

function next_value(f)
    look_for_arrow(f)
    return value_from_string(nextfields(f)[1])
end

function read_miscloop!(P, path, dna)
    f = parfile(path, "miscloop", dna)
    P[S_EXTRAP+1] = next_value(f)
    P[S_MAXCORR+1] = next_value(f)
    P[S_FM1+1] = next_value(f)
    look_for_arrow(f)
    t = nextfields(f)
    a, b, c = value_from_string(t[1]), value_from_string(t[2]), value_from_string(t[3])
    P[S_A+1] = P[S_MLO+1] = a
    P[S_B+1] = P[S_MLPN+1] = b
    P[S_C+1] = P[S_MLHP+1] = c
    P[S_A2C+1] = a + 2 * c
    P[S_A2B2C+1] = a + 2 * b + 2 * c
    look_for_arrow(f); look_for_arrow(f); look_for_arrow(f)
    P[S_TAU+1] = next_value(f)
    P[S_GGG+1] = next_value(f)
    P[S_CSLOPE+1] = next_value(f)
    P[S_CINTER+1] = next_value(f)
    P[S_C3+1] = next_value(f)
    look_for_arrow(f)
    P[S_SINGLEC+1] = next_value(f)
end

function read_small_loop!(P, path, dna, name, cntidx, base, nb)
    f = parfile(path, name, dna)
    look_for_dashes(f)
    n = 0
    while (l = fgets(f)) !== nothing
        is_only_whitespace(l) && continue
        t = tokens(l)
        e = Int(base) + n * (nb + 1)
        for q in 1:nb
            P[e+q] = reinterpret(Float32, base_from_char(t[1][q]))
        end
        P[e+nb+1] = value_from_string(t[2])
        n += 1
        n > LOOKUP_TABLE_MAX && die("read_$(name): more than $LOOKUP_TABLE_MAX entries, need to increase LOOKUP_TABLE_MAX")
    end
    P[cntidx+1] = reinterpret(Float32, Int32(n))
end

function read_dangle!(P, path, dna)
    init_tab!(P, D3P, 3, 0.0f0)
    init_tab!(P, D5P, 3, 0.0f0)
    f = parfile(path, "dangle", dna)
    i = j = X_
    x = zeros(Int32, NBASE)
    d = D3P
    while (l = read_next_line(f)) !== nothing
        fld0 = tokens(l)
        nf = length(fld0)
        if nf == 1
            fld1 = split_expecting(f, 1)
            i = base_from_char(fld0[1][1])
            j = base_from_char(fld1[1][1])
            if length(fld0[1]) >= 2 && fld0[1][2] == 'X'
                d = D3P
            else
                (length(fld1[1]) >= 2 && fld1[1][2] == 'X') || die("read_dangle: expecting BX, found something else")
                d = D5P
            end
        elseif nf == NBASE - 1
            if occursin('.', l)
                for ib in 1:NBASE-1
                    P[pidx(d, i, j, x[ib])] = value_from_string(fld0[ib])
                end
            else
                for ib in 1:NBASE-1
                    x[ib] = base_from_char(fld0[ib][1])
                end
            end
        end
    end
end

function read_int11!(P, path, dna)
    init_tab!(P, INT11, 6, INF)
    f = parfile(path, "int11", dna)
    while (l = read_next_line(f)) !== nothing
        occursin('X', l) || die("read_int11: expecting 'X'")
        fld = split_expecting(f, 2)
        i = base_from_char(fld[1][1]); k = base_from_char(fld[2][1])
        fld = split_expecting(f, 2)
        ll = base_from_char(fld[2][1]); n = base_from_char(fld[1][1])
        expect_line_containing(f, "Y")
        fld = nextfields(f)
        length(fld) == NBASE - 1 || die("read_int11: expecting $(NBASE-1) bases")
        y = [base_from_char(fld[ib][1]) for ib in 1:NBASE-1]
        for ib in 1:NBASE-1
            fld = split_expecting(f, NBASE)
            j = base_from_char(fld[1][1])
            for jb in 1:NBASE-1
                P[pidx(INT11, i, j, k, ll, y[jb], n)] = value_from_string(fld[jb+1])
            end
        end
    end
end

function read_int22!(P, path, dna)
    init_tab!(P, INT22, 8, INF)
    f = parfile(path, "int22", dna)
    sq = (NBASE - 1)^2
    while (l = read_next_line(f)) !== nothing
        fld = tokens(l)
        length(fld) == 4 || die("split_expecting: found $(length(fld)) fields, expected 4")
        fld[2] == "X1" || die("read_int22: expecting 'X1'")
        fld[3] == "Y1" || die("read_int22: expecting 'Y1'")
        i = base_from_char(fld[1][1]); j = base_from_char(fld[4][1])
        fld = split_expecting(f, 4)
        fld[2] == "X2" || die("read_int22: expecting 'X2'")
        fld[3] == "Y2" || die("read_int22: expecting 'Y2'")
        k = base_from_char(fld[1][1]); ll = base_from_char(fld[4][1])
        y1 = [base_from_char(c[1]) for c in split_expecting(f, sq)]
        y2 = [base_from_char(c[1]) for c in split_expecting(f, sq)]
        for ib in 1:sq
            fld = split_expecting(f, sq + 1)
            m = base_from_char(fld[1][1]); o = base_from_char(fld[1][2])
            for jb in 1:sq
                P[pidx(INT22, i, j, k, ll, m, y1[jb], o, y2[jb])] = value_from_string(fld[jb+1])
            end
        end
    end
end

function read_int21!(P, path, dna)
    init_tab!(P, INT21, 7, INF)
    f = parfile(path, "int21", dna)
    while (l = read_next_line(f)) !== nothing
        occursin('X', l) || die("read_int21: expecting 'X'")
        fld = nextfields(f)
        length(fld) == 2 || die("read_int21: expecting two bases")
        i = base_from_char(fld[1][1]); n = base_from_char(fld[2][1])
        fld = nextfields(f)
        length(fld) == 2 || die("read_int21: expecting two bases")
        j = base_from_char(fld[1][1]); o = base_from_char(fld[2][1])
        fld = nextfields(f)
        length(fld) == 1 || die("read_int21: expecting one field")
        fld[1][1] == 'Y' || die("read_int21: expecting YB")
        m = base_from_char(fld[1][2])
        fld = nextfields(f)
        length(fld) == NBASE - 1 || die("read_int11: expecting $(NBASE-1) bases")
        y = [base_from_char(fld[ib][1]) for ib in 1:NBASE-1]
        for ib in 1:NBASE-1
            fld = nextfields(f)
            length(fld) == NBASE || die("read_int11: expecting $NBASE fields")
            k = base_from_char(fld[1][1])
            for jb in 1:NBASE-1
                P[pidx(INT21, i, j, k, y[jb], m, n, o)] = value_from_string(fld[jb+1])
            end
        end
    end
end

function param_read_from_text(path, dna)
    isdir(path) || die("param_read_from_text: cannot change directories to $path")
    P = zeros(Float32, PSIZE)
    P[O_DNA+1] = reinterpret(Float32, Int32(dna))
    P[O_ENTH+1] = reinterpret(Float32, Int32(0))
    for (name, base) in (("coaxial", T_COAXIAL), ("coaxstack", T_COAXSTACK), ("stack", T_STACK), ("tstack", T_TSTACK),
                         ("tstackcoax", T_TSTACKCOAX), ("tstackh", T_TSTACKH), ("tstacki", T_TSTACKI),
                         ("tstacki1n", T_TSTACKI1N), ("tstacki23", T_TSTACKI23), ("tstackm", T_TSTACKM))
        read_stack!(P, path, name, base, dna)
    end
    read_loop!(P, path, dna)
    read_miscloop!(P, path, dna)
    read_small_loop!(P, path, dna, "triloop", NTRI, TRI, 5)
    read_small_loop!(P, path, dna, "tloop", NTL, TL, 6)
    read_small_loop!(P, path, dna, "hexaloop", NHEXA, HEXA, 8)
    read_dangle!(P, path, dna)
    read_int11!(P, path, dna)
    read_int22!(P, path, dna)
    read_int21!(P, path, dna)
    return P
end

# param_read_from_binary: the float check value 1.23456f never equals the
# double CHK in the -DFLOAT build, so every file is rejected, as in CUDA
function param_read_from_binary(fn)
    isfile(fn) || die("safe_fopen: could not open file '$fn'")
    die("param_read_from_binary: $fn: wrong format")
end

############################ main ############################

const USAGE = """Usage: %s [options] <sequence, or file containing one>

options:
-h:        show this message
-b <file>: read parameters from <file>, in native binary format
-d:        use DNA parameters
-t <file>: write probability matrix as text to <file>
-l <file>: write -log10 probabilities as text to <file>
-p <file>: write ProbKnot structure in ct format to <file>
-m <length>: set minimum helix length for ProbKnot
             (default: 3 base pairs)
-v:        show arrays

If none of -t, -l, -p, or -v is chosen,
writes ProbKnot structure in ct format to stdout
"""

function main(args)
    cmd = "main.jl"
    usage() = die(replace(USAGE, "%s" => cmd))
    use_dna = false
    min_helix_length = 3
    verbose = false
    neg_log10_fn = text_matrix_fn = probknot_fn = binary_fn = nothing
    pos = String[]
    # getopt "hb:dt:l:p:m:v" with GNU argument permutation
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--"
            append!(pos, args[k+1:end])
            break
        elseif startswith(a, "-") && length(a) >= 2
            q = 2
            while q <= length(a)
                o = a[q]
                if o in "btlpm"
                    if q < length(a)
                        optarg = a[q+1:end]
                    else
                        k += 1
                        k > length(args) && usage()
                        optarg = args[k]
                    end
                    o == 'b' && (binary_fn = optarg)
                    o == 't' && (text_matrix_fn = optarg)
                    o == 'l' && (neg_log10_fn = optarg)
                    o == 'p' && (probknot_fn = optarg)
                    o == 'm' && (min_helix_length = (m = match(r"^\s*[+-]?\d+", optarg); m === nothing ? 0 : parse(Int, m.match)))
                    break
                elseif o == 'd'
                    use_dna = true
                elseif o == 'v'
                    verbose = true
                else
                    usage()   # also -h
                end
                q += 1
            end
        else
            push!(pos, a)
        end
        k += 1
    end
    isempty(pos) && usage()

    seq = sequence(pos[1])
    if binary_fn !== nothing
        param_read_from_binary(binary_fn)
    end
    path = get(ENV, "DATAPATH", nothing)
    path === nothing && die("$cmd: need to set environment variable \$DATAPATH")
    P = param_read_from_text(path, use_dna)

    # JIT warm-up on a short prefix (output suppressed)
    w = seq[1:min(length(seq), 24)]
    prna_new(w, P, generate_bcp(w); quiet = true)

    p = prna_new(seq, P, generate_bcp(seq))

    neg_log10_fn !== nothing && prna_write_neg_log10_probabilities(p, neg_log10_fn)
    text_matrix_fn !== nothing && prna_write_probability_matrix(p, text_matrix_fn)
    probknot_fn !== nothing && prna_write_probknot(p, probknot_fn, seq, min_helix_length)
    verbose && prna_show(p)
    if neg_log10_fn === nothing && text_matrix_fn === nothing && probknot_fn === nothing && !verbose
        prna_write_probknot(p, nothing, seq, min_helix_length)
    end
end

main(ARGS)
