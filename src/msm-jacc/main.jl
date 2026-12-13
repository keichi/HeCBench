# msm: Pippenger multi-scalar multiplication on BLS12-381 G1 (sppark's mult_pippenger).
# Ported from msm-cuda (no -omp). Usage: main.jl <repeat> [log2 of the number of points]
# Field elements are NTuple{6,UInt64} in Montgomery form; 64x64->128 products via widemul.
# The scan and the two jac_t tree reductions keep CUDA's block structure with JACC.shared.
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kScalarBits = 255
const kBlock = 128
const kMaxWins = 26
const kScan = 1024
const kSeg = 32
const kMerge = 64
const kDefaultLog = 20
const kN0 = 0x89f3fffcfffcfffd

const Fp = NTuple{6,UInt64}
const Scalar = NTuple{4,UInt64}

const P = (0xb9feffffffffaaab, 0x1eabfffeb153ffff, 0x6730d2a0f6b0f624,
           0x64774b84f38512bf, 0x4b1ba7b6434bacd7, 0x1a0111ea397fe69a)
const Z6 = (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))

struct Pt
    x::Fp
    y::Fp
end

struct Jac
    x::Fp
    y::Fp
    z::Fp
end

struct Sched
    wbits::Int32
    nwins::Int32
    max_digit::Int32
    nbins::Int32
end

# a * b + c + d, which always fits in two words.
@inline function mac(a::UInt64, b::UInt64, c::UInt64, d::UInt64)
    p = widemul(a, b) + UInt128(c) + UInt128(d)
    return p % UInt64, (p >> 64) % UInt64
end

@inline function add3(a::UInt64, b::UInt64, c::UInt64)
    s = UInt128(a) + UInt128(b) + UInt128(c)
    return s % UInt64, (s >> 64) % UInt64
end

@inline fp_from_u64(x::UInt64) = (x, UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))
@inline fp_is0(a::Fp) = a == Z6

@inline function fp_ge_p(a::Fp)
    @nexprs 6 k -> begin
        i = 7 - k
        a[i] > P[i] && return true
        a[i] < P[i] && return false
    end
    return true
end

@inline function fp_sub_p(a::Fp)
    br = UInt64(0)
    r = a
    @nexprs 6 i -> begin
        ai = a[i]
        pi_ = P[i]
        r = Base.setindex(r, ai - pi_ - br, i)
        br = (ai < pi_) || (br != 0 && ai == pi_) ? UInt64(1) : UInt64(0)
    end
    return r
end

@inline function fadd(a::Fp, b::Fp)
    r = Z6
    c = UInt64(0)
    @nexprs 6 i -> begin
        lo, c = add3(a[i], b[i], c)
        r = Base.setindex(r, lo, i)
    end
    if c != 0 || fp_ge_p(r)
        r = fp_sub_p(r)
    end
    return r
end

@inline function fsub(a::Fp, b::Fp)
    r = Z6
    br = UInt64(0)
    @nexprs 6 i -> begin
        ai = a[i]
        bi = b[i]
        r = Base.setindex(r, ai - bi - br, i)
        br = (ai < bi) || (br != 0 && ai == bi) ? UInt64(1) : UInt64(0)
    end
    if br != 0
        c = UInt64(0)
        @nexprs 6 i -> begin
            lo, c = add3(r[i], P[i], c)
            r = Base.setindex(r, lo, i)
        end
    end
    return r
end

@inline fneg(a::Fp) = fp_is0(a) ? a : fsub(Z6, a)

# CIOS Montgomery multiply (CUDA marks it noinline on the device).
@noinline function fmul(a::Fp, b::Fp)
    t = Z6
    @nexprs 6 i -> begin
        bi = b[i]
        t1, A = mac(a[1], bi, t[1], UInt64(0))
        t = Base.setindex(t, t1, 1)
        m = t1 * kN0
        _, C = mac(m, P[1], t1, UInt64(0))
        @nexprs 5 jj -> begin
            tj, A = mac(a[jj + 1], bi, t[jj + 1], A)
            t = Base.setindex(t, tj, jj + 1)
            tm, C = mac(m, P[jj + 1], tj, C)
            t = Base.setindex(t, tm, jj)
        end
        t = Base.setindex(t, C + A, 6)
    end
    if fp_ge_p(t)
        t = fp_sub_p(t)
    end
    return t
end

const R2 = (0xf4df1f341c341746, 0x0a76e6a609d104f1, 0x8de5476c4c95b6d5,
            0x67eb88a9939d83c0, 0x9a793e85b519952d, 0x11988fe592cae3aa)
const MONT_ONE = (0x760900000002fffd, 0xebf4000bc40c0002, 0x5f48985753c758ba,
                  0x77ce585370525745, 0x5c071a97a256ec6d, 0x15f65ec3fa80e493)
const GEN_X = (0xfb3af00adb22c6bb, 0x6c55e83ff97a1aef, 0xa14e3a3f171bac58,
               0xc3688c4f9774b905, 0x2695638c4fa9ac0f, 0x17f1d3a73197d794)
const GEN_Y = (0x0caa232946c5e7e1, 0xd03cc744a2888ae4, 0x00db18cb2c04b3ed,
               0xfcf5e095d5d00af6, 0xa09e30ed741d8ae4, 0x08b3f481e3aaa0f1)

to_mont(a::Fp) = fmul(a, R2)
from_mont(a::Fp) = fmul(a, fp_from_u64(UInt64(1)))

# Same rule as msm_t::msm_t in sppark's pippenger.cuh.
function choose_wbits(npoints::UInt32)
    n = (npoints + UInt32(31)) & ~UInt32(31)
    if n > 192
        m = n + n ÷ UInt32(2)
        lg = 0
        while (m >>= 1) != 0
            lg += 1
        end
        return clamp(lg - 8, 10, 18)
    end
    return n != 0 ? 10 : 17
end

choose_nwins(wbits) = (kScalarBits - 1) ÷ wbits + 1

function choose_max_digit(wbits)
    last = kScalarBits % wbits
    last == 0 && return 1 << wbits
    return 1 << (wbits - 1)
end

function choose_sched(npoints::UInt32)
    w = choose_wbits(npoints)
    md = choose_max_digit(w)
    return Sched(w, choose_nwins(w), md, md + 1)
end

# One step of scalar_windows: digit i (0-based) given the running state (done, carry).
@inline function window_step(s::Scalar, done::Int32, carry::Int32, wbits::Int32)
    base = Int32(1) << wbits
    half = base >> 1
    n = wbits
    if done >= kScalarBits
        n = Int32(0)
    elseif done + n > kScalarBits
        n = Int32(kScalarBits) - done
    end
    bits = UInt32(0)
    if n != 0
        limb = done >> 6
        sh = done & Int32(63)
        @inbounds v = s[limb + 1] >> sh
        if sh + n > 64 && limb + 1 < 4
            @inbounds v |= s[limb + 2] << ((64 - sh) & 63)
        end
        mask = n == 64 ? ~UInt64(0) : ((UInt64(1) << n) - UInt64(1))
        bits = (v & mask) % UInt32
        done += n
    end
    bits += carry % UInt32
    if done < kScalarBits && reinterpret(Int32, bits) > half
        return reinterpret(Int32, bits) - base, done, Int32(1)
    else
        return reinterpret(Int32, bits), done, Int32(0)
    end
end

function scalar_windows(s::Scalar, wbits::Integer, nwins::Integer)
    d = zeros(Int32, nwins)
    done = Int32(0)
    carry = Int32(0)
    for i in 1:nwins
        d[i], done, carry = window_step(s, done, carry, Int32(wbits))
    end
    return d
end

@inline jinf() = Jac(Z6, MONT_ONE, Z6)
@inline j_is_inf(p::Jac) = fp_is0(p.z)
@inline jfrom(p::Pt) = Jac(p.x, p.y, MONT_ONE)

# Jacobian doubling for a = 0 (BLS12-381 G1).
@inline function jdbl(p::Jac)
    (j_is_inf(p) || fp_is0(p.y)) && return jinf()
    A = fmul(p.x, p.x)
    B = fmul(p.y, p.y)
    C = fmul(B, B)
    xb = fadd(p.x, B)
    D = fsub(fmul(xb, xb), fadd(A, C))
    D = fadd(D, D)
    E = fadd(A, fadd(A, A))
    F = fmul(E, E)
    X3 = fsub(F, fadd(D, D))
    C8 = fadd(C, C)
    C8 = fadd(C8, C8)
    C8 = fadd(C8, C8)
    Y3 = fsub(fmul(E, fsub(D, X3)), C8)
    Z3 = fmul(fadd(p.y, p.y), p.z)
    return Jac(X3, Y3, Z3)
end

@inline function jadd(p::Jac, q::Jac)
    j_is_inf(p) && return q
    j_is_inf(q) && return p
    Z1Z1 = fmul(p.z, p.z)
    Z2Z2 = fmul(q.z, q.z)
    U1 = fmul(p.x, Z2Z2)
    U2 = fmul(q.x, Z1Z1)
    S1 = fmul(fmul(p.y, q.z), Z2Z2)
    S2 = fmul(fmul(q.y, p.z), Z1Z1)
    H = fsub(U2, U1)
    r = fadd(fsub(S2, S1), fsub(S2, S1))
    if fp_is0(H)
        return fp_is0(r) ? jdbl(p) : jinf()
    end
    HH = fmul(H, H)
    I = fadd(HH, HH)
    I = fadd(I, I)
    J = fmul(H, I)
    V = fmul(U1, I)
    X3 = fsub(fmul(r, r), fadd(J, fadd(V, V)))
    Y3 = fsub(fmul(r, fsub(V, X3)), fmul(fadd(S1, S1), J))
    zz = fmul(fadd(p.z, q.z), fadd(p.z, q.z))
    Z3 = fmul(fsub(zz, fadd(Z1Z1, Z2Z2)), H)
    return Jac(X3, Y3, Z3)
end

# Jacobian plus affine (madd-2007-bl).
@inline function jadd_mixed(p::Jac, q::Pt)
    j_is_inf(p) && return jfrom(q)
    Z1Z1 = fmul(p.z, p.z)
    U2 = fmul(q.x, Z1Z1)
    S2 = fmul(fmul(q.y, p.z), Z1Z1)
    H = fsub(U2, p.x)
    r = fadd(fsub(S2, p.y), fsub(S2, p.y))
    if fp_is0(H)
        return fp_is0(r) ? jdbl(p) : jinf()
    end
    HH = fmul(H, H)
    I = fadd(HH, HH)
    I = fadd(I, I)
    J = fmul(H, I)
    V = fmul(p.x, I)
    X3 = fsub(fmul(r, r), fadd(J, fadd(V, V)))
    Y3 = fsub(fmul(r, fsub(V, X3)), fmul(fadd(p.y, p.y), J))
    zh = fadd(p.z, H)
    Z3 = fsub(fmul(zh, zh), fadd(Z1Z1, HH))
    return Jac(X3, Y3, Z3)
end

@inline function jmul(p::Jac, k::UInt32)
    r = jinf()
    for b in 31:-1:0
        r = jdbl(r)
        if (k >> b) & UInt32(1) != 0
            r = jadd(r, p)
        end
    end
    return r
end

function fold_windows(wins::Vector{Jac}, nwins, wbits)
    r = wins[nwins]
    for w in nwins-1:-1:1
        for _ in 1:wbits
            r = jdbl(r)
        end
        r = jadd(r, wins[w])
    end
    return r
end

# ---------------------------------------------------------------- kernels

@inline function breakdown(i, digits, scalars, n::Int32, wbits::Int32, nwins::Int32)
    @inbounds s = scalars[i]
    done = Int32(0)
    carry = Int32(0)
    for w in Int32(0):nwins-Int32(1)
        d, done, carry = window_step(s, done, carry, wbits)
        @inbounds digits[w * n + i] = d
    end
    return nothing
end

@inline function histogram(i, digits, counts, n::Int32, nwins::Int32, nbins::Int32)
    for w in Int32(0):nwins-Int32(1)
        @inbounds dig = digits[w * n + i]
        dig == 0 && continue
        k = dig < 0 ? -dig : dig
        @inbounds JACC.@atomic :monotonic counts[w * nbins + k + Int32(1)] += UInt32(1)
    end
    return nothing
end

@inline function block_exclusive(sm, tid::Int32, loc::UInt32)
    JACC.sync_workgroup()
    @inbounds sm[tid + 1] = loc
    JACC.sync_workgroup()
    off = Int32(1)
    while off < kScan
        @inbounds v = tid >= off ? sm[tid - off + 1] : UInt32(0)
        JACC.sync_workgroup()
        @inbounds sm[tid + 1] += v
        JACC.sync_workgroup()
        off <<= 1
    end
    @inbounds return sm[tid + 1] - loc
end

@inline segs_of(c::UInt32) = (c + UInt32(kSeg - 1)) ÷ UInt32(kSeg)

@inline function exclusive_scan(i, counts, offsets, cursor, seg_off, nsegs, n::Int32, tmpl)
    sm = shared_inline(tmpl)
    tid = Int32(i) - Int32(1)
    len = (n + Int32(kScan - 1)) ÷ Int32(kScan)
    lo = tid * len
    hi = min(lo + len, n)
    pts = UInt32(0)
    segs = UInt32(0)
    for k in lo+Int32(1):hi
        @inbounds c = counts[k]
        pts += c
        segs += segs_of(c)
    end
    p = block_exclusive(sm, tid, pts)
    q = block_exclusive(sm, tid, segs)
    for k in lo+Int32(1):hi
        @inbounds c = counts[k]
        @inbounds offsets[k] = p
        @inbounds cursor[k] = p
        @inbounds seg_off[k] = q
        p += c
        q += segs_of(c)
    end
    if tid == kScan - 1
        @inbounds nsegs[1] = q
    end
    return nothing
end

@inline function scatter(i, digits, cursor, indices, n::Int32, nwins::Int32, nbins::Int32)
    for w in Int32(0):nwins-Int32(1)
        @inbounds dig = digits[w * n + i]
        dig == 0 && continue
        k = dig < 0 ? -dig : dig
        packed = UInt32(i - 1)
        dig < 0 && (packed |= 0x80000000)
        @inbounds pos = (JACC.@atomic :monotonic cursor[w * nbins + k + Int32(1)] += UInt32(1)) - UInt32(1)
        @inbounds indices[pos + 1] = packed
    end
    return nothing
end

# The bucket of a segment is the last one whose first segment is not past it.
@inline function bucket_sum(i, indices, offsets, counts, seg_off, nsegs, points, partials,
                            nslots::Int32)
    seg = UInt32(i - 1)
    @inbounds seg >= nsegs[1] && return nothing
    lo = Int32(0)
    hi = nslots - Int32(1)
    while lo < hi
        mid = (lo + hi + Int32(1)) >> 1
        @inbounds if seg_off[mid + 1] <= seg
            lo = mid
        else
            hi = mid - Int32(1)
        end
    end
    @inbounds first = offsets[lo + 1] + (seg - seg_off[lo + 1]) * UInt32(kSeg)
    @inbounds stop = offsets[lo + 1] + counts[lo + 1]
    last = min(first + UInt32(kSeg), stop)
    acc = jinf()
    j = first
    while j < last
        @inbounds packed = indices[j + 1]
        @inbounds p = points[(packed & 0x7fffffff) + 1]
        if packed & 0x80000000 != 0
            p = Pt(p.x, fneg(p.y))
        end
        acc = jadd_mixed(acc, p)
        j += UInt32(1)
    end
    @inbounds partials[seg + 1] = acc
    return nothing
end

@inline function bucket_merge(i, partials, counts, seg_off, buckets, nslots::Int32)
    i > nslots && return nothing
    @inbounds nseg = segs_of(counts[i])
    nseg > kMerge && return nothing
    acc = jinf()
    @inbounds base = seg_off[i]
    j = UInt32(0)
    while j < nseg
        @inbounds acc = jadd(acc, partials[base + j + 1])
        j += UInt32(1)
    end
    @inbounds buckets[i] = acc
    return nothing
end

# Shared tree over kBlock jac_t values, strides 64..1, as CUDA's loop.
@inline function block_tree(sm, tid::Int32, v::Jac)
    @inbounds sm[tid + 1] = v
    JACC.sync_workgroup()
    off = Int32(kBlock >> 1)
    while off > 0
        if tid < off
            @inbounds sm[tid + 1] = jadd(sm[tid + 1], sm[tid + off + 1])
        end
        JACC.sync_workgroup()
        off >>= 1
    end
    @inbounds return sm[1]
end

@inline function bucket_merge_wide(i, partials, counts, seg_off, buckets, tmpl)
    slot = (Int32(i) - Int32(1)) ÷ Int32(kBlock) + Int32(1)
    tid = (Int32(i) - Int32(1)) % Int32(kBlock)
    @inbounds nseg = segs_of(counts[slot])
    nseg <= kMerge && return nothing  # block-uniform: no work item reaches the barriers
    sm = reinterpret(Jac, shared_inline(tmpl))
    acc = jinf()
    @inbounds base = seg_off[slot]
    j = UInt32(tid)
    while j < nseg
        @inbounds acc = jadd(acc, partials[base + j + 1])
        j += UInt32(kBlock)
    end
    r = block_tree(sm, tid, acc)
    if tid == 0
        @inbounds buckets[slot] = r
    end
    return nothing
end

# Thread t owns buckets lo..hi. Its running sum weights them 1..(hi-lo+1),
# so it adds (lo-1) times their plain sum to get the true weights.
@inline function integrate(i, buckets, wins, nbins::Int32, max_digit::Int32, tmpl)
    sm = reinterpret(Jac, shared_inline(tmpl))
    w = (Int32(i) - Int32(1)) ÷ Int32(kBlock)
    tid = (Int32(i) - Int32(1)) % Int32(kBlock)
    len = (max_digit + Int32(kBlock - 1)) ÷ Int32(kBlock)
    lo = tid * len + Int32(1)
    hi = min(lo + len - Int32(1), max_digit)
    acc = jinf()
    sum = jinf()
    k = hi
    while k >= lo
        @inbounds acc = jadd(acc, buckets[w * nbins + k + 1])
        sum = jadd(sum, acc)
        k -= Int32(1)
    end
    if lo > 1
        sum = jadd(sum, jmul(acc, UInt32(lo - 1)))
    end
    r = block_tree(sm, tid, sum)
    if tid == 0
        @inbounds wins[w + 1] = r
    end
    return nothing
end

max_segments(n, s::Sched) = Int(s.nwins) * Int(s.nbins) + Int(s.nwins) * Int(n) ÷ kSeg
div_up(n, b) = (Int(n) + b - 1) ÷ b

struct Bufs{A,B,C,D,E,F}
    digits::A
    scalars::B
    points::C
    counts::D
    offsets::D
    cursor::D
    seg_off::D
    nsegs::D
    indices::D
    partials::E
    buckets::E
    wins::E
    h_wins::F
end

const JAC_U64 = sizeof(Jac) ÷ 8

function launch(b::Bufs, n::Int32, s::Sched)
    blocks = div_up(n, kBlock)
    nslots = s.nwins * s.nbins
    JACC.parallel_for(range = Int(n), f = breakdown, sync = false, shmem_size = 0,
                      args = (b.digits, b.scalars, n, s.wbits, s.nwins))
    fill!(b.counts, UInt32(0))
    JACC.parallel_for(range = Int(n), f = histogram, sync = false, shmem_size = 0,
                      args = (b.digits, b.counts, n, s.nwins, s.nbins))
    JACC.parallel_for(range = kScan, f = exclusive_scan, sync = false, threads = kScan,
                      shmem_size = kScan * 4,
                      args = (b.counts, b.offsets, b.cursor, b.seg_off, b.nsegs, nslots,
                              SharedZeros{UInt32,kScan}()))
    JACC.parallel_for(range = Int(n), f = scatter, sync = false, shmem_size = 0,
                      args = (b.digits, b.cursor, b.indices, n, s.nwins, s.nbins))
    JACC.parallel_for(range = div_up(max_segments(n, s), kBlock) * kBlock, f = bucket_sum,
                      sync = false, threads = kBlock, shmem_size = 0,
                      args = (b.indices, b.offsets, b.counts, b.seg_off, b.nsegs, b.points,
                              b.partials, nslots))
    JACC.parallel_for(range = div_up(nslots, kBlock) * kBlock, f = bucket_merge, sync = false,
                      threads = kBlock, shmem_size = 0,
                      args = (b.partials, b.counts, b.seg_off, b.buckets, nslots))
    tmpl = SharedZeros{UInt64,kBlock * JAC_U64}()
    JACC.parallel_for(range = Int(nslots) * kBlock, f = bucket_merge_wide, sync = false,
                      threads = kBlock, shmem_size = sizeof(Jac) * kBlock,
                      args = (b.partials, b.counts, b.seg_off, b.buckets, tmpl))
    JACC.parallel_for(range = Int(s.nwins) * kBlock, f = integrate, sync = false,
                      threads = kBlock, shmem_size = sizeof(Jac) * kBlock,
                      args = (b.buckets, b.wins, s.nbins, s.max_digit, tmpl))
    copyto!(b.h_wins, 1, b.wins, 1, s.nwins)
    return fold_windows(b.h_wins, s.nwins, s.wbits)
end

# ---------------------------------------------------------------- host reference

struct Aff
    x::Fp
    y::Fp
    inf::Bool
end

aff_inf() = Aff(Z6, Z6, true)

nmul(a::Fp, b::Fp) = from_mont(fmul(to_mont(a), to_mont(b)))

# a^(p-2) mod p, with the exponentiation done in Montgomery form.
function ninv(a::Fp)
    e = (P[1] - 2, P[2], P[3], P[4], P[5], P[6])
    base = to_mont(a)
    r = MONT_ONE
    for i in 6:-1:1, b in 63:-1:0
        r = fmul(r, r)
        if (e[i] >> b) & 1 != 0
            r = fmul(r, base)
        end
    end
    return from_mont(r)
end

function jac_to_aff(p::Jac)
    j_is_inf(p) && return aff_inf()
    iz = ninv(from_mont(p.z))
    iz2 = nmul(iz, iz)
    return Aff(nmul(from_mont(p.x), iz2), nmul(nmul(from_mont(p.y), iz), iz2), false)
end

function aff_equal(a::Aff, j::Jac)
    b = jac_to_aff(j)
    (a.inf || b.inf) && return a.inf && b.inf
    return a.x == b.x && a.y == b.y
end

jac_equal(a::Jac, b::Jac) = aff_equal(jac_to_aff(a), b)

function print_aff(tag, a::Aff)
    @printf("%s inf=%d", tag, a.inf ? 1 : 0)
    if !a.inf
        print(" x")
        for v in a.x
            @printf(" %016x", v)
        end
        print(" y")
        for v in a.y
            @printf(" %016x", v)
        end
    end
    println()
end

function aadd(p::Aff, q::Aff)
    p.inf && return q
    q.inf && return p
    if p.x == q.x
        (p.y != q.y || fp_is0(p.y)) && return aff_inf()
        lam = nmul(nmul(fp_from_u64(UInt64(3)), nmul(p.x, p.x)), ninv(fadd(p.y, p.y)))
        x3 = fsub(nmul(lam, lam), fadd(p.x, p.x))
        y3 = fsub(nmul(lam, fsub(p.x, x3)), p.y)
        return Aff(x3, y3, false)
    end
    lam = nmul(fsub(q.y, p.y), ninv(fsub(q.x, p.x)))
    x3 = fsub(fsub(nmul(lam, lam), p.x), q.x)
    y3 = fsub(nmul(lam, fsub(p.x, x3)), p.y)
    return Aff(x3, y3, false)
end

function amul(p::Aff, k::Scalar)
    r = aff_inf()
    for bit in kScalarBits-1:-1:0
        r.inf || (r = aadd(r, r))
        if (k[(bit >> 6) + 1] >> (bit & 63)) & 1 != 0
            r = aadd(r, p)
        end
    end
    return r
end

function on_curve(p::Pt)
    four = to_mont(fp_from_u64(UInt64(4)))
    y2 = fmul(p.y, p.y)
    x3 = fmul(fmul(p.x, p.x), p.x)
    return y2 == fadd(x3, four)
end

# P_i = (i+1) * G, scalars uniform in [0, 2^255). The Jacobian z of
# every point is inverted at once with Montgomery's trick.
function make_instance(n::Int, seed::UInt64)
    points = Vector{Pt}(undef, n)
    scalars = Vector{Scalar}(undef, n)
    g = Pt(to_mont(GEN_X), to_mont(GEN_Y))
    jp = Vector{Jac}(undef, n)
    prefix = Vector{Fp}(undef, n)
    p = jfrom(g)
    run = MONT_ONE
    for i in 1:n
        jp[i] = p
        prefix[i] = run
        run = fmul(run, p.z)
        p = jadd_mixed(p, g)
    end
    inv = to_mont(ninv(from_mont(run)))
    for i in n:-1:1
        iz = fmul(inv, prefix[i])
        inv = fmul(inv, jp[i].z)
        iz2 = fmul(iz, iz)
        points[i] = Pt(fmul(jp[i].x, iz2), fmul(fmul(jp[i].y, iz), iz2))
    end
    x = seed
    for i in 1:n
        x, v1 = splitmix(x)
        x, v2 = splitmix(x)
        x, v3 = splitmix(x)
        x, v4 = splitmix(x)
        scalars[i] = (v1, v2, v3, v4 & 0x7fffffffffffffff)
    end
    return points, scalars
end

function splitmix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    z = x
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return x, z ⊻ (z >> 31)
end

pcg_step(r::UInt64) = r * UInt64(6364136223846793005) + UInt64(1)

function reference_msm(points, scalars, n)
    sum = aff_inf()
    for i in 1:n
        p = Aff(from_mont(points[i].x), from_mont(points[i].y), false)
        sum = aadd(sum, amul(p, scalars[i]))
    end
    return sum
end

function scalar_bits(s::Scalar, pos, c)
    d = UInt32(0)
    b = 0
    while b < c && pos + b < kScalarBits
        d |= UInt32((s[((pos + b) >> 6) + 1] >> ((pos + b) & 63)) & 1) << b
        b += 1
    end
    return d
end

# Bucket sums of window w: independent across windows, so computed in parallel;
# the doublings and window adds below run serially in the original order.
function window_sum(points, scalars, n, w, c)
    buckets = fill(jinf(), 1 << c)
    for i in 1:n
        d = scalar_bits(scalars[i], w * c, c)
        if d != 0
            buckets[d + 1] = jadd_mixed(buckets[d + 1], points[i])
        end
    end
    acc = jinf()
    sum = jinf()
    for k in length(buckets):-1:2
        acc = jadd(acc, buckets[k])
        sum = jadd(sum, acc)
    end
    return sum
end

function pippenger_ref(points, scalars, n)
    lg = 0
    while (2 << lg) <= n
        lg += 1
    end
    c = clamp(lg - 3, 4, 16)
    nwins = (kScalarBits + c - 1) ÷ c
    sums = Vector{Jac}(undef, nwins)
    Threads.@threads :dynamic for w in 0:nwins-1
        sums[w + 1] = window_sum(points, scalars, n, w, c)
    end
    r = jinf()
    for w in nwins-1:-1:0
        for _ in 1:c
            r = jdbl(r)
        end
        r = jadd(r, sums[w + 1])
    end
    return r
end

function windows_reconstruct(s::Scalar, wbits)
    nw = choose_nwins(wbits)
    md = choose_max_digit(wbits)
    d = scalar_windows(s, wbits, nw)
    acc = zeros(UInt64, 5)
    for w in nw:-1:1
        (d[w] > md || d[w] < -md) && return false
        carry = UInt64(0)
        for i in 1:5
            cur = acc[i]
            acc[i] = (cur << wbits) | carry
            carry = cur >> (64 - wbits)
        end
        carry != 0 && return false
        if d[w] >= 0
            c = UInt64(reinterpret(UInt32, d[w]))
            i = 1
            while c != 0 && i <= 5
                sm = acc[i] + c
                c = sm < acc[i] ? UInt64(1) : UInt64(0)
                acc[i] = sm
                i += 1
            end
            c != 0 && return false
        else
            br = UInt64(reinterpret(UInt32, -d[w]))
            for i in 1:5
                ai = acc[i]
                acc[i] = ai - br
                br = ai < br ? UInt64(1) : UInt64(0)
                br == 0 && break
            end
            br != 0 && return false
        end
    end
    for i in 1:4
        acc[i] != s[i] && return false
    end
    return acc[5] == 0
end

function msm_self_test()
    n0p = widemul(P[1], kN0) % UInt64
    n0p != ~UInt64(0) && return false

    one = fp_from_u64(UInt64(1))
    two = fp_from_u64(UInt64(2))
    from_mont(to_mont(one)) == one || return false
    from_mont(to_mont(GEN_X)) == GEN_X || return false
    from_mont(to_mont(GEN_Y)) == GEN_Y || return false

    pm1 = Base.setindex(P, P[1] - 1, 1)
    from_mont(to_mont(pm1)) == pm1 || return false
    from_mont(fadd(to_mont(pm1), to_mont(two))) == one || return false
    nmul(pm1, pm1) == one || return false

    a = fp_from_u64(0x0123456789abcdef)
    b = fp_from_u64(0x0fedcba987654321)
    prod = from_mont(fmul(to_mont(a), to_mont(b)))
    (prod[1] != 0x22236d88fe5618cf || prod[2] != 0x00121fa00ad77d74) && return false
    for i in 3:6
        prod[i] != 0 && return false
    end
    sm = from_mont(fadd(to_mont(a), to_mont(b)))
    sm[1] != 0x1111111111111110 && return false
    for i in 2:6
        sm[i] != 0 && return false
    end

    y2 = nmul(GEN_Y, GEN_Y)
    x3 = nmul(nmul(GEN_X, GEN_X), GEN_X)
    y2 == fadd(x3, fp_from_u64(UInt64(4))) || return false

    (choose_wbits(UInt32(32)) != 10 || choose_wbits(UInt32(1) << 18) != 10 ||
     choose_wbits(UInt32(1) << 20) != 12 || choose_wbits(UInt32(1) << 23) != 15) && return false

    z4 = (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
    edges = [z4, Base.setindex(z4, UInt64(1), 1),
             (~UInt64(0), ~UInt64(0), ~UInt64(0), 0x7fffffffffffffff),
             Base.setindex(z4, UInt64(1023), 1)]
    rng = UInt64(0x1234)
    for w in (10, 12, 15, 17, 18)
        for e in 1:4
            windows_reconstruct(edges[e], w) || return false
        end
        for _ in 1:16
            r1 = pcg_step(rng)
            r2 = pcg_step(r1)
            r3 = pcg_step(r2)
            rng = pcg_step(r3)
            s = (r1, r2, r3, rng & 0x7fffffffffffffff)
            windows_reconstruct(s, w) || return false
        end
    end

    g = Aff(GEN_X, GEN_Y, false)
    two_g = aadd(g, g)
    three_g = aadd(two_g, g)
    gm = Pt(to_mont(GEN_X), to_mont(GEN_Y))
    J = jfrom(gm)
    aff_equal(two_g, jdbl(J)) || return false
    aff_equal(two_g, jadd(J, J)) || return false
    aff_equal(two_g, jadd_mixed(J, gm)) || return false
    aff_equal(three_g, jadd_mixed(jdbl(J), gm)) || return false
    aff_equal(three_g, jmul(J, UInt32(3))) || return false
    neg = Pt(gm.x, fneg(gm.y))
    j_is_inf(jadd(J, jfrom(neg))) || return false
    j_is_inf(jadd_mixed(J, neg)) || return false

    n = 6
    points, scalars = make_instance(n, UInt64(0x9e37))
    for i in 1:n
        on_curve(points[i]) || return false
    end
    aff_equal(three_g, jfrom(points[3])) || return false
    for k in 1:4
        scalars[k] = edges[k]
    end
    naive = reference_msm(points, scalars, n)
    return aff_equal(naive, pippenger_ref(points, scalars, n))
end

function run(lg::Int, repeat::Int)
    n = UInt32(1) << lg
    s = choose_sched(n)
    @printf("npoints %u\n", n)
    @printf("wbits %d\n", s.wbits)

    points, scalars = make_instance(Int(n), UInt64(0x1234))
    for i in 1:Int(n)
        if !on_curve(points[i])
            @printf("FAIL\npoint %u is not on the curve\n", i - 1)
            return 1
        end
    end
    ref = pippenger_ref(points, scalars, Int(n))

    nslots = Int(s.nwins) * Int(s.nbins)
    b = Bufs(JACC.array(Int32, Int(s.nwins) * Int(n)), JACC.array(scalars), JACC.array(points),
             JACC.array(UInt32, nslots), JACC.array(UInt32, nslots), JACC.array(UInt32, nslots),
             JACC.array(UInt32, nslots), JACC.array(UInt32, 1),
             JACC.array(UInt32, Int(s.nwins) * Int(n)),
             JACC.array(Jac, max_segments(n, s)), JACC.array(Jac, nslots),
             JACC.array(Jac, Int(s.nwins)), Vector{Jac}(undef, Int(s.nwins)))
    n32 = Int32(n)

    got = launch(b, n32, s)
    rc = 0
    if !jac_equal(ref, got)
        println("FAIL")
        print_aff("ref", jac_to_aff(ref))
        print_aff("got", jac_to_aff(got))
        rc = 1
    else
        println("PASS")
    end

    t = elapsed_ns() do
        for _ in 1:repeat
            launch(b, n32, s)
        end
    end
    @printf("Average execution time of the kernel: %f (us)\n\n", (t * 1e-3) / repeat)
    return rc
end

function main(args)
    if length(args) != 1 && length(args) != 2
        @printf("Usage: %s <repeat> [log2 of the number of points, default %d]\n",
                PROGRAM_FILE, kDefaultLog)
        return 1
    end
    repeat = parse(Int, args[1])
    lg = length(args) == 2 ? parse(Int, args[2]) : kDefaultLog
    if repeat <= 0
        println("repeat must be positive")
        return 1
    end
    if lg < 1 || lg > 24
        println("log2 of the number of points must be in [1, 24]")
        return 1
    end
    if !msm_self_test()
        println("FAIL\nself-test")
        return 1
    end
    return run(lg, repeat)
end

exit(main(ARGS))
