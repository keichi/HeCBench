# vdi: batched 128x128 SPD inverse with two epilogue products,
#   T = diag(alpha) * (I + A)^{-1},  J = B * (I + A)^{-1},
# checked against an fp64 general inverse (Frobenius relative error 1e-6).
# Ported from vdi-cuda. Both GPU paths are the same multi-launch JACC kernel
# pipeline (no shared memory, shuffles or vendor calls):
#   Cholesky of I+A in 8-column panels (diagonal block, panel rows, rank-8
#   trailing update: 3 launches per panel), Linv = L^{-1} one item per column,
#   inv = Linv^T Linv and J = B inv with 4x8 register tiles per item.
# "fused" flushes J's k-sum every 8 values like the fused kernel; "libraries"
# every 32 like the four-call path's 32-wide GEMM panels (cusolverDnSpotrfBatched,
# cublasStrsmBatched, cublasSgemmStridedBatched are not called: no batched
# generic calls exist, and a per-matrix cholesky!/ldiv!/mul! loop was far slower).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kDim = 128
const kFrames = 101
const kHeads = 7
const kDefaultTokens = 1008
const kWarmup = 10
const kRelTol = 1e-6
const kPanel = 8      # Cholesky panel width

const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)
logf(x::Float32) = ccall((:logf, libm), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, libm), Float32, (Float32,), x)
log1pf(x::Float32) = ccall((:log1pf, libm), Float32, (Float32,), x)

# ---------------------------------------------------------------------------
# Host workload (host_common.hpp)

mutable struct Rng
    s::UInt32
end
Rng(seed::Integer) = Rng(seed == 0 ? UInt32(1) : UInt32(seed))
function next!(g::Rng)
    x = g.s
    x ⊻= x << 13
    x ⊻= x >> 17
    x ⊻= x << 5
    g.s = x
    return x
end
u01(g::Rng) = Float32(next!(g) >> 8) * (1.0f0 / 16777216.0f0) + 1.0f-7
function normal(g::Rng)
    u1 = u01(g)
    u2 = u01(g)
    return sqrt(-2.0f0 * logf(u1)) * cosf(6.28318530718f0 * u2)
end

function sigmoid(x::Float32)
    x >= 0.0f0 && return 1.0f0 / (1.0f0 + expf(-x))
    e = expf(x)
    return e / (1.0f0 + e)
end
silu(x::Float32) = x * sigmoid(x)
function softplus(x::Float32)
    x > 20.0f0 && return x
    x < -20.0f0 && return expf(x)
    return log1pf(expf(x))
end

function generate_inputs!(A, B, alpha, nmat, heads, tokens, beta_scale::Float32)
    d = kDim
    a_log = Vector{Float32}(undef, heads)
    head_rng = Rng(1)
    for h in 1:heads
        a_log[h] = normal(head_rng)
    end
    Threads.@threads :dynamic for index in 0:nmat-1
        frame = index ÷ heads
        head = index % heads
        rng = Rng(0x9E3779B9 ⊻ (UInt32(index) * 0x85EBCA6B))
        K = Vector{Float32}(undef, tokens * d)
        V = Vector{Float32}(undef, tokens * d)
        beta = Vector{Float32}(undef, tokens)
        for t in 0:tokens-1
            ss = 0.0f0
            for j in 1:d
                x = silu(normal(rng))
                K[t*d+j] = x
                ss += x * x
            end
            inv = 1.0f0 / sqrt(ss)
            for j in 1:d
                K[t*d+j] *= inv
            end
            for j in 1:d
                V[t*d+j] = silu(normal(rng))
            end
            beta[t+1] = sigmoid(normal(rng)) * beta_scale
        end
        ao = index * d
        for j in 1:d
            if frame == 0
                alpha[ao+j] = 1.0f0
            else
                alpha[ao+j] = expf(-expf(a_log[head+1]) * softplus(normal(rng)))
            end
        end
        mo = index * d * d
        fill!(view(A, mo+1:mo+d*d), 0.0f0)
        fill!(view(B, mo+1:mo+d*d), 0.0f0)
        @inbounds for t in 0:tokens-1
            bt = beta[t+1]
            for i in 0:d-1
                ki = bt * K[t*d+i+1]
                vi = bt * V[t*d+i+1]
                @simd for j in 1:d
                    A[mo+i*d+j] += ki * K[t*d+j]
                    B[mo+i*d+j] += vi * K[t*d+j]
                end
            end
        end
        for i in 0:d-1, j in 0:i-1
            s = 0.5f0 * (A[mo+i*d+j+1] + A[mo+j*d+i+1])
            A[mo+i*d+j+1] = s
            A[mo+j*d+i+1] = s
        end
    end
end

function tri_row(t)
    r = trunc(Int, (-1.0 + sqrt(1.0 + 8.0 * Float64(t))) * 0.5)
    r * (r + 1) ÷ 2 > t && (r -= 1)
    (r + 1) * (r + 2) ÷ 2 <= t && (r += 1)
    return r
end

# ---------------------------------------------------------------------------
# CPU references (reference.h), row-major, 0-based offsets into flat arrays

function cholesky_lower!(L, A, a0, n)
    T = eltype(L)
    fill!(L, zero(T))
    for k in 0:n-1
        sum = A[a0+k*n+k+1] + one(T)
        for j in 0:k-1
            sum -= L[k*n+j+1] * L[k*n+j+1]
        end
        L[k*n+k+1] = sqrt(sum)
        for i in k+1:n-1
            s = A[a0+i*n+k+1]
            for j in 0:k-1
                s -= L[i*n+j+1] * L[k*n+j+1]
            end
            L[i*n+k+1] = s / L[k*n+k+1]
        end
    end
end

function solve_triangular_lower!(X, L, Bm, n)
    for c in 0:n-1, i in 0:n-1
        s = Bm[i*n+c+1]
        for j in 0:i-1
            s -= L[i*n+j+1] * X[j*n+c+1]
        end
        X[i*n+c+1] = s / L[i*n+i+1]
    end
end

@inline function dot_panels(x, xo, xs, y, yo, ys, b, e)
    acc = zero(eltype(x))
    k = b
    @inbounds while k + 7 < e
        s0 = x[xo+k*xs+1] * y[yo+k*ys+1]
        s1 = x[xo+(k+1)*xs+1] * y[yo+(k+1)*ys+1]
        s2 = x[xo+(k+2)*xs+1] * y[yo+(k+2)*ys+1]
        s3 = x[xo+(k+3)*xs+1] * y[yo+(k+3)*ys+1]
        s4 = x[xo+(k+4)*xs+1] * y[yo+(k+4)*ys+1]
        s5 = x[xo+(k+5)*xs+1] * y[yo+(k+5)*ys+1]
        s6 = x[xo+(k+6)*xs+1] * y[yo+(k+6)*ys+1]
        s7 = x[xo+(k+7)*xs+1] * y[yo+(k+7)*ys+1]
        acc += (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
        k += 8
    end
    @inbounds while k < e
        acc += x[xo+k*xs+1] * y[yo+k*ys+1]
        k += 1
    end
    return acc
end

function gemm_lt_l!(Inv, Linv, n)
    for r in 0:n-1, c in 0:n-1
        k0 = max(r, c)
        Inv[r*n+c+1] = dot_panels(Linv, r, n, Linv, c, n, k0, n)
    end
end

function apply_epilogue!(Tout, Jout, o, B, alpha, ao, Inv, n)
    for r in 0:n-1
        ar = alpha[ao+r+1]
        for c in 0:n-1
            Tout[o+r*n+c+1] = ar * Inv[r*n+c+1]
            Jout[o+r*n+c+1] = dot_panels(B, o + r * n, 1, Inv, c, n, 0, n)
        end
    end
end

function today_reference!(Tout, Jout, o, A, B, alpha, ao, n)
    T = eltype(A)
    L = Vector{T}(undef, n * n); Eye = zeros(T, n * n)
    Linv = Vector{T}(undef, n * n); Inv = Vector{T}(undef, n * n)
    for i in 0:n-1
        Eye[i*n+i+1] = one(T)
    end
    cholesky_lower!(L, A, o, n)
    solve_triangular_lower!(Linv, L, Eye, n)
    gemm_lt_l!(Inv, Linv, n)
    apply_epilogue!(Tout, Jout, o, B, alpha, ao, Inv, n)
end

function today_batch!(Tout, Jout, A, B, alpha, nmat, n)
    Threads.@threads :dynamic for m in 0:nmat-1
        today_reference!(Tout, Jout, m * n * n, A, B, alpha, m * n, n)
    end
end

function invert_gauss(M, n)
    a = zeros(Float64, n * 2 * n)
    for i in 0:n-1
        for j in 0:n-1
            a[i*2*n+j+1] = M[i*n+j+1]
        end
        a[i*2*n+n+i+1] = 1.0
    end
    for k in 0:n-1
        piv = k
        for i in k+1:n-1
            abs(a[i*2*n+k+1]) > abs(a[piv*2*n+k+1]) && (piv = i)
        end
        abs(a[piv*2*n+k+1]) < 1e-18 && return nothing
        if piv != k
            for j in k:2*n-1
                a[k*2*n+j+1], a[piv*2*n+j+1] = a[piv*2*n+j+1], a[k*2*n+j+1]
            end
        end
        diag = a[k*2*n+k+1]
        for j in k:2*n-1
            a[k*2*n+j+1] /= diag
        end
        for i in 0:n-1
            i == k && continue
            f = a[i*2*n+k+1]
            @inbounds for j in k:2*n-1
                a[i*2*n+j+1] -= f * a[k*2*n+j+1]
            end
        end
    end
    inv = Vector{Float64}(undef, n * n)
    for i in 0:n-1, j in 0:n-1
        inv[i*n+j+1] = a[i*2*n+n+j+1]
    end
    return inv
end

function fp64_batch!(Tout, Jout, A, B, alpha, nmat, n)
    failed = Threads.Atomic{Int}(0)
    Threads.@threads :dynamic for m in 0:nmat-1
        o = m * n * n
        M = A[o+1:o+n*n]
        for i in 0:n-1
            M[i*n+i+1] += 1.0
        end
        Inv = invert_gauss(M, n)
        if Inv === nothing
            failed[] = 1
        else
            apply_epilogue!(Tout, Jout, o, B, alpha, m * n, Inv, n)
        end
    end
    return failed[] == 0
end

struct ErrorStats
    rel_t::Float64; rel_j::Float64; max_t::Float64; max_j::Float64; asym::Float64
    worst_ar::Float32; worst_ac::Float32; worst_trc::Float32; worst_tcr::Float32
    finite::Bool
end

function compare(T, J, T64, J64, alpha, nmat)
    finite = true
    nt = 0.0; nj = 0.0; dt = 0.0; dj = 0.0; max_t = 0.0; max_j = 0.0; asym = 0.0
    war = wac = wtrc = wtcr = 0.0f0
    nn = kDim * kDim
    @inbounds for m in 0:nmat-1
        for i in 1:nn
            tv = T[m*nn+i]; jv = J[m*nn+i]
            (isfinite(tv) && isfinite(jv)) || (finite = false)
            td = Float64(tv) - T64[m*nn+i]
            jd = Float64(jv) - J64[m*nn+i]
            dt += td * td; dj += jd * jd
            nt += T64[m*nn+i] * T64[m*nn+i]
            nj += J64[m*nn+i] * J64[m*nn+i]
            max_t = max(max_t, abs(td)); max_j = max(max_j, abs(jd))
        end
        ao = m * kDim; to = m * nn
        for r in 0:kDim-1, c in r+1:kDim-1
            (alpha[ao+r+1] < 1.0f-20 || alpha[ao+c+1] < 1.0f-20) && continue
            ir = Float64(T[to+r*kDim+c+1]) / alpha[ao+r+1]
            ic = Float64(T[to+c*kDim+r+1]) / alpha[ao+c+1]
            rel = abs(ir - ic)
            if rel > asym
                asym = rel
                war = alpha[ao+r+1]; wac = alpha[ao+c+1]
                wtrc = T[to+r*kDim+c+1]; wtcr = T[to+c*kDim+r+1]
            end
        end
    end
    return ErrorStats(sqrt(dt / nt), sqrt(dj / nj), max_t, max_j, asym, war, wac, wtrc, wtcr, finite)
end

function self_check_reference()
    tri_ok = true
    for r in 0:kDim-1
        tri_ok || break
        for c in 0:r
            t = r * (r + 1) ÷ 2 + c
            rr = tri_row(t)
            (rr != r || t - rr * (rr + 1) ÷ 2 != c) && (tri_ok = false)
        end
    end
    n = 8
    A = zeros(Float64, n * n); B = zeros(Float64, n * n)
    alpha = Vector{Float64}(undef, n); M = Vector{Float64}(undef, n * n)
    rng = Rng(42)
    for t in 1:16
        x = Vector{Float64}(undef, n); y = Vector{Float64}(undef, n)
        for i in 1:n
            x[i] = normal(rng)
            y[i] = normal(rng)
        end
        for i in 0:n-1, j in 0:n-1
            A[i*n+j+1] += x[i+1] * x[j+1]
            B[i*n+j+1] += y[i+1] * x[j+1]
        end
    end
    for i in 0:n-1
        alpha[i+1] = 0.25 + 0.05 * i
        for j in 0:n-1
            M[i*n+j+1] = A[i*n+j+1]
        end
        M[i*n+i+1] += 1.0
    end
    T = Vector{Float64}(undef, n * n); J = Vector{Float64}(undef, n * n)
    today_reference!(T, J, 0, A, B, alpha, 0, n)
    inv = invert_gauss(M, n)
    max_inv = 0.0; max_j = 0.0
    if inv !== nothing
        for r in 0:n-1, c in 0:n-1
            max_inv = max(max_inv, abs(T[r*n+c+1] / alpha[r+1] - inv[r*n+c+1]))
            js = 0.0
            for k in 0:n-1
                js += B[r*n+k+1] * inv[k*n+c+1]
            end
            max_j = max(max_j, abs(J[r*n+c+1] - js))
        end
    end
    ok = tri_ok && inv !== nothing && max_inv < 1e-8 && max_j < 1e-8
    @printf("four-call reference self-check (n=8 vs fp64 inv): max |inv| %.3e max |J| %.3e %s\n",
            max_inv, max_j, ok ? "OK" : "FAIL")
    return ok
end

# ---------------------------------------------------------------------------
# Device pipeline. W holds I+A and then L, column-major per matrix (element
# (i, j) at j*128 + i; A is symmetric, so the row-major bytes are already
# column-major). X = L^{-1}, Inv, T, J, B are row-major.

const N32 = Int32(kDim)
const NN32 = Int32(kDim * kDim)

@inline function load_add_identity(idx, W, A)
    e = (idx - 1) % Int32 % NN32
    r, c = divrem(e, N32)
    @inbounds W[idx] = r == c ? A[idx] + 1.0f0 : A[idx]
end

# Cholesky of the diagonal block [k0, k0+P), one item per matrix (left-looking).
@inline function chol_diag(m, W, k0::Int32, pivot)
    o = (m - 1) * NN32 + 1
    @inbounds for p in k0:k0+Int32(kPanel - 1)
        s = W[o+p*N32+p]
        for q in k0:p-Int32(1)
            s -= W[o+q*N32+p] * W[o+q*N32+p]
        end
        (s > 0.0f0) || (pivot[1] = Int32(1))
        d = Base.Math.sqrt_llvm(s)   # sqrtf: NaN for s < 0, no throw
        W[o+p*N32+p] = d
        invd = 1.0f0 / d
        for r in p+Int32(1):k0+Int32(kPanel - 1)
            t = W[o+p*N32+r]
            for q in k0:p-Int32(1)
                t -= W[o+q*N32+r] * W[o+q*N32+p]
            end
            W[o+p*N32+r] = t * invd
        end
    end
end

# Panel rows i >= k0+P: L[i, k0+p] = (W[i, k0+p] - sum_q L[i,q] L[p,q]) / L[p,p].
@inline function chol_panel(idx, W, k0::Int32, rows::Int32)
    t = (idx - 1) % Int32
    m, ii = divrem(t, rows)
    i = k0 + Int32(kPanel) + ii
    o = m * NN32 + 1
    @inbounds for p in k0:k0+Int32(kPanel - 1)
        s = W[o+p*N32+i]
        for q in k0:p-Int32(1)
            s -= W[o+q*N32+i] * W[o+q*N32+p]
        end
        W[o+p*N32+i] = s / W[o+p*N32+p]   # C divides by the pivot (fused: times 1/d)
    end
end

# Trailing update of row i: W[i, j] -= L[i, k] L[j, k], k in the panel, in order.
@inline function chol_update(idx, W, k0::Int32, rows::Int32)
    t = (idx - 1) % Int32
    m, ii = divrem(t, rows)
    i = k0 + Int32(kPanel) + ii
    o = m * NN32 + 1
    @inbounds begin
        Base.Cartesian.@nexprs 8 p -> l_p = W[o+(k0+Int32(p-1))*N32+i]
        for j in k0+Int32(kPanel):i
            w = W[o+j*N32+i]
            Base.Cartesian.@nexprs 8 p -> (w -= l_p * W[o+(k0+Int32(p-1))*N32+j])
            W[o+j*N32+i] = w
        end
    end
end

# X = L^{-1} (trsm of L against I), column c per item, in 8-row tiles: each
# X[j, c] load serves 8 rows. Each row keeps the j-ascending order of
# s -= L[i, j] X[j, c]. Sums start at the warp's first column (warp-uniform
# loads of L); the X[j, c] = 0 terms for j < c change nothing.
@inline function trinv_col(idx, X, W)
    t = (idx - 1) % Int32
    m, c = divrem(t, N32)
    o = m * NN32 + 1
    j0 = c & ~Int32(31)
    @inbounds for i0 in Int32(0):Int32(8):N32-Int32(1)
        if i0 + Int32(7) < c
            Base.Cartesian.@nexprs 8 r -> X[o+(i0+Int32(r-1))*N32+c] = 0.0f0
            continue
        end
        Base.Cartesian.@nexprs 8 r -> s_r = i0 + Int32(r - 1) == c ? 1.0f0 : 0.0f0
        for j in j0:i0-Int32(1)
            xj = X[o+j*N32+c]
            Base.Cartesian.@nexprs 8 r -> (s_r -= W[o+j*N32+i0+Int32(r-1)] * xj)
        end
        Base.Cartesian.@nexprs 8 r -> begin
            Base.Cartesian.@nexprs 8 q -> (q < r && (s_r -= W[o+(i0+Int32(q-1))*N32+i0+Int32(r-1)] * x_q))
            x_r = s_r / W[o+(i0+Int32(r-1))*N32+i0+Int32(r-1)]
            X[o+(i0+Int32(r-1))*N32+c] = x_r
        end
    end
end

# Inv = X^T X (4x8 tile per item, one fp32 chain over k), T = diag(alpha) Inv.
@inline function gemm_inv(idx, Inv, T, X, alpha)
    t = (idx - 1) % Int32
    m, e = divrem(t, Int32(512))
    rb, cb = divrem(e, Int32(16))
    r0 = rb * Int32(4); c0 = cb * Int32(8)
    o = m * NN32 + 1
    Base.Cartesian.@nexprs 4 i -> Base.Cartesian.@nexprs 8 u -> a_i_u = 0.0f0
    @inbounds for k in max(r0, c0):N32-Int32(1)   # X is 0 above its diagonal
        Base.Cartesian.@nexprs 8 u -> b_u = X[o+k*N32+c0+Int32(u-1)]
        Base.Cartesian.@nexprs 4 i -> begin
            x = X[o+k*N32+r0+Int32(i-1)]
            Base.Cartesian.@nexprs 8 u -> a_i_u += x * b_u
        end
    end
    @inbounds Base.Cartesian.@nexprs 4 i -> begin
        al = alpha[m*N32+r0+Int32(i)]
        Base.Cartesian.@nexprs 8 u -> begin
            Inv[o+(r0+Int32(i-1))*N32+c0+Int32(u-1)] = a_i_u
            T[o+(r0+Int32(i-1))*N32+c0+Int32(u-1)] = al * a_i_u
        end
    end
end

# J = B Inv (4x8 tile per item); the k-sum is flushed every `panel` values.
@inline function gemm_j(idx, J, B, Inv, panel::Int32)
    t = (idx - 1) % Int32
    m, e = divrem(t, Int32(512))
    rb, cb = divrem(e, Int32(16))
    r0 = rb * Int32(4); c0 = cb * Int32(8)
    o = m * NN32 + 1
    Base.Cartesian.@nexprs 4 i -> Base.Cartesian.@nexprs 8 u -> a_i_u = 0.0f0
    @inbounds for k0 in Int32(0):panel:N32-Int32(1)
        Base.Cartesian.@nexprs 4 i -> Base.Cartesian.@nexprs 8 u -> p_i_u = 0.0f0
        for k in k0:k0+panel-Int32(1)
            Base.Cartesian.@nexprs 8 u -> b_u = Inv[o+k*N32+c0+Int32(u-1)]
            Base.Cartesian.@nexprs 4 i -> begin
                x = B[o+(r0+Int32(i-1))*N32+k]
                Base.Cartesian.@nexprs 8 u -> p_i_u += x * b_u
            end
        end
        Base.Cartesian.@nexprs 4 i -> Base.Cartesian.@nexprs 8 u -> a_i_u += p_i_u
    end
    @inbounds Base.Cartesian.@nexprs 4 i -> Base.Cartesian.@nexprs 8 u ->
        J[o+(r0+Int32(i-1))*N32+c0+Int32(u-1)] = a_i_u
end

function pipeline(dA, dB, dAlpha, dT, dJ, W, X, Inv, pivot, nmat, jpanel::Int32)
    ntot = nmat * kDim * kDim
    JACC.parallel_for(range = ntot, f = load_add_identity, args = (W, dA), sync = false, shmem_size = 0)
    for k0 in Int32(0):Int32(kPanel):N32-Int32(1)
        JACC.parallel_for(range = nmat, f = chol_diag, args = (W, k0, pivot),
                          sync = false, threads = 64, shmem_size = 0)
        rows = N32 - k0 - Int32(kPanel)
        rows == 0 && break
        JACC.parallel_for(range = nmat * rows, f = chol_panel, args = (W, k0, rows),
                          sync = false, threads = 128, shmem_size = 0)
        JACC.parallel_for(range = nmat * rows, f = chol_update, args = (W, k0, rows),
                          sync = false, threads = 128, shmem_size = 0)
    end
    JACC.parallel_for(range = nmat * kDim, f = trinv_col, args = (X, W),
                      sync = false, threads = 128, shmem_size = 0)
    JACC.parallel_for(range = nmat * 512, f = gemm_inv, args = (Inv, dT, X, dAlpha),
                      sync = false, threads = 128, shmem_size = 0)
    JACC.parallel_for(range = nmat * 512, f = gemm_j, args = (dJ, dB, Inv, jpanel),
                      sync = false, threads = 128, shmem_size = 0)
end

function usage()
    println(stderr, "usage: $(PROGRAM_FILE) [frames heads] [--frames 101] [--heads 7] [--tokens 1008] " *
                    "[--d 128] [--beta-scale 1] [--repeat 50]")
end

catoi(s) = Int(ccall((:atoi, "libc.so.6"), Cint, (Cstring,), s))
catof(s) = ccall((:atof, "libc.so.6"), Cdouble, (Cstring,), s)

function main(args)
    frames = kFrames; heads = kHeads; tokens = kDefaultTokens; dim = kDim
    repeat = 50; beta_scale = 1.0f0; positional = 0
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--frames", "--heads", "--tokens", "--d", "--beta-scale", "--repeat")
            if i + 1 > length(args)
                println(stderr, "missing value for $a")
                return 1
            end
            i += 1
            v = args[i]
            a == "--frames" && (frames = catoi(v))
            a == "--heads" && (heads = catoi(v))
            a == "--tokens" && (tokens = catoi(v))
            a == "--d" && (dim = catoi(v))
            a == "--beta-scale" && (beta_scale = Float32(catof(v)))
            a == "--repeat" && (repeat = catoi(v))
        elseif !startswith(a, "-")
            if positional == 0
                frames = catoi(a)
            elseif positional == 1
                heads = catoi(a)
            else
                println(stderr, "unexpected argument $a")
                return 1
            end
            positional += 1
        else
            usage()
            return 1
        end
        i += 1
    end
    if frames < 1 || heads < 1 || tokens < 1 || repeat < 1 || beta_scale <= 0.0f0
        println(stderr, "frames, heads, tokens, repeat, and beta-scale must be positive")
        return 1
    end
    if dim != kDim
        println(stderr, "d=$dim is not supported; this kernel is built for d=$kDim")
        return 1
    end
    nmat = frames * heads
    self_check_reference() || return 1

    @printf("GPU: JACC %s backend, multi-launch kernels (no shared memory)\n", string(JACC.backend))
    @printf("workload: N=%d (frames=%d heads=%d) d=%d tokens=%d beta-scale=%g repeat=%d warmup=%d\n",
            nmat, frames, heads, kDim, tokens, beta_scale, repeat, kWarmup)
    nn = kDim * kDim
    ntot = nmat * nn
    A = Vector{Float32}(undef, ntot); B = Vector{Float32}(undef, ntot)
    alpha = Vector{Float32}(undef, nmat * kDim)
    Ttoday = Vector{Float32}(undef, ntot); Jtoday = Vector{Float32}(undef, ntot)
    Tgpu = similar(Ttoday); Jgpu = similar(Ttoday); Tlib = similar(Ttoday); Jlib = similar(Ttoday)
    T64 = Vector{Float64}(undef, ntot); J64 = Vector{Float64}(undef, ntot)

    println("generating inputs...")
    flush(stdout)
    gen0 = time_ns()
    generate_inputs!(A, B, alpha, nmat, heads, tokens, beta_scale)
    @printf("input generation: %.2f s\n", (time_ns() - gen0) * 1e-9)
    Ad = Float64.(A); Bd = Float64.(B); alphad = Float64.(alpha)

    dA = JACC.array(A); dB = JACC.array(B); dAlpha = JACC.array(alpha)
    dT = JACC.array(Float32, ntot); dJ = JACC.array(Float32, ntot)
    W = JACC.array(Float32, ntot); X = JACC.array(Float32, ntot); Inv = JACC.array(Float32, ntot)
    pivot = JACC.zeros(Int32, 1)

    println("fp64 inv reference...")
    flush(stdout)
    ref0 = time_ns()
    fp64_ok = fp64_batch!(T64, J64, Ad, Bd, alphad, nmat, kDim)
    ref_s = (time_ns() - ref0) * 1e-9
    @printf("fp64 inv reference: %.2f s for %d matrices (%.2f ms/matrix)\n", ref_s, nmat, ref_s * 1e3 / nmat)
    if !fp64_ok
        println(stderr, "fp64 inv failed")
        return 1
    end

    println("four-call CPU reference (cholesky + trsm + gemm)...")
    flush(stdout)
    today0 = time_ns()
    today_batch!(Ttoday, Jtoday, A, B, alpha, nmat, kDim)
    today_s = (time_ns() - today0) * 1e-9
    @printf("four-call CPU reference: %.2f s for %d matrices (%.2f ms/matrix)\n", today_s, nmat, today_s * 1e3 / nmat)
    te = compare(Ttoday, Jtoday, T64, J64, alpha, nmat)
    today_pass = te.finite && te.rel_t <= kRelTol && te.rel_j <= kRelTol
    @printf("today: cholesky+trsm+gemm  rel err vs fp64  T %.3e  J %.3e  max|d| %.3e/%.3e  %s\n",
            te.rel_t, te.rel_j, te.max_t, te.max_j, today_pass ? "OK" : "FAIL")

    launch_fused() = pipeline(dA, dB, dAlpha, dT, dJ, W, X, Inv, pivot, nmat, Int32(8))
    launch_lib() = pipeline(dA, dB, dAlpha, dT, dJ, W, X, Inv, pivot, nmat, Int32(32))

    launch_fused()
    JACC.synchronize()
    copyto!(Tgpu, dT); copyto!(Jgpu, dJ)
    pivot_bad = Array(pivot)[1] != 0
    pivot_bad && println(stderr, "cuda: fused kernel         non-positive pivot")
    err = compare(Tgpu, Jgpu, T64, J64, alpha, nmat)
    cuda_ok = !pivot_bad && err.finite && err.rel_t <= kRelTol && err.rel_j <= kRelTol && err.asym <= 1e-4
    @printf("cuda: fused kernel         rel err vs fp64  T %.3e  J %.3e  max|d| %.3e/%.3e  asym %.3e  %s\n",
            err.rel_t, err.rel_j, err.max_t, err.max_j, err.asym, cuda_ok ? "OK" : "FAIL")
    if err.asym > 1e-4
        @printf("  worst T/alpha pair: alpha %.3e %.3e  T %.3e %.3e  inv %.3e %.3e\n",
                err.worst_ar, err.worst_ac, err.worst_trc, err.worst_tcr,
                err.worst_trc / err.worst_ar, err.worst_tcr / err.worst_ac)
    end

    # libraries path: check_info = potrf's per-matrix status (here the pivot flag)
    fill!(pivot, Int32(0))
    launch_lib()
    JACC.synchronize()
    lib_ok = false
    if Array(pivot)[1] != 0
        println(stderr, "libraries: potrf info failed (1)")
        println("cuda: libraries             launch failed")
    else
        copyto!(Tlib, dT); copyto!(Jlib, dJ)
        le = compare(Tlib, Jlib, T64, J64, alpha, nmat)
        lib_ok = le.finite && le.rel_t <= kRelTol && le.rel_j <= kRelTol && le.asym <= 1e-4
        @printf("cuda: libraries             rel err vs fp64  T %.3e  J %.3e  max|d| %.3e/%.3e  asym %.3e  %s\n",
                le.rel_t, le.rel_j, le.max_t, le.max_j, le.asym, lib_ok ? "OK" : "FAIL")
    end

    function time_ms(launch)
        for _ in 1:kWarmup
            launch()
        end
        ns = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        return ns * 1e-6 / repeat
    end

    if cuda_ok
        ms = time_ms(launch_fused)
        @printf("cuda fused: %.4f ms/call, 1 launch, %.1f ms/forward (x50)\n", ms, ms * 50.0)
    end
    if lib_ok
        ms = time_ms(launch_lib)
        @printf("cuda libraries: %.4f ms/call, potrf + trsm + gemm, %.1f ms/forward (x50)\n", ms, ms * 50.0)
    end
    all_ok = today_pass && cuda_ok && lib_ok
    println(all_ok ? "PASS" : "FAIL")
    return all_ok ? 0 : 1
end

exit(main(ARGS))
