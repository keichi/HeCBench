# Port of muon-cuda: Muon optimizer step (momentum, Frobenius normalisation,
# 5 Newton-Schulz iterations in bf16 with fp32 accumulation, param update).
# cublasGemmEx (bf16 in/out, CUBLAS_COMPUTE_32F) -> LinearAlgebra.mul! on JACC
# arrays reinterpreted as Core.BFloat16 (gemmEx on CUDA; other backends
# untested). bf16 is stored as UInt16 with own RNE helpers in the kernels.
# CUDA.jl's cuBLAS handle sets CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
# so the bf16 GEMMs run without split-K (X X^T 204 vs 157 us, A*A on another
# kernel): ~0.3 ms of a ~2.8 ms step; not changeable without `using CUDA`.
# A = X X^T passes two distinct wrappers of X: with the same object,
# LinearAlgebra takes its X'X path and adds a copytri kernel (26 us per call).
# Elementwise kernels: one item per element (no float4/bf16x4 vector loads).
# The shared-memory tiled transposes become items mapped over 32x32 tiles.
# sumsq (block reduce + one atomicAdd per block) becomes strided per-item
# partials added atomically into 32 bins, folded by a one-item launch (order
# differs; tolerance check).
# The original times its first (cold) step: the port warms up one step untimed
# on scratch copies of the momentum and parameters.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, transpose
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NS_A = 3.4445f0
const NS_B = -4.7750f0
const NS_C = 2.0315f0
const NS_STEPS = 5
const T_TILE = Int32(32)
const NBINS = 32
const SS_ITEMS = 65536  # 256 blocks x 256 threads, as the CUDA sumsq grid

@inline bf2f(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
@inline function f2bf(f::Float32)  # __float2bfloat16 (RNE; NaN passthrough)
    u = reinterpret(UInt32, f)
    (u & 0x7fffffff) > 0x7f800000 && return UInt16(u >> 16) | 0x0040
    return UInt16((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16)
end
# reference.h bf16r: round to bf16, return as float (NaN passthrough)
@inline function bf16r(f::Float32)
    u = reinterpret(UInt32, f)
    (u & 0x7fffffff) > 0x7f800000 && return f
    return reinterpret(Float32, (u + 0x00007fff + ((u >> 16) & 0x00000001)) & 0xffff0000)
end

@inline function mom_step(m, g, beta)
    t = (1.0f0 - beta) * g
    mi = beta * m + t
    return mi, f2bf(t + beta * mi)
end

@inline function momentum_update(i, mom, g, out, beta)
    mi, o = mom_step(mom[i], g[i], beta)
    mom[i] = mi
    out[i] = o
    return nothing
end

# Item index -> (output row, output col) of an R x C row-major output, so that
# each run of 1024 items covers one 32x32 tile (32 items along a row).
@inline function tile_rc(i, R, C)
    i0 = (i - 1) % Int32
    t, w = divrem(i0, T_TILE * T_TILE)
    tc = Core.Intrinsics.sdiv_int(C + T_TILE - Int32(1), T_TILE)
    tr_, tcc = divrem(t, tc)
    wr, wc = divrem(w, T_TILE)
    return tr_ * T_TILE + wr, tcc * T_TILE + wc
end

# mom (P x Q) updated in place; X (Q x P) = bf16 transpose of the update.
# Items run along mom rows (coalesced fp32 traffic), X writes are strided.
@inline function momentum_transpose(i, mom, g, X, beta, P, Q)
    xo, yo = tile_rc(i, P, Q)  # mom row in [0,P), mom col in [0,Q)
    if yo < Q && xo < P
        idx = xo * Q + yo + 1
        mi, o = mom_step(mom[idx], g[idx], beta)
        mom[idx] = mi
        X[yo*P+xo+1] = o
    end
    return nothing
end

@inline function sumsq_kernel(i, X, bins, n, nitems)
    v = 0.0f0
    j = i
    while j <= n
        x = bf2f(X[j])
        v += x * x
        j += nitems
    end
    JACC.@atomic :monotonic bins[(i - 1) % NBINS + 1] += v
    return nothing
end

@inline function fold_bins(i, bins)
    s = 0.0f0
    for b in 1:NBINS
        s += bins[b]
    end
    bins[NBINS+1] = s
    return nothing
end

@inline function normalize(i, X, bins)
    inv = 1.0f0 / (sqrt(bins[NBINS+1]) + 1.0f-7)
    X[i] = f2bf(bf2f(X[i]) * inv)
    return nothing
end

@inline function combineB(i, A, A2, B, b, c)
    B[i] = f2bf(b * bf2f(A[i]) + c * bf2f(A2[i]))
    return nothing
end

@inline function updateX(i, X, BX, a)
    X[i] = f2bf(a * bf2f(X[i]) + bf2f(BX[i]))
    return nothing
end

@inline p_step(p, upd, decay, lr, scale) = p * decay - lr * (scale * upd)

@inline function param_update(i, p, X, lr, wd, scale)
    decay = 1.0f0 - lr * wd
    p[i] = p_step(p[i], bf2f(X[i]), decay, lr, scale)
    return nothing
end

# X (Q x P) transposed back onto p (P x Q)
@inline function transpose_param_update(i, p, X, lr, wd, scale, P, Q)
    yo, xo = tile_rc(i, P, Q)  # p row in [0,P), p col in [0,Q)
    if yo < P && xo < Q
        decay = 1.0f0 - lr * wd
        k = yo * Q + xo + 1
        u = scale * bf2f(X[xo*P+yo+1])
        p[k] = p[k] * decay - lr * u
    end
    return nothing
end

function muon_step!(d_p, d_m, d_g, st, P, Q, beta, lr, wd, scale)
    (; X, A, A2, B, BX, bins, Xc, Xc2, Ac, A2c, Bc, BXc, mm_, nn_) = st
    N = P * Q
    ntiles = cld(P, 32) * cld(Q, 32) * 1024
    if P > Q
        JACC.parallel_for(range = ntiles, f = momentum_transpose,
                          args = (d_m, d_g, X, beta, Int32(P), Int32(Q)), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = N, f = momentum_update, args = (d_m, d_g, X, beta),
                          sync = false, shmem_size = 0)
    end
    fill!(bins, 0.0f0)
    JACC.parallel_for(range = SS_ITEMS, f = sumsq_kernel, args = (X, bins, N, SS_ITEMS),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = 1, f = fold_bins, args = (bins,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = N, f = normalize, args = (X, bins), sync = false, shmem_size = 0)
    for _ in 1:NS_STEPS
        mul!(Ac, transpose(Xc2), Xc)  # A = X * X^T (row-major)
        mul!(A2c, Ac, Ac)             # A2 = A * A
        JACC.parallel_for(range = mm_ * mm_, f = combineB, args = (A, A2, B, NS_B, NS_C),
                          sync = false, shmem_size = 0)
        mul!(BXc, Xc, Bc)             # BX = B * X
        JACC.parallel_for(range = N, f = updateX, args = (X, BX, NS_A), sync = false, shmem_size = 0)
    end
    if P > Q
        JACC.parallel_for(range = ntiles, f = transpose_param_update,
                          args = (d_p, X, lr, wd, scale, Int32(P), Int32(Q)), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = N, f = param_update, args = (d_p, X, lr, wd, scale),
                          sync = false, shmem_size = 0)
    end
end

# ---- CPU reference (reference.h; built without -fopenmp: serial sums) ----
function ref_mm!(C, A, B, M, N, K)  # C = A[MxK] @ B[KxN]
    Threads.@threads for i in 0:M-1
        for j in 0:N-1
            s = 0.0f0
            for k in 0:K-1
                s += A[i*K+k+1] * B[k*N+j+1]
            end
            C[i*N+j+1] = bf16r(s)
        end
    end
end

function ref_mm_abt!(C, A, B, M, N, K)  # C = A[MxK] @ B^T, B is [NxK]
    Threads.@threads for i in 0:M-1
        for j in 0:N-1
            s = 0.0f0
            for k in 0:K-1
                s += A[i*K+k+1] * B[j*K+k+1]
            end
            C[i*N+j+1] = bf16r(s)
        end
    end
end

function ref_newton_schulz!(X, m, n)
    ss = 0.0
    for i in 1:m*n
        ss += Float64(X[i]) * Float64(X[i])
    end
    inv = 1.0f0 / (Float32(sqrt(ss)) + 1.0f-7)
    for i in 1:m*n
        X[i] = bf16r(X[i] * inv)
    end
    A = Vector{Float32}(undef, m * m); A2 = similar(A); B = similar(A)
    BX = Vector{Float32}(undef, m * n)
    for _ in 1:NS_STEPS
        ref_mm_abt!(A, X, X, m, m, n)
        ref_mm!(A2, A, A, m, m, m)
        for i in 1:m*m
            B[i] = bf16r(NS_B * A[i] + NS_C * A2[i])
        end
        ref_mm!(BX, B, X, m, n, m)
        for i in 1:m*n
            X[i] = bf16r(NS_A * X[i] + BX[i])
        end
    end
end

function ref_muon_update!(p, mom, g, P, Q, beta, lr, wd)
    N = P * Q
    update = Vector{Float32}(undef, N)
    for i in 1:N
        mi = beta * mom[i] + (1.0f0 - beta) * g[i]
        mom[i] = mi
        update[i] = (1.0f0 - beta) * g[i] + beta * mi
    end
    mm = min(P, Q); nn = max(P, Q)
    X = Vector{Float32}(undef, N)
    if P > Q
        for i in 0:P-1, j in 0:Q-1
            X[j*P+i+1] = bf16r(update[i*Q+j+1])
        end
    else
        for i in 1:N; X[i] = bf16r(update[i]); end
    end
    ref_newton_schulz!(X, mm, nn)
    if P > Q
        for i in 0:Q-1, j in 0:P-1
            update[j*Q+i+1] = X[i*P+j+1]
        end
    else
        copyto!(update, X)
    end
    scale = sqrt(max(1.0f0, Float32(P) / Float32(Q)))
    for i in 1:N; update[i] = bf16r(update[i] * scale); end
    for i in 1:N
        p[i] = p[i] * (1.0f0 - lr * wd) - lr * update[i]
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <rows> <cols> <repeat> <verify>\n", PROGRAM_FILE)
        @printf("  rows = out_features, cols = in_features of a 2D weight matrix\n")
        exit(1)
    end
    P, Q, repeat, verify = parse.(Int, args)
    N = P * Q
    mm_ = min(P, Q); nn_ = max(P, Q)

    mom = Vector{Float32}(undef, N); g = similar(mom); p = similar(mom)
    gen = MT19937(19937)
    for i in 1:N
        mom[i] = uniform_float(gen, -1.0f0, 1.0f0)
        g[i] = uniform_float(gen, -1.0f0, 1.0f0)
        p[i] = uniform_float(gen, -1.0f0, 1.0f0)
    end
    r = copy(p); rm = copy(mom)

    beta = 0.95f0; lr = 0.02f0; wd = 0.0f0
    scale = sqrt(max(1.0f0, Float32(P) / Float32(Q)))

    d_p = JACC.array(p); d_m = JACC.array(mom); d_g = JACC.array(g)
    X = JACC.array(UInt16, N); A = JACC.array(UInt16, mm_ * mm_)
    A2 = JACC.array(UInt16, mm_ * mm_); B = JACC.array(UInt16, mm_ * mm_)
    BX = JACC.array(UInt16, N); bins = JACC.zeros(Float32, NBINS + 1)
    # column-major Core.BFloat16 views for mul!: row-major (r x c) == column-major (c x r)
    bfm(a, r, c) = reshape(reinterpret(Core.BFloat16, a), r, c)
    st = (; X, A, A2, B, BX, bins, Xc = bfm(X, nn_, mm_), Xc2 = bfm(X, nn_, mm_), Ac = bfm(A, mm_, mm_),
          A2c = bfm(A2, mm_, mm_), Bc = bfm(B, mm_, mm_), BXc = bfm(BX, nn_, mm_), mm_, nn_)

    # JIT warm-up on scratch copies (the step updates mom and p in place)
    wp = JACC.array(p); wm = JACC.array(mom)
    muon_step!(wp, wm, d_g, st, P, Q, beta, lr, wd, scale)
    JACC.synchronize()
    finalize(wp); finalize(wm)

    t = elapsed_ns() do
        for _ in 1:repeat
            muon_step!(d_p, d_m, d_g, st, P, Q, beta, lr, wd, scale)
        end
    end
    @printf("Average step execution time %f (ms)\n", Float32(t) * 1.0f-6 / repeat)

    copyto!(p, d_p)
    if verify != 0
        for _ in 1:repeat
            ref_muon_update!(r, rm, g, P, Q, beta, lr, wd)
        end
        ok = true
        for i in 1:N
            if abs(r[i] - p[i]) > 1.0f-2
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
