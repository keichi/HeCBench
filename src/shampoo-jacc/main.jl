import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, transpose, LAPACK
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One order-2 root-inverse Shampoo step (Newton-Schulz and eigendecomposition
# inverse fourth roots, AdaGrad grafting). Ported from shampoo-cuda.
# cublasSgemm (row-major, op N/T) -> LinearAlgebra.mul! on column-major views
# of the same buffers (cuBLAS sgemm on CUDA, default FP32 math, no TF32);
# cusolverDnSsyevd -> LAPACK.syevd! (cuSOLVER Xsyevd on CUDA).

const kBeta2 = 0.999f0
const kWeight = 1.0f0 - kBeta2
const kEpsilon = 1.0f-12
const kRelativeEpsilon = 1.0f-6
const kGraftEpsilon = 1.0f-10
const kGraftNormEps = 1.0f-16
const kShampooRoot = 4
const kNsIters = 10
const kNs = ((8.28721201814563f0, -23.595886519098837f0, 17.300387312530933f0),
             (4.107059111542203f0, -2.9478499167379106f0, 0.5448431082926601f0),
             (3.9486908534822946f0, -2.9089021159629490f0, 0.5518191394370137f0),
             (3.3184196573706015f0, -2.4884880243148740f0, 0.5100489401237200f0),
             (2.300652019954817f0, -1.6689039845747493f0, 0.4188073119525673f0),
             (1.891301407787398f0, -1.2679958271945868f0, 0.3768040894852483f0),
             (1.8750014808534479f0, -1.2500016453999487f0, 0.3750001645474248f0),
             (1.875f0, -1.25f0, 0.375f0),
             (1.875f0, -1.25f0, 0.375f0),
             (1.875f0, -1.25f0, 0.375f0))
const kThreads = 256

shampoo_bias_correction2(step) =
    1.0f0 - ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), kBeta2, Float32(step))

# Column-major r x c matrix on the first r*c floats of buf (a device array).
cm(buf, r, c) = reshape(view(buf, 1:r*c), r, c)

# Row-major C(M x N) = alpha * op(A) op(B) + beta * C, as the column-major
# product C^T = op(B)^T op(A)^T on the same buffers (the cuBLAS call of rgemm).
function rgemm(tA::Bool, tB::Bool, M, N, K, A, B, C, alpha, beta)
    Bop = tB ? transpose(cm(B, K, N)) : cm(B, N, K)
    Aop = tA ? transpose(cm(A, M, K)) : cm(A, K, M)
    mul!(cm(C, N, M), Bop, Aop, alpha, beta)
end

# frobenius_nrm: thread t of one 256-thread block owns float4 slots
# t, t+256, ...; the tail goes to thread 0; then the shared-memory tree.
@inline function frob_partial(t, A, part, count)
    n4 = count >> 2
    s = 0.0
    i = t - 1
    @inbounds while i < n4
        b = 4 * i
        x = Float64(A[b+1]); y = Float64(A[b+2]); z = Float64(A[b+3]); w = Float64(A[b+4])
        s += x * x; s += y * y; s += z * z; s += w * w
        i += kThreads
    end
    if t == 1
        @inbounds for j in n4*4:count-1
            s += Float64(A[j+1]) * Float64(A[j+1])
        end
    end
    @inbounds part[t] = s
end

@inline function frob_fold(i, part, nrm, slot)
    stride = kThreads >> 1
    @inbounds while stride > 0
        for t in 1:stride
            part[t] += part[t+stride]
        end
        stride >>= 1
    end
    @inbounds nrm[slot] = Float32(sqrt(part[1]))
end

function frobenius_nrm(A, nrm, slot, count, part)
    JACC.parallel_for(range = kThreads, f = frob_partial, args = (A, part, count),
                      sync = false, threads = kThreads, shmem_size = 0)
    JACC.parallel_for(range = 1, f = frob_fold, args = (part, nrm, slot),
                      sync = false, threads = 1, shmem_size = 0)
end

@inline function add_ridge(i, A, nrm, rel_eps, eps, n)
    @inbounds A[(i-1)*n+i] += max(nrm[1] * rel_eps, eps)
end

# cudaMemset(Z, 0) + set_diag: Z = I.
@inline function set_eye(i, Z, n)
    r, c = divrem((i - 1) % Int32, n % Int32)
    @inbounds Z[i] = r == c ? 1.0f0 : 0.0f0
end

@inline function scale_eigenvectors(i, Q, w, n)
    col = (i - 1) ÷ n
    @inbounds Q[i] *= max(w[col+1], kEpsilon)^(-0.25f0)
end

@inline function scale_div(i, dst, src, denom)
    @inbounds dst[i] = src[i] / denom
end

@inline function axpy(i, Y, X, a, b)
    @inbounds Y[i] = a * Y[i] + b * X[i]
end

@inline function square_accum(i, A, G)
    @inbounds A[i] += G[i] * G[i]
end

@inline function graft_direction(i, dst, G, A, eps)
    @inbounds dst[i] = G[i] / (sqrt(A[i]) + eps)
end

@inline function scale_by_graft(i, Y, nrm)
    @inbounds scale = nrm[2] / (nrm[1] + kGraftNormEps)
    @inbounds Y[i] *= scale
end

@inline function div_by_norm(i, Y, A, nrm)
    @inbounds alpha = max(nrm[1], 1.0f-8)
    @inbounds Y[i] = A[i] / alpha
end

@inline function scale_from_norm(i, dst, src, nrm, mode)
    @inbounds s = sqrt(max(nrm[1], 1.0f-8))
    @inbounds dst[i] = mode == 0 ? src[i] * s : src[i] / s
end

launch(n, f, args...) =
    JACC.parallel_for(range = n, f = f, args = args, sync = false, threads = kThreads, shmem_size = 0)

function inverse_root(A, Y, Z, T, B, nrm, part, n)
    count = n * n
    frobenius_nrm(A, nrm, 1, count, part)
    launch(n, add_ridge, A, nrm, kRelativeEpsilon, kEpsilon, n)
    passes = 0
    r = kShampooRoot
    while r > 1
        passes += 1
        r >>= 1
    end
    for pass in passes:-1:1
        frobenius_nrm(A, nrm, 1, count, part)
        launch(count, div_by_norm, Y, A, nrm)
        launch(count, set_eye, Z, n)
        for s in 1:kNsIters
            a, b, c = kNs[s]
            rgemm(false, false, n, n, n, Z, Y, T, 1.0f0, 0.0f0)
            rgemm(false, false, n, n, n, T, T, B, c, 0.0f0)
            launch(count, axpy, B, T, 1.0f0, b)
            rgemm(false, false, n, n, n, Y, B, T, 1.0f0, 0.0f0)
            launch(count, axpy, Y, T, a, 1.0f0)
            rgemm(false, false, n, n, n, B, Z, T, 1.0f0, 0.0f0)
            launch(count, axpy, Z, T, a, 1.0f0)
        end
        launch(count, scale_from_norm, A, pass > 1 ? Y : Z, nrm, pass > 1 ? 0 : 1)
    end
end

# cuSOLVER syevd (lower triangle of the column-major matrix), Q diag(w^-1/4) Q^T.
# shortcut: CUDA.jl's syevd! throws only on info < 0, so a positive info (no
# convergence) is not visible here; the reference comparison still catches it.
function eigh_inverse_root(A, Q, result, nrm, part, n)
    count = n * n
    frobenius_nrm(A, nrm, 1, count, part)
    launch(n, add_ridge, A, nrm, kRelativeEpsilon, kEpsilon, n)
    w, _ = LAPACK.syevd!('V', 'L', cm(A, n, n))
    copyto!(Q, 1, A, 1, count)
    launch(count, scale_eigenvectors, A, w, n)
    rgemm(true, false, n, n, n, A, Q, result, 1.0f0, 0.0f0)
    copyto!(A, 1, result, 1, count)
end

# ---------------------------------------------------------------------------
# Host reference (reference.h), row-major

function gemm_nn!(C, A, B, M, N, K)
    Threads.@threads for i in 0:M-1
        @inbounds begin
            @simd for j in 1:N
                C[i*N+j] = 0.0f0
            end
            for k in 0:K-1
                a = A[i*K+k+1]
                @simd for j in 1:N
                    C[i*N+j] += a * B[k*N+j]
                end
            end
        end
    end
end

function gemm_tn!(C, A, B, M, N, K)
    Threads.@threads for i in 0:M-1
        @inbounds begin
            @simd for j in 1:N
                C[i*N+j] = 0.0f0
            end
            for k in 0:K-1
                a = A[k*M+i+1]
                @simd for j in 1:N
                    C[i*N+j] += a * B[k*N+j]
                end
            end
        end
    end
end

function gram_left!(C, G, M, N)
    Threads.@threads for i in 0:M-1
        @inbounds for j in 0:M-1
            s = 0.0f0
            @simd for k in 1:N
                s += G[i*N+k] * G[j*N+k]
            end
            C[i*M+j+1] = s
        end
    end
end

function frobenius_sq(A, count)
    s = 0.0
    @inbounds for i in 1:count
        s += Float64(A[i]) * Float64(A[i])
    end
    return s
end

function ref_inverse_root!(A, n, root, work)
    count = n * n
    Y = view(work, 1:count); Z = view(work, count+1:2count)
    T = view(work, 2count+1:3count); B = view(work, 3count+1:4count)
    ridge = max(Float32(sqrt(frobenius_sq(A, count))) * kRelativeEpsilon, kEpsilon)
    for i in 0:n-1
        A[i*n+i+1] += ridge
    end
    passes = 0
    r = root
    while r > 1
        passes += 1
        r >>= 1
    end
    for pass in passes:-1:1
        alpha = max(Float32(sqrt(frobenius_sq(A, count))), 1.0f-8)
        inv_alpha = 1.0f0 / alpha
        @inbounds for i in 1:count
            Y[i] = A[i] * inv_alpha
        end
        fill!(Z, 0.0f0)
        for i in 0:n-1
            Z[i*n+i+1] = 1.0f0
        end
        for s in 1:kNsIters
            a, b, c = kNs[s]
            gemm_nn!(T, Z, Y, n, n, n)
            gemm_nn!(B, T, T, n, n, n)
            @inbounds for i in 1:count
                B[i] = c * B[i] + b * T[i]
            end
            gemm_nn!(T, Y, B, n, n, n)
            @inbounds for i in 1:count
                Y[i] = a * Y[i] + T[i]
            end
            gemm_nn!(T, B, Z, n, n, n)
            @inbounds for i in 1:count
                Z[i] = a * Z[i] + T[i]
            end
        end
        scale = sqrt(alpha)
        if pass > 1
            @inbounds for i in 1:count
                A[i] = Y[i] * scale
            end
        else
            inv_scale = 1.0f0 / scale
            @inbounds for i in 1:count
                A[i] = Z[i] * inv_scale
            end
        end
    end
end

function shampoo_gradient_at_step!(Gs, G0, H, count, step)
    s = Float32(step - 1)
    @inbounds for i in 1:count
        Gs[i] = G0[i] + s * H[i]
    end
end

function shampoo_match(name, got, refv, count)
    max_abs = 0.0; max_ref = 0.0; finite = true
    @inbounds for i in 1:count
        (isfinite(got[i]) && isfinite(refv[i])) || (finite = false)
        d = abs(Float64(got[i]) - Float64(refv[i]))
        ar = abs(Float64(refv[i]))
        d > max_abs && (max_abs = d)
        ar > max_ref && (max_ref = ar)
    end
    ok = finite && max_ref > 0.0 && max_abs <= 1e-3 * max_ref + 1e-6
    ok || @printf("%s max abs error %g, peak %g\n", name, max_abs, max_ref)
    return ok
end

function fold_factor!(F, Finv, gram, n, bc, work)
    count = n * n
    @inbounds for i in 1:count
        F[i] = kBeta2 * F[i] + kWeight * gram[i]
    end
    @inbounds for i in 1:count
        Finv[i] = F[i] / bc
    end
    ref_inverse_root!(Finv, n, kShampooRoot, work)
end

function ref_shampoo!(L_out, R_out, pre, out, G0, H, M, N, steps)
    lcount = M * M; rcount = N * N; gcount = M * N; nmax = max(M, N)
    L = zeros(Float32, lcount); R = zeros(Float32, rcount)
    outer = Vector{Float32}(undef, nmax * nmax)
    Linv = Vector{Float32}(undef, lcount); Rinv = Vector{Float32}(undef, rcount)
    tmp = Vector{Float32}(undef, gcount); G = Vector{Float32}(undef, gcount)
    work = Vector{Float32}(undef, 4 * nmax * nmax)
    A = zeros(Float32, gcount)
    for step in 1:steps
        shampoo_gradient_at_step!(G, G0, H, gcount, step)
        bc = shampoo_bias_correction2(step)
        gram_left!(outer, G, M, N)
        fold_factor!(L, Linv, outer, M, bc, work)
        gemm_tn!(outer, G, G, N, N, M)   # gram_right
        fold_factor!(R, Rinv, outer, N, bc, work)
        gemm_tn!(tmp, Linv, G, M, N, M)
        gemm_nn!(out, tmp, Rinv, M, N, N)
        step == steps && copyto!(pre, out)
        @inbounds for i in 1:gcount
            A[i] += G[i] * G[i]
        end
        @inbounds for i in 1:gcount
            tmp[i] = G[i] / (sqrt(A[i]) + kGraftEpsilon)
        end
        nrm_s = Float32(sqrt(frobenius_sq(out, gcount)))
        nrm_g = Float32(sqrt(frobenius_sq(tmp, gcount)))
        scale = nrm_g / (nrm_s + kGraftNormEps)
        @inbounds for i in 1:gcount
            out[i] *= scale
        end
    end
    copyto!(L_out, L); copyto!(R_out, R)
end

# ---------------------------------------------------------------------------

function main(args)
    if length(args) != 4 && length(args) != 5
        @printf("Usage: %s <rows> <cols> <steps> <verify> [newton-schulz|eigendecomposition|both]\n", PROGRAM_FILE)
        @printf("  rows x cols is one order-2 Shampoo block\n")
        return 1
    end
    M = parse(Int, args[1]); N = parse(Int, args[2])
    steps = parse(Int, args[3]); verify = parse(Int, args[4])
    method = length(args) == 5 ? args[5] : "both"
    run_ns = method == "newton-schulz" || method == "both"
    run_eigh = method == "eigendecomposition" || method == "both"
    if M < 1 || N < 1 || M > 8192 || N > 8192 || steps < 1
        println(stderr, "rows and cols must be in [1, 8192], steps >= 1")
        return 1
    end
    if !run_ns && !run_eigh
        println(stderr, "method must be newton-schulz, eigendecomposition, or both")
        return 1
    end

    lcount = M * M; rcount = N * N; gcount = M * N; nmax = max(M, N)
    G = Vector{Float32}(undef, gcount)
    out = Vector{Float32}(undef, gcount)
    gen = MT19937(19937)
    for i in 1:gcount
        G[i] = uniform_float(gen, -1.0f0, 1.0f0)
    end
    H = Float32[]
    if verify != 0
        H = Vector{Float32}(undef, gcount)
        for i in 1:gcount
            H[i] = uniform_float(gen, -1.0f0, 1.0f0)
        end
    end
    Gs = Vector{Float32}(undef, verify != 0 ? gcount : 0)
    pre = similar(Gs)

    d_G = JACC.array(Float32, gcount)
    d_L = JACC.zeros(Float32, lcount); d_R = JACC.zeros(Float32, rcount)
    d_Linv = JACC.array(Float32, lcount); d_Rinv = JACC.array(Float32, rcount)
    d_out = JACC.array(Float32, gcount)
    d_A = JACC.zeros(Float32, gcount)
    d_Y = JACC.array(Float32, nmax * nmax); d_Z = JACC.array(Float32, nmax * nmax)
    d_T = JACC.array(Float32, nmax * nmax); d_B = JACC.array(Float32, nmax * nmax)
    d_nrm = JACC.zeros(Float32, 2)
    part = JACC.zeros(Float64, kThreads)

    function run_step(bc, save_pre, use_eigh)
        rgemm(false, true, M, M, N, d_G, d_G, d_T, 1.0f0, 0.0f0)
        launch(lcount, axpy, d_L, d_T, kBeta2, kWeight)
        rgemm(true, false, N, N, M, d_G, d_G, d_T, 1.0f0, 0.0f0)
        launch(rcount, axpy, d_R, d_T, kBeta2, kWeight)

        launch(lcount, scale_div, d_Linv, d_L, bc)
        if use_eigh
            eigh_inverse_root(d_Linv, d_Y, d_Z, d_nrm, part, M)
        else
            inverse_root(d_Linv, d_Y, d_Z, d_T, d_B, d_nrm, part, M)
        end
        launch(rcount, scale_div, d_Rinv, d_R, bc)
        if use_eigh
            eigh_inverse_root(d_Rinv, d_Y, d_Z, d_nrm, part, N)
        else
            inverse_root(d_Rinv, d_Y, d_Z, d_T, d_B, d_nrm, part, N)
        end

        rgemm(true, false, M, N, M, d_Linv, d_G, d_T, 1.0f0, 0.0f0)
        rgemm(false, false, M, N, N, d_T, d_Rinv, d_out, 1.0f0, 0.0f0)
        save_pre && copyto!(pre, 1, d_out, 1, gcount)

        launch(gcount, square_accum, d_A, d_G)
        launch(gcount, graft_direction, d_T, d_G, d_A, kGraftEpsilon)
        frobenius_nrm(d_out, d_nrm, 1, gcount, part)
        frobenius_nrm(d_T, d_nrm, 2, gcount, part)
        launch(gcount, scale_by_graft, d_out, d_nrm)
    end

    function reset!()
        copyto!(d_G, G)
        fill!(d_L, 0.0f0); fill!(d_R, 0.0f0); fill!(d_A, 0.0f0)
    end

    # JIT warm-up of both paths (untimed; the state is reset before timing)
    reset!()
    run_ns && run_step(shampoo_bias_correction2(1), false, false)
    run_eigh && run_step(shampoo_bias_correction2(1), false, true)
    JACC.synchronize()

    rc = 0
    names = ("newton-schulz", "eigendecomposition")
    selected = (run_ns, run_eigh)
    for mi in 1:2
        selected[mi] || continue
        use_eigh = mi == 2
        reset!()
        JACC.synchronize()
        t = elapsed_ns() do
            for step in 1:steps
                if verify != 0
                    shampoo_gradient_at_step!(Gs, G, H, gcount, step)
                    copyto!(d_G, Gs)
                end
                run_step(shampoo_bias_correction2(step), verify != 0 && step == steps, use_eigh)
            end
        end
        ms = t * 1e-6
        @printf("rows %d cols %d steps %d method %s\n", M, N, steps, names[mi])
        @printf("Average shampoo step time (%s) %f (ms)\n", names[mi], ms / steps)
        copyto!(out, 1, d_out, 1, gcount)
        if verify != 0
            Lh = Array(d_L); Rh = Array(d_R)
            ref_L = Vector{Float32}(undef, lcount); ref_R = Vector{Float32}(undef, rcount)
            ref_pre = Vector{Float32}(undef, gcount); ref = Vector{Float32}(undef, gcount)
            ref_shampoo!(ref_L, ref_R, ref_pre, ref, G, H, M, N, steps)
            ok = shampoo_match("L", Lh, ref_L, lcount) &&
                 shampoo_match("R", Rh, ref_R, rcount) &&
                 shampoo_match("pre-graft", pre, ref_pre, gcount) &&
                 shampoo_match("grafted", out, ref, gcount)
            @printf("%s %s\n", names[mi], ok ? "PASS" : "FAIL")
            if !ok
                rc = 1
                break
            end
        end
    end
    return rc
end

exit(main(ARGS))
