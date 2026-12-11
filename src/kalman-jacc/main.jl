# kalman: batched Kalman filter + forecast, one series per work item (rd = 8).
# Ported from kalman-cuda. Usage: julia --project=../jacc-common main.jl <#series> <#observations> <forecast steps> <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs, @ntuple
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const rd = 8
const rd2 = rd * rd
const M = NTuple{64, Float64}
const V = NTuple{8, Float64}

# Thread-local matrices are column-major tuples; @ntuple/@nexprs index from 1.
# nvcc contracts `sum += a * b` into FMA: muladd in the kernel helpers.

# out = A * B (bT: B transposed)
@inline MM_l(A::M, B::M) =
    @ntuple 64 idx -> begin
        i = (idx - 1) % 8; j = (idx - 1) ÷ 8
        s = 0.0
        @nexprs 8 k -> (s = muladd(A[i + (k - 1) * 8 + 1], B[(k - 1) + j * 8 + 1], s))
        s
    end
@inline MM_lT(A::M, B::M) =
    @ntuple 64 idx -> begin
        i = (idx - 1) % 8; j = (idx - 1) ÷ 8
        s = 0.0
        @nexprs 8 k -> (s = muladd(A[i + (k - 1) * 8 + 1], B[j + (k - 1) * 8 + 1], s))
        s
    end
@inline Mv_l(A::M, v::V) =
    @ntuple 8 i -> begin
        s = 0.0
        @nexprs 8 j -> (s = muladd(A[(i - 1) + (j - 1) * 8 + 1], v[j], s))
        s
    end
@inline Mv_l(alpha, A::M, v::V) =
    @ntuple 8 i -> begin
        s = 0.0
        @nexprs 8 j -> (s = muladd(A[(i - 1) + (j - 1) * 8 + 1], v[j], s))
        alpha * s
    end
# Z * P * Z'
@inline function ZPZ(P::M, Z::V)
    s = 0.0
    @nexprs 8 i -> (@nexprs 8 j -> (s = muladd(P[(j - 1) * 8 + i] * Z[i], Z[j], s)))
    return s
end
# l_alpha[n_diff] += mu
@inline add_at(a::V, n, mu) = @ntuple 8 k -> (k == n + 1 ? a[k] + mu : a[k])
@inline addM(A::M, B::M) = @ntuple 64 k -> A[k] + B[k]
@inline loadM(a, off) = @inbounds @ntuple 64 k -> a[off + k]
@inline loadV(a, off) = @inbounds @ntuple 8 k -> a[off + k]

@inline function kalman(tid, ys, nobs, T, Z, RQR, P, alpha, intercept, d_mu, batch_size,
                        vs, Fs, sum_logFs, n_diff, fc_steps, d_fc, conf_int, d_F_fc)
    bid = (tid - 1) % Int32
    bid < batch_size || return nothing
    b_rd_offset = bid * Int32(rd)
    b_rd2_offset = bid * Int32(rd2)
    l_RQR = loadM(RQR, b_rd2_offset)
    l_T = loadM(T, b_rd2_offset)
    l_P = loadM(P, b_rd2_offset)
    l_Z = n_diff > 0 ? loadV(Z, b_rd_offset) : ntuple(_ -> 0.0, Val(8))
    l_alpha = loadV(alpha, b_rd_offset)

    b_sum_logFs = 0.0
    b = bid * nobs
    @inbounds mu = intercept ? d_mu[bid+1] : 0.0

    @inbounds for it in Int32(0):nobs-Int32(1)
        # 1. v = y - Z*alpha
        vs_it = ys[b+it+1]
        if n_diff == 0
            vs_it -= l_alpha[1]
        else
            @nexprs 8 i -> (vs_it = muladd(-l_alpha[i], l_Z[i], vs_it))
        end
        vs[b+it+1] = vs_it

        # 2. F = Z*P*Z'
        _Fs = n_diff == 0 ? l_P[1] : ZPZ(l_P, l_Z)
        Fs[b+it+1] = _Fs
        if it >= n_diff
            b_sum_logFs += log(_Fs)
        end

        # 3. K = 1/Fs * T*P*Z'
        l_TP = MM_l(l_T, l_P)
        _1_Fs = 1.0 / _Fs
        l_K = n_diff == 0 ? (@ntuple 8 i -> _1_Fs * l_TP[i]) : Mv_l(_1_Fs, l_TP, l_Z)

        # 4. alpha = T*alpha + K*vs + c
        l_tmp = Mv_l(l_T, l_alpha)
        l_alpha = @ntuple 8 i -> muladd(l_K[i], vs_it, l_tmp[i])
        l_alpha = add_at(l_alpha, n_diff, mu)

        # 5. L = T - K * Z
        l_L = if n_diff == 0
            @ntuple 64 k -> (k <= 8 ? l_T[k] - l_K[k] : l_T[k])
        else
            @ntuple 64 k -> muladd(-l_K[(k - 1) % 8 + 1], l_Z[(k - 1) ÷ 8 + 1], l_T[k])
        end

        # 6. P = T*P*L' + RQR
        l_P = addM(MM_lT(l_TP, l_L), l_RQR)
    end
    @inbounds sum_logFs[bid+1] = b_sum_logFs

    # Forecast
    @inbounds for it in Int32(0):fc_steps-Int32(1)
        if n_diff == 0
            d_fc[bid*fc_steps+it+1] = l_alpha[1]
        else
            pred = 0.0
            @nexprs 8 i -> (pred = muladd(l_alpha[i], l_Z[i], pred))
            d_fc[bid*fc_steps+it+1] = pred
        end

        l_alpha = add_at(Mv_l(l_T, l_alpha), n_diff, mu)

        if conf_int
            d_F_fc[bid*fc_steps+it+1] = n_diff == 0 ? l_P[1] : ZPZ(l_P, l_Z)
            l_TP = MM_l(l_T, l_P)
            l_P = addM(MM_lT(l_TP, l_T), l_RQR)
        end
    end
    return nothing
end

# CPU reference (reference.h), plain arithmetic on per-series scratch vectors.
function MM_l_ref!(A, B, out, bT)
    for i in 0:rd-1, j in 0:rd-1
        s = 0.0
        for k in 0:rd-1
            Aik = A[i+k*rd+1]
            Bkj = bT ? B[j+k*rd+1] : B[k+j*rd+1]
            s += Aik * Bkj
        end
        out[i+j*rd+1] = s
    end
end
function Mv_l_ref!(alpha, A, v, out)
    for i in 0:rd-1
        s = 0.0
        for j in 0:rd-1
            s += A[i+j*rd+1] * v[j+1]
        end
        out[i+1] = alpha * s
    end
end
function ZPZ_ref(P, Z)
    s = 0.0
    for i in 0:rd-1, j in 0:rd-1
        s += P[j*rd+i+1] * Z[i+1] * Z[j+1]
    end
    return s
end

function kalman_ref(ys, nobs, T, Z, RQR, P, alpha, intercept, d_mu, batch_size,
                    vs, Fs, sum_logFs, n_diff, fc_steps, d_fc, conf_int, d_F_fc)
    Threads.@threads for bid in 0:batch_size-1
        l_RQR = RQR[bid*rd2+1:bid*rd2+rd2]
        l_T = T[bid*rd2+1:bid*rd2+rd2]
        l_P = P[bid*rd2+1:bid*rd2+rd2]
        l_Z = n_diff > 0 ? Z[bid*rd+1:bid*rd+rd] : zeros(rd)
        l_alpha = alpha[bid*rd+1:bid*rd+rd]
        l_K = zeros(rd)
        l_tmp = zeros(rd2)
        l_TP = zeros(rd2)
        b_sum_logFs = 0.0
        b = bid * nobs
        mu = intercept ? d_mu[bid+1] : 0.0
        for it in 0:nobs-1
            vs_it = ys[b+it+1]
            if n_diff == 0
                vs_it -= l_alpha[1]
            else
                for i in 1:rd
                    vs_it -= l_alpha[i] * l_Z[i]
                end
            end
            vs[b+it+1] = vs_it
            _Fs = n_diff == 0 ? l_P[1] : ZPZ_ref(l_P, l_Z)
            Fs[b+it+1] = _Fs
            if it >= n_diff
                b_sum_logFs += _Fs < 0 ? NaN : log(_Fs)  # C log: NaN, not DomainError
            end
            MM_l_ref!(l_T, l_P, l_TP, false)
            _1_Fs = 1.0 / _Fs
            if n_diff == 0
                for i in 1:rd
                    l_K[i] = _1_Fs * l_TP[i]
                end
            else
                Mv_l_ref!(_1_Fs, l_TP, l_Z, l_K)
            end
            Mv_l_ref!(1.0, l_T, l_alpha, l_tmp)
            for i in 1:rd
                l_alpha[i] = l_tmp[i] + l_K[i] * vs_it
            end
            l_alpha[n_diff+1] += mu
            l_tmp .= l_T
            if n_diff == 0
                for i in 1:rd
                    l_tmp[i] -= l_K[i]
                end
            else
                for i in 0:rd-1, j in 0:rd-1
                    l_tmp[j*rd+i+1] -= l_K[i+1] * l_Z[j+1]
                end
            end
            MM_l_ref!(l_TP, l_tmp, l_P, true)
            l_P .+= l_RQR
        end
        sum_logFs[bid+1] = b_sum_logFs
        for it in 0:fc_steps-1
            if n_diff == 0
                d_fc[bid*fc_steps+it+1] = l_alpha[1]
            else
                pred = 0.0
                for i in 1:rd
                    pred += l_alpha[i] * l_Z[i]
                end
                d_fc[bid*fc_steps+it+1] = pred
            end
            Mv_l_ref!(1.0, l_T, l_alpha, l_tmp)  # alpha = 1.0 * sum: exact
            l_alpha .= view(l_tmp, 1:rd)
            l_alpha[n_diff+1] += mu
            if conf_int
                d_F_fc[bid*fc_steps+it+1] = n_diff == 0 ? l_P[1] : ZPZ_ref(l_P, l_Z)
                MM_l_ref!(l_T, l_P, l_TP, false)
                MM_l_ref!(l_TP, l_T, l_P, true)
                l_P .+= l_RQR
            end
        end
    end
end

function reference(nseries, nobs, ys, T, Z, RQR, P, alpha, mu, d_F_fc, intercept, n_diff, fc_steps, conf_int)
    vs = zeros(nseries * nobs)
    Fs = zeros(nseries * nobs)
    sum_logFs = zeros(nseries)
    fc = zeros(fc_steps * nseries)
    F_fc = zeros(fc_steps * nseries)
    kalman_ref(ys, nobs, T, Z, RQR, P, alpha, true, mu, nseries, vs, Fs, sum_logFs,
               n_diff, fc_steps, fc, true, F_fc)
    ok = true
    for i in 1:fc_steps*nseries
        if abs(F_fc[i] - d_F_fc[i]) > 1e-3
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <#series> <#observations> <forcast steps> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nseries = parse(Int, args[1])
    nobs = parse(Int, args[2])
    fc_steps = parse(Int, args[3])
    repeat = parse(Int, args[4])

    g = CRand(123)
    rnd() = Float64(crand(g)) / Float64(2147483647)
    RQR = [rnd() for _ in 1:rd2*nseries]
    T = ones(rd2 * nseries)
    P = [rnd() for _ in 1:rd2*nseries]
    Z = [rnd() for _ in 1:rd*nseries]
    alpha = [rnd() for _ in 1:rd*nseries]
    ys = [rnd() for _ in 1:nobs*nseries]
    mu = [rnd() for _ in 1:nseries]
    F_fc = zeros(fc_steps * nseries)

    d_RQR = JACC.array(RQR); d_T = JACC.array(T); d_P = JACC.array(P)
    d_Z = JACC.array(Z); d_alpha = JACC.array(alpha); d_ys = JACC.array(ys); d_mu = JACC.array(mu)
    d_vs = JACC.array(Float64, nseries * nobs)
    d_Fs = JACC.array(Float64, nseries * nobs)
    d_sum_logFs = JACC.array(Float64, nseries)
    d_fc = JACC.array(Float64, max(fc_steps * nseries, 1))
    d_F_fc = JACC.array(Float64, max(fc_steps * nseries, 1))

    launch(n_diff) = JACC.parallel_for(range = nseries, f = kalman,
        args = (d_ys, Int32(nobs), d_T, d_Z, d_RQR, d_P, d_alpha, true, d_mu, Int32(nseries),
                d_vs, d_Fs, d_sum_logFs, Int32(n_diff), Int32(fc_steps), d_fc, true, d_F_fc),
        sync = false, threads = 256, shmem_size = 0)
    launch(0)  # JIT warm-up (writes outputs only)

    for n_diff in 0:rd-1
        time = elapsed_ns() do
            for i in 1:repeat
                launch(n_diff)
            end
        end
        @printf("Average kernel execution time (n_diff = %d): %f (s)\n", n_diff,
                Float64(Float32(time * 1.0f-9)) / repeat)
        copyto!(F_fc, 1, d_F_fc, 1, fc_steps * nseries)
        reference(nseries, nobs, ys, T, Z, RQR, P, alpha, mu, F_fc, true, n_diff, fc_steps, true)
    end
end

main(ARGS)
