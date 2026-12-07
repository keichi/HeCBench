# aop: American option pricing by Longstaff-Schwartz Monte Carlo (double precision).
# Ported from aop-cuda. Usage: julia --project=../jacc-common main.jl [-timesteps n] [-paths nK] [-runs n]
#   [-T x] [-S0 x] [-K x] [-r x] [-sigma x] [-call]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_GRID_SIZE = 2048

struct PayoffCall
    m_K::Float64
end
struct PayoffPut
    m_K::Float64
end
@inline fmax(a::Float64, b::Float64) = a > b ? a : b  # b is never NaN here
@inline (p::PayoffCall)(S) = fmax(S - p.m_K, 0.0)
@inline (p::PayoffPut)(S) = fmax(p.m_K - S, 0.0)
@inline is_in_the_money(p::PayoffCall, S) = S > p.m_K
@inline is_in_the_money(p::PayoffPut, S) = S < p.m_K

# std::normal_distribution<double> driven by std::default_random_engine
# (minstd_rand0), libstdc++: Marsaglia polar method, generate_canonical<double, 53>
# takes two draws. HeCBenchJACC only has the float version.
mutable struct NormalDouble
    saved::Float64
    available::Bool
end
function canonical_double(g::MinStdRand0)
    R = 2147483646.0
    s = Float64(g() - UInt32(1)) + Float64(g() - UInt32(1)) * R
    u = s / (R * R)
    return u >= 1.0 ? prevfloat(1.0) : u
end
clog(x::Float64) = ccall(:log, Float64, (Float64,), x)  # glibc, bit-exact with the C++ host
function (d::NormalDouble)(g)
    if d.available
        d.available = false
        return d.saved
    end
    local x::Float64, y::Float64, r2::Float64
    while true
        x = 2.0 * canonical_double(g) - 1.0
        y = 2.0 * canonical_double(g) - 1.0
        r2 = x * x + y * y
        (r2 > 1.0 || r2 == 0.0) || break
    end
    mult = sqrt(-2 * clog(r2) / r2)
    d.saved = x * mult
    d.available = true
    return y * mult
end

@inline function generate_paths_kernel(path, num_timesteps::Int32, num_paths::Int32, payoff, dt::Float64,
                                       S0::Float64, r::Float64, sigma::Float64, samples, paths)
    r_min_half_sigma_sq_dt = (r - 0.5 * sigma * sigma) * dt
    sigma_sqrt_dt = sigma * sqrt(dt)
    S = S0
    offset = (path - 1) % Int32 + Int32(1)
    for _ in Int32(0):(num_timesteps - Int32(2))
        @inbounds S = S * exp(muladd(sigma_sqrt_dt, samples[offset], r_min_half_sigma_sq_dt))
        @inbounds paths[offset] = S
        offset += num_paths
    end
    @inbounds S = S * exp(muladd(sigma_sqrt_dt, samples[offset], r_min_half_sigma_sq_dt))
    @inbounds paths[offset] = payoff(S)
    return nothing
end

# C sqrt: NaN for negative input (Julia throws DomainError)
@inline csqrt(x::Float64) = x >= 0.0 ? sqrt(x) : NaN

# assemble_R + svd_3x3 of the CUDA code for one timestep: x0, x1, x2 are the
# first three in-the-money prices (0 if missing); returns the 12 values the
# kernel stores (R00 R01 R02 R11 R12 R22, then W).
@inline function svd_3x3(m::Int32, sx, sy, sz, sw, x0, x1, x2)
    # Assemble R.
    x0_sq = x0 * x0
    sum1 = sx - x0
    sum2 = sy - x0_sq
    sum3 = sz - x0_sq * x0
    sum4 = sw - x0_sq * x0_sq

    m_as_dbl = Float64(m)
    sigma = m_as_dbl - 1.0
    mu = csqrt(m_as_dbl)
    v0 = -sigma / (1.0 + mu)
    v0_sq = v0 * v0
    beta = 2.0 * v0_sq / (sigma + v0_sq)
    inv_v0 = 1.0 / v0
    one_min_beta = 1.0 - beta
    beta_div_v0 = beta * inv_v0

    R00 = mu
    R01 = one_min_beta * x0 - beta_div_v0 * sum1
    R02 = one_min_beta * x0_sq - beta_div_v0 * sum2

    beta_div_v0_sq = beta_div_v0 * inv_v0
    c1 = beta_div_v0_sq * sum1 + beta_div_v0 * x0
    c2 = beta_div_v0_sq * sum2 + beta_div_v0 * x0_sq

    # 2nd step of QR.
    x1_sq = x1 * x1
    sum1 -= x1
    sum2 -= x1_sq
    sum3 -= x1_sq * x1
    sum4 -= x1_sq * x1_sq

    x0 = x1 - c1
    x0_sq = x0 * x0
    sigma = sum2 - 2.0 * c1 * sum1 + (m_as_dbl - 2.0) * c1 * c1
    if abs(sigma) < 1.0e-16
        beta = 0.0
    else
        mu = csqrt(x0_sq + sigma)
        v0 = x0 <= 0.0 ? x0 - mu : -sigma / (x0 + mu)
        v0_sq = v0 * v0
        beta = 2.0 * v0_sq / (sigma + v0_sq)
    end
    inv_v0 = 1.0 / v0
    beta_div_v0 = beta * inv_v0

    c3 = (sum3 - c1 * sum2 - c2 * sum1 + (m_as_dbl - 2.0) * c1 * c2) * beta_div_v0
    c4 = (x1_sq - c2) * beta_div_v0 + c3 * inv_v0
    c5 = c1 * c4 - c2
    one_min_beta = 1.0 - beta

    R11 = one_min_beta * x0 - beta_div_v0 * sigma
    R12 = one_min_beta * (x1_sq - c2) - c3

    # 3rd step of QR.
    x2_sq = x2 * x2
    sum1 -= x2
    sum2 -= x2_sq
    sum3 -= x2_sq * x2
    sum4 -= x2_sq * x2_sq

    x0 = x2_sq - c4 * x2 + c5
    sigma = sum4 - 2.0 * c4 * sum3 + (c4 * c4 + 2.0 * c5) * sum2 - 2.0 * c4 * c5 * sum1 + (m_as_dbl - 3.0) * c5 * c5
    if abs(sigma) < 1.0e-12
        beta = 0.0
    else
        mu = csqrt(x0 * x0 + sigma)
        v0 = x0 <= 0.0 ? x0 - mu : -sigma / (x0 + mu)
        v0_sq = v0 * v0
        beta = 2.0 * v0_sq / (sigma + v0_sq)
    end
    R22 = (1.0 - beta) * x0 - (beta / v0) * sigma

    # Eigenvalues/eigenvectors of A = R^T R by Jacobi rotations.
    A00 = R00 * R00
    A01 = R00 * R01
    A02 = R00 * R02
    A11 = R01 * R01 + R11 * R11
    A12 = R01 * R02 + R11 * R12
    A22 = R02 * R02 + R12 * R12 + R22 * R22

    V00 = 1.0; V01 = 0.0; V02 = 0.0
    V10 = 0.0; V11 = 1.0; V12 = 0.0
    V20 = 0.0; V21 = 0.0; V22 = 1.0

    max_iters = 16
    tolerance = 1.0e-12
    iter = 0
    while csqrt(2.0 * (A01 * A01 + A02 * A02 + A12 * A12)) >= tolerance && iter < max_iters
        # p=0, q=1
        c = 1.0; s = 0.0
        if A01 != 0.0
            tau = (A11 - A00) / (2.0 * A01)
            sgn = tau < 0.0 ? -1.0 : 1.0
            t = sgn / (sgn * tau + csqrt(1.0 + tau * tau))
            c = 1.0 / csqrt(1.0 + t * t)
            s = t * c
        end
        B00 = c * A00 - s * A01
        B01 = s * A00 + c * A01
        B10 = c * A01 - s * A11
        B11 = s * A01 + c * A11
        B02 = A02
        A00 = c * B00 - s * B10
        A01 = c * B01 - s * B11
        A11 = s * B01 + c * B11
        A02 = c * B02 - s * A12
        A12 = s * B02 + c * A12
        B00 = c * V00 - s * V01; V01 = s * V00 + c * V01; V00 = B00
        B10 = c * V10 - s * V11; V11 = s * V10 + c * V11; V10 = B10
        B20 = c * V20 - s * V21; V21 = s * V20 + c * V21; V20 = B20

        # p=0, q=2
        c = 1.0; s = 0.0
        if A02 != 0.0
            tau = (A22 - A00) / (2.0 * A02)
            sgn = tau < 0.0 ? -1.0 : 1.0
            t = sgn / (sgn * tau + csqrt(1.0 + tau * tau))
            c = 1.0 / csqrt(1.0 + t * t)
            s = t * c
        end
        B00 = c * A00 - s * A02
        B01 = c * A01 - s * A12
        B02 = s * A00 + c * A02
        B20 = c * A02 - s * A22
        B22 = s * A02 + c * A22
        A00 = c * B00 - s * B20
        A12 = s * A01 + c * A12
        A02 = c * B02 - s * B22
        A22 = s * B02 + c * B22
        A01 = B01
        B00 = c * V00 - s * V02; V02 = s * V00 + c * V02; V00 = B00
        B10 = c * V10 - s * V12; V12 = s * V10 + c * V12; V10 = B10
        B20 = c * V20 - s * V22; V22 = s * V20 + c * V22; V20 = B20

        # p=1, q=2
        c = 1.0; s = 0.0
        if A12 != 0.0
            tau = (A22 - A11) / (2.0 * A12)
            sgn = tau < 0.0 ? -1.0 : 1.0
            t = sgn / (sgn * tau + csqrt(1.0 + tau * tau))
            c = 1.0 / csqrt(1.0 + t * t)
            s = t * c
        end
        B02 = s * A01 + c * A02
        B11 = c * A11 - s * A12
        B12 = s * A11 + c * A12
        B21 = c * A12 - s * A22
        B22 = s * A12 + c * A22
        A01 = c * A01 - s * A02
        A02 = B02
        A11 = c * B11 - s * B21
        A12 = c * B12 - s * B22
        A22 = s * B12 + c * B22
        B01 = c * V01 - s * V02; V02 = s * V01 + c * V02; V01 = B01
        B11 = c * V11 - s * V12; V12 = s * V11 + c * V12; V11 = B11
        B21 = c * V21 - s * V22; V22 = s * V21 + c * V22; V21 = B21
        iter += 1
    end

    # Swap the columns to have S[0] >= S[1] >= S[2].
    if A00 < A11
        A00, A11 = A11, A00; V00, V01 = V01, V00; V10, V11 = V11, V10; V20, V21 = V21, V20
    end
    if A00 < A22
        A00, A22 = A22, A00; V00, V02 = V02, V00; V10, V12 = V12, V10; V20, V22 = V22, V20
    end
    if A11 < A22
        A11, A22 = A22, A11; V01, V02 = V02, V01; V11, V12 = V12, V11; V21, V22 = V22, V21
    end

    inv_S0 = abs(A00) < 1.0e-12 ? 0.0 : 1.0 / A00
    inv_S1 = abs(A11) < 1.0e-12 ? 0.0 : 1.0 / A11
    inv_S2 = abs(A22) < 1.0e-12 ? 0.0 : 1.0 / A22

    U00 = V00 * inv_S0; U01 = V01 * inv_S1; U02 = V02 * inv_S2
    U10 = V10 * inv_S0; U11 = V11 * inv_S1; U12 = V12 * inv_S2
    U20 = V20 * inv_S0; U21 = V21 * inv_S1; U22 = V22 * inv_S2

    B00 = U00 * V00 + U01 * V01 + U02 * V02
    B01 = U00 * V10 + U01 * V11 + U02 * V12
    B02 = U00 * V20 + U01 * V21 + U02 * V22
    B11 = U10 * V10 + U11 * V11 + U12 * V12
    B12 = U10 * V20 + U11 * V21 + U12 * V22
    B22 = U20 * V20 + U21 * V21 + U22 * V22

    return (R00, R01, R02, R11, R12, R22,
            B00 * R00 + B01 * R01 + B02 * R02,
            B01 * R11 + B02 * R12,
            B02 * R22,
            B11 * R11 + B12 * R12,
            B12 * R22,
            B22 * R22)
end

# prepare_svd_kernel runs one block per timestep: a block-wide scan finds the
# first three in-the-money paths and block reductions sum m, x, x^2, x^3, x^4.
# Here: one launch over (timestep, lane) work items (the lanes stride over
# the paths like the CUDA threads) adding their partial sums atomically, then
# one launch over timesteps that scans for the first three paths and does
# the SVD.
const SVD_LANES = 256
@inline function svd_sums_kernel(t, num_paths::Int32, payoff, paths, m_acc, sums_acc)
    timestep, lane = divrem((t - 1) % Int32, Int32(SVD_LANES))
    offset = timestep * num_paths
    m = Int32(0)
    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0
    path = lane
    while path < num_paths
        @inbounds S = paths[offset + path + Int32(1)]
        if is_in_the_money(payoff, S)
            m += Int32(1)
            x_sq = S * S
            s1 += S; s2 += x_sq; s3 += x_sq * S; s4 += x_sq * x_sq
        end
        path += Int32(SVD_LANES)
    end
    if m != Int32(0)
        JACC.@atomic :monotonic m_acc[timestep + Int32(1)] += m
        b = Int32(4) * timestep
        JACC.@atomic :monotonic sums_acc[b + Int32(1)] += s1
        JACC.@atomic :monotonic sums_acc[b + Int32(2)] += s2
        JACC.@atomic :monotonic sums_acc[b + Int32(3)] += s3
        JACC.@atomic :monotonic sums_acc[b + Int32(4)] += s4
    end
    return nothing
end

@inline function prepare_svd_kernel(t, num_paths::Int32, min_in_the_money::Int32, payoff, paths,
                                    m_acc, sums_acc, all_out_of_the_money, svds)
    timestep = (t - 1) % Int32
    offset = timestep * num_paths
    @inbounds m = m_acc[t]
    if m < min_in_the_money
        @inbounds all_out_of_the_money[t] = Int32(1)
        return nothing
    end
    x0 = 0.0; x1 = 0.0; x2 = 0.0
    found = Int32(0)
    path = Int32(0)
    while path < num_paths && found < Int32(3)
        @inbounds S = paths[offset + path + Int32(1)]
        if is_in_the_money(payoff, S)
            found == Int32(0) ? (x0 = S) : found == Int32(1) ? (x1 = S) : (x2 = S)
            found += Int32(1)
        end
        path += Int32(1)
    end
    b = Int32(4) * timestep
    @inbounds v = svd_3x3(m, sums_acc[b + Int32(1)], sums_acc[b + Int32(2)], sums_acc[b + Int32(3)],
                          sums_acc[b + Int32(4)], x0, x1, x2)
    o = Int32(16) * timestep
    Base.Cartesian.@nexprs 12 k -> (@inbounds svds[o + Int32(k)] = v[k])
    return nothing
end

# compute_partial_beta_kernel: 128 x 128 threads striding over the paths;
# each work item stores its partial sums (the block sums are taken by
# final_beta_kernel).
const BETA_THREADS = 128 * 128
@inline function partial_beta_kernel(g, num_paths::Int32, payoff, svds, svd_off::Int32, paths,
                                     path_off::Int32, cf_off::Int32, all_out_of_the_money,
                                     flag::Int32, partial)
    @inbounds all_out_of_the_money[flag] != Int32(0) && return nothing
    @inbounds begin
        R00 = svds[svd_off + Int32(1)]; R01 = svds[svd_off + Int32(2)]; R02 = svds[svd_off + Int32(3)]
        R11 = svds[svd_off + Int32(4)]; R12 = svds[svd_off + Int32(5)]; R22 = svds[svd_off + Int32(6)]
        W00 = svds[svd_off + Int32(7)]; W01 = svds[svd_off + Int32(8)]; W02 = svds[svd_off + Int32(9)]
        W11 = svds[svd_off + Int32(10)]; W12 = svds[svd_off + Int32(11)]; W22 = svds[svd_off + Int32(12)]
    end
    # __drcp_rn is the correctly rounded reciprocal
    inv_R00 = R00 != 0.0 ? 1.0 / R00 : 0.0
    inv_R11 = R11 != 0.0 ? 1.0 / R11 : 0.0
    inv_R22 = R22 != 0.0 ? 1.0 / R22 : 0.0
    inv_R01 = inv_R00 * inv_R11 * R01
    inv_R02 = inv_R00 * inv_R22 * R02
    inv_R12 = inv_R22 * R12
    inv_W00 = W00 * inv_R00
    beta0 = 0.0; beta1 = 0.0; beta2 = 0.0
    path = (g - 1) % Int32
    while path < num_paths
        @inbounds S = paths[path_off + path + Int32(1)]
        Q1i = inv_R11 * S - inv_R01
        Q2i = inv_R22 * S * S - inv_R02 - Q1i * inv_R12
        WI0 = inv_W00 + W01 * Q1i + W02 * Q2i
        WI1 = W11 * Q1i + W12 * Q2i
        WI2 = W22 * Q2i
        cashflow = is_in_the_money(payoff, S) ? (@inbounds paths[cf_off + path + Int32(1)]) : 0.0
        beta0 = muladd(WI0, cashflow, beta0)
        beta1 = muladd(WI1, cashflow, beta1)
        beta2 = muladd(WI2, cashflow, beta2)
        path += Int32(BETA_THREADS)
    end
    @inbounds partial[g] = beta0
    @inbounds partial[g + BETA_THREADS] = beta1
    @inbounds partial[g + 2 * BETA_THREADS] = beta2
    return nothing
end

# Block sums of the partials (one work item per CUDA block of 128), added
# atomically into this timestep's beta (zeroed before the run).
@inline function final_beta_kernel(b, all_out_of_the_money, flag::Int32, partial, beta, beta_off::Int32)
    @inbounds all_out_of_the_money[flag] != Int32(0) && return nothing
    s0 = 0.0; s1 = 0.0; s2 = 0.0
    o = ((b - 1) % Int32) * Int32(128)
    for k in Int32(1):Int32(128)
        @inbounds s0 += partial[o + k]
        @inbounds s1 += partial[o + k + Int32(BETA_THREADS)]
        @inbounds s2 += partial[o + k + Int32(2 * BETA_THREADS)]
    end
    JACC.@atomic :monotonic beta[beta_off + Int32(1)] += s0
    JACC.@atomic :monotonic beta[beta_off + Int32(2)] += s1
    JACC.@atomic :monotonic beta[beta_off + Int32(3)] += s2
    return nothing
end

@inline function update_cashflow_kernel(p, payoff_object, exp_min_r_dt::Float64, beta, beta_off::Int32,
                                        paths, path_off::Int32, cf_off::Int32, all_out_of_the_money, flag::Int32)
    path = (p - 1) % Int32 + Int32(1)
    @inbounds old_cashflow = exp_min_r_dt * paths[cf_off + path]
    if @inbounds all_out_of_the_money[flag] != Int32(0)
        @inbounds paths[cf_off + path] = old_cashflow
        return nothing
    end
    @inbounds beta0, beta1, beta2 = beta[beta_off + Int32(1)], beta[beta_off + Int32(2)], beta[beta_off + Int32(3)]
    @inbounds S = paths[path_off + path]
    S2 = S * S
    payoff = payoff_object(S)
    estimated_payoff = muladd(beta2, S2, muladd(beta1, S, beta0))
    estimated_payoff *= exp_min_r_dt
    if payoff <= 1.0e-8 || payoff <= estimated_payoff
        payoff = old_cashflow
    end
    @inbounds paths[cf_off + path] = payoff
    return nothing
end

@inline function partial_sums_kernel(b, num_paths::Int32, paths, cf_off::Int32, sums)
    o = ((b - 1) % Int32) * Int32(128)
    s = 0.0
    for k in Int32(0):Int32(127)
        o + k < num_paths && (@inbounds s += paths[cf_off + o + k + Int32(1)])
    end
    @inbounds sums[b] = s
    return nothing
end

# compute_final_sum_kernel's block sum, done by a single work item.
@inline function final_sum_kernel(t, num_paths::Int32, num_blocks::Int32, exp_min_r_dt::Float64, sums, price)
    s = 0.0
    for k in Int32(1):num_blocks
        @inbounds s += sums[k]
    end
    @inbounds price[1] = exp_min_r_dt * s / Float64(num_paths)
    return nothing
end

function do_run(h_samples, num_timesteps, num_paths, payoff, dt, S0, r, sigma, d)
    copyto!(d.samples, 1, h_samples, 1, num_timesteps * num_paths)
    T, P = Int32(num_timesteps), Int32(num_paths)
    JACC.parallel_for(range = num_paths, f = generate_paths_kernel,
                      args = (T, P, payoff, dt, S0, r, sigma, d.samples, d.paths),
                      sync = false, threads = 256, shmem_size = 0)

    fill!(d.all_out_of_the_money, Int32(0))
    fill!(d.m_acc, Int32(0))
    fill!(d.sums_acc, 0.0)
    fill!(d.beta, 0.0)
    JACC.parallel_for(range = (num_timesteps - 1) * SVD_LANES, f = svd_sums_kernel,
                      args = (P, payoff, d.paths, d.m_acc, d.sums_acc),
                      sync = false, threads = SVD_LANES, shmem_size = 0)
    JACC.parallel_for(range = num_timesteps - 1, f = prepare_svd_kernel,
                      args = (P, Int32(4), payoff, d.paths, d.m_acc, d.sums_acc, d.all_out_of_the_money, d.svds),
                      sync = false, threads = 128, shmem_size = 0)

    exp_min_r_dt = exp(-r * dt)
    cf_off = Int32((num_timesteps - 1) * num_paths)
    for timestep in (num_timesteps - 2):-1:0
        flag = Int32(timestep + 1)
        path_off = Int32(timestep * num_paths)
        beta_off = Int32(3 * timestep)
        JACC.parallel_for(range = BETA_THREADS, f = partial_beta_kernel,
                          args = (P, payoff, d.svds, Int32(16 * timestep), d.paths, path_off, cf_off,
                                  d.all_out_of_the_money, flag, d.partial),
                          sync = false, threads = 128, shmem_size = 0)
        JACC.parallel_for(range = 128, f = final_beta_kernel,
                          args = (d.all_out_of_the_money, flag, d.partial, d.beta, beta_off),
                          sync = false, threads = 128, shmem_size = 0)
        JACC.parallel_for(range = num_paths, f = update_cashflow_kernel,
                          args = (payoff, exp_min_r_dt, d.beta, beta_off, d.paths, path_off, cf_off,
                                  d.all_out_of_the_money, flag),
                          sync = false, threads = 128, shmem_size = 0)
    end

    grid_dim = cld(num_paths, 128)
    JACC.parallel_for(range = grid_dim, f = partial_sums_kernel, args = (P, d.paths, cf_off, d.temp_storage),
                      sync = false, threads = 128, shmem_size = 0)
    JACC.parallel_for(range = 1, f = final_sum_kernel,
                      args = (P, Int32(grid_dim), exp_min_r_dt, d.temp_storage, d.price),
                      sync = false, threads = 1, shmem_size = 0)
    return Array(d.price)[1]
end

function binomial_tree(num_timesteps, payoff, dt, S0, r, sigma)
    tree = zeros(num_timesteps + 1)
    u = exp(sigma * sqrt(dt))
    d = exp(-sigma * sqrt(dt))
    a = exp(r * dt)
    p = (a - d) / (u - d)
    k = d^num_timesteps
    for t in 0:num_timesteps
        tree[t + 1] = payoff(S0 * k)
        k *= u * u
    end
    for t in (num_timesteps - 1):-1:0
        k = d^t
        for i in 0:t
            expected = exp(-r * dt) * (p * tree[i + 2] + (1.0 - p) * tree[i + 1])
            earlyex = payoff(S0 * k)
            tree[i + 1] = max(earlyex, expected)
            k *= u * u
        end
    end
    return tree[1]
end

my_normcdf(x) = (1.0 + ccall(:erf, Float64, (Float64,), x / sqrt(2.0))) / 2.0

function black_scholes_merton_put(T, K, S0, r, sigma)
    d1 = (log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return K * exp(-r * T) * my_normcdf(-d2) - S0 * my_normcdf(-d1)
end

function black_scholes_merton_call(T, K, S0, r, sigma)
    d1 = (log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S0 * my_normcdf(d1) - K * exp(-r * T) * my_normcdf(d2)
end

function alloc_device(num_timesteps, num_paths)
    return (samples = JACC.zeros(Float64, num_timesteps * num_paths),
            paths = JACC.zeros(Float64, num_timesteps * num_paths),
            svds = JACC.zeros(Float64, 16 * num_timesteps),
            all_out_of_the_money = JACC.zeros(Int32, num_timesteps),
            m_acc = JACC.zeros(Int32, num_timesteps),
            sums_acc = JACC.zeros(Float64, 4 * num_timesteps),
            partial = JACC.zeros(Float64, 3 * BETA_THREADS),
            beta = JACC.zeros(Float64, 3 * num_timesteps),
            temp_storage = JACC.zeros(Float64, 4 * MAX_GRID_SIZE),
            price = JACC.zeros(Float64, 1))
end

function main(args)
    num_timesteps = 100
    num_paths = 32
    num_runs = 1
    T = 1.00
    K = 4.00
    S0 = 3.60
    r = 0.06
    sigma = 0.20
    price_put = true

    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-timesteps"
            num_timesteps = parse(Int, args[i += 1])
        elseif a == "-paths"
            num_paths = parse(Int, args[i += 1])
        elseif a == "-runs"
            num_runs = parse(Int, args[i += 1])
        elseif a == "-T"
            T = parse(Float64, args[i += 1])
        elseif a == "-S0"
            S0 = parse(Float64, args[i += 1])
        elseif a == "-K"
            K = parse(Float64, args[i += 1])
        elseif a == "-r"
            r = parse(Float64, args[i += 1])
        elseif a == "-sigma"
            sigma = parse(Float64, args[i += 1])
        elseif a == "-call"
            price_put = false
        else
            @printf(stderr, "Unknown option %s. Aborting!!!\n", a)
            exit(1)
        end
        i += 1
    end

    @printf("==============\n")
    @printf("Num Timesteps         : %d\n", num_timesteps)
    @printf("Num Paths             : %dK\n", num_paths)
    @printf("Num Runs              : %d\n", num_runs)
    @printf("T                     : %lf\n", T)
    @printf("S0                    : %lf\n", S0)
    @printf("K                     : %lf\n", K)
    @printf("r                     : %lf\n", r)
    @printf("sigma                 : %lf\n", sigma)
    @printf("Option Type           : American %s\n", price_put ? "Put" : "Call")

    num_paths *= 1024
    dt = T / num_timesteps
    payoff = price_put ? PayoffPut(K) : PayoffCall(K)

    rng = MinStdRand0()
    norm_dist = NormalDouble(0.0, false)
    h_samples = Vector{Float64}(undef, num_timesteps * num_paths)

    # JIT warm-up with a small problem (same kernels), on scratch memory
    let w = alloc_device(4, 1024)
        do_run(zeros(4 * 1024), 4, 1024, payoff, dt, S0, r, sigma, w)
        foreach(finalize, w)
    end

    d = alloc_device(num_timesteps, num_paths)
    h_price = 0.0
    total_elapsed_time = 0.0f0
    for _ in 1:num_runs
        for k in eachindex(h_samples)
            h_samples[k] = norm_dist(rng)
        end
        t = elapsed_ns() do
            h_price = do_run(h_samples, num_timesteps, num_paths, payoff, dt, S0, r, sigma, d)
        end
        total_elapsed_time += Float32(t ÷ 1000000)  # duration_cast<milliseconds> truncates
    end

    @printf("==============\n")
    @printf("GPU Longstaff-Schwartz: %.8lf\n", h_price)
    price = binomial_tree(num_timesteps, payoff, dt, S0, r, sigma)
    @printf("Binonmial             : %.8lf\n", price)
    price = price_put ? black_scholes_merton_put(T, K, S0, r, sigma) : black_scholes_merton_call(T, K, S0, r, sigma)
    @printf("European Price        : %.8lf\n", price)
    @printf("==============\n")
    @printf("elapsed time for each run         : %.3fms\n", total_elapsed_time / num_runs)
    @printf("==============\n")
end

main(ARGS)
