# interval: interval Newton search for the roots of (x - 1)^2 - (t / THREADS) x
# on [0.01, 4], one equation per work item, with a per-work-item work stack;
# checked against a CPU version of Boost.Interval (directed rounding).
# Ported from interval-omp (kernel and output as interval-cuda). The CUDA
# per-thread local-memory work stack becomes a global scratch array interleaved
# by work item (coalesced like CUDA's local memory). The CPU reference's
# upward/downward rounding (Boost's rounded_arith_opp under fesetround) is
# emulated with error-free transformations (TwoSum, fma residuals).
# Usage: julia --project=../jacc-common main.jl <implementation choice> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 64
const GRID_SIZE = 1024
const THREADS = GRID_SIZE * BLOCK_SIZE
const DEPTH_RESULT = 128
const DEPTH_WORK = 128
const T32 = Int32(THREADS)

struct IV
    lo::Float64
    up::Float64
end
const EMPTY = IV(NaN, NaN)
const EPS = Float64(1.0f-6)
const ALPHA = Float64(0.99f0)

# ---------------- device intervals (interval-cuda's cuda_interval_lib.h) ----------------
# C fmin/fmax: a NaN operand is ignored
@inline cfmin(a, b) = isnan(a) ? b : isnan(b) ? a : min(a, b)
@inline cfmax(a, b) = isnan(a) ? b : isnan(b) ? a : max(a, b)
@inline min4(a, b, c, d) = cfmin(cfmin(a, b), cfmin(c, d))
@inline max4(a, b, c, d) = cfmax(cfmax(a, b), cfmax(c, d))

@inline gempty(x::IV) = (h = x.lo + x.up; h != h)
@inline gwidth(x::IV) = gempty(x) ? 0.0 : x.up - x.lo
@inline gmedian(x::IV) = (x.lo + x.up) * 0.5
@inline gadd(x::IV, y::IV) = IV(x.lo + y.lo, x.up + y.up)
@inline gsub(x::IV, y::IV) = IV(x.lo - y.up, x.up - y.lo)
@inline function gmul(x::IV, y::IV)
    a, b, c, d = x.lo * y.lo, x.lo * y.up, x.up * y.lo, x.up * y.up
    return IV(min4(a, b, c, d), max4(a, b, c, d))
end
@inline function gintersect(x::IV, y::IV)
    l = cfmax(x.lo, y.lo)
    u = cfmin(x.up, y.up)
    return l <= u ? IV(l, u) : EMPTY
end
@inline function gsquare(x::IV)
    xl, xu = x.lo, x.up
    if xl >= 0
        return IV(xl * xl, xu * xu)
    elseif xu <= 0
        return IV(xu * xu, xl * xl)
    else
        return IV(0.0, cfmax(xl * xl, xu * xu))
    end
end
@inline function gdiv_non_zero(x::IV, y::IV)
    if y.up < 0
        xl, xu = x.up, x.lo
    else
        xl, xu = x.lo, x.up
    end
    if x.up < 0
        yl, yu = y.lo, y.up
    elseif x.lo < 0
        if y.up < 0
            yl, yu = y.up, y.up
        else
            yl, yu = y.lo, y.lo
        end
    else
        yl, yu = y.up, y.lo
    end
    return IV(xl / yl, xu / yu)
end
@inline function gdiv_positive(x::IV, yu)
    (x.lo == 0 && x.up == 0) && return x
    if x.up < 0
        return IV(-Inf, x.up / yu)
    elseif x.lo < 0
        return IV(-Inf, Inf)
    else
        return IV(x.lo / yu, Inf)
    end
end
@inline function gdiv_negative(x::IV, yl)
    (x.lo == 0 && x.up == 0) && return x
    if x.up < 0
        return IV(x.up / yl, Inf)
    elseif x.lo < 0
        return IV(-Inf, Inf)
    else
        return IV(-Inf, x.lo / yl)
    end
end
@inline function gdiv_zero_part1(x::IV, y::IV)
    (x.lo == 0 && x.up == 0) && return x, false
    if x.up < 0
        return IV(-Inf, x.up / y.up), true
    elseif x.lo < 0
        return IV(-Inf, Inf), false
    else
        return IV(-Inf, x.lo / y.lo), true
    end
end
@inline gdiv_zero_part2(x::IV, y::IV) = x.up < 0 ? IV(x.up / y.lo, Inf) : IV(x.lo / y.up, Inf)
@inline function gdivision_part1(x::IV, y::IV)
    if y.lo <= 0 && y.up >= 0
        if y.lo != 0
            if y.up != 0
                return gdiv_zero_part1(x, y)
            else
                return gdiv_negative(x, y.lo), false
            end
        elseif y.up != 0
            return gdiv_positive(x, y.up), false
        else
            return EMPTY, false
        end
    else
        return gdiv_non_zero(x, y), false
    end
end

@inline galpha(tid::Int32) = -Float64(tid) / Float64(THREADS)
@inline gf(x::IV, tid) = (a = galpha(tid); gadd(gsquare(gsub(x, IV(1.0, 1.0))), gmul(IV(a, a), x)))
@inline gfd(x::IV, tid) = (a = galpha(tid); gadd(gmul(IV(2.0, 2.0), x), IV(a - 2, a - 2)))
@inline g_is_minimal(x::IV, tid) =
    !gempty(x) && (gwidth(x) <= EPS * abs(gmedian(x)) || gwidth(gf(x, tid)) <= EPS)
@inline function g_should_bisect(x::IV, x1::IV, x2::IV, alpha)
    wmax = alpha * gwidth(x)
    return (!gempty(x1) && gwidth(x1) > wmax) || (!gempty(x2) && gwidth(x2) > wmax)
end

# one Newton step on ix: (x, part1, part2, has_part2)
@inline function newton_step(ix::IV, tid)
    x = gmedian(ix)
    iq = gf(IV(x, x), tid)
    id = gfd(ix, tid)
    part1, has_part2 = gdivision_part1(iq, id)
    part1 = gintersect(gsub(IV(x, x), part1), ix)
    part2 = EMPTY
    if has_part2
        part2 = gdiv_zero_part2(iq, id)
        part2 = gintersect(gsub(IV(x, x), part2), ix)
    end
    return x, part1, part2, has_part2
end

# newton_interval_naive; work stack at work[tos * THREADS + tid + 1]; returns the result count
@inline function newton_naive(buffer, work, ix0::IV, tid::Int32)
    nres = Int32(0)
    tos = Int32(0)
    @inbounds work[tid+1] = ix0
    tos += Int32(1)
    while tos > Int32(0)
        tos -= Int32(1)
        @inbounds ix = work[tos*T32+tid+1]
        if g_is_minimal(ix, tid)
            @inbounds buffer[nres*T32+tid+1] = ix
            nres += Int32(1)
        else
            x, part1, part2, has_part2 = newton_step(ix, tid)
            if g_should_bisect(ix, part1, part2, ALPHA)
                part1 = IV(ix.lo, x)
                part2 = IV(x, ix.up)
                has_part2 = true
            end
            if !gempty(part1)
                @inbounds work[tos*T32+tid+1] = part1
                tos += Int32(1)
            end
            if has_part2 && !gempty(part2)
                @inbounds work[tos*T32+tid+1] = part2
                tos += Int32(1)
            end
        end
    end
    return nres
end

# newton_interval: the next interval stays in registers
@inline function newton_reg(buffer, work, ix0::IV, tid::Int32)
    nres = Int32(0)
    tos = Int32(0)
    ix = ix0
    while true
        x, part1, part2, has_part2 = newton_step(ix, tid)
        if g_is_minimal(part1, tid)
            @inbounds buffer[nres*T32+tid+1] = part1
            nres += Int32(1)
            part1 = EMPTY
        end
        if has_part2 && g_is_minimal(part2, tid)
            @inbounds buffer[nres*T32+tid+1] = part2
            nres += Int32(1)
            part2 = EMPTY
        end
        if g_should_bisect(ix, part1, part2, ALPHA)
            part1 = IV(ix.lo, x)
            part2 = IV(x, ix.up)
            has_part2 = true
        end
        if !gempty(part1)
            ix = part1
            if has_part2 && !gempty(part2)
                @inbounds work[tos*T32+tid+1] = part2
                tos += Int32(1)
            end
        elseif has_part2 && !gempty(part2)
            ix = part2
        else
            tos == Int32(0) && break
            tos -= Int32(1)
            @inbounds ix = work[tos*T32+tid+1]
        end
    end
    return nres
end

function test_interval_newton(i, buffer, nresults, work, ix0::IV, implementation_choice::Int32)
    tid = (i - 1) % Int32
    if implementation_choice == Int32(1)
        n = newton_reg(buffer, work, ix0, tid)
    else
        n = newton_naive(buffer, work, ix0, tid)
    end
    @inbounds nresults[i] = n
    return nothing
end

# ---------------- CPU reference: Boost.Interval with rounded_math<double> ----------------
# upward/downward rounded +, *, / from the round-to-nearest result and its exact error
@inline function add_rnd(a::Float64, b::Float64, up::Bool)
    s = a + b
    isfinite(s) || return s
    if s == 0  # exact; IEEE sign rules for a zero sum under directed rounding
        return up ? ((a === -0.0 && b === -0.0) ? -0.0 : 0.0) : ((a === 0.0 && b === 0.0) ? 0.0 : -0.0)
    end
    bv = s - a
    e = (a - (s - bv)) + (b - bv)
    return up ? (e > 0 ? nextfloat(s) : s) : (e < 0 ? prevfloat(s) : s)
end
@inline function mul_rnd(a::Float64, b::Float64, up::Bool)
    p = a * b
    (isfinite(p) && p != 0) || return p
    e = fma(a, b, -p)
    return up ? (e > 0 ? nextfloat(p) : p) : (e < 0 ? prevfloat(p) : p)
end
@inline function div_rnd(a::Float64, b::Float64, up::Bool)
    q = a / b
    (isfinite(q) && q != 0) || return q
    r = fma(-q, b, a)  # a - q b, exact
    sgn = signbit(b) ? -r : r  # sign of the remainder of a / b
    return up ? (sgn > 0 ? nextfloat(q) : q) : (sgn < 0 ? prevfloat(q) : q)
end
add_down(a, b) = add_rnd(a, b, false)
add_up(a, b) = add_rnd(a, b, true)
sub_down(a, b) = add_rnd(a, -b, false)
sub_up(a, b) = add_rnd(a, -b, true)
mul_down(a, b) = mul_rnd(a, b, false)
mul_up(a, b) = mul_rnd(a, b, true)
div_down(a, b) = div_rnd(a, b, false)
div_up(a, b) = div_rnd(a, b, true)

# Boost's checked constructor interval(l, u) and checking_base
bI(l, u) = (isnan(l) || isnan(u) || !(l <= u)) ? EMPTY : IV(l, u)
bempty(x::IV) = !(x.lo <= x.up)
bwidth(x::IV) = bempty(x) ? 0.0 : sub_up(x.up, x.lo)
bmedian(x::IV) = bempty(x) ? NaN : (x.lo + x.up) / 2
bzero_in(x::IV) = !bempty(x) && !(x.lo > 0) && !(x.up < 0)
badd(x::IV, y::IV) = (bempty(x) || bempty(y)) ? EMPTY : IV(add_down(x.lo, y.lo), add_up(x.up, y.up))
bsub(x::IV, y::IV) = (bempty(x) || bempty(y)) ? EMPTY : IV(sub_down(x.lo, y.up), sub_up(x.up, y.lo))
smax(a, b) = a < b ? b : a  # std::max
smin(a, b) = b < a ? b : a  # std::min
function bmul(x::IV, y::IV)
    (bempty(x) || bempty(y)) && return EMPTY
    xl, xu, yl, yu = x.lo, x.up, y.lo, y.up
    if xl < 0
        if xu > 0
            if yl < 0
                if yu > 0  # M * M
                    return IV(smin(mul_down(xl, yu), mul_down(xu, yl)), smax(mul_up(xl, yl), mul_up(xu, yu)))
                else       # M * N
                    return IV(mul_down(xu, yl), mul_up(xl, yl))
                end
            else
                return yu > 0 ? IV(mul_down(xl, yu), mul_up(xu, yu)) : IV(0.0, 0.0)  # M * P, M * Z
            end
        else
            if yl < 0
                return yu > 0 ? IV(mul_down(xl, yu), mul_up(xl, yl)) :  # N * M
                       IV(mul_down(xu, yu), mul_up(xl, yl))              # N * N
            else
                return yu > 0 ? IV(mul_down(xl, yu), mul_up(xu, yl)) : IV(0.0, 0.0)  # N * P, N * Z
            end
        end
    else
        if xu > 0
            if yl < 0
                return yu > 0 ? IV(mul_down(xu, yl), mul_up(xu, yu)) :  # P * M
                       IV(mul_down(xu, yl), mul_up(xl, yu))              # P * N
            else
                return yu > 0 ? IV(mul_down(xl, yl), mul_up(xu, yu)) : IV(0.0, 0.0)  # P * P, P * Z
            end
        else
            return IV(0.0, 0.0)  # Z * ?
        end
    end
end
function bsquare(x::IV)
    bempty(x) && return EMPTY
    xl, xu = x.lo, x.up
    if xu < 0
        return IV(mul_down(xu, xu), mul_up(xl, xl))
    elseif xl > 0
        return IV(mul_down(xl, xl), mul_up(xu, xu))
    else
        return IV(0.0, -xl > xu ? mul_up(xl, xl) : mul_up(xu, xu))
    end
end
function bintersect(x::IV, y::IV)
    (bempty(x) || bempty(y)) && return EMPTY
    l = smax(x.lo, y.lo)
    u = smin(x.up, y.up)
    return l <= u ? IV(l, u) : EMPTY
end
function bdiv_non_zero(x::IV, y::IV)
    xl, xu, yl, yu = x.lo, x.up, y.lo, y.up
    if xu < 0
        return yu < 0 ? IV(div_down(xu, yl), div_up(xl, yu)) : IV(div_down(xl, yl), div_up(xu, yu))
    elseif xl < 0
        return yu < 0 ? IV(div_down(xu, yu), div_up(xl, yu)) : IV(div_down(xl, yl), div_up(xu, yl))
    else
        return yu < 0 ? IV(div_down(xu, yu), div_up(xl, yl)) : IV(div_down(xl, yu), div_up(xu, yl))
    end
end
function bdiv_positive(x::IV, yu)
    (x.lo == 0 && x.up == 0) && return x
    x.up < 0 && return IV(-Inf, div_up(x.up, yu))
    x.lo < 0 && return IV(-Inf, Inf)
    return IV(div_down(x.lo, yu), Inf)
end
function bdiv_negative(x::IV, yl)
    (x.lo == 0 && x.up == 0) && return x
    x.up < 0 && return IV(div_down(x.up, yl), Inf)
    x.lo < 0 && return IV(-Inf, Inf)
    return IV(-Inf, div_up(x.lo, yl))
end
function bdiv_zero_part1(x::IV, y::IV)
    (x.lo == 0 && x.up == 0) && return x, false
    x.up < 0 && return IV(-Inf, div_up(x.up, y.up)), true
    x.lo < 0 && return IV(-Inf, Inf), false
    return IV(-Inf, div_up(x.lo, y.lo)), true
end
bdiv_zero_part2(x::IV, y::IV) = x.up < 0 ? IV(div_down(x.up, y.lo), Inf) : IV(div_down(x.lo, y.up), Inf)
function bdivision_part1(x::IV, y::IV)
    (bempty(x) || bempty(y)) && return EMPTY, false
    if bzero_in(y)
        if y.lo != 0
            return y.up != 0 ? bdiv_zero_part1(x, y) : (bdiv_negative(x, y.lo), false)
        else
            return y.up != 0 ? (bdiv_positive(x, y.up), false) : (EMPTY, false)
        end
    end
    return bdiv_non_zero(x, y), false
end

calpha(tid) = -Float64(tid) / Float64(THREADS)
f_cpu(x::IV, tid) = (a = calpha(tid); badd(bsquare(bsub(x, IV(1.0, 1.0))), bmul(IV(a, a), x)))
fd_cpu(x::IV, tid) = (a = calpha(tid); badd(bmul(IV(2.0, 2.0), x), IV(a - 2, a - 2)))
is_minimal_cpu(x::IV, tid) = !bempty(x) && (bwidth(x) <= EPS * abs(bmedian(x)) || bwidth(f_cpu(x, tid)) <= EPS)
function should_bisect_cpu(x::IV, x1::IV, x2::IV, alpha)
    wmax = alpha * bwidth(x)
    return bwidth(x1) > wmax || bwidth(x2) > wmax
end

# newton_interval_rec_cpu; returns the updated free index of the result stack
function newton_rec_cpu(buffer, free::Int, ix::IV, tid)
    if is_minimal_cpu(ix, tid)
        buffer[free+1] = ix
        return free + THREADS
    end
    x = bmedian(ix)
    iq = f_cpu(IV(x, x), tid)
    id = fd_cpu(ix, tid)
    part1, has_part2 = bdivision_part1(iq, id)
    part1 = bintersect(bsub(IV(x, x), part1), ix)
    part2 = IV(0.0, 0.0)  # default-constructed interval
    if has_part2
        part2 = bdiv_zero_part2(iq, id)
        part2 = bintersect(bsub(IV(x, x), part2), ix)
    end
    if should_bisect_cpu(ix, part1, part2, ALPHA)
        part1 = bI(ix.lo, x)
        part2 = bI(x, ix.up)
        has_part2 = true
    end
    if part1.lo <= part1.up && !bempty(part1)
        free = newton_rec_cpu(buffer, free, part1, tid)
    end
    if has_part2 && !bempty(part2)
        free = newton_rec_cpu(buffer, free, part2, tid)
    end
    return free
end

function test_interval_newton_cpu!(buffer, nresults, i::IV)
    Threads.@threads for tid in 0:(THREADS-1)  # independent equations
        nresults[tid+1] = newton_rec_cpu(buffer, tid, i, tid) ÷ THREADS
    end
end

function check_against_host(h_nresults, h_nresults_cpu, h_result, h_result_cpu)
    println("\nCheck against Host computation...\n")
    n = h_nresults[1]
    h_nresults_cpu[1] == n || return false
    tol = Float64(1.0f-6)
    success1 = true
    for i in 0:(n-1)
        d1 = abs(h_result[THREADS*i+1].lo - h_result_cpu[THREADS*i+1].lo)
        d2 = abs(h_result[THREADS*i+1].up - h_result_cpu[THREADS*i+1].up)
        if d1 > tol || d2 > tol
            success1 = false
            break
        end
    end
    success2 = true  # in case the two intervals are reversed
    for i in 0:(n-1)
        d1 = abs(h_result[THREADS*i+1].lo - h_result_cpu[THREADS*(n-i-1)+1].lo)
        d2 = abs(h_result[THREADS*i+1].up - h_result_cpu[THREADS*(n-i-1)+1].up)
        if d1 > tol || d2 > tol
            success2 = false
            break
        end
    end
    return success1 || success2
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <implementation choice> <repeat>")
        exit(1)
    end
    implementation_choice = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    println(implementation_choice == 1 ? "GPU implementation 2" : "GPU implementation 1")

    d_result = JACC.array(IV, THREADS * DEPTH_RESULT)
    d_nresults = JACC.array(Int32, THREADS)
    work = JACC.array(IV, THREADS * DEPTH_WORK)

    i = IV(Float64(0.01f0), Float64(4.0f0))
    @printf("Searching for roots in [%g, %g]...\n", i.lo, i.up)

    launch() = JACC.parallel_for(range = THREADS, f = test_interval_newton,
                                 args = (d_result, d_nresults, work, i, implementation_choice),
                                 threads = BLOCK_SIZE, shmem_size = 0, sync = false)
    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end

    h_result = Array(d_result)
    h_nresults = Array(d_nresults)

    @printf("Found %d intervals that may contain the root(s)\n", h_nresults[1])
    for k in 0:(h_nresults[1]-1)
        @printf(" i[%d] = [%.15g, %.15g]\n", k, h_result[THREADS*k+1].lo, h_result[THREADS*k+1].up)
    end
    @printf("Number of equations solved: %d\n", THREADS)
    @printf("Average execution time of test_interval_newton: %.15g us\n",
            Float64(Float32(time) * 1.0f-3 / Float32(repeat)))

    h_result_cpu = fill(IV(0.0, 0.0), THREADS * DEPTH_RESULT)
    h_nresults_cpu = zeros(Int, THREADS)
    test_interval_newton_cpu!(h_result_cpu, h_nresults_cpu, IV(Float64(0.01f0), Float64(4.0f0)))

    ok = check_against_host(h_nresults, h_nresults_cpu, h_result, h_result_cpu)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
