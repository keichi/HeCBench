# kmc: RBF kernel matrix computed with one GEMV per row on the GPU
# (cublasSgemv in the original, LinearAlgebra.mul! here), then libsvm C-SVC
# n-fold cross validation on the precomputed kernel (host).
# Ported from kmc-cuda. Usage: julia --project=../jacc-common main.jl [options] training_set_file
#
# Only the C-SVC path of libsvm 3.17 that the benchmark runs is ported
# (Solver with shrinking, stratified cross validation, prediction); other
# svm types and probability estimates exit with a message. The kernel cache
# is left out: Q columns are recomputed from the kernel matrix (same values).
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const C_SVC, NU_SVC, ONE_CLASS, EPSILON_SVR, NU_SVR = 0, 1, 2, 3, 4
const LINEAR, POLY, RBF, SIGMOID, PRECOMPUTED = 0, 1, 2, 3, 4
const INF = Inf
const TAU = 1e-12
const LIBM = "libm.so.6"
# libsvm's info() is compiled only with -DDEBUG: DEBUG=yes prints the same trace
const INFO = get(ENV, "DEBUG", "") == "yes"
info(s) = INFO && (print(s); flush(stdout))
c_exp(x::Float64) = ccall((:exp, LIBM), Float64, (Float64,), x)
c_powf(x::Float32, y::Float32) = ccall((:powf, LIBM), Float32, (Float32, Float32), x, y)

Base.@kwdef mutable struct Param
    svm_type::Int = C_SVC
    kernel_type::Int = RBF
    degree::Int = 3
    gamma::Float64 = 0.0
    coef0::Float64 = 0.0
    nu::Float64 = 0.5
    cache_size::Float64 = 100.0
    C::Float64 = 1.0
    eps::Float64 = 1e-3
    p::Float64 = 0.1
    shrinking::Int = 1
    probability::Int = 0
    weight_label::Vector{Int} = Int[]
    weight::Vector{Float64} = Float64[]
end

function exit_with_help()
    print("Usage: svm-train [options] training_set_file\n",
          "options:\n",
          "-d degree : set degree in kernel function (default 3)\n",
          "-g gamma : set gamma in kernel function (default 1/num_features)\n",
          "-r coef0 : set coef0 in kernel function (default 0)\n",
          "-c cost : set the parameter C of C-SVC, epsilon-SVR, and nu-SVR (default 1)\n",
          "-n nu : set the parameter nu of nu-SVC, one-class SVM, and nu-SVR (default 0.5)\n",
          "-p epsilon : set the epsilon in loss function of epsilon-SVR (default 0.1)\n",
          "-m cachesize : set cache memory size in MB (default 100)\n",
          "-e epsilon : set tolerance of termination criterion (default 0.001)\n",
          "-h shrinking : whether to use the shrinking heuristics, 0 or 1 (default 1)\n",
          "-b probability_estimates : whether to train a SVC or SVR model for probability estimates, 0 or 1 (default 0)\n",
          "-wi weight : set the parameter C of class i to weight*C, for C-SVC (default 1)\n",
          "-v n: n-fold cross validation mode\n",
          "-q : quiet mode (no outputs)\n")
    exit(1)
end

atoi(s) = something(tryparse(Int, match(r"^\s*[+-]?\d*", s).match), 0)
atof(s) = (m = match(r"^\s*[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?)", s); m === nothing ? 0.0 : parse(Float64, m.match))

function parse_command_line(args)
    param = Param()
    nr_fold = 0
    cross_validation = false
    i = 1
    while i <= length(args)
        a = args[i]
        (isempty(a) || a[1] != '-') && break
        i += 1
        i > length(args) && exit_with_help()
        opt = length(a) >= 2 ? a[2] : '\0'
        v = args[i]
        if opt == 's'; param.svm_type = atoi(v)
        elseif opt == 't'; param.kernel_type = atoi(v)
        elseif opt == 'd'; param.degree = atoi(v)
        elseif opt == 'g'; param.gamma = atof(v)
        elseif opt == 'r'; param.coef0 = atof(v)
        elseif opt == 'n'; param.nu = atof(v)
        elseif opt == 'm'; param.cache_size = atof(v)
        elseif opt == 'c'; param.C = atof(v)
        elseif opt == 'e'; param.eps = atof(v)
        elseif opt == 'p'; param.p = atof(v)
        elseif opt == 'h'; param.shrinking = atoi(v)
        elseif opt == 'b'; param.probability = atoi(v)
        elseif opt == 'q'; i -= 1
        elseif opt == 'v'
            cross_validation = true
            nr_fold = atoi(v)
            if nr_fold < 2
                println(stderr, "n-fold cross validation: n must >= 2")
                exit_with_help()
            end
        elseif opt == 'w'
            push!(param.weight_label, atoi(a[3:end]))
            push!(param.weight, atof(v))
        else
            println(stderr, "Unknown option: -", opt)
            exit_with_help()
        end
        i += 1
    end
    i > length(args) && exit_with_help()
    return param, args[i], cross_validation, nr_fold
end

# read_problem, _DENSE_REP: values[k] holds feature k (values[0] = 0 unless index 0 is given)
function read_problem(filename, param)
    isfile(filename) || (println(stderr, "can't open input file $filename"); exit(1))
    lines = readlines(filename)
    elements = 0
    for ln in lines
        max_index = 1
        p = findlast(':', ln)
        if p !== nothing
            q = p
            while q > 1 && ln[q] != ' ' && ln[q] != '\t'
                q -= 1
            end
            q > 1 && (max_index = atoi(ln[q:p-1]) + 1)
        end
        elements = max(elements, max_index)
    end
    l = length(lines)
    y = zeros(Float64, l)
    x = Vector{Vector{Float64}}(undef, l)
    exit_input_error(i) = (println(stderr, "Wrong input format at line $i"); exit(1))
    for i in 1:l
        toks = split(lines[i], [' ', '\t'], keepempty = false)
        isempty(toks) && exit_input_error(i)
        lab = tryparse(Float64, toks[1])
        lab === nothing && exit_input_error(i)
        y[i] = lab
        vals = zeros(Float64, elements)
        dim = 0
        inst_max_index = -1
        for t in @view toks[2:end]
            c = findfirst(':', t)
            c === nothing && break
            j = tryparse(Int, t[1:c-1])
            (j === nothing || j <= inst_max_index) && exit_input_error(i)
            inst_max_index = j
            v = tryparse(Float64, t[c+1:end])
            v === nothing && exit_input_error(i)
            dim = j + 1
            vals[j + 1] = v
        end
        x[i] = resize!(vals, max(dim, 0))
    end
    max_index = elements - 1
    if param.gamma == 0 && max_index > 0
        param.gamma = 1.0 / max_index
    end
    return y, x
end

# ---------------- kernel matrix (GPU GEMV per row) ----------------
# K[c, r] = exp(-gamma * (|x_r|^2 + |x_c|^2 - 2 x_r . x_c)), row r of the
# precomputed-kernel problem (pecm->x[r].values[c + 1])
function cal_km(x, param)
    len_tv = length(x[1])
    ntv = length(x)
    tva = zeros(Float32, len_tv * ntv)
    for r in 0:ntv-1, c in 0:len_tv-1
        tva[r * len_tv + c + 1] = c < length(x[r+1]) ? Float32(x[r+1][c+1]) : 0.0f0
    end
    tr_ar = zeros(Float32, len_tv * ntv)
    for r in 0:ntv-1, c in 0:len_tv-1
        tr_ar[c * ntv + r + 1] = tva[r * len_tv + c + 1]
    end
    tv_sq = zeros(Float64, ntv)
    for v in 0:ntv-1, el in 0:len_tv-1
        tv_sq[v + 1] += c_powf(tva[v * len_tv + el + 1], 2.0f0)
    end
    gamma = Float32(param.gamma)
    g_val = Float64(gamma)
    K = Matrix{Float64}(undef, ntv, ntv)
    dp = zeros(Float32, ntv)

    # JIT warm-up of the same calls at a tiny size (cuBLAS handle creation is timed in CUDA)
    let a = JACC.array(ones(Float32, 4)), b = JACC.array(ones(Float32, 2)), o = JACC.zeros(Float32, 2)
        mul!(o, reshape(a, 2, 2), b, 1.0f0, 0.0f0)
        copyto!(b, 1, tva, 1, 2)
        copyto!(dp, 1, o, 1, 2)
    end

    start_offload = time_ns()
    g_tva = JACC.array(Float32, len_tv * ntv)
    g_vtm = JACC.array(Float32, len_tv)
    g_dp = JACC.array(Float32, ntv)
    copyto!(g_tva, tr_ar)
    A = reshape(g_tva, ntv, len_tv)
    time = 0.0
    for trvei in 0:ntv-1
        t0 = time_ns()
        copyto!(g_vtm, 1, tva, trvei * len_tv + 1, len_tv)
        mul!(g_dp, A, g_vtm, 1.0f0, 0.0f0)  # cublasSgemv N
        copyto!(dp, 1, g_dp, 1, ntv)
        time += time_ns() - t0
        ts = tv_sq[trvei + 1]
        for c in 1:ntv
            K[c, trvei + 1] = c_exp(-g_val * (ts + tv_sq[c] - 2.0 * Float64(dp[c])))
        end
    end
    @printf("Average kernel matrix offload time: %lf (us)\n", (time * 1e-3) / ntv)
    finalize(g_tva); finalize(g_vtm); finalize(g_dp)
    JACC.synchronize()
    time_offload = time_ns() - start_offload
    @printf("Total kernel matrix execution time: %lf (us)\n", time_offload * 1e-3)
    return K
end

# ---------------- libsvm Solver (C-SVC, precomputed kernel) ----------------
const LOWER_BOUND, UPPER_BOUND, FREE = Int8(0), Int8(1), Int8(2)

mutable struct Solver
    l::Int
    active_size::Int
    y::Vector{Int8}
    G::Vector{Float64}
    alpha_status::Vector{Int8}
    alpha::Vector{Float64}
    QD::Vector{Float64}
    xo::Vector{Int}          # sample behind each position (Kernel::x, swapped with it)
    K::Matrix{Float64}
    eps::Float64
    Cp::Float64
    Cn::Float64
    p::Vector{Float64}
    active_set::Vector{Int}
    G_bar::Vector{Float64}
    unshrink::Bool
    Qi::Vector{Float32}
    Qj::Vector{Float32}
    Qs::Vector{Float32}
end

# SVC_Q::get_Q: (Qfloat)(y_i y_j K(i, j)), K(i, j) = x_i.values[serial of j]
function get_Q!(buf, s::Solver, i, len)
    oi = s.xo[i]
    yi = Int(s.y[i])
    @inbounds for j in 1:len
        buf[j] = Float32((yi * Int(s.y[j])) * s.K[s.xo[j], oi])
    end
    return buf
end

get_C(s, i) = s.y[i] > 0 ? s.Cp : s.Cn
function update_alpha_status!(s, i)
    if s.alpha[i] >= get_C(s, i)
        s.alpha_status[i] = UPPER_BOUND
    elseif s.alpha[i] <= 0
        s.alpha_status[i] = LOWER_BOUND
    else
        s.alpha_status[i] = FREE
    end
end
is_upper(s, i) = s.alpha_status[i] == UPPER_BOUND
is_lower(s, i) = s.alpha_status[i] == LOWER_BOUND
is_free(s, i) = s.alpha_status[i] == FREE

function swap_index!(s, i, j)
    for a in (s.xo, s.y, s.QD, s.G, s.alpha_status, s.alpha, s.p, s.active_set, s.G_bar)
        a[i], a[j] = a[j], a[i]
    end
end

function reconstruct_gradient!(s)
    s.active_size == s.l && return
    l, as = s.l, s.active_size
    for j in as+1:l
        s.G[j] = s.G_bar[j] + s.p[j]
    end
    nr_free = count(j -> is_free(s, j), 1:as)
    2 * nr_free < as && info("\nWARNING: using -h 0 may be faster\n")
    if nr_free * l > 2 * as * (l - as)
        for i in as+1:l
            Q_i = get_Q!(s.Qi, s, i, as)
            for j in 1:as
                is_free(s, j) && (s.G[i] += s.alpha[j] * Q_i[j])
            end
        end
    else
        for i in 1:as
            if is_free(s, i)
                Q_i = get_Q!(s.Qi, s, i, l)
                alpha_i = s.alpha[i]
                for j in as+1:l
                    s.G[j] += alpha_i * Q_i[j]
                end
            end
        end
    end
end

# returns (1, 0, 0) if optimal, else (0, i, j)
function select_working_set(s)
    Gmax = -INF; Gmax2 = -INF
    Gmax_idx = 0; Gmin_idx = 0
    obj_diff_min = INF
    G, y = s.G, s.y
    for t in 1:s.active_size
        if y[t] == 1
            if !is_upper(s, t) && -G[t] >= Gmax
                Gmax = -G[t]; Gmax_idx = t
            end
        else
            if !is_lower(s, t) && G[t] >= Gmax
                Gmax = G[t]; Gmax_idx = t
            end
        end
    end
    i = Gmax_idx
    Q_i = i != 0 ? get_Q!(s.Qs, s, i, s.active_size) : s.Qs
    for j in 1:s.active_size
        if y[j] == 1
            if !is_lower(s, j)
                grad_diff = Gmax + G[j]
                G[j] >= Gmax2 && (Gmax2 = G[j])
                if grad_diff > 0
                    quad_coef = s.QD[i] + s.QD[j] - 2.0 * y[i] * Q_i[j]
                    obj_diff = quad_coef > 0 ? -(grad_diff * grad_diff) / quad_coef : -(grad_diff * grad_diff) / TAU
                    if obj_diff <= obj_diff_min
                        Gmin_idx = j; obj_diff_min = obj_diff
                    end
                end
            end
        else
            if !is_upper(s, j)
                grad_diff = Gmax - G[j]
                -G[j] >= Gmax2 && (Gmax2 = -G[j])
                if grad_diff > 0
                    quad_coef = s.QD[i] + s.QD[j] + 2.0 * y[i] * Q_i[j]
                    obj_diff = quad_coef > 0 ? -(grad_diff * grad_diff) / quad_coef : -(grad_diff * grad_diff) / TAU
                    if obj_diff <= obj_diff_min
                        Gmin_idx = j; obj_diff_min = obj_diff
                    end
                end
            end
        end
    end
    Gmax + Gmax2 < s.eps && return 1, 0, 0
    return 0, Gmax_idx, Gmin_idx
end

function be_shrunk(s, i, Gmax1, Gmax2)
    if is_upper(s, i)
        return s.y[i] == 1 ? -s.G[i] > Gmax1 : -s.G[i] > Gmax2
    elseif is_lower(s, i)
        return s.y[i] == 1 ? s.G[i] > Gmax2 : s.G[i] > Gmax1
    end
    return false
end

function do_shrinking!(s)
    Gmax1 = -INF; Gmax2 = -INF
    for i in 1:s.active_size
        if s.y[i] == 1
            !is_upper(s, i) && -s.G[i] >= Gmax1 && (Gmax1 = -s.G[i])
            !is_lower(s, i) && s.G[i] >= Gmax2 && (Gmax2 = s.G[i])
        else
            !is_upper(s, i) && -s.G[i] >= Gmax2 && (Gmax2 = -s.G[i])
            !is_lower(s, i) && s.G[i] >= Gmax1 && (Gmax1 = s.G[i])
        end
    end
    if !s.unshrink && Gmax1 + Gmax2 <= s.eps * 10
        s.unshrink = true
        reconstruct_gradient!(s)
        s.active_size = s.l
        info("*")
    end
    i0 = 0  # 0-based position, as in the C loop whose bound shrinks
    while i0 < s.active_size
        if be_shrunk(s, i0 + 1, Gmax1, Gmax2)
            s.active_size -= 1
            while s.active_size > i0
                if !be_shrunk(s, s.active_size + 1, Gmax1, Gmax2)
                    swap_index!(s, i0 + 1, s.active_size + 1)
                    break
                end
                s.active_size -= 1
            end
        end
        i0 += 1
    end
end

function calculate_rho(s)
    nr_free = 0
    ub = INF; lb = -INF; sum_free = 0.0
    for i in 1:s.active_size
        yG = s.y[i] * s.G[i]
        if is_upper(s, i)
            s.y[i] == -1 ? (ub = min(ub, yG)) : (lb = max(lb, yG))
        elseif is_lower(s, i)
            s.y[i] == 1 ? (ub = min(ub, yG)) : (lb = max(lb, yG))
        else
            nr_free += 1
            sum_free += yG
        end
    end
    return nr_free > 0 ? sum_free / nr_free : (ub + lb) / 2
end

# Solver::Solve; returns rho (obj is only printed by info(), which is compiled out)
function solve!(alpha_, K, xo, y_, p_, Cp, Cn, eps, shrinking)
    l = length(y_)
    QD = [K[xo[i], xo[i]] for i in 1:l]
    s = Solver(l, l, copy(y_), copy(p_), zeros(Int8, l), copy(alpha_), QD, copy(xo), K, eps, Cp, Cn,
               copy(p_), collect(1:l), zeros(l), false, zeros(Float32, l), zeros(Float32, l), zeros(Float32, l))
    for i in 1:l
        update_alpha_status!(s, i)
    end
    for i in 1:l
        if !is_lower(s, i)
            Q_i = get_Q!(s.Qi, s, i, l)
            alpha_i = s.alpha[i]
            for j in 1:l
                s.G[j] += alpha_i * Q_i[j]
            end
            if is_upper(s, i)
                for j in 1:l
                    s.G_bar[j] += get_C(s, i) * Q_i[j]
                end
            end
        end
    end
    iter = 0
    max_iter = max(10000000, l > typemax(Int32) ÷ 100 ? typemax(Int32) : 100 * l)
    counter = min(l, 1000) + 1
    while iter < max_iter
        counter -= 1
        if counter == 0
            counter = min(l, 1000)
            shrinking != 0 && do_shrinking!(s)
            info(".")
        end
        done, i, j = select_working_set(s)
        if done != 0
            reconstruct_gradient!(s)
            s.active_size = l
            info("*")
            done, i, j = select_working_set(s)
            done != 0 && break
            counter = 1
        end
        iter += 1
        as = s.active_size
        Q_i = get_Q!(s.Qi, s, i, as)
        Q_j = get_Q!(s.Qj, s, j, as)
        C_i = get_C(s, i); C_j = get_C(s, j)
        alpha = s.alpha
        old_alpha_i = alpha[i]; old_alpha_j = alpha[j]
        if s.y[i] != s.y[j]
            quad_coef = s.QD[i] + s.QD[j] + 2 * Q_i[j]
            quad_coef <= 0 && (quad_coef = TAU)
            delta = (-s.G[i] - s.G[j]) / quad_coef
            diff = alpha[i] - alpha[j]
            alpha[i] += delta
            alpha[j] += delta
            if diff > 0
                if alpha[j] < 0
                    alpha[j] = 0; alpha[i] = diff
                end
            else
                if alpha[i] < 0
                    alpha[i] = 0; alpha[j] = -diff
                end
            end
            if diff > C_i - C_j
                if alpha[i] > C_i
                    alpha[i] = C_i; alpha[j] = C_i - diff
                end
            else
                if alpha[j] > C_j
                    alpha[j] = C_j; alpha[i] = C_j + diff
                end
            end
        else
            quad_coef = s.QD[i] + s.QD[j] - 2 * Q_i[j]
            quad_coef <= 0 && (quad_coef = TAU)
            delta = (s.G[i] - s.G[j]) / quad_coef
            sum = alpha[i] + alpha[j]
            alpha[i] -= delta
            alpha[j] += delta
            if sum > C_i
                if alpha[i] > C_i
                    alpha[i] = C_i; alpha[j] = sum - C_i
                end
            else
                if alpha[j] < 0
                    alpha[j] = 0; alpha[i] = sum
                end
            end
            if sum > C_j
                if alpha[j] > C_j
                    alpha[j] = C_j; alpha[i] = sum - C_j
                end
            else
                if alpha[i] < 0
                    alpha[i] = 0; alpha[j] = sum
                end
            end
        end
        delta_alpha_i = alpha[i] - old_alpha_i
        delta_alpha_j = alpha[j] - old_alpha_j
        G = s.G
        @inbounds for k in 1:as
            G[k] += Q_i[k] * delta_alpha_i + Q_j[k] * delta_alpha_j
        end
        ui = is_upper(s, i); uj = is_upper(s, j)
        update_alpha_status!(s, i); update_alpha_status!(s, j)
        if ui != is_upper(s, i)
            Q_i = get_Q!(s.Qi, s, i, l)
            if ui
                for k in 1:l; s.G_bar[k] -= C_i * Q_i[k]; end
            else
                for k in 1:l; s.G_bar[k] += C_i * Q_i[k]; end
            end
        end
        if uj != is_upper(s, j)
            Q_j = get_Q!(s.Qj, s, j, l)
            if uj
                for k in 1:l; s.G_bar[k] -= C_j * Q_j[k]; end
            else
                for k in 1:l; s.G_bar[k] += C_j * Q_j[k]; end
            end
        end
    end
    if iter >= max_iter
        if s.active_size < l
            reconstruct_gradient!(s)
            s.active_size = l
            info("*")
        end
        print(stderr, "\nWARNING: reaching max number of iterations\n")
    end
    rho = calculate_rho(s)
    v = 0.0
    for i in 1:l
        v += s.alpha[i] * (s.G[i] + s.p[i])
    end
    obj = v / 2
    for i in 1:l
        alpha_[s.active_set[i]] = s.alpha[i]
    end
    INFO && info(@sprintf("\noptimization finished, #iter = %d\n", iter))
    return rho, obj
end

# solve_c_svc + svm_train_one; xo are the samples of the sub-problem
function train_one(K, xo, suby, Cp, Cn, param)
    l = length(xo)
    y = Int8[v > 0 ? 1 : -1 for v in suby]
    alpha = zeros(l)
    rho, obj = solve!(alpha, K, xo, y, fill(-1.0, l), Cp, Cn, param.eps, param.shrinking)
    if INFO
        sum_alpha = 0.0
        for i in 1:l
            sum_alpha += alpha[i]
        end
        Cp == Cn && info(@sprintf("nu = %f\n", sum_alpha / (Cp * l)))
        info(@sprintf("obj = %f, rho = %f\n", obj, rho))
        nSV = 0; nBSV = 0
        for i in 1:l
            if abs(alpha[i]) > 0
                nSV += 1
                abs(alpha[i]) >= (y[i] > 0 ? Cp : Cn) && (nBSV += 1)
            end
        end
        info(@sprintf("nSV = %d, nBSV = %d\n", nSV, nBSV))
    end
    for i in 1:l
        alpha[i] *= y[i]
    end
    return alpha, rho
end

function svm_group_classes(y)
    l = length(y)
    label = Int[]; count = Int[]
    data_label = zeros(Int, l)
    for i in 1:l
        this_label = unsafe_trunc(Int32, y[i])
        j = findfirst(==(this_label), label)
        if j === nothing
            push!(label, this_label); push!(count, 1)
            j = length(label)
        else
            count[j] += 1
        end
        data_label[i] = j
    end
    nr_class = length(label)
    if nr_class == 2 && label[1] == -1 && label[2] == 1
        label[1], label[2] = label[2], label[1]
        count[1], count[2] = count[2], count[1]
        data_label .= 3 .- data_label
    end
    start = zeros(Int, nr_class)
    for i in 2:nr_class
        start[i] = start[i-1] + count[i-1]
    end
    perm = zeros(Int, l)
    st = copy(start)
    for i in 1:l
        perm[st[data_label[i]] + 1] = i
        st[data_label[i]] += 1
    end
    return nr_class, label, start, count, perm
end

struct Model
    nr_class::Int
    label::Vector{Int}
    rho::Vector{Float64}
    SV::Vector{Int}            # sample of each SV
    nSV::Vector{Int}
    sv_coef::Matrix{Float64}   # (nr_class - 1) x total_sv
end

function svm_train(K, xs, ys, param)
    l = length(xs)
    nr_class, label, start, count, perm = svm_group_classes(ys)
    x = xs[perm]
    weighted_C = fill(param.C, nr_class)
    for (wl, w) in zip(param.weight_label, param.weight)
        j = findfirst(==(wl), label)
        if j === nothing
            println(stderr, "warning: class label $wl specified in weight is not found")
        else
            weighted_C[j] *= w
        end
    end
    nonzero = falses(l)
    fs = Tuple{Vector{Float64},Float64}[]
    for i in 1:nr_class, j in i+1:nr_class
        si, sj, ci, cj = start[i], start[j], count[i], count[j]
        subx = vcat(x[si+1:si+ci], x[sj+1:sj+cj])
        suby = vcat(fill(1.0, ci), fill(-1.0, cj))
        alpha, rho = train_one(K, subx, suby, weighted_C[i], weighted_C[j], param)
        for k in 1:ci
            abs(alpha[k]) > 0 && (nonzero[si+k] = true)
        end
        for k in 1:cj
            abs(alpha[ci+k]) > 0 && (nonzero[sj+k] = true)
        end
        push!(fs, (alpha, rho))
    end
    nSV = [count_nz(nonzero, start[i], count[i]) for i in 1:nr_class]
    total_sv = sum(nSV)
    INFO && info(@sprintf("Total nSV = %d\n", total_sv))
    SV = x[nonzero]
    nz_start = zeros(Int, nr_class)
    for i in 2:nr_class
        nz_start[i] = nz_start[i-1] + nSV[i-1]
    end
    sv_coef = zeros(nr_class - 1, total_sv)
    p = 0
    for i in 1:nr_class, j in i+1:nr_class
        p += 1
        si, sj, ci, cj = start[i], start[j], count[i], count[j]
        q = nz_start[i]
        for k in 1:ci
            nonzero[si+k] && (sv_coef[j-1, q += 1] = fs[p][1][k])
        end
        q = nz_start[j]
        for k in 1:cj
            nonzero[sj+k] && (sv_coef[i, q += 1] = fs[p][1][ci+k])
        end
    end
    return Model(nr_class, label, [f[2] for f in fs], SV, nSV, sv_coef)
end
count_nz(nonzero, st, c) = count(view(nonzero, st+1:st+c))

# svm_predict, C-SVC: kvalue_i = x.values[serial of SV i]
function svm_predict(m::Model, K, t)
    kvalue = [K[sv, t] for sv in m.SV]
    start = zeros(Int, m.nr_class)
    for i in 2:m.nr_class
        start[i] = start[i-1] + m.nSV[i-1]
    end
    vote = zeros(Int, m.nr_class)
    p = 0
    for i in 1:m.nr_class, j in i+1:m.nr_class
        p += 1
        s = 0.0
        si, sj, ci, cj = start[i], start[j], m.nSV[i], m.nSV[j]
        for k in 1:ci
            s += m.sv_coef[j-1, si+k] * kvalue[si+k]
        end
        for k in 1:cj
            s += m.sv_coef[i, sj+k] * kvalue[sj+k]
        end
        s -= m.rho[p]
        s > 0 ? (vote[i] += 1) : (vote[j] += 1)
    end
    vote_max_idx = 1
    for i in 2:m.nr_class
        vote[i] > vote[vote_max_idx] && (vote_max_idx = i)
    end
    return Float64(m.label[vote_max_idx])
end

# svm_cross_validation, stratified branch (C-SVC); rand() is glibc's, never seeded
function svm_cross_validation(K, y, param, nr_fold, g)
    l = length(y)
    if nr_fold > l
        nr_fold = l
        println(stderr, "WARNING: # folds > # data. Will use # folds = # data instead (i.e., leave-one-out cross validation)")
    end
    fold_start = zeros(Int, nr_fold + 1)
    perm = zeros(Int, l)
    if nr_fold < l
        nr_class, label, start, count, gperm = svm_group_classes(y)
        index = copy(gperm)
        for c in 1:nr_class, i in 0:count[c]-1
            j = i + crand(g) % (count[c] - i)
            index[start[c]+j+1], index[start[c]+i+1] = index[start[c]+i+1], index[start[c]+j+1]
        end
        fold_count = zeros(Int, nr_fold)
        for i in 0:nr_fold-1, c in 1:nr_class
            fold_count[i+1] += (i + 1) * count[c] ÷ nr_fold - i * count[c] ÷ nr_fold
        end
        for i in 1:nr_fold
            fold_start[i+1] = fold_start[i] + fold_count[i]
        end
        fs = copy(fold_start)
        for c in 1:nr_class, i in 0:nr_fold-1
            b = start[c] + i * count[c] ÷ nr_fold
            e = start[c] + (i + 1) * count[c] ÷ nr_fold
            for j in b:e-1
                perm[fs[i+1] + 1] = index[j+1]
                fs[i+1] += 1
            end
        end
    else
        perm .= 1:l
        for i in 0:l-1
            j = i + crand(g) % (l - i)
            perm[i+1], perm[j+1] = perm[j+1], perm[i+1]
        end
        for i in 0:nr_fold
            fold_start[i+1] = i * l ÷ nr_fold
        end
    end
    target = zeros(l)
    for i in 1:nr_fold
        b, e = fold_start[i], fold_start[i+1]
        idx = vcat(perm[1:b], perm[e+1:l])
        m = svm_train(K, idx, y[idx], param)
        for j in b+1:e
            target[perm[j]] = svm_predict(m, K, perm[j])
        end
    end
    return target
end

function svm_check_parameter(param)
    param.svm_type in (C_SVC, NU_SVC, ONE_CLASS, EPSILON_SVR, NU_SVR) || return "unknown svm type"
    param.kernel_type in (LINEAR, POLY, RBF, SIGMOID, PRECOMPUTED) || return "unknown kernel type"
    param.gamma < 0 && return "gamma < 0"
    param.degree < 0 && return "degree of polynomial kernel < 0"
    param.cache_size <= 0 && return "cache_size <= 0"
    param.eps <= 0 && return "eps <= 0"
    param.C <= 0 && return "C <= 0"
    param.shrinking in (0, 1) || return "shrinking != 0 and shrinking != 1"
    param.probability in (0, 1) || return "probability != 0 and probability != 1"
    return nothing
end

function main(args)
    param, input_file_name, cross_validation, nr_fold = parse_command_line(args)
    y, x = read_problem(input_file_name, param)
    err = svm_check_parameter(param)
    if err !== nothing
        println(stderr, "ERROR: ", err)
        return 1
    end
    if param.svm_type != C_SVC || param.probability != 0
        println(stderr, "kmc: only C-SVC without probability estimates is ported (libsvm -s 0 -b 0)")
        return 1
    end
    cross_validation || return 0
    K = cal_km(x, param)
    param.kernel_type = PRECOMPUTED
    target = svm_cross_validation(K, y, param, nr_fold, CRand(1))
    total_correct = count(i -> target[i] == y[i], eachindex(y))
    rate = (100.0 * total_correct) / length(y)
    @printf("Cross Validation = %g%%\n", rate)
    return 0
end

exit(main(ARGS))
