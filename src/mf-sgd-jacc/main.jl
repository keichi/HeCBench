# mf-sgd: matrix factorization by batch-Hogwild! SGD (cuMF_SGD), k = 128,
# half-precision feature vectors.
# Ported from mf-sgd-cuda. Usage (as the CUDA binary):
#   julia --project=../jacc-common main.jl [options] train_file [model_file]
#
# The update kernel keeps CUDA's layout (blocks of 64 work items, see SGD_BLOCK; one
# 32-lane group (a CUDA warp) per worker, each lane owning 4 of the 128
# dimensions). The __shfl_down dot-product tree becomes one barrier on a
# double-buffered shared array, then every lane folds its group's 32
# partials in the tree's order; the __shfl_sync broadcast of lane 0's random
# start is replaced by every lane advancing its own copy of the worker's LCG.
import JACC
JACC.@init_backend
using Printf
using Random
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- arguments (main.cpp) ----

mutable struct Parameter
    k::Int
    num_workers::Int
    u_grid::Int
    v_grid::Int
    x_grid::Int
    y_grid::Int
    ux::Int
    vy::Int
    num_iters::Int
    gpu::Int
    lambda_p::Float32
    lambda_q::Float32
    lrate::Float32
    alpha::Float32
    beta::Float32
end
Parameter() = Parameter(80, 12, 1, 1, 1, 1, 1, 1, 30, 0, 0.05f0, 0.05f0, 0.0f0, 0.01f0, 0.01f0)

struct ArgError <: Exception
    msg::String
end

is_numerical(s) = count(isdigit, s) > 0
atoi(s) = (m = match(r"^\s*[+-]?\d+", s); m === nothing ? 0 : parse(Int, m.match))
atof(s) = (m = match(r"^\s*[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?)", s);
           m === nothing ? 0.0 : parse(Float64, m.match))

function parse_argument(args)
    isempty(args) && throw(ArgError("error"))
    p = Parameter()
    va_path = ""
    argc = length(args)
    need(i, msg) = i + 1 > argc && throw(ArgError(msg))
    num(i, msg) = !is_numerical(args[i]) && throw(ArgError(msg))
    i = 1
    while i <= argc
        a = args[i]
        if a == "-g"
            need(i, "need to specify the id of GPUs            after -g"); i += 1
            num(i, "-g should be followed by a number"); p.gpu = atoi(args[i])
        elseif a == "-l"
            need(i, "need to specify lambda after -l"); i += 1
            parts = split(args[i], ","; keepempty = false)
            num(i, "regularization coefficient should be a number")
            p.lambda_p = p.lambda_q = Float32(atof(parts[1]))
            if length(parts) > 1
                !is_numerical(parts[2]) && throw(ArgError("regularization coefficient should be a number"))
                p.lambda_q = Float32(atof(parts[2]))
            end
        elseif a == "-k"
            need(i, "need to specify number of factors after -k"); i += 1
            num(i, "-k should be followed by a number"); p.k = atoi(args[i])
        elseif a == "-t"
            need(i, "need to specify number of iterations after -t"); i += 1
            num(i, "-i should be followed by a number"); p.num_iters = atoi(args[i])
        elseif a == "-r"
            need(i, "need to specify eta after -r"); i += 1
            num(i, "-r should be followed by a number"); p.lrate = Float32(atof(args[i]))
        elseif a == "-a"
            need(i, "need to specify eta after -a"); i += 1
            num(i, "-a should be followed by a number"); p.alpha = Float32(atof(args[i]))
        elseif a == "-b"
            need(i, "need to specify eta after -b"); i += 1
            num(i, "-b should be followed by a number"); p.beta = Float32(atof(args[i]))
        elseif a == "-s"
            need(i, "need to specify number of parallel workers            after -s(multiples of 4)"); i += 1
            num(i, "-s should be followed by a number which is multiple of 4")
            p.num_workers = ((atoi(args[i]) + 3) ÷ 4) * 4
        elseif a == "-u"
            need(i, "need to specify number of u grid after -u"); i += 1
            num(i, "-u should be followed by a number"); p.u_grid = atoi(args[i])
        elseif a == "-v"
            need(i, "need to specify number of v grid after -v"); i += 1
            num(i, "-v should be followed by a number"); p.v_grid = atoi(args[i])
        elseif a == "-x"
            need(i, "need to specify number of x grid            after -x"); i += 1
            num(i, "-x should be followed by a number"); p.x_grid = atoi(args[i])
        elseif a == "-y"
            need(i, "need to specify number of y grid after -y"); i += 1
            num(i, "-y should be followed by a number"); p.y_grid = atoi(args[i])
        elseif a == "-p"
            i == argc && throw(ArgError("need to specify path after -p")); i += 1
            va_path = args[i]
        else
            break
        end
        i += 1
    end
    i > argc && throw(ArgError("training data not specified"))
    tr_path = args[i]; i += 1
    model_path = i <= argc ? args[i] : basename(tr_path) * ".model"
    p.k <= 0 && throw(ArgError("number of factors (-k) must be positive"))
    p.num_iters <= 0 && throw(ArgError("number of iterations (-t) must be positive"))
    p.num_workers <= 0 && throw(ArgError("number of workers (-s) must be positive"))
    (p.u_grid <= 0 || p.v_grid <= 0 || p.x_grid <= 0 || p.y_grid <= 0) &&
        throw(ArgError("grid sizes (-u/-v/-x/-y) must be positive"))
    if p.u_grid * p.v_grid == 1
        p.x_grid = 1
        p.y_grid = 1
    end
    p.ux = p.u_grid * p.x_grid
    p.vy = p.v_grid * p.y_grid
    return p, tr_path, va_path, model_path
end

function print_arg(p, tr_path, va_path, model_path)
    @printf("k          :%d\n", p.k)
    @printf("num_workers:%d\n", p.num_workers)
    @printf("u_grid     :%d\n", p.u_grid)
    @printf("v_grid     :%d\n", p.v_grid)
    @printf("x_grid     :%d\n", p.x_grid)
    @printf("y_grid     :%d\n", p.y_grid)
    @printf("ux         :%d\n", p.ux)
    @printf("vy         :%d\n", p.vy)
    @printf("num_iters  :%d\n", p.num_iters)
    @printf("gpu        :%d\n", p.gpu)
    @printf("lambda_p   :%.5f\n", p.lambda_p)
    @printf("lambda_q   :%.5f\n", p.lambda_q)
    @printf("lrate      :%.5f\n", p.lrate)
    @printf("alpha      :%.4f\n", p.alpha)
    @printf("beta       :%.4f\n", p.beta)
    @printf("tr_path    :%s\n", tr_path)
    @printf("va_path    :%s\n", va_path)
    @printf("model_path :%s\n", model_path)
end

# ---- problem (sgd.cu); ratings are records (u, v, rate) in a flat Int32 array ----

mutable struct Problem
    m::Int
    n::Int
    nnz::Int
    u_grid::Int; v_grid::Int; x_grid::Int; y_grid::Int; ux::Int; vy::Int
    u_seg::Int; v_seg::Int
    R::Vector{Int32}
    R2D::Vector{Int}          # first record of each grid, length ux*vy + 1
    gridSize::Vector{Int}
    maxGridSize::Int
end

mutable struct Model
    m::Int; n::Int; ux::Int; vy::Int; u_seg::Int; v_seg::Int; k::Int
    b::Float32
    floatp::Vector{Float32}
    floatq::Vector{Float32}
    halfp::Vector{Float16}
    halfq::Vector{Float16}
end

elapsed_s(t0) = (time_ns() - t0) * 1e-9

function read_file!(R, off, path)
    raw = reinterpret(Int32, read(path))
    n = length(raw) ÷ 3
    max_m = max_n = -1
    @inbounds for idx in 0:n-1
        u, v = raw[3idx+1], raw[3idx+2]
        if u < 0 || v < 0
            @printf(stderr, "invalid record %d in %s: u=%d, v=%d\n", idx, path, u, v)
            exit(1)
        end
        max_m = max(max_m, u + 1)
        max_n = max(max_n, v + 1)
    end
    copyto!(R, 3off + 1, raw, 1, 3n)
    return max_m, max_n
end

function read_problem(path)
    @printf("read problem called\n")
    t0 = time_ns()
    names = [path * string(i) for i in 0:79 if isfile(path * string(i))]
    if isempty(names)
        if isempty(path) || !isfile(path)
            @printf("file %s open failed\n", path)
            exit(0)
        end
        file_size = filesize(path)
        if file_size <= 0 || file_size % 12 != 0
            @printf(stderr, "file %s has invalid size %d (must be a positive multiple of 12)\n", path, file_size)
            exit(1)
        end
        nnz = file_size ÷ 12
        @printf("prob.nnz = %d\n", nnz)
        R = Vector{Int32}(undef, 3nnz)
        mm, nn = read_file!(R, 0, path)
        m, n = max(1, mm), max(1, nn)
    else
        sizes = [filesize(f) ÷ 12 for f in names]
        nnz = sum(sizes)
        R = Vector{Int32}(undef, 3nnz)
        m = n = -1
        off = 0
        for (f, s) in zip(names, sizes)   # one pthread per file in the original
            mm, nn = read_file!(R, off, f)
            m = max(m, mm); n = max(n, nn)
            off += s
        end
    end
    @printf("m:%d, n:%d, nnz:%d\n", m, n, nnz)
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
    return Problem(m, n, nnz, 1, 1, 1, 1, 1, 1, 0, 0, R, Int[], Int[], 0)
end

function collect_data(prob)
    ex = 0.0
    ex2 = 0.0
    R = prob.R
    @inbounds for i in 0:prob.nnz-1
        r = Float64(reinterpret(Float32, R[3i+3]))
        ex += r
        ex2 += r * r
    end
    ex /= prob.nnz
    ex2 /= prob.nnz
    return Float32(ex), Float32(sqrt(ex2 - ex * ex))
end

# std::random_device-seeded shuffle in the original: nondeterministic either way
gen_random_map(size, rng) = Int32.(randperm(rng, size) .- 1)
function gen_inv_map(map)
    inv = similar(map)
    for i in eachindex(map)
        inv[map[i]+1] = i - 1
    end
    return inv
end

function shuffle_problem!(prob, p_map, q_map)
    R = prob.R
    @inbounds for i in 0:prob.nnz-1
        R[3i+1] = p_map[R[3i+1]+1]
        R[3i+2] = q_map[R[3i+2]+1]
    end
end

function grid_problem!(prob)
    @printf("grid problem ...\n")
    t0 = time_ns()
    u_seg = prob.ux == 1 ? prob.m : ceil(Int, prob.m / prob.ux)
    v_seg = prob.vy == 1 ? prob.n : ceil(Int, prob.n / prob.vy)
    prob.u_seg = u_seg
    prob.v_seg = v_seg
    vy = prob.vy
    R = prob.R
    gid(r) = (R[3r+1] ÷ u_seg) * vy + R[3r+2] ÷ v_seg
    ng = prob.ux * prob.vy
    gridSize = zeros(Int, ng)
    for i in 0:prob.nnz-1
        u, v = R[3i+1], R[3i+2]
        if u < 0 || u >= prob.m || v < 0 || v >= prob.n
            @printf(stderr, "invalid record %d: u=%d (m=%d), v=%d (n=%d)\n", i, u, prob.m, v, prob.n)
            exit(1)
        end
        gridSize[gid(i)+1] += 1
    end
    prob.gridSize = gridSize
    prob.maxGridSize = maximum(gridSize)
    R2D = zeros(Int, ng + 1)
    for g in 1:ng
        R2D[g+1] = R2D[g] + gridSize[g]
    end
    prob.R2D = R2D
    pivots = R2D[1:ng]
    for g in 0:ng-1   # in-place partition by swaps, as the original
        pivot = pivots[g+1]
        while pivot != R2D[g+2]
            cg = gid(pivot)
            if cg == g
                pivot += 1
                continue
            end
            nxt = pivots[cg+1]
            for t in 1:3
                R[3pivot+t], R[3nxt+t] = R[3nxt+t], R[3pivot+t]
            end
            pivots[cg+1] += 1
        end
    end
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
end

function scale_problem!(prob, scale::Float32)
    R = prob.R
    @inbounds for i in 0:prob.nnz-1
        R[3i+3] = reinterpret(Int32, reinterpret(Float32, R[3i+3]) * scale)
        if prob.ux * prob.vy != 1
            R[3i+1] = R[3i+1] % prob.u_seg
            R[3i+2] = R[3i+2] % prob.v_seg
        end
    end
end

# ---- device ----

@inline function lcg(seed::UInt32)
    seed = (UInt32(26757677) * seed + UInt32(1)) % UInt32(2147483648)
    return seed, Float32(seed) / Float32(UInt32(2147483648))
end

function init_rand_state_kernel(i, state, seed::UInt32, size::Int32)
    s = seed ⊻ UInt32(i - 1)
    if i - 1 < size
        s, _ = lcg(s)
    end
    @inbounds state[i] = s
    return nothing
end

# random_init: CUDA threads tid, tid + S, ... share state tid % S and race on it;
# here work item s draws for its elements in index order (race-free intent).
function random_init_kernel(s, state, S::Int32, array, array_size::Int64, scale::Float32)
    @inbounds st = state[s]
    idx = Int64(s - 1)
    while idx < array_size
        st, r = lcg(st)
        @inbounds array[idx+1] = Float16(r * scale)
        idx += S
    end
    @inbounds state[s] = st
    return nothing
end

function transform_half_kernel(i, h, f)
    @inbounds f[i] = Float32(h[i])
    return nothing
end

# lane 0's value after __shfl_down 16, 8, 4, 2, 1
@inline tstep(v::NTuple{N,Float32}, ::Val{K}) where {N,K} = ntuple(j -> v[j] + v[j+K], Val(K))
@inline function fold32(sh, base::Int32)   # base is a multiple of 32
    sh4 = reinterpret(NTuple{4,Float32}, sh)   # 16-byte shared loads
    w = ntuple(j -> (@inbounds sh4[(base >> 2) + j]), Val(8))
    v = ntuple(j -> w[(j - 1) >> 2 + 1][(j - 1) & 3 + 1], Val(32))
    return tstep(tstep(tstep(tstep(tstep(v, Val(16)), Val(8)), Val(4)), Val(2)), Val(1))[1]
end

# CUDA's blocks hold 4 warps; with a block barrier per sample, blocks of 2
# groups were 4% faster than 4 (ncu); 376 blocks still fit on the GPU at once
const SGD_BLOCK = Int32(64)

function sgd_kernel(i, R, nnz::Int64, p, q, state, rates, k::Int32, num_iters::Int32, current_iter::Int32,
                    update_count_this_block::Int32, update_vector_size::Int32, lambda_p::Float32, lambda_q::Float32)
    sh = shared_inline(SharedZeros{Float32,2*SGD_BLOCK}())
    t = (i - 1) % Int32
    tx = t % SGD_BLOCK
    lane = tx % Int32(32)
    wid = t ÷ Int32(32)
    gbase = tx - lane        # first lane of this group in a buffer
    @inbounds st = state[wid+1]
    buf = Int32(0)
    @inbounds for ite in current_iter:current_iter+num_iters-Int32(1)
        lr = rates[ite+1]
        for _ in Int32(1):update_count_this_block
            st, r01 = lcg(st)
            origin = unsafe_trunc(Int64, r01 * Float32(nnz))
            start_id = origin % nnz
            for j in Int32(0):update_vector_size-Int32(1)
                off = ((start_id + j) % nnz) % Int32
                r = reinterpret(Float32, R[Int32(3)*off+Int32(3)])
                u = R[Int32(3)*off+Int32(1)]
                v = R[Int32(3)*off+Int32(2)]
                bp = u * k + lane + Int32(1)
                bq = v * k + lane + Int32(1)
                p1 = Float32(p[bp]); q1 = Float32(q[bq])
                p2 = Float32(p[bp+Int32(32)]); q2 = Float32(q[bq+Int32(32)])
                p3 = Float32(p[bp+Int32(64)]); q3 = Float32(q[bq+Int32(64)])
                p4 = Float32(p[bp+Int32(96)]); q4 = Float32(q[bq+Int32(96)])
                sh[buf+tx+Int32(1)] = p1 * q1 + p2 * q2 + p3 * q3 + p4 * q4
                JACC.sync_workgroup()
                ruv = r - fold32(sh, buf + gbase)
                buf = SGD_BLOCK - buf
                p[bp] = Float16(p1 + lr * (ruv * q1 - lambda_p * p1))
                q[bq] = Float16(q1 + lr * (ruv * p1 - lambda_q * q1))
                p[bp+Int32(32)] = Float16(p2 + lr * (ruv * q2 - lambda_p * p2))
                q[bq+Int32(32)] = Float16(q2 + lr * (ruv * p2 - lambda_q * q2))
                p[bp+Int32(64)] = Float16(p3 + lr * (ruv * q3 - lambda_p * p3))
                q[bq+Int32(64)] = Float16(q3 + lr * (ruv * p3 - lambda_q * q3))
                p[bp+Int32(96)] = Float16(p4 + lr * (ruv * q4 - lambda_p * p4))
                q[bq+Int32(96)] = Float16(q4 + lr * (ruv * p4 - lambda_q * q4))
            end
        end
    end
    if lane == 0
        @inbounds state[wid+1] = st
    end
    return nothing
end

launch_sgd(nw, args...) = JACC.parallel_for(range = nw * 32, f = sgd_kernel, threads = Int(SGD_BLOCK),
                                            shmem_size = 4 * 2 * Int(SGD_BLOCK),
                                            sync = false, args = args)

# ---- model ----

function init_feature!(feature::Vector{Float16}, grid, seg, k)
    scale = Float32(sqrt(1.0 / k))
    gpu_vec = JACC.array(Float16, seg * k)
    state_size = (seg ÷ 256 + 1) * 256
    @printf("state_size (a multiple of 256):%d\n", state_size)
    d_state = JACC.array(UInt32, state_size)
    JACC.parallel_for(range = state_size, f = init_rand_state_kernel, shmem_size = 0,
                      args = (d_state, UInt32(5551212), Int32(state_size)))
    blockNum = (seg * k + 255) ÷ 256
    @printf("\tnumber of thread blocks:%d\n", blockNum)
    @printf("\tarraysize:%d\n", seg * k)
    for i in 0:grid-1
        @printf("grid:%d\n", i)
        JACC.parallel_for(range = state_size, f = random_init_kernel, shmem_size = 0,
                          args = (d_state, Int32(state_size), gpu_vec, Int64(seg * k), scale))
        copyto!(feature, i * seg * k + 1, gpu_vec, 1, seg * k)
    end
    finalize(d_state)
    finalize(gpu_vec)
end

function init_model(prob, k, ave)
    @printf("init model ...\n")
    t0 = time_ns()
    np = prob.ux * prob.u_seg * k
    nq = prob.vy * prob.v_seg * k
    model = Model(prob.m, prob.n, prob.ux, prob.vy, prob.u_seg, prob.v_seg, k, ave,
                  Vector{Float32}(undef, np), Vector{Float32}(undef, nq),
                  Vector{Float16}(undef, np), Vector{Float16}(undef, nq))
    init_feature!(model.halfp, model.ux, model.u_seg, k)
    init_feature!(model.halfq, model.vy, model.v_seg, k)
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
    return model
end

function transform_feature_vector!(half_feature, float_feature, grid, seg, k)
    gh = JACC.array(Float16, seg * k)
    gf = JACC.array(Float32, seg * k)
    for i in 0:grid-1
        copyto!(gh, 1, half_feature, i * seg * k + 1, seg * k)
        JACC.parallel_for(range = seg * k, f = transform_half_kernel, shmem_size = 0, args = (gh, gf))
        copyto!(float_feature, i * seg * k + 1, gf, 1, seg * k)
    end
    finalize(gh)
    finalize(gf)
end

# host feature block <-> device buffer (cudaMemcpy of u_seg*k or v_seg*k halves)
h2d!(d, h, blk, n) = copyto!(d, 1, h, blk * n + 1, n)
d2h!(h, d, blk, n) = copyto!(h, blk * n + 1, d, 1, n)
h2d_grid!(d, prob, g) = prob.gridSize[g+1] > 0 &&
    copyto!(d, 1, prob.R, 3 * prob.R2D[g+1] + 1, 3 * prob.gridSize[g+1])

function warmup(para)
    # compile the kernels and launches of sgd_update_k128 on small arrays
    s = JACC.array(UInt32, 1)
    JACC.parallel_for(range = 1, f = init_rand_state_kernel, shmem_size = 0, args = (s, UInt32(1), Int32(1)))
    R = JACC.zeros(Int32, 3)
    p = JACC.zeros(Float16, 128)
    rates = JACC.zeros(Float32, 1)
    launch_sgd(1, R, Int64(1), p, p, s, rates, Int32(128), Int32(0), Int32(0), Int32(0), Int32(0),
               0.0f0, 0.0f0)
    transform_feature_vector!(zeros(Float16, 128), zeros(Float32, 128), 1, 1, 128)
    JACC.synchronize()
end

function sgd_update_k128(para, model, prob, rng)
    @printf("sgd_update_k128 ...\n")
    warmup(para)
    t0 = time_ns()
    nw = para.num_workers
    rand_state = JACC.array(UInt32, nw)
    JACC.parallel_for(range = nw, f = init_rand_state_kernel, shmem_size = 0, sync = false,
                      args = (rand_state, UInt32(5551212), Int32(nw)))
    dynamic_rate = zeros(Float32, 1024)
    for i in 0:para.num_iters+3
        dynamic_rate[i+1] = Float32(para.alpha / (1 + para.beta * Float64(i)^1.5) + para.lrate)
    end
    gpu_dynamic_rate = JACC.array(dynamic_rate)

    nP = model.u_seg * model.k
    nQ = model.v_seg * model.k
    single = prob.x_grid * prob.y_grid == 1
    gpuR = [JACC.array(Int32, 3 * prob.maxGridSize) for _ in 1:(single ? 1 : 2)]
    gpuP = [JACC.array(Float16, nP) for _ in 1:(single ? 1 : 2)]
    gpuQ = [JACC.array(Float16, nQ) for _ in 1:(single ? 1 : 2)]

    update_vector_size = 128
    ng = prob.ux * prob.vy
    update_count = [ceil(Int, 1.0 * prob.gridSize[g] / (nw * update_vector_size)) for g in 1:ng]
    sgd!(R, g, P, Q, iters, iter) =
        launch_sgd(nw, R, Int64(prob.gridSize[g+1]), P, Q, rand_state, gpu_dynamic_rate, Int32(model.k),
                   Int32(iters), Int32(iter), Int32(update_count[g+1]), Int32(update_vector_size),
                   para.lambda_p, para.lambda_q)

    if prob.u_grid * prob.v_grid == 1
        h2d_grid!(gpuR[1], prob, 0)
        h2d!(gpuP[1], model.halfp, 0, nP)
        h2d!(gpuQ[1], model.halfq, 0, nQ)
        sgd!(gpuR[1], 0, gpuP[1], gpuQ[1], para.num_iters, 0)
        d2h!(model.halfp, gpuP[1], 0, nP)
        d2h!(model.halfq, gpuQ[1], 0, nQ)
    elseif single
        cur_r = (-1, -1)
        cur_u = cur_v = -1
        u_ids = collect(0:prob.u_grid-1)
        v_ids = collect(0:prob.v_grid-1)
        for iter in 0:para.num_iters-1
            shuffle!(rng, u_ids)
            for u_ite in 0:prob.u_grid-1
                shuffle!(rng, v_ids)
                for v_ite in 0:prob.v_grid-1
                    cu, cv = u_ids[u_ite+1], v_ids[v_ite+1]
                    g = cu * prob.v_grid + cv
                    cur_r != (cu, cv) && h2d_grid!(gpuR[1], prob, g)
                    cur_r = (cu, cv)
                    if cur_u == -1
                        h2d!(gpuP[1], model.halfp, cu, nP)
                    elseif cur_u != cu
                        d2h!(model.halfp, gpuP[1], cur_u, nP)
                        h2d!(gpuP[1], model.halfp, cu, nP)
                    end
                    cur_u = cu
                    if cur_v == -1
                        h2d!(gpuQ[1], model.halfq, cv, nQ)
                    elseif cur_v != cv
                        d2h!(model.halfq, gpuQ[1], cur_v, nQ)
                        h2d!(gpuQ[1], model.halfq, cv, nQ)
                    end
                    cur_v = cv
                    sgd!(gpuR[1], g, gpuP[1], gpuQ[1], 1, iter)
                end
            end
            JACC.synchronize()
        end
        cur_u >= 0 && d2h!(model.halfp, gpuP[1], cur_u, nP)
        cur_v >= 0 && d2h!(model.halfq, gpuQ[1], cur_v, nQ)
    else
        # double-buffered grids; CUDA's async copies on separate streams are
        # followed by cudaDeviceSynchronize every step, so they are synchronous here
        nxy = prob.x_grid * prob.y_grid
        gx = zeros(Int, nxy); gy = zeros(Int, nxy); gid = zeros(Int, nxy)
        cur_gx = [-1, -1]; cur_gy = [-1, -1]      # prob->cur_global_*_id (never updated)
        mx = [-1, -1]; my = [-1, -1]              # model->cur_global_*_id
        uv_ids = collect(0:prob.u_grid*prob.v_grid-1)
        u_ids = collect(0:prob.u_grid-1)
        x_ids = collect(0:prob.x_grid-1)
        y_ids = collect(0:prob.y_grid-1)
        xy_ids = collect(0:nxy-1)
        for iter in 0:para.num_iters-1
            shuffle!(rng, uv_ids)
            shuffle!(rng, u_ids)
            for u_ite in 0:prob.u_grid-1
                # shuffle(v_id_vec.begin(), v_id_vec.begin(), g) is empty in the original
                for v_ite in 0:prob.v_grid-1
                    uv = uv_ids[u_ite*prob.v_grid+v_ite+1]
                    cu, cv = uv ÷ prob.v_grid, uv % prob.v_grid
                    shuffle!(rng, x_ids)
                    shuffle!(rng, xy_ids)
                    for lx in 0:prob.x_grid-1
                        shuffle!(rng, y_ids)
                        for ly in 0:prob.y_grid-1
                            xy = xy_ids[lx*prob.y_grid+ly+1]
                            cx, cy = xy ÷ prob.y_grid, xy % prob.y_grid
                            lid = cx * prob.y_grid + cy
                            gx[lid+1] = cu * prob.x_grid + cx
                            gy[lid+1] = cv * prob.y_grid + cy
                            gid[lid+1] = gx[lid+1] * prob.vy + gy[lid+1]
                        end
                    end
                    for i in -1:nxy-1
                        if i >= 0
                            b = i % 2 + 1
                            sgd!(gpuR[b], gid[i+1], gpuP[b], gpuQ[b], 1, iter)
                        end
                        if i != nxy - 1
                            nx, ny, nid = gx[i+2], gy[i+2], gid[i+2]
                            a = (i + 1) % 2 + 1     # (i+1)%2
                            o = (i + 2) % 2 + 1     # (i+2)%2
                            JACC.synchronize()      # the kernel may read the buffers swapped below
                            if cur_gx[a] != nx || cur_gy[a] != ny
                                h2d_grid!(gpuR[a], prob, nid)
                            end
                            # feature p
                            if mx[a] == -1
                                if mx[o] == nx
                                    mx[o] = -1; mx[a] = nx
                                    gpuP[a], gpuP[o] = gpuP[o], gpuP[a]
                                else
                                    h2d!(gpuP[a], model.halfp, nx, nP); mx[a] = nx
                                end
                            elseif mx[a] != nx
                                if mx[o] == -1
                                    mx[a], mx[o] = nx, mx[a]
                                    gpuP[a], gpuP[o] = gpuP[o], gpuP[a]
                                    h2d!(gpuP[a], model.halfp, nx, nP); mx[a] = nx
                                elseif mx[o] == nx
                                    mx[a], mx[o] = nx, mx[a]
                                    gpuP[a], gpuP[o] = gpuP[o], gpuP[a]
                                else
                                    d2h!(model.halfp, gpuP[a], mx[a], nP)
                                    h2d!(gpuP[a], model.halfp, nx, nP); mx[a] = nx
                                end
                            end
                            # feature q (the original swaps the ids here, not next_global_y)
                            if my[a] == -1
                                if my[o] == ny
                                    my[o] = -1; my[a] = ny
                                    gpuQ[a], gpuQ[o] = gpuQ[o], gpuQ[a]
                                else
                                    h2d!(gpuQ[a], model.halfq, ny, nQ); my[a] = ny
                                end
                            elseif my[a] != ny
                                if my[o] == -1
                                    my[a], my[o] = my[o], my[a]
                                    gpuQ[a], gpuQ[o] = gpuQ[o], gpuQ[a]
                                    h2d!(gpuQ[a], model.halfq, ny, nQ); my[a] = ny
                                elseif my[o] == ny
                                    my[a], my[o] = my[o], my[a]
                                    gpuQ[a], gpuQ[o] = gpuQ[o], gpuQ[a]
                                else
                                    d2h!(model.halfq, gpuQ[a], my[a], nQ)
                                    h2d!(gpuQ[a], model.halfq, ny, nQ); my[a] = ny
                                end
                            end
                        end
                        JACC.synchronize()
                    end
                end
            end
            JACC.synchronize()
        end
        for b in 1:2
            mx[b] != -1 && d2h!(model.halfp, gpuP[b], mx[b], nP)
        end
        for b in 1:2
            my[b] != -1 && d2h!(model.halfq, gpuQ[b], my[b], nQ)
        end
    end
    foreach(finalize, gpuR); foreach(finalize, gpuP); foreach(finalize, gpuQ)
    transform_feature_vector!(model.halfp, model.floatp, model.ux, model.u_seg, model.k)
    transform_feature_vector!(model.halfq, model.floatq, model.vy, model.v_seg, model.k)
    finalize(gpu_dynamic_rate)
    finalize(rand_state)
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
end

function scale_model!(model, scale::Float32)
    @printf("scale model ...\n")
    t0 = time_ns()
    f = Float32(sqrt(scale))
    @inbounds for i in 1:model.m*model.k
        model.floatp[i] *= f
    end
    @inbounds for i in 1:model.n*model.k
        model.floatq[i] *= f
    end
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
end

function inv_shuffle!(vec, map, size, k)
    pivot = 0
    @inbounds while pivot < size
        if pivot == map[pivot+1]
            pivot += 1
            continue
        end
        nxt = Int(map[pivot+1])
        for d in 1:k
            vec[pivot*k+d], vec[nxt*k+d] = vec[nxt*k+d], vec[pivot*k+d]
        end
        map[pivot+1] = map[nxt+1]
        map[nxt+1] = nxt
    end
end

function shuffle_model!(model, inv_p, inv_q)
    @printf("shuffle model ...\n")
    t0 = time_ns()
    inv_shuffle!(model.floatp, inv_p, model.m, model.k)
    inv_shuffle!(model.floatq, inv_q, model.n, model.k)
    @printf("time elapsed:%.8fs\n\n\n", elapsed_s(t0))
end

function sgd_train(tr, para)
    @printf("sgd_train called\n")
    rng = Xoshiro(rand(RandomDevice(), UInt64))
    ave, std_dev = collect_data(tr)
    scale = max(1.0f-4, std_dev)
    p_map = gen_random_map(tr.m, rng)
    q_map = gen_random_map(tr.n, rng)
    inv_p = gen_inv_map(p_map)
    inv_q = gen_inv_map(q_map)
    shuffle_problem!(tr, p_map, q_map)
    grid_problem!(tr)
    scale_problem!(tr, Float32(1.0 / scale))
    para.lambda_p = para.lambda_p / scale
    para.lambda_q = para.lambda_q / scale
    model = init_model(tr, para.k, ave / std_dev)
    sgd_update_k128(para, model, tr, rng)
    scale_model!(model, scale)
    shuffle_model!(model, inv_p, inv_q)
    return model
end

function save_model(model, path)
    @printf("save_model ...\n")
    rm(path; force = true)
    open(path, "w") do io
        write(io, Int32(0), Int32(model.m), Int32(model.n), Int32(model.k), model.b)
        @printf("saving feature p(%d)...\n", model.m)
        write(io, @view model.floatp[1:model.m*model.k])
        @printf("saving feature q(%d)...\n", model.n)
        write(io, @view model.floatq[1:model.n*model.k])
    end
end

function main(args)
    local para, tr_path, model_path
    try
        para, tr_path, va_path, model_path = parse_argument(args)
        print_arg(para, tr_path, va_path, model_path)
        flush(stdout)
    catch e
        e isa ArgError || rethrow()
        println(e.msg)
        exit(1)
    end
    # the kernel handles k = 128 only ("only works for k=blockDim.x=128"), as the original
    tr = read_problem(tr_path)
    tr.u_grid, tr.v_grid, tr.x_grid, tr.y_grid = para.u_grid, para.v_grid, para.x_grid, para.y_grid
    tr.ux, tr.vy = para.ux, para.vy
    model = sgd_train(tr, para)
    save_model(model, model_path)
    @printf("\ntraining application finished...\n\n\n")
end

main(ARGS)
