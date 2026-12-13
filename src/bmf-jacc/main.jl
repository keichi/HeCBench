# bmf (cuBool): Boolean matrix factorization C ~ A*B by Metropolis-Hastings
# flips of bit-packed factor rows and columns. Ported from bmf-cuda.
# Usage: julia -t auto --project=../jacc-common main.jl DATASET [-r runs] [-v verbosity]
#        [-d dim] [-l lines] [-i iter] [-e err] [--show s] [--ts t] [--te t]
#        [-w weight] [--factor f] [--move m] [--seed s] [--fc c] [--fd d] [--stuck s]
# The two experiment slots run as two Julia tasks (CUDA's two OpenMP threads on
# per-thread default streams); each run draws its two seeds in one locked step.
import JACC
JACC.@init_backend
using Printf, Dates
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARPSPERBLOCK = 16
const BS = WARPSPERBLOCK * 32
sdiv(x, y) = (x + y - one(y)) ÷ y

# ---------------------------------------------------------------- RNG (rngpu.hpp)
struct Kiss
    x::UInt32; y::UInt32; z::UInt32; w::UInt32; c::UInt32
end

@inline function nvidia_hash(x::UInt32)
    x = (x + 0x7ed55d16) + (x << 12)
    x = (x ⊻ 0xc761c23c) ⊻ (x >> 19)
    x = (x + 0x165667b1) + (x << 5)
    x = (x + 0xd3a2646c) ⊻ (x << 9)
    x = (x + 0xfd7046c5) + (x << 3)
    x = (x ⊻ 0xb55a4f09) ⊻ (x >> 16)
    return x
end

@inline function kiss_init(seed::UInt32)
    w = seed == 0 ? 0xffffffff : seed
    x = y = z = UInt32(0)
    for _ in 1:8
        x = nvidia_hash(w); y = nvidia_hash(x); z = nvidia_hash(y); w = nvidia_hash(z)
    end
    return Kiss(x, y, z, w, UInt32(0))
end

@inline function kiss(s::Kiss)
    y = s.y
    y ⊻= y << 5; y ⊻= y >> 7; y ⊻= y << 22
    t = reinterpret(Int32, s.z + s.w + s.c)
    x = s.x + UInt32(1411392427)
    w = reinterpret(UInt32, t) & 0x7fffffff
    return x + y + w, Kiss(x, y, s.w, w, UInt32(t < 0))
end

# ---------------------------------------------------------------- updates_and_measures.cuh
const UMAXF = Float32(typemax(UInt32))

# Every helper takes the state by value, as the original does.
@inline function flip_mask(factorDim::UInt32, s::Kiss, chance::Float32, depth::UInt32)
    r, s = kiss(s)
    if Float32(r) / UMAXF < chance
        m = 0xffffffff >> (UInt32(32) - factorDim)
        for _ in 1:depth
            k, s = kiss(s)
            m &= k
        end
        return m
    else
        k, _ = kiss(s)
        return UInt32(1) << (k % factorDim)
    end
end

@inline function metro(s::Kiss, err::Float32, temperature::Float32, emax)
    err <= 0 && return true
    temperature <= 0 && return false
    r, _ = kiss(s)
    return Float32(r) / UMAXF < exp(-err / Float32(emax) / temperature)
end

@inline error_measure(test::Int32, truth::Int32, w::Float32) =
    truth == 1 ? w * Float32(test ⊻ truth) : Float32(test ⊻ truth)

# Lane 0's value of a __shfl_down tree over the 32 floats of a warp (stored as bits).
@inline function warp_tree(sh, base)
    v = ntuple(k -> reinterpret(Float32, @inbounds sh[base + k]), Val(32))
    v16 = ntuple(k -> v[k] + v[k + 16], Val(16))
    v8 = ntuple(k -> v16[k] + v16[k + 8], Val(8))
    v4 = ntuple(k -> v8[k] + v8[k + 4], Val(4))
    v2 = ntuple(k -> v4[k] + v4[k + 2], Val(2))
    return v2[1] + v2[2]
end

# ---------------------------------------------------------------- kernels
function init_factor(tid, Ab, height, factorDim::UInt32, seed::UInt32, threshold::Float32)
    randDepth = unsafe_trunc(Int32, -log2(threshold) + 1.0f0)
    Ai = UInt32(0)
    if randDepth < 16
        s = kiss_init(seed + UInt32(tid - 1))
        Ai = 0xffffffff >> (UInt32(32) - factorDim)
        for _ in 1:randDepth
            k, s = kiss(s)
            Ai &= k
        end
    end
    @inbounds Ab[tid] = Ai
    return nothing
end

# shared: [1:512] B or A tile, [513:1024] C tile, [1025:1536] float bits for reductions
const SH_LEN = 3 * BS

function distance_rows(gi, Ab, Bb, Cb, height::UInt32, width::UInt32, padded_width::UInt32,
                       weight::Float32, gerr)
    sh = shared_inline(SharedZeros{UInt32,SH_LEN}())
    t = UInt32((gi - 1) % BS)
    warpIntern = t ÷ UInt32(32)
    lane = t % UInt32(32)
    i = UInt32((gi - 1) ÷ BS) * UInt32(WARPSPERBLOCK) + warpIntern
    A_i = i < height ? @inbounds(Ab[i + 1]) : UInt32(0)
    vecFirst = (i ÷ UInt32(32)) * padded_width
    vecLane = i % UInt32(32)
    pwb = sdiv(width, UInt32(BS)) * UInt32(BS)
    e = 0.0f0
    j = t
    while j < pwb
        @inbounds sh[t + 1] = j < width ? Bb[j + 1] : UInt32(0)
        @inbounds sh[BS + t + 1] = j < width ? Cb[vecFirst + j + 1] : UInt32(0)
        JACC.sync_workgroup()
        if i < height
            for w in 0:WARPSPERBLOCK-1
                B_j = @inbounds sh[w * 32 + lane + 1]
                C_ij = Int32((@inbounds(sh[BS + w * 32 + lane + 1]) >> vecLane) & 1)
                product = Int32((B_j & A_i) != 0)
                e += error_measure(product, C_ij, weight)
            end
        end
        JACC.sync_workgroup()
        j += UInt32(BS)
    end
    # blockReduceSum: warp trees, then a 16-wide tree over the warp sums
    @inbounds sh[2BS + t + 1] = reinterpret(UInt32, e)
    JACC.sync_workgroup()
    if lane == 0
        @inbounds sh[BS + warpIntern + 1] = reinterpret(UInt32, warp_tree(sh, 2BS + warpIntern * 32))
    end
    JACC.sync_workgroup()
    if t == 0
        v = ntuple(k -> reinterpret(Float32, @inbounds sh[BS + k]), Val(16))
        v8 = ntuple(k -> v[k] + v[k + 8], Val(8))
        v4 = ntuple(k -> v8[k] + v8[k + 4], Val(4))
        v2 = ntuple(k -> v4[k] + v4[k + 2], Val(2))
        JACC.@atomic gerr[1] += v2[1] + v2[2]
    end
    return nothing
end

struct UpdParams
    height::UInt32
    width::UInt32
    padded_width::UInt32
    factorDim::UInt32
    start::UInt32
    seed::UInt32
    temperature::Float32
    flipManyChance::Float32
    flipManyDepth::UInt32
    weight::Float32
end

# [A] row change kernel
function update_rows(gi, A, B, C, gerr, p::UpdParams)
    sh = shared_inline(SharedZeros{UInt32,SH_LEN}())
    t = UInt32((gi - 1) % BS)
    lane = t % UInt32(32)
    warpId = UInt32((gi - 1) ÷ BS) * UInt32(WARPSPERBLOCK) + t ÷ UInt32(32)
    phb = sdiv(p.height, UInt32(WARPSPERBLOCK)) * UInt32(WARPSPERBLOCK)
    i = (p.start + warpId) % phb
    valid = i < p.height
    A_i = valid ? @inbounds(A[i + 1]) : UInt32(0)
    state = kiss_init(p.seed + warpId)
    A_new = valid ? A_i ⊻ flip_mask(p.factorDim, state, p.flipManyChance, p.flipManyDepth) : UInt32(0)
    vecFirst = (i ÷ UInt32(32)) * p.padded_width
    vecLane = i % UInt32(32)
    pwb = sdiv(p.width, UInt32(BS)) * UInt32(BS)
    e = 0.0f0
    j = t
    while j < pwb
        @inbounds sh[t + 1] = j < p.width ? B[j + 1] : UInt32(0)
        @inbounds sh[BS + t + 1] = j < p.width ? C[vecFirst + j + 1] : UInt32(0)
        JACC.sync_workgroup()
        if valid
            for w in 0:WARPSPERBLOCK-1
                B_j = @inbounds sh[w * 32 + lane + 1]
                C_ij = Int32((@inbounds(sh[BS + w * 32 + lane + 1]) >> vecLane) & 1)
                pn = Int32((B_j & A_new) != 0)
                po = Int32((B_j & A_i) != 0)
                e += error_measure(pn, C_ij, p.weight) - error_measure(po, C_ij, p.weight)
            end
        end
        JACC.sync_workgroup()
        j += UInt32(BS)
    end
    @inbounds sh[2BS + t + 1] = reinterpret(UInt32, e)
    JACC.sync_workgroup()
    if valid && lane == 0
        ew = warp_tree(sh, 2BS + (t ÷ UInt32(32)) * 32)
        if metro(state, ew, p.temperature, p.width)
            @inbounds A[i + 1] = A_new
            JACC.@atomic gerr[1] += ew
        end
    end
    return nothing
end

# [B] col change kernel
function update_cols(gi, A, B, C, gerr, p::UpdParams)
    sh = shared_inline(SharedZeros{UInt32,SH_LEN}())
    t = UInt32((gi - 1) % BS)
    lane = t % UInt32(32)
    warpId = UInt32((gi - 1) ÷ BS) * UInt32(WARPSPERBLOCK) + t ÷ UInt32(32)
    pwb16 = sdiv(p.width, UInt32(WARPSPERBLOCK)) * UInt32(WARPSPERBLOCK)
    j = (p.start + warpId) % pwb16
    valid = j < p.width
    B_j = valid ? @inbounds(B[j + 1]) : UInt32(0)
    state = kiss_init(p.seed + warpId)
    B_new = valid ? B_j ⊻ flip_mask(p.factorDim, state, p.flipManyChance, p.flipManyDepth) : UInt32(0)
    col_in_tile = j % UInt32(32)
    colFirst = j ÷ UInt32(32) * UInt32(32)
    hC = sdiv(p.height, UInt32(32))
    phb = sdiv(p.height, UInt32(BS)) * UInt32(BS)
    e = 0.0f0
    i = t
    while i < phb
        @inbounds sh[t + 1] = i < p.height ? A[i + 1] : UInt32(0)
        vecRow = i ÷ UInt32(32)
        @inbounds sh[BS + t + 1] = vecRow < hC ? C[vecRow * p.padded_width + colFirst + lane + 1] : UInt32(0)
        JACC.sync_workgroup()
        if valid
            for w in 0:WARPSPERBLOCK-1
                A_i = @inbounds sh[w * 32 + lane + 1]
                C_ij = Int32((@inbounds(sh[BS + w * 32 + col_in_tile + 1]) >> lane) & 1)
                pn = Int32((A_i & B_new) != 0)
                po = Int32((A_i & B_j) != 0)
                e += error_measure(pn, C_ij, p.weight) - error_measure(po, C_ij, p.weight)
            end
        end
        JACC.sync_workgroup()
        i += UInt32(BS)
    end
    @inbounds sh[2BS + t + 1] = reinterpret(UInt32, e)
    JACC.sync_workgroup()
    if valid && lane == 0
        ew = warp_tree(sh, 2BS + (t ÷ UInt32(32)) * 32)
        if metro(state, ew, p.temperature, p.height)
            @inbounds B[j + 1] = B_new
            JACC.@atomic gerr[1] += ew
        end
    end
    return nothing
end

# ---------------------------------------------------------------- config
Base.@kwdef mutable struct Config
    verbosity::Int = 1
    linesAtOnce::UInt32 = 0
    maxIterations::UInt64 = 0
    distanceThreshold::Float32 = -floatmax(Float32)
    distanceShowEvery::UInt64 = typemax(UInt64)
    tempStart::Float32 = 0.0f0
    tempEnd::Float32 = -1.0f0
    reduceFactor::Float32 = 0.98f0
    reduceStep::UInt64 = typemax(UInt64)
    seed::UInt32 = 0
    loadBalance::Bool = false
    flipManyChance::Float32 = 0.1f0
    flipManyDepth::UInt32 = 2
    stuckIterationsBeforeBreak::UInt64 = typemax(UInt64)
    factorDim::UInt8 = 20
    weight::Int = 1
end

fmt(x::Float32) = @sprintf("%g", x)

# ---------------------------------------------------------------- cuBool
mutable struct Slot
    d_A::Any
    d_B::Any
    distance::Float32
    d_distance::Any
    factorDim::UInt32
end

mutable struct CuBool
    height::UInt32
    width::UInt32
    padded_width::UInt32
    density::Float32
    d_C::Any
    slots::Vector{Slot}
    best_A::Vector{UInt32}
    best_B::Vector{UInt32}
    best_distance::Float32
    best_init::Bool
    lock::ReentrantLock
end

function CuBool(C0::Vector{UInt32}, height, width, density, nslots)
    println("~~~ GPU cuBool ~~~")
    println("Using device 0: ", JACC.backend)  # JACC exposes no device name
    hC = sdiv(height, 32)
    pw = sdiv(width, 32) * 32
    slots = [Slot(JACC.zeros(UInt32, height), JACC.zeros(UInt32, width), 0.0f0,
                  JACC.zeros(Float32, 1), 20) for _ in 1:nslots]
    println("cuBool allocation complete.")
    println("Matrix dimensions:\t", height, "x", width)
    hC * width == length(C0) || error("cuBool construction: Matrix dimension mismatch.")
    Cp = zeros(UInt32, pw, hC)  # row-pitched copy (padding zeroed)
    for r in 1:hC
        Cp[1:width, r] .= @view C0[(r - 1) * width + 1:r * width]
    end
    cb = CuBool(height, width, pw, density, JACC.array(vec(Cp)), slots, UInt32[], UInt32[],
                floatmax(Float32), false, ReentrantLock())
    println("cuBool initialization complete.")
    println("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
    return cb
end

function init_chance(density::Float32, factorDim)
    return sqrt(1.0f0 - (1.0f0 - density)^(1.0f0 / Float32(factorDim)))
end

function initialize_factors!(cb::CuBool, h::Slot, factorDim, seed::UInt32)
    h.factorDim = factorDim
    thr = init_chance(cb.density, factorDim)
    JACC.parallel_for(range = Int(cb.height), f = init_factor,
                      args = (h.d_A, cb.height, UInt32(factorDim), seed, thr), sync = false, shmem_size = 0)
    seed += cb.height
    JACC.parallel_for(range = Int(cb.width), f = init_factor,
                      args = (h.d_B, cb.width, UInt32(factorDim), seed, thr), sync = false, shmem_size = 0)
    h.distance = -1
end

function calculate_distance!(cb::CuBool, h::Slot, weight::Float32)
    fill!(h.d_distance, 0.0f0)
    nb = sdiv(Int(cb.height), WARPSPERBLOCK)
    JACC.parallel_for(range = nb * BS, f = distance_rows,
                      args = (h.d_A, h.d_B, cb.d_C, cb.height, cb.width, cb.padded_width, weight, h.d_distance),
                      sync = false, threads = BS, shmem_size = SH_LEN * 4)
    h.distance = Array(h.d_distance)[1]
end

function launch_update!(cb::CuBool, h::Slot, rows::Bool, lines, start, seed, temperature, cfg, weight)
    n = rows ? cb.height : cb.width
    nb = Int(sdiv(min(lines, n), UInt32(WARPSPERBLOCK)))
    p = UpdParams(cb.height, cb.width, cb.padded_width, h.factorDim, start, seed, temperature,
                  cfg.flipManyChance, cfg.flipManyDepth, weight)
    JACC.parallel_for(range = nb * BS, f = rows ? update_rows : update_cols,
                      args = (h.d_A, h.d_B, cb.d_C, h.d_distance, p),
                      sync = false, threads = BS, shmem_size = SH_LEN * 4)
end

function run!(cb::CuBool, id, cfg::Config)
    h = cb.slots[id + 1]
    out = IOBuffer()
    H, W = cb.height, cb.width
    calculate_distance!(cb, h, Float32(cfg.weight))
    if cfg.verbosity > 0
        print(out, "\tStart distance for slot ", id, "\tabs_err: ", fmt(h.distance),
              "\trel_err: ", fmt(h.distance / H / W), '\n')
    end
    lines = sdiv(cfg.linesAtOnce, UInt32(WARPSPERBLOCK)) * UInt32(WARPSPERBLOCK)
    if cfg.loadBalance
        mpl = UInt32(28 * WARPSPERBLOCK)  # shortcut: SM count of the RTX 3060 hard-coded (JACC exposes none)
        lines = lines ÷ mpl * mpl
        lines == 0 && (lines = mpl)
    end
    if cfg.verbosity > 1
        print(out, "- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n")
        print(out, "- - - - Starting ", cfg.maxIterations, " GPU iterations, changing ", lines, " lines each time\n")
        print(out, "- - - - Showing error every ", cfg.distanceShowEvery, " steps\n")
        if cfg.tempStart > 0
            print(out, "- - - - Start temperature ", fmt(cfg.tempStart), " multiplied by ", fmt(cfg.reduceFactor),
                  " every ", cfg.reduceStep, " steps\n")
            print(out, "- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n")
        end
    end
    state = kiss_init(cfg.seed)
    temperature = cfg.tempStart
    weight = Float32(cfg.weight)
    iteration = UInt64(0)
    stuck = UInt64(0)
    distancePrev = h.distance
    syncStep = 100
    while true
        h.distance > cfg.distanceThreshold || break
        cont = iteration < cfg.maxIterations
        iteration += 1
        (cont && temperature > cfg.tempEnd && stuck < cfg.stuckIterationsBeforeBreak) || break

        k, state = kiss(state)
        line = (k % H) ÷ UInt32(WARPSPERBLOCK) * UInt32(WARPSPERBLOCK)
        k, state = kiss(state)
        launch_update!(cb, h, true, lines, line, k + (iteration % UInt32), temperature / 10, cfg, weight)
        k, state = kiss(state)
        line = (k % W) ÷ UInt32(WARPSPERBLOCK) * UInt32(WARPSPERBLOCK)
        k, state = kiss(state)
        launch_update!(cb, h, false, lines, line, k + (iteration % UInt32), temperature / 10, cfg, weight)
        JACC.synchronize()

        if iteration % syncStep == 0
            h.distance = Array(h.d_distance)[1]
            stuck = h.distance == distancePrev ? stuck + syncStep : UInt64(0)
            distancePrev = h.distance
        end
        if cfg.verbosity > 1 && iteration % cfg.distanceShowEvery == 0
            print(out, "Iteration: ", iteration, "\tabs_err: ", fmt(h.distance), "\trel_err: ",
                  fmt(h.distance / H / W), "\ttemp: ", fmt(temperature), '\n')
        end
        if iteration % cfg.reduceStep == 0
            temperature *= cfg.reduceFactor
            weight > 1 && (weight *= cfg.reduceFactor)
            weight < 1 && (weight = 1.0f0)
        end
    end
    if cfg.verbosity > 0
        print(out, "\tBreak condition for slot ", id, ":\t")
        iteration < cfg.maxIterations || print(out, "Reached iteration limit: ", cfg.maxIterations)
        h.distance > cfg.distanceThreshold || print(out, "Distance below threshold: ", fmt(cfg.distanceThreshold))
        temperature > cfg.tempEnd || print(out, "Temperature below threshold")
        stuck < cfg.stuckIterationsBeforeBreak || print(out, "Stuck for ", stuck, " iterations")
        print(out, " after ", iteration, " iterations.\n")
    end
    calculate_distance!(cb, h, 1.0f0)  # hamming distance for the final judgement
    if cfg.verbosity > 0
        print(out, "\tFinal distance for slot ", id, "\tabs_err: ", fmt(h.distance),
              "\trel_err: ", fmt(h.distance / H / W), '\n')
    end
    lock(cb.lock) do
        if h.distance < cb.best_distance
            cfg.verbosity > 0 && print(out, "\tResult is better than previous best. Copying to host.\n")
            cb.best_distance = h.distance
            cb.best_A = Array(h.d_A)
            cb.best_B = Array(h.d_B)
            cb.best_init = true
        end
        print(String(take!(out)))
    end
    return h.distance / H / W
end

function run_multiple!(cb::CuBool, nruns, cfg::Config)
    dists = zeros(Float32, nruns)
    state = Ref(kiss_init(cfg.seed))
    next = Threads.Atomic{Int}(0)
    @sync for id in 0:length(cb.slots)-1
        Threads.@spawn begin
            while (i = Threads.atomic_add!(next, 1)) < nruns
                cfg_i = deepcopy(cfg)
                seed, s = lock(cb.lock) do
                    a, st = kiss(state[]); b, st = kiss(st); state[] = st
                    println("Starting run ", i, " in slot ", id, " with seed ", b)
                    a, b
                end
                cfg_i.seed = s
                initialize_factors!(cb, cb.slots[id + 1], cfg_i.factorDim, seed)
                dists[i + 1] = run!(cb, id, cfg_i)
            end
        end
    end
    return dists
end

# ---------------------------------------------------------------- host side
function read_input(filename)
    io = open(filename)
    height, width, ones = parse.(Int, split(readline(io)))
    C0 = zeros(UInt32, sdiv(height, 32) * width)
    nz = 0
    for _ in 1:ones
        r, c = parse.(Int, split(readline(io)))
        C0[r ÷ 32 * width + c + 1] |= UInt32(1) << (r % 32)
        nz += 1
    end
    close(io)
    density = Float32(nz) / height / width
    println("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
    println("READING OF DATA FILE COMPLETE")
    @printf("Read height: %i\nRead width: %i\nNon-zero elements: %i\nDensity: %f\n", height, width, nz, density)
    println("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
    return C0, height, width, density
end

datestamp() = (n = now(); string(month(n), '-', day(n), '_', hour(n), ':', minute(n), ':', second(n)))

function write_distances(filename, d)
    fn = string(filename, "_distances_", datestamp(), ".txt")
    open(fn, "w") do io
        print(io, join(fmt.(d), "\n"))
    end
    println("Writing to files \"", fn, "\" complete")
end

function write_factors(filename, A, B, factorDim)
    ds = datestamp()
    for (M, tag) in ((A, "A"), (B, "B"))
        fn = string(filename, "_factor_", tag, "_", ds, ".data")
        open(fn, "w") do io
            println(io, length(M), " ", Int(factorDim), " ", sum(count_ones, M; init = 0))
            for m in M
                for k in 0:factorDim-1
                    print(io, (m >> k) & 1)
                end
                print(io, '\n')
            end
        end
    end
    println("Writing to files \"", filename, "_factor_A_", ds, ".data\" and \"",
            filename, "_factor_B_", ds, ".data\" complete")
end

function errors_cpu(A, B, C0, height, width)
    tp = tn = fp = fn = 0
    for j in 0:width-1, i in 0:height-1
        product = (A[i + 1] & B[j + 1]) != 0
        C_ij = (C0[i ÷ 32 * width + j + 1] >> (i % 32)) & 1 == 1
        tp += C_ij & product
        tn += !(C_ij | product)
        fp += !C_ij & product
        fn += C_ij & !product
    end
    return tp, tn, fp, fn
end

function parse_args(args)
    cfg = Config()
    filename = ""
    numRuns = 1
    k = 1
    while k <= length(args)
        a = args[k]
        if !startswith(a, "-")
            filename = a; k += 1; continue
        end
        v = args[k + 1]
        a == "-r" ? (numRuns = parse(Int, v)) :
        a == "-v" ? (cfg.verbosity = parse(Int, v)) :
        a == "-d" ? (cfg.factorDim = parse(UInt8, v)) :
        a == "-l" ? (cfg.linesAtOnce = parse(UInt32, v)) :
        a == "-i" ? (cfg.maxIterations = parse(UInt64, v)) :
        a == "-e" ? (cfg.distanceThreshold = parse(Float32, v)) :
        a == "--show" ? (cfg.distanceShowEvery = parse(UInt64, v)) :
        a == "--ts" ? (cfg.tempStart = parse(Float32, v)) :
        a == "--te" ? (cfg.tempEnd = parse(Float32, v)) :
        a in ("-w", "--weight") ? (cfg.weight = parse(Int, v)) :
        a == "--factor" ? (cfg.reduceFactor = parse(Float32, v)) :
        a == "--move" ? (cfg.reduceStep = parse(UInt64, v)) :
        a == "--seed" ? (cfg.seed = parse(UInt32, v)) :
        a == "--fc" ? (cfg.flipManyChance = parse(Float32, v)) :
        a == "--fd" ? (cfg.flipManyDepth = parse(UInt32, v)) :
        a == "--stuck" ? (cfg.stuckIterationsBeforeBreak = parse(UInt64, v)) :
        error("unknown option $a")
        k += 2
    end
    isempty(filename) && error("usage: main.jl DATASET [options]")
    return filename, numRuns, cfg
end

function main(args)
    filename, numRuns, cfg = parse_args(args)
    println("verbosity ", cfg.verbosity)
    println("factorDim ", Int(cfg.factorDim))
    println("maxIterations ", cfg.maxIterations)
    println("linesAtOnce ", cfg.linesAtOnce)
    println("distanceThreshold ", fmt(cfg.distanceThreshold))
    println("distanceShowEvery ", cfg.distanceShowEvery)
    println("stuckIterationsBeforeBreak ", cfg.stuckIterationsBeforeBreak)
    println("tempStart ", fmt(cfg.tempStart))
    println("tempEnd ", fmt(cfg.tempEnd))
    println("reduceFactor ", fmt(cfg.reduceFactor))
    println("reduceStep ", cfg.reduceStep)
    println("seed ", cfg.seed)
    println("loadBalance ", Int(cfg.loadBalance))
    println("flipManyChance ", fmt(cfg.flipManyChance))
    println("flipManyDepth ", cfg.flipManyDepth)
    println("weight ", cfg.weight)

    filename == "test" && error("the generated 'test' matrix is not ported")
    C0, height, width, density = read_input(filename)
    cb = CuBool(C0, height, width, density, min(2, numRuns))

    # JIT warm-up, not in the original: every run re-initializes the slot it uses
    h = cb.slots[1]
    initialize_factors!(cb, h, cfg.factorDim, UInt32(1))
    calculate_distance!(cb, h, 1.0f0)
    launch_update!(cb, h, true, UInt32(16), UInt32(0), UInt32(1), 0.0f0, cfg, 1.0f0)
    launch_update!(cb, h, false, UInt32(16), UInt32(0), UInt32(1), 0.0f0, cfg, 1.0f0)
    JACC.synchronize()

    t0 = time_ns()
    dists = run_multiple!(cb, numRuns, cfg)
    JACC.synchronize()
    println("# elapsed time (GPUKERNELLOOP): ", fmt(Float32((time_ns() - t0) / 1e9)), "s")

    cb.best_init || (println(stderr, "Best result not initialized."); return)
    A, B = cb.best_A, cb.best_B
    write_distances(filename, dists)
    write_factors(filename * "_best", A, B, cfg.factorDim)

    tp, tn, fp, fn = errors_cpu(A, B, C0, height, width)
    total = fp + fn
    print("true_positives: \t", tp, '\t')
    print("true_negatives: \t", tn, '\n')
    print("false_positives:\t", fp, '\t')
    print("false_negatives:\t", fn, '\n')
    print("total error:\t", total, '\t')
    print("rel error:\t", fmt(Float32(total) / (tp + tn + fp + fn)), '\n')
    print("precision:\t", fmt(1.0f0 * tp / (tp + fp) * 100), " %\n")
    print("recall:   \t", fmt(1.0f0 * tp / (tp + fn) * 100), " %\n")
    print("F1 score: \t", fmt(2.0f0 * tp / (2tp + fp + fn)), "\n")
    println("A uses ", count_ones(reduce(|, A)), " of ", Int(cfg.factorDim), " columns")
    println("B uses ", count_ones(reduce(|, B)), " of ", Int(cfg.factorDim), " columns")
end

main(ARGS)
