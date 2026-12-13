# meanshift: mean-shift clustering of 3D points with a Gaussian kernel.
# Ported from meanshift-cuda. Usage: julia --project=../jacc-common main.jl <path to data> <path to centroids>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# constants.h
const RADIUS = 60.0f0
const SIGMA = 4.0f0
const DBL_SIGMA_SQ = 2 * SIGMA * SIGMA
const MIN_DISTANCE = 60.0f0
const NUM_ITER = 1000
const DIST_TO_REAL = 10.0f0
const N = Int32(10000)
const D = 3
const M = 3
const THREADS = 64
const BLOCKS = (N + THREADS - 1) ÷ THREADS
const TILE_WIDTH = THREADS
const U = 4  # N % U == 0

# Built with -use_fast_math: @fastmath on the kernel. D = 3 is unrolled
# into scalars (the original's per-thread new_position[D]).
@inline function mean_shift(tid, data, data_next)
    @fastmath begin
        row = (tid - 1) % Int32 * Int32(D)
        @inbounds x1, x2, x3 = data[row + 1], data[row + 2], data[row + 3]
        p1 = p2 = p3 = 0.0f0
        tot_weight = 0.0f0
        # loads of U points are issued together (nvcc unrolls this constant-trip loop)
        for i0 in Int32(0):Int32(U):(N - Int32(1))
            Base.Cartesian.@nexprs 4 u -> begin
                row_n_u = (i0 + Int32(u - 1)) * Int32(D)
                @inbounds y1_u, y2_u, y3_u = data[row_n_u + 1], data[row_n_u + 2], data[row_n_u + 3]
            end
            Base.Cartesian.@nexprs 4 u -> begin
                sq_dist = muladd(x3 - y3_u, x3 - y3_u, muladd(x2 - y2_u, x2 - y2_u, (x1 - y1_u) * (x1 - y1_u)))
                if sq_dist <= RADIUS
                    weight = exp(-sq_dist / DBL_SIGMA_SQ)
                    p1 = muladd(weight, y1_u, p1)
                    p2 = muladd(weight, y2_u, p2)
                    p3 = muladd(weight, y3_u, p3)
                    tot_weight += weight
                end
            end
        end
        @inbounds data_next[row + 1] = p1 / tot_weight
        @inbounds data_next[row + 2] = p2 / tot_weight
        @inbounds data_next[row + 3] = p3 / tot_weight
    end
    return nothing
end

# Stands in for the template JACC.shared copies into shared memory: every
# entry is written before it is read, so a constant zero needs no global load.
struct ZeroTemplate <: AbstractVector{Float32} end
Base.size(::ZeroTemplate) = (TILE_WIDTH * D,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = 0.0f0
const SHMEM = TILE_WIDTH * D * sizeof(Float32)

# The "opt" kernel: each block stages tiles of TILE_WIDTH points in JACC.shared
# (local_data) between JACC.sync_workgroup calls. valid_data is dropped: the
# padding points of the last tile contribute exact zeros, so the loop stops at
# the last real point (N % TILE_WIDTH is a multiple of U); same visit order.
@inline function mean_shift_tiling(gi, data, data_next, tmpl)
    sh = shared_inline(tmpl)
    @fastmath begin
        tid = (gi - 1) % Int32
        lid = tid % Int32(TILE_WIDTH)
        row = tid * Int32(D)
        local_row = lid * Int32(D)
        x1 = x2 = x3 = 0.0f0
        if tid < N  # the work items past N still reach every sync_workgroup
            @inbounds x1, x2, x3 = data[row + 1], data[row + 2], data[row + 3]
        end
        p1 = p2 = p3 = 0.0f0
        tot_weight = 0.0f0
        for t in Int32(0):Int32(BLOCKS - 1)
            tid_in_tile = t * Int32(TILE_WIDTH) + lid
            if tid_in_tile < N
                row_in_tile = tid_in_tile * Int32(D)
                @inbounds sh[local_row + 1] = data[row_in_tile + 1]
                @inbounds sh[local_row + 2] = data[row_in_tile + 2]
                @inbounds sh[local_row + 3] = data[row_in_tile + 3]
            end
            JACC.sync_workgroup()
            cnt = min(Int32(TILE_WIDTH), N - t * Int32(TILE_WIDTH))
            for i0 in Int32(0):Int32(U):(cnt - Int32(1))
                Base.Cartesian.@nexprs 4 u -> begin
                    row_n_u = (i0 + Int32(u - 1)) * Int32(D)
                    @inbounds y1_u, y2_u, y3_u = sh[row_n_u + 1], sh[row_n_u + 2], sh[row_n_u + 3]
                end
                Base.Cartesian.@nexprs 4 u -> begin
                    sq_dist = muladd(x3 - y3_u, x3 - y3_u, muladd(x2 - y2_u, x2 - y2_u, (x1 - y1_u) * (x1 - y1_u)))
                    if sq_dist <= RADIUS
                        weight = exp(-sq_dist / DBL_SIGMA_SQ)
                        p1 = muladd(weight, y1_u, p1)
                        p2 = muladd(weight, y2_u, p2)
                        p3 = muladd(weight, y3_u, p3)
                        tot_weight += weight
                    end
                end
            end
            JACC.sync_workgroup()
        end
        if tid < N
            @inbounds data_next[row + 1] = p1 / tot_weight
            @inbounds data_next[row + 2] = p2 / tot_weight
            @inbounds data_next[row + 3] = p3 / tot_weight
        end
    end
    return nothing
end

function load_csv(path, n, d)
    @assert isfile(path)
    m = Vector{Float32}(undef, n * d)
    for (i, line) in enumerate(Iterators.take(eachline(path), n))
        cells = split(line, ',')
        for j in 1:d
            m[(i - 1) * d + j] = parse(Float32, cells[j])
        end
    end
    return m
end

function reduce_to_centroids(data, min_distance)
    centroids = [data[1:D]]
    for i in 0:(N - 1)
        at_least_one_close = false
        for c in centroids
            dist = 0.0f0
            for j in 1:D
                dist += (data[i * D + j] - c[j]) * (data[i * D + j] - c[j])
            end
            if dist <= min_distance
                at_least_one_close = true
            end
        end
        if !at_least_one_close
            push!(centroids, data[(i * D + 1):(i * D + D)])
        end
    end
    return centroids
end

function are_close_to_real(centroids, real, eps_to_real)
    # the original indexes centroids[0..M-1] unchecked; fewer fails the size check anyway
    length(centroids) < M && return false
    are_close = falses(M)
    for i in 1:M, j in 0:(M - 1)
        dist = 0.0f0
        for k in 1:D
            dist += (centroids[i][k] - real[j * D + k]) * (centroids[i][k] - real[j * D + k])
        end
        if dist <= eps_to_real
            are_close[i] = true
        end
    end
    return all(are_close)
end

function run(kernel, d_data, d_data_next, label; range = Int(N), extra = (), shmem = 0)
    time = 0
    for it in 1:NUM_ITER
        # fresh locals for the closure (capturing the swapped variables would box them)
        src, dst = isodd(it) ? (d_data, d_data_next) : (d_data_next, d_data)
        time += elapsed_ns() do
            JACC.parallel_for(range = range, f = kernel, args = (src, dst, extra...),
                              sync = false, threads = THREADS, shmem_size = shmem)
        end
    end
    isodd(NUM_ITER) && (d_data = d_data_next)
    print("\nAverage execution time of mean-shift ($label) ", Printf.format(Printf.Format("%g"), Float32(time * 1.0f-6) / NUM_ITER), " ms\n\n")
    return d_data
end

function verify(d_data, real)
    centroids = reduce_to_centroids(Array(d_data), MIN_DISTANCE)
    are_close = are_close_to_real(centroids, real, DIST_TO_REAL)
    println(length(centroids) == M && are_close ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        println("Usage: ", PROGRAM_FILE, " <path to data> <path to centroids>")
        exit(1)
    end
    path_to_data, path_to_centroids = args
    print("\nDATASET:    ", path_to_data, "\nNUM POINTS: ", N, "\nDIM:        ", D,
          "\nBLOCKS:     ", BLOCKS, "\nTHREADS:    ", THREADS, "\nTILE WIDTH: ", TILE_WIDTH, "\n")

    real = load_csv(path_to_centroids, M, D)
    data = load_csv(path_to_data, N, D)

    d_data = JACC.array(data)
    d_data_next = JACC.zeros(Float32, N * D)
    # JIT warm-up (the original's first timed launch is cold, but has no JIT)
    JACC.parallel_for(range = Int(N), f = mean_shift, args = (d_data, d_data_next), threads = THREADS, shmem_size = 0)

    verify(run(mean_shift, d_data, d_data_next, "base"), real)

    d_data = JACC.array(data)  # reset device data
    JACC.parallel_for(range = BLOCKS * THREADS, f = mean_shift_tiling, args = (d_data, d_data_next, ZeroTemplate()),
                      threads = THREADS, shmem_size = SHMEM)  # JIT warm-up
    verify(run(mean_shift_tiling, d_data, d_data_next, "opt"; range = BLOCKS * THREADS,
               extra = (ZeroTemplate(),), shmem = SHMEM), real)
end

main(ARGS)
