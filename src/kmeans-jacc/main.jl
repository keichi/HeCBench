# kmeans: Rodinia k-means clustering (membership on the device, centres on the host).
# Ported from kmeans-cuda (same as kmeans-omp). Usage:
#   julia --project=../jacc-common main.jl -r -n 5 -m 15 -l 10 -o -i ../data/kmeans/kdd_cup
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256
const BLOCK_SIZE2 = 256

@inline function feature_transpose(tid, feature_swap, feature, nfeatures::Int32, npoints::Int32)
    t = (tid - 1) % Int32
    for i in Int32(0):(nfeatures - Int32(1))
        @inbounds feature_swap[i * npoints + t + 1] = feature[t * nfeatures + i + 1]
    end
    return nothing
end

@inline function find_membership(pid, feature, cluster, member, nclusters::Int32, nfeatures::Int32, npoints::Int32)
    point_id = (pid - 1) % Int32
    index = Int32(0)
    min_dist = floatmax(Float32)
    for i in Int32(0):(nclusters - Int32(1))
        ans = 0.0f0
        for l in Int32(0):(nfeatures - Int32(1))
            @inbounds d = feature[l * npoints + point_id + 1] - cluster[i * nfeatures + l + 1]
            ans += d * d
        end
        if ans < min_dist
            min_dist = ans
            index = i
        end
    end
    @inbounds member[point_id + 1] = index
    return nothing
end

# rmse.cpp (the CUDA build has no -fopenmp: serial)
@inline function euclid_dist_2(f, p, c, centres, nfeatures)
    ans = 0.0f0
    @inbounds for k in 1:nfeatures
        d = f[k, p] - centres[k, c]
        ans += d * d
    end
    return ans
end

function rms_err(features, nfeatures, npoints, centres, nclusters)
    sum_euclid = 0.0f0
    for p in 1:npoints
        index = 0
        max_dist = floatmax(Float32)
        for c in 1:nclusters
            dist = euclid_dist_2(features, p, c, centres, nfeatures)
            if dist < max_dist
                max_dist = dist
                index = c
            end
        end
        sum_euclid += euclid_dist_2(features, p, index, centres, nfeatures)
    end
    return sqrt(sum_euclid / Float32(npoints))
end

# features: nfeatures x npoints (the C row-major [npoints][nfeatures] layout)
function cluster(npoints, nfeatures, features, min_nclusters, max_nclusters, threshold::Float32,
                 isRMSE, nloops, state)
    index = 0
    membership = Vector{Int32}(undef, npoints)
    membership_OCL = Vector{Int32}(undef, npoints)

    d_feature = JACC.array(vec(features))
    d_feature_swap = JACC.array(Float32, npoints * nfeatures)
    d_membership = JACC.array(Int32, npoints)
    nf32, np32 = Int32(nfeatures), Int32(npoints)

    for nclusters in min_nclusters:max_nclusters
        nclusters > npoints && break
        JACC.parallel_for(range = npoints, f = feature_transpose,
                          args = (d_feature_swap, d_feature, nf32, np32),
                          sync = false, threads = BLOCK_SIZE, shmem_size = 0)

        clusters = Matrix{Float32}(undef, nfeatures, nclusters)
        initial = collect(0:(npoints - 1))
        initial_points = npoints
        d_clusters = JACC.array(Float32, nclusters * nfeatures)

        for lp in 0:(nloops - 1)
            n = 0
            i = 0
            while i < nclusters && initial_points >= 0
                for j in 1:nfeatures
                    clusters[j, i + 1] = features[j, initial[n + 1] + 1]
                end
                temp = initial[n + 1]
                initial[n + 1] = initial[initial_points]
                initial[initial_points] = temp
                initial_points -= 1
                n += 1
                i += 1
            end

            fill!(membership, -1)
            new_centers_len = zeros(Int32, nclusters)
            new_centers = zeros(Float32, nfeatures, nclusters)

            loop = 0
            while true
                delta = 0.0f0
                copyto!(d_clusters, vec(clusters))
                JACC.parallel_for(range = npoints, f = find_membership,
                                  args = (d_feature_swap, d_clusters, d_membership, Int32(nclusters), nf32, np32),
                                  sync = false, threads = BLOCK_SIZE2, shmem_size = 0)
                copyto!(membership_OCL, d_membership)

                @inbounds for p in 1:npoints
                    cid = membership_OCL[p] + 1
                    new_centers_len[cid] += Int32(1)
                    if membership_OCL[p] != membership[p]
                        delta += 1.0f0
                        membership[p] = membership_OCL[p]
                    end
                    for j in 1:nfeatures
                        new_centers[j, cid] += features[j, p]
                    end
                end

                @inbounds for c in 1:nclusters
                    for j in 1:nfeatures
                        if new_centers_len[c] > 0
                            clusters[j, c] = new_centers[j, c] / Float32(new_centers_len[c])
                        end
                        new_centers[j, c] = 0.0f0
                    end
                    new_centers_len[c] = 0
                end
                cond = delta > threshold && loop < 500
                loop += 1
                cond || break
            end

            if isRMSE
                # the original stores the float RMSE in an `int rmse` (truncation)
                rmse = unsafe_trunc(Int32, rms_err(features, nfeatures, npoints, clusters, nclusters))
                if rmse < state.min_rmse_ref
                    state.min_rmse_ref = Float32(rmse)
                    state.min_rmse = state.min_rmse_ref
                    state.best_nclusters = nclusters
                    index = lp
                end
            end
        end
        state.cluster_centres = clusters
        finalize(d_clusters)
    end
    finalize(d_feature); finalize(d_feature_swap); finalize(d_membership)
    return index
end

mutable struct State
    min_rmse_ref::Float32
    min_rmse::Float32
    best_nclusters::Int
    cluster_centres::Matrix{Float32}
end
State() = State(floatmax(Float32), 0.0f0, 0, zeros(Float32, 0, 0))

function usage()
    print(stderr, """

Usage: main.jl [switches] -i filename

    -i filename      :file containing data to be clustered
    -m max_nclusters :maximum number of clusters allowed    [default=5]
    -n min_nclusters :minimum number of clusters allowed    [default=5]
    -t threshold     :threshold value                       [default=0.001]
    -l nloops        :iteration for each number of clusters [default=1]
    -b               :input file is in binary format
    -r               :calculate RMSE                        [default=off]
    -o               :output cluster center coordinates     [default=off]
""")
    exit(255)
end

atof(s) = ccall((:atof, "libc.so.6"), Cdouble, (Cstring,), s)

function read_input(filename, isBinaryFile)
    isfile(filename) || (println(stderr, "Error: no such file ($filename)"); exit(1))
    if isBinaryFile
        open(filename) do io
            npoints = Int(read(io, Int32)); nfeatures = Int(read(io, Int32))
            buf = Vector{Float32}(undef, npoints * nfeatures)
            read!(io, buf)
            return npoints, nfeatures, reshape(buf, nfeatures, npoints)
        end
    else
        lines = filter(l -> !isempty(split(l, [' ', '\t', '\n'])), readlines(filename))
        npoints = length(lines)
        nfeatures = npoints == 0 ? 0 : length(split(lines[1], [' ', ',', '\t'], keepempty = false)) - 1
        buf = Vector{Float32}(undef, npoints * nfeatures)
        i = 1
        for l in lines  # the first attribute (the id) is ignored
            toks = split(l, [' ', ',', '\t'], keepempty = false)
            for j in 1:nfeatures
                buf[i] = Float32(atof(toks[j + 1]))  # one line holds "tcp http SF": atof gives 0
                i += 1
            end
        end
        return npoints, nfeatures, reshape(buf, nfeatures, npoints)
    end
end

function setup(args)
    filename = nothing
    isBinaryFile = false
    threshold = 0.001f0
    max_nclusters = 5
    min_nclusters = 5
    nloops = 1
    isRMSE = false
    isOutput = false

    k = 1
    while k <= length(args)  # getopt "i:t:m:n:l:bro"
        a = args[k]
        (startswith(a, "-") && length(a) >= 2) || break
        for (ci, c) in enumerate(a[2:end])
            if c in "itmnl"
                v = ci + 1 < length(a) ? a[ci + 2:end] : (k += 1; k <= length(args) ? args[k] : usage())
                c == 'i' && (filename = v)
                c == 't' && (threshold = Float32(parse(Float64, v)))
                c == 'm' && (max_nclusters = parse(Int, v))
                c == 'n' && (min_nclusters = parse(Int, v))
                c == 'l' && (nloops = parse(Int, v))
                break
            elseif c == 'b'; isBinaryFile = true
            elseif c == 'r'; isRMSE = true
            elseif c == 'o'; isOutput = true
            else usage()
            end
        end
        k += 1
    end
    filename === nothing && usage()

    npoints, nfeatures, features = read_input(filename, isBinaryFile)
    @printf("\nI/O completed\n")
    @printf("\nNumber of objects: %d\n", npoints)
    @printf("Number of features: %d\n", nfeatures)

    if npoints < min_nclusters
        @printf("Error: min_nclusters(%d) > npoints(%d) -- cannot proceed\n", min_nclusters, npoints)
        exit(0)
    end

    # JIT warm-up on a few points (not in the original, whose timing has no JIT)
    nw = min(npoints, 64)
    cluster(nw, nfeatures, features[:, 1:nw], 1, min(2, nw), threshold, isRMSE, 1, State())

    state = State()
    start = time_ns()
    index = cluster(npoints, nfeatures, features, min_nclusters, max_nclusters, threshold, isRMSE, nloops, state)
    elapsed = (time_ns() - start) ÷ 1_000_000
    println("Kmeans core timing: ", elapsed, " ms")

    if min_nclusters == max_nclusters && isOutput
        @printf("\n================= Centroid Coordinates =================\n")
        for i in 0:(max_nclusters - 1)
            @printf("%d:", i)
            for j in 1:nfeatures
                @printf(" %.2f", state.cluster_centres[j, i + 1])
            end
            @printf("\n\n")
        end
    end

    @printf("Number of Iteration: %d\n", nloops)
    if min_nclusters != max_nclusters
        @printf("Best number of clusters is %d\n", state.best_nclusters)
    elseif isRMSE
        if nloops != 1
            @printf("Number of trials to approach the best RMSE of %.3f is %d\n", state.min_rmse, index + 1)
        else
            @printf("Root Mean Squared Error: %.3f\n", state.min_rmse)
        end
    end
end

@printf("WG size of kernel_swap = %d, WG size of kernel_kmeans = %d \n", BLOCK_SIZE, BLOCK_SIZE2)
setup(ARGS)
