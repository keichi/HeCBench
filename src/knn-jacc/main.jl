# knn: k nearest neighbours by brute force (distance matrix + insertion sort).
# Ported from knn-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_DIM = 16

# The CUDA kernel computes a 16x16 tile of the distance matrix per block,
# staging 16x16 sub-matrices of A and B in shared memory. Here each work item
# reads its two columns straight from global memory (cached; no block
# cooperation), and each run of 256 consecutive work items covers one 16x16
# tile (tx = query, ty = reference point), as a CUDA block does.
@inline function cuComputeDistanceGlobal(t, A, wA::Int32, B, wB::Int32, dim::Int32, AB)
    blk, r = divrem((t - 1) % Int32, Int32(BLOCK_DIM * BLOCK_DIM))
    nbx = (wB + Int32(BLOCK_DIM - 1)) ÷ Int32(BLOCK_DIM)
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(r, Int32(BLOCK_DIM))
    ia = by * Int32(BLOCK_DIM) + ty  # reference point
    ib = bx * Int32(BLOCK_DIM) + tx  # query point
    (ia < wA && ib < wB) || return nothing
    ssd = 0.0f0
    for d in Int32(0):(dim - Int32(1))
        @inbounds tmp = A[d * wA + ia + Int32(1)] - B[d * wB + ib + Int32(1)]
        ssd = muladd(tmp, tmp, ssd)
    end
    @inbounds AB[ia * wB + ib + Int32(1)] = ssd
    return nothing
end

# Gathers k-th smallest distances for each column of the distance matrix in the top.
@inline function cuInsertionSort(x, dist, ind, width::Int32, height::Int32, k::Int32)
    o = (x - 1) % Int32 + Int32(1)  # p_dist = dist + xIndex
    @inbounds begin
        max_dist = dist[o]
        ind[o] = Int32(0)
        # Part 1 : sort kth firt elementZ
        for l in Int32(1):(k - Int32(1))
            curr_row = l * width
            curr_dist = dist[o + curr_row]
            if curr_dist < max_dist
                i = l - Int32(1)
                for a in Int32(0):(l - Int32(2))
                    if dist[o + a * width] > curr_dist
                        i = a
                        break
                    end
                end
                j = l
                while j > i
                    dist[o + j * width] = dist[o + (j - Int32(1)) * width]
                    ind[o + j * width] = ind[o + (j - Int32(1)) * width]
                    j -= Int32(1)
                end
                dist[o + i * width] = curr_dist
                ind[o + i * width] = l
            else
                ind[o + l * width] = l
            end
            max_dist = dist[o + curr_row]
        end
        # Part 2 : insert element in the k-th first lines
        max_row = (k - Int32(1)) * width
        for l in k:(height - Int32(1))
            curr_dist = dist[o + l * width]
            if curr_dist < max_dist
                i = k - Int32(1)
                for a in Int32(0):(k - Int32(2))
                    if dist[o + a * width] > curr_dist
                        i = a
                        break
                    end
                end
                j = k - Int32(1)
                while j > i
                    dist[o + j * width] = dist[o + (j - Int32(1)) * width]
                    ind[o + j * width] = ind[o + (j - Int32(1)) * width]
                    j -= Int32(1)
                end
                dist[o + i * width] = curr_dist
                ind[o + i * width] = l
                max_dist = dist[o + max_row]
            end
        end
    end
    return nothing
end

# Square root of the first k rows of the distance matrix.
@inline function cuParallelSqrt(i, dist)
    @inbounds dist[i] = sqrt(dist[i])
    return nothing
end

function knn_parallel(ref_host, ref_width, query_host, query_width, height, k, dist_host, ind_host)
    ref_dev = JACC.array(ref_host)
    query_dev = JACC.array(query_host)
    # uninitialised like cudaMalloc (the kernels write every element read back)
    dist_dev = similar(ref_dev, Float32, query_width * ref_width)
    ind_dev = similar(ref_dev, Int32, query_width * k)

    # Kernel 1: Compute all the distances
    n1 = cld(query_width, 16) * cld(ref_width, 16) * 256
    JACC.parallel_for(range = n1, f = cuComputeDistanceGlobal,
                      args = (ref_dev, Int32(ref_width), query_dev, Int32(query_width), Int32(height), dist_dev),
                      sync = false, threads = 256, shmem_size = 0)
    # Kernel 2: Sort each column
    JACC.parallel_for(range = query_width, f = cuInsertionSort,
                      args = (dist_dev, ind_dev, Int32(query_width), Int32(ref_width), Int32(k)),
                      sync = false, threads = 256, shmem_size = 0)
    # Kernel 3: Compute square root of k first elements
    JACC.parallel_for(range = query_width * k, f = cuParallelSqrt, args = (dist_dev,),
                      sync = false, threads = 256, shmem_size = 0)
    JACC.synchronize()
    copyto!(dist_host, 1, dist_dev, 1, query_width * k)
    copyto!(ind_host, 1, ind_dev, 1, query_width * k)

    finalize(ref_dev); finalize(ind_dev); finalize(query_dev); finalize(dist_dev)
end

function compute_distance(ref, ref_nb, query, query_nb, dim, ref_index, query_index)
    sum = 0.0f0
    for d in 0:(dim - 1)
        diff = ref[d * ref_nb + ref_index + 1] - query[d * query_nb + query_index + 1]
        sum += diff * diff
    end
    return sqrt(sum)
end

function modified_insertion_sort(dist, index, length, k)
    index[1] = 0
    for i in 1:(length - 1)
        curr_dist = dist[i + 1]
        curr_index = i
        if i >= k && curr_dist >= dist[k]
            continue
        end
        j = i < k - 1 ? i : k - 1
        while j > 0 && dist[j] > curr_dist
            dist[j + 1] = dist[j]
            index[j + 1] = index[j]
            j -= 1
        end
        dist[j + 1] = curr_dist
        index[j + 1] = curr_index
    end
end

# Query points are independent: threaded over them (the original is serial).
function knn_c(ref, ref_nb, query, query_nb, dim, k, knn_dist, knn_index)
    Threads.@threads for i in 0:(query_nb - 1)
        dist = Vector{Float32}(undef, ref_nb)
        index = Vector{Int32}(undef, ref_nb)
        for j in 0:(ref_nb - 1)
            dist[j + 1] = compute_distance(ref, ref_nb, query, query_nb, dim, j, i)
            index[j + 1] = j
        end
        modified_insertion_sort(dist, index, ref_nb, k)
        for j in 0:(k - 1)
            knn_dist[j * query_nb + i + 1] = dist[j + 1]
            knn_index[j * query_nb + i + 1] = index[j + 1]
        end
    end
    return true
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    iterations = parse(Int, args[1])

    ref_nb = 4096    # Reference point number, max=65535
    query_nb = 4096  # Query point number,     max=65535
    dim = 68         # Dimension of points
    k = 20           # Nearest neighbors to consider
    c_iterations = 1
    precision = 0.001f0  # distance error max

    g = CRand(2)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    ref = Float32[Float32(crand(g)) / rmax for _ in 1:(ref_nb * dim)]
    query = Float32[Float32(crand(g)) / rmax for _ in 1:(query_nb * dim)]
    dist = zeros(Float32, query_nb * k)
    ind = zeros(Int32, query_nb * k)

    @printf("Number of reference points      : %6d\n", ref_nb)
    @printf("Number of query points          : %6d\n", query_nb)
    @printf("Dimension of points             : %4d\n", dim)
    @printf("Number of neighbors to consider : %4d\n", k)
    @printf("Processing kNN search           :\n")

    knn_dist = zeros(Float32, query_nb * k)
    knn_index = zeros(Int32, query_nb * k)
    @printf("Ground truth computation in progress...\n\n")
    knn_c(ref, ref_nb, query, query_nb, dim, k, knn_dist, knn_index)

    @printf("On CPU: \n")
    t = time_ns()
    for _ in 1:c_iterations
        knn_c(ref, ref_nb, query, query_nb, dim, k, dist, ind)
    end
    time = time_ns() - t
    @printf(" done in %f s for %d iterations (%f s per iteration)\n", time * 1e-9,
            c_iterations, time * 1e-9 / c_iterations)

    # JIT warm-up (untimed): one call at a small size compiles the same kernels
    knn_parallel(ref[1:(64 * dim)], 64, query[1:(64 * dim)], 64, dim, k, dist, ind)

    @printf("on GPU: \n")
    time = elapsed_ns() do
        for _ in 1:iterations
            knn_parallel(ref, ref_nb, query, query_nb, dim, k, dist, ind)
        end
    end
    @printf(" done in %f s for %d iterations (%f s per iteration)\n", time * 1e-9,
            iterations, time * 1e-9 / iterations)

    nb_correct_precisions = 0
    nb_correct_indexes = 0
    for i in 1:(query_nb * k)
        abs(dist[i] - knn_dist[i]) <= precision && (nb_correct_precisions += 1)
        ind[i] == knn_index[i] && (nb_correct_indexes += 1)
    end
    precision_accuracy = nb_correct_precisions / (Float32(query_nb) * k)
    index_accuracy = nb_correct_indexes / (Float32(query_nb) * k)
    @printf("Precision accuracy %f\nIndex accuracy %f\n", precision_accuracy, index_accuracy)
    @printf("%s\n", precision_accuracy == 1.0f0 ? "PASS" : "FAIL")
end

main(ARGS)
