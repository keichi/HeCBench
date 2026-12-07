# accuracy: top-K accuracy of a row-major score matrix against labels.
# Ported from accuracy-omp; output and the second kernel follow accuracy-cuda.
# Usage: julia --project=../jacc-common main.jl NROWS NDIMS TOP_K REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels reduce each row with a cub::BlockReduce. Here each row is
# split over NUM_THREADS work items (consecutive items read consecutive
# columns, as threads of a block do); each adds its partial count to a
# per-row counter atomically, and a second launch compares the row counts
# with top_k (and resets them). Integer counts, so the order does not matter.
# 64 items per row (fewer atomics) was 1.07x CUDA; 256 (the CUDA block) 1.26x.
const NUM_THREADS = Int32(64)

@inline function partial_kernel(i, rowcnt, N::Int32, D::Int32, data, label)
    row, t = divrem((i - 1) % Int32, NUM_THREADS)
    @inbounds lab = label[row + Int32(1)]
    @inbounds label_pred = data[row * D + lab + Int32(1)]
    ngt = Int32(0)
    col = t
    while col < D
        @inbounds pred = data[row * D + col + Int32(1)]
        if pred > label_pred || (pred == label_pred && col <= lab)
            ngt += Int32(1)
        end
        col += NUM_THREADS
    end
    JACC.@atomic :monotonic rowcnt[row + Int32(1)] += ngt
    return nothing
end

# accuracy_kernel2: same count, column loop unrolled by 4 as in the CUDA code
@inline function partial_kernel2(i, rowcnt, N::Int32, D::Int32, data, label)
    row, t = divrem((i - 1) % Int32, NUM_THREADS)
    @inbounds lab = label[row + Int32(1)]
    @inbounds label_pred = data[row * D + lab + Int32(1)]
    base = row * D + Int32(1)
    B = NUM_THREADS
    ngt = Int32(0)
    col = t
    while col + Int32(3) * B < D
        @inbounds p0 = data[base + col]
        @inbounds p1 = data[base + col + B]
        @inbounds p2 = data[base + col + Int32(2) * B]
        @inbounds p3 = data[base + col + Int32(3) * B]
        ngt += Int32(p0 > label_pred || (p0 == label_pred && col <= lab))
        ngt += Int32(p1 > label_pred || (p1 == label_pred && col + B <= lab))
        ngt += Int32(p2 > label_pred || (p2 == label_pred && col + Int32(2) * B <= lab))
        ngt += Int32(p3 > label_pred || (p3 == label_pred && col + Int32(3) * B <= lab))
        col += Int32(4) * B
    end
    while col < D
        @inbounds pred = data[base + col]
        ngt += Int32(pred > label_pred || (pred == label_pred && col <= lab))
        col += B
    end
    JACC.@atomic :monotonic rowcnt[row + Int32(1)] += ngt
    return nothing
end

@inline function count_kernel(row, rowcnt, count, top_k::Int32)
    @inbounds ngt = rowcnt[row]
    @inbounds rowcnt[row] = Int32(0)
    if ngt <= top_k
        JACC.@atomic :monotonic count[1] += Int32(1)
    end
    return nothing
end

function accuracy!(kernel, count, rowcnt, N::Int32, D::Int32, top_k::Int32, data, label)
    fill!(count, Int32(0))  # cudaMemset
    JACC.parallel_for(range = Int(N) * Int(NUM_THREADS), f = kernel,
                      args = (rowcnt, N, D, data, label), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(N), f = count_kernel, args = (rowcnt, count, top_k),
                      sync = false, shmem_size = 0)
end

function reference(N, D, top_k, Xdata, labelData)
    count = 0
    for row in 0:(N - 1)
        label = labelData[row + 1]
        label_pred = Xdata[row * D + label + 1]
        ngt = 0
        for col in 0:(D - 1)
            pred = Xdata[row * D + col + 1]
            if pred > label_pred || (pred == label_pred && col <= label)
                ngt += 1
            end
        end
        if ngt <= top_k
            count += 1
        end
    end
    return count
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <number of rows> <number of columns> <top K> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nrows, ndims, top_k, repeat = parse.(Int32, args)
    data_size = Int(nrows) * Int(ndims)

    g = CRand(123)
    label = Int32[crand(g) % ndims for _ in 1:nrows]

    e = MinStdRand0(123)
    data = Float32[uniform_float(e, 0.0f0, 1.0f0) for _ in 1:data_size]

    count_ref = reference(nrows, ndims, top_k, data, label)

    d_label = JACC.array(label)
    d_data = JACC.array(data)
    d_count = JACC.zeros(Int32, 1)
    d_rowcnt = JACC.zeros(Int32, nrows)

    # JIT warm-up (results are reset by each call)
    accuracy!(partial_kernel, d_count, d_rowcnt, nrows, ndims, top_k, d_data, d_label)
    accuracy!(partial_kernel2, d_count, d_rowcnt, nrows, ndims, top_k, d_data, d_label)

    # The grid size only shapes the CUDA launch; the port runs the same work for each.
    ngrid = nrows ÷ Int32(4)
    while ngrid <= nrows
        @printf("Grid size is %d\n", ngrid)
        for (kernel, name) in ((partial_kernel, "kernel"), (partial_kernel2, "kernel2"))
            t = elapsed_ns() do
                for _ in 1:repeat
                    accuracy!(kernel, d_count, d_rowcnt, nrows, ndims, top_k, d_data, d_label)
                end
            end
            @printf("Average execution time of accuracy %s: %f (us)\n", name, (t * 1.0f-3) / repeat)
            count = Array(d_count)[1]
            println(count == count_ref ? "PASS" : "FAIL")
        end
        ngrid += nrows ÷ Int32(4)
    end
end

main(ARGS)
