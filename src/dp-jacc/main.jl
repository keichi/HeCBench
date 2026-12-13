# dp: dot product of two vectors (FP32 and FP64), checked exactly against a
# host sum. Ported from dp-omp; the work sizes, the cuBLAS and
# std::transform_reduce variants and the output text follow dp-cuda.
# Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const LOCAL = 1024   # CUDA block size
const ITEMS = 128    # work items per block; each runs 8 of its threads

shr_round_up(group, gsize) = gsize == 0 ? group : cld(gsize, group) * group

# dot_product: thread t of the grid sums the quads t, t + stride, ... (four
# products each), then a block reduce (cub::BlockReduce) and one atomicAdd
# per block. Without block cooperation: work item (b, l) runs the threads
# l + 128 j (j < 8) of block b and stores its partial sum; one item per block
# then adds the 128 partials and adds atomically. The values are small
# integers, so every order gives the exact sum the check demands.
@inline function partial_kernel(i, part, a4, n::Int, grid::Int)
    blk, l = divrem(i - 1, ITEMS)
    stride = grid * LOCAL
    s = zero(eltype(part))
    Base.Cartesian.@nexprs 8 j -> begin
        idx = blk * LOCAL + l + ITEMS * (j - 1)
        while idx < n
            @inbounds p = a4[1][idx + 1]
            @inbounds q = a4[2][idx + 1]
            Base.Cartesian.@nexprs 4 k -> (s += p[k].value * q[k].value)
            idx += stride
        end
    end
    @inbounds part[i] = s
    return nothing
end

@inline function block_kernel(b, d, part)
    base = (b - 1) * ITEMS
    s = zero(eltype(part))
    for l in 1:ITEMS
        @inbounds s += part[base + l]
    end
    JACC.@atomic :monotonic d[1] += s
    return nothing
end

function dot_product!(d, part, a4, n, grid)
    fill!(d, 0)  # cudaMemset(d_dst, 0, sizeof(T))
    JACC.parallel_for(range = grid * ITEMS, f = partial_kernel, args = (part, a4, n, grid),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = grid, f = block_kernel, args = (d, part), sync = false, shmem_size = 0)
end

# cublasDotEx stand-in: the same reduction over the plain elements, one
# element per CUDA-thread slot
@inline function partial1_kernel(i, part, a, b, n::Int, grid::Int)
    blk, l = divrem(i - 1, ITEMS)
    stride = grid * LOCAL
    s = zero(eltype(part))
    Base.Cartesian.@nexprs 8 j -> begin
        idx = blk * LOCAL + l + ITEMS * (j - 1)
        while idx < n
            @inbounds s += a[idx + 1] * b[idx + 1]
            idx += stride
        end
    end
    @inbounds part[i] = s
    return nothing
end

function dot_blas!(d, part, a, b, n, grid)
    JACC.parallel_for(range = grid * ITEMS, f = partial1_kernel, args = (part, a, b, n, grid),
                      sync = false, shmem_size = 0)
    fill!(d, 0)
    JACC.parallel_for(range = grid, f = block_kernel, args = (d, part), sync = false, shmem_size = 0)
end

@inline prod_kernel(i, a, b) = @inbounds a[i] * b[i]

function dot(::Type{T}, iNumElements::Int, iNumIterations::Int) where {T}
    szLocalWorkSize = LOCAL
    # rounded up to the nearest multiple of the LocalWorkSize
    szGlobalWorkSize = shr_round_up(szLocalWorkSize, iNumElements)
    @printf("Global Work Size \t\t= %d\nLocal Work Size \t\t= %d\n", szGlobalWorkSize, szLocalWorkSize)

    src_size = szGlobalWorkSize
    grid_size = shr_round_up(1, szGlobalWorkSize ÷ (szLocalWorkSize * 4))

    srcA = zeros(T, src_size)
    srcB = zeros(T, src_size)
    dst_ref = zero(T)
    engine = MT19937(19937)
    for i in 1:iNumElements
        srcA[i] = uniform_int(engine, -32, 32)
        srcB[i] = uniform_int(engine, -32, 32)
        dst_ref += srcA[i] * srcB[i]
    end

    d_srcA = JACC.array(srcA)
    d_srcB = JACC.array(srcB)
    d_dst = JACC.zeros(T, 1)
    part = JACC.zeros(T, grid_size * ITEMS)
    V4 = NTuple{4, VecElement{T}}
    a4 = (reinterpret(V4, d_srcA), reinterpret(V4, d_srcB))  # src_size is a multiple of 4
    nq = src_size ÷ 4

    for _ in 1:100  # warmup
        dot_product!(d_dst, part, a4, nq, grid_size)
    end
    t = elapsed_ns() do
        for _ in 1:iNumIterations
            dot_product!(d_dst, part, a4, nq, grid_size)
        end
    end
    @printf("Average kernel execution time %f (ms)\n", Float32(t * 1.0f-6) / iNumIterations)
    dst = Array(d_dst)[1]
    @printf("%s\n\n", dst == dst_ref ? "PASS" : "FAIL")

    for _ in 1:100  # warmup
        dot_blas!(d_dst, part, d_srcA, d_srcB, iNumElements, grid_size)
    end
    t = elapsed_ns() do
        for _ in 1:iNumIterations
            dot_blas!(d_dst, part, d_srcA, d_srcB, iNumElements, grid_size)
        end
    end
    @printf("Average cublasDotEx execution time %f (ms)\n", Float32(t * 1.0f-6) / iNumIterations)
    dst = Array(d_dst)[1]
    @printf("%s\n\n", dst == dst_ref ? "PASS" : "FAIL")

    # std::transform_reduce(par_unseq) returns the sum to the host
    vA = view(d_srcA, 1:iNumElements)
    vB = view(d_srcB, 1:iNumElements)
    for _ in 1:100  # warmup
        dst = JACC.parallel_reduce(iNumElements, prod_kernel, vA, vB; init = zero(T))
    end
    t0 = time_ns()
    for _ in 1:iNumIterations
        dst = JACC.parallel_reduce(iNumElements, prod_kernel, vA, vB; init = zero(T))
    end
    t = time_ns() - t0
    @printf("Average std::transform_reduce execution time %f (ms)\n", Float32(t * 1.0f-6) / iNumIterations)
    @printf("%s\n\n", dst == dst_ref ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    iNumElements = parse(Int, args[1])
    iNumIterations = parse(Int, args[2])

    println("------------- Data type is Float32 ---------------")
    dot(Float32, iNumElements, iNumIterations)
    println("------------- Data type is Float64 ---------------")
    dot(Float64, iNumElements, iNumIterations)
end

main(ARGS)
