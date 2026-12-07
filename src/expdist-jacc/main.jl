# expdist: Bhattacharya cost function of two 2D point sets.
# Ported from expdist-cuda. Usage: julia --project=../jacc-common main.jl <size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const block_size_x = 32
const block_size_y = 8
const tile_size_x = 4
const tile_size_y = 4
const reduce_block_size = 256

# The CUDA distance kernel stages each block's points in shared memory and
# sums the block's cross terms with a shared atomicAdd, written out by
# thread 0. JACC has no block-shared memory: each work item (one CUDA
# thread, numbered block by block) reads its points from global memory and
# adds its partial sum atomically to its block's cross_term entry. Work
# item 1 also zeroes the output for the reduction that follows; the
# reduction zeroes the cross terms it consumed for the next repeat.
@inline function distance(k, A, B, m::Int32, n::Int32, scale_A, scale_B, cross_term,
                          output, gx::Int32)
    blk, l = divrem((k - 1) % Int32, Int32(block_size_x * block_size_y))
    ty, tx = divrem(l, Int32(block_size_x))
    by, bx = divrem(blk, gx)
    i = tx + bx * Int32(block_size_x * tile_size_x)
    j = ty + by * Int32(block_size_y * tile_size_y)
    T = eltype(A)
    k == 1 && (@inbounds output[1] = zero(T))
    s_cross_term = zero(T)
    Base.Cartesian.@nexprs 4 ti -> begin
        Base.Cartesian.@nexprs 4 tj -> begin
            ii = i + Int32((ti - 1) * block_size_x)
            jj = j + Int32((tj - 1) * block_size_y)
            if ii < m && jj < n
                dist_ij = zero(T)
                Base.Cartesian.@nexprs 2 d -> begin
                    @inbounds diff = A[ii + Int32(d - 1) * m + Int32(1)] - B[jj + Int32(d - 1) * n + Int32(1)]
                    dist_ij += diff * diff
                end
                @inbounds s_cross_term += exp(-dist_ij / (scale_A[ii + Int32(1)] + scale_B[jj + Int32(1)]))
            end
        end
    end
    JACC.@atomic :monotonic cross_term[blk + Int32(1)] += s_cross_term
    return nothing
end

# One CUDA block of reduce_block_size threads: each item sums a strided slice.
@inline function reduce_cross_term(tx, output, cross_term, nblocks::Int32)
    T = eltype(output)
    s = zero(T)
    i = (tx - 1) % Int32
    @inbounds while i < nblocks
        s += cross_term[i + Int32(1)]
        cross_term[i + Int32(1)] = zero(T)
        i += Int32(reduce_block_size)
    end
    JACC.@atomic :monotonic output[1] += s
    return nothing
end

function cost(A, B, scale_A::Vector{FP}, scale_B, m, n) where {FP}
    sum = 0.0
    for i in 0:(m - 1)
        for j in 0:(n - 1)
            dist = zero(FP)
            for d in 0:1
                dist += (A[i + d * m + 1] - B[j + d * n + 1]) * (A[i + d * m + 1] - B[j + d * n + 1])
            end
            sum += exp(-dist / (scale_A[i + 1] + scale_B[j + 1]))
        end
    end
    return FP(sum)
end

function test(::Type{FP}, size, repeat) where {FP}
    gx = size ÷ (block_size_x * tile_size_x)
    gy = size ÷ (block_size_y * tile_size_y)
    nblocks = gx * gy  # ceilf of an integer quotient in the original

    A = ones(FP, size * 2)
    B = zeros(FP, size * 2)
    scaleA = ones(FP, size)
    scaleB = ones(FP, size)

    d_A = JACC.array(A)
    d_B = JACC.array(B)
    d_scaleA = JACC.array(scaleA)
    d_scaleB = JACC.array(scaleB)
    d_cost = JACC.zeros(FP, nblocks)
    d_output = JACC.zeros(FP, 1)

    run = () -> begin
        JACC.parallel_for(range = nblocks * block_size_x * block_size_y, f = distance,
                          args = (d_A, d_B, Int32(size), Int32(size), d_scaleA, d_scaleB,
                                  d_cost, d_output, Int32(gx)),
                          sync = false, threads = block_size_x * block_size_y, shmem_size = 0)
        JACC.parallel_for(range = reduce_block_size, f = reduce_cross_term,
                          args = (d_output, d_cost, Int32(nblocks)),
                          sync = false, threads = reduce_block_size, shmem_size = 0)
    end
    run()  # JIT warm-up (each repeat recomputes the output from scratch)

    t = elapsed_ns() do
        for _ in 1:repeat
            run()
        end
    end
    @printf("Average kernel execution time %f (s)\n", (t * 1.0f-9) / repeat)

    output = Array(d_output)[1]
    @printf("    device result: %lf\n", Float64(output))

    output = cost(A, B, scaleA, scaleB, size, size)
    @printf("      host result: %lf\n", Float64(output))

    @printf("analytical result: %lf\n\n", size * size * exp(-1.0))
end

function main(args)
    if length(args) != 2
        @printf("Usage ./%s <size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    size = parse(Int, args[1])
    repeat = parse(Int, args[2])

    println("Test single precision")
    test(Float32, size, repeat)

    println("Test double precision")
    test(Float64, size, repeat)
end

main(ARGS)
