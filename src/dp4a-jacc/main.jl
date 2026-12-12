# dp4a: INT8 dot product of two arrays of packed bytes (int32 and uint32),
# with scalar byte arithmetic (dot_product) and the __dp4a intrinsic
# (dot_product2). Ported from dp4a-cuda.
# Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const LOCAL = 1024  # CUDA block size
const LANES = 32    # work items per CUDA block (each covers 32 CUDA threads)
const M = 1         # multiplier of dp4a operations per thread in the kernels

shr_round_up(group, gsize) = gsize == 0 ? group : (r = gsize % group; r == 0 ? gsize : gsize + group - r)

# the 4 bytes of a word, sign-extended for int (int8_t*) or zero-extended for unsigned (uint8_t*)
@inline byte(x::Int32, k) = (x << (24 - 8k)) >> 24
@inline byte(x::UInt32, k) = (x >> 8k) & 0xff
@inline bytedot(a::T, b::T) where {T} =
    byte(a, 0) * byte(b, 0) + byte(a, 1) * byte(b, 1) + byte(a, 2) * byte(b, 2) + byte(a, 3) * byte(b, 3)

# __dp4a(a, b, c): JACC has no dp4a, so it is the same byte arithmetic (exact)
@inline dp4a(a::T, b::T, c::T) where {T} = c + bytedot(a, b)

# cub::BlockReduce over 1024 threads becomes LANES partials per block plus a
# fold launch. Lane l of block blk sums the CUDA threads blk*1024 + l + LANES*j
# (each with its grid-stride loop); integer sums wrap, so the order is free.
@inline function dot_kernel(i, use_dp4a::Bool, a, b, p, n::Int, grid::Int)
    blk, lane = divrem(i - 1, LANES)
    T = eltype(a)
    sum = zero(T)
    for j in 0:(LOCAL ÷ LANES - 1)
        idx = blk * LOCAL + lane + LANES * j
        while idx < n
            off = idx * 4
            for k in 1:4
                @inbounds x = a[off + k]
                @inbounds y = b[off + k]
                for _ in 1:M
                    sum = use_dp4a ? dp4a(x, y, sum) : sum + bytedot(x, y)
                end
            end
            idx += grid * LOCAL
        end
    end
    @inbounds p[i] = sum
    return nothing
end

@inline function fold_kernel(blk, p, d)
    sum = zero(eltype(d))
    for l in 1:LANES
        @inbounds sum += p[(blk - 1) * LANES + l]
    end
    @inbounds d[blk] = sum
    return nothing
end

function dot_product(use_dp4a, a, b, p, d, n, grid)
    JACC.parallel_for(range = grid * LANES, f = dot_kernel, args = (use_dp4a, a, b, p, n, grid),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = grid, f = fold_kernel, args = (p, d), sync = false, shmem_size = 0)
end

function dot(::Type{T}, num_elements::Int, iterations::Int) where {T}
    global_size = shr_round_up(LOCAL, num_elements)
    @printf("Global Work Size \t\t= %d\nLocal Work Size \t\t= %d\n", global_size, LOCAL)
    src_size = global_size
    grid = shr_round_up(1, global_size ÷ (LOCAL * 4))

    srcA = zeros(T, src_size)
    engine = MT19937(19937)
    dst_ref = zero(T)
    for i in 1:num_elements
        s0 = uniform_int(engine, 0, 255) % T
        s1 = uniform_int(engine, 0, 255) % T
        s2 = uniform_int(engine, 0, 255) % T
        s3 = uniform_int(engine, 0, 255) % T
        srcA[i] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)
        if T == Int32
            s0 >= 128 && (s0 -= T(256)); s1 >= 128 && (s1 -= T(256))
            s2 >= 128 && (s2 -= T(256)); s3 >= 128 && (s3 -= T(256))
        end
        dst_ref += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3
    end

    d_srcA = JACC.array(srcA)
    d_srcB = JACC.array(srcA)  # srcB == srcA
    d_p = JACC.array(T, grid * LANES)
    d_dst = JACC.array(T, grid)
    n = src_size ÷ 4

    # warmup
    for _ in 1:100
        dot_product(false, d_srcA, d_srcB, d_p, d_dst, n, grid)
        dot_product(true, d_srcA, d_srcB, d_p, d_dst, n, grid)
    end

    for use_dp4a in (false, true)
        t = elapsed_ns() do
            for _ in 1:iterations
                dot_product(use_dp4a, d_srcA, d_srcB, d_p, d_dst, n, grid)
            end
        end
        @printf("Average kernel execution time %f (ms)\n", (t * 1.0f-6) / iterations)
        dst = Array(d_dst)
        dst_dev = zero(T)
        for x in dst
            dst_dev += x
        end
        @printf("%s\n\n", dst_dev == T(M) * dst_ref ? "PASS" : "FAIL")
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_elements = parse(Int, args[1])
    iterations = parse(Int, args[2])

    println(stderr, "dp4a: JACC has no __dp4a; dot_product2 runs the same scalar byte arithmetic")
    @printf("------------- Data type is int32 ---------------\n")
    dot(Int32, num_elements, iterations)
    @printf("------------- Data type is uint32 ---------------\n")
    dot(UInt32, num_elements, iterations)
end

main(ARGS)
