# f16sp: dot product of two half2 vectors with FP16 and FP32 accumulation, for
# several grid sizes. Ported from f16sp-omp; the kernels, constants (input
# value from the half2 count) and output text follow f16sp-cuda, which
# compares against cublasDotEx (here LinearAlgebra.dot: cublasDotEx with the
# same FP16 in/out and FP32 compute types on CUDA) and cub::DeviceReduce (here
# mapreduce: GPUArrays' generic reduction, not a vendor library) as well.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: dot
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_OF_BLOCKS = 1024 * 1024
const NUM_OF_THREADS = Int32(128)
const WARMUP = 1000
const H2 = NTuple{2, VecElement{Float16}}

# The original: each of the grid x 128 threads accumulates a grid-stride loop,
# then a 128-lane shared-memory tree (v[l] += v[l + i], i = 64 .. 1) and one
# atomicAdd per block. Without block cooperation: work item (b, l), l < 32,
# computes the threads l, l+32, l+64, l+96 of block b and folds them as the
# first two tree levels do; a second launch (one item per block) finishes the
# tree from the 32 partials, in the same order, and adds atomically.
# Modes: 1 FP16 hfma2 + FP16 tree (kernel1), 2 FP32 float2 + tree (kernel2),
# 3 FP32 per-thread x+y + tree (kernel3: cub::BlockReduce, its order not
# reproduced).

@inline f32(v) = Float32(v.value)

# Half2Mul: __hmul2, then low + high in FP32
@inline half2_mul(p, q) = Float32(p[1].value * q[1].value) + Float32(p[2].value * q[2].value)

# per-element update of one thread's accumulator (vx, vy) in mode M
@inline function update(::Val{M}, p, q, vx, vy) where {M}
    if M == 1
        return (Float32(fma(p[1].value, q[1].value, Float16(vx))),
                Float32(fma(p[2].value, q[2].value, Float16(vy))))
    else
        return (muladd(f32(p[1]), f32(q[1]), vx), muladd(f32(p[2]), f32(q[2]), vy))
    end
end

# grid-stride loops of the threads i0, i0+32, i0+64, i0+96, interleaved so
# their loads are in flight together (the FP16 accumulators of mode 1 are
# held in Float32, which represents them exactly)
@inline function lane_values(m::Val{M}, a, b, i0::Int, stride::Int, size::Int) where {M}
    Base.Cartesian.@nexprs 4 j -> (x_j = 0.0f0; y_j = 0.0f0)
    i = i0
    while i < size
        Base.Cartesian.@nexprs 4 j -> begin
            k_j = i + 32 * (j - 1)
            if k_j < size
                @inbounds p_j = a[k_j + 1]
                @inbounds q_j = b[k_j + 1]
                x_j, y_j = update(m, p_j, q_j, x_j, y_j)
            end
        end
        i += stride
    end
    vals = Base.Cartesian.@ntuple 4 j -> (x_j, y_j)
    return M == 3 ? map(v -> (v[1] + v[2], 0.0f0), vals) : vals
end

# tree addition in the precision of the mode (FP16 for mode 1)
@inline add(::Val{M}, u::Float32, v::Float32) where {M} = M == 1 ? Float32(Float16(u) + Float16(v)) : u + v
@inline add2(m, u, v) = (add(m, u[1], v[1]), add(m, u[2], v[2]))

@inline function partial_kernel(i, m, sx, sy, a, b, size::Int, grid::Int32)
    blk, l = divrem((i - 1) % Int32, Int32(32))
    stride = Int(grid) * Int(NUM_OF_THREADS)
    base = Int(blk) * Int(NUM_OF_THREADS) + Int(l)
    v0, v1, v2, v3 = lane_values(m, a, b, base, stride, size)
    v = add2(m, add2(m, v0, v2), add2(m, v1, v3))  # tree levels i = 64, 32
    @inbounds sx[i] = v[1]
    @inbounds sy[i] = v[2]
    return nothing
end

# rest of the 128-lane tree (strides 16 .. 1) over the block's 32 partials
@inline function block_kernel(blk, m, results, sx, sy)
    base = (blk - 1) % Int32 * Int32(8)
    Base.Cartesian.@nexprs 8 q -> begin
        @inbounds X_q = sx[base + Int32(q)]
        @inbounds Y_q = sy[base + Int32(q)]
    end
    Base.Cartesian.@nexprs 8 q -> Base.Cartesian.@nexprs 4 e -> v_{4q + e - 4} = (X_q[e].value, Y_q[e].value)
    Base.Cartesian.@nexprs 16 l -> v_l = add2(m, v_l, v_{l + 16})
    Base.Cartesian.@nexprs 8 l -> v_l = add2(m, v_l, v_{l + 8})
    Base.Cartesian.@nexprs 4 l -> v_l = add2(m, v_l, v_{l + 4})
    Base.Cartesian.@nexprs 2 l -> v_l = add2(m, v_l, v_{l + 2})
    r = add2(m, v_1, v_2)
    JACC.@atomic :monotonic results[1] += r[1] + r[2]
    return nothing
end

function scalar_product!(m, d_r, s, a, b, size::Int, grid::Int)
    fill!(d_r, 0.0f0)  # cudaMemset(d_r, 0, result_bytes)
    JACC.parallel_for(range = grid * 32, f = partial_kernel, args = (m, s.x, s.y, a, b, size, Int32(grid)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = grid, f = block_kernel, args = (m, d_r, reinterpret(NTuple{4,VecElement{Float32}}, s.x), reinterpret(NTuple{4,VecElement{Float32}}, s.y)), sync = false, shmem_size = 0)
end

function timed(f, repeat)
    for _ in 1:WARMUP
        f()
    end
    return elapsed_ns() do
        for _ in 1:repeat
            f()
        end
    end
end

error_rate(r) = abs(Float32(r) - 65504.0f0) / 65504.0f0

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    size = NUM_OF_BLOCKS * Int(NUM_OF_THREADS)  # half2 elements
    # The analytical result of dot product is 65504
    h = fill(Float16(sqrt(32752.0 / size)), 2 * size)
    d_a = JACC.array(h)
    d_b = JACC.array(h)
    a = reinterpret(H2, d_a)
    b = reinterpret(H2, d_b)
    d_r = JACC.zeros(Float32, 1)
    s = (x = JACC.zeros(Float32, NUM_OF_BLOCKS * 32), y = JACC.zeros(Float32, NUM_OF_BLOCKS * 32))

    @printf("\nNumber of elements in the vectors is %d\n", size * 2)

    # evaluate the impact of grid sizes on performance
    grid = NUM_OF_BLOCKS
    while grid >= NUM_OF_BLOCKS ÷ 16
        @printf("\nGPU grid size is %d\n", grid)
        for k in 1:3
            t = timed(() -> scalar_product!(Val(k), d_r, s, a, b, size, grid), repeat)
            @printf("Average kernel%d execution time %f (us)\n", k, Float32(t * 1.0f-3) / repeat)
            @printf("Error rate: %e\n", error_rate(Array(d_r)[1]))
        end
        grid ÷= 2
    end

    println()
    # library-based dot product (cublasDotEx_64, FP16 result, FP32 compute)
    # dot returns the value to the host, so each call also synchronizes (CUDA
    # keeps it on the device, CUBLAS_POINTER_MODE_DEVICE)
    r2 = Ref(Float16(0))
    t = timed(() -> (r2[] = dot(d_a, d_b)), repeat)
    @printf("Average cublasDotEx_64 execution time %f (us)\n", Float32(t * 1.0f-3) / repeat)
    @printf("Error rate: %e\n", error_rate(r2[]))

    println()
    # cub::DeviceReduce::Sum over the FP16 products
    # (returns the sum to the host: synchronizes like CUDA's per-call cudaFree)
    r = Ref(0.0f0)
    t = timed(() -> (r[] = mapreduce(half2_mul, +, a, b; init = 0.0f0)), repeat)
    @printf("Average cub::DeviceReduce::Sum execution time: %f (us)\n", Float32(t * 1.0f-3) / repeat)
    @printf("Error rate: %e\n", error_rate(r[]))
end

main(ARGS)
