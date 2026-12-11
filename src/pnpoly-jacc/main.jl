# pnpoly: point-in-polygon test (crossing number), a base kernel and tiled variants.
# Ported from pnpoly-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VERTICES = Int32(600)  # a multiple of 4 (unrolled loops)
const BLOCK_SIZE_X = 256

const F2 = NTuple{2, VecElement{Float32}}  # float2 (8-byte aligned, one wide load)

@inline is_between(a, b, c) = (b > a) != (c > a)

@inline function pnpoly_base(i, bitmap, point, vertex, n::Int32)
    c = Int32(0)
    @inbounds p = point[i]
    px, py = p[1].value, p[2].value
    # nvcc unrolls the constant-trip loop, keeps vk = previous vj in registers and
    # selects without a branch; the same here (no unroll: 1.5x slower).
    @inbounds vk = vertex[VERTICES]  # k = VERTICES-1, then k = j
    j = Int32(0)
    while j < VERTICES  # edge from vj to vk
        Base.Cartesian.@nexprs 4 u -> begin
            @inbounds vj = vertex[j + Int32(u)]
            vjx, vjy, vkx, vky = vj[1].value, vj[2].value, vk[1].value, vk[2].value
            slope = (vkx - vjx) / (vky - vjy)
            # muladd: nvcc contracts slope * (p.y-vj.y) + vj.x to an fma
            c = ifelse(((vjy > py) != (vky > py)) && (px < muladd(slope, py - vjy, vjx)), c ⊻ Int32(1), c)
            vk = vj
        end
        j += Int32(4)
    end
    @inbounds bitmap[i] = c
    return nothing
end

# pnpoly_opt<tile_size>: CUDA launches the same grid as the base kernel, so all
# blocks past n / (BLOCK_SIZE_X * tile_size) exit at once; here only the blocks
# with work are launched.
for T in (1, 2, 4, 8, 16, 32, 64)
    name = Symbol(:pnpoly_opt_, T)
    @eval @inline function $name(it, bitmap, point, vertex, n::Int32)
        i0 = (it - 1) % Int32
        b, t = divrem(i0, Int32(BLOCK_SIZE_X))
        i = b * Int32(BLOCK_SIZE_X * $T) + t
        i < n || return nothing
        Base.Cartesian.@nexprs $T ti -> begin
            c_ti = Int32(0)
            q_ti = i + Int32(BLOCK_SIZE_X * (ti - 1))
            p_ti = q_ti < n ? (@inbounds point[q_ti + Int32(1)]) : (VecElement(0.0f0), VecElement(0.0f0))
            px_ti, py_ti = p_ti[1].value, p_ti[2].value
        end
        @inbounds vk = vertex[VERTICES]
        j = Int32(0)
        while j < VERTICES
            Base.Cartesian.@nexprs 4 u -> begin
                @inbounds vj = vertex[j + Int32(u)]
                vjx, vjy, vkx, vky = vj[1].value, vj[2].value, vk[1].value, vk[2].value
                slope = (vkx - vjx) / (vky - vjy)
                Base.Cartesian.@nexprs $T ti -> begin
                    c_ti = ifelse(is_between(py_ti, vjy, vky) && (px_ti < muladd(slope, py_ti - vjy, vjx)), c_ti ⊻ Int32(1), c_ti)
                end
                vk = vj
            end
            j += Int32(4)
        end
        Base.Cartesian.@nexprs $T ti -> begin
            if q_ti < n
                @inbounds bitmap[q_ti + Int32(1)] = c_ti
            end
        end
        return nothing
    end
end

function main(args)
    if length(args) != 1
        println("Usage: ./main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    nPoints = Int32(2e7)
    vertices = Int(VERTICES)

    rng = MinStdRand0(123)
    dist = NormalFloat()
    point = Vector{F2}(undef, nPoints)
    for i in 1:nPoints
        x = dist(rng)
        y = dist(rng)
        point[i] = (VecElement(x), VecElement(y))
    end
    vertex = Vector{F2}(undef, vertices)
    # glibc cosf/sinf; a bare ccall(:sinf) resolves to a symbol in Julia's process that returns its argument
    for i in 1:vertices
        t = Float32(Float64(dist(rng) * 2.0f0) * pi)
        vertex[i] = (VecElement(ccall((:cosf, "libm.so.6"), Float32, (Float32,), t)), VecElement(ccall((:sinf, "libm.so.6"), Float32, (Float32,), t)))
    end

    bitmap_ref = Vector{Int32}(undef, nPoints)
    bitmap_opt = Vector{Int32}(undef, nPoints)

    d_point = JACC.array(point)
    d_vertex = JACC.array(vertex)
    d_bitmap_ref = JACC.array(Int32, Int(nPoints))
    d_bitmap_opt = JACC.array(Int32, Int(nPoints))

    nblocks = cld(Int(nPoints), BLOCK_SIZE_X)
    launch(f, bm, range) = JACC.parallel_for(range = range, f = f, args = (bm, d_point, d_vertex, nPoints),
                                             sync = false, threads = BLOCK_SIZE_X, shmem_size = 0)

    launch(pnpoly_base, d_bitmap_ref, Int(nPoints))  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch(pnpoly_base, d_bitmap_ref, Int(nPoints))
        end
    end
    @printf("Average kernel execution time (pnpoly_base): %f (s)\n", (Float32(t) * 1.0f-9) / repeat)
    copyto!(bitmap_ref, d_bitmap_ref)

    for (T, f) in ((1, pnpoly_opt_1), (2, pnpoly_opt_2), (4, pnpoly_opt_4), (8, pnpoly_opt_8),
                   (16, pnpoly_opt_16), (32, pnpoly_opt_32), (64, pnpoly_opt_64))
        range = cld(nblocks, T) * BLOCK_SIZE_X
        launch(f, d_bitmap_opt, range)  # JIT warm-up
        t = elapsed_ns() do
            for _ in 1:repeat
                launch(f, d_bitmap_opt, range)
            end
        end
        @printf("Average kernel execution time (pnpoly_opt<%d>): %f (s)\n", T, (Float32(t) * 1.0f-9) / repeat)
    end

    copyto!(bitmap_opt, d_bitmap_opt)

    error = bitmap_opt != bitmap_ref
    checksum = Int32(0)
    for i in 1:nPoints
        checksum += bitmap_opt[i]
    end
    @printf("Checksum: %d\n", checksum)
    println(error ? "FAIL" : "PASS")
    return 0
end

main(ARGS)
