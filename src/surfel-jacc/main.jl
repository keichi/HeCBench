# surfel: render a depth image of N oriented disks (surfels) by ray casting,
# for three focal lengths, with a plain and a tiled kernel.
# Ported from surfel-cuda (-omp has only the plain kernel).
# Usage: julia --project=../jacc-common main.jl N W H REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const COL_P_X, COL_P_Y, COL_P_Z = Int32(0), Int32(1), Int32(2)
const COL_N_X, COL_N_Y, COL_N_Z = Int32(3), Int32(4), Int32(5)
const COL_RSq, COL_DIM = Int32(6), Int32(7)

@inline function render_base(i, s, N::Int32, f::T, w::Int32, h::Int32, d) where {T}
    k = (i - 1) % Int32
    y, x = divrem(k, w)
    ray0 = T(x) - (w - Int32(1)) * T(0.5)
    ray1 = T(y) - (h - Int32(1)) * T(0.5)
    ray2 = f
    dMin = T(1e20)
    for j in Int32(0):(N - Int32(1))
        b = j * COL_DIM + Int32(1)
        @inbounds begin
            p0 = s[b + COL_P_X]; p1 = s[b + COL_P_Y]; p2 = s[b + COL_P_Z]
            n0 = s[b + COL_N_X]; n1 = s[b + COL_N_Y]; n2 = s[b + COL_N_Z]
            rSqMax = s[b + COL_RSq]
        end
        pDotn = p0 * n0 + p1 * n1 + p2 * n2
        dsDotRay = ray0 * n0 + ray1 * n1 + ray2 * n2
        alpha = pDotn / dsDotRay
        pt0 = ray0 * alpha - p0
        pt1 = ray1 * alpha - p1
        pt2 = ray2 * alpha - p2
        t = ray2 * alpha
        rSq = pt0 * pt0 + pt1 * pt1 + pt2 * pt2
        if rSq < rSqMax && dMin > t
            dMin = t
        end
    end
    @inbounds d[i] = dMin > T(100) ? T(0) : dMin
    return nothing
end

# surfel_render_tile stages 256 surfels at a time in shared memory as a
# cache; here every work item reads them from global memory (uniform loads).
@inline function render_tile(i, s, N::Int32, f::T, w::Int32, h::Int32, d) where {T}
    k = (i - 1) % Int32
    y, x = divrem(k, w)
    rayx = T(x) - (w - Int32(1)) * T(0.5)
    rayy = T(y) - (h - Int32(1)) * T(0.5)
    rayz = f
    dMin = T(1e20)
    for j in Int32(0):(N - Int32(1))
        b = j * COL_DIM + Int32(1)
        @inbounds begin
            px = s[b + COL_P_X]; py = s[b + COL_P_Y]; pz = s[b + COL_P_Z]
            nx = s[b + COL_N_X]; ny = s[b + COL_N_Y]; nz = s[b + COL_N_Z]
            rSqMax = s[b + COL_RSq]
        end
        dsDotRay = rayx * nx + rayy * ny + rayz * nz
        pDotn = px * nx + py * ny + pz * nz
        alpha = pDotn / dsDotRay
        t = rayz * alpha
        dx = rayx * alpha - px
        dy = rayy * alpha - py
        dz = rayz * alpha - pz
        rSq = dx * dx + dy * dy + dz * dz
        if rSq < rSqMax && t < dMin
            dMin = t
        end
    end
    @inbounds d[i] = dMin > T(100) ? T(0) : dMin
    return nothing
end

function reference!(d, s, N, f::T, w, h) where {T}
    Threads.@threads for idy in 0:(h - 1)
        for idx in 0:(w - 1)
            ray0 = T(idx) - (w - 1) * T(0.5)
            ray1 = T(idy) - (h - 1) * T(0.5)
            ray2 = f
            dMin = T(1e20)
            for i in 0:(N - 1)
                b = i * COL_DIM + 1
                p0 = s[b + COL_P_X]; p1 = s[b + COL_P_Y]; p2 = s[b + COL_P_Z]
                n0 = s[b + COL_N_X]; n1 = s[b + COL_N_Y]; n2 = s[b + COL_N_Z]
                rSqMax = s[b + COL_RSq]
                pDotn = p0 * n0 + p1 * n1 + p2 * n2
                dsDotRay = ray0 * n0 + ray1 * n1 + ray2 * n2
                alpha = pDotn / dsDotRay
                pt0 = ray0 * alpha - p0
                pt1 = ray1 * alpha - p1
                pt2 = ray2 * alpha - p2
                t = ray2 * alpha
                rSq = pt0 * pt0 + pt1 * pt1 + pt2 * pt2
                if rSq < rSqMax && dMin > t
                    dMin = t
                end
            end
            d[idy * w + idx + 1] = dMin > T(100) ? T(0) : dMin
        end
    end
end

function check(h_dst, r_dst)
    for i in eachindex(h_dst)
        if abs(h_dst[i] - r_dst[i]) > 1e-3
            @printf("%f %f\n", h_dst[i], r_dst[i])
            return false
        end
    end
    return true
end

function surfel_render_test(::Type{T}, n, w, h, repeat) where {T}
    src_size = n * 7
    dst_size = w * h
    r_dst = Vector{T}(undef, dst_size)
    h_dst = Vector{T}(undef, dst_size)
    h_src = Vector{T}(undef, src_size)

    gen = MT19937(19937)
    for i in 0:(n - 1)
        b = i * COL_DIM + 1
        h_src[b + COL_P_X] = uniform_float(gen, T(-5), T(5))
        h_src[b + COL_P_Y] = uniform_float(gen, T(-5), T(5))
        h_src[b + COL_P_Z] = uniform_float(gen, T(0.3), T(5))
        nx = uniform_float(gen, T(-1), T(1))
        ny = uniform_float(gen, T(-1), T(1))
        nz = uniform_float(gen, T(-1), T(1))
        s = sqrt(nx * nx + ny * ny + nz * nz)
        h_src[b + COL_N_X] = nx / s
        h_src[b + COL_N_Y] = ny / s
        h_src[b + COL_N_Z] = nz / s
        h_src[b + COL_RSq] = uniform_float(gen, T(4e-4), T(2.5e-3))
    end

    inverseFocalLength = T[0.005, 0.02, 0.036]

    d_src = JACC.array(h_src)
    d_dst = JACC.array(T, dst_size)
    n32, w32, h32 = Int32(n), Int32(w), Int32(h)
    base(f) = JACC.parallel_for(range = dst_size, f = render_base, args = (d_src, n32, f, w32, h32, d_dst),
                                sync = false, shmem_size = 0)
    tile(f) = JACC.parallel_for(range = dst_size, f = render_tile, args = (d_src, n32, f, w32, h32, d_dst),
                                sync = false, shmem_size = 0)
    base(inverseFocalLength[1]); tile(inverseFocalLength[1])  # JIT warm-up

    ok = true
    for fi in 0:2
        @printf("\nf = %d\n", fi)
        f = inverseFocalLength[fi + 1]
        reference!(r_dst, h_src, n, f, w, h)

        t = elapsed_ns() do
            for _ in 1:repeat
                base(f)
            end
        end
        @printf("Average execution time of surfel_render(base): %f (ms)\n", Float32(t * 1.0f-6) / repeat)
        copyto!(h_dst, d_dst)
        ok = check(h_dst, r_dst)
        ok || break

        t = elapsed_ns() do
            for _ in 1:repeat
                tile(f)
            end
        end
        @printf("Average execution time of surfel_render(tile): %f (ms)\n", Float32(t * 1.0f-6) / repeat)
        copyto!(h_dst, d_dst)
        ok = check(h_dst, r_dst)
        ok || break
    end
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <number of surfels> <output width> <output height> <repeat>")
        exit(1)
    end
    n, w, h, repeat = parse.(Int, args)
    println("-------------------------------------")
    println(" surfelRenderTest with type float32  ")
    println("-------------------------------------")
    surfel_render_test(Float32, n, w, h, repeat)
end

main(ARGS)
