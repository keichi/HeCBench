# rodrigues: rotate unit vectors (float3 and float4 layouts) about an axis with
# Rodrigues' formula. Ported from rodrigues-cuda. The original has no check.
# Usage: julia --project=../jacc-common main.jl NPOINTS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct Float3  # CUDA float3: 12 bytes, no padding
    x::Float32
    y::Float32
    z::Float32
end
const Float4 = NTuple{4, VecElement{Float32}}  # 16-byte vector load like float4

@inline function rodrigues(angle, w::Float3, px, py, pz)
    s, c = sincos(angle)
    mc = 1.0f0 - c
    # Rodrigues' formula (nvcc contracts a*b + c into FMA):
    m1 = muladd(w.x * w.x, mc, c)
    m2 = muladd(w.x * w.y, mc, w.z * s)
    m3 = muladd(w.x * w.z, mc, -w.y * s)
    m4 = muladd(w.x * w.y, mc, -w.z * s)
    m5 = muladd(w.y * w.y, mc, c)
    m6 = muladd(w.y * w.z, mc, w.x * s)
    m7 = muladd(w.x * w.z, mc, w.y * s)
    m8 = muladd(w.y * w.z, mc, -w.x * s)
    m9 = muladd(w.z * w.z, mc, c)
    ox = muladd(pz, m3, muladd(py, m2, px * m1))
    oy = muladd(pz, m6, muladd(py, m5, px * m4))
    oz = muladd(pz, m9, muladd(py, m8, px * m7))
    return ox, oy, oz
end

@inline function rotate(i, angle, w, d)
    p = @inbounds d[i]
    ox, oy, oz = rodrigues(angle, w, p.x, p.y, p.z)
    @inbounds d[i] = Float3(ox, oy, oz)
    return nothing
end

@inline function rotate2(i, angle, w, d2)
    p = @inbounds d2[i]
    ox, oy, oz = rodrigues(angle, w, p[1].value, p[2].value, p[3].value)
    @inbounds d2[i] = (VecElement(ox), VecElement(oy), VecElement(oz), VecElement(0.0f0))
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of points> <repeat>")
        exit(1)
    end
    n = parse(Int, args[1])
    repeat = parse(Int, args[2])

    # axis of rotation
    wx, wy, wz = Float32(-0.3), Float32(-0.6), Float32(0.15)
    norm = 1.0f0 / sqrt(wx * wx + wy * wy + wz * wz)
    w = Float3(wx * norm, wy * norm, wz * norm)

    angle = 0.5f0

    h = Vector{Float3}(undef, n)
    h2 = Vector{Float4}(undef, n)
    g = CRand(123)
    for i in 1:n
        a = Float32(crand(g))
        b = Float32(crand(g))
        c = Float32(crand(g))
        d = sqrt(a * a + b * b + c * c)
        h[i] = Float3(a / d, b / d, c / d)
        h2[i] = (VecElement(a / d), VecElement(b / d), VecElement(c / d), VecElement(0.0f0))
    end

    d = JACC.array(h)
    d2 = JACC.array(h2)

    # JIT warm-up on scratch copies (the original's timed loop includes the first launch)
    JACC.parallel_for(range = n, f = rotate, args = (angle, w, JACC.array(h)), sync = true, shmem_size = 0)
    JACC.parallel_for(range = n, f = rotate2, args = (angle, w, JACC.array(h2)), sync = true, shmem_size = 0)

    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = rotate, args = (angle, w, d), sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time (float3): %f (us)\n", (time * 1.0f-3) / repeat)

    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = rotate2, args = (angle, w, d2), sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time (float4): %f (us)\n", (time * 1.0f-3) / repeat)
end

main(ARGS)
