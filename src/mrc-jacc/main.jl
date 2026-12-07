# mrc: gradient of the margin ranking criterion, three kernel variants.
# Ported from mrc-cuda (mrc-omp has no MRCGradient3). Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function mrc_gradient_kernel(i, Y, X1, X2, dOutput, margin::Float32, dX1, dX2)
    @inbounds begin
        dist = -Y[i] * (X1[i] - X2[i]) + margin
        if dist < 0.0f0
            dX1[i] = dX2[i] = 0.0f0
        else
            dX1[i] = -Y[i] * dOutput[i]
            dX2[i] = Y[i] * dOutput[i]
        end
    end
    return nothing
end

@inline function mrc_gradient2_kernel(i, Y, X1, X2, dOutput, margin::Float32, dX1, dX2)
    @inbounds begin
        y = Float32(Y[i])
        o = dOutput[i]
        dist = -y * (X1[i] - X2[i]) + margin
        dX1[i] = dist < 0.0f0 ? 0.0f0 : -y * o
        dX2[i] = dist < 0.0f0 ? 0.0f0 : y * o
    end
    return nothing
end

# MRCGradient3 loads and stores int4/float4 vectors. Here the first 4 * (N / 4)
# elements are viewed as 16-byte aligned 4-vectors (VecElement tuples, which
# compile to vector loads/stores); work items below N % 4 also do the tail.
const V4F = NTuple{4, VecElement{Float32}}
const V4I = NTuple{4, VecElement{Int32}}

@inline function mrc1(y::Int32, x1::Float32, x2::Float32, o::Float32, margin::Float32)
    yf = Float32(y)
    dist = fma(-yf, x1 - x2, margin)
    return dist < 0.0f0 ? (0.0f0, 0.0f0) : (-yf * o, yf * o)
end

@inline function mrc4(y4::V4I, x1::V4F, x2::V4F, do4::V4F, margin::Float32)
    r = ntuple(l -> mrc1(y4[l].value, x1[l].value, x2[l].value, do4[l].value, margin), Val(4))
    return ntuple(l -> VecElement(r[l][1]), Val(4)), ntuple(l -> VecElement(r[l][2]), Val(4))
end

@inline function mrc_gradient3_kernel(i, N::Int32, Y4, X14, X24, dO4, dX14, dX24,
                                      Y, X1, X2, dOutput, margin::Float32, dX1, dX2)
    i0 = (i - 1) % Int32
    vec_count = N ÷ Int32(4)
    if i0 < vec_count
        @inbounds y4, x1, x2, do4 = Y4[i], X14[i], X24[i], dO4[i]
        o1, o2 = mrc4(y4, x1, x2, do4, margin)
        @inbounds dX14[i] = o1
        @inbounds dX24[i] = o2
    end
    j = Int32(4) * vec_count + i0
    if j < N
        @inbounds begin  # the tail loop of the original (no fma there)
            yf = Float32(Y[j + Int32(1)])
            o = dOutput[j + Int32(1)]
            dist = -yf * (X1[j + Int32(1)] - X2[j + Int32(1)]) + margin
            dX1[j + Int32(1)] = dist < 0.0f0 ? 0.0f0 : -yf * o
            dX2[j + Int32(1)] = dist < 0.0f0 ? 0.0f0 : yf * o
        end
    end
    return nothing
end

function reference(N, Y, X1, X2, dOutput, margin, dX1, dX2)
    for i in 1:N
        dist = -Y[i] * (X1[i] - X2[i]) + margin
        if dist < 0.0f0
            dX1[i] = dX2[i] = 0.0f0
        else
            dX1[i] = -Y[i] * dOutput[i]
            dX2[i] = Y[i] * dOutput[i]
        end
    end
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of elements> <repeat>")
        exit(1)
    end
    len, repeat = parse.(Int, args)
    N = Int32(len)

    h_X1 = Vector{Float32}(undef, len)
    h_X2 = Vector{Float32}(undef, len)
    h_O = Vector{Float32}(undef, len)
    h_Y = Vector{Int32}(undef, len)
    m = 0.01f0  # margin

    g = MinStdRand0(123)
    for i in 1:len
        h_X1[i] = uniform_float(g, -2.0f0, 2.0f0)
        h_X2[i] = uniform_float(g, -2.0f0, 2.0f0)
        h_O[i] = uniform_float(g, -2.0f0, 2.0f0)
        h_Y[i] = uniform_float(g, -2.0f0, 2.0f0) < 0 ? Int32(-1) : Int32(1)
    end

    d_X1 = JACC.array(h_X1)
    d_X2 = JACC.array(h_X2)
    d_O = JACC.array(h_O)
    d_Y = JACC.array(h_Y)
    d_dX1 = JACC.zeros(Float32, len)
    d_dX2 = JACC.zeros(Float32, len)

    args12 = (d_Y, d_X1, d_X2, d_O, m, d_dX1, d_dX2)
    k1() = JACC.parallel_for(range = len, f = mrc_gradient_kernel, args = args12, sync = false, shmem_size = 0)
    k2() = JACC.parallel_for(range = len, f = mrc_gradient2_kernel, args = args12, sync = false, shmem_size = 0)
    n3 = max(len ÷ 4, len % 4)
    nv = 4 * (len ÷ 4)
    v4(T, a) = reinterpret(T, view(a, 1:nv))
    args3 = (N, v4(V4I, d_Y), v4(V4F, d_X1), v4(V4F, d_X2), v4(V4F, d_O), v4(V4F, d_dX1), v4(V4F, d_dX2),
             args12...)
    k3() = n3 > 0 && JACC.parallel_for(range = n3, f = mrc_gradient3_kernel, args = args3, sync = false, shmem_size = 0)

    # warmup
    for _ in 1:repeat
        k1(); k2(); k3()
    end

    t = elapsed_ns(() -> for _ in 1:repeat; k1(); end)
    @printf("Average execution time of MRC kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    t = elapsed_ns(() -> for _ in 1:repeat; k2(); end)
    @printf("Average execution time of MRC2 kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    t = elapsed_ns(() -> for _ in 1:repeat; k3(); end)
    @printf("Average execution time of MRC3 kernel: %f (us)\n", (t * 1.0f-3) / repeat)

    # verify
    h_dX1 = Array(d_dX1)
    h_dX2 = Array(d_dX2)
    r_dX1 = Vector{Float32}(undef, len)
    r_dX2 = Vector{Float32}(undef, len)
    reference(len, h_Y, h_X1, h_X2, h_O, m, r_dX1, r_dX2)

    ok = true
    for i in 1:len
        if abs(h_dX1[i] - r_dX1[i]) > 1e-3 || abs(h_dX2[i] - r_dX2[i]) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
