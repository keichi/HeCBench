# divergence: spherical divergence of a vector field on one np x np spectral element.
# Ported from divergence-cuda. Usage: julia --project=../jacc-common main.jl [input file] [numtests]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NP = 4
const DIM = 2
const rrearth = 1.5683814303638645E-7

# Host arrays are flat, row-major as the C arrays (0-based index helpers):
# v[np][np][2], metdet/rmetdet/Dvv/div[np][np], Dinv[np][np][2][2].
@inline i2(a, b) = a * NP + b + 1
@inline i3(a, b, c) = (a * NP + b) * DIM + c + 1
@inline i4(a, b, c, d) = ((a * NP + b) * 2 + c) * 2 + d + 1

# The CUDA kernel computes div^T and vvtemp, synchronises its (single) block,
# then combines them in place: here two launches over the np*np points.
@inline function div_kernel1(i, gv, Dvv, div, vvtemp, np::Int32)
    i0 = (i - 1) % Int32
    j, l = divrem(i0, np)
    dudx00 = 0.0
    dvdy00 = 0.0
    for k in Int32(0):(np - Int32(1))
        @inbounds dudx00 += Dvv[l * np + k + 1] * gv[j * np * DIM + k * DIM + 1]
        @inbounds dvdy00 += Dvv[l * np + k + 1] * gv[k * np * DIM + j * DIM + 2]
    end
    @inbounds div[j * np + l + 1] = dudx00
    @inbounds vvtemp[l * np + j + 1] = dvdy00
    return nothing
end

@inline function div_kernel2(i, div, vvtemp, rmetdet)
    @inbounds div[i] = (div[i] + vvtemp[i]) * (rmetdet[i] * rrearth)
    return nothing
end

function contra_gv(v, metdet, Dinv)
    gv = Vector{Float64}(undef, NP * NP * DIM)
    for j in 0:(NP - 1), i in 0:(NP - 1), k in 0:(DIM - 1)
        gv[i3(j, i, k)] = metdet[i2(j, i)] *
                          (Dinv[i4(j, i, k, 0)] * v[i3(j, i, 0)] +
                           Dinv[i4(j, i, k, 1)] * v[i3(j, i, 1)])
    end
    return gv
end

function divergence_sphere_gpu!(div, v, Dvv, metdet, Dinv, rmetdet)
    gv = contra_gv(v, metdet, Dinv)
    d_gv = JACC.array(gv)
    d_Dvv = JACC.array(Dvv)
    d_div = JACC.array(Float64, NP * NP)
    d_vvtemp = JACC.array(Float64, NP * NP)
    d_rmetdet = JACC.array(rmetdet)
    JACC.parallel_for(range = NP * NP, f = div_kernel1,
        args = (d_gv, d_Dvv, d_div, d_vvtemp, Int32(NP)), sync = false, shmem_size = 0)
    JACC.parallel_for(range = NP * NP, f = div_kernel2,
        args = (d_div, d_vvtemp, d_rmetdet), sync = false, shmem_size = 0)
    copyto!(div, d_div)
    finalize(d_gv); finalize(d_Dvv); finalize(d_div); finalize(d_vvtemp); finalize(d_rmetdet)
    return div
end

function divergence_sphere_cpu!(div, v, Dvv, metdet, Dinv, rmetdet)
    gv = contra_gv(v, metdet, Dinv)
    vvtemp = Vector{Float64}(undef, NP * NP)
    for l in 0:(NP - 1), j in 0:(NP - 1)
        dudx00 = 0.0
        dvdy00 = 0.0
        for i in 0:(NP - 1)
            dudx00 = dudx00 + Dvv[i2(l, i)] * gv[i3(j, i, 0)]
            dvdy00 += Dvv[i2(l, i)] * gv[i3(i, j, 1)]
        end
        div[i2(j, l)] = dudx00
        vvtemp[i2(l, j)] = dvdy00
    end
    for i in 0:(NP - 1), j in 0:(NP - 1)
        div[i2(i, j)] = (div[i2(i, j)] + vvtemp[i2(i, j)]) * (rmetdet[i2(i, j)] * rrearth)
    end
    return div
end

# std::chrono microseconds * 1e-3f, printed by std::cout (%g)
ms(t_ns) = Float32(t_ns ÷ 1000) * 1.0f-3

function main(args)
    words = split(length(args) > 0 ? read(args[1], String) : read(stdin, String))
    pos = Ref(0)
    next() = (pos[] += 1; parse(Float64, words[pos[]]))

    v = zeros(NP * NP * DIM)
    for i in 0:1, j in 0:(NP - 1), k in 0:(NP - 1)
        v[i3(k, j, i)] = next()
    end
    metdet = zeros(NP * NP)
    rmetdet = zeros(NP * NP)
    for i in 0:(NP - 1), j in 0:(NP - 1)
        metdet[i2(i, j)] = next()
        rmetdet[i2(i, j)] = 1 / metdet[i2(i, j)]
    end
    Dinv = zeros(NP * NP * 4)
    for i in 0:1, j in 0:1, k in 0:(NP - 1), l in 0:(NP - 1)
        Dinv[i4(l, k, i, j)] = next()
    end
    Dvv = zeros(NP * NP)
    for i in 0:(NP - 1), j in 0:(NP - 1)
        Dvv[i2(j, i)] = next()
    end
    divergence_e = zeros(NP * NP)
    for i in 0:(NP - 1), j in 0:(NP - 1)
        divergence_e[i2(i, j)] = next()
    end

    numtests = length(args) > 1 ? parse(Int, args[2]) : 100000

    println("Divergence on the CPU")
    divergence_c = zeros(NP * NP)
    for _ in 1:numtests  # warmup
        divergence_sphere_cpu!(divergence_c, v, Dvv, metdet, Dinv, rmetdet)
    end
    s = time_ns()
    for _ in 1:numtests
        divergence_sphere_cpu!(divergence_c, v, Dvv, metdet, Dinv, rmetdet)
    end
    time_c = time_ns() - s

    println("Divergence on the GPU")
    divergence_f = zeros(NP * NP)
    for _ in 1:numtests  # warmup (also JIT)
        divergence_sphere_gpu!(divergence_f, v, Dvv, metdet, Dinv, rmetdet)
    end
    s = time_ns()
    for _ in 1:numtests
        divergence_sphere_gpu!(divergence_f, v, Dvv, metdet, Dinv, rmetdet)
    end
    time_f = time_ns() - s

    println("Divergence Errors")
    println("CPU             GPU")
    for i in 0:(NP - 1)
        for j in 0:(NP - 1)
            @printf("%g    %g\n", divergence_c[i2(i, j)] - divergence_e[i2(i, j)],
                    divergence_f[i2(i, j)] - divergence_e[i2(i, j)])
        end
        println()
    end
    @printf("Total CPU Time: %g (ms)\n", ms(time_c))
    @printf("Total GPU Time: %g (ms)\n", ms(time_f))
end

main(ARGS)
