# haccmk: HACC short-range force kernel (n1 particles against n2 neighbors).
# Ported from haccmk-omp (host code as in haccmk-cuda). Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ma0 = 0.269327f0
const ma1 = -0.0750978f0
const ma2 = 0.0114808f0
const ma3 = -0.00109313f0
const ma4 = 0.0000605491f0
const ma5 = -0.00000147177f0

# nvcc contracts the multiply-adds into FMAs; muladd does the same here.
@inline function haccmk_kernel(i, n2::Int32, xx, yy, zz, mass, vx2, vy2, vz2,
                               fsrmax::Float32, mp_rsm::Float32, fcoeff::Float32)
    xi = 0.0f0
    yi = 0.0f0
    zi = 0.0f0
    @inbounds xxi = xx[i]
    @inbounds yyi = yy[i]
    @inbounds zzi = zz[i]
    for j in Int32(1):n2
        @inbounds dxc = xx[j] - xxi
        @inbounds dyc = yy[j] - yyi
        @inbounds dzc = zz[j] - zzi
        r2 = muladd(dzc, dzc, muladd(dyc, dyc, dxc * dxc))
        @inbounds m = mass[j] * Float32(r2 < fsrmax)
        f = r2 + mp_rsm
        f = m * (1.0f0 / (f * sqrt(f)) - muladd(r2, muladd(r2, muladd(r2, muladd(r2, muladd(r2, ma5, ma4), ma3), ma2), ma1), ma0))
        xi = muladd(f, dxc, xi)
        yi = muladd(f, dyc, yi)
        zi = muladd(f, dzc, zi)
    end
    @inbounds vx2[i] = muladd(xi, fcoeff, vx2[i])
    @inbounds vy2[i] = muladd(yi, fcoeff, vy2[i])
    @inbounds vz2[i] = muladd(zi, fcoeff, vz2[i])
    return nothing
end

function haccmk(repeat, n1, n2, xx, yy, zz, mass, vx2, vy2, vz2, fsrmax, mp_rsm, fcoeff)
    d_xx = JACC.array(xx[1:n2]); d_yy = JACC.array(yy[1:n2]); d_zz = JACC.array(zz[1:n2])
    d_mass = JACC.array(mass[1:n2])
    d_vx2 = JACC.zeros(Float32, n1); d_vy2 = JACC.zeros(Float32, n1); d_vz2 = JACC.zeros(Float32, n1)

    launch() = JACC.parallel_for(range = n1, f = haccmk_kernel, threads = 256, shmem_size = 0, sync = false,
                                 args = (Int32(n2), d_xx, d_yy, d_zz, d_mass, d_vx2, d_vy2, d_vz2,
                                         fsrmax, mp_rsm, fcoeff))
    launch()  # JIT warm-up; the outputs are reset before each timed launch

    total_time = 0.0f0
    for _ in 1:repeat
        # reset output
        copyto!(d_vx2, vx2[1:n1]); copyto!(d_vy2, vy2[1:n1]); copyto!(d_vz2, vz2[1:n1])
        total_time += elapsed_ns(launch)
    end
    @printf("Average kernel execution time %f (s)\n", (total_time * 1.0f-9) / repeat)

    vx2[1:n1] .= Array(d_vx2); vy2[1:n1] .= Array(d_vy2); vz2[1:n1] .= Array(d_vz2)
end

function haccmk_gold(count1, xxi, yyi, zzi, fsrrmax2, mp_rsm2, xx1, yy1, zz1, mass1)
    xi = 0.0f0
    yi = 0.0f0
    zi = 0.0f0
    for j in 1:count1
        dxc = xx1[j] - xxi
        dyc = yy1[j] - yyi
        dzc = zz1[j] - zzi
        r2 = dxc * dxc + dyc * dyc + dzc * dzc
        m = r2 < fsrrmax2 ? mass1[j] : 0.0f0
        f = r2 + mp_rsm2
        f = m * (1.0f0 / (f * sqrt(f)) - (ma0 + r2*(ma1 + r2*(ma2 + r2*(ma3 + r2*(ma4 + r2*ma5))))))
        xi = xi + f * dxc
        yi = yi + f * dyc
        zi = zi + f * dzc
    end
    return xi, yi, zi
end

function main(args)
    if length(args) != 1
        @printf("Usage: main.jl <repeat>\n")
        exit(1)
    end
    repeat = parse(Int, args[1])

    n1 = 784
    n2 = 15000
    @printf("Outer loop count is set %d\n", n1)
    @printf("Inner loop count is set %d\n", n2)

    xx = zeros(Float32, n2); yy = zeros(Float32, n2); zz = zeros(Float32, n2); mass = zeros(Float32, n2)
    vx2 = zeros(Float32, n2); vy2 = zeros(Float32, n2); vz2 = zeros(Float32, n2)
    vx2_hw = zeros(Float32, n2); vy2_hw = zeros(Float32, n2); vz2_hw = zeros(Float32, n2)

    # Initial data preparation
    fcoeff = 0.23f0
    fsrrmax2 = 0.5f0
    mp_rsm2 = 0.03f0
    dx1 = 1.0f0 / Float32(n2)
    dy1 = 2.0f0 / Float32(n2)
    dz1 = 3.0f0 / Float32(n2)
    xx[1] = 0.0f0; yy[1] = 0.0f0; zz[1] = 0.0f0
    mass[1] = 2.0f0
    for i in 1:(n2 - 1)
        xx[i + 1] = xx[i] + dx1
        yy[i + 1] = yy[i] + dy1
        zz[i + 1] = zz[i] + dz1
        mass[i + 1] = Float32(i) * 0.01f0 + xx[i + 1]
    end

    Threads.@threads for i in 1:n1
        dx2, dy2, dz2 = haccmk_gold(n2, xx[i], yy[i], zz[i], fsrrmax2, mp_rsm2, xx, yy, zz, mass)
        vx2[i] = vx2[i] + dx2 * fcoeff
        vy2[i] = vy2[i] + dy2 * fcoeff
        vz2[i] = vz2[i] + dz2 * fcoeff
    end

    haccmk(repeat, n1, n2, xx, yy, zz, mass, vx2_hw, vy2_hw, vz2_hw, fsrrmax2, mp_rsm2, fcoeff)

    # verify
    error = false
    eps = 1.0f0
    for i in 1:n2
        if abs(vx2[i] - vx2_hw[i]) > eps
            @printf("error at vx2[%d] %f %f\n", i - 1, vx2[i], vx2_hw[i]); error = true; break
        end
        if abs(vy2[i] - vy2_hw[i]) > eps
            @printf("error at vy2[%d]: %f %f\n", i - 1, vy2[i], vy2_hw[i]); error = true; break
        end
        if abs(vz2[i] - vz2_hw[i]) > eps
            @printf("error at vz2[%d]: %f %f\n", i - 1, vz2[i], vz2_hw[i]); error = true; break
        end
    end
    @printf("%s\n", error ? "FAIL" : "PASS")
end

main(ARGS)
