# bspline-vgh: value, gradient and Hessian of a 3D cubic B-spline for many splines and walkers.
# Ported from bspline-vgh-omp (structure as in bspline-vgh-cuda). Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WSIZE = 12000           # Walker
const NSIZE = 2003            # Values
const MSIZE = NSIZE * 3 + 3   # Gradient vectors
const OSIZE = NSIZE * 9 + 9   # Hessian Matrices

const NSIZE_round = NSIZE % 16 != 0 ? NSIZE + 16 - NSIZE % 16 : NSIZE
const SSIZE = NSIZE_round * 48 * 48 * 48  # Coefs size

eval_abc(Af, tx::Float32) = (
    ((Af[1] * tx + Af[2]) * tx + Af[3]) * tx + Af[4],
    ((Af[5] * tx + Af[6]) * tx + Af[7]) * tx + Af[8],
    ((Af[9] * tx + Af[10]) * tx + Af[11]) * tx + Af[12],
    ((Af[13] * tx + Af[14]) * tx + Af[15]) * tx + Af[16])

# `c0` is the 0-based offset of coefs_init in coefs; the results are written at
# 0-based offsets ov, og, oh of vals, grads, hess. `fma` selects muladd (nvcc
# contracts the device code) or plain arithmetic (CPU reference).
@inline function eval_UBspline_3d_s_vgh(coefs, c0::Int, xs::Int, ys::Int, zs::Int,
                                        vals, ov::Int, grads, og::Int, hess, oh::Int,
                                        a, b, c, da, db, dc, d2a, d2b, d2c,
                                        dxInv::Float32, dyInv::Float32, dzInv::Float32, ::Val{fma}) where {fma}
    mul_add(x, y, z) = fma ? muladd(x, y, z) : x * y + z
    h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = h8 = 0.0f0
    v0 = 0.0f0
    for i in 1:4, j in 1:4  # i outer, j inner as in the original
        pre20 = d2a[i] * b[j]
        pre10 = da[i] * b[j]
        pre00 = a[i] * b[j]
        pre11 = da[i] * db[j]
        pre01 = a[i] * db[j]
        pre02 = a[i] * d2b[j]

        o = c0 + (i - 1) * xs + (j - 1) * ys + 1
        @inbounds k0, k1, k2, k3 = coefs[o], coefs[o + zs], coefs[o + zs * 2], coefs[o + zs * 3]

        sum0 = mul_add(c[4], k3, mul_add(c[3], k2, mul_add(c[2], k1, c[1] * k0)))
        sum1 = mul_add(dc[4], k3, mul_add(dc[3], k2, mul_add(dc[2], k1, dc[1] * k0)))
        sum2 = mul_add(d2c[4], k3, mul_add(d2c[3], k2, mul_add(d2c[2], k1, d2c[1] * k0)))

        h0 = mul_add(pre20, sum0, h0)
        h1 = mul_add(pre11, sum0, h1)
        h2 = mul_add(pre10, sum1, h2)
        h4 = mul_add(pre02, sum0, h4)
        h5 = mul_add(pre01, sum1, h5)
        h8 = mul_add(pre00, sum2, h8)
        h3 = mul_add(pre10, sum0, h3)
        h6 = mul_add(pre01, sum0, h6)
        h7 = mul_add(pre00, sum1, h7)
        v0 = mul_add(pre00, sum0, v0)
    end
    @inbounds begin
        vals[ov + 1] = v0
        grads[og + 1] = h3 * dxInv
        grads[og + 2] = h6 * dyInv
        grads[og + 3] = h7 * dzInv

        hess[oh + 1] = h0 * dxInv * dxInv
        hess[oh + 2] = h1 * dxInv * dyInv
        hess[oh + 3] = h2 * dxInv * dzInv
        hess[oh + 4] = h1 * dxInv * dyInv  # Copy hessian elements into lower half of 3x3 matrix
        hess[oh + 5] = h4 * dyInv * dyInv
        hess[oh + 6] = h5 * dyInv * dzInv
        hess[oh + 7] = h2 * dxInv * dzInv  # Copy hessian elements into lower half of 3x3 matrix
        hess[oh + 8] = h5 * dyInv * dzInv  # Copy hessian elements into lower half of 3x3 matrix
        hess[oh + 9] = h8 * dzInv * dzInv
    end
    return nothing
end

# One work item per spline n; the nine 4-coefficient vectors are passed as kernel
# arguments (the CUDA version copies them to small device arrays every walker).
@inline function bspline_kernel(n1, coefs, xs, ys, zs, vals, grads, hess,
                                a, b, c, da, db, dc, d2a, d2b, d2c, dxInv, dyInv, dzInv,
                                i::Int, ix::Int, iy::Int, iz::Int)
    n = n1 - 1
    eval_UBspline_3d_s_vgh(coefs, ix * xs + iy * ys + iz * zs + n, xs, ys, zs,
                           vals, i * NSIZE + n, grads, i * MSIZE + n * 3, hess, i * OSIZE + n * 9,
                           a, b, c, da, db, dc, d2a, d2b, d2c, dxInv, dyInv, dzInv, Val(true))
end

function bspline_ref(coefs, xs, ys, zs, vals, grads, hess, a, b, c, da, db, dc, d2a, d2b, d2c,
                     dxInv, dyInv, dzInv, num_splines, i, ix, iy, iz)
    for n in 0:(num_splines - 1)
        eval_UBspline_3d_s_vgh(coefs, ix * xs + iy * ys + iz * zs + n, xs, ys, zs,
                               vals, i * NSIZE + n, grads, i * MSIZE + n * 3, hess, i * OSIZE + n * 9,
                               a, b, c, da, db, dc, d2a, d2b, d2c, dxInv, dyInv, dzInv, Val(false))
    end
end

function main(args)
    Af = Float32[-0.166667, 0.500000, -0.500000, 0.166667,
                 0.500000, -1.000000, 0.000000, 0.666667,
                 -0.500000, 0.500000, 0.500000, 0.166667,
                 0.166667, 0.000000, 0.000000, 0.000000]
    dAf = Float32[0.000000, -0.500000, 1.000000, -0.500000,
                  0.000000, 1.500000, -2.000000, 0.000000,
                  0.000000, -1.500000, 1.000000, 0.500000,
                  0.000000, 0.500000, 0.000000, 0.000000]
    d2Af = Float32[0.000000, 0.000000, -1.000000, 1.000000,
                   0.000000, 0.000000, 3.000000, -2.000000,
                   0.000000, 0.000000, -3.00000, 1.000000,
                   0.000000, 0.000000, 1.000000, 0.000000]

    x = 0.822387f0
    y = 0.989919f0
    z = 0.104573f0

    # The last 3 grads and 9 hess entries of each walker are never written; the
    # original compares (uninitialized, in practice zeroed) memory there.
    walkers_vals = zeros(Float32, WSIZE * NSIZE)
    walkers_grads = zeros(Float32, WSIZE * MSIZE)
    walkers_hess = zeros(Float32, WSIZE * OSIZE)
    walkers_vals_ref = zeros(Float32, WSIZE * NSIZE)
    walkers_grads_ref = zeros(Float32, WSIZE * MSIZE)
    walkers_hess_ref = zeros(Float32, WSIZE * OSIZE)

    walkers_x = fill(x / Float32(WSIZE), WSIZE)
    walkers_y = fill(y / Float32(WSIZE), WSIZE)
    walkers_z = fill(z / Float32(WSIZE), WSIZE)

    spline_coefs = Vector{Float32}(undef, SSIZE)
    Threads.@threads for i in 0:(SSIZE - 1)
        spline_coefs[i + 1] = Float32(sqrt(0.22 + i * 1.0) * sin(i * 1.0))
    end

    spline_num_splines = NSIZE
    spline_x_grid_start = spline_y_grid_start = spline_z_grid_start = 0
    spline_x_grid_num = spline_y_grid_num = spline_z_grid_num = 45
    spline_x_stride = NSIZE_round * 48 * 48
    spline_y_stride = NSIZE_round * 48
    spline_z_stride = NSIZE_round
    dxInv = dyInv = dzInv = Float32(45)  # spline_*_grid_delta_inv

    d_walkers_vals = JACC.array(walkers_vals)
    d_walkers_grads = JACC.array(walkers_grads)
    d_walkers_hess = JACC.array(walkers_hess)
    d_spline_coefs = JACC.array(spline_coefs)

    total_time = 0.0
    warm = true
    for i in 0:(WSIZE - 1)
        x, y, z = walkers_x[i + 1], walkers_y[i + 1], walkers_z[i + 1]
        ux = x * dxInv
        uy = y * dyInv
        uz = z * dzInv
        xs, ys, zs = spline_x_stride, spline_y_stride, spline_z_stride

        ipartx = Float32(unsafe_trunc(Int32, ux)); tx = ux - ipartx
        ix = min(max(0, unsafe_trunc(Int32, ipartx)), spline_x_grid_num - 1)
        iparty = Float32(unsafe_trunc(Int32, uy)); ty = uy - iparty
        iy = min(max(0, unsafe_trunc(Int32, iparty)), spline_y_grid_num - 1)
        ipartz = Float32(unsafe_trunc(Int32, uz)); tz = uz - ipartz
        iz = min(max(0, unsafe_trunc(Int32, ipartz)), spline_z_grid_num - 1)

        a = eval_abc(Af, tx)
        b = eval_abc(Af, ty)
        c = eval_abc(Af, tz)
        da = eval_abc(dAf, tx)
        db = eval_abc(dAf, ty)
        dc = eval_abc(dAf, tz)
        d2a = eval_abc(d2Af, tx)
        d2b = eval_abc(d2Af, ty)
        d2c = eval_abc(d2Af, tz)

        bspline_ref(spline_coefs, xs, ys, zs, walkers_vals_ref, walkers_grads_ref, walkers_hess_ref,
                    a, b, c, da, db, dc, d2a, d2b, d2c, dxInv, dyInv, dzInv,
                    spline_num_splines, i, Int(ix), Int(iy), Int(iz))

        launch() = JACC.parallel_for(range = spline_num_splines, f = bspline_kernel,
            args = (d_spline_coefs, xs, ys, zs, d_walkers_vals, d_walkers_grads, d_walkers_hess,
                    a, b, c, da, db, dc, d2a, d2b, d2c, dxInv, dyInv, dzInv,
                    i, Int(ix), Int(iy), Int(iz)),
            threads = 256, shmem_size = 0, sync = false)
        if warm  # JIT warm-up (the launch is idempotent)
            launch()
            warm = false
        end
        total_time += elapsed_ns(launch)
    end
    @printf("Total kernel execution time %f (s)\n", total_time * 1e-9)

    copyto!(walkers_vals, d_walkers_vals)
    copyto!(walkers_grads, d_walkers_grads)
    copyto!(walkers_hess, d_walkers_hess)

    ok = true
    atol = 2.0f0
    for (r, ref) in ((walkers_vals, walkers_vals_ref), (walkers_grads, walkers_grads_ref),
                     (walkers_hess, walkers_hess_ref))
        for k in eachindex(r)
            if abs(r[k] - ref[k]) > atol
                ok = false
                break
            end
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
