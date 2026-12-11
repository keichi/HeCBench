# hypterm: hyperbolic terms of a compressible Navier-Stokes solver (ExpCNS),
# 8th-order stencils in x (k1), y and z (k2, k3) on a 308^3 grid.
# Ported from hypterm-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TOLERANCE = 1e-3
const D = 308

# the original's float literals (0.8f, ...) promoted to double
const C1 = Float64(0.8f0)
const C2 = Float64(0.2f0)
const C3 = Float64(0.038f0)
const C4 = Float64(0.0035f0)

# Differences across +-o around p (p 1-based, o a stride multiple), in the
# original's evaluation order; shared by the kernels and the reference.
@inline dd(c, p, o) = @inbounds c[p+o] - c[p-o]
@inline dm(c, q, p, o) = @inbounds c[p+o] * q[p+o] - c[p-o] * q[p-o]
@inline dmq(c, q, q4, p, o) = dm(c, q, p, o) + dd(q4, p, o)
@inline dmm(c, q, q4, p, o) = dm(c, q, p, o) + dm(q4, q, p, o)
# 0.8f*(f(1)) - 0.2f*(f(2)) + 0.038f*(f(3)) - 0.0035f*(f(4)) along stride st
@inline S(f::F, st, p, a...) where {F} =
    C1 * f(a..., p, st) - C2 * f(a..., p, 2st) + C3 * f(a..., p, 3st) - C4 * f(a..., p, 4st)

# The CUDA blocks are 16x4x4 over (i, j, k); each run of 256 items covers one.
@inline function cell(it, gx::Int32, gy::Int32, M::Int32, N::Int32)
    blk, t = divrem((it - 1) % Int32, Int32(256))
    bz, r = divrem(blk, gx * gy)
    by, bx = divrem(r, gx)
    tz, r2 = divrem(t, Int32(64))
    ty, tx = divrem(r2, Int32(16))
    i = bx * Int32(16) + tx
    j = by * Int32(4) + ty
    k = bz * Int32(4) + tz
    inside = (i >= 4) & (j >= 4) & (k >= 4) & (i <= N - 5) & (j <= N - 5) & (k <= N - 5)
    return inside, k * M * N + j * N + i + Int32(1)
end

@inline function hypterm_1(it, flux_0, flux_1, flux_2, flux_3, flux_4, cons_1, cons_2, cons_3, cons_4,
                           q_1, q_2, q_3, q_4, dxinv0, dxinv1, dxinv2, L::Int32, M::Int32, N::Int32, gx::Int32, gy::Int32)
    inside, p = cell(it, gx, gy, M, N)
    if inside
        o = Int32(1)
        @inbounds flux_0[p] = -(S(dd, o, p, cons_1) * dxinv0)
        @inbounds flux_1[p] = -(S(dmq, o, p, cons_1, q_1, q_4) * dxinv0)
        @inbounds flux_2[p] = -(S(dm, o, p, cons_2, q_1) * dxinv0)
        @inbounds flux_3[p] = -(S(dm, o, p, cons_3, q_1) * dxinv0)
        @inbounds flux_4[p] = -(S(dmm, o, p, cons_4, q_1, q_4) * dxinv0)
    end
    return nothing
end

@inline function hypterm_2(it, flux_0, flux_1, flux_2, flux_3, flux_4, cons_1, cons_2, cons_3, cons_4,
                           q_1, q_2, q_3, q_4, dxinv0, dxinv1, dxinv2, L::Int32, M::Int32, N::Int32, gx::Int32, gy::Int32)
    inside, p = cell(it, gx, gy, M, N)
    if inside
        oy = N
        oz = M * N
        @inbounds flux_0[p] -= S(dd, oy, p, cons_2) * dxinv1
        @inbounds flux_1[p] -= S(dm, oy, p, cons_1, q_2) * dxinv1
        @inbounds flux_2[p] -= S(dmq, oy, p, cons_2, q_2, q_4) * dxinv1
        @inbounds flux_3[p] -= S(dm, oy, p, cons_3, q_2) * dxinv1
        @inbounds flux_4[p] -= S(dmm, oz, p, cons_4, q_3, q_4) * dxinv2  # z term here, as the original
    end
    return nothing
end

@inline function hypterm_3(it, flux_0, flux_1, flux_2, flux_3, flux_4, cons_1, cons_2, cons_3, cons_4,
                           q_1, q_2, q_3, q_4, dxinv0, dxinv1, dxinv2, L::Int32, M::Int32, N::Int32, gx::Int32, gy::Int32)
    inside, p = cell(it, gx, gy, M, N)
    if inside
        oy = N
        oz = M * N
        @inbounds flux_0[p] -= S(dd, oz, p, cons_3) * dxinv2
        @inbounds flux_1[p] -= S(dm, oz, p, cons_1, q_3) * dxinv2
        @inbounds flux_2[p] -= S(dm, oz, p, cons_2, q_3) * dxinv2
        @inbounds flux_3[p] -= S(dmq, oz, p, cons_3, q_3, q_4) * dxinv2
        @inbounds flux_4[p] -= S(dmm, oy, p, cons_4, q_2, q_4) * dxinv1  # y term here, as the original
    end
    return nothing
end

function reference!(flux_0, flux_1, flux_2, flux_3, flux_4, cons_1, cons_2, cons_3, cons_4,
                    q_1, q_2, q_3, q_4, dxinv, N)
    ox, oy, oz = 1, D, D * D
    idx(k, j, i) = k * D * D + j * D + i + 1
    # each output loop of the original, threaded over the independent k
    Threads.@threads for k in 4:N-5
        for j in 4:N-5, i in 4:N-5
            p = idx(k, j, i)
            v = -(S(dd, ox, p, cons_1) * dxinv[1])
            v -= S(dd, oy, p, cons_2) * dxinv[2]
            v -= S(dd, oz, p, cons_3) * dxinv[3]
            flux_0[p] = v
        end
    end
    Threads.@threads for k in 4:N-5
        for j in 4:N-5, i in 4:N-5
            p = idx(k, j, i)
            v = -(S(dmq, ox, p, cons_1, q_1, q_4) * dxinv[1])
            v -= S(dm, oy, p, cons_1, q_2) * dxinv[2]
            v -= S(dm, oz, p, cons_1, q_3) * dxinv[3]
            flux_1[p] = v
        end
    end
    Threads.@threads for k in 4:N-5
        for j in 4:N-5, i in 4:N-5
            p = idx(k, j, i)
            v = -(S(dm, ox, p, cons_2, q_1) * dxinv[1])
            v -= S(dmq, oy, p, cons_2, q_2, q_4) * dxinv[2]
            v -= S(dm, oz, p, cons_2, q_3) * dxinv[3]
            flux_2[p] = v
        end
    end
    Threads.@threads for k in 4:N-5
        for j in 4:N-5, i in 4:N-5
            p = idx(k, j, i)
            v = -(S(dm, ox, p, cons_3, q_1) * dxinv[1])
            v -= S(dm, oy, p, cons_3, q_2) * dxinv[2]
            v -= S(dmq, oz, p, cons_3, q_3, q_4) * dxinv[3]
            flux_3[p] = v
        end
    end
    Threads.@threads for k in 4:N-5
        for j in 4:N-5, i in 4:N-5
            p = idx(k, j, i)
            v = -(S(dmm, ox, p, cons_4, q_1, q_4) * dxinv[1])
            v -= S(dmm, oz, p, cons_4, q_3, q_4) * dxinv[3]
            v -= S(dmm, oy, p, cons_4, q_2, q_4) * dxinv[2]
            flux_4[p] = v
        end
    end
end

function offload(h_flux, h_cons, h_q, dxinv0, dxinv1, dxinv2, L, M, N, repeat)
    vol = L * M * N
    flux = [JACC.array(Float64, vol) for _ in 1:5]
    cons = [JACC.array(c) for c in h_cons]
    q = [JACC.array(x) for x in h_q]
    gx = Int32(cld(N, 16)); gy = Int32(cld(M, 4)); gz = Int32(cld(L, 4))
    items = Int(gx) * Int(gy) * Int(gz) * 256
    args = (flux..., cons..., q..., dxinv0, dxinv1, dxinv2, Int32(L), Int32(M), Int32(N), gx, gy)
    launch(f) = JACC.parallel_for(range = items, f = f, args = args, threads = 256, shmem_size = 0, sync = false)

    # JIT warm-up (the fluxes are reset before every repetition)
    launch(hypterm_1); launch(hypterm_2); launch(hypterm_3)

    t1 = t2 = t3 = 0
    for i in 1:repeat
        for n in 1:5
            copyto!(flux[n], h_flux[n])
        end
        t1 += elapsed_ns(() -> launch(hypterm_1))
        t2 += elapsed_ns(() -> launch(hypterm_2))
        t3 += elapsed_ns(() -> launch(hypterm_3))
    end
    @printf("Average kernel execution time (k1): %f (ms)\n", t1 * 1e-6 / repeat)
    @printf("Average kernel execution time (k2): %f (ms)\n", t2 * 1e-6 / repeat)
    @printf("Average kernel execution time (k3): %f (ms)\n", t3 * 1e-6 / repeat)

    for n in 1:5
        copyto!(h_flux[n], flux[n])
    end
end

function checkError3D(output, reference, z_lb, z_ub, y_lb, y_ub, x_lb, x_ub)
    error = 0.0
    max_error = TOLERANCE
    sum = 0.0
    for i in z_lb:z_ub-1, j in y_lb:y_ub-1, k in x_lb:x_ub-1
        p = i * D * D + j * D + k + 1
        sum += output[p]
        curr_error = abs(output[p] - reference[p])
        error += curr_error * curr_error
        if curr_error > max_error
            @printf("Values at index (%d,%d,%d) differ : %.6f and %.6f\n", i, j, k, reference[p], output[p])
        end
    end
    @printf("checksum = %e\n", sum)
    return sqrt(error / ((z_ub - z_lb) * (y_ub - y_lb) * (x_ub - x_lb)))
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    g = CRand(1)  # no srand in the original
    vol = D * D * D
    rnd() = [Float64(crand(g)) / Float64(HeCBenchJACC.RAND_MAX - 1) + 0.02121 for _ in 1:vol]
    cons = [rnd() for _ in 1:4]
    q = [rnd() for _ in 1:4]
    flux = [zeros(Float64, vol) for _ in 1:5]
    flux_gold = [zeros(Float64, vol) for _ in 1:5]
    dxinv = [Float64(0.01f0), Float64(0.02f0), Float64(0.03f0)]

    reference!(flux_gold..., cons..., q..., dxinv, D)

    offload(flux, cons, q, dxinv[1], dxinv[2], dxinv[3], D, D, D, repeat)

    for n in 1:5
        @printf("Check flux_%d\n", n - 1)
        error = checkError3D(flux[n], flux_gold[n], 4, D - 4, 4, D - 4, 4, D - 4)
        @printf("RMS Error : %e\n", error)
    end
end

main(ARGS)
