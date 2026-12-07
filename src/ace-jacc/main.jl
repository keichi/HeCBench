# ace: phase-field simulation of dendritic solidification (Allen-Cahn + heat equation) on a 400^3 grid.
# Ported from ace-cuda (ace-omp is the same). Usage: julia --project=../jacc-common main.jl <num_steps>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# define the data set size (cubic volume)
const DATAXSIZE = 400
const DATAYSIZE = 400
const DATAZSIZE = 400

# The CPU reference (reference.h) is behind -DVERIFY, which the Makefile leaves
# off (VERIFY = no) and the CMake build never sets: the CUDA binary prints no
# verdict. Like the Makefile knob, run with VERIFY=yes in the environment to
# enable it.
const VERIFY = get(ENV, "VERIFY", "no") == "yes"

# square
@inline SQ(x) = x * x

# The arrays are phi[x][y][z] (z fastest) stored flat; `G` carries the y and z
# sizes so the same kernels also run on the small warm-up grid.
struct Grid
    nx::Int32
    ny::Int32
    nz::Int32
end
@inline idx3(g::Grid, x, y, z) = (x * g.ny + y) * g.nz + z + Int32(1)

@inline dFphi(phi, u, lambda) = (-phi * (1.0 - phi * phi) + lambda * u * (1.0 - phi * phi) * (1.0 - phi * phi))

@inline GradientX(phi, g, dx, dy, dz, x, y, z) =
    @inbounds (phi[idx3(g, x + Int32(1), y, z)] - phi[idx3(g, x - Int32(1), y, z)]) / (2.0 * dx)

@inline GradientY(phi, g, dx, dy, dz, x, y, z) =
    @inbounds (phi[idx3(g, x, y + Int32(1), z)] - phi[idx3(g, x, y - Int32(1), z)]) / (2.0 * dy)

@inline GradientZ(phi, g, dx, dy, dz, x, y, z) =
    @inbounds (phi[idx3(g, x, y, z + Int32(1))] - phi[idx3(g, x, y, z - Int32(1))]) / (2.0 * dz)

@inline Divergence(phix, phiy, phiz, g, dx, dy, dz, x, y, z) =
    GradientX(phix, g, dx, dy, dz, x, y, z) +
    GradientY(phiy, g, dx, dy, dz, x, y, z) +
    GradientZ(phiz, g, dx, dy, dz, x, y, z)

@inline function Laplacian(phi, g, dx, dy, dz, x, y, z)
    o = Int32(1)
    @inbounds c = phi[idx3(g, x, y, z)]
    @inbounds phixx = (phi[idx3(g, x + o, y, z)] + phi[idx3(g, x - o, y, z)] - 2.0 * c) / SQ(dx)
    @inbounds phiyy = (phi[idx3(g, x, y + o, z)] + phi[idx3(g, x, y - o, z)] - 2.0 * c) / SQ(dy)
    @inbounds phizz = (phi[idx3(g, x, y, z + o)] + phi[idx3(g, x, y, z - o)] - 2.0 * c) / SQ(dz)
    return phixx + phiyy + phizz
end

@inline function An(phix, phiy, phiz, epsilon)
    if phix != 0.0 || phiy != 0.0 || phiz != 0.0
        return ((1.0 - 3.0 * epsilon) * (1.0 + (((4.0 * epsilon) / (1.0 - 3.0 * epsilon)) *
               ((SQ(phix) * SQ(phix) + SQ(phiy) * SQ(phiy) + SQ(phiz) * SQ(phiz)) /
               ((SQ(phix) + SQ(phiy) + SQ(phiz)) * (SQ(phix) + SQ(phiy) + SQ(phiz)))))))
    else
        return (1.0 - ((5.0 / 3.0) * epsilon))
    end
end

@inline Wn(phix, phiy, phiz, epsilon, W0) = (W0 * An(phix, phiy, phiz, epsilon))

@inline taun(phix, phiy, phiz, epsilon, tau0) = tau0 * SQ(An(phix, phiy, phiz, epsilon))

@inline function dFunc(l, m, n)
    if l != 0.0 || m != 0.0 || n != 0.0
        return (((l * l * l * (SQ(m) + SQ(n))) - (l * (SQ(m) * SQ(m) + SQ(n) * SQ(n)))) /
                ((SQ(l) + SQ(m) + SQ(n)) * (SQ(l) + SQ(m) + SQ(n))))
    else
        return 0.0
    end
end

@inline interior(g::Grid, ix, iy, iz) =
    (ix < (g.nx - Int32(1))) && (iy < (g.ny - Int32(1))) && (iz < (g.nz - Int32(1))) &&
    (ix > Int32(0)) && (iy > Int32(0)) && (iz > Int32(0))

# Per-point bodies, shared by the device kernels and the CPU reference.
@inline function calculateForce_point(phi, Fx, Fy, Fz, g, dx, dy, dz, epsilon, W0, tau0, ix, iy, iz)
    k = idx3(g, ix, iy, iz)
    if interior(g, ix, iy, iz)
        phix = GradientX(phi, g, dx, dy, dz, ix, iy, iz)
        phiy = GradientY(phi, g, dx, dy, dz, ix, iy, iz)
        phiz = GradientZ(phi, g, dx, dy, dz, ix, iy, iz)
        sqGphi = SQ(phix) + SQ(phiy) + SQ(phiz)
        c = 16.0 * W0 * epsilon
        w = Wn(phix, phiy, phiz, epsilon, W0)
        w2 = SQ(w)

        @inbounds Fx[k] = w2 * phix + sqGphi * w * c * dFunc(phix, phiy, phiz)
        @inbounds Fy[k] = w2 * phiy + sqGphi * w * c * dFunc(phiy, phiz, phix)
        @inbounds Fz[k] = w2 * phiz + sqGphi * w * c * dFunc(phiz, phix, phiy)
    else
        @inbounds Fx[k] = 0.0
        @inbounds Fy[k] = 0.0
        @inbounds Fz[k] = 0.0
    end
    return nothing
end

@inline function allenCahn_point(phinew, phiold, uold, Fx, Fy, Fz, g, epsilon, W0, tau0, lambda,
                                 dt, dx, dy, dz, ix, iy, iz)
    if interior(g, ix, iy, iz)
        k = idx3(g, ix, iy, iz)
        phix = GradientX(phiold, g, dx, dy, dz, ix, iy, iz)
        phiy = GradientY(phiold, g, dx, dy, dz, ix, iy, iz)
        phiz = GradientZ(phiold, g, dx, dy, dz, ix, iy, iz)

        @inbounds phinew[k] = phiold[k] +
            (dt / taun(phix, phiy, phiz, epsilon, tau0)) *
            (Divergence(Fx, Fy, Fz, g, dx, dy, dz, ix, iy, iz) -
             dFphi(phiold[k], uold[k], lambda))
    end
    return nothing
end

@inline function boundary_point(a, g, value, ix, iy, iz)
    if ix == Int32(0) || ix == g.nx - Int32(1) || iy == Int32(0) || iy == g.ny - Int32(1) ||
       iz == Int32(0) || iz == g.nz - Int32(1)
        @inbounds a[idx3(g, ix, iy, iz)] = value
    end
    return nothing
end

@inline function thermalEquation_point(unew, uold, phinew, phiold, g, D, dt, dx, dy, dz, ix, iy, iz)
    if interior(g, ix, iy, iz)
        k = idx3(g, ix, iy, iz)
        @inbounds unew[k] = uold[k] +
            0.5 * (phinew[k] - phiold[k]) +
            dt * D * Laplacian(uold, g, dx, dy, dz, ix, iy, iz)
    end
    return nothing
end

@inline function swapGrid_point(cnew, cold, g, ix, iy, iz)
    k = idx3(g, ix, iy, iz)
    @inbounds tmp = cnew[k]
    @inbounds cnew[k] = cold[k]
    @inbounds cold[k] = tmp
    return nothing
end

# One work item per grid point, z fastest (the original's threadIdx.x).
@inline function point(i, g::Grid)
    t, iz = divrem((i - 1) % Int32, g.nz)
    ix, iy = divrem(t, g.ny)
    return ix, iy, iz
end

@inline calculateForce(i, phi, Fx, Fy, Fz, g, dx, dy, dz, epsilon, W0, tau0) =
    calculateForce_point(phi, Fx, Fy, Fz, g, dx, dy, dz, epsilon, W0, tau0, point(i, g)...)

@inline allenCahn(i, phinew, phiold, uold, Fx, Fy, Fz, g, epsilon, W0, tau0, lambda, dt, dx, dy, dz) =
    allenCahn_point(phinew, phiold, uold, Fx, Fy, Fz, g, epsilon, W0, tau0, lambda, dt, dx, dy, dz, point(i, g)...)

@inline boundaryConditionsPhi(i, phinew, g) = boundary_point(phinew, g, -1.0, point(i, g)...)

@inline thermalEquation(i, unew, uold, phinew, phiold, g, D, dt, dx, dy, dz) =
    thermalEquation_point(unew, uold, phinew, phiold, g, D, dt, dx, dy, dz, point(i, g)...)

@inline boundaryConditionsU(i, unew, g, delta) = boundary_point(unew, g, -delta, point(i, g)...)

@inline swapGrid(i, cnew, cold, g) = swapGrid_point(cnew, cold, g, point(i, g)...)

function initializationPhi(phi, g::Grid, r0)
    nx, ny, nz = Int(g.nx), Int(g.ny), Int(g.nz)
    Threads.@threads for idx in 0:(nx - 1)
        for idy in 0:(ny - 1), idz in 0:(nz - 1)
            r = sqrt(SQ(idx - 0.5 * nx) + SQ(idy - 0.5 * ny) + SQ(idz - 0.5 * nz))
            phi[(idx * ny + idy) * nz + idz + 1] = r < r0 ? 1.0 : -1.0
        end
    end
end

function initializationU(u, g::Grid, r0, delta)
    nx, ny, nz = Int(g.nx), Int(g.ny), Int(g.nz)
    Threads.@threads for idx in 0:(nx - 1)
        for idy in 0:(ny - 1), idz in 0:(nz - 1)
            r = sqrt(SQ(idx - 0.5 * nx) + SQ(idy - 0.5 * ny) + SQ(idz - 0.5 * nz))
            u[(idx * ny + idy) * nz + idz + 1] = r < r0 ? 0.0 : -delta * (1.0 - exp(-(r - r0)))
        end
    end
end

const dx = 0.4
const dy = 0.4
const dz = 0.4
const dt = 0.01
const delta = 0.8
const r0 = 5.0
const epsilon = 0.07
const W0 = 1.0
const beta0 = 0.0
const D = 2.0
const d0 = 0.5
const a1 = 1.25 / sqrt(2.0)
const a2 = 0.64
const lambda = (W0 * a1) / (d0)
const tau0 = ((W0 * W0 * W0 * a1 * a2) / (d0 * D)) + ((W0 * W0 * beta0) / (d0))

# Everything between offload_start and offload_end of the original: allocation,
# copies in, the time steps, copies out.
function offload!(phi_host, u_host, g::Grid, num_steps; report = true)
    vol = Int(g.nx) * Int(g.ny) * Int(g.nz)
    d_phiold = JACC.array(phi_host)
    d_phinew = JACC.array(Float64, vol)
    d_uold = JACC.array(u_host)
    d_unew = JACC.array(Float64, vol)
    d_Fx = JACC.array(Float64, vol)
    d_Fy = JACC.array(Float64, vol)
    d_Fz = JACC.array(Float64, vol)

    t = 0
    time = elapsed_ns() do
        while t <= num_steps
            JACC.parallel_for(range = vol, f = calculateForce, shmem_size = 0, sync = false,
                              args = (d_phiold, d_Fx, d_Fy, d_Fz, g, dx, dy, dz, epsilon, W0, tau0))

            JACC.parallel_for(range = vol, f = allenCahn, shmem_size = 0, sync = false,
                              args = (d_phinew, d_phiold, d_uold, d_Fx, d_Fy, d_Fz, g,
                                      epsilon, W0, tau0, lambda, dt, dx, dy, dz))

            JACC.parallel_for(range = vol, f = boundaryConditionsPhi, shmem_size = 0, sync = false,
                              args = (d_phinew, g))

            JACC.parallel_for(range = vol, f = thermalEquation, shmem_size = 0, sync = false,
                              args = (d_unew, d_uold, d_phinew, d_phiold, g, D, dt, dx, dy, dz))

            JACC.parallel_for(range = vol, f = boundaryConditionsU, shmem_size = 0, sync = false,
                              args = (d_unew, g, delta))

            JACC.parallel_for(range = vol, f = swapGrid, shmem_size = 0, sync = false,
                              args = (d_phinew, d_phiold, g))

            JACC.parallel_for(range = vol, f = swapGrid, shmem_size = 0, sync = false,
                              args = (d_unew, d_uold, g))

            t += 1
        end
    end
    report && @printf("Total kernel execution time: %.3f (ms)\n", Float32(time * 1.0f-6))

    copyto!(phi_host, Array(d_phiold))
    copyto!(u_host, Array(d_uold))
    for a in (d_phiold, d_phinew, d_uold, d_unew, d_Fx, d_Fy, d_Fz)
        finalize(a)  # cudaFree
    end
end

# reference.h: the same steps on the host (its loops are OpenMP-parallel over points).
function reference(phi_ref, u_ref, g::Grid, num_steps)
    vol = length(phi_ref)
    phiold = copy(phi_ref)
    phinew = Vector{Float64}(undef, vol)
    uold = copy(u_ref)
    unew = Vector{Float64}(undef, vol)
    Fx = Vector{Float64}(undef, vol)
    Fy = Vector{Float64}(undef, vol)
    Fz = Vector{Float64}(undef, vol)
    sweep(f) = Threads.@threads for i in 1:vol
        f(i)
    end
    t = 0
    while t <= num_steps
        sweep(i -> calculateForce(i, phiold, Fx, Fy, Fz, g, dx, dy, dz, epsilon, W0, tau0))
        sweep(i -> allenCahn(i, phinew, phiold, uold, Fx, Fy, Fz, g, epsilon, W0, tau0, lambda, dt, dx, dy, dz))
        sweep(i -> boundaryConditionsPhi(i, phinew, g))
        sweep(i -> thermalEquation(i, unew, uold, phinew, phiold, g, D, dt, dx, dy, dz))
        sweep(i -> boundaryConditionsU(i, unew, g, delta))
        sweep(i -> swapGrid(i, phinew, phiold, g))
        sweep(i -> swapGrid(i, unew, uold, g))
        t += 1
    end
    copyto!(phi_ref, phiold)
    copyto!(u_ref, uold)
end

function main(args)
    num_steps = parse(Int, args[1])  # 6000

    # overall data set sizes
    g = Grid(DATAXSIZE, DATAYSIZE, DATAZSIZE)
    vol = DATAXSIZE * DATAYSIZE * DATAZSIZE

    phi_host = Vector{Float64}(undef, vol)
    u_host = Vector{Float64}(undef, vol)
    initializationPhi(phi_host, g, r0)
    initializationU(u_host, g, r0, delta)

    if VERIFY
        phi_ref = copy(phi_host)
        u_ref = copy(u_host)
        reference(phi_ref, u_ref, g, num_steps)
    end

    # JIT warm-up: the same kernels on a small grid (not timed)
    gw = Grid(8, 8, 8)
    offload!(zeros(512), zeros(512), gw, 0; report = false)

    offload_start = time_ns()
    offload!(phi_host, u_host, g, num_steps)
    offload_time = time_ns() - offload_start
    @printf("Offload time: %.3f (ms)\n", Float32(offload_time * 1.0f-6))

    if VERIFY
        ok = true
        for k in 1:vol
            if abs(phi_ref[k] - phi_host[k]) > 1e-3
                ok = false
                @printf("phi: %f %f\n", phi_ref[k], phi_host[k])
            end
            if abs(u_ref[k] - u_host[k]) > 1e-3
                ok = false
                @printf("u: %f %f\n", u_ref[k], u_host[k])
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
