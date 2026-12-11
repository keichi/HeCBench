# che: Cahn-Hilliard phase-field simulation on a periodic 256^3 grid (FP64).
# Ported from che-cuda. Usage: julia --project=../jacc-common main.jl <iterations>
# Like the original, it writes ./out/integral_{c,mu,f}.txt (only if ./out exists).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DATAXSIZE = Int32(256)
const DATAYSIZE = Int32(256)
const DATAZSIZE = Int32(256)

@inline at(c, x, y, z) = @inbounds c[(z * DATAYSIZE + y) * DATAXSIZE + x + Int32(1)]

@inline function coords(i)
    i0 = (i - 1) % Int32
    return i0 & Int32(255), (i0 >> 8) & Int32(255), i0 >> 16  # DATA?SIZE = 256
end

@inline function Laplacian(c, dx, dy, dz, x, y, z)
    nx = DATAXSIZE - Int32(1)
    ny = DATAYSIZE - Int32(1)
    nz = DATAZSIZE - Int32(1)
    xp = x + Int32(1); xn = x - Int32(1)
    yp = y + Int32(1); yn = y - Int32(1)
    zp = z + Int32(1); zn = z - Int32(1)
    xp > nx && (xp = Int32(0))
    yp > ny && (yp = Int32(0))
    zp > nz && (zp = Int32(0))
    xn < 0 && (xn = nx)
    yn < 0 && (yn = ny)
    zn < 0 && (zn = nz)
    c0 = at(c, x, y, z)
    cxx = (at(c, xp, y, z) + at(c, xn, y, z) - 2.0 * c0) / (dx * dx)
    cyy = (at(c, x, yp, z) + at(c, x, yn, z) - 2.0 * c0) / (dy * dy)
    czz = (at(c, x, y, zp) + at(c, x, y, zn) - 2.0 * c0) / (dz * dz)
    return cxx + cyy + czz
end

@inline function GradientX(phi, dx, x, y, z)
    xp = x + Int32(1); xn = x - Int32(1)
    xp > DATAXSIZE - Int32(1) && (xp = Int32(0))
    xn < 0 && (xn = DATAXSIZE - Int32(1))
    return (at(phi, xp, y, z) - at(phi, xn, y, z)) / (2.0 * dx)
end

@inline function GradientY(phi, dy, x, y, z)
    yp = y + Int32(1); yn = y - Int32(1)
    yp > DATAYSIZE - Int32(1) && (yp = Int32(0))
    yn < 0 && (yn = DATAYSIZE - Int32(1))
    return (at(phi, x, yp, z) - at(phi, x, yn, z)) / (2.0 * dy)
end

@inline function GradientZ(phi, dz, x, y, z)
    zp = z + Int32(1); zn = z - Int32(1)
    zp > DATAZSIZE - Int32(1) && (zp = Int32(0))
    zn < 0 && (zn = DATAZSIZE - Int32(1))
    return (at(phi, x, y, zp) - at(phi, x, y, zn)) / (2.0 * dz)
end

@inline function chemicalPotential(i, c, mu, dx, dy, dz, gamma, e_AA, e_BB, e_AB)
    x, y, z = coords(i)
    cc = at(c, x, y, z)
    @inbounds mu[i] = 4.5 * ((cc + 1.0) * e_AA + (cc - 1) * e_BB - 2.0 * cc * e_AB) +
                      3.0 * cc + cc * cc * cc - gamma * Laplacian(c, dx, dy, dz, x, y, z)
    return nothing
end

@inline freeEnergy(c, e_AA, e_BB, e_AB) =
    (((9.0 / 4.0) * ((c * c + 2.0 * c + 1.0) * e_AA + (c * c - 2.0 * c + 1.0) * e_BB +
                     2.0 * (1.0 - c * c) * e_AB)) + ((3.0 / 2.0) * c * c) + ((3.0 / 12.0) * c * c * c * c))

@inline function localFreeEnergyFunctional(i, c, f, dx, dy, dz, gamma, e_AA, e_BB, e_AB)
    x, y, z = coords(i)
    gx = GradientX(c, dx, x, y, z)
    gy = GradientY(c, dy, x, y, z)
    gz = GradientZ(c, dz, x, y, z)
    @inbounds f[i] = freeEnergy(at(c, x, y, z), e_AA, e_BB, e_AB) + (gamma / 2.0) * (gx * gx + gy * gy + gz * gz)
    return nothing
end

@inline function cahnHilliard(i, cnew, cold, mu, D, dt, dx, dy, dz)
    x, y, z = coords(i)
    @inbounds cnew[i] = cold[i] + dt * D * Laplacian(mu, dx, dy, dz, x, y, z)
    return nothing
end

@inline function Swap(i, cnew, cold)
    @inbounds begin
        tmp = cnew[i]
        cnew[i] = cold[i]
        cold[i] = tmp
    end
    return nothing
end

function integral(c)
    summation = 0.0
    for v in c  # z, y, x order as the original
        summation = summation + v
    end
    return summation
end

fmtg(x) = Printf.format(Printf.Format("%g"), x)

function open_out(name)
    try
        return open(name, "w")
    catch
        return devnull  # std::ofstream on a missing directory fails silently
    end
end

function main(args)
    dx = 1.0
    dy = 1.0
    dz = 1.0
    dt = 0.01
    e_AA = -(2.0 / 9.0)
    e_BB = -(2.0 / 9.0)
    e_AB = (2.0 / 9.0)
    t_f = parse(Int32, args[1])  # default value: 25000
    t_freq = t_f
    gamma = 0.5
    D = 1.0

    ofile_c = open_out("./out/integral_c.txt")
    ofile_mu = open_out("./out/integral_mu.txt")
    ofile_f = open_out("./out/integral_f.txt")

    vol = Int(DATAXSIZE) * Int(DATAYSIZE) * Int(DATAZSIZE)
    c_host = Vector{Float64}(undef, vol)
    mu_host = Vector{Float64}(undef, vol)
    f_host = Vector{Float64}(undef, vol)

    g = CRand(2)
    for i in 1:vol
        f = Float64(crand(g)) / typemax(Int32)
        c_host[i] = -1.0 + 2.0 * f
    end

    d_cold = JACC.array(c_host)
    d_cnew = JACC.array(Float64, vol)
    d_muold = JACC.array(Float64, vol)
    d_fold = JACC.array(Float64, vol)

    function step(t, report)
        JACC.parallel_for(range = vol, f = chemicalPotential,
                          args = (d_cold, d_muold, dx, dy, dz, gamma, e_AA, e_BB, e_AB), sync = false, shmem_size = 0)
        JACC.parallel_for(range = vol, f = localFreeEnergyFunctional,
                          args = (d_cold, d_fold, dx, dy, dz, gamma, e_AA, e_BB, e_AB), sync = false, shmem_size = 0)
        JACC.parallel_for(range = vol, f = cahnHilliard,
                          args = (d_cnew, d_cold, d_muold, D, dt, dx, dy, dz), sync = false, shmem_size = 0)
        if report
            copyto!(c_host, d_cnew)
            copyto!(mu_host, d_muold)
            copyto!(f_host, d_fold)
            println(ofile_c, t, ",", fmtg(integral(c_host)))
            println(ofile_mu, t, ",", fmtg(integral(mu_host)))
            println(ofile_f, t, ",", fmtg(integral(f_host)))
        end
        JACC.parallel_for(range = vol, f = Swap, args = (d_cnew, d_cold), sync = false, shmem_size = 0)
    end

    # JIT warm-up on scratch copies (the simulation state must not advance)
    let d_cold = JACC.array(c_host), d_cnew = JACC.array(Float64, vol)
        JACC.parallel_for(range = vol, f = chemicalPotential,
                          args = (d_cold, d_muold, dx, dy, dz, gamma, e_AA, e_BB, e_AB), sync = false, shmem_size = 0)
        JACC.parallel_for(range = vol, f = localFreeEnergyFunctional,
                          args = (d_cold, d_fold, dx, dy, dz, gamma, e_AA, e_BB, e_AB), sync = false, shmem_size = 0)
        JACC.parallel_for(range = vol, f = cahnHilliard,
                          args = (d_cnew, d_cold, d_muold, D, dt, dx, dy, dz), sync = false, shmem_size = 0)
        JACC.parallel_for(range = vol, f = Swap, args = (d_cnew, d_cold), sync = true, shmem_size = 0)
        fmtg(integral(c_host))
    end

    t = elapsed_ns() do
        for t in Int32(0):(t_f - Int32(1))
            step(t, t > 0 && t % (t_freq - Int32(1)) == 0)
        end
    end
    @printf("Kernel exeuction time on the GPU (%d iterations) = %.3f (s)\n", t_f, t * 1.0f-9)
    foreach(f -> f === devnull || close(f), (ofile_c, ofile_mu, ofile_f))
end

main(ARGS)
