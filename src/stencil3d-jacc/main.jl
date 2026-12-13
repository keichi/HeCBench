# stencil3d: 3D anisotropic diffusion stencil (face currents) in double precision.
# Ported from stencil3d-cuda (stencil3d-omp uses float; -cuda's double is followed).
# Usage: main.jl <grid dimension> <repeat>
# The CUDA kernel stages x-planes of a 16x16 tile in shared memory and passes the
# y/z face currents to the neighbouring thread through shared memory. Here one
# work item marches one (y, z) column through an x tile of XTILE cells, reads psi
# from global memory, carries the x face current in a register as the original
# does, and recomputes the y/z face currents of its lower neighbours (same
# arithmetic, so the same values the neighbouring thread would have passed).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BSIZE = 16
const XTILE = 20
const Real = Float64
const I1 = Int32(1)
const I2 = Int32(2)

# 0-based (x, y, z) -> 1-based linear index, z fastest
@inline lin(x, y, z, ny, nz) = z + nz * (y + ny * x) + Int32(1)

# y face current between (x, y, z) and (x, y+1, z); V0/V1/V2 are the x-1/x/x+1 planes
@inline function ycharge(psi, sY, x, y, z, nx, ny, nz)
    @inbounds begin
        xd = (-psi[lin(x - I1, y, z, ny, nz)] - psi[lin(x - I1, y + I1, z, ny, nz)] +
              psi[lin(x + I1, y, z, ny, nz)] + psi[lin(x + I1, y + I1, z, ny, nz)]) / 4.0
        yd = -psi[lin(x, y, z, ny, nz)] + psi[lin(x, y + I1, z, ny, nz)]
        zd = (-psi[lin(x, y, z - I1, ny, nz)] + psi[lin(x, y, z + I1, ny, nz)] -
              psi[lin(x, y + I1, z - I1, ny, nz)] + psi[lin(x, y + I1, z + I1, ny, nz)]) / 4.0
        v = nx * ny * nz
        s = lin(x, y + I1, z, ny, nz) + Int32(3) * v  # sigmaY = d_sigma + 3*vol
        return sY[s] * xd + sY[s + v] * yd + sY[s + I2 * v] * zd
    end
end

# z face current between (x, y, z) and (x, y, z+1)
@inline function zcharge(psi, sZ, x, y, z, nx, ny, nz)
    @inbounds begin
        xd = (-psi[lin(x - I1, y, z, ny, nz)] - psi[lin(x - I1, y, z + I1, ny, nz)] +
              psi[lin(x + I1, y, z, ny, nz)] + psi[lin(x + I1, y, z + I1, ny, nz)]) / 4.0
        yd = (-psi[lin(x, y - I1, z, ny, nz)] - psi[lin(x, y - I1, z + I1, ny, nz)] +
              psi[lin(x, y + I1, z, ny, nz)] + psi[lin(x, y + I1, z + I1, ny, nz)]) / 4.0
        zd = -psi[lin(x, y, z, ny, nz)] + psi[lin(x, y, z + I1, ny, nz)]
        v = nx * ny * nz
        s = lin(x, y, z + I1, ny, nz) + Int32(6) * v  # sigmaZ = d_sigma + 6*vol
        return sZ[s] * xd + sZ[s + v] * yd + sZ[s + I2 * v] * zd
    end
end

# x face current between (x, y, z) and (x+1, y, z)
@inline function xcharge(psi, sX, x, y, z, nx, ny, nz)
    @inbounds begin
        xd = -psi[lin(x, y, z, ny, nz)] + psi[lin(x + I1, y, z, ny, nz)]
        yd = (-psi[lin(x, y - I1, z, ny, nz)] + psi[lin(x, y + I1, z, ny, nz)] -
              psi[lin(x + I1, y - I1, z, ny, nz)] + psi[lin(x + I1, y + I1, z, ny, nz)]) / 4.0
        zd = (-psi[lin(x, y, z - I1, ny, nz)] + psi[lin(x, y, z + I1, ny, nz)] -
              psi[lin(x + I1, y, z - I1, ny, nz)] + psi[lin(x + I1, y, z + I1, ny, nz)]) / 4.0
        s = lin(x + I1, y, z, ny, nz)
        v = nx * ny * nz
        return sX[s] * xd + sX[s + v] * yd + sX[s + I2 * v] * zd
    end
end

# one work item per (x tile, y, z) interior column
@inline function stencil3d_kernel(i, psi, npsi, sX, sY, sZ, nx, ny, nz)
    t = (i - 1) % Int32
    w = nz - I2
    h = ny - I2
    z = t % w + I1
    t ÷= w
    y = t % h + I1
    bx = t ÷ h
    x0 = XTILE * bx                       # tile origin, as XTILE*blockIdx.x
    xl = min(x0 + Int32(XTILE), nx - I2)  # last interior x of the tile
    dV = 0.0 - xcharge(psi, sX, x0, y, z, nx, ny, nz)
    for x in x0 + I1:xl
        dV += ycharge(psi, sY, x, y, z, nx, ny, nz)
        dV -= ycharge(psi, sY, x, y - I1, z, nx, ny, nz)
        dV += zcharge(psi, sZ, x, y, z, nx, ny, nz)
        dV -= zcharge(psi, sZ, x, y, z - I1, nx, ny, nz)
        xc = xcharge(psi, sX, x, y, z, nx, ny, nz)
        dV += xc
        @inbounds npsi[lin(x, y, z, ny, nz)] = dV
        dV = -xc
    end
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <grid dimension> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    size = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    nx = ny = nz = size
    vol = Int(nx) * ny * nz
    @printf("Grid dimension: nx=%d ny=%d nz=%d\n", nx, ny, nz)

    h_Vm = Vector{Real}(undef, vol)
    for ii in 0:nx-1, jj in 0:ny-1, kk in 0:nz-1
        h_Vm[kk + nz * (jj + ny * ii) + 1] = (ii * (ny * nz) + jj * nz + kk) % 19
    end
    d_Vm = JACC.array(h_Vm)
    h_sigma = Real[i % 19 for i in 0:vol*9-1]
    d_sigma = JACC.array(h_sigma)
    d_dVm = JACC.zeros(Real, vol)

    bdimx = (nx - 2) ÷ XTILE + ((nx - 2) % XTILE == 0 ? 0 : 1)
    n = Int(bdimx) * (ny - 2) * (nz - 2)
    launch() = JACC.parallel_for(range = n, f = stencil3d_kernel,
                                 args = (d_Vm, d_dVm, d_sigma, d_sigma, d_sigma, nx, ny, nz),
                                 sync = false, shmem_size = 0)
    n > 0 && launch()  # JIT warm-up; the kernel is idempotent
    t = elapsed_ns() do
        for _ in 1:repeat
            n > 0 && launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    h_dVm = Array(d_dVm)
    if get(ENV, "OUTPUT", "") == "yes"  # the original's #ifdef DUMP
        for ii in 0:nx-1, jj in 0:ny-1, kk in 0:nz-1
            @printf("dVm (%d,%d,%d)=%e\n", ii, jj, kk, h_dVm[kk + nz * (jj + ny * ii) + 1])
        end
    end
end

main(ARGS)
