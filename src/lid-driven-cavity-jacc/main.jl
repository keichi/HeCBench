# lid-driven-cavity: 2D incompressible Navier-Stokes in a lid-driven cavity
# (finite differences, red-black SOR pressure solve), double precision.
# Ported from lid-driven-cavity-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM = Int32(512)
const NUM_2 = NUM >> 1
const BLOCK_SIZE = Int32(128)
const Real = Float64
const ZERO = 0.0
const ONE = 1.0
const TWO = 2.0
const FOUR = 4.0
const SMALL = 1.0e-10
const Re_num = 1000.0
const omega = 1.7
const mix_param = 0.9
const tau = 0.5
const gx = 0.0
const gy = 0.0
const xLength = 1.0
const yLength = 1.0
const dx = xLength / NUM
const dy = yLength / NUM

# u(I, J), F(I, J), ... and pres_red(I, J), pres_black(I, J) of the original (0-based)
@inline at(I, J) = I * (NUM + Int32(2)) + J + Int32(1)
@inline pat(I, J) = I * (NUM_2 + Int32(2)) + J + Int32(1)

function set_BCs_body(u, v, ind)
    @inbounds begin
        u[at(0, ind)] = ZERO
        v[at(0, ind)] = -v[at(1, ind)]
        u[at(NUM, ind)] = ZERO
        v[at(NUM + 1, ind)] = -v[at(NUM, ind)]
        u[at(ind, 0)] = -u[at(ind, 1)]
        v[at(ind, 0)] = ZERO
        u[at(ind, NUM + 1)] = TWO - u[at(ind, NUM)]
        v[at(ind, NUM)] = ZERO
        if ind == NUM
            u[at(0, 0)] = ZERO
            v[at(0, 0)] = -v[at(1, 0)]
            u[at(0, NUM + 1)] = ZERO
            v[at(0, NUM + 1)] = -v[at(1, NUM + 1)]
            u[at(NUM, 0)] = ZERO
            v[at(NUM + 1, 0)] = -v[at(NUM, 0)]
            u[at(NUM, NUM + 1)] = ZERO
            v[at(NUM + 1, NUM + 1)] = -v[at(NUM, NUM + 1)]
            u[at(0, 0)] = -u[at(0, 1)]
            v[at(0, 0)] = ZERO
            u[at(NUM + 1, 0)] = -u[at(NUM + 1, 1)]
            v[at(NUM + 1, 0)] = ZERO
            u[at(0, NUM + 1)] = TWO - u[at(0, NUM)]
            v[at(0, NUM)] = ZERO
            u[at(NUM + 1, NUM + 1)] = TWO - u[at(NUM + 1, NUM)]
            v[at(ind, NUM + 1)] = ZERO
        end
    end
    return nothing
end

function set_BCs_host(u, v)
    for ind in Int32(0):(NUM + Int32(1))
        set_BCs_body(u, v, ind)
    end
end

@inline set_BCs(i, u, v) = set_BCs_body(u, v, i % Int32)

# 2D grids of the original: row = blockIdx.x * 128 + threadIdx.x + 1 (fast),
# col = blockIdx.y + 1; W rows per column.
@inline function rowcol(i, W::Int32)
    c, r = divrem((i - 1) % Int32, W)
    return r + Int32(1), c + Int32(1)
end

@inline function calculate_F(i, dt::Real, u, v, F)
    row, col = rowcol(i, NUM)
    @inbounds if col == NUM
        F[at(0, row)] = u[at(0, row)]
        F[at(NUM, row)] = u[at(NUM, row)]
    else
        u_ij = u[at(col, row)]
        u_ip1j = u[at(col + 1, row)]
        u_ijp1 = u[at(col, row + 1)]
        u_im1j = u[at(col - 1, row)]
        u_ijm1 = u[at(col, row - 1)]
        v_ij = v[at(col, row)]
        v_ip1j = v[at(col + 1, row)]
        v_ijm1 = v[at(col, row - 1)]
        v_ip1jm1 = v[at(col + 1, row - 1)]
        du2dx = (((u_ij + u_ip1j) * (u_ij + u_ip1j) - (u_im1j + u_ij) * (u_im1j + u_ij))
                 + mix_param * (abs(u_ij + u_ip1j) * (u_ij - u_ip1j)
                                - abs(u_im1j + u_ij) * (u_im1j - u_ij))) / (FOUR * dx)
        duvdy = ((v_ij + v_ip1j) * (u_ij + u_ijp1) - (v_ijm1 + v_ip1jm1) * (u_ijm1 + u_ij)
                 + mix_param * (abs(v_ij + v_ip1j) * (u_ij - u_ijp1)
                                - abs(v_ijm1 + v_ip1jm1) * (u_ijm1 - u_ij))) / (FOUR * dy)
        d2udx2 = (u_ip1j - (TWO * u_ij) + u_im1j) / (dx * dx)
        d2udy2 = (u_ijp1 - (TWO * u_ij) + u_ijm1) / (dy * dy)
        F[at(col, row)] = muladd(dt, ((d2udx2 + d2udy2) / Re_num) - du2dx - duvdy + gx, u_ij)
    end
    return nothing
end

@inline function calculate_G(i, dt::Real, u, v, G)
    row, col = rowcol(i, NUM)
    @inbounds if row == NUM
        G[at(col, 0)] = v[at(col, 0)]
        G[at(col, NUM)] = v[at(col, NUM)]
    else
        u_ij = u[at(col, row)]
        u_ijp1 = u[at(col, row + 1)]
        u_im1j = u[at(col - 1, row)]
        u_im1jp1 = u[at(col - 1, row + 1)]
        v_ij = v[at(col, row)]
        v_ijp1 = v[at(col, row + 1)]
        v_ip1j = v[at(col + 1, row)]
        v_ijm1 = v[at(col, row - 1)]
        v_im1j = v[at(col - 1, row)]
        dv2dy = ((v_ij + v_ijp1) * (v_ij + v_ijp1) - (v_ijm1 + v_ij) * (v_ijm1 + v_ij)
                 + mix_param * (abs(v_ij + v_ijp1) * (v_ij - v_ijp1)
                                - abs(v_ijm1 + v_ij) * (v_ijm1 - v_ij))) / (FOUR * dy)
        duvdx = ((u_ij + u_ijp1) * (v_ij + v_ip1j) - (u_im1j + u_im1jp1) * (v_im1j + v_ij)
                 + mix_param * (abs(u_ij + u_ijp1) * (v_ij - v_ip1j)
                                - abs(u_im1j + u_im1jp1) * (v_im1j - v_ij))) / (FOUR * dx)
        d2vdx2 = (v_ip1j - (TWO * v_ij) + v_im1j) / (dx * dx)
        d2vdy2 = (v_ijp1 - (TWO * v_ij) + v_ijm1) / (dy * dy)
        G[at(col, row)] = muladd(dt, ((d2vdx2 + d2vdy2) / Re_num) - dv2dy - duvdx + gy, v_ij)
    end
    return nothing
end

# The original's sum_pressure, calc_residual, calculate_u and calculate_v
# reduce each 128-thread block in __shared__ memory (tree order) and write
# one partial per block, which the host then combines. Without
# block-shared memory these kernels write one value per work item to
# `scratch`, and a second launch (block_sum / block_max, one work item per
# original block) combines each block's 128 values in order into the same
# per-block array. The sums change order (the check is a tolerance).
@inline function sum_pressure(i, pres_red, pres_black, scratch)
    row, col = rowcol(i, NUM_2)
    @inbounds pres_r = pres_red[pat(col, row)]
    @inbounds pres_b = pres_black[pat(col, row)]
    @inbounds scratch[i] = (pres_r * pres_r) + (pres_b * pres_b)
    return nothing
end

# out[blockIdx.y + gridDim.y * blockIdx.x] of the original (gridDim.y = NUM)
@inline function block_reduce(b, op, scratch, out)
    c, bx = divrem((b - 1) % Int32, NUM)
    base = c * NUM_2 + bx * BLOCK_SIZE
    @inbounds s = scratch[base + Int32(1)]
    for t in Int32(2):BLOCK_SIZE
        @inbounds s = op(s, scratch[base + t])
    end
    @inbounds out[b] = s
    return nothing
end
@inline block_sum(b, scratch, out) = block_reduce(b, +, scratch, out)
@inline block_max(b, scratch, out) = block_reduce(b, max, scratch, out)  # fmax; no NaNs here

@inline function set_horz_pres_BCs(i, pres_red, pres_black)
    col = (i % Int32) * Int32(2) - Int32(1)
    @inbounds begin
        pres_black[pat(col, 0)] = pres_red[pat(col, 1)]
        pres_red[pat(col + 1, 0)] = pres_black[pat(col + 1, 1)]
        pres_red[pat(col, NUM_2 + 1)] = pres_black[pat(col, NUM_2)]
        pres_black[pat(col + 1, NUM_2 + 1)] = pres_red[pat(col + 1, NUM_2)]
    end
    return nothing
end

@inline function set_vert_pres_BCs(i, pres_red, pres_black)
    row = i % Int32
    @inbounds begin
        pres_black[pat(0, row)] = pres_red[pat(1, row)]
        pres_red[pat(0, row)] = pres_black[pat(1, row)]
        pres_black[pat(NUM + 1, row)] = pres_red[pat(NUM, row)]
        pres_red[pat(NUM + 1, row)] = pres_black[pat(NUM, row)]
    end
    return nothing
end

# red (odd = 0) and black (odd = 1) points of the SOR sweep and residual
@inline function sor_terms(dt, F, G, p_own, p_other, col, row, odd)
    sh = (col + odd) & Int32(1)      # (col & 1) for red, ((col + 1) & 1) for black
    sh2 = (col + odd + Int32(1)) & Int32(1)
    @inbounds begin
        p_ij = p_own[pat(col, row)]
        p_im1j = p_other[pat(col - 1, row)]
        p_ip1j = p_other[pat(col + 1, row)]
        p_ijm1 = p_other[pat(col, row - sh)]
        p_ijp1 = p_other[pat(col, row + sh2)]
        k = (Int32(2) * row) - sh
        rhs = (((F[at(col, k)] - F[at(col - 1, k)]) / dx)
               + ((G[at(col, k)] - G[at(col, k - 1)]) / dy)) / dt
    end
    return p_ij, p_im1j, p_ip1j, p_ijm1, p_ijp1, rhs
end

@inline function sor_kernel(i, dt::Real, F, G, p_other, p_own, odd::Int32)
    row, col = rowcol(i, NUM_2)
    p_ij, p_im1j, p_ip1j, p_ijm1, p_ijp1, rhs = sor_terms(dt, F, G, p_own, p_other, col, row, odd)
    @inbounds p_own[pat(col, row)] = muladd(p_ij, ONE - omega, omega *
        (((p_ip1j + p_im1j) / (dx * dx)) + ((p_ijp1 + p_ijm1) / (dy * dy)) - rhs) / ((TWO / (dx * dx)) + (TWO / (dy * dy))))
    return nothing
end
@inline red_kernel(i, dt, F, G, pres_black, pres_red) = sor_kernel(i, dt, F, G, pres_black, pres_red, Int32(0))
@inline black_kernel(i, dt, F, G, pres_red, pres_black) = sor_kernel(i, dt, F, G, pres_red, pres_black, Int32(1))

@inline function calc_residual(i, dt::Real, F, G, pres_red, pres_black, scratch)
    row, col = rowcol(i, NUM_2)
    p_ij, p_im1j, p_ip1j, p_ijm1, p_ijp1, rhs = sor_terms(dt, F, G, pres_red, pres_black, col, row, Int32(0))
    res = ((p_ip1j - (TWO * p_ij) + p_im1j) / (dx * dx)) + ((p_ijp1 - (TWO * p_ij) + p_ijm1) / (dy * dy)) - rhs
    p_ij, p_im1j, p_ip1j, p_ijm1, p_ijp1, rhs = sor_terms(dt, F, G, pres_black, pres_red, col, row, Int32(1))
    res2 = ((p_ip1j - (TWO * p_ij) + p_im1j) / (dx * dx)) + ((p_ijp1 - (TWO * p_ij) + p_ijm1) / (dy * dy)) - rhs
    @inbounds scratch[i] = muladd(res, res, res2 * res2)
    return nothing
end

@inline function calculate_u(i, dt::Real, F, pres_red, pres_black, u, scratch)
    row, col = rowcol(i, NUM_2)
    @inbounds if col != NUM
        p_ij = pres_red[pat(col, row)]
        p_ip1j = pres_black[pat(col + 1, row)]
        new_u = F[at(col, (2 * row) - (col & 1))] - (dt * (p_ip1j - p_ij) / dx)
        u[at(col, (2 * row) - (col & 1))] = new_u
        p_ij = pres_black[pat(col, row)]
        p_ip1j = pres_red[pat(col + 1, row)]
        new_u2 = F[at(col, (2 * row) - ((col + 1) & 1))] - (dt * (p_ip1j - p_ij) / dx)
        u[at(col, (2 * row) - ((col + 1) & 1))] = new_u2
        new_u = max(abs(new_u), abs(new_u2))
        if (2 * row) == NUM
            new_u = max(new_u, abs(u[at(col, NUM + 1)]))
        end
    else
        new_u = max(abs(u[at(NUM, 2 * row)]), abs(u[at(0, 2 * row)]))
        new_u = max(abs(u[at(NUM, (2 * row) - 1)]), new_u)
        new_u = max(abs(u[at(0, (2 * row) - 1)]), new_u)
        new_u = max(abs(u[at(NUM + 1, 2 * row)]), new_u)
        new_u = max(abs(u[at(NUM + 1, (2 * row) - 1)]), new_u)
    end
    @inbounds scratch[i] = new_u
    return nothing
end

@inline function calculate_v(i, dt::Real, G, pres_red, pres_black, v, scratch)
    row, col = rowcol(i, NUM_2)
    @inbounds if row != NUM_2
        p_ij = pres_red[pat(col, row)]
        p_ijp1 = pres_black[pat(col, row + ((col + 1) & 1))]
        new_v = G[at(col, (2 * row) - (col & 1))] - (dt * (p_ijp1 - p_ij) / dy)
        v[at(col, (2 * row) - (col & 1))] = new_v
        p_ij = pres_black[pat(col, row)]
        p_ijp1 = pres_red[pat(col, row + (col & 1))]
        new_v2 = G[at(col, (2 * row) - ((col + 1) & 1))] - (dt * (p_ijp1 - p_ij) / dy)
        v[at(col, (2 * row) - ((col + 1) & 1))] = new_v2
        new_v = max(abs(new_v), abs(new_v2))
        if col == NUM
            new_v = max(new_v, abs(v[at(NUM + 1, 2 * row)]))
        end
    else
        if (col & 1) == 1
            p_ij = pres_red[pat(col, row)]
            p_ijp1 = pres_black[pat(col, row + ((col + 1) & 1))]
            new_v = G[at(col, (2 * row) - (col & 1))] - (dt * (p_ijp1 - p_ij) / dy)
            v[at(col, (2 * row) - (col & 1))] = new_v
        else
            p_ij = pres_black[pat(col, row)]
            p_ijp1 = pres_red[pat(col, row + (col & 1))]
            new_v = G[at(col, (2 * row) - ((col + 1) & 1))] - (dt * (p_ijp1 - p_ij) / dy)
            v[at(col, (2 * row) - ((col + 1) & 1))] = new_v
        end
        new_v = abs(new_v)
        new_v = max(abs(v[at(col, NUM)]), new_v)
        new_v = max(abs(v[at(col, 0)]), new_v)
        new_v = max(abs(v[at(col, NUM + 1)]), new_v)
    end
    @inbounds scratch[i] = new_v
    return nothing
end

# reference.h: host check of the last time step (0-based indices as in the original)
function verify_last_step(num, dx, dy, dt, Re_num, mix_param, gx, gy, tol,
                          u0, v0, pr0, pb0, F, G, pr, pb, u, v)
    T = Float64
    num_2 = num ÷ 2
    at(i, j) = i * (num + 2) + j + 1
    pat(i, j) = i * (num_2 + 2) + j + 1
    rtol = 1e-10  # device code may contract multiply-adds and divide differently
    errors = 0
    function check(name, i, j, dev, ref)
        err = abs(dev - ref)
        if !(err <= rtol * (1 + abs(ref)))
            errors < 10 && @printf("%s(%d, %d): %e (device) != %e (host)\n", name, i, j, dev, ref)
            errors += 1
        end
    end
    for col in 1:num, row in 1:num
        if col == num
            check("F", 0, row, F[at(0, row)], u0[at(0, row)])
            check("F", num, row, F[at(num, row)], u0[at(num, row)])
        else
            u_ij = u0[at(col, row)]
            u_ip1j = u0[at(col + 1, row)]
            u_ijp1 = u0[at(col, row + 1)]
            u_im1j = u0[at(col - 1, row)]
            u_ijm1 = u0[at(col, row - 1)]
            v_ij = v0[at(col, row)]
            v_ip1j = v0[at(col + 1, row)]
            v_ijm1 = v0[at(col, row - 1)]
            v_ip1jm1 = v0[at(col + 1, row - 1)]
            du2dx = (((u_ij + u_ip1j) * (u_ij + u_ip1j) - (u_im1j + u_ij) * (u_im1j + u_ij))
                     + mix_param * (abs(u_ij + u_ip1j) * (u_ij - u_ip1j)
                                    - abs(u_im1j + u_ij) * (u_im1j - u_ij))) / (4 * dx)
            duvdy = ((v_ij + v_ip1j) * (u_ij + u_ijp1) - (v_ijm1 + v_ip1jm1) * (u_ijm1 + u_ij)
                     + mix_param * (abs(v_ij + v_ip1j) * (u_ij - u_ijp1)
                                    - abs(v_ijm1 + v_ip1jm1) * (u_ijm1 - u_ij))) / (4 * dy)
            d2udx2 = (u_ip1j - (2 * u_ij) + u_im1j) / (dx * dx)
            d2udy2 = (u_ijp1 - (2 * u_ij) + u_ijm1) / (dy * dy)
            ref = u_ij + dt * (((d2udx2 + d2udy2) / Re_num) - du2dx - duvdy + gx)
            check("F", col, row, F[at(col, row)], ref)
        end
        if row == num
            check("G", col, 0, G[at(col, 0)], v0[at(col, 0)])
            check("G", col, num, G[at(col, num)], v0[at(col, num)])
        else
            u_ij = u0[at(col, row)]
            u_ijp1 = u0[at(col, row + 1)]
            u_im1j = u0[at(col - 1, row)]
            u_im1jp1 = u0[at(col - 1, row + 1)]
            v_ij = v0[at(col, row)]
            v_ijp1 = v0[at(col, row + 1)]
            v_ip1j = v0[at(col + 1, row)]
            v_ijm1 = v0[at(col, row - 1)]
            v_im1j = v0[at(col - 1, row)]
            dv2dy = ((v_ij + v_ijp1) * (v_ij + v_ijp1) - (v_ijm1 + v_ij) * (v_ijm1 + v_ij)
                     + mix_param * (abs(v_ij + v_ijp1) * (v_ij - v_ijp1)
                                    - abs(v_ijm1 + v_ij) * (v_ijm1 - v_ij))) / (4 * dy)
            duvdx = ((u_ij + u_ijp1) * (v_ij + v_ip1j) - (u_im1j + u_im1jp1) * (v_im1j + v_ij)
                     + mix_param * (abs(u_ij + u_ijp1) * (v_ij - v_ip1j)
                                    - abs(u_im1j + u_im1jp1) * (v_im1j - v_ij))) / (4 * dx)
            d2vdx2 = (v_ip1j - (2 * v_ij) + v_im1j) / (dx * dx)
            d2vdy2 = (v_ijp1 - (2 * v_ij) + v_ijm1) / (dy * dy)
            ref = v_ij + dt * (((d2vdx2 + d2vdy2) / Re_num) - dv2dy - duvdx + gy)
            check("G", col, row, G[at(col, row)], ref)
        end
    end
    # Pressure residual, with the ghost cells of the final pressure arrays
    p0_sum = 0.0
    res_sum = 0.0
    for col in 1:num, row in 1:num_2
        p0_sum += pr0[pat(col, row)] * pr0[pat(col, row)] + pb0[pat(col, row)] * pb0[pat(col, row)]
        k = (2 * row) - (col & 1)  # red point
        p_ij = pr[pat(col, row)]
        p_im1j = pb[pat(col - 1, row)]
        p_ip1j = pb[pat(col + 1, row)]
        p_ijm1 = pb[pat(col, row - (col & 1))]
        p_ijp1 = pb[pat(col, row + ((col + 1) & 1))]
        rhs = (((F[at(col, k)] - F[at(col - 1, k)]) / dx) + ((G[at(col, k)] - G[at(col, k - 1)]) / dy)) / dt
        res = ((p_ip1j - (2 * p_ij) + p_im1j) / (dx * dx)) + ((p_ijp1 - (2 * p_ij) + p_ijm1) / (dy * dy)) - rhs
        k = (2 * row) - ((col + 1) & 1)  # black point
        p_ij = pb[pat(col, row)]
        p_im1j = pr[pat(col - 1, row)]
        p_ip1j = pr[pat(col + 1, row)]
        p_ijm1 = pr[pat(col, row - ((col + 1) & 1))]
        p_ijp1 = pr[pat(col, row + (col & 1))]
        rhs = (((F[at(col, k)] - F[at(col - 1, k)]) / dx) + ((G[at(col, k)] - G[at(col, k - 1)]) / dy)) / dt
        res2 = ((p_ip1j - (2 * p_ij) + p_im1j) / (dx * dx)) + ((p_ijp1 - (2 * p_ij) + p_ijm1) / (dy * dy)) - rhs
        res_sum += res * res + res2 * res2
    end
    p0_norm = sqrt(p0_sum / (Float64(num) * num))
    p0_norm < 0.0001 && (p0_norm = 1.0)
    norm_L2 = sqrt(res_sum / (Float64(num) * num)) / p0_norm
    rslack = 1e-6  # the device sums the residual in a different order
    if !(norm_L2 < tol * (1.0 + rslack))
        @printf("Pressure residual %e exceeds the tolerance %e\n", norm_L2, tol)
        errors += 1
    end
    # Pressure boundary conditions (set before the last sweep, so they lag slightly)
    gtol = 1e-6 * (1.0 + p0_norm)
    function check_ghost(name, i, j, ghost, interior)
        if !(abs(ghost - interior) <= gtol)
            errors < 10 && @printf("%s ghost (%d, %d): %e != %e\n", name, i, j, ghost, interior)
            errors += 1
        end
    end
    for col in 1:2:(num - 1)
        check_ghost("pres_black", col, 0, pb[pat(col, 0)], pr[pat(col, 1)])
        check_ghost("pres_red", col + 1, 0, pr[pat(col + 1, 0)], pb[pat(col + 1, 1)])
        check_ghost("pres_red", col, num_2 + 1, pr[pat(col, num_2 + 1)], pb[pat(col, num_2)])
        check_ghost("pres_black", col + 1, num_2 + 1, pb[pat(col + 1, num_2 + 1)], pr[pat(col + 1, num_2)])
    end
    for row in 1:num_2
        check_ghost("pres_black", 0, row, pb[pat(0, row)], pr[pat(1, row)])
        check_ghost("pres_red", 0, row, pr[pat(0, row)], pb[pat(1, row)])
        check_ghost("pres_black", num + 1, row, pb[pat(num + 1, row)], pr[pat(num, row)])
        check_ghost("pres_red", num + 1, row, pr[pat(num + 1, row)], pb[pat(num, row)])
    end
    # u and v
    uh = copy(u0)
    vh = copy(v0)
    for col in 1:num, row in 1:num_2
        kr = (2 * row) - (col & 1)
        kb = (2 * row) - ((col + 1) & 1)
        if col != num
            uh[at(col, kr)] = F[at(col, kr)] - (dt * (pb[pat(col + 1, row)] - pr[pat(col, row)]) / dx)
            uh[at(col, kb)] = F[at(col, kb)] - (dt * (pr[pat(col + 1, row)] - pb[pat(col, row)]) / dx)
        end
        if row != num_2
            vh[at(col, kr)] = G[at(col, kr)] - (dt * (pb[pat(col, row + ((col + 1) & 1))] - pr[pat(col, row)]) / dy)
            vh[at(col, kb)] = G[at(col, kb)] - (dt * (pr[pat(col, row + (col & 1))] - pb[pat(col, row)]) / dy)
        elseif (col & 1) == 1
            vh[at(col, kr)] = G[at(col, kr)] - (dt * (pb[pat(col, row + ((col + 1) & 1))] - pr[pat(col, row)]) / dy)
        else
            vh[at(col, kb)] = G[at(col, kb)] - (dt * (pr[pat(col, row + (col & 1))] - pb[pat(col, row)]) / dy)
        end
    end
    # velocity boundary conditions (the original's ind loop runs 1 .. num here)
    for ind in 1:num
        set_BCs_body(uh, vh, Int32(ind))
    end
    for i in 0:(num + 1), j in 0:(num + 1)
        check("u", i, j, u[at(i, j)], uh[at(i, j)])
        check("v", i, j, v[at(i, j)], vh[at(i, j)])
    end
    return errors == 0
end

function main(args)
    it_max = 1000000
    tol = 0.001
    time_start = 0.0
    time_end = 0.001
    dt = 0.02
    size = (NUM + 2) * (NUM + 2)
    size_pres = ((NUM ÷ 2) + 2) * (NUM + 2)
    F = zeros(Real, size)
    u = zeros(Real, size)
    G = zeros(Real, size)
    v = zeros(Real, size)
    pres_red = zeros(Real, size_pres)
    pres_black = zeros(Real, size_pres)
    @printf("Problem size: %d x %d \n", NUM, NUM)

    n_pr = Int(NUM_2 * NUM)       # work items of the grid_pr kernels
    n_F = Int(NUM * NUM)
    size_res = Int(NUM ÷ (2 * BLOCK_SIZE) * NUM)  # blocks of grid_pr
    size_max = size_res

    set_BCs_host(u, v)
    max_u = SMALL
    max_v = SMALL
    for col in 0:(NUM + 1), row in 1:(NUM + 1)
        max_u = max(max_u, abs(u[at(col, row)]))
    end
    for col in 1:(NUM + 1), row in 0:(NUM + 1)
        max_v = max(max_v, abs(v[at(col, row)]))
    end

    u_d = JACC.array(u)
    F_d = JACC.array(F)
    v_d = JACC.array(v)
    G_d = JACC.array(G)
    pres_red_d = JACC.array(pres_red)
    pres_black_d = JACC.array(pres_black)
    pres_sum_d = JACC.zeros(Real, size_res)
    res_d = JACC.zeros(Real, size_res)
    max_u_d = JACC.zeros(Real, size_max)
    max_v_d = JACC.zeros(Real, size_max)
    scratch_d = JACC.zeros(Real, n_pr)
    u0_d = JACC.zeros(Real, size)
    v0_d = JACC.zeros(Real, size)
    pres_red0_d = JACC.zeros(Real, size_pres)
    pres_black0_d = JACC.zeros(Real, size_pres)
    pres_sum = zeros(Real, size_res)
    res = zeros(Real, size_res)
    max_u_arr = zeros(Real, size_max)
    max_v_arr = zeros(Real, size_max)

    pfor(f, n, args...) = JACC.parallel_for(range = n, f = f, args = args, sync = false,
                                            threads = Int(BLOCK_SIZE), shmem_size = 0)

    # JIT warm-up of every kernel on scratch copies
    let u = copy(u_d), v = copy(v_d), F = copy(F_d), G = copy(G_d), pr = copy(pres_red_d), pb = copy(pres_black_d)
        pfor(calculate_F, n_F, dt, u, v, F)
        pfor(calculate_G, n_F, dt, u, v, G)
        pfor(sum_pressure, n_pr, pr, pb, scratch_d)
        pfor(block_sum, size_res, scratch_d, pres_sum_d)
        pfor(set_horz_pres_BCs, Int(NUM_2), pr, pb)
        pfor(set_vert_pres_BCs, Int(NUM_2), pr, pb)
        pfor(red_kernel, n_pr, dt, F, G, pb, pr)
        pfor(black_kernel, n_pr, dt, F, G, pr, pb)
        pfor(calc_residual, n_pr, dt, F, G, pr, pb, scratch_d)
        pfor(calculate_u, n_pr, dt, F, pr, pb, u, scratch_d)
        pfor(block_max, size_max, scratch_d, max_u_d)
        pfor(calculate_v, n_pr, dt, G, pr, pb, v, scratch_d)
        pfor(set_BCs, Int(NUM), u, v)
        JACC.synchronize()
    end

    time = time_start
    dt_Re = 0.5 * Re_num / ((1.0 / (dx * dx)) + (1.0 / (dy * dy)))
    JACC.synchronize()
    start = time_ns()
    while time < time_end
        dt = min((dx / max_u), (dy / max_v))
        dt = tau * min(dt_Re, dt)
        if (time + dt) >= time_end
            dt = time_end - time
            copyto!(u0_d, u_d)
            copyto!(v0_d, v_d)
            copyto!(pres_red0_d, pres_red_d)
            copyto!(pres_black0_d, pres_black_d)
        end
        pfor(calculate_F, n_F, dt, u_d, v_d, F_d)
        pfor(calculate_G, n_F, dt, u_d, v_d, G_d)
        pfor(sum_pressure, n_pr, pres_red_d, pres_black_d, scratch_d)
        pfor(block_sum, size_res, scratch_d, pres_sum_d)
        copyto!(pres_sum, pres_sum_d)
        p0_norm = ZERO
        for i in 1:size_res
            p0_norm += pres_sum[i]
        end
        p0_norm = sqrt(p0_norm / Real(NUM * NUM))
        if p0_norm < 0.0001
            p0_norm = 1.0
        end
        norm_L2 = ZERO
        iter = 1
        while iter <= it_max
            pfor(set_horz_pres_BCs, Int(NUM_2), pres_red_d, pres_black_d)
            pfor(set_vert_pres_BCs, Int(NUM_2), pres_red_d, pres_black_d)
            pfor(red_kernel, n_pr, dt, F_d, G_d, pres_black_d, pres_red_d)
            pfor(black_kernel, n_pr, dt, F_d, G_d, pres_red_d, pres_black_d)
            pfor(calc_residual, n_pr, dt, F_d, G_d, pres_red_d, pres_black_d, scratch_d)
            pfor(block_sum, size_res, scratch_d, res_d)
            copyto!(res, res_d)
            norm_L2 = ZERO
            for i in 1:size_res
                norm_L2 += res[i]
            end
            norm_L2 = sqrt(norm_L2 / Real(NUM * NUM)) / p0_norm
            norm_L2 < tol && break
            iter += 1
        end
        @printf("Time = %f, delt = %e, iter = %i, res = %e\n", time + dt, dt, iter, norm_L2)

        pfor(calculate_u, n_pr, dt, F_d, pres_red_d, pres_black_d, u_d, scratch_d)
        pfor(block_max, size_max, scratch_d, max_u_d)
        copyto!(max_u_arr, max_u_d)
        pfor(calculate_v, n_pr, dt, G_d, pres_red_d, pres_black_d, v_d, scratch_d)
        pfor(block_max, size_max, scratch_d, max_v_d)
        copyto!(max_v_arr, max_v_d)
        max_v = SMALL
        max_u = SMALL
        for i in 1:size_max
            max_u = max(max_u, max_u_arr[i])
            max_v = max(max_v, max_v_arr[i])
        end
        pfor(set_BCs, Int(NUM), u_d, v_d)
        time += dt
    end
    JACC.synchronize()
    elapsed_time = time_ns() - start
    @printf("\nTotal execution time of the iteration loop: %f (s)\n", elapsed_time * 1e-9)

    u, v = Array(u_d), Array(v_d)
    pres_red, pres_black = Array(pres_red_d), Array(pres_black_d)
    F, G = Array(F_d), Array(G_d)
    u0, v0 = Array(u0_d), Array(v0_d)
    pres_red0, pres_black0 = Array(pres_red0_d), Array(pres_black0_d)
    ok = verify_last_step(Int(NUM), dx, dy, dt, Re_num, mix_param, gx, gy, tol,
                          u0, v0, pres_red0, pres_black0, F, G, pres_red, pres_black, u, v)
    println(ok ? "PASS" : "FAIL")

    # the original indexes u and v with a stride of NUM here (not NUM + 2)
    open("velocity_gpu.dat", "w") do pfile
        print(pfile, "#x\ty\tu\tv\n")
        for row in 0:(NUM - 1), col in 0:(NUM - 1)
            u_ij = u[(col * NUM) + row + 1]
            u_im1j = col == 0 ? 0.0 : u[(col - 1) * NUM + row + 1]
            u_ij = (u_ij + u_im1j) / 2.0
            v_ij = v[(col * NUM) + row + 1]
            v_ijm1 = row == 0 ? 0.0 : v[(col * NUM) + row]
            v_ij = (v_ij + v_ijm1) / 2.0
            @printf(pfile, "%f\t%f\t%f\t%f\n", (Real(col) + 0.5) * dx, (Real(row) + 0.5) * dy, u_ij, v_ij)
        end
    end
    exit(ok ? 0 : 1)
end

main(ARGS)
