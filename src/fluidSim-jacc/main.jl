# fluidSim: 2D lattice-Boltzmann (D2Q9) fluid simulation on a 256 x 256 grid.
# Ported from fluidSim-cuda. Usage: julia --project=../jacc-common main.jl <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GROUP_SIZE = 256
const EPISON = 1e-3

# Directions and weights
const e = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0),
           (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
const w = (4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0)

# Calculates equivalent distribution (host computefEq and device ced)
@inline function ced(rho, weight, dx, dy, ux, uy)
    u2 = (ux * ux) + (uy * uy)
    eu = (dx * ux) + (dy * uy)
    return rho * weight * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2)
end

@inline dot4(a1, a2, a3, a4, b) = (a1 * b[1] + a2 * b[2]) + (a3 * b[3] + a4 * b[4])

# fma8(width, newPos(idy, dirY), newPos(idx, dirX)) for direction k
@inline newpos(x, y, W, dirX, dirY, k) =
    @inbounds (y + unsafe_trunc(Int32, dirY[k])) * W + (x + unsafe_trunc(Int32, dirX[k]))

# The original launches grid (256, 1) x block (1, 256): idx = blockIdx.x,
# idy = threadIdx.y; consecutive items are consecutive in y, as there.
# The double4 arrays are flat Float64 arrays (4 per cell).
@inline function lbm(i, if0, of0, if1234, of1234, if5678, of5678, type, dirX, dirY, weight, omega, width, height)
    t = (i - 1) % UInt32
    idy = t % UInt32(GROUP_SIZE)
    idx = t ÷ UInt32(GROUP_SIZE)
    pos = idx + width * idy
    p4 = pos * UInt32(4)

    @inbounds begin
        f0 = if0[pos+1]
        f1 = if1234[p4+1]; f2 = if1234[p4+2]; f3 = if1234[p4+3]; f4 = if1234[p4+4]
        f5 = if5678[p4+1]; f6 = if5678[p4+2]; f7 = if5678[p4+3]; f8 = if5678[p4+4]
        boundary = type[pos+1]
    end

    if boundary
        e0 = f0
        # swap directions: xyzw = zwxy
        e1 = f3; e2 = f4; e3 = f1; e4 = f2
        e5 = f7; e6 = f8; e7 = f5; e8 = f6
    else
        t1 = f1 + f5; t2 = f2 + f6; t3 = f3 + f7; t4 = f4 + f8
        rho = f0 + t1 + t2 + t3 + t4
        ux = (dot4(f1, f2, f3, f4, (dirX[1], dirX[2], dirX[3], dirX[4])) +
              dot4(f5, f6, f7, f8, (dirX[5], dirX[6], dirX[7], dirX[8]))) / rho
        uy = (dot4(f1, f2, f3, f4, (dirY[1], dirY[2], dirY[3], dirY[4])) +
              dot4(f5, f6, f7, f8, (dirY[5], dirY[6], dirY[7], dirY[8]))) / rho
        @inbounds begin
            e0 = ced(rho, weight[1], 0.0, 0.0, ux, uy)
            e1 = ced(rho, weight[2], dirX[1], dirY[1], ux, uy)
            e2 = ced(rho, weight[3], dirX[2], dirY[2], ux, uy)
            e3 = ced(rho, weight[4], dirX[3], dirY[3], ux, uy)
            e4 = ced(rho, weight[5], dirX[4], dirY[4], ux, uy)
            e5 = ced(rho, weight[6], dirX[5], dirY[5], ux, uy)
            e6 = ced(rho, weight[7], dirX[6], dirY[6], ux, uy)
            e7 = ced(rho, weight[8], dirX[7], dirY[7], ux, uy)
            e8 = ced(rho, weight[9], dirX[8], dirY[8], ux, uy)
        end
        om = 1.0 - omega
        e0 = om * f0 + omega * e0
        e1 = om * f1 + omega * e1; e2 = om * f2 + omega * e2
        e3 = om * f3 + omega * e3; e4 = om * f4 + omega * e4
        e5 = om * f5 + omega * e5; e6 = om * f6 + omega * e6
        e7 = om * f7 + omega * e7; e8 = om * f8 + omega * e8
    end

    # Propagate (interior cells only)
    if idx > 0x0 && idx < width - 0x1 && idy > 0x0 && idy < height - 0x1
        x = reinterpret(Int32, idx); y = reinterpret(Int32, idy); W = reinterpret(Int32, width)
        @inbounds begin
            of0[pos+1] = e0
            of1234[newpos(x, y, W, dirX, dirY, 1)*4+1] = e1  # right
            of1234[newpos(x, y, W, dirX, dirY, 2)*4+2] = e2  # lower
            of1234[newpos(x, y, W, dirX, dirY, 3)*4+3] = e3  # left
            of1234[newpos(x, y, W, dirX, dirY, 4)*4+4] = e4  # upper
            of5678[newpos(x, y, W, dirX, dirY, 5)*4+1] = e5  # lower-right
            of5678[newpos(x, y, W, dirX, dirY, 6)*4+2] = e6  # lower-left
            of5678[newpos(x, y, W, dirX, dirY, 7)*4+3] = e7  # upper-left
            of5678[newpos(x, y, W, dirX, dirY, 8)*4+4] = e8  # upper-right
        end
    end
    return nothing
end

function run_iterations(iterations, d_if0, d_of0, d_if1234, d_of1234, d_if5678, d_of5678,
                        d_type, dirX, dirY, d_weight, omega, width, height)
    for _ in 1:iterations
        JACC.parallel_for(range = Int(width * height), f = lbm,
            args = (d_if0, d_of0, d_if1234, d_of1234, d_if5678, d_of5678,
                    d_type, dirX, dirY, d_weight, omega, width, height),
            sync = false, threads = GROUP_SIZE, shmem_size = 0)
        d_if0, d_of0 = d_of0, d_if0
        d_if1234, d_of1234 = d_of1234, d_if1234
        d_if5678, d_of5678 = d_of5678, d_if5678
    end
    return d_if0, d_if1234, d_if5678
end

function fluidSim(iterations, omega, dims, h_type, dirX, dirY, h_if0, h_if1234, h_if5678,
                  h_of0, h_of1234, h_of5678)
    width = UInt32(dims[1]); height = UInt32(dims[2])
    d_if0 = JACC.array(h_if0)
    d_if1234 = JACC.array(h_if1234)
    d_if5678 = JACC.array(h_if5678)
    d_of0 = JACC.array(h_if0)
    d_of1234 = JACC.array(h_if1234)
    d_of5678 = JACC.array(h_if5678)
    d_type = JACC.array(h_type)
    d_weight = JACC.array(collect(w))

    # JIT warm-up: one step into the output buffers, then reset them
    run_iterations(1, d_if0, d_of0, d_if1234, d_of1234, d_if5678, d_of5678,
                   d_type, dirX, dirY, d_weight, omega, width, height)
    JACC.synchronize()
    copyto!(d_of0, h_if0); copyto!(d_of1234, h_if1234); copyto!(d_of5678, h_if5678)

    local r
    time = elapsed_ns() do
        r = run_iterations(iterations, d_if0, d_of0, d_if1234, d_of1234, d_if5678, d_of5678,
                           d_type, dirX, dirY, d_weight, omega, width, height)
    end
    @printf("Average kernel execution time %f (s)\n", (Float32(time) * 1.0f-9) / iterations)
    copyto!(h_of0, 1, r[1], 1, length(h_of0))
    copyto!(h_of1234, 1, r[2], 1, length(h_of1234))
    copyto!(h_of5678, 1, r[3], 1, length(h_of5678))
end

# CPU reference (reference.h)
function reference(iterations, omega, dims, h_type, rho, dir, weight, h_if0, h_if1234, h_if5678)
    W, H = dims
    v_if0 = copy(h_if0); v_if1234 = copy(h_if1234); v_if5678 = copy(h_if5678)
    v_of0 = copy(h_if0); v_of1234 = copy(h_if1234); v_of5678 = copy(h_if5678)
    v_ef0 = similar(h_if0); v_ef1234 = similar(h_if1234); v_ef5678 = similar(h_if5678)
    for i in 1:iterations
        # collide
        Threads.@threads for y in 0:H-1
            for x in 0:W-1
                pos = x + y * W
                p = pos * 4
                if h_type[pos+1]  # Boundary
                    v_ef0[pos+1] = v_if0[pos+1]
                    temp1 = v_if1234[p+3]; temp2 = v_if1234[p+4]; temp3 = v_if1234[p+1]; temp4 = v_if1234[p+2]
                    v_ef1234[p+1] = temp1; v_ef1234[p+2] = temp2; v_ef1234[p+3] = temp3; v_ef1234[p+4] = temp4
                    temp1 = v_if5678[p+3]; temp2 = v_if5678[p+4]; temp3 = v_if5678[p+1]; temp4 = v_if5678[p+2]
                    v_ef5678[p+1] = temp1; v_ef5678[p+2] = temp2; v_ef5678[p+3] = temp3; v_ef5678[p+4] = temp4
                    rho[pos+1] = 0
                else  # Fluid
                    den = v_if0[pos+1] + v_if1234[p+1] + v_if1234[p+2] + v_if1234[p+3] + v_if1234[p+4] +
                          v_if5678[p+1] + v_if5678[p+2] + v_if5678[p+3] + v_if5678[p+4]
                    vx = v_if1234[p+1] * dir[2][1] + v_if1234[p+2] * dir[3][1] + v_if1234[p+3] * dir[4][1] +
                         v_if1234[p+4] * dir[5][1] + v_if5678[p+1] * dir[6][1] + v_if5678[p+2] * dir[7][1] +
                         v_if5678[p+3] * dir[8][1] + v_if5678[p+4] * dir[9][1]
                    vy = v_if1234[p+1] * dir[2][2] + v_if1234[p+2] * dir[3][2] + v_if1234[p+3] * dir[4][2] +
                         v_if1234[p+4] * dir[5][2] + v_if5678[p+1] * dir[6][2] + v_if5678[p+2] * dir[7][2] +
                         v_if5678[p+3] * dir[8][2] + v_if5678[p+4] * dir[9][2]
                    vx /= den
                    vy /= den
                    v_ef0[pos+1] = ced(den, weight[1], dir[1]..., vx, vy)
                    for k in 1:4
                        v_ef1234[p+k] = ced(den, weight[k+1], dir[k+1]..., vx, vy)
                        v_ef5678[p+k] = ced(den, weight[k+5], dir[k+5]..., vx, vy)
                    end
                    v_ef0[pos+1] = (1 - omega) * v_if0[pos+1] + omega * v_ef0[pos+1]
                    for k in 1:4
                        v_ef1234[p+k] = (1 - omega) * v_if1234[p+k] + omega * v_ef1234[p+k]
                        v_ef5678[p+k] = (1 - omega) * v_if5678[p+k] + omega * v_ef5678[p+k]
                    end
                end
            end
        end
        # propagate
        Threads.@threads for y in 1:H-2
            for x in 1:W-2
                src_pos = x + W * y
                for k in 0:8
                    nx = x + Int(dir[k+1][1])
                    ny = y + Int(dir[k+1][2])
                    dst_pos = nx + W * ny
                    if k == 0
                        v_of0[dst_pos+1] = v_ef0[src_pos+1]
                    elseif k <= 4
                        v_of1234[dst_pos*4+k] = v_ef1234[src_pos*4+k]
                    else
                        v_of5678[dst_pos*4+k-4] = v_ef5678[src_pos*4+k-4]
                    end
                end
            end
        end
        v_if0, v_of0 = v_of0, v_if0
        v_if1234, v_of1234 = v_of1234, v_if1234
        v_if5678, v_of5678 = v_of5678, v_if5678
    end
    return v_if0, v_if1234, v_if5678
end

function verify(dims, h_of0, h_of1234, h_of5678, v_of0, v_of1234, v_of5678)
    # one-sided differences over the first W*H entries of each array, inner
    # loops broken on the first miss: as in the original
    flag(h, v) = begin
        f = 0
        for y in 0:dims[2]-1, x in 0:dims[1]-1
            pos = x + y * dims[1]
            if h[pos+1] - v[pos+1] > EPISON
                f = 1
                break
            end
        end
        f
    end
    ok = !(flag(h_of0, v_of0) != 0 || flag(h_of1234, v_of1234) != 0 || flag(h_of5678, v_of5678) != 0)
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 1
        @printf("Usage %s <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    iterations = parse(Int, args[1])
    lbm_width = 256
    lbm_height = 256
    dims = (lbm_width, lbm_height)
    temp = lbm_width * lbm_height
    omega = Float64(1.2f0)

    h_if0 = Vector{Float64}(undef, temp)
    h_if1234 = Vector{Float64}(undef, 4 * temp)
    h_if5678 = Vector{Float64}(undef, 4 * temp)
    h_of0 = similar(h_if0); h_of1234 = similar(h_if1234); h_of5678 = similar(h_if5678)
    h_type = Vector{Bool}(undef, temp)
    rho = Vector{Float64}(undef, temp)
    u0 = (0.01, 0.01)

    g = CRand(123)
    for y in 0:dims[2]-1, x in 0:dims[1]-1
        pos = x + y * dims[1]
        den = Float64(crand(g) % 10 + 1)
        h_if0[pos+1] = ced(den, w[1], e[1]..., u0...)
        for k in 1:4
            h_if1234[pos*4+k] = ced(den, w[k+1], e[k+1]..., u0...)
            h_if5678[pos*4+k] = ced(den, w[k+5], e[k+5]..., u0...)
        end
        h_type[pos+1] = x == 0 || x == dims[1] - 1 || y == 0 || y == dims[2] - 1
    end

    dirX = ntuple(k -> e[k+1][1], 8)
    dirY = ntuple(k -> e[k+1][2], 8)

    v_of0, v_of1234, v_of5678 = reference(iterations, omega, dims, h_type, rho, e, w, h_if0, h_if1234, h_if5678)
    fluidSim(iterations, omega, dims, h_type, dirX, dirY, h_if0, h_if1234, h_if5678, h_of0, h_of1234, h_of5678)
    verify(dims, h_of0, h_of1234, h_of5678, v_of0, v_of1234, v_of5678)
end

main(ARGS)
