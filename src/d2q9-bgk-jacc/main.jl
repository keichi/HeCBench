# d2q9-bgk: D2Q9 lattice Boltzmann (BGK collision) with per-block partial
# sums of the velocity norm in shared memory. Ported from d2q9-bgk-cuda.
# Usage: julia --project=../jacc-common main.jl <paramfile> <obstaclefile>
# Writes final_state.dat and av_vels.dat to the working directory, as the
# original (compare with check/check.py from test.tar.gz).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARMUPS = 1000
const NSPEEDS = 9
const LOCALSIZEX = Int32(128)
const LOCALSIZEY = Int32(1)
const FINALSTATEFILE = "final_state.dat"
const AVVELSFILE = "av_vels.dat"

struct Params
    nx::Int32
    ny::Int32
    maxIters::Int32
    reynolds_dim::Int32
    density::Float32
    accel::Float32
    omega::Float32
end

# Speeds are one array of NSPEEDS planes of nx*ny (the original's nine arrays).
@inline sp(S, k, idx, N) = @inbounds S[k*N+idx+Int32(1)]

# The original's acceleration test on a neighbour cell (short-circuit order kept)
@inline accel_ok(S, obst, idx, N, w11, w21) =
    @inbounds(obst[idx+Int32(1)]) == 0 && sp(S, 3, idx, N) - w11 > 0.0f0 &&
    sp(S, 6, idx, N) - w21 > 0.0f0 && sp(S, 7, idx, N) - w21 > 0.0f0

# The per-block sums. JACC.shared keeps the shared array's descriptor in
# local memory (32 bytes per work item, 2 MB of extra L2/DRAM writes per step
# at 256x256: kernel 26.6 us vs CUDA's 17.6 us; this way 18.8 + 4.0 us), so
# the kernel writes each cell's local_sum to W in block order instead, and
# block_sum adds a block's 128 values in the original's order (thread 0's
# serial loop), giving the same partial sums.
# An obstacle cell is stored as -0.0f0: hypot never returns it, it adds like
# the original's 0, and its sign bit gives local_sum2 = 0.
const F4 = NTuple{4, VecElement{Float32}}

@inline load32(W4, off) = ntuple(k -> @inbounds(W4[off+k]), Val(32))

@inline function block_sum(i, W4, partial_sum, partial_sum2, tt::Int32, nblocks::Int32)
    blk = (i - 1) % Int32
    base = blk * Int32(32)  # 128 values = 32 vectors per block
    s = 0.0f0
    s2 = Int32(0)
    v = load32(W4, base)  # all 32 vector loads in flight
    for k in 1:32, e in 1:4
        x = v[k][e].value
        s += x
        s2 += signbit(x) ? Int32(0) : Int32(1)
    end
    o = blk + tt * nblocks + Int32(1)
    @inbounds partial_sum[o] = s
    @inbounds partial_sum2[o] = s2
    return nothing
end

# LOCALSIZEX work items per CUDA block (grid Nx/128 x Ny), block-major.
@inline function d2q9_bgk(i, S, T, obst, W, densityaccel::Float32, omega::Float32,
                          nx::Int32, ny::Int32, gsx::Int32)
    i0 = (i - 1) % Int32
    tid = i0 % LOCALSIZEX
    blk = i0 ÷ LOCALSIZEX
    group_id = blk % gsx
    group_id2 = blk ÷ gsx
    ii = group_id * LOCALSIZEX + tid
    jj = group_id2
    N = nx * ny

    c_sq_inv = 3.0f0
    c_sq = 1.0f0 / c_sq_inv
    temp1 = 4.5f0
    w1 = 1.0f0 / 9.0f0
    w0 = 4.0f0 * w1
    w2 = 1.0f0 / 36.0f0
    w11 = densityaccel * w1
    w21 = densityaccel * w2

    y_n = (jj + Int32(1)) % ny
    x_e = (ii + Int32(1)) % nx
    y_s = jj == 0 ? jj + ny - Int32(1) : jj - Int32(1)
    x_w = ii == 0 ? ii + nx - Int32(1) : ii - Int32(1)
    r2 = ny - Int32(2)

    tmp_s0 = sp(S, 0, ii + jj * nx, N)
    tmp_s1 = (jj == r2 && accel_ok(S, obst, x_w + jj * nx, N, w11, w21)) ?
             sp(S, 1, x_w + jj * nx, N) + w11 : sp(S, 1, x_w + jj * nx, N)
    tmp_s2 = sp(S, 2, ii + y_s * nx, N)
    tmp_s3 = (jj == r2 && accel_ok(S, obst, x_e + jj * nx, N, w11, w21)) ?
             sp(S, 3, x_e + jj * nx, N) - w11 : sp(S, 3, x_e + jj * nx, N)
    tmp_s4 = sp(S, 4, ii + y_n * nx, N)
    tmp_s5 = (y_s == r2 && accel_ok(S, obst, x_w + y_s * nx, N, w11, w21)) ?
             sp(S, 5, x_w + y_s * nx, N) + w21 : sp(S, 5, x_w + y_s * nx, N)
    tmp_s6 = (y_s == r2 && accel_ok(S, obst, x_e + y_s * nx, N, w11, w21)) ?
             sp(S, 6, x_e + y_s * nx, N) - w21 : sp(S, 6, x_e + y_s * nx, N)
    tmp_s7 = (y_n == r2 && accel_ok(S, obst, x_e + y_n * nx, N, w11, w21)) ?
             sp(S, 7, x_e + y_n * nx, N) - w21 : sp(S, 7, x_e + y_n * nx, N)
    tmp_s8 = (y_n == r2 && accel_ok(S, obst, x_w + y_n * nx, N, w11, w21)) ?
             sp(S, 8, x_w + y_n * nx, N) + w21 : sp(S, 8, x_w + y_n * nx, N)

    local_density = tmp_s0 + tmp_s1 + tmp_s2 + tmp_s3 + tmp_s4 + tmp_s5 + tmp_s6 + tmp_s7 + tmp_s8
    local_density_recip = 1.0f0 / local_density
    u_x = (tmp_s1 + tmp_s5 + tmp_s8 - tmp_s3 - tmp_s6 - tmp_s7) * local_density_recip
    u_y = (tmp_s2 + tmp_s5 + tmp_s6 - tmp_s4 - tmp_s8 - tmp_s7) * local_density_recip

    temp2 = -(u_x * u_x + u_y * u_y) / (2.0f0 * c_sq)

    d_equ0 = w0 * local_density * (1.0f0 + temp2)
    d_equ1 = w1 * local_density * (1.0f0 + u_x * c_sq_inv + (u_x * u_x) * temp1 + temp2)
    d_equ2 = w1 * local_density * (1.0f0 + u_y * c_sq_inv + (u_y * u_y) * temp1 + temp2)
    d_equ3 = w1 * local_density * (1.0f0 - u_x * c_sq_inv + (u_x * u_x) * temp1 + temp2)
    d_equ4 = w1 * local_density * (1.0f0 - u_y * c_sq_inv + (u_y * u_y) * temp1 + temp2)
    d_equ5 = w2 * local_density * (1.0f0 + (u_x + u_y) * c_sq_inv +
                                   ((u_x + u_y) * (u_x + u_y)) * temp1 + temp2)
    d_equ6 = w2 * local_density * (1.0f0 + (-u_x + u_y) * c_sq_inv +
                                   ((-u_x + u_y) * (-u_x + u_y)) * temp1 + temp2)
    d_equ7 = w2 * local_density * (1.0f0 + (-u_x - u_y) * c_sq_inv +
                                   ((-u_x - u_y) * (-u_x - u_y)) * temp1 + temp2)
    d_equ8 = w2 * local_density * (1.0f0 + (u_x - u_y) * c_sq_inv +
                                   ((u_x - u_y) * (u_x - u_y)) * temp1 + temp2)

    @inbounds expression = obst[ii+jj*nx+Int32(1)] != 0
    tmp_s0 = expression ? tmp_s0 : (tmp_s0 + omega * (d_equ0 - tmp_s0))
    tmp = tmp_s1
    tmp_s1 = expression ? tmp_s3 : (tmp_s1 + omega * (d_equ1 - tmp_s1))
    tmp_s3 = expression ? tmp : (tmp_s3 + omega * (d_equ3 - tmp_s3))
    tmp = tmp_s2
    tmp_s2 = expression ? tmp_s4 : (tmp_s2 + omega * (d_equ2 - tmp_s2))
    tmp_s4 = expression ? tmp : (tmp_s4 + omega * (d_equ4 - tmp_s4))
    tmp = tmp_s5
    tmp_s5 = expression ? tmp_s7 : (tmp_s5 + omega * (d_equ5 - tmp_s5))
    tmp_s7 = expression ? tmp : (tmp_s7 + omega * (d_equ7 - tmp_s7))
    tmp = tmp_s6
    tmp_s6 = expression ? tmp_s8 : (tmp_s6 + omega * (d_equ6 - tmp_s6))
    tmp_s8 = expression ? tmp : (tmp_s8 + omega * (d_equ8 - tmp_s8))

    local_density = 1.0f0 / (tmp_s0 + tmp_s1 + tmp_s2 + tmp_s3 + tmp_s4 + tmp_s5 + tmp_s6 + tmp_s7 + tmp_s8)
    u_x = (tmp_s1 + tmp_s5 + tmp_s8 - tmp_s3 - tmp_s6 - tmp_s7) * local_density
    u_y = (tmp_s2 + tmp_s5 + tmp_s6 - tmp_s4 - tmp_s7 - tmp_s8) * local_density

    c = ii + jj * nx + Int32(1)
    @inbounds begin
        T[c] = tmp_s0
        T[N+c] = tmp_s1
        T[2N+c] = tmp_s2
        T[3N+c] = tmp_s3
        T[4N+c] = tmp_s4
        T[5N+c] = tmp_s5
        T[6N+c] = tmp_s6
        T[7N+c] = tmp_s7
        T[8N+c] = tmp_s8
    end

    # local_sum, stored at the work item's position in block order
    @inbounds W[i] = expression ? -0.0f0 : hypot(u_x, u_y)
    return nothing
end

function die(message)
    println(stderr, "Error: ", message)
    exit(1)
end

function initialise(paramfile, obstaclefile)
    isfile(paramfile) || die("could not open input parameter file: $paramfile")
    toks = split(read(paramfile, String))
    names = ("nx", "ny", "maxIters", "reynolds_dim", "density", "accel", "omega")
    vals = Any[]
    for (k, name) in enumerate(names)
        v = k > length(toks) ? nothing : (k <= 4 ? tryparse(Int32, toks[k]) : tryparse(Float32, toks[k]))
        v === nothing && die("could not read param file: $name")
        push!(vals, v)
    end
    params = Params(vals...)
    nx, ny = Int(params.nx), Int(params.ny)

    w0 = params.density * 4.0f0 / 9.0f0
    w1 = params.density / 9.0f0
    w2 = params.density / 36.0f0
    cells = Matrix{Float32}(undef, NSPEEDS, nx * ny)
    for c in 1:nx*ny
        cells[:, c] .= (w0, w1, w1, w1, w1, w2, w2, w2, w2)
    end

    obstacles = zeros(Int32, nx * ny)
    isfile(obstaclefile) || die("could not open input obstacles file: $obstaclefile")
    for line in eachline(obstaclefile)
        f = split(line)
        isempty(f) && continue
        v = length(f) == 3 ? tryparse.(Int, f) : nothing
        (v === nothing || any(isnothing, v)) && die("expected 3 values per line in obstacle file")
        xx, yy, blocked = v
        (xx < 0 || xx > nx - 1) && die("obstacle x-coord out of range")
        (yy < 0 || yy > ny - 1) && die("obstacle y-coord out of range")
        blocked != 1 && die("obstacle blocked value should be 1")
        obstacles[xx+yy*nx+1] = blocked
    end
    return params, cells, obstacles
end

# Host functions as in the original (float arithmetic, row-major order).
function cell_velocity(s)
    local_density = 0.0f0
    for kk in 1:NSPEEDS
        local_density += s[kk]
    end
    u_x = (s[2] + s[6] + s[9] - (s[4] + s[7] + s[8])) / local_density
    u_y = (s[3] + s[6] + s[7] - (s[5] + s[8] + s[9])) / local_density
    return local_density, u_x, u_y
end

function av_velocity(params, cells, obstacles)
    tot_cells = Int32(0)
    tot_u = 0.0f0
    for c in 1:Int(params.nx)*Int(params.ny)
        if obstacles[c] == 0
            _, u_x, u_y = cell_velocity(view(cells, :, c))
            tot_u += sqrt((u_x * u_x) + (u_y * u_y))
            tot_cells += Int32(1)
        end
    end
    return tot_u / Float32(tot_cells)
end

function calc_reynolds(params, cells, obstacles)
    viscosity = 1.0f0 / 6.0f0 * (2.0f0 / params.omega - 1.0f0)
    return av_velocity(params, cells, obstacles) * Float32(params.reynolds_dim) / viscosity
end

function write_values(params, cells, obstacles, av_vels)
    c_sq = 1.0f0 / 3.0f0
    nx, ny = Int(params.nx), Int(params.ny)
    open(FINALSTATEFILE, "w") do fp
        for jj in 0:ny-1, ii in 0:nx-1
            c = ii + jj * nx + 1
            if obstacles[c] != 0
                u_x = u_y = u = 0.0f0
                pressure = params.density * c_sq
            else
                local_density, u_x, u_y = cell_velocity(view(cells, :, c))
                u = sqrt((u_x * u_x) + (u_y * u_y))
                pressure = local_density * c_sq
            end
            # obstacles[ii * nx + jj]: the original's transposed index
            @printf(fp, "%d %d %.12E %.12E %.12E %.12E %d\n", ii, jj, Float64(u_x), Float64(u_y),
                    Float64(u), Float64(pressure), obstacles[ii*nx+jj+1])
        end
    end
    open(AVVELSFILE, "w") do fp
        for ii in 0:Int(params.maxIters)-1
            @printf(fp, "%d:\t%.12E\n", ii, Float64(av_vels[ii+1]))
        end
    end
end

function main(args)
    if length(args) != 2
        @printf(stderr, "Usage: %s <paramfile> <obstaclefile>\n", PROGRAM_FILE)
        exit(1)
    end
    params, cells, obstacles_host = initialise(args[1], args[2])
    Nx, Ny, MaxIters = params.nx, params.ny, Int(params.maxIters)
    N = Int(Nx) * Int(Ny)
    gsx = Nx ÷ LOCALSIZEX
    gsy = Ny ÷ LOCALSIZEY
    nblocks = Int(gsx) * Int(gsy)

    # speed planes: plane k holds speeds[k] of every cell
    A = JACC.array(vec(permutedims(cells)))
    B = JACC.array(Float32, NSPEEDS * N)
    obstacles = JACC.array(obstacles_host)
    partial_sum = JACC.array(Float32, nblocks * MaxIters)
    partial_sum2 = JACC.array(Int32, nblocks * MaxIters)
    W = JACC.array(Float32, nblocks * Int(LOCALSIZEX * LOCALSIZEY))
    W4 = reinterpret(F4, W)

    omega = params.omega
    densityaccel = params.density * params.accel

    function step(tt)
        src, dst = iseven(tt) ? (A, B) : (B, A)  # the original swaps buffers each step
        JACC.parallel_for(range = nblocks * Int(LOCALSIZEX * LOCALSIZEY), f = d2q9_bgk,
            threads = Int(LOCALSIZEX * LOCALSIZEY),
            args = (src, dst, obstacles, W, densityaccel, omega, Nx, Ny, gsx),
            sync = false, shmem_size = 0)
        JACC.parallel_for(range = nblocks, f = block_sum, threads = 32,
            args = (W4, partial_sum, partial_sum2, Int32(tt), Int32(nblocks)),
            sync = false, shmem_size = 0)
    end

    # The clock starts before step WARMUPS-1, as in the original; the steps
    # before it are the JIT warm-up.
    t0 = min(WARMUPS - 1, MaxIters)
    for tt in 0:t0-1
        step(tt)
    end
    time = Int(elapsed_ns() do
        for tt in t0:MaxIters-1
            step(tt)
        end
    end)
    @printf("After warmup for %d iterations, ", WARMUPS)
    @printf("average kernel execution time over %d iterations:\t\t\t%.6f (us)\n",
            MaxIters - WARMUPS, time * 1e-3 / (MaxIters - WARMUPS))

    tot_up = Array(partial_sum)
    tot_cellsp = Array(partial_sum2)
    final = Array(iseven(MaxIters) ? A : B)
    cells = permutedims(reshape(final, N, NSPEEDS))

    av_vels = Vector{Float32}(undef, MaxIters)
    per = Int(Nx ÷ LOCALSIZEX) * Int(Ny ÷ LOCALSIZEY)
    for tt in 0:MaxIters-1
        tot_u = 0.0f0
        tot_cells = Int32(0)
        for i in 0:per-1
            tot_u += tot_up[i+tt*per+1]
            tot_cells += tot_cellsp[i+tt*per+1]
        end
        av_vels[tt+1] = tot_u / Float32(tot_cells)
    end

    println("==done==")
    @printf("Reynolds number:\t\t%.12E\n", Float64(calc_reynolds(params, cells, obstacles_host)))
    write_values(params, cells, obstacles_host, av_vels)
end

main(ARGS)
