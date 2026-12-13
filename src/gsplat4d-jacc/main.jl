# gsplat4d: 4D Gaussian splatting of a deformable scene, three microbenchmarks
# each checked against a host reference: an MLS-MPM step (p2g scatter, grid
# update, g2p gather), the 4D preprocess (condition on t, EWA projection,
# spherical harmonics), and a 16x16 tile rasterizer.
# Ported from gsplat4d-cuda. Usage: main.jl <gaussians> <width> <height> <repeat>
# p2g keeps CUDA's per-chunk shared tile with shared float atomics (JACC.shared,
# 128-item groups); the rasterizer keeps its 256-item tile groups staging
# Gaussians in JACC.shared, with __syncthreads_count built from a shared
# atomic counter.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const P2G_BLOCK = 128
const GRID_BLOCK = 256
const PREPROCESS_BLOCK = 128
const BLOCK_X = 16
const BLOCK_Y = 16
const BLOCK_SIZE = BLOCK_X * BLOCK_Y
const SH_COEFFS = 16
const MPM_GRID = Int32(64)
const MPM_CELLS = MPM_GRID * MPM_GRID * MPM_GRID
const MPM_BLOCK = Int32(4)
const MPM_TILE = MPM_BLOCK + Int32(3)
const MPM_TILE_CELLS = MPM_TILE * MPM_TILE * MPM_TILE
const MPM_BLOCKS_PER_DIM = MPM_GRID ÷ MPM_BLOCK
const MPM_CHUNK = 512
const MIN_TRANSMITTANCE = 1.0f-4
const MIN_OPACITY = 1.0f0 / 255.0f0

const SH_C0 = 0.28209479177387814f0
const SH_C1 = 0.4886025119029199f0
const SH_C2_0 = 1.0925484305920792f0
const SH_C2_1 = -1.0925484305920792f0
const SH_C2_2 = 0.31539156525252005f0
const SH_C2_3 = -1.0925484305920792f0
const SH_C2_4 = 0.5462742152960396f0
const SH_C3_0 = -0.5900435899266435f0
const SH_C3_1 = 2.890611442640554f0
const SH_C3_2 = -0.4570457994644658f0
const SH_C3_3 = 0.3731763325901154f0
const SH_C3_4 = -0.4570457994644658f0
const SH_C3_5 = 1.445305721320277f0
const SH_C3_6 = -0.5900435899266435f0

const Float4 = NTuple{4,VecElement{Float32}}
@inline f4(x, y, z, w) = (VecElement(x), VecElement(y), VecElement(z), VecElement(w))
@inline v(a, k) = a[k].value

const LIBM = "libm.so.6"
sinf(x::Float32) = ccall((:sinf, LIBM), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, LIBM), Float32, (Float32,), x)
expf(x::Float32) = ccall((:expf, LIBM), Float32, (Float32,), x)
logf(x::Float32) = ccall((:logf, LIBM), Float32, (Float32,), x)

struct Camera
    view::NTuple{9,Float32}
    cam_pos::NTuple{3,Float32}
    focal_x::Float32
    focal_y::Float32
    center_x::Float32
    center_y::Float32
    near_plane::Float32
    width::Int32
    height::Int32
    tiles_x::Int32
    tiles_y::Int32
end

struct MpmParams
    dt::Float32
    dx::Float32
    inv_dx::Float32
    particle_volume::Float32
    particle_mass::Float32
    mu::Float32
    lambda::Float32
    gravity::Float32
    boundary::Int32
end

# ------------------------------------------------------------------ input generation
@inline function rng_next(s::Base.RefValue{UInt32})
    x = s[]
    x ⊻= x << 13
    x ⊻= x >> 17
    x ⊻= x << 5
    s[] = x
    return x
end
rng_uniform(s) = Float32(rng_next(s) >> 8) * (1.0f0 / 16777216.0f0)
rng_signed(s) = 2.0f0 * rng_uniform(s) - 1.0f0

function normalize4!(q)
    n = sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + q[4] * q[4])
    inv_n = n > 0.0f0 ? 1.0f0 / n : 1.0f0
    for i in 1:4
        q[i] *= inv_n
    end
end

mutable struct Scene
    n::Int
    mean::Vector{Float32}
    scale::Vector{Float32}
    quat_l::Vector{Float32}
    quat_r::Vector{Float32}
    opacity::Vector{Float32}
    sh::Vector{Float32}
    velocity::Vector{Float32}
    affine::Vector{Float32}
    defgrad::Vector{Float32}
    chunk_start::Vector{Int32}
    chunk_block::Vector{Int32}
end

Base.copy(s::Scene) = Scene(s.n, copy(s.mean), copy(s.scale), copy(s.quat_l), copy(s.quat_r),
                            copy(s.opacity), copy(s.sh), copy(s.velocity), copy(s.affine),
                            copy(s.defgrad), copy(s.chunk_start), copy(s.chunk_block))

function reorder_particles!(s::Scene, order)
    n = s.n
    t = copy(s)
    for i in 0:n-1
        o = order[i+1]
        for k in 1:4
            s.mean[4i+k] = t.mean[4o+k]
            s.scale[4i+k] = t.scale[4o+k]
            s.quat_l[4i+k] = t.quat_l[4o+k]
            s.quat_r[4i+k] = t.quat_r[4o+k]
        end
        s.opacity[i+1] = t.opacity[o+1]
        for k in 1:3
            s.velocity[3i+k] = t.velocity[3o+k]
        end
        for k in 1:9
            s.affine[9i+k] = t.affine[9o+k]
            s.defgrad[9i+k] = t.defgrad[9o+k]
        end
        for c in 0:SH_COEFFS*3-1
            s.sh[c*n+i+1] = t.sh[c*n+o+1]
        end
    end
end

function generate_scene(n)
    s = Scene(n, zeros(Float32, 4n), zeros(Float32, 4n), zeros(Float32, 4n), zeros(Float32, 4n),
              zeros(Float32, n), zeros(Float32, SH_COEFFS * 3 * n), zeros(Float32, 3n),
              zeros(Float32, 9n), zeros(Float32, 9n), Int32[], Int32[])
    st = Ref(UInt32(123456789))
    ql = zeros(Float32, 4); qr = zeros(Float32, 4)
    for i in 0:n-1
        s.mean[4i+1] = 0.2f0 + 0.6f0 * rng_uniform(st)
        s.mean[4i+2] = 0.2f0 + 0.4f0 * rng_uniform(st)
        s.mean[4i+3] = 0.2f0 + 0.6f0 * rng_uniform(st)
        s.mean[4i+4] = rng_uniform(st)
        s.scale[4i+1] = 0.004f0 + 0.010f0 * rng_uniform(st)
        s.scale[4i+2] = 0.004f0 + 0.010f0 * rng_uniform(st)
        s.scale[4i+3] = 0.004f0 + 0.010f0 * rng_uniform(st)
        s.scale[4i+4] = 0.03f0 + 0.15f0 * rng_uniform(st)
        for k in 1:4
            ql[k] = rng_signed(st)
        end
        normalize4!(ql)
        qr[1] = ql[1] + 0.25f0 * rng_signed(st)
        for k in 2:4
            qr[k] = -ql[k] + 0.25f0 * rng_signed(st)
        end
        normalize4!(qr)
        for k in 1:4
            s.quat_l[4i+k] = ql[k]
            s.quat_r[4i+k] = qr[k]
        end
        s.opacity[i+1] = 0.15f0 + 0.75f0 * rng_uniform(st)
        for c in 0:SH_COEFFS-1
            amp = c == 0 ? 0.5f0 : 0.15f0 / Float32(1 + c)
            for ch in 0:2
                s.sh[(c*3+ch)*n+i+1] = amp * rng_signed(st)
            end
        end
        rx = s.mean[4i+1] - 0.5f0
        rz = s.mean[4i+3] - 0.5f0
        s.velocity[3i+1] = -2.0f0 * rz
        s.velocity[3i+2] = 0.0f0
        s.velocity[3i+3] = 2.0f0 * rx
        for k in 0:8
            s.affine[9i+k+1] = 0.0f0
            s.defgrad[9i+k+1] = k % 4 == 0 ? 1.0f0 : 0.0f0
        end
    end

    order = collect(0:n-1)
    key = zeros(Int32, n)
    block = zeros(Int32, n)
    for i in 0:n-1
        ix = min(MPM_GRID - 1, max(Int32(0), unsafe_trunc(Int32, s.mean[4i+1] * Float32(MPM_GRID))))
        iy = min(MPM_GRID - 1, max(Int32(0), unsafe_trunc(Int32, s.mean[4i+2] * Float32(MPM_GRID))))
        iz = min(MPM_GRID - 1, max(Int32(0), unsafe_trunc(Int32, s.mean[4i+3] * Float32(MPM_GRID))))
        block[i+1] = ((ix ÷ MPM_BLOCK) * MPM_BLOCKS_PER_DIM + (iy ÷ MPM_BLOCK)) * MPM_BLOCKS_PER_DIM + (iz ÷ MPM_BLOCK)
        key[i+1] = (ix * MPM_GRID + iy) * MPM_GRID + iz
    end
    sort!(order; alg = Base.Sort.DEFAULT_STABLE,
          lt = (a, b) -> block[a+1] != block[b+1] ? block[a+1] < block[b+1] : key[a+1] < key[b+1])
    reorder_particles!(s, order)

    b0 = 0
    while b0 < n
        b = block[order[b0+1]+1]
        e = b0
        while e < n && block[order[e+1]+1] == b && e - b0 < MPM_CHUNK
            e += 1
        end
        push!(s.chunk_start, b0)
        push!(s.chunk_block, b)
        b0 = e
    end
    push!(s.chunk_start, n)

    shuffled = zeros(Int, n)
    lanes = 32
    for c in 1:length(s.chunk_start)-1
        cb = Int(s.chunk_start[c]); ce = Int(s.chunk_start[c+1])
        len = ce - cb
        rows = (len + lanes - 1) ÷ lanes
        out = cb
        for r in 0:rows-1, l in 0:lanes-1
            src = l * rows + r
            if src < len
                shuffled[out+1] = cb + src
                out += 1
            end
        end
    end
    reorder_particles!(s, shuffled)
    return s
end

function setup_camera(width, height)
    target = (0.5f0, 0.4f0, 0.5f0)
    yaw = 0.35f0; pitch = 0.20f0; dist = 1.6f0
    f = (sinf(yaw) * cosf(pitch), -sinf(pitch), cosf(yaw) * cosf(pitch))
    cam_pos = ntuple(k -> target[k] - dist * f[k], 3)
    up = (0.0f0, 1.0f0, 0.0f0)
    r = [up[2] * f[3] - up[3] * f[2], up[3] * f[1] - up[1] * f[3], up[1] * f[2] - up[2] * f[1]]
    rn = sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    r ./= rn
    u = (f[2] * r[3] - f[3] * r[2], f[3] * r[1] - f[1] * r[3], f[1] * r[2] - f[2] * r[1])
    view = (r[1], r[2], r[3], u[1], u[2], u[3], f[1], f[2], f[3])
    Camera(view, cam_pos, 0.8f0 * Float32(width), 0.8f0 * Float32(width), 0.5f0 * Float32(width),
           0.5f0 * Float32(height), 0.2f0, width, height,
           (width + BLOCK_X - 1) ÷ BLOCK_X, (height + BLOCK_Y - 1) ÷ BLOCK_Y)
end

function setup_mpm()
    dx = 1.0f0 / Float32(MPM_GRID)
    inv_dx = Float32(MPM_GRID)
    dt = 5.0f-5
    particle_volume = dx * dx * dx * 0.25f0
    particle_mass = particle_volume * 1000.0f0
    E = 5.0f3; nu = 0.4f0
    mu = E / (2.0f0 * (1.0f0 + nu))
    lambda = E * nu / ((1.0f0 + nu) * (1.0f0 - 2.0f0 * nu))
    MpmParams(dt, dx, inv_dx, particle_volume, particle_mass, mu, lambda, -9.8f0, 3)
end

# ------------------------------------------------------------------ device: stage 1
@inline function quad_weights(fx::Float32)
    a = 1.5f0 - fx
    b = fx - 1.0f0
    c = fx - 0.5f0
    return (0.5f0 * a * a, 0.75f0 - b * b, 0.5f0 * c * c)
end

# F <- (I + dt C) F0, component (a, b), with CUDA's fmaf order
@inline function defgrad_update(dt, C, F0)
    Base.Cartesian.@ntuple 9 ab -> begin
        a = (ab - 1) ÷ 3; b = (ab - 1) % 3
        acc = F0[ab]
        acc = fma(dt * C[a*3+1], F0[b+1], acc)
        acc = fma(dt * C[a*3+2], F0[3+b+1], acc)
        fma(dt * C[a*3+3], F0[6+b+1], acc)
    end
end

@inline function affine_momentum(p::MpmParams, C, F)
    det = F[1] * (F[5] * F[9] - F[6] * F[8]) -
          F[2] * (F[4] * F[9] - F[6] * F[7]) +
          F[3] * (F[4] * F[8] - F[5] * F[7])
    safe_J = abs(det) < 1.0f-6 ? (det < 0.0f0 ? -1.0f-6 : 1.0f-6) : det
    inv_J = 1.0f0 / safe_J
    cof = ((F[5] * F[9] - F[6] * F[8]), -(F[4] * F[9] - F[6] * F[7]), (F[4] * F[8] - F[5] * F[7]),
           -(F[2] * F[9] - F[3] * F[8]), (F[1] * F[9] - F[3] * F[7]), -(F[1] * F[8] - F[2] * F[7]),
           (F[2] * F[6] - F[3] * F[5]), -(F[1] * F[6] - F[3] * F[4]), (F[1] * F[5] - F[2] * F[4]))
    coeff = (p.lambda * @fastmath(log(abs(safe_J))) - p.mu) * inv_J  # __logf
    P = Base.Cartesian.@ntuple(9, k -> fma(coeff, cof[k], p.mu * F[k]))
    s = -p.dt * p.particle_volume * 4.0f0 * p.inv_dx * p.inv_dx
    return Base.Cartesian.@ntuple 9 ab -> begin
        a = (ab - 1) ÷ 3; b = (ab - 1) % 3
        acc = 0.0f0
        acc = fma(P[a*3+1], F[b*3+1], acc)
        acc = fma(P[a*3+2], F[b*3+2], acc)
        acc = fma(P[a*3+3], F[b*3+3], acc)
        fma(s, acc, p.particle_mass * C[ab])
    end
end

@inline function load9(a, n::Int32, i::Int32)
    Base.Cartesian.@ntuple(9, k -> @inbounds(a[Int32(k - 1) * n + i + Int32(1)]))
end

@inline function p2g_kernel(gi, n::Int32, p::MpmParams, chunk_start, chunk_block, mean, velocity,
                            affine_in, defgrad, grid, tmpl)
    tile = shared_inline(tmpl)
    g0 = (gi - 1) % Int32
    chunk = g0 ÷ Int32(P2G_BLOCK)
    tid = g0 % Int32(P2G_BLOCK)
    @inbounds begin
        b0 = chunk_start[chunk + 1]
        e0 = chunk_start[chunk + 2]
        gb = chunk_block[chunk + 1]
        obz = (gb % MPM_BLOCKS_PER_DIM) * MPM_BLOCK - Int32(1)
        oby = ((gb ÷ MPM_BLOCKS_PER_DIM) % MPM_BLOCKS_PER_DIM) * MPM_BLOCK - Int32(1)
        obx = (gb ÷ (MPM_BLOCKS_PER_DIM * MPM_BLOCKS_PER_DIM)) * MPM_BLOCK - Int32(1)
        i = b0 + tid
        while i < e0
            x = mean[i + 1]
            vel = velocity[i + 1]
            C = load9(affine_in, n, i)
            F0 = load9(defgrad, n, i)
            F = defgrad_update(p.dt, C, F0)
            affine = affine_momentum(p, C, F)
            gx = v(x, 1) * p.inv_dx; gy = v(x, 2) * p.inv_dx; gz = v(x, 3) * p.inv_dx
            bx = unsafe_trunc(Int32, floor(gx - 0.5f0))
            by = unsafe_trunc(Int32, floor(gy - 0.5f0))
            bz = unsafe_trunc(Int32, floor(gz - 0.5f0))
            fx = gx - Float32(bx); fy = gy - Float32(by); fz = gz - Float32(bz)
            wx = quad_weights(fx); wy = quad_weights(fy); wz = quad_weights(fz)
            mv = (p.particle_mass * v(vel, 1), p.particle_mass * v(vel, 2), p.particle_mass * v(vel, 3))
            for a in Int32(0):Int32(2)
                ix = bx + a
                (ix < 0 || ix >= MPM_GRID) && continue
                dpx = (Float32(a) - fx) * p.dx
                for b in Int32(0):Int32(2)
                    iy = by + b
                    (iy < 0 || iy >= MPM_GRID) && continue
                    dpy = (Float32(b) - fy) * p.dx
                    wxy = wx[a+1] * wy[b+1]
                    for c in Int32(0):Int32(2)
                        iz = bz + c
                        (iz < 0 || iz >= MPM_GRID) && continue
                        dpz = (Float32(c) - fz) * p.dx
                        w = wxy * wz[c+1]
                        lx = ix - obx; ly = iy - oby; lz = iz - obz
                        islocal = (lx % UInt32) < (MPM_TILE % UInt32) && (ly % UInt32) < (MPM_TILE % UInt32) &&
                                  (lz % UInt32) < (MPM_TILE % UInt32)
                        vals = Base.Cartesian.@ntuple 3 k -> begin
                            impulse = affine[(k-1)*3+1] * dpx
                            impulse = fma(affine[(k-1)*3+2], dpy, impulse)
                            impulse = fma(affine[(k-1)*3+3], dpz, impulse)
                            w * (mv[k] + impulse)
                        end
                        mw = w * p.particle_mass
                        if islocal
                            o = Int32(4) * ((lx * MPM_TILE + ly) * MPM_TILE + lz)
                            JACC.@atomic :monotonic tile[o + Int32(1)] += vals[1]
                            JACC.@atomic :monotonic tile[o + Int32(2)] += vals[2]
                            JACC.@atomic :monotonic tile[o + Int32(3)] += vals[3]
                            JACC.@atomic :monotonic tile[o + Int32(4)] += mw
                        else
                            o = Int32(4) * ((ix * MPM_GRID + iy) * MPM_GRID + iz)
                            JACC.@atomic :monotonic grid[o + Int32(1)] += vals[1]
                            JACC.@atomic :monotonic grid[o + Int32(2)] += vals[2]
                            JACC.@atomic :monotonic grid[o + Int32(3)] += vals[3]
                            JACC.@atomic :monotonic grid[o + Int32(4)] += mw
                        end
                    end
                end
            end
            i += Int32(P2G_BLOCK)
        end
        JACC.sync_workgroup()
        c = tid
        while c < MPM_TILE_CELLS
            lz = c % MPM_TILE
            ly = (c ÷ MPM_TILE) % MPM_TILE
            lx = c ÷ (MPM_TILE * MPM_TILE)
            ix = obx + lx; iy = oby + ly; iz = obz + lz
            if !((ix % UInt32) >= (MPM_GRID % UInt32) || (iy % UInt32) >= (MPM_GRID % UInt32) ||
                 (iz % UInt32) >= (MPM_GRID % UInt32))
                t1 = tile[4c + 1]; t2 = tile[4c + 2]; t3 = tile[4c + 3]; t4 = tile[4c + 4]
                if !(t1 == 0.0f0 && t2 == 0.0f0 && t3 == 0.0f0 && t4 == 0.0f0)
                    o = Int32(4) * ((ix * MPM_GRID + iy) * MPM_GRID + iz)
                    JACC.@atomic :monotonic grid[o + Int32(1)] += t1
                    JACC.@atomic :monotonic grid[o + Int32(2)] += t2
                    JACC.@atomic :monotonic grid[o + Int32(3)] += t3
                    JACC.@atomic :monotonic grid[o + Int32(4)] += t4
                end
            end
            c += Int32(P2G_BLOCK)
        end
    end
    return nothing
end

@inline function zero_kernel(i, a)
    @inbounds a[i] = 0.0f0
    return nothing
end

@inline function grid_kernel(i, p::MpmParams, grid)
    cell = (i - 1) % Int32
    @inbounds g = grid[i]
    gw = v(g, 4)
    if gw <= 0.0f0
        @inbounds grid[i] = f4(0.0f0, 0.0f0, 0.0f0, gw)
        return nothing
    end
    inv_mass = 1.0f0 / gw
    vx = v(g, 1) * inv_mass
    vy = fma(p.dt, p.gravity, v(g, 2) * inv_mass)
    vz = v(g, 3) * inv_mass
    iz = cell % MPM_GRID
    iy = (cell ÷ MPM_GRID) % MPM_GRID
    ix = cell ÷ (MPM_GRID * MPM_GRID)
    (ix < p.boundary && vx < 0.0f0) && (vx = 0.0f0)
    (ix >= MPM_GRID - p.boundary && vx > 0.0f0) && (vx = 0.0f0)
    (iy < p.boundary && vy < 0.0f0) && (vy = 0.0f0)
    (iy >= MPM_GRID - p.boundary && vy > 0.0f0) && (vy = 0.0f0)
    (iz < p.boundary && vz < 0.0f0) && (vz = 0.0f0)
    (iz >= MPM_GRID - p.boundary && vz > 0.0f0) && (vz = 0.0f0)
    @inbounds grid[i] = f4(vx, vy, vz, gw)
    return nothing
end

@inline g2p_acc(nC, wg, dpos) = Base.Cartesian.@ntuple(9, m -> fma(wg[(m-1)÷3+1], dpos[(m-1)%3+1], nC[m]))

@inline function g2p_kernel(gi, n::Int32, p::MpmParams, mean, velocity, affine_out, defgrad, grid)
    i = (gi - 1) % Int32
    @inbounds begin
        x = mean[i + 1]
        gx = v(x, 1) * p.inv_dx; gy = v(x, 2) * p.inv_dx; gz = v(x, 3) * p.inv_dx
        bx = unsafe_trunc(Int32, floor(gx - 0.5f0))
        by = unsafe_trunc(Int32, floor(gy - 0.5f0))
        bz = unsafe_trunc(Int32, floor(gz - 0.5f0))
        fx = gx - Float32(bx); fy = gy - Float32(by); fz = gz - Float32(bz)
        wx = quad_weights(fx); wy = quad_weights(fy); wz = quad_weights(fz)
        nv = (0.0f0, 0.0f0, 0.0f0)
        nC = Base.Cartesian.@ntuple(9, _ -> 0.0f0)
        s4 = 4.0f0 * p.inv_dx * p.inv_dx
        for a in Int32(0):Int32(2)
            ix = bx + a
            (ix < 0 || ix >= MPM_GRID) && continue
            dpx = (Float32(a) - fx) * p.dx
            for b in Int32(0):Int32(2)
                iy = by + b
                (iy < 0 || iy >= MPM_GRID) && continue
                dpy = (Float32(b) - fy) * p.dx
                wxy = wx[a+1] * wy[b+1]
                for c in Int32(0):Int32(2)
                    iz = bz + c
                    (iz < 0 || iz >= MPM_GRID) && continue
                    w = wxy * wz[c+1]
                    g = grid[(ix * MPM_GRID + iy) * MPM_GRID + iz + 1]
                    gv = (v(g, 1), v(g, 2), v(g, 3))
                    dpos = (dpx, dpy, (Float32(c) - fz) * p.dx)
                    nv = (fma(w, gv[1], nv[1]), fma(w, gv[2], nv[2]), fma(w, gv[3], nv[3]))
                    wg = (s4 * w * gv[1], s4 * w * gv[2], s4 * w * gv[3])
                    nC = g2p_acc(nC, wg, dpos)
                end
            end
        end
        F0 = load9(defgrad, n, i)
        F = defgrad_update(p.dt, nC, F0)
        for k in Int32(0):Int32(8)
            defgrad[k * n + i + 1] = F[k+1]
            affine_out[k * n + i + 1] = nC[k+1]
        end
        velocity[i + 1] = f4(nv[1], nv[2], nv[3], 0.0f0)
        mean[i + 1] = f4(fma(p.dt, nv[1], v(x, 1)), fma(p.dt, nv[2], v(x, 2)), fma(p.dt, nv[3], v(x, 3)), v(x, 4))
    end
    return nothing
end

# ------------------------------------------------------------------ device: stage 2
@inline function preprocess_kernel(gi, n::Int32, time::Float32, cam::Camera, mean4, scale4, quat_l, quat_r,
                                   opacity_in, sh, mean2d, conic_opacity, color_depth, radii)
    i = (gi - 1) % Int32
    @inbounds radii[i + 1] = 0
    @inbounds mu = mean4[i + 1]
    @inbounds sc = scale4[i + 1]
    @inbounds ql = quat_l[i + 1]
    @inbounds qr = quat_r[i + 1]
    lw, lx, ly, lz = v(ql, 1), v(ql, 2), v(ql, 3), v(ql, 4)
    rw, rx, ry, rz = v(qr, 1), v(qr, 2), v(qr, 3), v(qr, 4)
    L = (lw, -lx, -ly, -lz, lx, lw, -lz, ly, ly, lz, lw, -lx, lz, -ly, lx, lw)
    R = (rw, -rx, -ry, -rz, rx, rw, rz, -ry, ry, -rz, rw, rx, rz, ry, -rx, rw)
    M = Base.Cartesian.@ntuple 16 ab -> begin
        a = (ab - 1) ÷ 4; b = (ab - 1) % 4
        acc = 0.0f0
        acc = fma(L[a*4+1], R[b+1], acc)
        acc = fma(L[a*4+2], R[4+b+1], acc)
        acc = fma(L[a*4+3], R[8+b+1], acc)
        fma(L[a*4+4], R[12+b+1], acc)
    end
    s2 = (v(sc, 4) * v(sc, 4), v(sc, 1) * v(sc, 1), v(sc, 2) * v(sc, 2), v(sc, 3) * v(sc, 3))
    st = Base.Cartesian.@ntuple 3 a -> begin
        acc = 0.0f0
        acc = fma(M[a*4+1] * s2[1], M[1], acc)
        acc = fma(M[a*4+2] * s2[2], M[2], acc)
        acc = fma(M[a*4+3] * s2[3], M[3], acc)
        fma(M[a*4+4] * s2[4], M[4], acc)
    end
    sigma_tt = 0.0f0
    sigma_tt = fma(M[1] * s2[1], M[1], sigma_tt)
    sigma_tt = fma(M[2] * s2[2], M[2], sigma_tt)
    sigma_tt = fma(M[3] * s2[3], M[3], sigma_tt)
    sigma_tt = fma(M[4] * s2[4], M[4], sigma_tt)
    sxyz = Base.Cartesian.@ntuple 6 idx -> begin
        a, b = idx == 1 ? (1, 1) : idx == 2 ? (1, 2) : idx == 3 ? (1, 3) : idx == 4 ? (2, 2) : idx == 5 ? (2, 3) : (3, 3)
        acc = 0.0f0
        acc = fma(M[a*4+1] * s2[1], M[b*4+1], acc)
        acc = fma(M[a*4+2] * s2[2], M[b*4+2], acc)
        acc = fma(M[a*4+3] * s2[3], M[b*4+3], acc)
        fma(M[a*4+4] * s2[4], M[b*4+4], acc)
    end
    inv_tt = 1.0f0 / sigma_tt
    dt = time - v(mu, 4)
    alpha = @inbounds(opacity_in[i + 1]) * @fastmath(exp(-0.5f0 * dt * dt * inv_tt))  # __expf
    alpha < MIN_OPACITY && return nothing
    mean3 = (fma(dt * inv_tt, st[1], v(mu, 1)), fma(dt * inv_tt, st[2], v(mu, 2)), fma(dt * inv_tt, st[3], v(mu, 3)))
    cov3 = (sxyz[1] - st[1] * st[1] * inv_tt, sxyz[2] - st[1] * st[2] * inv_tt,
            sxyz[3] - st[1] * st[3] * inv_tt, sxyz[4] - st[2] * st[2] * inv_tt,
            sxyz[5] - st[2] * st[3] * inv_tt, sxyz[6] - st[3] * st[3] * inv_tt)
    px = mean3[1] - cam.cam_pos[1]
    py = mean3[2] - cam.cam_pos[2]
    pz = mean3[3] - cam.cam_pos[3]
    V = cam.view
    t = Base.Cartesian.@ntuple(3, a -> fma(V[(a-1)*3+1], px, fma(V[(a-1)*3+2], py, V[(a-1)*3+3] * pz)))
    t[3] < cam.near_plane && return nothing
    inv_z = 1.0f0 / t[3]
    inv_z2 = inv_z * inv_z
    lim_x = 1.3f0 * (0.5f0 * Float32(cam.width)) / cam.focal_x
    lim_y = 1.3f0 * (0.5f0 * Float32(cam.height)) / cam.focal_y
    tx = t[3] * min(lim_x, max(-lim_x, t[1] * inv_z))
    ty = t[3] * min(lim_y, max(-lim_y, t[2] * inv_z))
    J = (cam.focal_x * inv_z, 0.0f0, -cam.focal_x * tx * inv_z2,
         0.0f0, cam.focal_y * inv_z, -cam.focal_y * ty * inv_z2)
    T = Base.Cartesian.@ntuple 6 ab -> begin
        a = (ab - 1) ÷ 3; b = (ab - 1) % 3
        fma(J[a*3+1], V[b+1], fma(J[a*3+2], V[3+b+1], J[a*3+3] * V[6+b+1]))
    end
    S = (cov3[1], cov3[2], cov3[3], cov3[2], cov3[4], cov3[5], cov3[3], cov3[5], cov3[6])
    TS = Base.Cartesian.@ntuple 6 ab -> begin
        a = (ab - 1) ÷ 3; b = (ab - 1) % 3
        fma(T[a*3+1], S[b+1], fma(T[a*3+2], S[3+b+1], T[a*3+3] * S[6+b+1]))
    end
    ca = 0.3f0; cb = 0.0f0; cc = 0.3f0
    ca = fma(TS[1], T[1], ca); cb = fma(TS[1], T[4], cb); cc = fma(TS[4], T[4], cc)
    ca = fma(TS[2], T[2], ca); cb = fma(TS[2], T[5], cb); cc = fma(TS[5], T[5], cc)
    ca = fma(TS[3], T[3], ca); cb = fma(TS[3], T[6], cb); cc = fma(TS[6], T[6], cc)
    det = fma(ca, cc, -cb * cb)
    det <= 0.0f0 && return nothing
    inv_det = 1.0f0 / det
    mid = 0.5f0 * (ca + cc)
    disc = sqrt(max(0.1f0, fma(mid, mid, -det)))
    radius = ceil(3.0f0 * sqrt(max(mid + disc, mid - disc)))
    mx = fma(cam.focal_x * inv_z, t[1], cam.center_x)
    my = fma(cam.focal_y * inv_z, t[2], cam.center_y)
    if mx + radius < 0.0f0 || mx - radius > Float32(cam.width) ||
       my + radius < 0.0f0 || my - radius > Float32(cam.height)
        return nothing
    end
    inv_len = @fastmath(1.0f0 / sqrt(fma(px, px, fma(py, py, pz * pz))))  # rsqrtf
    dx = px * inv_len; dy = py * inv_len; dz = pz * inv_len
    xx = dx * dx; yy = dy * dy; zz = dz * dz
    xy = dx * dy; yz = dy * dz; xz = dx * dz
    basis = (SH_C0, -SH_C1 * dy, SH_C1 * dz, -SH_C1 * dx,
             SH_C2_0 * xy, SH_C2_1 * yz, SH_C2_2 * (2.0f0 * zz - xx - yy), SH_C2_3 * xz, SH_C2_4 * (xx - yy),
             SH_C3_0 * dy * (3.0f0 * xx - yy), SH_C3_1 * xy * dz, SH_C3_2 * dy * (4.0f0 * zz - xx - yy),
             SH_C3_3 * dz * (2.0f0 * zz - 3.0f0 * xx - 3.0f0 * yy), SH_C3_4 * dx * (4.0f0 * zz - xx - yy),
             SH_C3_5 * dz * (xx - yy), SH_C3_6 * dx * (xx - 3.0f0 * yy))
    rr = 0.0f0; gg = 0.0f0; bb = 0.0f0
    Base.Cartesian.@nexprs 16 c -> begin
        w = basis[c]
        rr = fma(w, @inbounds(sh[((c - 1) * 3 + 0) * n + i + 1]), rr)
        gg = fma(w, @inbounds(sh[((c - 1) * 3 + 1) * n + i + 1]), gg)
        bb = fma(w, @inbounds(sh[((c - 1) * 3 + 2) * n + i + 1]), bb)
    end
    @inbounds begin
        radii[i + 1] = unsafe_trunc(Int32, radius)
        mean2d[2i + 1] = mx
        mean2d[2i + 2] = my
        conic_opacity[i + 1] = f4(cc * inv_det, -cb * inv_det, ca * inv_det, alpha)
        color_depth[i + 1] = f4(max(rr + 0.5f0, 0.0f0), max(gg + 0.5f0, 0.0f0), max(bb + 0.5f0, 0.0f0), t[3])
    end
    return nothing
end

# ------------------------------------------------------------------ device: stage 3
# shared (UInt32 words): s_xy[2*256], s_co[4*256], s_color[4*256], two counters
const SH_XY = 0
const SH_CO = 2 * BLOCK_SIZE
const SH_COL = 6 * BLOCK_SIZE
const SH_CNT = 10 * BLOCK_SIZE
const SH_WORDS = 10 * BLOCK_SIZE + 2

@inline function render_kernel(gi, cam::Camera, mean2d, conic_opacity, color_depth, tile_offsets,
                               tile_list, image, tmpl)
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    g0 = (gi - 1) % Int32
    tile = g0 ÷ Int32(BLOCK_SIZE)
    lane = g0 % Int32(BLOCK_SIZE)
    bxi = tile % cam.tiles_x
    byi = tile ÷ cam.tiles_x
    x = bxi * Int32(BLOCK_X) + lane % Int32(BLOCK_X)
    y = byi * Int32(BLOCK_Y) + lane ÷ Int32(BLOCK_X)
    inside = (x < cam.width) && (y < cam.height)
    done = !inside
    pixf_x = Float32(x) + 0.5f0
    pixf_y = Float32(y) + 0.5f0
    @inbounds begin
        b0 = tile_offsets[tile + 1]
        e0 = tile_offsets[tile + 2]
        rounds = (e0 - b0 + Int32(BLOCK_SIZE) - Int32(1)) ÷ Int32(BLOCK_SIZE)
        transmittance = 1.0f0
        r = 0.0f0; g = 0.0f0; b = 0.0f0
        todo = e0 - b0
        round = Int32(0)
        while round < rounds
            # __syncthreads_count(done): counter round & 1 (zeroed a round earlier)
            cnt = SH_CNT + (round & Int32(1)) + Int32(1)
            if done
                JACC.@atomic :monotonic sh[cnt] += UInt32(1)
            end
            JACC.sync_workgroup()
            sh[cnt] == UInt32(BLOCK_SIZE) && break
            lane == 0 && (sh[SH_CNT + ((round + Int32(1)) & Int32(1)) + Int32(1)] = UInt32(0))
            fetch = b0 + round * Int32(BLOCK_SIZE) + lane
            if fetch < e0
                gid = tile_list[fetch + 1]
                shf[SH_XY + 2lane + 1] = mean2d[2gid + 1]
                shf[SH_XY + 2lane + 2] = mean2d[2gid + 2]
                co = conic_opacity[gid + 1]
                cl = color_depth[gid + 1]
                for k in 1:4
                    shf[SH_CO + 4lane + k] = co[k].value
                    shf[SH_COL + 4lane + k] = cl[k].value
                end
            end
            JACC.sync_workgroup()
            count = min(Int32(BLOCK_SIZE), todo)
            j = Int32(0)
            while j < count && !done
                xyx = shf[SH_XY + 2j + 1]; xyy = shf[SH_XY + 2j + 2]
                cox = shf[SH_CO + 4j + 1]; coy = shf[SH_CO + 4j + 2]
                coz = shf[SH_CO + 4j + 3]; cow = shf[SH_CO + 4j + 4]
                dx = xyx - pixf_x
                dy = xyy - pixf_y
                power = -0.5f0 * fma(cox, dx * dx, coz * dy * dy) - coy * dx * dy
                if !(power > 0.0f0)
                    alpha = min(0.99f0, cow * @fastmath(exp(power)))  # __expf
                    if !(alpha < MIN_OPACITY)
                        weight = alpha * transmittance
                        r = fma(shf[SH_COL + 4j + 1], weight, r)
                        g = fma(shf[SH_COL + 4j + 2], weight, g)
                        b = fma(shf[SH_COL + 4j + 3], weight, b)
                        transmittance *= 1.0f0 - alpha
                        transmittance < MIN_TRANSMITTANCE && (done = true)
                    end
                end
                j += Int32(1)
            end
            JACC.sync_workgroup()
            round += Int32(1)
            todo -= Int32(BLOCK_SIZE)
        end
        if inside
            image[y * cam.width + x + 1] = f4(r, g, b, 1.0f0 - transmittance)
        end
    end
    return nothing
end

# ------------------------------------------------------------------ host reference
function condition_4d_gaussian(mean4, scale4, ql, qr, time)
    lw, lx, ly, lz = ql
    rw, rx, ry, rz = qr
    L = (lw, -lx, -ly, -lz, lx, lw, -lz, ly, ly, lz, lw, -lx, lz, -ly, lx, lw)
    R = (rw, -rx, -ry, -rz, rx, rw, rz, -ry, ry, -rz, rw, rx, rz, ry, -rx, rw)
    M = zeros(Float32, 16)
    for i in 0:3, j in 0:3
        acc = 0.0f0
        for k in 0:3
            acc += L[i*4+k+1] * R[k*4+j+1]
        end
        M[i*4+j+1] = acc
    end
    s2 = (scale4[4] * scale4[4], scale4[1] * scale4[1], scale4[2] * scale4[2], scale4[3] * scale4[3])
    sigma = zeros(Float32, 16)
    for i in 0:3, j in 0:3
        acc = 0.0f0
        for k in 0:3
            acc += M[i*4+k+1] * s2[k+1] * M[j*4+k+1]
        end
        sigma[i*4+j+1] = acc
    end
    sigma_tt = sigma[1]
    inv_tt = 1.0f0 / sigma_tt
    st = (sigma[5], sigma[9], sigma[13])
    dt = time - mean4[4]
    mean3 = ntuple(i -> mean4[i] + dt * st[i] * inv_tt, 3)
    cov3 = (sigma[6] - st[1] * st[1] * inv_tt, sigma[7] - st[1] * st[2] * inv_tt,
            sigma[8] - st[1] * st[3] * inv_tt, sigma[11] - st[2] * st[2] * inv_tt,
            sigma[12] - st[2] * st[3] * inv_tt, sigma[16] - st[3] * st[3] * inv_tt)
    return mean3, cov3, expf(-0.5f0 * dt * dt * inv_tt)
end

function project_gaussian(mean3, cov3, cam::Camera)
    p = (mean3[1] - cam.cam_pos[1], mean3[2] - cam.cam_pos[2], mean3[3] - cam.cam_pos[3])
    V = cam.view
    t = ntuple(i -> V[(i-1)*3+1] * p[1] + V[(i-1)*3+2] * p[2] + V[(i-1)*3+3] * p[3], 3)
    t[3] < cam.near_plane && return nothing
    inv_z = 1.0f0 / t[3]
    inv_z2 = inv_z * inv_z
    lim_x = 1.3f0 * (0.5f0 * Float32(cam.width)) / cam.focal_x
    lim_y = 1.3f0 * (0.5f0 * Float32(cam.height)) / cam.focal_y
    tx = t[3] * min(lim_x, max(-lim_x, t[1] * inv_z))
    ty = t[3] * min(lim_y, max(-lim_y, t[2] * inv_z))
    J = (cam.focal_x * inv_z, 0.0f0, -cam.focal_x * tx * inv_z2,
         0.0f0, cam.focal_y * inv_z, -cam.focal_y * ty * inv_z2)
    T = ntuple(ij -> (i = (ij - 1) ÷ 3; j = (ij - 1) % 3;
                      J[i*3+1] * V[j+1] + J[i*3+2] * V[3+j+1] + J[i*3+3] * V[6+j+1]), 6)
    S = (cov3[1], cov3[2], cov3[3], cov3[2], cov3[4], cov3[5], cov3[3], cov3[5], cov3[6])
    TS = ntuple(ij -> (i = (ij - 1) ÷ 3; j = (ij - 1) % 3;
                       T[i*3+1] * S[j+1] + T[i*3+2] * S[3+j+1] + T[i*3+3] * S[6+j+1]), 6)
    a = 0.0f0; b = 0.0f0; c = 0.0f0
    for k in 1:3
        a += TS[k] * T[k]
        b += TS[k] * T[3+k]
        c += TS[3+k] * T[3+k]
    end
    a += 0.3f0
    c += 0.3f0
    det = a * c - b * b
    det <= 0.0f0 && return nothing
    inv_det = 1.0f0 / det
    conic = (c * inv_det, -b * inv_det, a * inv_det)
    mid = 0.5f0 * (a + c)
    disc = sqrt(max(0.1f0, mid * mid - det))
    radius = ceil(3.0f0 * sqrt(max(mid + disc, mid - disc)))
    m2d = (cam.focal_x * t[1] * inv_z + cam.center_x, cam.focal_y * t[2] * inv_z + cam.center_y)
    return m2d, conic, radius, t[3]
end

function eval_sh(sh, n, index, dir)
    x, y, z = dir
    xx = x * x; yy = y * y; zz = z * z
    xy = x * y; yz = y * z; xz = x * z
    basis = (SH_C0, -SH_C1 * y, SH_C1 * z, -SH_C1 * x,
             SH_C2_0 * xy, SH_C2_1 * yz, SH_C2_2 * (2.0f0 * zz - xx - yy), SH_C2_3 * xz, SH_C2_4 * (xx - yy),
             SH_C3_0 * y * (3.0f0 * xx - yy), SH_C3_1 * xy * z, SH_C3_2 * y * (4.0f0 * zz - xx - yy),
             SH_C3_3 * z * (2.0f0 * zz - 3.0f0 * xx - 3.0f0 * yy), SH_C3_4 * x * (4.0f0 * zz - xx - yy),
             SH_C3_5 * z * (xx - yy), SH_C3_6 * x * (xx - 3.0f0 * yy))
    return ntuple(3) do ch
        acc = 0.0f0
        for c in 0:SH_COEFFS-1
            acc += basis[c+1] * sh[(c*3+ch-1)*n+index+1]
        end
        max(acc + 0.5f0, 0.0f0)
    end
end

function reference_preprocess(s::Scene, cam::Camera, time, mean2d, conic_opacity, color_depth, radii)
    n = s.n
    for i in 0:n-1
        radii[i+1] = 0
        mean2d[2i+1] = mean2d[2i+2] = 0.0f0
        for k in 1:4
            conic_opacity[4i+k] = 0.0f0
            color_depth[4i+k] = 0.0f0
        end
        mean3, cov3, opacity_scale = condition_4d_gaussian(view(s.mean, 4i+1:4i+4), view(s.scale, 4i+1:4i+4),
                                                           Tuple(view(s.quat_l, 4i+1:4i+4)),
                                                           Tuple(view(s.quat_r, 4i+1:4i+4)), time)
        alpha = s.opacity[i+1] * opacity_scale
        alpha < MIN_OPACITY && continue
        pr = project_gaussian(mean3, cov3, cam)
        pr === nothing && continue
        m2d, conic, radius, depth = pr
        if m2d[1] + radius < 0.0f0 || m2d[1] - radius > Float32(cam.width) ||
           m2d[2] + radius < 0.0f0 || m2d[2] - radius > Float32(cam.height)
            continue
        end
        dir = (mean3[1] - cam.cam_pos[1], mean3[2] - cam.cam_pos[2], mean3[3] - cam.cam_pos[3])
        inv_len = 1.0f0 / sqrt(dir[1] * dir[1] + dir[2] * dir[2] + dir[3] * dir[3])
        dir = (dir[1] * inv_len, dir[2] * inv_len, dir[3] * inv_len)
        rgb = eval_sh(s.sh, n, i, dir)
        radii[i+1] = unsafe_trunc(Int32, radius)
        mean2d[2i+1] = m2d[1]; mean2d[2i+2] = m2d[2]
        conic_opacity[4i+1] = conic[1]; conic_opacity[4i+2] = conic[2]
        conic_opacity[4i+3] = conic[3]; conic_opacity[4i+4] = alpha
        color_depth[4i+1] = rgb[1]; color_depth[4i+2] = rgb[2]
        color_depth[4i+3] = rgb[3]; color_depth[4i+4] = depth
    end
end

function tile_range(cam::Camera, mean2d, radii, i)
    r = Float32(radii[i+1])
    x0 = max(Int32(0), unsafe_trunc(Int32, floor((mean2d[2i+1] - r) / Float32(BLOCK_X))))
    x1 = min(cam.tiles_x - Int32(1), unsafe_trunc(Int32, floor((mean2d[2i+1] + r) / Float32(BLOCK_X))))
    y0 = max(Int32(0), unsafe_trunc(Int32, floor((mean2d[2i+2] - r) / Float32(BLOCK_Y))))
    y1 = min(cam.tiles_y - Int32(1), unsafe_trunc(Int32, floor((mean2d[2i+2] + r) / Float32(BLOCK_Y))))
    return x0, x1, y0, y1
end

function build_tile_lists(cam::Camera, n, mean2d, color_depth, radii)
    num_tiles = Int(cam.tiles_x * cam.tiles_y)
    tile_offsets = zeros(Int32, num_tiles + 1)
    counts = zeros(Int32, num_tiles)
    for i in 0:n-1
        radii[i+1] <= 0 && continue
        x0, x1, y0, y1 = tile_range(cam, mean2d, radii, i)
        for ty in y0:y1, tx in x0:x1
            counts[ty*cam.tiles_x+tx+1] += 1
        end
    end
    total = sum(Int.(counts))
    if total > typemax(Int32)
        @printf(stderr, "Too many gaussian/tile intersections (%d); reduce the number of gaussians or the image size\n", total)
        exit(1)
    end
    for t in 1:num_tiles
        tile_offsets[t+1] = tile_offsets[t] + counts[t]
    end
    tile_list = zeros(Int32, tile_offsets[end])
    cursor = tile_offsets[1:end-1]
    for i in 0:n-1
        radii[i+1] <= 0 && continue
        x0, x1, y0, y1 = tile_range(cam, mean2d, radii, i)
        for ty in y0:y1, tx in x0:x1
            t = ty * cam.tiles_x + tx + 1
            tile_list[cursor[t]+1] = i
            cursor[t] += 1
        end
    end
    # keys (depth, index) are distinct, so any sort gives std::sort's order
    for t in 1:num_tiles
        sort!(view(tile_list, tile_offsets[t]+1:tile_offsets[t+1]);
              lt = (a, b) -> (da = color_depth[4a+4]; db = color_depth[4b+4]; da != db ? da < db : a < b))
    end
    return tile_offsets, tile_list
end

function render_tile_rows!(image, cam::Camera, mean2d, conic_opacity, color_depth, tile_offsets, tile_list, ty)
    for tx in 0:cam.tiles_x-1
        tile = ty * cam.tiles_x + tx
        b0 = tile_offsets[tile+1]; e0 = tile_offsets[tile+2]
        for py in 0:BLOCK_Y-1
            y = ty * BLOCK_Y + py
            y >= cam.height && continue
            for px in 0:BLOCK_X-1
                x = tx * BLOCK_X + px
                x >= cam.width && continue
                transmittance = 1.0f0
                r = 0.0f0; g = 0.0f0; b = 0.0f0
                for k in b0:e0-1
                    gi = tile_list[k+1]
                    dx = mean2d[2gi+1] - Float32(x) - 0.5f0
                    dy = mean2d[2gi+2] - Float32(y) - 0.5f0
                    co1 = conic_opacity[4gi+1]; co2 = conic_opacity[4gi+2]
                    co3 = conic_opacity[4gi+3]; co4 = conic_opacity[4gi+4]
                    power = -0.5f0 * (co1 * dx * dx + co3 * dy * dy) - co2 * dx * dy
                    power > 0.0f0 && continue
                    alpha = min(0.99f0, co4 * expf(power))
                    alpha < MIN_OPACITY && continue
                    weight = alpha * transmittance
                    r += color_depth[4gi+1] * weight
                    g += color_depth[4gi+2] * weight
                    b += color_depth[4gi+3] * weight
                    transmittance *= 1.0f0 - alpha
                    transmittance < MIN_TRANSMITTANCE && break
                end
                o = 4 * (y * cam.width + x)
                image[o+1] = r; image[o+2] = g; image[o+3] = b
                image[o+4] = 1.0f0 - transmittance
            end
        end
    end
end

function reference_render(cam::Camera, mean2d, conic_opacity, color_depth, tile_offsets, tile_list, image)
    Threads.@threads for ty in 0:cam.tiles_y-1
        render_tile_rows!(image, cam, mean2d, conic_opacity, color_depth, tile_offsets, tile_list, ty)
    end
end

quadratic_weights(fx) = (0.5f0 * (1.5f0 - fx) * (1.5f0 - fx), 0.75f0 - (fx - 1.0f0) * (fx - 1.0f0),
                         0.5f0 * (fx - 0.5f0) * (fx - 0.5f0))

function neo_hookean_stress(F, p::MpmParams)
    J = F[1] * (F[5] * F[9] - F[6] * F[8]) -
        F[2] * (F[4] * F[9] - F[6] * F[7]) +
        F[3] * (F[4] * F[8] - F[5] * F[7])
    safe_J = abs(J) < 1.0f-6 ? (J < 0.0f0 ? -1.0f-6 : 1.0f-6) : J
    inv_J = 1.0f0 / safe_J
    C = ((F[5] * F[9] - F[6] * F[8]), -(F[4] * F[9] - F[6] * F[7]), (F[4] * F[8] - F[5] * F[7]),
         -(F[2] * F[9] - F[3] * F[8]), (F[1] * F[9] - F[3] * F[7]), -(F[1] * F[8] - F[2] * F[7]),
         (F[2] * F[6] - F[3] * F[5]), -(F[1] * F[6] - F[3] * F[4]), (F[1] * F[5] - F[2] * F[4]))
    coeff = (p.lambda * logf(abs(safe_J)) - p.mu) * inv_J
    P = ntuple(k -> p.mu * F[k] + coeff * C[k], 9)
    s = -p.dt * p.particle_volume * 4.0f0 * p.inv_dx * p.inv_dx
    return ntuple(9) do ij
        i = (ij - 1) ÷ 3; j = (ij - 1) % 3
        acc = 0.0f0
        for k in 0:2
            acc += P[i*3+k+1] * F[j*3+k+1]
        end
        s * acc
    end
end

function host_defgrad(p::MpmParams, C, F0)
    ntuple(9) do ab
        a = (ab - 1) ÷ 3; b = (ab - 1) % 3
        acc = F0[ab]
        for k in 0:2
            acc += p.dt * C[a*3+k+1] * F0[k*3+b+1]
        end
        acc
    end
end

function cell_offset(ix, iy, iz)
    return 4 * ((ix * MPM_GRID + iy) * MPM_GRID + iz)
end

function reference_p2g(s::Scene, p::MpmParams, grid)
    fill!(grid, 0.0f0)
    for i in 0:s.n-1
        x = view(s.mean, 4i+1:4i+3)
        vel = view(s.velocity, 3i+1:3i+3)
        C = Tuple(view(s.affine, 9i+1:9i+9))
        F0 = Tuple(view(s.defgrad, 9i+1:9i+9))
        F = host_defgrad(p, C, F0)
        stress = neo_hookean_stress(F, p)
        affine = ntuple(k -> stress[k] + p.particle_mass * C[k], 9)
        gx = x[1] * p.inv_dx; gy = x[2] * p.inv_dx; gz = x[3] * p.inv_dx
        bx = unsafe_trunc(Int32, floor(gx - 0.5f0))
        by = unsafe_trunc(Int32, floor(gy - 0.5f0))
        bz = unsafe_trunc(Int32, floor(gz - 0.5f0))
        wx = quadratic_weights(gx - Float32(bx))
        wy = quadratic_weights(gy - Float32(by))
        wz = quadratic_weights(gz - Float32(bz))
        for a in 0:2, b in 0:2, c in 0:2
            ix = bx + a; iy = by + b; iz = bz + c
            if ix < 0 || ix >= MPM_GRID || iy < 0 || iy >= MPM_GRID || iz < 0 || iz >= MPM_GRID
                continue
            end
            w = wx[a+1] * wy[b+1] * wz[c+1]
            dpos = ((Float32(a) - (gx - Float32(bx))) * p.dx, (Float32(b) - (gy - Float32(by))) * p.dx,
                    (Float32(c) - (gz - Float32(bz))) * p.dx)
            o = cell_offset(ix, iy, iz)
            for k in 0:2
                impulse = affine[k*3+1] * dpos[1] + affine[k*3+2] * dpos[2] + affine[k*3+3] * dpos[3]
                grid[o+k+1] += w * (p.particle_mass * vel[k+1] + impulse)
            end
            grid[o+4] += w * p.particle_mass
        end
    end
end

function reference_grid_update(p::MpmParams, grid)
    for ix in 0:MPM_GRID-1, iy in 0:MPM_GRID-1, iz in 0:MPM_GRID-1
        o = cell_offset(ix, iy, iz)
        mass = grid[o+4]
        if mass <= 0.0f0
            grid[o+1] = grid[o+2] = grid[o+3] = 0.0f0
            continue
        end
        inv_mass = 1.0f0 / mass
        vv = [grid[o+1] * inv_mass, grid[o+2] * inv_mass, grid[o+3] * inv_mass]
        vv[2] += p.dt * p.gravity
        (ix < p.boundary && vv[1] < 0.0f0) && (vv[1] = 0.0f0)
        (ix >= MPM_GRID - p.boundary && vv[1] > 0.0f0) && (vv[1] = 0.0f0)
        (iy < p.boundary && vv[2] < 0.0f0) && (vv[2] = 0.0f0)
        (iy >= MPM_GRID - p.boundary && vv[2] > 0.0f0) && (vv[2] = 0.0f0)
        (iz < p.boundary && vv[3] < 0.0f0) && (vv[3] = 0.0f0)
        (iz >= MPM_GRID - p.boundary && vv[3] > 0.0f0) && (vv[3] = 0.0f0)
        for k in 1:3
            grid[o+k] = vv[k]
        end
    end
end

function reference_g2p(s::Scene, p::MpmParams, grid)
    for i in 0:s.n-1
        gx = s.mean[4i+1] * p.inv_dx; gy = s.mean[4i+2] * p.inv_dx; gz = s.mean[4i+3] * p.inv_dx
        bx = unsafe_trunc(Int32, floor(gx - 0.5f0))
        by = unsafe_trunc(Int32, floor(gy - 0.5f0))
        bz = unsafe_trunc(Int32, floor(gz - 0.5f0))
        wx = quadratic_weights(gx - Float32(bx))
        wy = quadratic_weights(gy - Float32(by))
        wz = quadratic_weights(gz - Float32(bz))
        new_v = zeros(Float32, 3)
        new_C = zeros(Float32, 9)
        for a in 0:2, b in 0:2, c in 0:2
            ix = bx + a; iy = by + b; iz = bz + c
            if ix < 0 || ix >= MPM_GRID || iy < 0 || iy >= MPM_GRID || iz < 0 || iz >= MPM_GRID
                continue
            end
            w = wx[a+1] * wy[b+1] * wz[c+1]
            o = cell_offset(ix, iy, iz)
            gv = (grid[o+1], grid[o+2], grid[o+3])
            dpos = ((Float32(a) - (gx - Float32(bx))) * p.dx, (Float32(b) - (gy - Float32(by))) * p.dx,
                    (Float32(c) - (gz - Float32(bz))) * p.dx)
            for k in 0:2
                new_v[k+1] += w * gv[k+1]
                for l in 0:2
                    new_C[k*3+l+1] += 4.0f0 * p.inv_dx * p.inv_dx * w * gv[k+1] * dpos[l+1]
                end
            end
        end
        F = host_defgrad(p, new_C, Tuple(view(s.defgrad, 9i+1:9i+9)))
        for k in 1:3
            s.velocity[3i+k] = new_v[k]
            s.mean[4i+k] += p.dt * new_v[k]
        end
        for k in 1:9
            s.affine[9i+k] = new_C[k]
            s.defgrad[9i+k] = F[k]
        end
    end
end

close_enough(a, b, tol) = abs(a - b) <= tol * (1.0f0 + abs(b))

# ------------------------------------------------------------------ main
pack4(src, comps, n) = [f4(src[comps*i+1], src[comps*i+2], src[comps*i+3], comps == 4 ? src[comps*i+4] : 0.0f0)
                        for i in 0:n-1]
pack9(src, n) = [src[9*i+k+1] for k in 0:8 for i in 0:n-1]

function main(args)
    if length(args) != 4
        @printf("Usage: %s <number of gaussians> <image width> <image height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1]); width = parse(Int32, args[2])
    height = parse(Int32, args[3]); repeat = parse(Int, args[4])
    if n <= 0 || width <= 0 || height <= 0 || repeat <= 0
        @printf("Error: number of gaussians, image width, image height, and repeat must all be positive integers (got n=%d, width=%d, height=%d, repeat=%d)\n",
                n, width, height, repeat)
        exit(1)
    end
    cam = setup_camera(width, height)
    mpm = setup_mpm()
    time = 0.5f0
    scene = generate_scene(Int(n))
    num_tiles = Int(cam.tiles_x * cam.tiles_y)
    @printf("Gaussians: %d, image: %d x %d (%d tiles), MPM grid: %d^3\n", n, width, height, num_tiles, MPM_GRID)
    ref_scene = copy(scene)

    d_mean = JACC.array(pack4(scene.mean, 4, n))
    d_scale = JACC.array(pack4(scene.scale, 4, n))
    d_quat_l = JACC.array(pack4(scene.quat_l, 4, n))
    d_quat_r = JACC.array(pack4(scene.quat_r, 4, n))
    d_velocity = JACC.array(pack4(scene.velocity, 3, n))
    d_affine = JACC.array(pack9(scene.affine, n))
    d_defgrad = JACC.array(pack9(scene.defgrad, n))
    d_opacity = JACC.array(scene.opacity)
    d_sh = JACC.array(scene.sh)
    d_gridf = JACC.array(Float32, 4 * Int(MPM_CELLS))
    d_grid4 = reinterpret(Float4, d_gridf)
    num_chunks = length(scene.chunk_block)
    d_chunk_start = JACC.array(scene.chunk_start)
    d_chunk_block = JACC.array(scene.chunk_block)

    d_mean2d = JACC.zeros(Float32, 2 * Int(n))
    d_conic = JACC.array(fill(f4(0.0f0, 0.0f0, 0.0f0, 0.0f0), n))
    d_color = JACC.array(fill(f4(0.0f0, 0.0f0, 0.0f0, 0.0f0), n))
    d_radii = JACC.zeros(Int32, Int(n))
    d_image = JACC.array(fill(f4(0.0f0, 0.0f0, 0.0f0, 0.0f0), Int(width) * Int(height)))

    tmpl_p2g = SharedZeros{Float32,Int(4 * MPM_TILE_CELLS)}()
    mpm_step = () -> begin
        JACC.parallel_for(range = 4 * Int(MPM_CELLS), f = zero_kernel, args = (d_gridf,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_chunks * P2G_BLOCK, f = p2g_kernel,
                          args = (n, mpm, d_chunk_start, d_chunk_block, d_mean, d_velocity, d_affine,
                                  d_defgrad, d_gridf, tmpl_p2g),
                          sync = false, threads = P2G_BLOCK, shmem_size = 4 * 4 * Int(MPM_TILE_CELLS))
        JACC.parallel_for(range = Int(MPM_CELLS), f = grid_kernel, args = (mpm, d_grid4),
                          sync = false, threads = GRID_BLOCK, shmem_size = 0)
        JACC.parallel_for(range = Int(n), f = g2p_kernel,
                          args = (n, mpm, d_mean, d_velocity, d_affine, d_defgrad, d_grid4),
                          sync = false, threads = P2G_BLOCK, shmem_size = 0)
    end

    # stage 1: one MPM step, verified against the reference
    mpm_step()
    JACC.synchronize()
    let
        ref_grid = zeros(Float32, 4 * Int(MPM_CELLS))
        reference_p2g(ref_scene, mpm, ref_grid)
        reference_grid_update(mpm, ref_grid)
        reference_g2p(ref_scene, mpm, ref_grid)
        got = Array(d_mean)
        mpm_errors = 0
        i = 0
        while i < n && mpm_errors == 0
            for k in 1:3
                close_enough(v(got[i+1], k), ref_scene.mean[4i+k], 1.0f-4) || (mpm_errors += 1)
            end
            i += 1
        end
        got = Array(d_velocity)
        i = 0
        while i < n && mpm_errors == 0
            for k in 1:3
                close_enough(v(got[i+1], k), ref_scene.velocity[3i+k], 1.0f-3) || (mpm_errors += 1)
            end
            i += 1
        end
        @printf("MPM step: %s\n", mpm_errors == 0 ? "PASS" : "FAIL")
    end

    t = elapsed_ns() do
        for _ in 1:repeat
            mpm_step()
        end
    end
    @printf("Average execution time of the MPM step (p2g, grid, g2p): %f (us)\n", Float64(t) * 1e-3 / repeat)

    # stage 2: the 4D preprocess, from the undeformed scene
    copyto!(d_mean, pack4(scene.mean, 4, n))
    preprocess = () -> JACC.parallel_for(range = Int(n), f = preprocess_kernel,
                                         args = (n, time, cam, d_mean, d_scale, d_quat_l, d_quat_r, d_opacity,
                                                 d_sh, d_mean2d, d_conic, d_color, d_radii),
                                         sync = false, threads = PREPROCESS_BLOCK, shmem_size = 0)
    preprocess()
    ref_mean2d = zeros(Float32, 2n); ref_conic = zeros(Float32, 4n); ref_color = zeros(Float32, 4n)
    ref_radii = zeros(Int32, n)
    reference_preprocess(scene, cam, time, ref_mean2d, ref_conic, ref_color, ref_radii)
    h_mean2d = Array(d_mean2d)
    h_conic = reinterpret(Float32, Array(d_conic))
    h_color = reinterpret(Float32, Array(d_color))
    h_radii = Array(d_radii)
    pre_errors = 0
    visible = 0
    i = 0
    while i < n && pre_errors == 0
        ref_radii[i+1] > 0 && (visible += 1)
        abs(h_radii[i+1] - ref_radii[i+1]) > 1 && (pre_errors += 1)
        if !(ref_radii[i+1] == 0 || h_radii[i+1] == 0)
            for k in 1:2
                close_enough(h_mean2d[2i+k], ref_mean2d[2i+k], 1.0f-3) || (pre_errors += 1)
            end
            for k in 1:4
                close_enough(h_conic[4i+k], ref_conic[4i+k], 1.0f-3) || (pre_errors += 1)
                close_enough(h_color[4i+k], ref_color[4i+k], 1.0f-3) || (pre_errors += 1)
            end
        end
        i += 1
    end
    @printf("4D preprocess (%d of %d gaussians visible): %s\n", visible, n, pre_errors == 0 ? "PASS" : "FAIL")
    tile_offsets, tile_list = build_tile_lists(cam, Int(n), ref_mean2d, ref_color, ref_radii)
    h_ref_image = zeros(Float32, 4 * Int(width) * Int(height))
    reference_render(cam, ref_mean2d, ref_conic, ref_color, tile_offsets, tile_list, h_ref_image)

    t = elapsed_ns() do
        for _ in 1:repeat
            preprocess()
        end
    end
    @printf("Average execution time of the 4D preprocess kernel: %f (us)\n", Float64(t) * 1e-3 / repeat)

    # stage 3: the tile rasterizer, fed the reference splats
    copyto!(d_mean2d, ref_mean2d)
    copyto!(d_conic, collect(reinterpret(Float4, ref_conic)))
    copyto!(d_color, collect(reinterpret(Float4, ref_color)))
    d_tile_offsets = JACC.array(tile_offsets)
    d_tile_list = JACC.array(isempty(tile_list) ? Int32[0] : tile_list)
    @printf("Gaussian instances after tiling: %d (%.1f per tile)\n", length(tile_list),
            length(tile_list) / num_tiles)
    tmpl_r = SharedZeros{UInt32,SH_WORDS}()
    render = () -> JACC.parallel_for(range = num_tiles * BLOCK_SIZE, f = render_kernel,
                                     args = (cam, d_mean2d, d_conic, d_color, d_tile_offsets, d_tile_list,
                                             d_image, tmpl_r),
                                     sync = false, threads = BLOCK_SIZE, shmem_size = 4 * SH_WORDS)
    fill!(d_image, f4(0.0f0, 0.0f0, 0.0f0, 0.0f0))
    render()
    h_image = reinterpret(Float32, Array(d_image))
    render_errors = 0
    k = 1
    while k <= length(h_image) && render_errors == 0
        close_enough(h_image[k], h_ref_image[k], 1.0f-3) || (render_errors += 1)
        k += 1
    end
    @printf("Rasterizer: %s\n", render_errors == 0 ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            render()
        end
    end
    @printf("Average execution time of the rasterizer kernel: %f (us)\n", Float64(t) * 1e-3 / repeat)
    return 0
end

main(ARGS)
