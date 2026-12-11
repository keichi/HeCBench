# svt: sparse-volume TSDF ray casting (two-level DDA), one ray per work item.
# Ported from svt-cuda. Usage: julia --project=../jacc-common main.jl [spheres] [width] [height] [reps]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_X = Int32(16)
const BLOCK_Y = Int32(16)
const LEAF_LOG2 = Int32(3)
const LEAF_DIM = Int32(1) << LEAF_LOG2
const LEAF_MASK = LEAF_DIM - Int32(1)
const LEAF_VOXELS = LEAF_DIM * LEAF_DIM * LEAF_DIM
const GRID_DIM = Int32(64)
const GRID_BLOCKS = GRID_DIM * GRID_DIM * GRID_DIM
const VOXEL_DIM = GRID_DIM * LEAF_DIM
const VOXEL_SIZE = 1.0f0 / VOXEL_DIM
const BLOCK_W = LEAF_DIM * VOXEL_SIZE
const TRUNC_DIST = 4.0f0 * VOXEL_SIZE
const MAX_SPHERES = 32
const BG_COLOR = 0.1f0

struct Camera
    eye::NTuple{3, Float32}
    right::NTuple{3, Float32}
    up::NTuple{3, Float32}
    forward::NTuple{3, Float32}
    fov_scale::Float32
    inv_width::Float32
    inv_height::Float32
    width::Int32
    height::Int32
end

# glibc float math for host values that feed the camera (as the C++ host does)
sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
tanf(x::Float32) = ccall((:tanf, "libm.so.6"), Float32, (Float32,), x)

# --- deterministic RNG (xorshift32) and scene ---------------------------------

function rng_uniform(state::Base.RefValue{UInt32})
    s = state[]
    s ⊻= s << 13
    s ⊻= s >> 17
    s ⊻= s << 5
    state[] = s
    return Float32(s >> 8) * (1.0f0 / 16777216.0f0)
end

function generate_spheres(n)
    state = Ref(UInt32(42))
    sp = NTuple{4, Float32}[]
    for _ in 1:n
        cx = 0.15f0 + 0.7f0 * rng_uniform(state)
        cy = 0.15f0 + 0.7f0 * rng_uniform(state)
        cz = 0.15f0 + 0.7f0 * rng_uniform(state)
        r = 0.05f0 + 0.12f0 * rng_uniform(state)
        push!(sp, (cx, cy, cz, r))
    end
    return sp
end

sphere_sdf(x, y, z, s) = (dx = x - s[1]; dy = y - s[2]; dz = z - s[3]; sqrt(dx * dx + dy * dy + dz * dz) - s[4])

function scene_sdf(x, y, z, spheres)
    d = floatmax(Float32)
    for s in spheres
        d = min(d, sphere_sdf(x, y, z, s))
    end
    return d
end

function build_volume(spheres)
    block_offset = Vector{Int32}(undef, GRID_BLOCKS)
    num_active = Int32(0)
    block_diag = sqrt(3.0f0) * 0.5f0 * BLOCK_W
    for bx in Int32(0):GRID_DIM-1, by in Int32(0):GRID_DIM-1, bz in Int32(0):GRID_DIM-1
        bi = (bx * GRID_DIM + by) * GRID_DIM + bz
        cx = (bx + 0.5f0) * BLOCK_W
        cy = (by + 0.5f0) * BLOCK_W
        cz = (bz + 0.5f0) * BLOCK_W
        active = any(s -> abs(sphere_sdf(cx, cy, cz, s)) < TRUNC_DIST + block_diag, spheres)
        block_offset[bi+1] = active ? (num_active += Int32(1)) - Int32(1) : Int32(-1)
    end
    leaf_data = Vector{Float32}(undef, Int(num_active) * LEAF_VOXELS)
    Threads.@threads for bx in Int32(0):GRID_DIM-1
        for by in Int32(0):GRID_DIM-1, bz in Int32(0):GRID_DIM-1
            bi = (bx * GRID_DIM + by) * GRID_DIM + bz
            off = block_offset[bi+1]
            off < 0 && continue
            bx0 = bx * BLOCK_W; by0 = by * BLOCK_W; bz0 = bz * BLOCK_W
            for lx in Int32(0):LEAF_DIM-1, ly in Int32(0):LEAF_DIM-1, lz in Int32(0):LEAF_DIM-1
                x = bx0 + (lx + 0.5f0) * VOXEL_SIZE
                y = by0 + (ly + 0.5f0) * VOXEL_SIZE
                z = bz0 + (lz + 0.5f0) * VOXEL_SIZE
                d = scene_sdf(x, y, z, spheres)
                d = max(-1.0f0, min(1.0f0, d / TRUNC_DIST))
                li = (lx * LEAF_DIM + ly) * LEAF_DIM + lz
                leaf_data[Int(off)*LEAF_VOXELS+li+1] = d
            end
        end
    end
    @printf("Sparse volume: %d active blocks out of %d (%.1f%% occupancy)\n",
            num_active, GRID_BLOCKS, 100.0f0 * num_active / GRID_BLOCKS)
    return block_offset, leaf_data, num_active
end

function setup_camera(width, height)
    target = (0.5f0, 0.5f0, 0.5f0)
    yaw = 0.4f0; pitch = 0.3f0; dist = 2.0f0
    f = (sinf(yaw) * cosf(pitch), sinf(pitch), cosf(yaw) * cosf(pitch))
    eye = ntuple(k -> target[k] - dist * f[k], 3)
    fn = sqrt(f[1] * f[1] + f[2] * f[2] + f[3] * f[3])
    fw = ntuple(k -> f[k] / fn, 3)
    up_w = (0.0f0, 1.0f0, 0.0f0)
    r = (fw[2] * up_w[3] - fw[3] * up_w[2],
         fw[3] * up_w[1] - fw[1] * up_w[3],
         fw[1] * up_w[2] - fw[2] * up_w[1])
    rn = sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    r = ntuple(k -> r[k] / rn, 3)
    up = (r[2] * fw[3] - r[3] * fw[2],
          r[3] * fw[1] - r[1] * fw[3],
          r[1] * fw[2] - r[2] * fw[1])
    fov = tanf(45.0f0 * 0.5f0 * 3.14159265f0 / 180.0f0)
    return Camera(eye, r, up, fw, fov, 1.0f0 / width, 1.0f0 / height, Int32(width), Int32(height))
end

# --- ray casting, shared by kernel (DEV = true) and reference (DEV = false) ---
# Where svt-cuda's device code and reference.h differ, DEV selects:
# rsqrtf vs sqrtf + divide, +-1e30 vs +-FLT_MAX box init, leaf_base read vs
# global lookup (same value), normal threshold 1e-12 on |n|^2 vs 1e-6 on |n|.

@inline function lookup_tsdf(block_offset, leaf_data, vx::Int32, vy::Int32, vz::Int32)
    if vx < 0 || vx >= VOXEL_DIM || vy < 0 || vy >= VOXEL_DIM || vz < 0 || vz >= VOXEL_DIM
        return 1.0f0
    end
    bx = vx >> LEAF_LOG2; by = vy >> LEAF_LOG2; bz = vz >> LEAF_LOG2
    bi = (bx * GRID_DIM + by) * GRID_DIM + bz
    off = @inbounds block_offset[bi+1]
    off < 0 && return 1.0f0
    lx = vx & LEAF_MASK; ly = vy & LEAF_MASK; lz = vz & LEAF_MASK
    return @inbounds leaf_data[Int(off)*LEAF_VOXELS+(lx*LEAF_DIM+ly)*LEAF_DIM+lz+1]
end

@inline function generate_ray(cam::Camera, px::Int32, py::Int32, ::Val{DEV}) where {DEV}
    aspect = Float32(cam.width) * cam.inv_height
    u = (2.0f0 * (px + 0.5f0) * cam.inv_width - 1.0f0) * cam.fov_scale * aspect
    v = (2.0f0 * (py + 0.5f0) * cam.inv_height - 1.0f0) * cam.fov_scale
    d1 = u * cam.right[1] + v * cam.up[1] + cam.forward[1]
    d2 = u * cam.right[2] + v * cam.up[2] + cam.forward[2]
    d3 = u * cam.right[3] + v * cam.up[3] + cam.forward[3]
    n2 = d1 * d1 + d2 * d2 + d3 * d3
    if DEV
        inv_dn = @fastmath 1.0f0 / sqrt(n2)   # rsqrtf
        return cam.eye, (d1 * inv_dn, d2 * inv_dn, d3 * inv_dn)
    else
        dn = sqrt(n2)
        return cam.eye, (d1 / dn, d2 / dn, d3 / dn)
    end
end

@inline function box_axis(o, d, tmin, tmax)
    if abs(d) < 1.0f-8
        return (o < 0.0f0 || o > 1.0f0), tmin, tmax
    end
    inv = 1.0f0 / d
    t1 = -o * inv
    t2 = (1.0f0 - o) * inv
    if t1 > t2
        t1, t2 = t2, t1
    end
    return false, max(tmin, t1), min(tmax, t2)
end

@inline function ray_box(o, d, ::Val{DEV}) where {DEV}
    big = DEV ? 1.0f30 : floatmax(Float32)
    tmin = -big; tmax = big
    miss, tmin, tmax = box_axis(o[1], d[1], tmin, tmax); miss && return false, 0.0f0, 0.0f0
    miss, tmin, tmax = box_axis(o[2], d[2], tmin, tmax); miss && return false, 0.0f0, 0.0f0
    miss, tmin, tmax = box_axis(o[3], d[3], tmin, tmax); miss && return false, 0.0f0, 0.0f0
    t_near = max(tmin, 0.0f0)
    return t_near < tmax, t_near, tmax
end

@inline clampi(x, hi) = min(hi, max(Int32(0), x))
@inline clamp01(x) = max(0.0f0, min(x, 1.0f0 - 1.0f-6))

# returns (hit, t, nx, ny, nz)
@inline function cast_ray(o, d, block_offset, leaf_data, dev::Val{DEV}) where {DEV}
    ok, t_near, t_far = ray_box(o, d, dev)
    ok || return false, 0.0f0, 0.0f0, 0.0f0, 0.0f0

    inv0 = abs(d[1]) > 1.0f-8 ? 1.0f0 / d[1] : 1.0f8
    inv1 = abs(d[2]) > 1.0f-8 ? 1.0f0 / d[2] : 1.0f8
    inv2 = abs(d[3]) > 1.0f-8 ? 1.0f0 / d[3] : 1.0f8
    st0 = d[1] >= 0.0f0 ? Int32(1) : Int32(-1)
    st1 = d[2] >= 0.0f0 ? Int32(1) : Int32(-1)
    st2 = d[3] >= 0.0f0 ? Int32(1) : Int32(-1)

    e0 = clamp01(o[1] + t_near * d[1])
    e1 = clamp01(o[2] + t_near * d[2])
    e2 = clamp01(o[3] + t_near * d[3])

    b0 = clampi(unsafe_trunc(Int32, e0 / BLOCK_W), GRID_DIM - Int32(1))
    b1 = clampi(unsafe_trunc(Int32, e1 / BLOCK_W), GRID_DIM - Int32(1))
    b2 = clampi(unsafe_trunc(Int32, e2 / BLOCK_W), GRID_DIM - Int32(1))
    tM0 = t_near + ((st0 > 0 ? (b0 + Int32(1)) * BLOCK_W : b0 * BLOCK_W) - e0) * inv0
    tM1 = t_near + ((st1 > 0 ? (b1 + Int32(1)) * BLOCK_W : b1 * BLOCK_W) - e1) * inv1
    tM2 = t_near + ((st2 > 0 ? (b2 + Int32(1)) * BLOCK_W : b2 * BLOCK_W) - e2) * inv2
    tD0 = abs(BLOCK_W * inv0)
    tD1 = abs(BLOCK_W * inv1)
    tD2 = abs(BLOCK_W * inv2)

    t_block = t_near

    s = Int32(0)
    while s < GRID_DIM * Int32(3)
        if b0 < 0 || b0 >= GRID_DIM || b1 < 0 || b1 >= GRID_DIM || b2 < 0 || b2 >= GRID_DIM
            break
        end
        t_next = min(min(tM0, tM1), min(tM2, t_far))
        off = @inbounds block_offset[(b0*GRID_DIM+b1)*GRID_DIM+b2+1]

        if off >= 0
            ve0 = clamp01(o[1] + t_block * d[1])
            ve1 = clamp01(o[2] + t_block * d[2])
            ve2 = clamp01(o[3] + t_block * d[3])
            bo0 = b0 * BLOCK_W; bo1 = b1 * BLOCK_W; bo2 = b2 * BLOCK_W
            v0 = clampi(unsafe_trunc(Int32, (ve0 - bo0) / VOXEL_SIZE), LEAF_DIM - Int32(1))
            v1 = clampi(unsafe_trunc(Int32, (ve1 - bo1) / VOXEL_SIZE), LEAF_DIM - Int32(1))
            v2 = clampi(unsafe_trunc(Int32, (ve2 - bo2) / VOXEL_SIZE), LEAF_DIM - Int32(1))
            vtM0 = t_block + ((st0 > 0 ? (v0 + Int32(1)) * VOXEL_SIZE + bo0 : v0 * VOXEL_SIZE + bo0) - ve0) * inv0
            vtM1 = t_block + ((st1 > 0 ? (v1 + Int32(1)) * VOXEL_SIZE + bo1 : v1 * VOXEL_SIZE + bo1) - ve1) * inv1
            vtM2 = t_block + ((st2 > 0 ? (v2 + Int32(1)) * VOXEL_SIZE + bo2 : v2 * VOXEL_SIZE + bo2) - ve2) * inv2
            vtD0 = abs(VOXEL_SIZE * inv0)
            vtD1 = abs(VOXEL_SIZE * inv1)
            vtD2 = abs(VOXEL_SIZE * inv2)

            g0 = b0 * LEAF_DIM + v0
            g1 = b1 * LEAF_DIM + v1
            g2 = b2 * LEAF_DIM + v2

            base = Int(off) * LEAF_VOXELS
            prev = DEV ? (@inbounds leaf_data[base+(v0*LEAF_DIM+v1)*LEAF_DIM+v2+1]) :
                   lookup_tsdf(block_offset, leaf_data, g0, g1, g2)
            prev_t = t_block

            vs = Int32(0)
            while vs < LEAF_DIM * Int32(3)
                if vtM0 <= vtM1 && vtM0 <= vtM2
                    cur_t = vtM0; v0 += st0; g0 += st0; vtM0 += vtD0
                elseif vtM1 <= vtM2
                    cur_t = vtM1; v1 += st1; g1 += st1; vtM1 += vtD1
                else
                    cur_t = vtM2; v2 += st2; g2 += st2; vtM2 += vtD2
                end
                left_leaf = v0 < 0 || v0 >= LEAF_DIM || v1 < 0 || v1 >= LEAF_DIM || v2 < 0 || v2 >= LEAF_DIM
                cur = (DEV && !left_leaf) ? (@inbounds leaf_data[base+(v0*LEAF_DIM+v1)*LEAF_DIM+v2+1]) :
                      lookup_tsdf(block_offset, leaf_data, g0, g1, g2)

                if prev > 0.0f0 && cur <= 0.0f0
                    alpha = prev / (prev - cur)
                    ht = prev_t + alpha * (cur_t - prev_t)
                    o1 = Int32(1)
                    nx = lookup_tsdf(block_offset, leaf_data, g0 + o1, g1, g2) -
                         lookup_tsdf(block_offset, leaf_data, g0 - o1, g1, g2)
                    ny = lookup_tsdf(block_offset, leaf_data, g0, g1 + o1, g2) -
                         lookup_tsdf(block_offset, leaf_data, g0, g1 - o1, g2)
                    nz = lookup_tsdf(block_offset, leaf_data, g0, g1, g2 + o1) -
                         lookup_tsdf(block_offset, leaf_data, g0, g1, g2 - o1)
                    nn2 = nx * nx + ny * ny + nz * nz
                    if DEV
                        if nn2 > 1.0f-12
                            inv_nn = @fastmath 1.0f0 / sqrt(nn2)   # rsqrtf
                            nx *= inv_nn; ny *= inv_nn; nz *= inv_nn
                        else
                            nx = 0.0f0; ny = 1.0f0; nz = 0.0f0
                        end
                    else
                        nn = sqrt(nn2)
                        if nn > 1.0f-6
                            nx /= nn; ny /= nn; nz /= nn
                        else
                            nx = 0.0f0; ny = 1.0f0; nz = 0.0f0
                        end
                    end
                    return true, ht, nx, ny, nz
                end
                prev = cur
                prev_t = cur_t
                (left_leaf || cur_t > t_next) && break
                vs += Int32(1)
            end
        end

        t_block = t_next
        if tM0 <= tM1 && tM0 <= tM2
            b0 += st0; tM0 += tD0
        elseif tM1 <= tM2
            b1 += st1; tM1 += tD1
        else
            b2 += st2; tM2 += tD2
        end
        s += Int32(1)
    end
    return false, 0.0f0, 0.0f0, 0.0f0, 0.0f0
end

@inline function shade_pixel!(image, cam, px::Int32, py::Int32, block_offset, leaf_data, dev)
    o, d = generate_ray(cam, px, py, dev)
    hit, ht, nx, ny, nz = cast_ray(o, d, block_offset, leaf_data, dev)
    p = 4 * (Int(py) * cam.width + px)
    if hit
        ndotl = nx * 0.57735f0 + ny * 0.57735f0 + nz * 0.57735f0
        shade = 0.2f0 + 0.8f0 * max(0.0f0, ndotl)
        @inbounds image[p+1] = shade; @inbounds image[p+2] = shade
        @inbounds image[p+3] = shade; @inbounds image[p+4] = ht
    else
        @inbounds image[p+1] = BG_COLOR; @inbounds image[p+2] = BG_COLOR
        @inbounds image[p+3] = BG_COLOR; @inbounds image[p+4] = 0.0f0
    end
    return nothing
end

# Each run of 256 items covers one 16x16 block of the original 2D grid.
@inline function raycast_kernel(i, cam, nbx, block_offset, leaf_data, image)
    idx = (i - 1) % Int32
    blk = idx >> 8
    t = idx & Int32(255)
    by, bx = divrem(blk, nbx)
    px = bx * BLOCK_X + (t & Int32(15))
    py = by * BLOCK_Y + (t >> 4)
    (px >= cam.width || py >= cam.height) && return nothing
    shade_pixel!(image, cam, px, py, block_offset, leaf_data, Val(true))
end

function reference_render!(image, cam, block_offset, leaf_data)
    Threads.@threads for py in Int32(0):cam.height-Int32(1)
        for px in Int32(0):cam.width-Int32(1)
            shade_pixel!(image, cam, px, py, block_offset, leaf_data, Val(false))
        end
    end
end

close_enough(a, b, tol) = abs(a - b) <= tol * (1.0f0 + abs(b))

function main(args)
    num_spheres = length(args) > 0 ? parse(Int, args[1]) : 12
    width = length(args) > 1 ? parse(Int, args[2]) : 1280
    height = length(args) > 2 ? parse(Int, args[3]) : 720
    reps = length(args) > 3 ? parse(Int, args[4]) : 100
    num_spheres = min(num_spheres, MAX_SPHERES)
    if num_spheres <= 0 || width <= 0 || height <= 0 || reps <= 0
        println(stderr, "Spheres, width, height, and reps must all be positive")
        exit(1)
    end
    @printf("Spheres=%d  Image=%dx%d  Reps=%d\n", num_spheres, width, height, reps)

    spheres = generate_spheres(num_spheres)
    block_offset, leaf_data, num_active = build_volume(spheres)
    cam = setup_camera(width, height)
    npix = width * height

    ref = zeros(Float32, 4 * npix)
    reference_render!(ref, cam, block_offset, leaf_data)
    ref_hits = count(i -> ref[4*i] > 0.0f0, 1:npix)
    @printf("Reference: %d / %d pixels hit a surface\n", ref_hits, npix)

    d_block = JACC.array(block_offset)
    d_leaf = JACC.array(leaf_data)
    d_image = JACC.array(Float32, 4 * npix)

    nbx = Int32(cld(width, BLOCK_X))
    nby = Int32(cld(height, BLOCK_Y))
    launch() = JACC.parallel_for(range = Int(nbx) * nby * 256, f = raycast_kernel,
                                 args = (cam, nbx, d_block, d_leaf, d_image),
                                 sync = false, shmem_size = 0, threads = 256)

    # warmup (as the original: reps launches)
    for _ in 1:reps
        launch()
    end
    JACC.synchronize()

    gpu = Array(d_image)
    mismatches = 0
    for i in 0:npix-1
        pm = false
        for c in 1:4
            pm |= !close_enough(gpu[4*i+c], ref[4*i+c], 1.0f-2)
        end
        mismatches += pm
    end
    allowed = trunc(Int, npix * 1e-4) + 1
    pass = mismatches <= allowed
    @printf("Raycast: %s\n", pass ? "PASS" : "FAIL")
    if mismatches > 0
        @printf("  %d / %d pixels differ (allowed %d)\n", mismatches, npix, allowed)
    end

    ns = elapsed_ns() do
        for _ in 1:reps
            launch()
        end
    end
    ms = Float32(ns / 1e6)
    @printf("Average Raycast time: %.3f ms\n", ms / reps)
end

main(ARGS)
