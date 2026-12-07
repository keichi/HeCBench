# aobench: ambient occlusion renderer (three spheres and a plane), 256x256 image.
# Ported from aobench-cuda (same as aobench-omp). Usage: julia --project=../jacc-common main.jl <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WIDTH = 256
const HEIGHT = 256
const NSUBSAMPLES = 2
const NAO_SAMPLES = Int32(8)
const BLOCK_SIZE = Int32(16)

struct Vec
    x::Float32
    y::Float32
    z::Float32
end

# Isect is updated through a pointer in the original; here the functions return the new value.
struct Isect
    t::Float32
    p::Vec
    n::Vec
    hit::Int32
end

struct Sphere
    center::Vec
    radius::Float32
end

struct Plane
    p::Vec
    n::Vec
end

struct Ray
    org::Vec
    dir::Vec
end

# The CUDA build uses -use_fast_math (approximate sqrt/div/sin/cos, flush to zero);
# the device functions are marked @fastmath to match (the image is byte-identical
# to the CUDA one, and the kernel was 2-3x slower without it).
const VZERO = Vec(0.0f0, 0.0f0, 0.0f0)
const NO_HIT = Isect(1.0f17, VZERO, VZERO, Int32(0))

@inline vdot(v0::Vec, v1::Vec) = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z

@inline vcross(v0::Vec, v1::Vec) =
    Vec(v0.y * v1.z - v0.z * v1.y, v0.z * v1.x - v0.x * v1.z, v0.x * v1.y - v0.y * v1.x)

@inline @fastmath function vnormalize(c::Vec)
    length = sqrt(vdot(c, c))
    if abs(length) > 1.0f-17
        return Vec(c.x / length, c.y / length, c.z / length)
    end
    return c
end

@inline @fastmath function ray_sphere_intersect(isect::Isect, ray::Ray, sphere::Sphere)
    rs = Vec(ray.org.x - sphere.center.x, ray.org.y - sphere.center.y, ray.org.z - sphere.center.z)

    B = vdot(rs, ray.dir)
    C = vdot(rs, rs) - sphere.radius * sphere.radius
    D = B * B - C

    if D > 0.0f0
        t = -B - sqrt(D)

        if (t > 0.0f0) && (t < isect.t)
            p = Vec(ray.org.x + ray.dir.x * t, ray.org.y + ray.dir.y * t, ray.org.z + ray.dir.z * t)
            n = Vec(p.x - sphere.center.x, p.y - sphere.center.y, p.z - sphere.center.z)
            return Isect(t, p, vnormalize(n), Int32(1))
        end
    end
    return isect
end

@inline @fastmath function ray_plane_intersect(isect::Isect, ray::Ray, plane::Plane)
    d = -vdot(plane.p, plane.n)
    v = vdot(ray.dir, plane.n)

    abs(v) < 1.0f-17 && return isect

    t = -(vdot(ray.org, plane.n) + d) / v

    if (t > 0.0f0) && (t < isect.t)
        p = Vec(ray.org.x + ray.dir.x * t, ray.org.y + ray.dir.y * t, ray.org.z + ray.dir.z * t)
        return Isect(t, p, plane.n, Int32(1))
    end
    return isect
end

@inline function orthoBasis(n::Vec)
    b2 = n
    if (n.x < 0.6f0) && (n.x > -0.6f0)
        b1 = Vec(1.0f0, 0.0f0, 0.0f0)
    elseif (n.y < 0.6f0) && (n.y > -0.6f0)
        b1 = Vec(0.0f0, 1.0f0, 0.0f0)
    elseif (n.z < 0.6f0) && (n.z > -0.6f0)
        b1 = Vec(0.0f0, 0.0f0, 1.0f0)
    else
        b1 = Vec(1.0f0, 0.0f0, 0.0f0)
    end

    b0 = vnormalize(vcross(b1, b2))
    b1 = vnormalize(vcross(b2, b0))
    return b0, b1, b2
end

# RNG class: xorshift on an unsigned int; returns (new state, value in [0, 1)).
@inline function rng_next(x::UInt32)
    x ⊻= x >> 6
    x ⊻= x << 17
    x ⊻= x >> 9
    return x
end

@inline function rng_float(x::UInt32)
    x = rng_next(x)
    fmask = UInt32((1 << 23) - 1)
    f = reinterpret(Float32, (x & fmask) | 0x3f800000)
    return x, f - 1.0f0
end

@inline @fastmath function ambient_occlusion(isect::Isect, s1::Sphere, s2::Sphere, s3::Sphere, plane::Plane, rng::UInt32)
    ntheta = NAO_SAMPLES
    nphi = NAO_SAMPLES
    eps = 0.0001f0

    p = Vec(isect.p.x + eps * isect.n.x, isect.p.y + eps * isect.n.y, isect.p.z + eps * isect.n.z)

    b0, b1, b2 = orthoBasis(isect.n)

    occlusion = 0.0f0

    for j in Int32(0):(ntheta - Int32(1))
        for i in Int32(0):(nphi - Int32(1))
            rng, r1 = rng_float(rng)
            rng, r2 = rng_float(rng)

            theta = sqrt(r1)
            phi = 2.0f0 * Float32(pi) * r2
            x = cos(phi) * theta
            y = sin(phi) * theta
            z = sqrt(1.0f0 - theta * theta)

            # local -> global
            rx = x * b0.x + y * b1.x + z * b2.x
            ry = x * b0.y + y * b1.y + z * b2.y
            rz = x * b0.z + y * b1.z + z * b2.z

            ray = Ray(p, Vec(rx, ry, rz))

            occIsect = NO_HIT
            occIsect = ray_sphere_intersect(occIsect, ray, s1)
            occIsect = ray_sphere_intersect(occIsect, ray, s2)
            occIsect = ray_sphere_intersect(occIsect, ray, s3)
            occIsect = ray_plane_intersect(occIsect, ray, plane)

            occIsect.hit != Int32(0) && (occlusion += 1.0f0)
        end
    end

    occlusion = (Float32(ntheta * nphi) - occlusion) / Float32(ntheta * nphi)
    return Vec(occlusion, occlusion, occlusion), rng
end

@inline function clamp_u8(f::Float32)
    i = unsafe_trunc(Int32, f * 255.5f0)
    i < 0 && (i = Int32(0))
    i > 255 && (i = Int32(255))
    return i % UInt8
end

function init_scene()
    spheres = [Sphere(Vec(-2.0f0, 0.0f0, -3.5f0), 0.5f0),
               Sphere(Vec(-0.5f0, 0.0f0, -3.0f0), 0.5f0),
               Sphere(Vec(1.0f0, 0.0f0, -2.2f0), 0.5f0)]
    plane = Plane(Vec(0.0f0, -0.5f0, 0.0f0), Vec(0.0f0, 1.0f0, 0.0f0))
    return spheres, plane
end

function saveppm(fname, w, h, img)
    try
        open(fname, "w") do fp
            write(fp, "P6\n")
            write(fp, "$w $h\n")
            write(fp, "255\n")
            write(fp, img)
        end
    catch
        @printf("Failed to open the file %s\n", fname)
    end
end

# One work item per pixel; each run of 256 consecutive items covers one of the
# original's 16x16 thread blocks.
@fastmath function render_kernel(i, fimg, spheres, plane::Plane, h::Int32, w::Int32, nsubsamples::Int32)
    nbx = (w + BLOCK_SIZE - Int32(1)) ÷ BLOCK_SIZE
    blk, t = divrem((i - 1) % Int32, BLOCK_SIZE * BLOCK_SIZE)
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(t, BLOCK_SIZE)
    x = bx * BLOCK_SIZE + tx
    y = by * BLOCK_SIZE + ty
    if y < h && x < w
        @inbounds s1 = spheres[1]
        @inbounds s2 = spheres[2]
        @inbounds s3 = spheres[3]
        rng = (y * w + x) % UInt32
        s0 = 0.0f0
        sc1 = 0.0f0
        sc2 = 0.0f0

        for v in Int32(0):(nsubsamples - Int32(1))
            for u in Int32(0):(nsubsamples - Int32(1))
                px = (Float32(x) + (Float32(u) / Float32(nsubsamples)) - (Float32(w) / 2.0f0)) / (Float32(w) / 2.0f0)
                py = -(Float32(y) + (Float32(v) / Float32(nsubsamples)) - (Float32(h) / 2.0f0)) / (Float32(h) / 2.0f0)

                ray = Ray(VZERO, vnormalize(Vec(px, py, -1.0f0)))

                isect = NO_HIT
                isect = ray_sphere_intersect(isect, ray, s1)
                isect = ray_sphere_intersect(isect, ray, s2)
                isect = ray_sphere_intersect(isect, ray, s3)
                isect = ray_plane_intersect(isect, ray, plane)

                if isect.hit != Int32(0)
                    col, rng = ambient_occlusion(isect, s1, s2, s3, plane, rng)
                    s0 += col.x
                    sc1 += col.y
                    sc2 += col.z
                end
            end
        end
        nn = Float32(nsubsamples * nsubsamples)
        base = Int32(3) * (y * w + x)
        @inbounds fimg[base + Int32(1)] = clamp_u8(s0 / nn)
        @inbounds fimg[base + Int32(2)] = clamp_u8(sc1 / nn)
        @inbounds fimg[base + Int32(3)] = clamp_u8(sc2 / nn)
    end
    return nothing
end

# Device time of the kernel only, as the original (allocation and copies are outside).
function render(img, w, h, nsubsamples, spheres, plane)
    image_size = w * h * 3
    d_img = JACC.zeros(UInt8, image_size)
    d_spheres = JACC.array(spheres)
    nbx = cld(w, Int(BLOCK_SIZE))
    nby = cld(h, Int(BLOCK_SIZE))
    n = nbx * nby * Int(BLOCK_SIZE)^2
    time = elapsed_ns() do
        JACC.parallel_for(range = n, f = render_kernel, threads = 256, shmem_size = 0, sync = false,
                          args = (d_img, d_spheres, plane, Int32(h), Int32(w), Int32(nsubsamples)))
    end
    copyto!(img, Array(d_img))
    return Int(time)
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <iterations>")
        exit(1)
    end
    LOOPMAX = parse(Int, args[1])

    # three spheres in the image
    spheres, plane = init_scene()

    img = Vector{UInt8}(undef, WIDTH * HEIGHT * 3)

    render(img, WIDTH, HEIGHT, NSUBSAMPLES, spheres, plane)  # JIT warm-up (not timed)

    time = 0
    for _ in 1:LOOPMAX
        time += render(img, WIDTH, HEIGHT, NSUBSAMPLES, spheres, plane)
    end
    @printf("Average kernel time: %f usec.\n", time / (1e3 * LOOPMAX))

    saveppm("ao.ppm", WIDTH, HEIGHT, img)
end

main(ARGS)
