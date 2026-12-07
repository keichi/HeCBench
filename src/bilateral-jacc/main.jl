# bilateral: bilateral filter of a grayscale image with 3x3, 6x6 and 9x9 radii.
# Ported from bilateral-omp. Usage: julia --project=../jacc-common main.jl <image width> <image height> <intensity> <spatial> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One output pixel (0-based idx, idy); shared by the device kernel and the CPU
# reference (reference.h has the same arithmetic and window order).
@inline function bilateral_pixel(in, idx::Int32, idy::Int32, w::Int32, h::Int32, ::Val{R},
                                 a_square::Float32, variance_I::Float32, variance_spatial::Float32) where {R}
    id = idy * w + idx
    @inbounds I = in[id + Int32(1)]
    res = 0.0f0
    normalization = 0.0f0

    # window centered at the coordinate (idx, idy)
    for i in Int32(-R):Int32(R)
        for j in Int32(-R):Int32(R)
            idk = idx + i
            idl = idy + j

            # mirror edges
            idk < 0 && (idk = -idk)
            idl < 0 && (idl = -idl)
            idk > w - Int32(1) && (idk = w - Int32(1) - i)
            idl > h - Int32(1) && (idl = h - Int32(1) - j)

            id_w = idl * w + idk
            @inbounds I_w = in[id_w + Int32(1)]

            # range kernel for smoothing differences in intensities
            range = -(I - I_w) * (I - I_w) / (2.0f0 * variance_I)

            # spatial (or domain) kernel for smoothing differences in coordinates
            spatial = Float32(-((idk - idx) * (idk - idx) + (idl - idy) * (idl - idy))) /
                      (2.0f0 * variance_spatial)

            # weight from the spatial closeness and the intensity difference
            weight = a_square * exp(spatial + range)

            normalization += weight
            res += (I_w * weight)
        end
    end
    return res / normalization
end

@inline function bilateral_kernel(t, in, out, w::Int32, h::Int32, r::Val,
                                  a_square, variance_I, variance_spatial)
    idy, idx = divrem((t - 1) % Int32, w)
    @inbounds out[t] = bilateral_pixel(in, idx, idy, w, h, r, a_square, variance_I, variance_spatial)
    return nothing
end

function bilateral!(out, in, w, h, r, a_square, variance_I, variance_spatial; sync = false)
    JACC.parallel_for(range = Int(w) * Int(h), f = bilateral_kernel,
                      args = (in, out, w, h, r, a_square, variance_I, variance_spatial), sync = sync, shmem_size = 0)
end

function reference!(out, in, w::Int32, h::Int32, r, a_square, variance_I, variance_spatial)
    Threads.@threads for idx in Int32(0):(w - Int32(1))
        for idy in Int32(0):(h - Int32(1))
            out[idy * w + idx + 1] = bilateral_pixel(in, idx, idy, w, h, r, a_square, variance_I, variance_spatial)
        end
    end
end

function main(args)
    if length(args) != 5
        println("Usage: main.jl <image width> <image height> <intensity> <spatial> <repeat>")
        exit(1)
    end

    # image dimensions
    w = parse(Int32, args[1])
    h = parse(Int32, args[2])
    img_size = Int(w) * Int(h)

    variance_I = Float32(parse(Float64, args[3]))
    variance_spatial = Float32(parse(Float64, args[4]))
    # square of the height of the curve peak
    a_square = 0.5f0 / (variance_I * Float32(pi))
    repeat = parse(Int, args[5])

    g = CRand(123)
    h_src = Vector{Float32}(undef, img_size)
    for i in 1:img_size
        h_src[i] = Float32(crand(g) % 256)
    end
    r_dst = Vector{Float32}(undef, img_size)

    d_src = JACC.array(h_src)
    d_dst = JACC.zeros(Float32, img_size)

    ok = true
    for R in (3, 6, 9)
        r = Val(R)
        bilateral!(d_dst, d_src, w, h, r, a_square, variance_I, variance_spatial; sync = true)  # JIT warm-up
        t = elapsed_ns() do
            for _ in 1:repeat
                bilateral!(d_dst, d_src, w, h, r, a_square, variance_I, variance_spatial)
            end
        end
        @printf("Average kernel execution time (%dx%d) %f (ms)\n", R, R, (t * 1e-6) / repeat)

        h_dst = Array(d_dst)
        reference!(r_dst, h_src, w, h, r, a_square, variance_I, variance_spatial)
        for i in 1:img_size
            if abs(r_dst[i] - h_dst[i]) > 1e-3
                ok = false
                break
            end
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
