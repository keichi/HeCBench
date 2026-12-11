# doh: approximate determinant of Hessian over an integral image (box filters, SURF).
# Ported from doh-cuda. Usage: julia --project=../jacc-common main.jl <image height> <image width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline _clip(x::Int32, low::Int32, high::Int32) = x > high ? high : (x < low ? low : x)

@inline function _integ(img, img_rows::Int32, img_cols::Int32, r::Int32, c::Int32, rl::Int32, cl::Int32)
    r = _clip(r, Int32(0), img_rows - Int32(1))
    c = _clip(c, Int32(0), img_cols - Int32(1))
    r2 = _clip(r + rl, Int32(0), img_rows - Int32(1))
    c2 = _clip(c + cl, Int32(0), img_cols - Int32(1))
    @inbounds ans = img[r * img_cols + c + 1] + img[r2 * img_cols + c2 + 1] -
                    img[r * img_cols + c2 + 1] - img[r2 * img_cols + c + 1]
    return max(0.0f0, ans)
end

@inline function hessian_matrix_det(i, img, img_rows::Int32, img_cols::Int32, sigma::Float32, out)
    tid = (i - 1) % Int32
    r = Core.Intrinsics.sdiv_int(tid, img_cols)
    c = Core.Intrinsics.srem_int(tid, img_cols)

    size = unsafe_trunc(Int32, 3.0f0 * sigma)
    b = (size - Int32(1)) ÷ Int32(2) + Int32(1)
    l = size ÷ Int32(3)
    w = size
    w_i = 1.0f0 / Float32(size * size)

    tl = _integ(img, img_rows, img_cols, r - l, c - l, l, l)  # top left
    br = _integ(img, img_rows, img_cols, r + Int32(1), c + Int32(1), l, l)  # bottom right
    bl = _integ(img, img_rows, img_cols, r - l, c + Int32(1), l, l)  # bottom left
    tr = _integ(img, img_rows, img_cols, r + Int32(1), c - l, l, l)  # top right

    dxy = bl + tr - tl - br
    dxy = -dxy * w_i

    mid = _integ(img, img_rows, img_cols, r - l + Int32(1), c - l, Int32(2) * l - Int32(1), w)  # middle box
    side = _integ(img, img_rows, img_cols, r - l + Int32(1), c - l ÷ Int32(2), Int32(2) * l - Int32(1), l)  # sides

    # nvcc contracts these into fma (read from cuobjdump -sass)
    dxx = muladd(-3.0f0, side, mid)
    dxx = -dxx * w_i

    mid = _integ(img, img_rows, img_cols, r - l, c - b + Int32(1), w, Int32(2) * b - Int32(1))
    side = _integ(img, img_rows, img_cols, r - b ÷ Int32(2), c - b + Int32(1), b, Int32(2) * b - Int32(1))

    dyy = muladd(-3.0f0, side, mid)
    dyy = -dyy * w_i

    @inbounds out[i] = muladd(dxx, dyy, -(0.81f0 * (dxy * dxy)))
    return nothing
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <image height> <image width> <repeat>")
        exit(1)
    end
    h = parse(Int32, args[1])
    w = parse(Int32, args[2])
    repeat = parse(Int, args[3])
    img_size = Int(h) * Int(w)

    rng = MinStdRand0(123)
    norm_dist = NormalFloat()
    input_img = Vector{Float32}(undef, img_size)
    for i in 1:img_size
        input_img[i] = norm_dist(rng, 0.0f0, 1.0f0)
    end

    println("Integrating the input image may take a while...")
    integral_img = Vector{Float32}(undef, img_size)
    for i in 0:h-1, j in 0:w-1  # j innermost, as the original
        s = 0.0f0
        for y in 0:i, x in 0:j
            @inbounds s += input_img[y * w + x + 1]
        end
        integral_img[i * w + j + 1] = s
    end

    d_input_img = JACC.array(integral_img)
    d_output_img = JACC.array(Float32, img_size)
    sigma = 4.0f0

    launch() = JACC.parallel_for(range = img_size, f = hessian_matrix_det,
                                 args = (d_input_img, h, w, sigma, d_output_img),
                                 threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none)
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end

    output_img = Array(d_output_img)
    checksum = 0.0
    for i in 1:img_size
        checksum += output_img[i]
    end

    @printf("Average kernel execution time : %f (us)\n", t * 1e-3 / repeat)
    @printf("Kernel checksum: %f\n", checksum)
end

main(ARGS)
