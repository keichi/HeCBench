# car: content-adaptive resampling (deformable bilinear sampling with per-pixel kernels).
# Ported from car-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct Params
    output_dim_b::Int32
    output_dim_c::Int32
    output_dim_h::Int32
    output_dim_w::Int32
    kernel_size::Int32
    image_w::Int32
    image_h::Int32
end

function LCG_random_double(seed::Ref{UInt64})
    m = 9223372036854775808 % UInt64  # 2^63
    a = 2806196910506780709 % UInt64
    c = UInt64(1)
    seed[] = (a * seed[] + c) % m
    return Float64(seed[]) / Float64(m)
end

# One output element (0-based coordinates); shared by the kernel and the reference.
@inline function car_point(img, kernels, offsets_h, offsets_v, output, p::Params,
                           offset_unit::Int32, padding::Int32, idb, idc, idy, idx)
    dim_c = p.output_dim_c
    dim_h = p.output_dim_h
    dim_w = p.output_dim_w
    img_w = p.image_w
    img_h = p.image_h
    k_size = unsafe_trunc(Int32, sqrt(Float32(p.kernel_size)))
    w = img_w - Int32(2) * padding
    h = img_h - Int32(2) * padding
    imgi(b, c, y, x) = b * dim_c * img_w * img_h + c * img_w * img_h + y * img_w + x + 1
    offi(b, c, y, x) = b * k_size * k_size * dim_w * dim_h + c * (dim_w * dim_h) + y * dim_w + x + 1

    result = 0.0f0
    @inbounds for k_y in Int32(0):k_size-Int32(1)
        for k_x in Int32(0):k_size-Int32(1)
            o = offi(idb, k_size * k_y + k_x, idy, idx)
            offset_h = offsets_h[o] * offset_unit
            offset_v = offsets_v[o] * offset_unit

            p_x = (Float32(idx) + 0.5f0) / dim_w * w + k_x + offset_h - 0.5f0
            p_y = (Float32(idy) + 0.5f0) / dim_h * h + k_y + offset_v - 0.5f0
            alpha = p_x - floor(p_x)
            beta = p_y - floor(p_y)

            xL = max(min(unsafe_trunc(Int32, floor(p_x)), w + Int32(2) * padding - Int32(1)), Int32(0))
            xR = max(min(xL + Int32(1), w + Int32(2) * padding - Int32(1)), Int32(0))
            yT = max(min(unsafe_trunc(Int32, floor(p_y)), h + Int32(2) * padding - Int32(1)), Int32(0))
            yB = max(min(yT + Int32(1), h + Int32(2) * padding - Int32(1)), Int32(0))

            val = (1.0f0 - alpha) * (1.0f0 - beta) * img[imgi(idb, idc, yT, xL)]
            val += alpha * (1.0f0 - beta) * img[imgi(idb, idc, yT, xR)]
            val += (1.0f0 - alpha) * beta * img[imgi(idb, idc, yB, xL)]
            val += alpha * beta * img[imgi(idb, idc, yB, xR)]
            result += val * kernels[o]
        end
    end
    @inbounds output[idb * dim_c * dim_w * dim_h + idc * dim_w * dim_h + idy * dim_w + idx + 1] = result
    return nothing
end

@inline function car_kernel(i, img, kernels, offsets_h, offsets_v, output, p::Params,
                            offset_unit::Int32, padding::Int32)
    g = (i - 1) % Int32
    dim_b = p.output_dim_b
    dim_c = p.output_dim_c
    dim_h = p.output_dim_h
    dim_w = p.output_dim_w
    vol_size = dim_c * dim_h * dim_w
    img_size = dim_h * dim_w
    # divisors are positive: C-semantics division without zero checks
    sdiv(a, b) = Core.Intrinsics.sdiv_int(a, b)
    srem(a, b) = Core.Intrinsics.srem_int(a, b)
    idb = srem(sdiv(g, vol_size), dim_b)
    idc = srem(sdiv(g, img_size), dim_c)
    idy = srem(sdiv(g, dim_w), dim_h)
    idx = srem(g, dim_w)
    car_point(img, kernels, offsets_h, offsets_v, output, p, offset_unit, padding,
              idb, idc, idy, idx)
    return nothing
end

function reference(img, kernels, offsets_h, offsets_v, output, p::Params,
                   offset_unit::Int32, padding::Int32)
    # independent outer iterations
    Threads.@threads for idb in Int32(0):p.output_dim_b-Int32(1)
        for idc in Int32(0):p.output_dim_c-Int32(1), idy in Int32(0):p.output_dim_h-Int32(1),
            idx in Int32(0):p.output_dim_w-Int32(1)
            car_point(img, kernels, offsets_h, offsets_v, output, p, offset_unit, padding,
                      idb, idc, idy, idx)
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    p = Params(128, 3, 480, 640, 9, 1024, 1024)
    dim_b = Int(p.output_dim_b); dim_c = Int(p.output_dim_c)
    dim_h = Int(p.output_dim_h); dim_w = Int(p.output_dim_w)
    kernels_size = Int(p.kernel_size)
    img_w = Int(p.image_w); img_h = Int(p.image_h)
    padding = Int32(1)

    image_size = dim_b * dim_c * (img_w + padding) * (img_h + padding)
    offset_size = dim_b * kernels_size * dim_w * dim_h
    kernel_size = dim_b * kernels_size * dim_w * dim_h
    output_size = dim_b * dim_c * dim_w * dim_h

    seed = Ref(UInt64(123))
    # (unsigned char)(256 * r), r in [0, 1)
    tobyte(r) = Float32(unsafe_trunc(Int32, 256 * r) % UInt8)
    img = Vector{Float32}(undef, image_size)
    for i in 1:image_size; img[i] = tobyte(LCG_random_double(seed)); end
    kernel = Vector{Float32}(undef, kernel_size)
    for i in 1:kernel_size; kernel[i] = tobyte(LCG_random_double(seed)); end
    offsets_h = Vector{Float32}(undef, offset_size)
    offsets_v = Vector{Float32}(undef, offset_size)
    for i in 1:offset_size
        offsets_h[i] = LCG_random_double(seed)
        offsets_v[i] = LCG_random_double(seed)
    end

    d_img = JACC.array(img)
    d_offsets_h = JACC.array(offsets_h)
    d_offsets_v = JACC.array(offsets_v)
    d_kernel = JACC.array(kernel)
    d_output = JACC.array(Float32, output_size)

    launch() = JACC.parallel_for(range = output_size, f = car_kernel,
        args = (d_img, d_kernel, d_offsets_h, d_offsets_v, d_output, p, Int32(1), padding),
        sync = false, shmem_size = 0)
    launch()  # JIT warm-up (idempotent)

    time = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time %f (s)\n", time * 1.0f-9 / repeat)

    output_ref = Vector{Float32}(undef, output_size)
    reference(img, kernel, offsets_h, offsets_v, output_ref, p, Int32(1), padding)

    output = Vector{Float32}(undef, output_size)
    copyto!(output, d_output)

    tolerance = 1.0f-1
    rmse = 0.0f0
    for i in 1:output_size
        rmse += (output_ref[i] - output[i]) * (output_ref[i] - output[i])
    end
    rmse = sqrt(rmse / output_size)
    @printf("RMSE: %f\n", rmse)
    println(rmse <= tolerance ? "PASS" : "FAIL")
end

main(ARGS)
