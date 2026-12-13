# zoom: area-average zoom in/out of an image batch (cupy-style), with edge padding.
# Ported from zoom-cuda. Usage: julia --project=../jacc-common main.jl <batch> <channel> <height> <width> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels stage the input patch of a block in shared memory (zero
# outside the image) and then sum it; here each work item reads the input
# directly, treating out-of-image pixels as zero.

@inline ffloor(x::Float32) = unsafe_trunc(Int32, floor(x))
@inline fceil(x::Float32) = unsafe_trunc(Int32, ceil(x))

@inline function area_sum(input, base::Int64, input_h::Int32, input_w::Int32,
                          oh::Int32, ow::Int32, ratio_h::Float32, ratio_w::Float32)
    start_h = ffloor(Float32(oh) * ratio_h)
    end_h = fceil(Float32(oh + Int32(1)) * ratio_h)
    start_w = ffloor(Float32(ow) * ratio_w)
    end_w = fceil(Float32(ow + Int32(1)) * ratio_w)
    del_h = end_h - start_h
    del_w = end_w - start_w
    s = 0.0f0
    for i in Int32(0):(del_h - Int32(1))
        r = start_h + i
        for j in Int32(0):(del_w - Int32(1))
            c = start_w + j
            if r < input_h && c < input_w
                @inbounds s += input[base + Int64(r) * input_w + c + 1]
            else
                s += 0.0f0
            end
        end
    end
    return s / Float32(del_h * del_w)
end

@inline function zoom_in_kernel(k, input, output, input_h::Int32, input_w::Int32,
                                output_h::Int32, output_w::Int32, pitch::Int64,
                                out_h_start::Int32, out_h_end::Int32, out_w_start::Int32, out_w_end::Int32)
    k0 = (k - 1) % Int32
    t, ow = divrem(k0, output_w)
    b, oh = divrem(t, output_h)
    if oh >= out_h_start && oh < out_h_end && ow >= out_w_start && ow < out_w_end
        ratio_h = Float32(input_h) / Float32(output_h)
        ratio_w = Float32(input_w) / Float32(output_w)
        base = Int64(b) * pitch
        v = area_sum(input, base, input_h, input_w, oh, ow, ratio_h, ratio_w)
        @inbounds output[base + Int64(oh - out_h_start) * input_w + (ow - out_w_start) + 1] = v
    end
    return nothing
end

@inline function zoom_out_kernel(k, input, output, input_h::Int32, input_w::Int32,
                                 output_h::Int32, output_w::Int32, pitch::Int64,
                                 out_h_start::Int32, out_w_start::Int32)
    k0 = (k - 1) % Int32
    t, ow = divrem(k0, output_w)
    b, oh = divrem(t, output_h)
    ratio_h = Float32(input_h) / Float32(output_h)
    ratio_w = Float32(input_w) / Float32(output_w)
    base = Int64(b) * pitch
    v = area_sum(input, base, input_h, input_w, oh, ow, ratio_h, ratio_w)
    @inbounds output[base + Int64(oh + out_h_start) * input_w + (ow + out_w_start) + 1] = v
    return nothing
end

# Source pixel (0-based row, col) for a pad pixel, or (-1, -1) inside the window.
@inline function pad_source(oh, ow, hs, ws, he, we)
    if oh < hs && ow >= ws && ow < we
        return hs, ow                 # top pad
    elseif oh >= he && ow >= ws && ow < we
        return he - one(he), ow       # bottom pad
    elseif ow < ws && oh >= hs && oh < he
        return oh, ws                 # left pad
    elseif ow >= we && oh >= hs && oh < he
        return oh, we - one(we)       # right pad
    elseif oh < hs && ow < ws
        return hs, ws                 # top-left corner
    elseif oh < hs && ow >= we
        return hs, we - one(we)       # top-right corner
    elseif oh >= he && ow < ws
        return he - one(he), ws       # bottom-left corner
    elseif oh >= he && ow >= we
        return he - one(he), we - one(we)  # bottom-right corner
    end
    return -one(oh), -one(ow)
end

@inline function edge_pad_kernel(k, output, height::Int32, width::Int32, pitch::Int64,
                                 hs::Int32, ws::Int32, he::Int32, we::Int32)
    k0 = (k - 1) % Int32
    t, ow = divrem(k0, width)
    b, oh = divrem(t, height)
    sr, sc = pad_source(oh, ow, hs, ws, he, we)
    if sr >= 0
        base = Int64(b) * pitch
        @inbounds output[base + Int64(oh) * width + ow + 1] = output[base + Int64(sr) * width + sc + 1]
    end
    return nothing
end

function zoom_in_reference(input, output, input_h, input_w, output_h, output_w, pitch,
                           out_h_start, out_h_end, out_w_start, out_w_end, batch_size)
    ratio_h = Float32(input_h) / Float32(output_h)
    ratio_w = Float32(input_w) / Float32(output_w)
    Threads.@threads for b in 0:(batch_size - 1)
        base = b * pitch
        for oh in 0:(output_h - 1), ow in 0:(output_w - 1)
            (oh < out_h_start || oh >= out_h_end || ow < out_w_start || ow >= out_w_end) && continue
            output[base + (oh - out_h_start) * input_w + (ow - out_w_start) + 1] =
                ref_pixel(input, base, input_h, input_w, oh, ow, ratio_h, ratio_w)
        end
    end
end

function zoom_out_reference(input, output, input_h, input_w, output_h, output_w, pitch,
                            out_h_start, out_w_start, batch_size)
    ratio_h = Float32(input_h) / Float32(output_h)
    ratio_w = Float32(input_w) / Float32(output_w)
    Threads.@threads for b in 0:(batch_size - 1)
        base = b * pitch
        for oh in 0:(output_h - 1), ow in 0:(output_w - 1)
            output[base + (oh + out_h_start) * input_w + (ow + out_w_start) + 1] =
                ref_pixel(input, base, input_h, input_w, oh, ow, ratio_h, ratio_w)
        end
    end
end

function ref_pixel(input, base, input_h, input_w, oh, ow, ratio_h, ratio_w)
    start_h = Int(floor(Float32(oh) * ratio_h))
    end_h = Int(ceil(Float32(oh + 1) * ratio_h))
    start_w = Int(floor(Float32(ow) * ratio_w))
    end_w = Int(ceil(Float32(ow + 1) * ratio_w))
    del_h = end_h - start_h
    del_w = end_w - start_w
    s = 0.0f0
    for i in 0:(del_h - 1)
        src_row = start_h + i
        src_row >= input_h && continue
        for j in 0:(del_w - 1)
            src_col = start_w + j
            src_col >= input_w && continue
            s += input[base + src_row * input_w + src_col + 1]
        end
    end
    return s / Float32(del_h * del_w)
end

function zoom_out_edge_pad_reference(img, height, width, pitch, hs, ws, he, we, batch_size)
    for b in 0:(batch_size - 1)
        base = b * pitch
        for oh in 0:(height - 1), ow in 0:(width - 1)
            sr, sc = pad_source(oh, ow, hs, ws, he, we)
            sr >= 0 && (img[base + oh * width + ow + 1] = img[base + sr * width + sc + 1])
        end
    end
end

function get_sm_size(output_sizes, H, W)
    max_smem = 48 * 1024
    # the original tries {16,16,1} on every iteration (blocks[0])
    h_stretch = ceil(Int, Float32(16 * H) / Float32(output_sizes[3]))
    w_stretch = ceil(Int, Float32(16 * W) / Float32(output_sizes[4]))
    smem_size = (h_stretch + 1) * (w_stretch + 1) * 4
    smem_size < max_smem && return smem_size
    @printf("Requested shared memory size exceeds the maximum (%d). Exit\n", max_smem)
    exit(1)
end

function zoom(repeat, input_sizes, zoom_factor)
    N, C, H, W = input_sizes
    Ho = Int(floor(Float32(H) * zoom_factor[1]))
    Wo = Int(floor(Float32(W) * zoom_factor[2]))
    output_sizes = (N, C, Ho, Wo)

    is_zoom_out = Ho < H && Wo < W
    is_zoom_in = Ho > H && Wo > W
    if !is_zoom_out && !is_zoom_in
        println("Zoom factors only handle simultaneous expansion(or shrinkage) in both dimensions. Exit")
        exit(1)
    end

    pitch = H * W
    get_sm_size(output_sizes, H, W)

    pad_dims = zeros(Int, 2, 2)
    slice_dims = zeros(Int, 2, 2)
    diff = H - Ho
    half = abs(diff) ÷ 2
    if diff > 0
        pad_dims[1, 1] = half; pad_dims[1, 2] = diff - half
    else
        slice_dims[1, 1] = half; slice_dims[1, 2] = H + half
    end
    diff = W - Wo
    half = abs(diff) ÷ 2
    if diff > 0
        pad_dims[2, 1] = half; pad_dims[2, 2] = diff - half
    else
        slice_dims[2, 1] = half; slice_dims[2, 2] = W + half
    end

    img_size = pitch * N * C
    rng = MinStdRand0(123)
    norm_dist = NormalFloat()
    input_img = Vector{Float32}(undef, img_size)
    for i in 1:img_size
        input_img[i] = norm_dist(rng)
    end
    d_input = JACC.array(input_img)
    d_output = JACC.array(Float32, img_size)

    i32 = Int32
    p64 = Int64(pitch)
    hs, ws = i32(pad_dims[1, 1]), i32(pad_dims[2, 1])
    run = function ()
        fill!(d_output, 0.0f0)  # cudaMemset
        if is_zoom_in
            JACC.parallel_for(range = N * C * Ho * Wo, f = zoom_in_kernel,
                              args = (d_input, d_output, i32(H), i32(W), i32(Ho), i32(Wo), p64,
                                      i32(slice_dims[1, 1]), i32(slice_dims[1, 2]),
                                      i32(slice_dims[2, 1]), i32(slice_dims[2, 2])),
                              sync = false, shmem_size = 0)
        else
            JACC.parallel_for(range = N * C * Ho * Wo, f = zoom_out_kernel,
                              args = (d_input, d_output, i32(H), i32(W), i32(Ho), i32(Wo), p64, hs, ws),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = N * C * H * W, f = edge_pad_kernel,
                              args = (d_output, i32(H), i32(W), p64, hs, ws, hs + i32(Ho), ws + i32(Wo)),
                              sync = false, shmem_size = 0)
        end
    end
    run()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            run()
        end
    end
    @printf("Average execution time of the %s kernel: %f (us)\n",
            is_zoom_in ? "zoom-in" : "zoom-out", time * 1e-3 / repeat)

    output_img = Array(d_output)
    output_img_ref = zeros(Float32, img_size)
    if is_zoom_in
        zoom_in_reference(input_img, output_img_ref, H, W, Ho, Wo, pitch,
                          slice_dims[1, 1], slice_dims[1, 2], slice_dims[2, 1], slice_dims[2, 2], C * N)
    else
        zoom_out_reference(input_img, output_img_ref, H, W, Ho, Wo, pitch,
                           pad_dims[1, 1], pad_dims[2, 1], C * N)
        zoom_out_edge_pad_reference(output_img_ref, H, W, pitch, pad_dims[1, 1], pad_dims[2, 1],
                                    pad_dims[1, 1] + Ho, pad_dims[2, 1] + Wo, C * N)
    end
    ok = true
    for i in 1:img_size
        if abs(output_img[i] - output_img_ref[i]) > 1.0f-4
            ok = false
        end
    end
    println(ok ? "PASS" : "FAIL")
    finalize(d_input); finalize(d_output)
end

function main(args)
    if length(args) != 5
        @printf("Usage: %s <batch> <channel> <height> <width> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    input_sizes = parse.(Int, args[1:4])
    repeat = parse(Int, args[5])
    zoom(repeat, input_sizes, (1.5f0, 2.5f0))
    zoom(repeat, input_sizes, (0.6f0, 0.9f0))
end

main(ARGS)
