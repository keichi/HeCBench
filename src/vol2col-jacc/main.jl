# vol2col: unfold a 3D volume into columns (vol2col) and fold it back (col2vol).
# Ported from vol2col-cuda (the -omp version is the same apart from the launch).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const threadsPerBlock = 512

# Parameters shared by the kernels and the references (all Int32, as the C ints).
struct Params
    channels::Int32; depth::Int32; height::Int32; width::Int32
    ksize_t::Int32; ksize_h::Int32; ksize_w::Int32
    pad_t::Int32; pad_h::Int32; pad_w::Int32
    stride_t::Int32; stride_h::Int32; stride_w::Int32
    dilation_t::Int32; dilation_h::Int32; dilation_w::Int32
    depth_col::Int32; height_col::Int32; width_col::Int32
end

# Unfold one output position (channel_in, t_out, h_out, w_out); 0-based.
@inline function vol2col_point(data_vol, data_col, p::Params, channel_in::Int32, t_out::Int32,
                               h_out::Int32, w_out::Int32)
    channel_out = channel_in * p.ksize_t * p.ksize_h * p.ksize_w
    t_in = t_out * p.stride_t - p.pad_t
    h_in = h_out * p.stride_h - p.pad_h
    w_in = w_out * p.stride_w - p.pad_w
    v = ((channel_in * p.depth + t_in) * p.height + h_in) * p.width + w_in + Int32(1)
    c = ((channel_out * p.depth_col + t_out) * p.height_col + h_out) * p.width_col + w_out + Int32(1)
    cstep = p.depth_col * p.height_col * p.width_col
    for i in Int32(0):(p.ksize_t - Int32(1))
        for j in Int32(0):(p.ksize_h - Int32(1))
            for k in Int32(0):(p.ksize_w - Int32(1))
                t = t_in + i * p.dilation_t
                h = h_in + j * p.dilation_h
                w = w_in + k * p.dilation_w
                @inbounds data_col[c] =
                    (t >= 0 && h >= 0 && w >= 0 && t < p.depth && h < p.height && w < p.width) ?
                    data_vol[v + i * p.dilation_t * p.height * p.width +
                             j * p.dilation_h * p.width + k * p.dilation_w] : 0.0f0
                c += cstep
            end
        end
    end
end

# Sum of the column entries for one volume element; 0-based coordinates.
@inline function col2vol_point(data_col, p::Params, c_im::Int32, t_im::Int32, h_im::Int32, w_im::Int32)
    val = 0.0f0
    kernel_extent_w = (p.ksize_w - Int32(1)) * p.dilation_w + Int32(1)
    kernel_extent_h = (p.ksize_h - Int32(1)) * p.dilation_h + Int32(1)
    kernel_extent_t = (p.ksize_t - Int32(1)) * p.dilation_t + Int32(1)
    # compute the start and end of the output
    w_col_start = w_im < kernel_extent_w ? Int32(0) : (w_im - kernel_extent_w) ÷ p.stride_w + Int32(1)
    w_col_end = min(w_im ÷ p.stride_w + Int32(1), p.width_col)
    h_col_start = h_im < kernel_extent_h ? Int32(0) : (h_im - kernel_extent_h) ÷ p.stride_h + Int32(1)
    h_col_end = min(h_im ÷ p.stride_h + Int32(1), p.height_col)
    t_col_start = t_im < kernel_extent_t ? Int32(0) : (t_im - kernel_extent_t) ÷ p.stride_t + Int32(1)
    t_col_end = min(t_im ÷ p.stride_t + Int32(1), p.depth_col)
    for t_col in t_col_start:(t_col_end - Int32(1))
        for h_col in h_col_start:(h_col_end - Int32(1))
            for w_col in w_col_start:(w_col_end - Int32(1))
                t_k = t_im - t_col * p.stride_t
                h_k = h_im - h_col * p.stride_h
                w_k = w_im - w_col * p.stride_w
                if t_k % p.dilation_t == 0 && h_k % p.dilation_h == 0 && w_k % p.dilation_w == 0
                    t_k ÷= p.dilation_t
                    h_k ÷= p.dilation_h
                    w_k ÷= p.dilation_w
                    idx_k = ((c_im * p.ksize_t + t_k) * p.ksize_h + h_k) * p.ksize_w + w_k
                    data_col_index = ((idx_k * p.depth_col + t_col) * p.height_col + h_col) * p.width_col + w_col
                    @inbounds val += data_col[data_col_index + Int32(1)]
                end
            end
        end
    end
    return val
end

@inline function vol2col_kernel(n1, data_vol, data_col, p::Params)
    n = (n1 - 1) % Int32
    index, w_out = divrem(n, p.width_col)
    index, h_out = divrem(index, p.height_col)
    channel_in, t_out = divrem(index, p.depth_col)
    vol2col_point(data_vol, data_col, p, channel_in, t_out, h_out, w_out)
end

@inline function col2vol_kernel(i, data_col, data_vol, p::Params)
    index = (i - 1) % Int32
    w_im = index % p.width + p.pad_w
    h_im = (index ÷ p.width) % p.height + p.pad_h
    t_im = (index ÷ p.width ÷ p.height) % p.depth + p.pad_t
    c_im = index ÷ (p.width * p.height * p.depth)
    @inbounds data_vol[i] = col2vol_point(data_col, p, c_im, t_im, h_im, w_im)
    return nothing
end

function vol2col_reference(data_vol, p::Params, data_col)
    for channel_in in Int32(0):(p.channels - Int32(1)), t_out in Int32(0):(p.depth_col - Int32(1)),
        h_out in Int32(0):(p.height_col - Int32(1)), w_out in Int32(0):(p.width_col - Int32(1))
        vol2col_point(data_vol, data_col, p, channel_in, t_out, h_out, w_out)
    end
end

function col2vol_reference(data_col, p::Params, data_vol)
    for channel_in in Int32(0):(p.channels - Int32(1)), t_out in Int32(0):(p.depth - Int32(1)),
        h_out in Int32(0):(p.height - Int32(1)), w_out in Int32(0):(p.width - Int32(1))
        data_vol[Int(channel_in) * p.width * p.height * p.depth + t_out * p.width * p.height +
                 h_out * p.width + w_out + 1] =
            col2vol_point(data_col, p, channel_in, t_out + p.pad_t, h_out + p.pad_h, w_out + p.pad_w)
    end
end

function eval_(repeat, p::Params)
    vol_size = Int64(p.channels) * (2 * p.pad_t + p.depth) * (2 * p.pad_h + p.height) * (2 * p.pad_w + p.width)
    col_size = (Int64(p.channels) * p.ksize_t * p.ksize_h * p.ksize_w + 1) *
               (p.depth_col + p.pad_t) * (p.height_col + p.pad_h) * (p.width_col + p.pad_w)

    h_data_vol = Vector{Float32}(undef, vol_size)
    h_data_col = Vector{Float32}(undef, col_size)
    h_data_vol_ref = Vector{Float32}(undef, vol_size)
    # The original leaves h_data_col_ref uninitialized (fresh, zeroed pages) and
    # compares all of it with the memset-0 device array.
    h_data_col_ref = zeros(Float32, col_size)

    g = CRand(123)
    for i in 1:vol_size
        h_data_vol_ref[i] = h_data_vol[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    d_data_vol = JACC.array(h_data_vol)
    d_data_col = JACC.zeros(Float32, col_size)

    n = Int64(p.channels) * p.depth_col * p.height_col * p.width_col

    v2c() = JACC.parallel_for(range = n, f = vol2col_kernel, args = (d_data_vol, d_data_col, p),
                              threads = threadsPerBlock, shmem_size = 0, sync = false)
    c2v() = JACC.parallel_for(range = n, f = col2vol_kernel, args = (d_data_col, d_data_vol, p),
                              threads = threadsPerBlock, shmem_size = 0, sync = false)

    v2c()  # JIT warm-up (idempotent)
    time = elapsed_ns() do
        for _ in 1:repeat
            v2c()
        end
    end
    @printf("Average execution time of vol2col kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_data_col, d_data_col)

    # verify
    vol2col_reference(h_data_vol, p, h_data_col_ref)
    error = h_data_col_ref != h_data_col ||
            reinterpret(UInt32, h_data_col_ref) != reinterpret(UInt32, h_data_col)  # memcmp
    @printf("%s\n", error ? "FAIL" : "PASS")

    c2v()  # JIT warm-up (idempotent: reads data_col, overwrites the same part of data_vol)
    time = elapsed_ns() do
        for _ in 1:repeat
            c2v()
        end
    end
    @printf("Average execution time of col2vol kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_data_vol, d_data_vol)

    # verify
    col2vol_reference(h_data_col_ref, p, h_data_vol_ref)
    for i in 1:vol_size
        if abs(h_data_vol_ref[i] - h_data_vol[i]) > 1.0f-3
            error = true
            break
        end
    end
    @printf("%s\n", error ? "FAIL" : "PASS")
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    channels = 4
    depth = 3; height = 255; width = 255
    pad_t = pad_h = pad_w = 1
    stride_t = stride_h = stride_w = 2
    dilation_t = dilation_h = dilation_w = 2
    depth_col = 3; height_col = 255; width_col = 255

    for k in 1:2:9
        @printf("\nkernel size: %d\n", k)
        p = Params(channels, depth, height, width, k, k, k, pad_t, pad_h, pad_w,
                   stride_t, stride_h, stride_w, dilation_t, dilation_h, dilation_w,
                   depth_col, height_col, width_col)
        eval_(repeat, p)
    end
end

main(ARGS)
