# ced: Canny edge detection on video frames, Chai CEDD (data partitioning:
# frames [cut, n) on the device, [0, cut) on the host).
# Ported from ced-cuda. Usage: julia --project=../jacc-common main.jl [-i I] [-t T] [-w W] [-r R] [-a A] [-f F] [-c C]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels stage a (I+2)^2 tile in shared memory only as a stencil
# cache: each work item reads its 3x3 neighbourhood from global memory. Work
# items cover the same pixels as CUDA's grid: rows/cols 1 .. ((n-2) ÷ I) * I.

const PI = 3.14159265f0
const GAUS = (0.0625f0, 0.125f0, 0.0625f0, 0.1250f0, 0.250f0, 0.1250f0, 0.0625f0, 0.125f0, 0.0625f0)
const SOBX = (Int32(-1), Int32(0), Int32(1), Int32(-2), Int32(0), Int32(2), Int32(-1), Int32(0), Int32(1))
const SOBY = (Int32(-1), Int32(-2), Int32(-1), Int32(0), Int32(0), Int32(0), Int32(1), Int32(2), Int32(1))

# Per-pixel operations shared by the device kernels and the host (CPU) path.
Base.@propagate_inbounds function gaussian_px(data, pos::Int32, cols::Int32)
    s = Int32(0)
    for i in Int32(0):Int32(2), j in Int32(0):Int32(2)
        v = Float32(data[pos + (i - Int32(1)) * cols + j - Int32(1) + Int32(1)])
        s = unsafe_trunc(Int32, Float32(s) + GAUS[i * 3 + j + 1] * v)  # int += float
    end
    return UInt8(min(Int32(255), max(Int32(0), s)))
end

Base.@propagate_inbounds function sobel_px(data, pos::Int32, cols::Int32)
    sumx = 0.0f0; sumy = 0.0f0
    for i in Int32(0):Int32(2), j in Int32(0):Int32(2)
        v = Int32(data[pos + (i - Int32(1)) * cols + j - Int32(1) + Int32(1)])
        sumx += Float32(SOBX[i * 3 + j + 1] * v)
        sumy += Float32(SOBY[i * 3 + j + 1] * v)
    end
    mag = UInt8(min(Int32(255), max(Int32(0), unsafe_trunc(Int32, hypot(sumx, sumy)))))
    angle = atan(sumy, sumx)
    if angle < 0
        angle = rem(angle + 2 * PI, 2 * PI)
    end
    th = angle <= PI / 8 ? 0x00 :
         angle <= 3 * PI / 8 ? UInt8(45) :
         angle <= 5 * PI / 8 ? UInt8(90) :
         angle <= 7 * PI / 8 ? UInt8(135) :
         angle <= 9 * PI / 8 ? 0x00 :
         angle <= 11 * PI / 8 ? UInt8(45) :
         angle <= 13 * PI / 8 ? UInt8(90) :
         angle <= 15 * PI / 8 ? UInt8(135) : 0x00
    return mag, th
end

Base.@propagate_inbounds function nonmax_px(data, theta, pos::Int32, cols::Int32)
    p = pos + Int32(1)
    m = data[p]
    t = theta[p]
    if t == 0
        a = data[p + 1]; b = data[p - 1]                     # E, W
    elseif t == 45
        a = data[p - cols + 1]; b = data[p + cols - 1]       # NE, SW
    elseif t == 90
        a = data[p - cols]; b = data[p + cols]               # N, S
    elseif t == 135
        a = data[p - cols - 1]; b = data[p + cols + 1]       # NW, SE
    else
        return m
    end
    return (m <= a || m <= b) ? 0x00 : m
end

@inline function hyst_px(m::UInt8)
    lowThresh = 10.0f0; highThresh = 70.0f0
    m >= highThresh && return 0xff
    m <= lowThresh && return 0x00
    med = (highThresh + lowThresh) / 2
    return m >= med ? 0xff : 0x00
end

@inline function pix(i, gcols::Int32, cols::Int32)
    r, c = divrem((i - 1) % Int32, gcols)
    return (r + Int32(1)) * cols + c + Int32(1)
end

@inline gaussian_kernel(i, data, out, gcols, cols) =
    (pos = pix(i, gcols, cols); @inbounds out[pos + 1] = gaussian_px(data, pos, cols); nothing)
@inline function sobel_kernel(i, data, out, theta, gcols, cols)
    pos = pix(i, gcols, cols)
    @inbounds m, t = sobel_px(data, pos, cols)
    @inbounds out[pos + 1] = m
    @inbounds theta[pos + 1] = t
    return nothing
end
@inline nonmax_kernel(i, data, out, theta, gcols, cols) =
    (pos = pix(i, gcols, cols); @inbounds out[pos + 1] = nonmax_px(data, theta, pos, cols); nothing)
@inline hyst_kernel(i, data, out, gcols, cols) =
    (pos = pix(i, gcols, cols); @inbounds out[pos + 1] = hyst_px(data[pos + 1]); nothing)

function gpu_frame!(out_frame, frame, d_in_out, d_interm, d_theta, rows, cols, threads)
    copyto!(d_in_out, frame)
    gcols = Int32((cols - 2) ÷ threads * threads)
    n = Int((rows - 2) ÷ threads * threads) * Int(gcols)
    c = Int32(cols)
    if n > 0
        JACC.parallel_for(range = n, f = gaussian_kernel, args = (d_in_out, d_interm, gcols, c), sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = sobel_kernel, args = (d_interm, d_in_out, d_theta, gcols, c), sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = nonmax_kernel, args = (d_in_out, d_interm, d_theta, gcols, c), sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = hyst_kernel, args = (d_interm, d_in_out, gcols, c), sync = false, shmem_size = 0)
    end
    copyto!(out_frame, d_in_out)
end

# run_cpu_threads: each stage split over num_threads row groups (row = k+1, k+1+T, ...)
function cpu_frame!(buffer0, buffer1, theta, rows, cols, num_threads)
    c = Int32(cols)
    function stage(f)
        Threads.@threads for k in 0:(num_threads - 1)
            for row in (k + 1):num_threads:(rows - 2), col in 1:(cols - 2)
                f(Int32(row * cols + col))
            end
        end
    end
    stage(pos -> (buffer1[pos + 1] = gaussian_px(buffer0, pos, c)))
    stage(pos -> ((m, t) = sobel_px(buffer1, pos, c); buffer0[pos + 1] = m; theta[pos + 1] = t))
    stage(pos -> (buffer1[pos + 1] = nonmax_px(buffer0, theta, pos, c)))
    stage(pos -> (buffer0[pos + 1] = hyst_px(buffer1[pos + 1])))
end

function read_ints(fname)
    s = read(fname, String)
    return [parse(Int, t) for t in split(s)]
end

function read_input(p_file, n_frames)
    frames = Vector{Vector{UInt8}}(undef, n_frames)
    rows = cols = 0
    for task_id in 0:(n_frames - 1)
        fname = "$(p_file)$(task_id).txt"
        if !isfile(fname)
            print(stderr, "Failed to open the file $fname. Exit\n.")
            exit(1)
        end
        v = read_ints(fname)
        rows, cols = v[1], v[2]
        frames[task_id + 1] = UInt8.(v[3:(2 + rows * cols)] .& 0xff)
    end
    return frames, rows, cols
end

function compare_output(all_out_frames, image_size, file_name, num_frames, rowsc, colsc)
    count_error = 0
    for i in 0:(num_frames - 1)
        fname = "$(file_name)$(i).txt"
        if !isfile(fname)
            println("Error Reading output file")
            return 1
        end
        pix = read_ints(fname)
        for r in 0:(rowsc - 1), c in 0:(colsc - 1)
            if Int(all_out_frames[i + 1][r * colsc + c + 1]) != pix[r * colsc + c + 1]
                if r > 3 && r < rowsc - 32 && c > 3 && c < colsc - 32
                    count_error += 1
                end
            end
        end
    end
    if Float32(count_error) / Float32(image_size * num_frames) >= 1.0f-6
        println("Test failed with $count_error errors")
        return -1
    end
    return 0
end

function main(args)
    n_gpu_threads = 16; n_threads = 4; n_warmup = 10; n_reps = 100; alpha = 0.2f0
    file_name = "../data/ced/input/peppa/"
    comparison_file = "../data/ced/output/peppa/"
    k = 1
    while k <= length(args)
        a = args[k]
        a == "-h" && (println(stderr, "Usage: main.jl [-i I] [-t T] [-w W] [-r R] [-a A] [-f F] [-c C]"); exit(0))
        a == "-x" && error("display output video needs CHAI_OPENCV")
        v = args[k += 1]
        if a == "-i"; n_gpu_threads = parse(Int, v)
        elseif a == "-t"; n_threads = parse(Int, v)
        elseif a == "-w"; n_warmup = parse(Int, v)
        elseif a == "-r"; n_reps = parse(Int, v)
        elseif a == "-a"; alpha = parse(Float32, v)
        elseif a == "-f"; file_name = v
        elseif a == "-c"; comparison_file = v
        elseif a == "-d"  # device
        else println(stderr, "\nUnrecognized option!"); exit(0)
        end
        k += 1
    end
    @assert n_gpu_threads * n_gpu_threads <= 256 "The thread block size is greater than the maximum thread block size"
    if alpha == 0.0f0
        @assert n_gpu_threads > 0 "Invalid # of device threads!"
    elseif alpha == 1.0f0
        @assert n_threads > 0 "Invalid # of host threads!"
    elseif 0.0f0 < alpha < 1.0f0
        @assert n_gpu_threads > 0 "Invalid # of device threads!"
        @assert n_threads > 0 "Invalid # of host threads!"
    end

    n_frames = n_warmup + n_reps
    all_gray_frames, rows, cols = read_input(file_name, n_frames)
    in_size = rows * cols
    all_out_frames = [Vector{UInt8}(undef, in_size) for _ in 1:n_frames]
    cpu_in_out = Vector{UInt8}(undef, in_size)
    # the original's host and device intermediates are uninitialised; their
    # never-written outer ring is read by the Sobel stencil: zero here
    h_interm = zeros(UInt8, in_size)
    h_theta = zeros(UInt8, in_size)
    d_in_out = JACC.array(UInt8, in_size)
    d_interm = JACC.zeros(UInt8, in_size)
    d_theta = JACC.zeros(UInt8, in_size)

    # static partitioning for 0 <= alpha <= 1; dynamic otherwise, where the
    # single proxy thread takes every task on the device first
    cut = 0.0f0 <= alpha <= 1.0f0 ? unsafe_trunc(Int, Float32(n_frames) * alpha) : 0

    # JIT warm-up (untimed): one frame through each path
    scratch = Vector{UInt8}(undef, in_size)
    gpu_frame!(scratch, all_gray_frames[1], d_in_out, d_interm, d_theta, rows, cols, n_gpu_threads)
    copyto!(cpu_in_out, all_gray_frames[1])
    cpu_frame!(cpu_in_out, copy(h_interm), copy(h_theta), rows, cols, n_threads)

    t1 = time_ns()
    for task_id in cut:(n_frames - 1)
        gpu_frame!(all_out_frames[task_id + 1], all_gray_frames[task_id + 1], d_in_out, d_interm, d_theta,
                   rows, cols, n_gpu_threads)
    end
    for task_id in 0:(cut - 1)
        copyto!(cpu_in_out, all_gray_frames[task_id + 1])
        cpu_frame!(cpu_in_out, h_interm, h_theta, rows, cols, n_threads)
        copyto!(all_out_frames[task_id + 1], cpu_in_out)
    end
    t2 = time_ns()
    total_time = Float64((t2 - t1) ÷ 1000)  # microseconds, truncated as duration_cast
    @printf("Total time %f secs \n", total_time / 1.0e6)

    status = compare_output(all_out_frames, in_size, comparison_file, n_frames, rows, cols)
    status == 0 && println("PASS")
end

main(ARGS)
