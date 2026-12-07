# mandelbrot: Mandelbrot set on a 1080 x 1920 grid, parallel vs serial.
# Ported from mandelbrot-omp (checked against mandelbrot-cuda). Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const row_size = 1080
const col_size = 1920
const max_iterations = 100

# scale from 0..row_count to -1.5..0.5
@inline ScaleRow(i::Int32, row_count::Int32) = -1.5f0 + (i * (2.0f0 / row_count))
# scale from 0..col_count to -1..1
@inline ScaleCol(i::Int32, col_count::Int32) = -1.0f0 + (i * (2.0f0 / col_count))

# mandelbrot set are points that do not diverge within max_iterations
# (shared by the device kernel and the serial version)
@inline function Point(c_real::Float32, c_imag::Float32, max_iterations::Int32)
    count = Int32(0)
    zr = zi = 0.0f0
    for _ in Int32(1):max_iterations
        r = zr
        im = zi
        # leave loop if diverging
        if (r * r) + (im * im) >= 4.0f0
            break
        end
        zr = r * r - im * im + c_real
        zi = 2 * r * im + c_imag
        count += Int32(1)
    end
    return count
end

# one work item per point, row-major (the original's 16 x 16 blocks put rows on threadIdx.x)
@inline function mandel(idx, b, rows::Int32, cols::Int32, maxit::Int32)
    i, j = divrem((idx - 1) % Int32, cols)
    @inbounds b[idx] = Point(ScaleRow(i, rows), ScaleCol(j, cols), maxit)
    return nothing
end

function evaluate_serial!(data, rows, cols, maxit)
    for i in Int32(0):Int32(rows - 1), j in Int32(0):Int32(cols - 1)
        data[i * cols + j + 1] = Point(ScaleRow(i, Int32(rows)), ScaleCol(j, Int32(cols)), Int32(maxit))
    end
end

# MandelParallel::Evaluate: returns the kernel time in seconds
function evaluate_parallel!(data, rows, cols, maxit)
    data_buf = JACC.array(data)
    t = elapsed_ns() do
        JACC.parallel_for(range = rows * cols, f = mandel, threads = 256, shmem_size = 0, sync = false,
                          args = (data_buf, Int32(rows), Int32(cols), Int32(maxit)))
    end
    copyto!(data, Array(data_buf))
    return t * 1e-9
end

function verify(par, ser, rows, cols)
    diff = count(k -> par[k] != ser[k], 1:(rows * cols))
    tolerance = 0.05
    ratio = diff / (rows * cols)
    if ratio > tolerance
        println("Fail verification - diff larger than tolerance")
        return false
    end
    return true
end

function main(args)
    if length(args) != 1
        println(" Incorrect parameters")
        print(" Usage: main.jl <repeat>\n\n")
        exit(-1)
    end
    repetitions = parse(Int, args[1])

    par = Vector{Int32}(undef, row_size * col_size)
    ser = Vector{Int32}(undef, row_size * col_size)

    # Run the code once to trigger JIT
    evaluate_parallel!(par, row_size, col_size, max_iterations)

    kernel_time = 0.0
    t_par = time_ns()
    for _ in 1:repetitions
        kernel_time += evaluate_parallel!(par, row_size, col_size, max_iterations)
    end
    parallel_time = (time_ns() - t_par) * 1e-9

    # Print(): the image is too large
    println("No Print() output due to size too large")

    t_ser = time_ns()
    evaluate_serial!(ser, row_size, col_size, max_iterations)
    serial_time = (time_ns() - t_ser) * 1e-9

    @printf("%20s%g s\n", "Serial time: ", serial_time)
    @printf("%20s%g ms\n", "Average parallel time: ", parallel_time / repetitions * 1e3)
    @printf("%20s%g ms\n", "Average kernel execution time: ", kernel_time / repetitions * 1e3)

    # Validating
    if !verify(par, ser, row_size, col_size)
        println("Failure")
        exit(1)
    end
    println("Success")
end

main(ARGS)
