# hotspot: transient thermal simulation of a chip (Rodinia), 5-point stencil.
# Ported from hotspot-cuda (no -omp version).
# Usage: main.jl <grid_rows/grid_cols> <pyramid_height> <sim_time> <temp_file> <power_file> <output_file>
# The CUDA kernel runs pyramid_height steps per launch on 16x16 shared-memory tiles
# (ghost zones shrinking by one cell per step, borders clamped). Here every step is one
# out-of-place launch reading global memory: the same clamped stencil, so the result is
# the same up to FMA contraction. The work-group size line prints the original's 16.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 16
const EXPAND_RATE = 2
const MAX_PD = 3.0e6
const PRECISION = 0.001
const SPEC_HEAT_SI = 1.75e6
const K_SI = 100
const FACTOR_CHIP = 0.5
const t_chip = 0.0005f0
const chip_height = 0.016f0
const chip_width = 0.016f0

function params(col, row)
    grid_height = chip_height / Float32(row)
    grid_width = chip_width / Float32(col)
    Cap = Float32(FACTOR_CHIP * SPEC_HEAT_SI * Float64(t_chip) * Float64(grid_width) * Float64(grid_height))
    Rx = grid_width / (2.0f0 * Float32(K_SI) * t_chip * grid_height)
    Ry = grid_height / (2.0f0 * Float32(K_SI) * t_chip * grid_width)
    Rz = t_chip / (Float32(K_SI) * grid_height * grid_width)
    max_slope = Float32(MAX_PD / (FACTOR_CHIP * Float64(t_chip) * SPEC_HEAT_SI))
    step = Float32(PRECISION / Float64(max_slope))
    return Cap, Rx, Ry, Rz, step
end

Base.@propagate_inbounds function cell(power, curr, idx, x::Int32, y::Int32, cols::Int32, rows::Int32,
                                       step_div_Cap, Rx_1, Ry_1, Rz_1)
    amb_temp = 80.0f0
    o = Int32(1)
    N = max(y - o, Int32(0))
    S = min(y + o, rows - o)
    W = max(x - o, Int32(0))
    E = min(x + o, cols - o)
    temp = curr[idx]
    tempN = curr[N * cols + x + o]
    tempS = curr[S * cols + x + o]
    tempW = curr[y * cols + W + o]
    tempE = curr[y * cols + E + o]
    return temp + step_div_Cap * (power[idx] +
                                  (tempS + tempN - 2.0f0 * temp) * Ry_1 +
                                  (tempE + tempW - 2.0f0 * temp) * Rx_1 +
                                  (amb_temp - temp) * Rz_1)
end

@inline function calc_temp(i, power, src, dst, cols::Int32, rows::Int32, step_div_Cap, Rx_1, Ry_1, Rz_1)
    y, x = divrem((i - 1) % Int32, cols)
    @inbounds dst[i] = cell(power, src, i, x, y, cols, rows, step_div_Cap, Rx_1, Ry_1, Rz_1)
    return nothing
end

# Returns the buffer holding the result after total_iterations steps.
function compute_tran_temp(power, tA, tB, col, row, total_iterations)
    Cap, Rx, Ry, Rz, step = params(col, row)
    sdc = step / Cap
    Rx_1 = 1.0f0 / Rx; Ry_1 = 1.0f0 / Ry; Rz_1 = 1.0f0 / Rz
    src, dst = tA, tB
    for t in 1:total_iterations
        JACC.parallel_for(range = Int(col) * Int(row), f = calc_temp,
                          args = (power, src, dst, Int32(col), Int32(row), sdc, Rx_1, Ry_1, Rz_1),
                          sync = false, shmem_size = 0)
        src, dst = dst, src
    end
    return src
end

function reference(power, temp, col, row, total_iterations)
    Cap, Rx, Ry, Rz, step = params(col, row)
    sdc = step / Cap
    Rx_1 = 1.0f0 / Rx; Ry_1 = 1.0f0 / Ry; Rz_1 = 1.0f0 / Rz
    curr = copy(temp)
    next = similar(curr)
    cols = Int32(col); rows = Int32(row)
    for it in 1:total_iterations
        for y in Int32(0):rows - Int32(1), x in Int32(0):cols - Int32(1)
            idx = y * cols + x + Int32(1)
            next[idx] = cell(power, curr, idx, x, y, cols, rows, sdc, Rx_1, Ry_1, Rz_1)
        end
        curr, next = next, curr
    end
    return curr
end

function readinput(rows, cols, file)
    vect = Vector{Float32}(undef, rows * cols)
    isfile(file) || (print("The file $file was not opened successfully"); exit(255))
    open(file) do f
        for k in 1:rows * cols
            eof(f) && (println("Error reading file"); exit(255))
            vect[k] = parse(Float32, split(readline(f))[1])
        end
    end
    return vect
end

function writeoutput(vect, rows, cols, file)
    open(file, "w") do f
        for idx in 0:rows * cols - 1
            @printf(f, "%d\t%g\n", idx, vect[idx + 1])
        end
    end
end

function usage()
    println(stderr, "Usage: $PROGRAM_FILE <grid_rows/grid_cols> <pyramid_height> <sim_time> <temp_file> <power_file> <output_file>")
    exit(1)
end

function main(args)
    length(args) < 6 && usage()
    grid_rows = grid_cols = parse(Int, args[1])
    pyramid_height = parse(Int, args[2])
    total_iterations = parse(Int, args[3])
    (grid_rows <= 0 || pyramid_height <= 0 || total_iterations <= 0) && usage()
    @printf("Work-group size of kernel = %d X %d\n", BLOCK_SIZE, BLOCK_SIZE)
    tfile, pfile, ofile = args[4], args[5], args[6]

    temp = readinput(grid_rows, grid_cols, tfile)
    power = readinput(grid_rows, grid_cols, pfile)

    # the original's iteration count is split into launches of pyramid_height steps;
    # the step count is the same
    start = time_ns()
    result_ref = reference(power, temp, grid_cols, grid_rows, total_iterations)
    @printf("Total reference execution time %f (s)\n", (time_ns() - start) * 1.0f-9)

    # untimed JIT warm-up on scratch buffers
    let p = JACC.array(power), a = JACC.array(temp), b = similar(a)
        compute_tran_temp(p, a, b, grid_cols, grid_rows, 1)
        JACC.synchronize()
    end

    start = time_ns()
    d_power = JACC.array(power)
    tA = JACC.array(temp)
    tB = similar(tA)
    ret = Ref{Any}()
    ktime = elapsed_ns(() -> ret[] = compute_tran_temp(d_power, tA, tB, grid_cols, grid_rows, total_iterations))
    @printf("Total kernel execution time %f (s)\n", ktime * 1.0f-9)
    result = Array(ret[])
    @printf("Device offloading time: %.3f (s)\n", (time_ns() - start) * 1.0f-9)

    ok = true
    for i in eachindex(result)
        if abs(result_ref[i] - result[i]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    writeoutput(result, grid_rows, grid_cols, ofile)
end

main(ARGS)
