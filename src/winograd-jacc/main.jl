# winograd: Winograd F(2x2,3x3) 2D convolution, co-executed on host and device
# while sweeping the host share from 0% to 100%.
# Ported from winograd-cuda. Usage: julia --project=../jacc-common main.jl (no arguments)
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Can switch DATA_TYPE between float and double
const DATA_TYPE = Float32

# define the error threshold for the results "not matching"
const PERCENT_DIFF_ERROR_THRESHOLD = 1.05

# Problem size (the Makefile's INPUT_SIZE)
const MAP_SIZE = Int32(1024)

# Thread block dimensions
const DIM_LOCAL_WORK_GROUP_X = 32
const DIM_LOCAL_WORK_GROUP_Y = 8

# define a small float value
const SMALL_FLOAT_VAL = 0.00000001f0

# One 2x2 output tile: shared by the device kernel, the host part of the
# co-execution and the reference (all three are the same code in the original).
@inline function winograd_tile(input, transformed_filter, output, tile_i::Int32, tile_j::Int32)
    # input transformation
    @inline function ld(i, j)
        x = Int32(2) * tile_i + Int32(i)
        y = Int32(2) * tile_j + Int32(j)
        (x >= MAP_SIZE || y >= MAP_SIZE) && return zero(DATA_TYPE)
        return @inbounds input[x * MAP_SIZE + y + Int32(1)]
    end
    d = ntuple(k -> ld((k - 1) ÷ 4, (k - 1) % 4), Val(16))  # input_tile[i][j] = d[4i + j + 1]
    @inline it(i, j) = d[4 * i + j + 1]

    # Bt * d  (tmp_tile[r][j])
    tmp = ntuple(Val(16)) do k
        r, j = divrem(k - 1, 4)
        r == 0 ? it(0, j) - it(2, j) :
        r == 1 ? it(1, j) + it(2, j) :
        r == 2 ? -it(1, j) + it(2, j) :
                 it(1, j) - it(3, j)
    end
    @inline tt(i, j) = tmp[4 * i + j + 1]
    # d * B  (transformed_tile[i][c]), then element-wise multiplication
    mul = ntuple(Val(16)) do k
        i, c = divrem(k - 1, 4)
        v = c == 0 ? tt(i, 0) - tt(i, 2) :
            c == 1 ? tt(i, 1) + tt(i, 2) :
            c == 2 ? -tt(i, 1) + tt(i, 2) :
                     tt(i, 1) - tt(i, 3)
        v * @inbounds transformed_filter[k]
    end
    @inline m(i, j) = mul[4 * i + j + 1]

    # output transformation
    # At * I
    t1 = ntuple(Val(8)) do k
        r, j = divrem(k - 1, 4)
        r == 0 ? m(0, j) + m(1, j) + m(2, j) : m(1, j) - m(2, j) - m(3, j)
    end
    @inline t(i, j) = t1[4 * i + j + 1]
    # I * A
    final_tile = (t(0, 0) + t(0, 1) + t(0, 2), t(0, 1) - t(0, 2) - t(0, 3),
                  t(1, 0) + t(1, 1) + t(1, 2), t(1, 1) - t(1, 2) - t(1, 3))

    for i in Int32(0):Int32(1), j in Int32(0):Int32(1)
        x = Int32(2) * tile_i + i
        y = Int32(2) * tile_j + j
        if x >= MAP_SIZE - Int32(2) || y >= MAP_SIZE - Int32(2)
            continue
        end
        @inbounds output[x * (MAP_SIZE - Int32(2)) + y + Int32(1)] = final_tile[2 * i + j + 1]
    end
    return nothing
end

# Grid (gx / 32) x (gy / 8) of 32x8 blocks with tile_i along x; each run of 256
# consecutive work items is one of the original's blocks.
@inline function winograd_conv2d(i, input, transformed_filter, output, offset_i::Int32, offset_j::Int32, nbx::Int32)
    blk, t = divrem((i - 1) % Int32, Int32(DIM_LOCAL_WORK_GROUP_X * DIM_LOCAL_WORK_GROUP_Y))
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(t, Int32(DIM_LOCAL_WORK_GROUP_X))
    tile_i = bx * Int32(DIM_LOCAL_WORK_GROUP_X) + tx + offset_i
    tile_j = by * Int32(DIM_LOCAL_WORK_GROUP_Y) + ty + offset_j
    winograd_tile(input, transformed_filter, output, tile_i, tile_j)
end

function WinogradConv2D_2x2_filter_transformation(transformed_filter)
    filter = zeros(DATA_TYPE, 3, 3)  # filter[i+1, j+1] = filter[i][j]
    filter[1, 1] = +0.2
    filter[2, 1] = +0.5
    filter[3, 1] = -0.8
    filter[1, 2] = -0.3
    filter[2, 2] = +0.6
    filter[3, 2] = -0.9
    filter[1, 3] = +0.4
    filter[2, 3] = +0.7
    filter[3, 3] = +0.10

    # filter transformation
    tmp_filter = zeros(DATA_TYPE, 4, 3)

    # G * g
    for j in 1:3
        tmp_filter[1, j] = filter[1, j]
        tmp_filter[2, j] = 0.5f0 * filter[1, j] + 0.5f0 * filter[2, j] + 0.5f0 * filter[3, j]
        tmp_filter[3, j] = 0.5f0 * filter[1, j] - 0.5f0 * filter[2, j] + 0.5f0 * filter[3, j]
        tmp_filter[4, j] = filter[3, j]
    end
    # g * Gt
    for i in 0:3
        transformed_filter[i * 4 + 1] = tmp_filter[i + 1, 1]
        transformed_filter[i * 4 + 2] = 0.5f0 * tmp_filter[i + 1, 1] + 0.5f0 * tmp_filter[i + 1, 2] + 0.5f0 * tmp_filter[i + 1, 3]
        transformed_filter[i * 4 + 3] = 0.5f0 * tmp_filter[i + 1, 1] - 0.5f0 * tmp_filter[i + 1, 2] + 0.5f0 * tmp_filter[i + 1, 3]
        transformed_filter[i * 4 + 4] = tmp_filter[i + 1, 3]
    end
end

# Host share of the co-execution. The original's loop has OpenMP pragmas, but
# the CUDA build is compiled without OpenMP, so it runs serially there; it is
# serial here too.
function WinogradConv2D_2x2_omp(input, output, transformed_filter, cpu_global_size)
    out_map_size = MAP_SIZE - Int32(2)
    tile_n = (out_map_size + Int32(1)) ÷ Int32(2)
    for tile_i in Int32(0):(Int32(cpu_global_size[1]) - Int32(1))
        for tile_j in Int32(0):(tile_n - Int32(1))
            winograd_tile(input, transformed_filter, output, tile_i, tile_j)
        end
    end
end

function WinogradConv2D_2x2(input, output, transformed_filter)
    out_map_size = MAP_SIZE - Int32(2)
    tile_n = (out_map_size + Int32(1)) ÷ Int32(2)
    for tile_i in Int32(0):(tile_n - Int32(1))
        for tile_j in Int32(0):(tile_n - Int32(1))
            winograd_tile(input, transformed_filter, output, tile_i, tile_j)
        end
    end
end

absVal(a::Float32) = a < 0 ? (a * -1) : a

function percentDiff(val1::Float64, val2::Float64)
    if (absVal(Float32(val1)) < 0.01) && (absVal(Float32(val2)) < 0.01)
        return 0.0f0
    else
        return 100.0f0 * (absVal(absVal(Float32(val1 - val2)) / absVal(Float32(val1 + SMALL_FLOAT_VAL))))
    end
end

function compareResults(B, B_outputFromGpu)
    fail = 0
    # Compare a and b
    for i in 0:(MAP_SIZE - 3), j in 0:(MAP_SIZE - 3)
        k = i * (MAP_SIZE - 2) + j + 1
        if percentDiff(Float64(B[k]), Float64(B_outputFromGpu[k])) > PERCENT_DIFF_ERROR_THRESHOLD
            fail += 1
        end
    end
    return fail == 0
end

function main(args)
    start = time_ns()

    A = Vector{DATA_TYPE}(undef, Int(MAP_SIZE)^2)
    B = Vector{DATA_TYPE}(undef, Int(MAP_SIZE - 2)^2)
    B_outputFromGpu = Vector{DATA_TYPE}(undef, Int(MAP_SIZE - 2)^2)
    C = Vector{DATA_TYPE}(undef, 16)

    g = CRand(1)  # rand() without srand
    for k in eachindex(A)  # row-major
        A[k] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    # transformed filter
    WinogradConv2D_2x2_filter_transformation(C)

    d_A = JACC.array(A)
    d_B = JACC.array(DATA_TYPE, length(B))
    d_C = JACC.array(C)

    tile_n = (MAP_SIZE - 2 + 1) ÷ 2

    # initial problem size
    globalWorkSize = (Int(ceil(Float32(tile_n) / Float32(DIM_LOCAL_WORK_GROUP_X))) * DIM_LOCAL_WORK_GROUP_X,
                      Int(ceil(Float32(tile_n) / Float32(DIM_LOCAL_WORK_GROUP_Y))) * DIM_LOCAL_WORK_GROUP_Y)
    localWorkSize = (DIM_LOCAL_WORK_GROUP_X, DIM_LOCAL_WORK_GROUP_Y)

    launch(gx, gy, offset_i, offset_j) =
        JACC.parallel_for(range = gx * gy, f = winograd_conv2d, threads = localWorkSize[1] * localWorkSize[2],
                          shmem_size = 0, sync = false,
                          args = (d_A, d_C, d_B, Int32(offset_i), Int32(offset_j), Int32(gx ÷ localWorkSize[1])))

    # JIT warm-up of the kernel and the host code (not timed)
    launch(globalWorkSize..., 0, 0)
    WinogradConv2D_2x2_omp(A, B, C, (1, globalWorkSize[2]))
    JACC.synchronize()

    pass = true

    # sweep over cpu_offset (accumulated in nanoseconds)
    co_time = 0

    for cpu_offset in 0:100
        cpu_global_size = (cpu_offset * Int(ceil(Float32(tile_n) / Float32(DIM_LOCAL_WORK_GROUP_X))) ÷ 100 *
                           DIM_LOCAL_WORK_GROUP_X, globalWorkSize[2])
        gpu_global_size = (globalWorkSize[1] - cpu_global_size[1], globalWorkSize[2])
        global_offset = (cpu_global_size[1], 0)

        cpu_run = cpu_global_size[1] > 0
        gpu_run = gpu_global_size[1] > 0

        # co-execution of host and device
        co_time += elapsed_ns() do
            if gpu_run
                launch(gpu_global_size..., global_offset...)
            end

            if cpu_run
                WinogradConv2D_2x2_omp(A, B, C, cpu_global_size)
                n = gpu_run ? global_offset[1] * 2 * (MAP_SIZE - 2) : (MAP_SIZE - 2) * (MAP_SIZE - 2)
                copyto!(d_B, 1, B, 1, n)
            end

            copyto!(B_outputFromGpu, d_B)
        end

        WinogradConv2D_2x2(A, B, C)
        pass &= compareResults(B, B_outputFromGpu)
    end  # sweep

    println(pass ? "PASS" : "FAIL")

    total_time = time_ns() - start
    @printf("Co-execution time: %f s\n", co_time * 1e-9)
    @printf("Total time: %f s\n", total_time * 1e-9)
    @printf("Ratio of co-execution time to total time: %.2f%%\n", 100.0 * co_time / total_time)
end

main(ARGS)
