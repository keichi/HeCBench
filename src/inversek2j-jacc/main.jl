# inversek2j: inverse kinematics of a 3-joint arm (cyclic coordinate descent).
# Ported from inversek2j-omp (checked against inversek2j-cuda).
# Usage: julia --project=../jacc-common main.jl <input file coefficients> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_LOOP = 25
const NUM_JOINTS = 3
const PI = 3.14159265358979f0
const BLOCK_SIZE = 128

# One joint update of the inner `for iter = NUM_JOINTS..1` loop, returning the new
# angle_out (kept in three scalars; xData[i] = i and yData[i] = 0 never change).
@inline function joint_step(iter::Int, curr_xTargetIn::Float32, curr_yTargetIn::Float32,
                            a0::Float32, a1::Float32, a2::Float32)
    pe_x = Float32(NUM_JOINTS)
    pe_y = 0.0f0
    pc_x = Float32(iter - 1)
    pc_y = 0.0f0
    diff_pe_pc_x = pe_x - pc_x
    diff_pe_pc_y = pe_y - pc_y
    diff_tgt_pc_x = curr_xTargetIn - pc_x
    diff_tgt_pc_y = curr_yTargetIn - pc_y
    len_diff_pe_pc = sqrt(diff_pe_pc_x * diff_pe_pc_x + diff_pe_pc_y * diff_pe_pc_y)
    len_diff_tgt_pc = sqrt(diff_tgt_pc_x * diff_tgt_pc_x + diff_tgt_pc_y * diff_tgt_pc_y)
    a_x = diff_pe_pc_x / len_diff_pe_pc
    a_y = diff_pe_pc_y / len_diff_pe_pc
    b_x = diff_tgt_pc_x / len_diff_tgt_pc
    b_y = diff_tgt_pc_y / len_diff_tgt_pc
    a_dot_b = a_x * b_x + a_y * b_y
    if a_dot_b > 1.0f0
        a_dot_b = 1.0f0
    elseif a_dot_b < -1.0f0
        a_dot_b = -1.0f0
    end
    angle = acos(a_dot_b) * (180.0f0 / PI)
    # Determine angle direction
    direction = a_x * b_y - a_y * b_x
    if direction < 0.0f0
        angle = -angle
    end
    # Make the result look more natural (these checks may be omitted)
    if angle > 30.0f0
        angle = 30.0f0
    elseif angle < -30.0f0
        angle = -30.0f0
    end
    # Save angle
    if iter == 1
        a0 = angle
    elseif iter == 2
        a1 = angle
    else
        a2 = angle
    end
    a1 += a0
    a2 += a1
    return a0, a1, a2
end

# One target (1-based idx); shared by the device kernel and invkin_cpu (same code).
# The 3-joint loop is written out with constant `iter` (nvcc unrolls it and folds the
# constant joint positions; the rolled loop was 28x slower than the CUDA kernel).
@inline function invkin(idx, xTarget_in, yTarget_in, angles)
    @inbounds curr_xTargetIn = xTarget_in[idx]
    @inbounds curr_yTargetIn = yTarget_in[idx]
    a0 = a1 = a2 = 0.0f0
    for curr_loop in 1:MAX_LOOP
        a0, a1, a2 = joint_step(3, curr_xTargetIn, curr_yTargetIn, a0, a1, a2)
        a0, a1, a2 = joint_step(2, curr_xTargetIn, curr_yTargetIn, a0, a1, a2)
        a0, a1, a2 = joint_step(1, curr_xTargetIn, curr_yTargetIn, a0, a1, a2)
    end
    @inbounds angles[(idx - 1) * NUM_JOINTS + 1] = a0
    @inbounds angles[(idx - 1) * NUM_JOINTS + 2] = a1
    @inbounds angles[(idx - 1) * NUM_JOINTS + 3] = a2
    return nothing
end

function invkin_cpu(xTarget_in, yTarget_in, angles, size)
    for idx in 1:size
        invkin(idx, xTarget_in, yTarget_in, angles)
    end
end

function main(args)
    if length(args) != 2
        println(stderr, "Usage: ./invkin <input file coefficients> <iterations>")
        exit(1)
    end
    iteration = parse(Int, args[2])

    data_size = 0
    toks = isfile(args[1]) ? split(read(args[1], String)) : String[]
    if !isempty(toks)
        data_size = parse(Int, toks[1])
        println("# Data Size = ", data_size)
    end

    xTarget_in_h = Vector{Float32}(undef, data_size)
    yTarget_in_h = Vector{Float32}(undef, data_size)
    angle_out_h = zeros(Float32, data_size * NUM_JOINTS)
    angle_out_cpu = Vector{Float32}(undef, data_size * NUM_JOINTS)

    # add data to the arrays
    for k in 1:data_size
        xTarget_in_h[k] = parse(Float32, toks[2k])
        yTarget_in_h[k] = parse(Float32, toks[2k + 1])
    end
    println("# Coordinates are read from file...")

    xTarget_in_d = JACC.array(xTarget_in_h)
    yTarget_in_d = JACC.array(yTarget_in_h)
    angle_out_d = JACC.zeros(Float32, data_size * NUM_JOINTS)
    println("# Memory allocation on GPU is done...")
    println("# Data are transfered to GPU...")

    launch(sync) = JACC.parallel_for(range = data_size, f = invkin,
                                     args = (xTarget_in_d, yTarget_in_d, angle_out_d),
                                     threads = BLOCK_SIZE, shmem_size = 0, sync = sync)
    launch(true)  # JIT warm-up; the output does not depend on the number of launches

    t = elapsed_ns() do
        for _ in 1:iteration
            launch(false)
        end
    end
    @printf("Average kernel execution time %g (us)\n", (t * 1.0f-3) / iteration)

    copyto!(angle_out_h, Array(angle_out_d))

    # CPU
    invkin_cpu(xTarget_in_h, yTarget_in_h, angle_out_cpu, data_size)

    # Check
    error = 0
    for i in 0:(data_size - 1), j in 0:(NUM_JOINTS - 1)
        if abs(angle_out_h[i * NUM_JOINTS + j + 1] - angle_out_cpu[i * NUM_JOINTS + j + 1]) > 1e-3
            error += 1
        end
    end
    println(error != 0 ? "FAIL" : "PASS")
end

main(ARGS)
