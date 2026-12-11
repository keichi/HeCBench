# log2: iterative binary logarithm approximation at several precisions. Ported from log2-cuda.
# Usage: julia --project=../jacc-common main.jl <config filename>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function binary_log(input::Float32, precision::Int32)
    exponent = (((reinterpret(UInt32, input) & 0x7F800000) >> 23) - UInt32(127)) % UInt8
    m = Int32(0)
    sum_m = Int32(0)
    result = 0.0f0
    test = Int32(1) << (exponent & 0x1f)  # C shift: count < 32
    y = input / Float32(test)
    max_condition_met = false
    one = UInt64(1)
    denom = UInt64(0)
    prev_denom = UInt64(0)
    while (sum_m < precision + Int32(1) && y != 1.0f0) || max_condition_met
        m = Int32(0)
        while (y < 2.0f0) && (sum_m + m < precision + Int32(1))
            y *= y
            m += Int32(1)
        end

        sum_m += m
        prev_denom = denom
        denom = one << (sum_m & Int32(63))  # C shift: count < 64

        if sum_m >= precision # break when we deliver as much precision as requested
            break
        end
        if prev_denom > denom
            max_condition_met = true
            break
        end

        result += 1.0f0 / Float32(denom)
        y /= 2.0f0
    end
    return Float32(Int32(exponent)) + result
end

@inline function compute_log(i, output, input, r::Int32, num_inputs::Int32, precision::Int32)
    @inbounds output[r * num_inputs + i] = binary_log(input[i], precision)
    return nothing
end

function log2_approx(inputs, outputs, precision, num_inputs, precision_count, repeat)
    d_inputs = JACC.array(inputs)
    d_outputs = JACC.array(Float32, num_inputs * precision_count)
    n = Int32(num_inputs)

    # JIT warm-up (the output rows are overwritten by the timed runs)
    JACC.parallel_for(range = num_inputs, f = compute_log,
                      args = (d_outputs, d_inputs, Int32(0), n, Int32(precision[1])), shmem_size = 0)

    for i in 0:precision_count - 1
        p = Int32(precision[i + 1])
        etime = elapsed_ns() do
            for _ in 1:repeat
                JACC.parallel_for(range = num_inputs, f = compute_log,
                                  args = (d_outputs, d_inputs, Int32(i), n, p),
                                  sync = false, shmem_size = 0)
            end
        end
        print("\nIterative approximation with ", precision[i + 1], " bits of precision\n")
        @printf("Average kernel execution time %g (us)\n", etime * 1e-3 / repeat)
    end

    copyto!(outputs, d_outputs)
end

function main(args)
    if length(args) != 1
        print("Usage: ./main <config filename>\n")
        return 1
    end
    tok = split(read(args[1], String))
    ceilingVal = parse(Int, tok[2])
    repeat = parse(Int, tok[4])
    precision_count = parse(Int, tok[6])
    precision = [parse(Int, tok[7 + i]) for i in 1:precision_count]

    inputs = Float32[Float32(i) for i in 1:ceilingVal]
    inputs_size = length(inputs)

    print("Number of precision counts : ", precision_count, "\n",
          " Number of inputs to evaluate for each precision: ", inputs_size, "\n",
          " Number of runs for each precision : ", repeat, "\n")

    d_output_vals = Vector{Float32}(undef, inputs_size * precision_count)
    log2_approx(inputs, d_output_vals, precision, inputs_size, precision_count, repeat)

    # generate references for MSE
    ref_vals = [ccall(:log2f, Float32, (Float32,), x) for x in inputs]

    print("-------------- SUMMARY (Device results):", " --------------", "\n\n")
    for i in 0:precision_count - 1
        print("----- Iterative approximation with ", precision[i + 1], " bits of precision -----\n")
        s = 0.0f0
        for j in 1:inputs_size
            d = d_output_vals[i * inputs_size + j] - ref_vals[j]
            s += d * d
        end
        s /= Float32(inputs_size)
        @printf("RMSE : %g\n", sqrt(s))
    end
    return 0
end

exit(main(ARGS))
