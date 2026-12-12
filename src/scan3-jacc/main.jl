import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# thrust::exclusive_scan and cub::DeviceScan::ExclusiveScan (Sum, init 0)
# both become Base.accumulate! over shifted views (out[1] = 0 is set once).

function scan_cpu_reference!(output, input, len)
    output[1] = 0.0f0
    for i in 2:len
        output[i] = input[i-1] + output[i-1]
    end
end

# scan2-cuda/scan.h
function round_to_pow2(v::Int32)
    v -= Int32(1)
    for i in 0:3
        v |= v >> (1 << i)
    end
    return v + Int32(1)
end

function compare(ref, data, len, epsilon::Float32)
    err = 0.0f0
    r = 0.0f0
    for i in 2:len
        diff = ref[i] - data[i]
        err += diff * diff
        r += ref[i] * ref[i]
    end
    abs(r) < epsilon && return false
    return sqrt(err) / sqrt(r) < epsilon
end

exclusive_scan!(obuf, ibuf, len) =
    accumulate!(+, view(obuf, 2:len), view(ibuf, 1:len-1))

function main(args)
    if length(args) != 2
        println("Usage: main.jl <repeat> <input length>")
        return 1
    end
    iterations = parse(Int, args[1])
    len = parse(Int32, args[2])
    if iterations < 1
        println("Error, iterations cannot be 0 or negative. Exiting..")
        return -1
    end
    ispow2(len) || (len = round_to_pow2(len))

    input = Vector{Float32}(undef, len)
    g = CRand(123)
    for i in 1:len
        input[i] = 0.0f0 + Float32(256.0 * crand(g) / (2147483647 + 1.0))
    end

    verification = zeros(Float32, len)
    scan_cpu_reference!(verification, input, len)

    ibuf = JACC.array(input)
    obuf = JACC.zeros(Float32, len)  # out[1] stays 0: the exclusive scan's init
    output = Vector{Float32}(undef, len)

    println("Executing kernel for $iterations iterations")
    println("-------------------------------------------")

    exclusive_scan!(obuf, ibuf, len)  # warmup (also JIT)

    t = elapsed_ns() do
        for n in 1:iterations
            exclusive_scan!(obuf, ibuf, len)
        end
    end
    @printf("Average execution time of CUDA Thrust exclusive scan: %g (us)\n",
            Float32(t * 1.0f-3 / iterations))

    copyto!(output, obuf)
    println(compare(output, verification, len, 0.001f0) ? "PASS" : "FAIL")

    # cub version: temporary storage is allocated inside accumulate!
    fill!(obuf, 0.0f0)
    t = elapsed_ns() do
        for n in 1:iterations
            exclusive_scan!(obuf, ibuf, len)
        end
    end
    @printf("Average execution time of CUDA CUB exclusive scan: %g (us)\n",
            Float32(t * 1.0f-3 / iterations))

    copyto!(output, obuf)
    println(compare(output, verification, len, 0.001f0) ? "PASS" : "FAIL")
    return 0
end

exit(main(ARGS))
