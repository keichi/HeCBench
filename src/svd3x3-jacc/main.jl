# svd3x3: singular value decomposition of many 3x3 matrices (McAdams et al.),
# one matrix per work item. Ported from svd3x3-cuda; the svd() body in
# kernel.jl is generated from svd3x3-cuda/kernels.cu by gen_kernel.py.
# Usage: julia --project=../jacc-common main.jl <path to file> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const gone = UInt32(1065353216)
const gsine_pi_over_eight = UInt32(1053028117)
const gcosine_pi_over_eight = UInt32(1064076127)
const gsmall_number = 1.0f-12
const gtiny_number = 1.0f-20
const gfour_gamma_squared = 5.8284273147583007813f0

# C fmaxf: ignores a NaN operand
@inline fmaxf(a::Float32, b::Float32) = isnan(a) ? b : isnan(b) ? a : (a > b ? a : b)

include(joinpath(@__DIR__, "kernel.jl"))

# Host reference: plain IEEE arithmetic as gcc compiles it.
@eval @inline svd_ref(a11, a12, a13, a21, a22, a23, a31, a32, a33) = begin
    $SVD_BODY
end
# Device: the CUDA build uses -use_fast_math.
@eval @inline svd_dev(a11, a12, a13, a21, a22, a23, a31, a32, a33) = @fastmath begin
    $SVD_BODY
end

@inline function svd_at!(svd, tid, input, output, n)
    @inbounds begin
        a = Base.Cartesian.@ntuple 9 k -> input[tid + Int32(k - 1) * n]
        r = svd(a...)
        Base.Cartesian.@nexprs 21 k -> (output[tid + Int32(k - 1) * n] = r[k])
    end
    return nothing
end

@inline svd3_SOA(i, input, output, n) = svd_at!(svd_dev, i % Int32, input, output, n)

function svd3x3_ref(input, output, n::Int32)
    Threads.@threads for tid in Int32(1):n
        svd_at!(svd_ref, tid, input, output, n)
    end
end

function runDevice(input, output, n::Int32, repeat)
    d_answer = JACC.array(Float32, 21 * Int(n))
    d_input = JACC.array(input)
    launch() = JACC.parallel_for(range = Int(n), f = svd3_SOA, args = (d_input, d_answer, n),
                                 threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    t = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (t * 1e-3) / repeat)
    copyto!(output, 1, d_answer, 1, 21 * Int(n))
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <path to file> <repeat>")
        return 1
    end
    filename = args[1]
    repeat = parse(Int, args[2])
    if !isfile(filename)
        println("ERROR: failed to open ", filename)
        exit(255)
    end
    toks = split(read(filename, String))
    testsSize = parse(Int32, toks[1])
    println("dataset size: ", testsSize)
    if testsSize <= 0
        println("ERROR: invalid dataset size")
        exit(255)
    end
    input = parse.(Float32, @view toks[2:9 * testsSize + 1])
    result = Vector{Float32}(undef, 21 * testsSize)
    result_h = Vector{Float32}(undef, 21 * testsSize)

    runDevice(input, result, testsSize, repeat)

    ok = true
    svd3x3_ref(input, result_h, testsSize)
    for i in 1:testsSize
        if abs(result[i] - result_h[i]) > 1e-3
            @printf("%g %g\n", result[i], result_h[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
