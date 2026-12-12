import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cublasSnrm2 -> LinearAlgebra.norm (GPUArrays' generic reduction, not cuBLAS)

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        return 1
    end
    repeat = max(1, parse(Int, args[1]))
    ok = true
    result = Vector{Float32}(undef, repeat)

    # JIT warm-up at the first size: small arrays take another reduction path
    norm(JACC.array(ones(Float32, 512 * 1024)))

    n = 512 * 1024
    while n <= 1024 * 1024 * 512
        a = Vector{Float32}(undef, n)
        gold = 0.0
        for i in 0:n-1
            a[i+1] = Float32((i + 1) % 7)
            gold += a[i+1] * a[i+1]
        end
        gold = sqrt(gold)

        d_a = JACC.array(a)
        t = elapsed_ns() do
            for j in 1:repeat
                result[j] = norm(d_a)
            end
        end
        @printf("#elements = %.2f M: average cublasSnrm2 execution time = %f (us), performance = %f (Gop/s)\n",
                n / (1024.0f0 * 1024.0f0), (t * 1.0f-3) / repeat,
                1.0f0 * (2 * n + 1) * repeat / Float32(t))
        finalize(d_a)

        for j in 1:repeat
            if abs(Float32(gold) - result[j]) > 1.0f-1
                @printf("FAIL at iteration %d: gold=%f actual=%f for %d elements\n",
                        j - 1, Float32(gold), result[j], n)
                ok = false
                break
            end
        end
        n *= 2
    end
    ok && println("PASS")
    return 0
end

exit(main(ARGS))
