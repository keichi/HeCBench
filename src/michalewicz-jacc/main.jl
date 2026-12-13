# michalewicz: minimum of the Michalewicz function over random vectors (dim 2, 5, 10).
# Ported from michalewicz-cuda (-omp uses a reduction clause instead of the atomic).
# Usage: julia --project=../jacc-common main.jl <number of vectors> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Order-preserving Int32 key of a Float32 bit pattern (its own inverse), so the
# CUDA float atomicMin (a CAS loop) becomes a native integer atomic min.
@inline fkey(b::Int32) = b >= Int32(0) ? b : b ⊻ typemax(Int32)
@inline fkey(x::Float32) = fkey(reinterpret(Int32, x))

@inline function michalewicz(values, off::Int, dim::Int32)
    result = 0.0f0
    for i in Int32(0):(dim - Int32(1))
        @inbounds x = values[off + i + 1]
        a = sin(x)
        b = sin(((i + Int32(1)) * x * x) / Float32(pi))
        c = b^20.0f0  # powf(b, 20); m = 10
        result += a * c
    end
    return -1.0f0 * result
end

@inline function eval_kernel(n, values, minima, dim::Int32)
    key = fkey(michalewicz(values, (n - 1) * Int(dim), dim))
    # read first and skip when not smaller, as the CUDA CAS loop does
    @inbounds if key < minima[1]
        JACC.@atomic :monotonic minima[1] min key
    end
    return nothing
end

function Error(value, dim)
    @printf("Global minima = %f\n", value)
    trueMin = 0.0f0
    if dim == 2
        trueMin = -1.8013f0
    elseif dim == 5
        trueMin = -4.687658f0
    elseif dim == 10
        trueMin = -9.66015f0
    end
    @printf("Error = %f\n", abs(trueMin - value))
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of vectors> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int, args[1])
    repeat = parse(Int, args[2])

    gen = MT19937(19937)
    for dim in (2, 5, 10)
        values = Vector{Float32}(undef, n * dim)
        for i in eachindex(values)
            values[i] = uniform_float(gen, 0.0f0, 4.0f0)
        end
        d_values = JACC.array(values)
        d_min = JACC.zeros(Int32, 1)  # key of 0.0f0 is 0 (cudaMemset)
        dim32 = Int32(dim)
        launch() = JACC.parallel_for(range = n, f = eval_kernel, args = (d_values, d_min, dim32),
                                     sync = false, shmem_size = 0)
        launch()  # JIT warm-up
        fill!(d_min, Int32(0))

        time = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        @printf("Average execution time of kernel (dim = %d): %f (us)\n",
                dim, (Float32(time) * 1.0f-3) / repeat)

        Error(reinterpret(Float32, fkey(Array(d_min)[1])), dim)
        finalize(d_values)
    end
end

main(ARGS)
