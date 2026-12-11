# langevin: three device approximations of the Langevin function L(x) = coth(x) - 1/x,
# compared with its Taylor series on the host. Ported from langevin-cuda.
# Usage: julia --project=../jacc-common main.jl <n> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA build uses -use_fast_math, hence @fastmath on the kernels.
@inline function k0(t, a, o)
    @inbounds x = a[t]
    @inbounds o[t] = @fastmath cosh(x) / sinh(x) - 1.0f0 / x
    return nothing
end

@inline function k1(t, a, o)
    @inbounds x = a[t]
    @inbounds o[t] = @fastmath 1.0f0 / tanh(x) - 1.0f0 / x
    return nothing
end

# Copyright (c) 2018-2021, Norbert Juffa (BSD-2-Clause, see langevin-cuda/main.cu)
@inline function k2(t, a, o)
    @inbounds x = a[t]
    s = x * x
    r = 7.70960469f-8
    r = fma(r, s, -1.65101926f-6)
    r = fma(r, s, 2.03457112f-5)
    r = fma(r, s, -2.10521728f-4)
    r = fma(r, s, 2.11580913f-3)
    r = fma(r, s, -2.22220998f-2)
    r = fma(r, s, 8.33333284f-2)
    r = fma(r, x, 0.25f0 * x)
    @inbounds o[t] = r
    return nothing
end

function time_kernel(name, k::K, d_a, d_o, nt, repeat) where {K}
    nt > 0 && JACC.parallel_for(range = nt, f = k, args = (d_a, d_o), sync = true,
                                threads = 256, shmem_size = 0)  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            nt > 0 && JACC.parallel_for(range = nt, f = k, args = (d_a, d_o), sync = false,
                                        threads = 256, shmem_size = 0)
        end
    end
    @printf("Average execution time of %s: %f (s)\n", name, (Float32(time) * 1.0f-9) / Float32(repeat))
end

function main(args)
    if length(args) != 2
        @printf("Usage %s <n> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    a = Vector{Float32}(undef, n)
    # the range [-1.8, -0.00001)
    for i in 0:n-1
        a[i+1] = -1.8f0 + Float32(i) * (1.79999f0 / Float32(n))
    end

    d_a = JACC.array(a)
    # zeros: the original's n/256 blocks leave a tail of n % 256 outputs unwritten
    d_o = [JACC.zeros(Float32, Int(n)) for _ in 1:3]
    nt = Int(n ÷ 256) * 256

    time_kernel("k0", k0, d_a, d_o[1], nt, repeat)
    time_kernel("k1", k1, d_a, d_o[2], nt, repeat)
    time_kernel("k2", k2, d_a, d_o[3], nt, repeat)

    o0, o1, o2 = Array.(d_o)

    # https://en.wikipedia.org/wiki/Brillouin_and_Langevin_functions
    o = Vector{Float32}(undef, n)
    for i in 1:n
        x = a[i]
        x2 = x * x
        x4 = x2 * x2
        x6 = x4 * x2
        o[i] = x * (1.0f0 / 3.0f0 - 1.0f0 / 45.0f0 * x2 + 2.0f0 / 945.0f0 * x4 - 1.0f0 / 4725.0f0 * x6)
    end

    e0 = e1 = e2 = 0.0f0
    for i in 1:n
        e0 += (o[i] - o0[i]) * (o[i] - o0[i])
        e1 += (o[i] - o1[i]) * (o[i] - o1[i])
        e2 += (o[i] - o2[i]) * (o[i] - o2[i])
    end

    @printf("\nError statistics for the kernels:\n")
    for e in (e0, e1, e2)
        @printf("%f ", sqrt(Float64(e)))
    end
    @printf("\n")
end

main(ARGS)
