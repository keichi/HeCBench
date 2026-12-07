# stddev: column-wise standard deviation (root of the mean square) of a row-major matrix.
# Ported from stddev-omp. Usage: julia --project=../jacc-common main.jl D N REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The original reduces each column in two stages: per-block partial sums in
# shared memory, then an atomicAdd per block. JACC has no block-local shared
# scratch, so each work item sums `ROW_GROUPS`-strided rows of one column and
# adds its partial sum atomically. Consecutive work items are consecutive
# columns, so the row-major loads stay coalesced. 16 groups matched the CUDA
# time on an RTX 3060 (1 group, no atomics, was 7% slower).
const ROW_GROUPS = Int32(16)

@inline function sop_kernel(i, std, data, D::Int32, N::Int32, G::Int32)
    i0 = (i - 1) % Int32
    g, col = divrem(i0, D)
    s = 0.0f0
    for r in g:G:(N - Int32(1))
        @inbounds v = data[r * D + col + Int32(1)]
        s += v * v
    end
    if G == Int32(1)
        @inbounds std[col + Int32(1)] = s
    else
        JACC.@atomic std[col + Int32(1)] += s
    end
    return nothing
end

@inline zero_kernel(i, std) = (@inbounds std[i] = 0.0f0; nothing)
@inline sample_kernel(i, std, n) = (@inbounds std[i] = sqrt(std[i] / n); nothing)

function stddev!(std, data, D::Int32, N::Int32, sample::Bool, G::Int32)
    G > 1 && JACC.parallel_for(range = Int(D), f = zero_kernel, args = (std,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(D) * Int(G), f = sop_kernel, args = (std, data, D, N, G), sync = false, shmem_size = 0)
    sample_size = Float32(sample ? N - 1 : N)
    JACC.parallel_for(range = Int(D), f = sample_kernel, args = (std, sample_size), sync = false, shmem_size = 0)
end

function stddev_ref(data, D, N, sample)
    sample_size = Float32(sample ? N - 1 : N)
    std = zeros(Float32, D)
    Threads.@threads for c in 1:D
        s = 0.0f0
        for r in 0:(N - 1)
            v = data[r * D + c]
            s += v * v
        end
        std[c] = sqrt(s / sample_size)
    end
    return std
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <D> <N> <repeat>")
        println("D: number of columns of data (must be a multiple of 32)")
        println("N: number of rows of data (at least one row)")
        exit(1)
    end
    D, N, repeat = parse.(Int, args)
    sample = true

    g = CRand(123)
    data = Vector{Float32}(undef, D * N)
    for k in eachindex(data)  # row-major, same order as the original's i/j loops
        data[k] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    d_data = JACC.array(data)
    d_std = JACC.zeros(Float32, D)
    D32, N32 = Int32(D), Int32(N)

    stddev!(d_std, d_data, D32, N32, sample, ROW_GROUPS)  # warmup
    t = elapsed_ns() do
        for _ in 1:repeat
            stddev!(d_std, d_data, D32, N32, sample, ROW_GROUPS)
        end
    end
    @printf("Average execution time of stddev kernels: %f (s)\n", (t * 1e-9) / repeat)

    std = Array(d_std)
    std_ref = stddev_ref(data, D, N, sample)
    ok = all(i -> abs(std_ref[i] - std[i]) <= 1e-3, 1:D)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
