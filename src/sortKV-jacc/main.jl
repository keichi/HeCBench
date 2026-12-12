import JACC
JACC.@init_backend
using Printf
using Random
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function sort_key_value(::Type{T}, n::Int, repeat::Int, verify::Bool) where {T}
    @printf("Number of keys is %d and the size of each value in bytes is %zu\n", n, sizeof(T))

    seed = 123
    ok = true

    keys = Int32.(0:n-1)            # thrust::sequence
    vals = Vector{T}(undef, n)

    d_keys = JACC.array(Int32, n)
    d_vals = JACC.array(T, n)

    total_time = 0.0
    for i in 1:repeat
        # thrust::shuffle with default_random_engine(seed): any permutation
        # passes the check (keys are 0..n-1), so Julia's RNG with the same seed
        shuffle!(Xoshiro(seed), keys)
        for j in 1:n
            vals[j] = (keys[j] % 256) % T
        end

        total_time += elapsed_ns() do
            copyto!(d_keys, keys)
            copyto!(d_vals, vals)

            # thrust::sort_by_key -> stable sortperm + gather
            p = sortperm(d_keys)
            copyto!(keys, d_keys[p])
            copyto!(vals, d_vals[p])
        end
    end

    if !verify
        @printf("Average sort time %f (us)\n", (total_time * 1e-3) / repeat)
    else
        for j in 1:n
            if keys[j] != j - 1 || vals[j] != ((j - 1) % 256) % T
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of keys> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    size = parse(Int, args[1])
    repeat = parse(Int, args[2])

    @printf("\nWarmup and verify\n")
    sort_key_value(UInt8, size, repeat, true)
    sort_key_value(Int16, size, repeat, true)
    sort_key_value(Int32, size, repeat, true)
    sort_key_value(Int64, size, repeat, true)

    @printf("\nPerformance evaluation\n")
    sort_key_value(UInt8, size, repeat, false)
    sort_key_value(Int16, size, repeat, false)
    sort_key_value(Int32, size, repeat, false)
    sort_key_value(Int64, size, repeat, false)
    return 0
end

exit(main(ARGS))
