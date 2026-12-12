# scatterThrust: out[idx[i]] = src[i] for six element types.
# Ported from scatterThrust-cuda, where thrust::scatter does the scatter; here
# it is a plain JACC.parallel_for. Usage: main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function scatter_kernel(i, out, src, idx)
    @inbounds out[idx[i] + 1] = src[i]
    return nothing
end

# C's implicit integer conversion wraps (int8_t from int64_t)
conv(::Type{T}, x) where {T <: Integer} = x % T
conv(::Type{T}, x) where {T} = T(x)

function scatter(::Type{T}, num_elems, repeat) where {T}
    h_idx = [Int64(num_elems - 1 - i) for i in 0:(num_elems - 1)]
    h_src = [conv(T, i) for i in 0:(num_elems - 1)]
    h_out = Vector{T}(undef, num_elems)

    d_src = JACC.array(h_src)
    d_out = JACC.array(T, num_elems)
    d_idx = JACC.array(h_idx)

    launch() = JACC.parallel_for(range = num_elems, f = scatter_kernel, args = (d_out, d_src, d_idx),
                                 sync = false, shmem_size = 0)
    elapsed_ns(launch)  # JIT warm-up, also of elapsed_ns for this closure

    time = UInt64(0)
    for _ in 1:repeat
        fill!(d_out, zero(T))
        time += elapsed_ns(launch)
    end
    @printf("Average execution time of thrust::scatter: %f (us)\n", (time * 1.0f-3) / repeat)

    copyto!(h_out, d_out)

    ok = true
    for i in 0:(num_elems - 1)
        if h_out[i + 1] != conv(T, num_elems - 1 - i)
            ok = false
            break
        end
    end
    @printf("%s\n\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_elements = parse(Int64, args[1])
    repeat = parse(Int, args[2])
    for (name, T) in (("INT8", Int8), ("INT16", Int16), ("INT32", Int32),
                      ("INT64", Int64), ("FP32", Float32), ("FP64", Float64))
        @printf("%s scatter\n", name)
        scatter(T, num_elements, repeat)
    end
end

main(ARGS)
