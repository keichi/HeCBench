# interleave: array of structs (interleaved) vs struct of arrays (non-interleaved) accumulation.
# Ported from interleave-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_ELEMENTS = 4096
const COUNT = 4096  # accumulation count
const NF = 16       # fields s0..sf

# Both layouts are flat UInt32 arrays with the C memory layout:
# interleaved: element tid, field k at tid*16 + k; non-interleaved: k*NUM_ELEMENTS + tid.
@inline function add_kernel_interleaved(i, dst, src)
    base = ((i - 1) % Int32) * Int32(NF)
    for _ in 1:COUNT
        Base.Cartesian.@nexprs 16 k -> begin
            @inbounds dst[base + Int32(k)] += src[base + Int32(k)]
        end
    end
    return nothing
end

@inline function add_kernel_non_interleaved(i, dst, src)
    tid = i % Int32
    for _ in 1:COUNT
        Base.Cartesian.@nexprs 16 k -> begin
            @inbounds dst[Int32(k - 1) * Int32(NUM_ELEMENTS) + tid] += src[Int32(k - 1) * Int32(NUM_ELEMENTS) + tid]
        end
    end
    return nothing
end

function add_test(kernel, label, h_dst, h_src, repeat)
    d_src = JACC.array(h_src)
    d_dst = JACC.array(h_dst)
    # untimed JIT warm-up, then restore the destination
    JACC.parallel_for(range = NUM_ELEMENTS, f = kernel, args = (d_dst, d_src), sync = true, threads = 256, shmem_size = 0)
    copyto!(d_dst, h_dst)
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = NUM_ELEMENTS, f = kernel, args = (d_dst, d_src), sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average kernel (%s) execution time %f (s)\n", label, (Float32(t) * 1.0f-9) / repeat)
    copyto!(h_dst, d_dst)
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    n = NUM_ELEMENTS
    interleaved_src = zeros(UInt32, NF * n)
    non_interleaved_src = zeros(UInt32, NF * n)
    g = CRand(1)  # no srand in the original
    for i in 0:(n - 1), k in 0:(NF - 1)
        v = UInt32(crand(g) % 16)
        interleaved_src[i * NF + k + 1] = v
        non_interleaved_src[k * n + i + 1] = v
    end
    interleaved_dst = zeros(UInt32, NF * n)
    non_interleaved_dst = zeros(UInt32, NF * n)

    add_test(add_kernel_non_interleaved, "non-interleaved", non_interleaved_dst, non_interleaved_src, repeat)
    add_test(add_kernel_interleaved, "interleaved", interleaved_dst, interleaved_src, repeat)

    # verify (asserts in the original)
    for i in 0:(n - 1), k in 0:(NF - 1)
        @assert interleaved_dst[i * NF + k + 1] == non_interleaved_dst[k * n + i + 1]
    end
    return 0
end

main(ARGS)
