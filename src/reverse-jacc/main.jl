# reverse: reverse a 256-element array in place, many times per test case.
# Ported from reverse-omp. Usage: julia --project=../jacc-common main.jl <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The original stages the block's 256 elements in shared memory and writes
# them back reversed after a barrier. Without block cooperation, work item t
# swaps elements t and len-t-1 instead: same in-place result, no scratch.
@inline function reverse_kernel(t, d, len::Int32)
    i = t % Int32
    j = len - i + Int32(1)
    @inbounds a, b = d[i], d[j]
    @inbounds d[i], d[j] = b, a
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: ./%s <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    iteration = parse(Int, args[1])
    len = 256
    len32 = Int32(len)

    gold_odd = Int32[len - i - 1 for i in 0:(len - 1)]
    gold_even = Int32[i for i in 0:(len - 1)]
    test = Vector{Int32}(undef, len)

    d_test = JACC.array(gold_even)
    launch() = JACC.parallel_for(range = len ÷ 2, f = reverse_kernel, args = (d_test, len32),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up (input is reset before each test case)

    generator = MinStdRand0(123)
    error = false
    time = 0
    for _ in 1:iteration
        count = uniform_int(generator, 100, 9999)
        copyto!(d_test, gold_even)
        work = () -> for _ in 1:count
            launch()
        end
        time += elapsed_ns(work)
        copyto!(test, d_test)
        error = test != (count % 2 == 0 ? gold_even : gold_odd)
        error && break
    end

    @printf("Total kernel execution time: %f (s)\n", Float32(time) * 1.0f-9)
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
