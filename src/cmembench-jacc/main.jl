# cmembench: constant memory bandwidth microbenchmark (gpumembench), with
# 4-, 8- and 16-byte accesses. Ported from cmembench-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VECTOR_SIZE = 1024

# int, int2, int4
const I1 = Int32
const I2 = NTuple{2, VecElement{Int32}}
const I4 = NTuple{4, VecElement{Int32}}

@inline init_vector(::Type{Int32}) = Int32(0)
@inline init_vector(::Type{NTuple{N, VecElement{Int32}}}) where {N} = ntuple(_ -> VecElement(Int32(0)), Val(N))
@inline reduce_vector(v::Int32) = v
@inline reduce_vector(v::NTuple{N, VecElement{Int32}}) where {N} = sum(e -> e.value, v)
@inline add_vector(t::Int32, v::Int32) = t + v
@inline add_vector(t::NTuple{N, VecElement{Int32}}, v::NTuple{N, VecElement{Int32}}) where {N} =
    ntuple(k -> VecElement(t[k].value + v[k].value), Val(N))

# JACC has no __constant__ memory: constant_data is a device array in global
# memory. Every work item reads the whole array (uniform loads), as in CUDA.
@inline function benchmark_constant(i, output, constant_data_p::AbstractVector{T}) where {T}
    sum = init_vector(T)
    for k in 0:3
        for j in 0:4:(VECTOR_SIZE ÷ (sizeof(T) ÷ sizeof(Int32)) - 1)
            @inbounds sum = add_vector(sum, constant_data_p[j + k + 1])
        end
    end
    if i == 1  # threadIdx.x == 0 && blockIdx.x == 0
        @inbounds output[1] = reduce_vector(sum)
    end
    return nothing
end

function test_case(::Type{T}, a, gridsize, repeat) where {T}
    BLOCK_SIZE = 256
    TOTAL_BLOCKS = gridsize ÷ BLOCK_SIZE

    constant_data = JACC.array(a)  # cudaMemcpyToSymbol
    constant_data_p = T === Int32 ? constant_data : reinterpret(T, constant_data)
    cd = JACC.array(Int32, 1)

    launch() = JACC.parallel_for(range = TOTAL_BLOCKS * BLOCK_SIZE, f = benchmark_constant,
                                 args = (cd, constant_data_p), threads = BLOCK_SIZE,
                                 sync = false, shmem_size = 0)

    # warm up
    for _ in 1:repeat
        launch()
    end

    fill!(cd, Int32(0))
    JACC.synchronize()

    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end

    # verify
    c = Array(cd)[1]
    @printf("%s\t", c == VECTOR_SIZE ? "PASS" : "FAIL")

    @printf("Average kernel execution time (memory access width = %d bytes): %f ms\n",
            sizeof(T), Float32(time) * 1.0f-6 / repeat)
end

function constbenchGPU(a, gridsize, repeat)
    test_case(I1, a, gridsize, repeat)
    test_case(I2, a, gridsize, repeat)
    test_case(I4, a, gridsize, repeat)
end

function main(args)
    if length(args) != 1
        println("Constant memory bandwidth microbenchmark")
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    println(stderr, "Note: JACC has no constant memory; this measures uniform loads from a global-memory array.")

    v = fill(Int32(1), VECTOR_SIZE)
    constbenchGPU(v, 4096 * VECTOR_SIZE, repeat)
end

main(ARGS)
