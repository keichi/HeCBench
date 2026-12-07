# matrix-rotate: in-place 90-degree rotation of an n x n matrix, one work item per layer.
# Ported from matrix-rotate-omp. Usage: julia --project=../jacc-common main.jl <matrix size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Rotate layer `layer` (0-based) of the row-major matrix; indices are Int32 as in the original.
@inline function rotate_layer(matrix, layer::Int32, n::Int32)
    o = Int32(1)
    first = layer
    last = n - o - layer
    for i in first:(last - o)
        offset = i - first
        @inbounds begin
            top = matrix[first * n + i + o]                                   # save top
            matrix[first * n + i + o] = matrix[(last - offset) * n + first + o]  # left -> top
            matrix[(last - offset) * n + first + o] = matrix[last * n + (last - offset) + o]  # bottom -> left
            matrix[last * n + (last - offset) + o] = matrix[i * n + last + o]  # right -> bottom
            matrix[i * n + last + o] = top                                    # top -> right
        end
    end
    return nothing
end

# Only n/2 work items, each a long latency-bound loop: JACC's default block size
# (max threads per block) puts them on ~3 SMs. 256 threads as in the CUDA launch
# spreads them over n/512 blocks (3.4x faster on an RTX 3060).
const BLOCK = 256

@inline rotate_kernel(i, matrix, n::Int32) = rotate_layer(matrix, (i - 1) % Int32, n)

function rotate_matrix_serial!(matrix, n::Int32)
    for layer in Int32(0):(n ÷ Int32(2) - Int32(1))
        rotate_layer(matrix, layer, n)
    end
end

function rotate_matrix_parallel!(h, n::Int32, repeat)
    d = JACC.array(h)
    warm = JACC.array(h)  # JIT warm-up on a scratch copy so the rotation count stays `repeat`
    JACC.parallel_for(range = Int(n ÷ Int32(2)), f = rotate_kernel, args = (warm, n), threads = BLOCK, shmem_size = 0)
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = Int(n ÷ Int32(2)), f = rotate_kernel, args = (d, n), threads = BLOCK, sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)
    copyto!(h, Array(d))
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <matrix size> <repeat>")
        exit(1)
    end
    n, repeat = parse.(Int, args)
    n32 = Int32(n)

    serial_res = Vector{Float32}(undef, n * n)
    for i in 0:(n - 1), j in 0:(n - 1)
        serial_res[i * n + j + 1] = Float32(Int32(i * n + j))
    end
    parallel_res = copy(serial_res)

    for _ in 1:repeat
        rotate_matrix_serial!(serial_res, n32)
    end

    rotate_matrix_parallel!(parallel_res, n32, repeat)

    ok = serial_res == parallel_res
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
