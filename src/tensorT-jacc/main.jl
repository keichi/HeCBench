# tensorT: 6-D tensor transpose (1,2,3,4,5,6 -> 2,3,4,6,1,5) of doubles.
# Ported from tensorT-omp (same as -cuda). Usage: julia --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const d1, d2, d3, d4, d5, d6 = Int32(41), Int32(13), Int32(11), Int32(9), Int32(76), Int32(50)
const data_size = d1 * d2 * d3 * d4 * d5 * d6

const shape_output = (d2, d3, d1)
const shape_input = (d4, d5, d6)
const shape_output_r = (1.0f0 / d2, 1.0f0 / d3, 1.0f0 / d1)
const shape_input_r = (1.0f0 / d4, 1.0f0 / d5, 1.0f0 / d6)
const stride_output_local = (d1, d1 * d2, Int32(1))
const stride_output_global = (Int32(1), d2, d2 * d3 * d4 * d6)
const stride_input = (d2 * d3, d2 * d3 * d4 * d6 * d1, d2 * d3 * d4)

function verify(input, output)
    input_offset = 2 + d1 * (2 + d2 * (2 + d3 * (2 + d4 * (0 + 2 * d5))))
    output_offset = 2 + d2 * (2 + d3 * (2 + d4 * (2 + d6 * (2 + 0 * d1))))
    for i in 0:(d5 - 1)
        if input[input_offset + i * d1 * d2 * d3 * d4 + 1] != output[output_offset + i * d2 * d3 * d4 * d6 * d1 + 1]
            println("FAIL")
            return
        end
    end
    println("PASS")
end

# C `int * float` then truncation to int: the original's division by multiplication.
@inline divr(it::Int32, r::Float32) = unsafe_trunc(Int32, Float32(it) * r)

# The original stages each block's input tile (tile_size contiguous doubles)
# in shared memory only to read it in another order: one work item per
# element of the tile, reading the tile straight from global memory.
@inline function transpose_kernel(k, tile_size::Int32, input, output, sin, sinr, stin, sout, soutr, sloc, sglob)
    k0 = (k - 1) % Int32
    block_idx, i = divrem(k0, tile_size)
    it = block_idx
    offset1 = Int32(0)
    for d in 1:3
        im = divr(it, sinr[d])
        offset1 += stin[d] * (it - im * sin[d])
        it = im
    end
    it = i
    offset2 = Int32(0)
    local_offset = Int32(0)
    for d in 1:3
        im = divr(it, soutr[d])
        tmp = it - im * sout[d]
        offset2 += sglob[d] * tmp
        local_offset += sloc[d] * tmp
        it = im
    end
    @inbounds output[offset1 + offset2 + Int32(1)] = input[local_offset + block_idx * tile_size + Int32(1)]
    return nothing
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    input = Float64.(0:(data_size - 1))
    output = zeros(Float64, data_size)

    nblocks = d4 * d5 * d6
    tile_size = d1 * d2 * d3

    d_input = JACC.array(input)
    d_output = JACC.array(Float64, Int(data_size))
    kargs = (tile_size, d_input, d_output, shape_input, shape_input_r, stride_input,
             shape_output, shape_output_r, stride_output_local, stride_output_global)
    launch() = JACC.parallel_for(range = Int(nblocks) * Int(tile_size), f = transpose_kernel,
                                 args = kargs, sync = false, shmem_size = 0)
    launch()  # JIT warm-up

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", Float32(t * 1.0f-6) / repeat)

    copyto!(output, d_output)
    verify(input, output)
end

main(ARGS)
