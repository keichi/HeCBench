# atomicReduction: integer sum reduction with one atomicAdd per thread.
# Ported from atomicReduction-cuda. Usage: julia --project=../jacc-common main.jl [<array length> <repeat>]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The kernels are grid-stride loops whose thread count (grid x block) is the
# point of the benchmark, so the loop is kept: one work item per CUDA thread,
# each reading V consecutive ints per step and adding its sum atomically.
@inline function atomic_reduction(i, in, out, arrayLength::Int32, nthreads::Int32, ::Val{V}) where {V}
    s = Int32(0)
    idx = (i - 1) % Int32
    j = idx * Int32(V)
    while j < arrayLength
        Base.Cartesian.@nexprs 16 k -> (k <= V && (@inbounds s += in[j + Int32(k)]))
        j += nthreads * Int32(V)
    end
    JACC.@atomic :monotonic out[1] += s
    return nothing
end

function main(args)
    arrayLength = 52428800
    block_sizes = (128, 256, 512, 1024)
    N = 100
    if length(args) == 2
        arrayLength = parse(Int, args[1])
        N = parse(Int, args[2])
    end
    println("Array size: ", Printf.format(Printf.Format("%g"), arrayLength * 4 / 1024.0 / 1024.0), " MB")
    println("Repeat the kernel execution: ", N, " times")

    g = CRand(1)
    array = Vector{Int32}(undef, arrayLength)
    checksum = Int32(0)
    for i in 1:arrayLength
        array[i] = crand(g) % Int32(2)
        checksum += array[i]
    end
    println("Device name: ", JACC.backend)

    d_in = JACC.array(array)
    d_out = JACC.zeros(Int32, 1)
    n32 = Int32(arrayLength)

    launch(V, grid, block) = JACC.parallel_for(range = grid * block, f = atomic_reduction,
        args = (d_in, d_out, n32, Int32(grid * block), Val(V)), sync = false,
        threads = block, shmem_size = 0)

    # warmup (also compiles every variant)
    for i in 1:N
        fill!(d_out, 0)
        launch(1, 2048, 256)
    end
    for V in (2, 4, 8, 16)
        launch(V, 2048 ÷ V, 256)
    end
    JACC.synchronize()

    GB = Float32(arrayLength * 4 * N)
    for block_size in block_sizes
        blocks = min(cld(arrayLength, block_size), 2048)
        for V in (1, 2, 4, 8, 16)
            t = elapsed_ns() do
                for i in 1:N
                    fill!(d_out, 0)
                    launch(V, blocks ÷ V, block_size)
                end
            end
            times = t * 1.0e-9
            print("Thread block size: ", block_size, ", ")
            println("The average performance of reduction is ",
                    Printf.format(Printf.Format("%g"), 1.0e-9 * GB / times), " GBytes/sec")
            s = Array(d_out)[1]
            println(s == checksum ? "VERIFICATION: PASS\n" : "VERIFICATION: FAIL!!\n")
        end
    end
end

main(ARGS)
