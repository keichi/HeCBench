# adjacent: block-wide adjacent difference (cub::BlockAdjacentDifference
# SubtractLeft/SubtractRight on blocks of BLOCK_THREADS * 4 ints).
# Ported from adjacent-cuda (adjacent-omp has the same loops); the cub block
# primitive becomes one work item per element that reads its neighbour within
# the block. Usage: main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ITEMS_PER_THREAD = 4

@inline function adj_diff_kernel(i, d_in, d_out, subtract_left::Bool, items_per_block::Int32)
    j = Core.Intrinsics.srem_int((i - 1) % Int32, items_per_block)  # position in the block
    @inbounds v = d_in[i]
    if subtract_left
        @inbounds d_out[i] = j - Int32(1) < Int32(0) ? v : v - d_in[i - 1]
    else
        @inbounds d_out[i] = j + Int32(1) >= items_per_block ? v : v - d_in[i + 1]
    end
    return nothing
end

function test(block_threads, num_items, repeat)
    items_per_block = block_threads * ITEMS_PER_THREAD
    num_items = (num_items + items_per_block - 1) ÷ items_per_block * items_per_block
    grid_size = num_items ÷ items_per_block
    ipb = Int32(items_per_block)

    h_in = Int32[i % 17 for i in 0:(num_items - 1)]
    h_out = Vector{Int32}(undef, num_items)
    r_out = Vector{Int32}(undef, num_items)

    d_in = JACC.array(h_in)
    d_out = JACC.array(Int32, num_items)
    # The timed SubtractRight runs in place in CUDA (d_out -> d_out), which is
    # safe there because each block loads its tile before storing. Work items
    # here are independent, so it writes to a scratch buffer instead.
    d_tmp = JACC.array(Int32, num_items)

    launch(src, dst, left) = JACC.parallel_for(range = num_items, f = adj_diff_kernel,
                                               args = (src, dst, left, ipb), sync = false, shmem_size = 0)

    # verify the SubtractLeft
    for _ in 1:repeat
        launch(d_in, d_out, true)
    end
    copyto!(h_out, d_out)
    for b in 0:(grid_size - 1), i in 0:(items_per_block - 1)
        k = b * items_per_block + i + 1
        r_out[k] = (i - 1) < 0 ? h_in[k] : h_in[k] - h_in[k - 1]
    end
    @printf("%s\n", r_out != h_out ? "FAIL" : "PASS")

    # verify the SubtractRight
    for _ in 1:repeat
        launch(d_in, d_out, false)
    end
    copyto!(h_out, d_out)
    for b in 0:(grid_size - 1), i in 0:(items_per_block - 1)
        k = b * items_per_block + i + 1
        r_out[k] = (i + 1) >= items_per_block ? h_in[k] : h_in[k] - h_in[k + 1]
    end
    @printf("%s\n", r_out != h_out ? "FAIL" : "PASS")

    timed() = for _ in 1:repeat
        launch(d_in, d_out, true)
        launch(d_out, d_tmp, false)
    end
    t = elapsed_ns(timed)
    @printf("Average execution time of the kernels (thread block size = %4d): %f (us)\n",
            block_threads, (t * 1.0f-3) / repeat)
    finalize(d_in); finalize(d_out); finalize(d_tmp)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nelems = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    for bt in (64, 128, 256, 512, 1024)
        test(bt, Int(nelems), repeat)
    end
end

main(ARGS)
