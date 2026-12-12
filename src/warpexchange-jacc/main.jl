# warpexchange: cub-style BlockLoad (direct, blocked) -> WarpExchange
# BlockedToStriped -> BlockStore (direct, blocked); the exchange works per warp,
# on tiles of 32 lanes x 4 items. Ported from warpexchange-cuda. The exchange is a fixed
# permutation inside each tile, so each work item writes one output element:
# o[t*4 + j] = d[j*32 + t] within the tile.
# Usage: main.jl <number of rows> <number of columns> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ITEMS_PER_THREAD = Int32(4)
const BLOCK_SIZE = Int32(32)  # warp_threads: the exchange tile is one warp
const TILE = ITEMS_PER_THREAD * BLOCK_SIZE

@inline function exchange_kernel(i, d, o, n::Int32)
    p = (i - 1) % Int32
    base = p & ~(TILE - Int32(1))           # tile start (TILE is a power of two)
    r = p - base                            # blocked position t*4 + j
    t = r >> 2
    j = r & Int32(3)
    src = base + j * BLOCK_SIZE + t         # striped source j*32 + t
    # a partial last tile leaves CUDA's unloaded items uninitialized; write 0
    @inbounds o[i] = src < n ? d[src + 1] : Int32(0)
    return nothing
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nrows = parse(Int, args[1])
    ncols = parse(Int, args[2])
    repeat = parse(Int, args[3])
    n = nrows * ncols  # the kernel takes an int n, as in CUDA

    A = Int32[i for i in 0:(n - 1)]
    out = Vector{Int32}(undef, n)
    d_A = JACC.array(A)
    d_out = JACC.array(Int32, n)
    n32 = Int32(n)

    launch() = JACC.parallel_for(range = n, f = exchange_kernel, args = (d_A, d_out, n32),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    timed() = for _ in 1:repeat
        launch()
    end
    t = elapsed_ns(timed)
    @printf("Average execution time of kernel: %f (us)\n", (t * 1.0f-3) / repeat)

    copyto!(out, d_out)

    # input:  0,1,2,3,4,5 ...
    # output: 0,32,64,96,1,33,...
    items_per_block = ITEMS_PER_THREAD * BLOCK_SIZE
    if n % items_per_block == 0
        ok = true
        k = 0
        while ok && k < n
            i = k
            for j in 0:(ITEMS_PER_THREAD - 1)
                for m in 0:(BLOCK_SIZE - 2)
                    if i + (m + 1) * ITEMS_PER_THREAD < n
                        if out[i + (m + 1) * ITEMS_PER_THREAD + 1] - out[i + m * ITEMS_PER_THREAD + 1] != 1
                            @printf("Error at index %d\n", i + (m + 1) * ITEMS_PER_THREAD)
                            ok = false
                            break
                        end
                    end
                end
                ok || break
                i += 1
            end
            k += items_per_block
        end
        @printf("%s\n", ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
