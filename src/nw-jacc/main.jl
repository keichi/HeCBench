# nw: Needleman-Wunsch global alignment, tiled anti-diagonal wavefront.
# Ported from nw-cuda (nw-omp has the same kernels). Usage: main.jl <dimension> <penalty> <repeat>
# Same structure as CUDA: a 16-work-item group per 16x16 tile, in-tile
# wavefront in JACC.shared memory with JACC.sync_workgroup (one work item per
# tile computing it serially was 6.7x slower: latency-bound).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 16
const SHMEM = 4 * ((BLOCK_SIZE + 1) * (BLOCK_SIZE + 1) + BLOCK_SIZE * BLOCK_SIZE)

const blosum62 = Int32[
  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4;
 -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4;
 -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4;
 -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4;
  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4;
 -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4;
 -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4;
  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4;
 -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4;
 -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4;
 -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4;
 -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4;
 -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4;
 -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4;
 -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4;
  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4;
  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4;
 -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4;
 -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4;
  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4;
 -2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4;
 -1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4;
  0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4;
 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1]

@inline function maximum3(a, b, c)
    k = a <= b ? b : a
    return k <= c ? c : k
end

# Stands in for the template JACC.shared copies into shared memory: every
# entry is written before it is read, so a constant zero needs no global load.
struct ZeroTemplate <: AbstractVector{Int32} end
Base.size(::ZeroTemplate) = ((BLOCK_SIZE + 1) * (BLOCK_SIZE + 1) + BLOCK_SIZE * BLOCK_SIZE,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

# kernel1/kernel2: one 16-work-item group per 16x16 tile; `lower` selects
# kernel2's (lower-right) tile coordinates.
@inline function nw_kernel(i, d_in, d_ref, tmpl, max_cols::Int32, blk::Int32, penalty::Int32,
                           block_width::Int32, lower::Bool)
    B = Int32(BLOCK_SIZE)
    sh = shared_inline(tmpl)
    SC = (y, x) -> x + y * (B + Int32(1)) + Int32(1)                        # SCORE(y, x)
    RF = (y, x) -> Int32((BLOCK_SIZE + 1) * (BLOCK_SIZE + 1)) + x + y * B + Int32(1)  # REF(y, x)
    bx, tx = divrem((i - 1) % Int32, B)
    if lower
        b_index_x = bx + block_width - blk
        b_index_y = block_width - bx - Int32(1)
    else
        b_index_x = bx
        b_index_y = blk - Int32(1) - bx
    end
    base = max_cols * B * b_index_y + B * b_index_x
    index = base + tx + (max_cols + Int32(1))
    index_n = base + tx + Int32(1)
    index_w = base + max_cols
    index_nw = base
    @inbounds begin
        if tx == 0
            sh[SC(tx, 0)] = d_in[index_nw + 1]
        end
        for ty in Int32(0):B-Int32(1)
            sh[RF(ty, tx)] = d_ref[index + max_cols * ty + 1]
        end
        sh[SC(tx + 1, 0)] = d_in[index_w + max_cols * tx + 1]
        sh[SC(0, tx + 1)] = d_in[index_n + 1]
        JACC.sync_workgroup()
        for m in Int32(0):B-Int32(1)
            if tx <= m
                x = tx + Int32(1)
                y = m - tx + Int32(1)
                sh[SC(y, x)] = maximum3(sh[SC(y - 1, x - 1)] + sh[RF(y - 1, x - 1)],
                                        sh[SC(y, x - 1)] - penalty,
                                        sh[SC(y - 1, x)] - penalty)
            end
            JACC.sync_workgroup()
        end
        for m in B-Int32(2):Int32(-1):Int32(0)
            if tx <= m
                x = tx + B - m
                y = B - tx
                sh[SC(y, x)] = maximum3(sh[SC(y - 1, x - 1)] + sh[RF(y - 1, x - 1)],
                                        sh[SC(y, x - 1)] - penalty,
                                        sh[SC(y - 1, x)] - penalty)
            end
            JACC.sync_workgroup()
        end
        for ty in Int32(0):B-Int32(1)
            d_in[index + max_cols * ty + 1] = sh[SC(ty + 1, tx + 1)]
        end
    end
    return nothing
end

maximum3_host(a, b, c) = max(max(a, b), c)

function host_tile!(input_itemsets, referrence, max_cols, penalty, b_index_x, b_index_y, sl, rl)
    B = BLOCK_SIZE
    for i in 0:B-1, j in 0:B-1
        rl[i*B+j+1] = referrence[max_cols*(b_index_y*B+i+1)+b_index_x*B+j+1+1]
    end
    for i in 0:B, j in 0:B
        sl[i*(B+1)+j+1] = input_itemsets[max_cols*(b_index_y*B+i)+b_index_x*B+j+1]
    end
    for i in 1:B, j in 1:B
        sl[i*(B+1)+j+1] = maximum3_host(sl[(i-1)*(B+1)+j-1+1] + rl[(i-1)*B+j-1+1],
                                        sl[i*(B+1)+j-1+1] - penalty,
                                        sl[(i-1)*(B+1)+j+1] - penalty)
    end
    for i in 0:B-1, j in 0:B-1
        input_itemsets[max_cols*(b_index_y*B+i+1)+b_index_x*B+j+1+1] = sl[(i+1)*(B+1)+j+1+1]
    end
end

# nw_host from reference.h; results are written into input_itemsets
function nw_host!(input_itemsets, referrence, max_cols, penalty)
    B = BLOCK_SIZE
    sl = zeros(Int32, (B + 1) * (B + 1))
    rl = zeros(Int32, B * B)
    nb = (max_cols - 1) ÷ B
    for blk in 1:nb, b_index_x in 0:blk-1
        host_tile!(input_itemsets, referrence, max_cols, penalty, b_index_x, blk - 1 - b_index_x, sl, rl)
    end
    for blk in 2:nb, b_index_x in blk-1:nb-1
        host_tile!(input_itemsets, referrence, max_cols, penalty, b_index_x, nb + blk - 2 - b_index_x, sl, rl)
    end
end

function run_nw!(d_in, d_ref, max_cols, block_width, penalty)
    for blk in Int32(1):block_width
        JACC.parallel_for(range = Int(blk) * BLOCK_SIZE, f = nw_kernel, threads = BLOCK_SIZE,
                          args = (d_in, d_ref, ZeroTemplate(), max_cols, blk, penalty, block_width, false),
                          sync = false, shmem_size = SHMEM)
    end
    for blk in block_width-Int32(1):Int32(-1):Int32(1)
        JACC.parallel_for(range = Int(blk) * BLOCK_SIZE, f = nw_kernel, threads = BLOCK_SIZE,
                          args = (d_in, d_ref, ZeroTemplate(), max_cols, blk, penalty, block_width, true),
                          sync = false, shmem_size = SHMEM)
    end
end

function main(args)
    @printf("WG size of kernel = %d \n", BLOCK_SIZE)
    if length(args) != 3
        println(stderr, "Usage: main.jl <max_rows/max_cols> <penalty> <repeat>")
        exit(1)
    end
    dim = parse(Int, args[1])
    penalty_t = parse(Int, args[2])
    repeat = parse(Int, args[3])
    if dim % 16 != 0
        println(stderr, "The dimension values must be a multiple of 16")
        exit(1)
    end
    max_rows = dim + 1
    max_cols = dim + 1
    penalty = Int32(penalty_t)

    reference = zeros(Int32, max_rows * max_cols)
    input_itemsets = zeros(Int32, max_rows * max_cols)
    output_itemsets = zeros(Int32, max_rows * max_cols)

    g = CRand(7)
    for i in 1:max_rows-1
        input_itemsets[i*max_cols+1] = crand(g) % 10 + 1
    end
    for j in 1:max_cols-1
        input_itemsets[j+1] = crand(g) % 10 + 1
    end
    for i in 1:max_cols-1, j in 1:max_rows-1
        reference[i*max_cols+j+1] = blosum62[input_itemsets[i*max_cols+1]+1, input_itemsets[j+1]+1]
    end
    for i in 1:max_rows-1
        input_itemsets[i*max_cols+1] = -i * penalty
    end
    for j in 1:max_cols-1
        input_itemsets[j+1] = -j * penalty
    end

    worksize = max_cols - 1
    block_width = Int32(worksize ÷ BLOCK_SIZE)
    @printf("block width = %d\n", block_width)

    d_in = JACC.array(input_itemsets)
    d_ref = JACC.array(reference)
    mc = Int32(max_cols)

    warmup = 100
    for _ in 1:warmup
        run_nw!(d_in, d_ref, mc, block_width, penalty)
    end
    t = elapsed_ns() do
        for _ in 1:repeat
            run_nw!(d_in, d_ref, mc, block_width, penalty)
        end
    end
    @printf("Total kernel execution time: %f (s)\n", Float32(t) * 1.0f-9 / repeat)

    copyto!(output_itemsets, d_in)

    nw_host!(input_itemsets, reference, max_cols, penalty)
    @printf("%s\n", input_itemsets == output_itemsets ? "PASS" : "FAIL")
end

main(ARGS)
