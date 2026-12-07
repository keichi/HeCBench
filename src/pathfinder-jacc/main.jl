# pathfinder: dynamic programming over a 2D grid, row by row, each cell
# adding its weight to the cheapest of the three cells below it.
# Ported from pathfinder-cuda. Usage: julia --project=../jacc-common main.jl <column length> <row length> <pyramid_height>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const HALO = 1
const NUMBER_THREADS = 250
const M_SEED = 9

# The CUDA kernel advances `pyramid_height` rows per launch: each block keeps
# a row segment in two shared buffers and recomputes a shrinking halo
# ("ghost zone"), with a __syncthreads per row. JACC has no block-shared
# memory, so each work item does the same in registers for its own column:
# it loads the 2K + 1 values around it and advances them K rows, computing
# the cells of the shrinking window itself (no cooperation). K is a
# compile-time constant independent of pyramid_height (which is validated as
# in the original, but only sets the CUDA launch count): the window then
# stays in registers. Columns outside the grid hold BIG and are never
# updated, so the min ignores them (the original clamps the neighbours).
const K = 8
const BIG = typemax(Int32) ÷ Int32(2)

# advance_kernel(i, wall, src, dst, cols, t, Val(S)): rows t + 1 .. t + S.
# v_j holds column n - S + j - 1 (j = 1 .. 2S + 1); cells near the window
# edges lack a neighbour and go wrong, one cell per row, so after S rows
# only the centre v_{S+1} is used.
for S in (1, K)
    W = 2 * S + 1
    @eval @inline function advance_kernel(i, wall, src, dst, cols::Int32, t::Int32, ::Val{$S})
        n = (i - 1) % Int32
        Base.Cartesian.@nexprs $W j -> begin
            p_j = n - Int32($S) + Int32(j - 1)
            in_j = p_j >= Int32(0) && p_j < cols
            v_j = in_j ? (@inbounds src[p_j + Int32(1)]) : BIG
        end
        for r in Int32(1):Int32($S)
            base = (t + r) * cols + Int32(1)
            v_0 = v_1  # the window edges have only one neighbour
            $(Symbol("v_", W + 1)) = $(Symbol("v_", W))
            Base.Cartesian.@nexprs $W j -> begin
                m_j = min(v_{j - 1}, v_j, v_{j + 1})
                w_j = in_j ? (@inbounds wall[base + p_j]) : Int32(0)
            end
            Base.Cartesian.@nexprs $W j -> (v_j = in_j ? w_j + m_j : BIG)
        end
        @inbounds dst[i] = $(Symbol("v_", S + 1))
        return nothing
    end
end

function run_pathfinder!(d_src, d_dst, d_wall, rows, cols)
    t = 0
    while t < rows - 1
        s = min(K, rows - 1 - t)
        S = s == K ? Val(K) : Val(1)
        step = s == K ? K : 1
        JACC.parallel_for(range = cols, f = advance_kernel,
                          args = (d_wall, d_src, d_dst, Int32(cols), Int32(t), S),
                          sync = false, threads = 256, shmem_size = 0)
        d_src, d_dst = d_dst, d_src
        t += step
    end
    return d_src
end

# reference.h
function pathfinder_reference(wall, rows, cols)
    src = wall[1:cols]
    dst = similar(src)
    for t in 0:(rows - 2)
        for n in 0:(cols - 1)
            minv = src[n + 1]
            if n > 0 && src[n] < minv
                minv = src[n]
            end
            if n < cols - 1 && src[n + 2] < minv
                minv = src[n + 2]
            end
            dst[n + 1] = wall[(t + 1) * cols + n + 1] + minv
        end
        src, dst = dst, src
    end
    return src
end

function main(args)
    if length(args) == 3
        cols, rows, pyramid_height = parse.(Int32, args)
    else
        @printf("Usage: %s <column length> <row length> <pyramid_height>\n", PROGRAM_FILE)
        exit(1)
    end
    if rows < 1 || cols < 1 || pyramid_height < 1
        println(stderr, "error: rows, cols, and pyramid_height must be positive")
        exit(1)
    end
    if rows > typemax(Int32) ÷ cols
        println(stderr, "error: rows * cols exceeds INT_MAX")
        exit(1)
    end
    lws = NUMBER_THREADS
    smallBlockCol = lws - pyramid_height * HALO * 2
    if smallBlockCol < 1
        @printf(stderr, "error: pyramid_height (%d) too large for work-group size %d\n", pyramid_height, lws)
        exit(1)
    end
    rows, cols = Int(rows), Int(cols)

    g = CRand(M_SEED)
    data = Vector{Int32}(undef, rows * cols)
    for k in eachindex(data)  # row-major, as the original's i/j loops
        data[k] = crand(g) % Int32(10)
    end

    start = time_ns()
    # The whole grid goes to the device (the original copies rows 1.. as the
    # wall and row 0 as the source); wall row r is data row r here.
    d_wall = JACC.array(data)
    d_src = JACC.array(data[1:cols])
    d_dst = JACC.zeros(Int32, cols)

    # JIT warm-up on scratch copies (each kernel variant once)
    w1, w2 = JACC.array(data[1:cols]), JACC.zeros(Int32, cols)
    run_pathfinder!(w1, w2, d_wall, min(rows, K + 2), cols)
    JACC.synchronize()

    local d_out
    ktime = elapsed_ns() do
        d_out = run_pathfinder!(d_src, d_dst, d_wall, rows, cols)
    end
    @printf("Total kernel execution time: %lf (s)\n", ktime * 1e-9)

    result = Array(d_out)
    time = time_ns() - start
    @printf("Device offloading time = %lf (s)\n", time * 1e-9)

    ref = pathfinder_reference(data, rows, cols)
    unequal = result != ref
    println(unequal ? "FAIL" : "PASS")
    exit(unequal ? 1 : 0)
end

main(ARGS)
