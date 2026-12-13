# matrixT: NVIDIA's transpose sample: copies and transposes of a square float
# matrix with 16x16 tiles, naive, shared-memory (padded, swizzled, diagonal
# block order) and partial (coarse/fine-grained) variants.
# Ported from matrixT-cuda (no -omp version). The shared-memory kernels keep
# CUDA's structure with JACC.shared (blocks of TILE_DIM x BLOCK_ROWS work
# items, one sync_workgroup at cg::sync), since the benchmark measures them.
# Usage: julia --project=../jacc-common main.jl <row_dim_size> <col_dim_size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TILE_DIM = Int32(16)
const BLOCK_ROWS = Int32(16)
const NT = Int(TILE_DIM * BLOCK_ROWS)       # work items per block
const SHN = Int(TILE_DIM * (TILE_DIM + 1))  # largest tile (padded)

# blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y of work item i (grid gx wide)
@inline function ids(i, gx::Int32)
    bid, tid = divrem((i - 1) % Int32, Int32(NT))
    by, bx = divrem(bid, gx)
    ty, tx = divrem(tid, TILE_DIM)
    return bx, by, tx, ty
end
# Call-site @inline: the plain JACC.shared call is not inlined and writes a
# 32-byte array descriptor per work item to local memory (3x slower here).
@inline shared_tile() = @inline JACC.shared(JACC.default_backend_type(), SharedZeros{Float32,SHN}())
# tile[r][c] with row stride S
@inline tix(r, c, S) = r * S + c + Int32(1)

function copy_kernel(i, odata, idata, width::Int32, height::Int32, gx::Int32)
    bx, by, tx, ty = ids(i, gx)
    xIndex = bx * TILE_DIM + tx
    yIndex = by * TILE_DIM + ty
    index = xIndex + width * yIndex
    k = Int32(0)
    while k < TILE_DIM
        @inbounds odata[index+k*width+1] = idata[index+k*width+1]
        k += BLOCK_ROWS
    end
    return nothing
end

function copy_shared_kernel(i, odata, idata, width::Int32, height::Int32, gx::Int32)
    tile = shared_tile()
    bx, by, tx, ty = ids(i, gx)
    xIndex = bx * TILE_DIM + tx
    yIndex = by * TILE_DIM + ty
    index = xIndex + width * yIndex
    k = Int32(0)
    while k < TILE_DIM
        if xIndex < width && yIndex < height
            @inbounds tile[tix(ty, tx, TILE_DIM)] = idata[index+1]
        end
        k += BLOCK_ROWS
    end
    JACC.sync_workgroup()
    k = Int32(0)
    while k < TILE_DIM
        if xIndex < width && yIndex < height
            @inbounds odata[index+1] = tile[tix(ty, tx, TILE_DIM)]
        end
        k += BLOCK_ROWS
    end
    return nothing
end

function naive_kernel(i, odata, idata, width::Int32, height::Int32, gx::Int32)
    bx, by, tx, ty = ids(i, gx)
    xIndex = bx * TILE_DIM + tx
    yIndex = by * TILE_DIM + ty
    index_in = xIndex + width * yIndex
    index_out = yIndex + height * xIndex
    k = Int32(0)
    while k < TILE_DIM
        @inbounds odata[index_out+k+1] = idata[index_in+k*width+1]
        k += BLOCK_ROWS
    end
    return nothing
end

# Mode selects the kernel: :coalesced (S = 16), :nobank (S = 17), :swizzle,
# :diagonal (S = 17, diagonal block order), :fine, :coarse (partial transposes)
function tiled_kernel(i, ::Val{Mode}, odata, idata, width::Int32, height::Int32,
                      gx::Int32, gy::Int32) where {Mode}
    S = (Mode === :coalesced || Mode === :swizzle) ? TILE_DIM : TILE_DIM + Int32(1)
    tile = shared_tile()
    bx, by, tx, ty = ids(i, gx)
    if Mode === :diagonal
        if width == height
            by2 = bx
            bx2 = (bx + by) % gx
        else
            bid = bx + gx * by
            by2 = bid % gy
            bx2 = ((bid ÷ gy) + by2) % gx
        end
        bx, by = bx2, by2
    end
    xIndex = bx * TILE_DIM + tx
    yIndex = by * TILE_DIM + ty
    index_in = xIndex + yIndex * width
    if Mode === :fine
        index_out = index_in
        ostride = height
    else
        xIndex = by * TILE_DIM + tx
        yIndex = bx * TILE_DIM + ty
        index_out = xIndex + yIndex * height
        ostride = height
    end
    k = Int32(0)
    while k < TILE_DIM
        c = Mode === :swizzle ? xor(tx, ty + k) : tx    # SWIZZLE(row, col)
        @inbounds tile[tix(ty + k, c, S)] = idata[index_in+k*width+1]
        k += BLOCK_ROWS
    end
    JACC.sync_workgroup()
    k = Int32(0)
    while k < TILE_DIM
        if Mode === :coarse
            v = @inbounds tile[tix(ty + k, tx, S)]
        elseif Mode === :swizzle
            v = @inbounds tile[tix(tx, xor(ty + k, tx), S)]
        else
            v = @inbounds tile[tix(tx, ty + k, S)]
        end
        @inbounds odata[index_out+k*ostride+1] = v
        k += BLOCK_ROWS
    end
    return nothing
end

const KERNELS = (
    ("simple memory copy  ", :copy),
    ("shared memory copy  ", :copyshared),
    ("coarse-grained      ", :coarse),
    ("fine-grained        ", :fine),
    ("transpose naive     ", :naive),
    ("transpose coalesced ", :coalesced),
    ("transpose smem pad  ", :nobank),
    ("transpose swizzle   ", :swizzle),
    ("transpose diagonal  ", :diagonal),
)

function launch(mode::Symbol, d_odata, d_idata, w::Int32, h::Int32, gx::Int32, gy::Int32)
    n = Int(gx) * Int(gy) * NT
    if mode === :copy
        JACC.parallel_for(range = n, f = copy_kernel, args = (d_odata, d_idata, w, h, gx),
                          sync = false, threads = NT, shmem_size = 0)
    elseif mode === :naive
        JACC.parallel_for(range = n, f = naive_kernel, args = (d_odata, d_idata, w, h, gx),
                          sync = false, threads = NT, shmem_size = 0)
    elseif mode === :copyshared
        JACC.parallel_for(range = n, f = copy_shared_kernel, args = (d_odata, d_idata, w, h, gx),
                          sync = false, threads = NT, shmem_size = SHN * 4)
    else
        JACC.parallel_for(range = n, f = tiled_kernel,
                          args = (Val(mode), d_odata, d_idata, w, h, gx, gy),
                          sync = false, threads = NT, shmem_size = SHN * 4)
    end
end

function check(gold, h_odata)
    @inbounds for i in eachindex(gold)
        abs(gold[i] - h_odata[i]) > 0.01f0 && return false
    end
    return true
end

function show_help()
    print("\nCommand line options\n")
    print("\t<row_dim_size> (matrix row    dimensions)\n")
    print("\t<col_dim_size> (matrix column dimensions)\n")
    print("\t<repeat> (kernel execution count)\n")
end

function main(args)
    if length(args) != 3
        show_help()
        return 0
    end
    size_x, size_y, repeat = parse.(Int, args)
    if size_x != size_y
        @printf("Error: non-square matrices (row_dim_size(%d) != col_dim_size(%d))\nExiting...\n\n",
                size_x, size_y)
        exit(1)
    end
    if size_x % TILE_DIM != 0 || size_y % TILE_DIM != 0
        print("Matrix size must be integral multiple of tile size\nExiting...\n\n")
        exit(1)
    end
    gx = Int32(size_x ÷ TILE_DIM)
    gy = Int32(size_y ÷ TILE_DIM)
    if gx < 1 || gy < 1
        print("grid size computation incorrect in test \nExiting...\n\n")
        exit(1)
    end
    n = size_x * size_y
    h_idata = Float32.(0:n-1)
    h_odata = Vector{Float32}(undef, n)
    transpose_gold = Vector{Float32}(undef, n)
    d_idata = JACC.array(h_idata)
    d_odata = JACC.array(Float32, n)
    for y in 0:size_y-1, x in 0:size_x-1
        transpose_gold[x*size_y+y+1] = h_idata[y*size_x+x+1]
    end

    @printf("\nMatrix size: %dx%d (%dx%d tiles), tile size: %dx%d, block size: %dx%d\n\n",
            size_x, size_y, gx, gy, TILE_DIM, TILE_DIM, TILE_DIM, BLOCK_ROWS)

    w, h = Int32(size_x), Int32(size_y)
    success = true
    for (name, mode) in KERNELS
        if mode === :copy || mode === :copyshared
            gold = h_idata
        elseif mode === :coarse || mode === :fine
            gold = h_odata   # not full transposes: the check is bypassed
        else
            gold = transpose_gold
        end
        launch(mode, d_odata, d_idata, w, h, gx, gy)   # JIT warm-up
        time = elapsed_ns() do
            for _ in 1:repeat
                launch(mode, d_odata, d_idata, w, h, gx, gy)
            end
        end
        @printf("Average kernel (%s) execution time: %f (us)\n", name, (Float32(time) * 1.0f-3) / repeat)
        copyto!(h_odata, d_odata)
        if !check(gold, h_odata)
            @printf("*** %s kernel FAILED ***\n", name)
            success = false
        end
    end
    println(success ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
