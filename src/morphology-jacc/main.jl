# morphology: dilation and erosion with van Herk/Gil-Werman windows (horizontal then vertical pass).
# Ported from morphology-omp (checked against morphology-cuda).
# Usage: julia --project=../jacc-common main.jl <kernel width> <kernel height> <image width> <image height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLACK = 0x00
const WHITE = 0xff

struct Erode end
struct Dilate end
@inline elementOp(::Erode, a::UInt8, b::UInt8) = min(a, b)
@inline elementOp(::Dilate, a::UInt8, b::UInt8) = max(a, b)
borderValue(::Erode) = BLACK
borderValue(::Dilate) = WHITE

# The original's shared-memory two-way scan yields, for thread tx of a block,
# op over src[tidx .. tidx + selSize - 1]; each work item folds that window directly.
@inline function vhgw_horiz(i, dst, src, width::Int32, selSize::Int32, op)
    tidy, tidx = divrem((i - 1) % Int32, width)
    h = selSize ÷ Int32(2)
    if tidx + h < width - h
        base = tidy * width + tidx
        @inbounds v = src[base + Int32(1)]
        for k in Int32(1):(selSize - Int32(1))
            @inbounds v = elementOp(op, v, src[base + k + Int32(1)])
        end
        @inbounds dst[base + h + Int32(1)] = v
    end
    return nothing
end

@inline function vhgw_vert(i, dst, src, width::Int32, height::Int32, selSize::Int32, op, border::UInt8)
    tidy, tidx = divrem((i - 1) % Int32, width)
    h = selSize ÷ Int32(2)
    if tidy + h < height - h
        @inbounds v = src[tidy * width + tidx + Int32(1)]
        for k in Int32(1):(selSize - Int32(1))
            @inbounds v = elementOp(op, v, src[(tidy + k) * width + tidx + Int32(1)])
        end
        @inbounds dst[(tidy + h) * width + tidx + Int32(1)] = v
    end
    if tidy < h || tidy >= height - h
        @inbounds dst[tidy * width + tidx + Int32(1)] = border
    end
    return nothing
end

function morphology(op, img_d, tmp_d, width, height, hsize, vsize)
    n = Int(width) * Int(height)
    fill!(tmp_d, 0x00)  # cudaMemset before the timer
    border = borderValue(op)
    return Int(elapsed_ns() do
        JACC.parallel_for(range = n, f = vhgw_horiz, args = (tmp_d, img_d, width, hsize, op),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = n, f = vhgw_vert, args = (img_d, tmp_d, width, height, vsize, op, border),
                          sync = false, shmem_size = 0)
    end)
end

function main(args)
    if length(args) != 5
        @printf("Usage: %s <kernel width> <kernel height> ", PROGRAM_FILE)
        @printf("<image width> <image height> <repeat>\n")
        exit(1)
    end
    hsize, vsize, width, height, repeat = parse.(Int32, args)
    memSize = Int(width) * Int(height)

    srcImg = Vector{UInt8}(undef, memSize)
    for i in 0:(height - 1), j in 0:(width - 1)
        srcImg[i * width + j + 1] = (i == (height ÷ 2 - 1) && j == (width ÷ 2 - 1)) ? WHITE : BLACK
    end

    img_d = JACC.array(srcImg)
    tmp_d = JACC.array(UInt8, memSize)

    # JIT warm-up on a scratch copy (the passes update the image in place)
    warm = JACC.array(srcImg)
    morphology(Dilate(), warm, tmp_d, width, height, hsize, vsize)
    morphology(Erode(), warm, tmp_d, width, height, hsize, vsize)

    dilate_time = 0.0
    erode_time = 0.0
    for _ in 1:repeat
        dilate_time += morphology(Dilate(), img_d, tmp_d, width, height, hsize, vsize)
        erode_time += morphology(Erode(), img_d, tmp_d, width, height, hsize, vsize)
    end

    @printf("Average kernel execution time (dilate): %f (s)\n", (dilate_time * Float64(1.0f-9)) / repeat)
    @printf("Average kernel execution time (erode): %f (s)\n", (erode_time * Float64(1.0f-9)) / repeat)

    copyto!(srcImg, Array(img_d))
    s = 0
    for v in srcImg
        s += v
    end
    println(s == WHITE ? "PASS" : "FAIL")
end

main(ARGS)
