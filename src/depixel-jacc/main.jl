# depixel: pixel connectivity (check_connect) and cross elimination
# (eliminate_crosses) of the depixelizing pixel-art algorithm.
# Ported from depixel-cuda. Usage: julia --project=../jacc-common main.jl <image width> <image height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const nthreads = 256

@inline saturate(x::Float32) = ifelse(x > 1.0f0, 1.0f0, ifelse(x >= 0.0f0, x, 0.0f0))  # NaN -> 0
@inline f2u(x::Float32) = unsafe_trunc(UInt32, x)

# muladd: nvcc contracts these into FMAs, in this order
@inline function rgbToyuv(x::Float32, y::Float32, z::Float32)
    yx = muladd(0.114f0, z, muladd(0.299f0, x, 0.587f0 * y))  # nvcc's order (SASS)
    yy = muladd(0.713f0, x - yx, 0.5f0)
    yz = muladd(0.564f0, z - yx, 0.5f0)
    yx = saturate(yx); yy = saturate(yy); yz = saturate(yz)
    return (UInt32(255) << 24) | (f2u(yz * 255.0f0) << 16) | (f2u(yy * 255.0f0) << 8) | f2u(yx * 255.0f0)
end

@inline function isConnected(lnode::UInt32, rnode::UInt32)
    ly = (lnode & 0xff) % Int32
    lu = ((lnode >> 8) & 0xff) % Int32
    lv = ((lnode >> 16) & 0xff) % Int32
    ry = (rnode & 0xff) % Int32
    ru = ((rnode >> 8) & 0xff) % Int32
    rv = ((rnode >> 16) & 0xff) % Int32
    return !((abs(ly - ry) > 48) || (abs(lu - ru) > 7) || (abs(lv - rv) > 6))
end

@inline bitCount(v::UInt32) = count_ones(v) % UInt32  # the original's loop is __popc

@inline yuvat(rgba, k) = @inbounds rgbToyuv(rgba[3k + 1], rgba[3k + 2], rgba[3k + 3])

@inline function check_connect(i, rgba, connect, w::Int32, h::Int32)
    center = (i - 1) % UInt32
    row = (center ÷ (w % UInt32)) % Int32
    column = (center % (w % UInt32)) % Int32
    con = UInt32(0)
    yuv_c = yuvat(rgba, center)
    @inline nb(nr, nc, s) = UInt32(!((row == nr) && (column == nc)) && isConnected(yuv_c, yuvat(rgba, nr * w + nc))) << s
    # upper left
    con += nb((row > 0 && column > 0) ? row - Int32(1) : row, (column > 0 && row > 0) ? column - Int32(1) : column, 0)
    # upper
    con += nb((row > 0) ? row - Int32(1) : row, column, 1)
    # upper right
    con += nb((row > 0 && column < w - 1) ? row - Int32(1) : row, (column < w - 1 && row > 0) ? column + Int32(1) : column, 2)
    # right
    con += nb(row, (column < w - 1) ? column + Int32(1) : column, 3)
    # lower right
    con += nb((row < h - 1 && column < w - 1) ? row + Int32(1) : row, (column < w - 1 && row < h - 1) ? column + Int32(1) : column, 4)
    # lower
    con += nb((row < h - 1) ? row + Int32(1) : row, column, 5)
    # lower left
    con += nb((row < h - 1 && column > 0) ? row + Int32(1) : row, (column > 0 && row < h - 1) ? column - Int32(1) : column, 6)
    # left
    con += nb(row, (column > 0) ? column - Int32(1) : column, 7)
    con &= 0xff  # unsigned char
    @inbounds connect[center + 1] = (yuv_c >> 16 & 0xFF) << 24 | (yuv_c >> 8 & 0xFF) << 16 | (yuv_c & 0xFF) << 8 | con
    return nothing
end

# Walk along a curve of pixels with exactly two connections. `third` selects
# the third walk's switch, where case 64 falls through into case 1.
@inline function walk(id, w::Int32, h::Int32, c_row::Int32, c_column::Int32, edge::UInt32, s::Int32, third::Bool)
    @inbounds curve = id[c_row * w + c_column + 1] & 0xFF
    while bitCount(curve) == 2 && s < w * h
        edge = curve - edge
        if edge == 1
            c_row -= Int32(1); c_column -= Int32(1)
        elseif edge == 2
            c_row -= Int32(1)
        elseif edge == 4
            c_row -= Int32(1); c_column += Int32(1)
        elseif edge == 8
            c_column += Int32(1)
        elseif edge == 16
            c_row += Int32(1); c_column += Int32(1)
        elseif edge == 32
            c_row += Int32(1)
        elseif edge == 64
            if third  # no break: falls through into case 1
                c_column -= Int32(2)
            else
                c_row += Int32(1); c_column -= Int32(1)
            end
        elseif edge == 128
            c_column -= Int32(1)
        end
        edge = (edge > 8) ? edge >> 4 : edge << 4
        @inbounds curve = id[c_row * w + c_column + 1] & 0xFF
        s += Int32(1)
    end
    return s
end

@inline function eliminate_crosses(i, id, od, w::Int32, h::Int32)
    center = (i - 1) % UInt32
    c = (i - 1) % Int32
    row = (center ÷ (w % UInt32)) % Int32
    column = (center % (w % UInt32)) % Int32
    start_row = (row > 2) ? row - Int32(3) : Int32(0)
    start_column = (column > 2) ? column - Int32(3) : Int32(0)
    end_row = (row < w - 4) ? row + Int32(4) : w - Int32(1)  # w and h as in the original
    end_column = (column < h - 4) ? column + Int32(4) : h - Int32(1)
    weight_l = Int32(0)
    weight_r = Int32(0)
    o = UInt32(0)
    @inbounds idc = id[c + 1]
    if (row < h - 1) && (column < w - 1)
        @inbounds idc1 = id[c + 2]
        @inbounds idcw1 = id[c + w + 2]
        o = (idc & 0x08) >> 3 | ((idcw1 & 0x02) >> 1) << 1 | ((idcw1 & 0x80) >> 7) << 2 | ((idc & 0x20) >> 5) << 3
        if (idc & 0x10) != 0 && (idc1 & 0x40) != 0
            if (idc & 0x28) != 0 && (idc1 & 0xA0) != 0
                @inbounds od[c + 1] = ((idc >> 8) & 0xFFFFFF) << 8 | o
                return nothing
            end
            idc == 0x10 && (weight_l += Int32(5))
            idc1 == 0x40 && (weight_r += Int32(5))

            sum_l = Int32(0)
            sum_r = Int32(0)
            for ii in start_row:end_row
                for j in start_column:end_column
                    k = ii * w + j
                    if k != c && k != c + 1
                        @inbounds v = id[k + 1] >> 8
                        sum_l += Int32(isConnected(idc >> 8, v))
                        sum_r += Int32(isConnected(idc1 >> 8, v))
                    end
                end
            end
            weight_r += (sum_l > sum_r) ? (sum_l - sum_r) : Int32(0)
            weight_l += (sum_l < sum_r) ? (sum_r - sum_l) : Int32(0)

            sum_l = walk(id, w, h, row, column, UInt32(16), Int32(1), false)
            sum_l = walk(id, w, h, row + Int32(1), column + Int32(1), UInt32(1), sum_l, false)
            sum_r = walk(id, w, h, row, column + Int32(1), UInt32(64), Int32(1), true)
            sum_r = walk(id, w, h, row + Int32(1), column, UInt32(4), sum_r, false)

            weight_l += (sum_l > sum_r) ? (sum_l - sum_r) : Int32(0)
            weight_r += (sum_l < sum_r) ? (sum_r - sum_l) : Int32(0)

            if weight_l > weight_r
                o |= 0x10
                @inbounds od[c + 1] = ((idc >> 8) & 0xFFFFFF) << 8 | o
                return nothing
            elseif weight_r > weight_l
                o |= 0x20
                @inbounds od[c + 1] = ((idc >> 8) & 0xFFFFFF) << 8 | o
                return nothing
            end
        end
        o = o | (((idc & 0x10) >> 4) << 4) | (((idc1 & 0x40) >> 6) << 5)
    end
    @inbounds od[c + 1] = ((idc >> 8) & 0xFFFFFF) << 8 | o
    return nothing
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <image width> <image height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    width = parse(Int32, args[1])
    height = parse(Int32, args[2])
    repeat = parse(Int, args[3])
    size = Int(width * height)

    gen = MT19937(19937)
    h_img = Vector{Float32}(undef, 3 * size)
    h_out = Vector{UInt32}(undef, size)
    d_img = JACC.array(Float32, 3 * size)
    d_tmp = JACC.array(UInt32, size)
    d_out = JACC.array(UInt32, size)

    items = (size ÷ nthreads) * nthreads  # assume that size is a multiple of nthreads
    run() = if items > 0
        JACC.parallel_for(range = items, f = check_connect, args = (d_img, d_tmp, width, height),
                          threads = nthreads, shmem_size = 0, sync = false)
        JACC.parallel_for(range = items, f = eliminate_crosses, args = (d_tmp, d_out, width, height),
                          threads = nthreads, shmem_size = 0, sync = false)
    end
    # JIT warm-up on a zero image (the timed runs overwrite every output used)
    copyto!(d_img, zeros(Float32, 3 * size))
    run()

    sum = 0.0f0
    total_time = 0.0f0
    for n in 1:repeat
        for k in 1:3:3*size
            h_img[k] = uniform_float(gen, 0.0f0, 0.4f0)
            h_img[k+1] = uniform_float(gen, 0.0f0, 0.4f0)
            h_img[k+2] = uniform_float(gen, 0.0f0, 0.4f0)
        end
        copyto!(d_img, h_img)
        total_time += Float32(elapsed_ns(run) * 1e-9)
        copyto!(h_out, d_out)

        lsum = 0.0f0
        for o in h_out
            lsum += Float32(o & 0xff) / 256.0f0 +
                    Float32((o >> 8) & 0xff) / 256.0f0 +
                    Float32((o >> 16) & 0xff) / 256.0f0 +
                    Float32((o >> 24) & 0xff) / 256.0f0
        end
        sum += lsum / Float32(size)
    end

    @printf("Image size: %d (width) x %d (height)\ncheckSum: %f\n", width, height, sum)
    @printf("Average kernel time over %d iterations: %f (s)\n", repeat, total_time / repeat)
end

main(ARGS)
