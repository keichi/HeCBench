# dwt2d: forward 5/3 2D discrete wavelet transform (Rodinia), on each colour
# component of a raw 8-bit RGB (or grey) image, over several levels.
# Ported from dwt2d-sycl (no -omp or -cuda version exists).
# Usage: julia --project=../jacc-common main.jl src_img [out_img] -d WxH [-c n] [-l levels] [-f|-r] [-5|-9] [-w]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THREADS = 256

divandrnd(a, b) = a % b != 0 ? a ÷ b + one(a) : a ÷ b

function usage()
    print("""dwt [otpions] src_img.rgb <out_img.dwt>
      -d, --dimension\t\tdimensions of src img, e.g. 1920x1080
      -c, --components\t\tnumber of color components, default 3
      -b, --depth\t\t\tbit depth, default 8
      -l, --level\t\t\tDWT level, default 3
      -D, --device\t\t\tcuda device
      -f, --forward\t\t\tforward transform
      -r, --reverse\t\t\treverse transform
      -9, --97\t\t\t9/7 transform (not implemented in OpenCL or SYCL)
      -5, --53\t\t\t5/3 transform
      -w  --write-visual\t\twrite output in visual (tiled) fashion instead of the linear
""")
end

# rgbToComponents / bwToComponent: bytes - 128 into int components
@inline function copy_src_to_components(i, r, g, b, src, pixels::Int32)
    p = (i - 1) % Int32
    if p < pixels
        @inbounds r[p + 1] = Int32(src[3 * p + 1]) - Int32(128)
        @inbounds g[p + 1] = Int32(src[3 * p + 2]) - Int32(128)
        @inbounds b[p + 1] = Int32(src[3 * p + 3]) - Int32(128)
    end
    return nothing
end

@inline function copy_src_to_component(i, c, src, pixels::Int32)
    p = (i - 1) % Int32
    if p < pixels
        @inbounds c[p + 1] = Int32(src[p + 1]) - Int32(128)
    end
    return nothing
end

# symmetric extension used by the pixel loaders: -1 -> 1, size -> size - 2
@inline mirror(d::Int32, size::Int32) = d >= size ? Int32(2) * size - Int32(2) - d : (d < Int32(0) ? -d : d)

# The SYCL kernel slides a window down each block of columns in shared memory:
# vertical lifting first (predict odd rows, then update even rows), then
# horizontal lifting (predict odd columns, then update even columns), on
# mirrored input. Every output depends only on its +-2 neighbourhood, so here
# it is two passes over the whole image: vertical into tmp, horizontal into
# the band layout. C integer division (truncation) as in the original.

# Forward53Predict / Forward53Update
@inline predict(prev::Int32, center::Int32, next::Int32) = center - (prev + next) ÷ Int32(2)
@inline update(prev::Int32, center::Int32, next::Int32) = center + (prev + next + Int32(2)) ÷ Int32(4)

# pixel of column x at row r (mirrored), and of row y at column c (mirrored)
@inline ld_col(a, x::Int32, r::Int32, sx::Int32, sy::Int32) = @inbounds a[mirror(r, sy) * sx + x + 1]
@inline ld_row(a, y::Int32, c::Int32, sx::Int32) = @inbounds a[y * sx + mirror(c, sx) + 1]

@inline function vertical53(i, input, tmp, sx::Int32, sy::Int32)
    y, x = divrem((i - 1) % Int32, sx)
    xm1 = ld_col(input, x, y - Int32(1), sx, sy)
    x0 = ld_col(input, x, y, sx, sy)
    xp1 = ld_col(input, x, y + Int32(1), sx, sy)
    if isodd(y)
        v = predict(xm1, x0, xp1)
    else
        xm2 = ld_col(input, x, y - Int32(2), sx, sy)
        xp2 = ld_col(input, x, y + Int32(2), sx, sy)
        v = update(predict(xm2, xm1, x0), x0, predict(x0, xp1, xp2))
    end
    @inbounds tmp[i] = v
    return nothing
end

@inline function horizontal53(i, tmp, out, sx::Int32, sy::Int32)
    y, x = divrem((i - 1) % Int32, sx)
    vm1 = ld_row(tmp, y, x - Int32(1), sx)
    v0 = ld_row(tmp, y, x, sx)
    vp1 = ld_row(tmp, y, x + Int32(1), sx)
    if isodd(x)
        h = predict(vm1, v0, vp1)
    else
        vm2 = ld_row(tmp, y, x - Int32(2), sx)
        vp2 = ld_row(tmp, y, x + Int32(2), sx)
        h = update(predict(vm2, vm1, v0), v0, predict(v0, vp1, vp2))
    end
    # VerticalDWTBandWriter: LL, HL, LH, HH bands one after another
    if isodd(x)
        column_offset = x ÷ Int32(2) + divandrnd(sx, Int32(2)) * divandrnd(sy, Int32(2))
        vertical_stride = sx ÷ Int32(2)
        low_to_high = (sx * sy) ÷ Int32(2)
    else
        column_offset = x ÷ Int32(2)
        vertical_stride = sx ÷ Int32(2) + (sx & Int32(1))
        low_to_high = divandrnd(sy, Int32(2)) * sx
    end
    @inbounds out[column_offset + (y ÷ Int32(2)) * vertical_stride + (y & Int32(1)) * low_to_high + 1] = h
    return nothing
end

function fdwt53(input, out, tmp, sizeX::Int32, sizeY::Int32, levels)
    n = Int(sizeX) * Int(sizeY)
    JACC.parallel_for(range = n, f = vertical53, args = (input, tmp, sizeX, sizeY), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = horizontal53, args = (tmp, out, sizeX, sizeY), sync = false, shmem_size = 0)
    if levels > 1
        # copy output's LL band back into input buffer
        llSizeX = divandrnd(sizeX, Int32(2))
        llSizeY = divandrnd(sizeY, Int32(2))
        JACC.synchronize()
        copyto!(input, 1, out, 1, Int(llSizeX) * Int(llSizeY))
        fdwt53(input, out, tmp, llSizeX, llSizeY, levels - 1)
    end
end

function nStage2dDWT(input, out, tmp, pixWidth, pixHeight, stages, forward)
    # the reverse transform is not implemented in the original either
    forward != 0 && fdwt53(input, out, tmp, Int32(pixWidth), Int32(pixHeight), stages)
    return 0
end

function samplesToChar(src::Vector{Int32})
    return UInt8[clamp(v + Int32(128), Int32(0), Int32(255)) for v in src]
end

function writeComponent(outfile, result, pixWidth, pixHeight)
    @printf("\nWriting to %s (%d x %d)\n", outfile, pixWidth, pixHeight)
    open(outfile, "w") do io
        write(io, result)
    end
end

writeLinear(component, pixWidth, pixHeight, filename, suffix) =
    writeComponent(filename * suffix, samplesToChar(Array(component)[1:pixWidth * pixHeight]), pixWidth, pixHeight)

function writeNStage2DDWT(component, pixWidth, pixHeight, stages, filename, suffix)
    # (LL, HL, LH, HH) band dimensions (x, y) per stage
    LL = Vector{NTuple{2, Int}}(undef, stages)
    HL = similar(LL); LH = similar(LL); HH = similar(LL)
    pw, ph = pixWidth, pixHeight
    for s in 1:stages
        LL[s] = (divandrnd(pw, 2), divandrnd(ph, 2))
        HL[s] = (pw - LL[s][1], LL[s][2])
        LH[s] = (LL[s][1], ph - LL[s][2])
        HH[s] = (HL[s][1], LH[s][2])
        pw, ph = LL[s]
    end
    src = Array(component)
    dst = zeros(Int32, pixWidth * pixHeight)
    cp!(d, s, n) = n > 0 && copyto!(dst, d + 1, src, s + 1, n)
    for i in 0:(LL[stages][2] - 1)
        cp!(i * pixWidth, i * LL[stages][1], LL[stages][1])
    end
    for s in stages:-1:1
        offset = LL[s][1] * LL[s][2]
        for i in 0:(HL[s][2] - 1)
            cp!(i * pixWidth + LL[s][1], offset + i * HL[s][1], HL[s][1])
        end
        offset += HL[s][1] * HL[s][2]
        yOffset = LL[s][2]
        for i in 0:(HL[s][2] - 1)  # sic: HL's height, as in the original
            cp!((yOffset + i) * pixWidth, offset + i * LH[s][1], LH[s][1])
        end
        offset += LH[s][1] * LH[s][2]
        yOffset = HL[s][2]
        for i in 0:(HH[s][2] - 1)
            cp!((yOffset + i) * pixWidth + LH[s][1], offset + i * HH[s][1], HH[s][1])
        end
    end
    writeComponent(filename * suffix, samplesToChar(dst), pixWidth, pixHeight)
end

function processDWT(srcImg, pixWidth, pixHeight, components, dwtLvls, forward, writeVisual, outFilename)
    pixels = pixWidth * pixHeight
    output = get(ENV, "OUTPUT", "") == "yes"  # the original's -DOUTPUT
    # each component's DWT overwrites its input; tmp holds the vertical pass
    out_r = JACC.array(Int32, pixels)
    tmp = JACC.array(Int32, pixels)
    if components == 3
        out_g = JACC.zeros(Int32, pixels)
        out_b = JACC.zeros(Int32, pixels)
        c_g = JACC.zeros(Int32, pixels)
        c_b = JACC.zeros(Int32, pixels)
        c_r = JACC.zeros(Int32, pixels)
        d_src = JACC.array(srcImg[1:3 * pixels])
        JACC.parallel_for(range = pixels, f = copy_src_to_components,
                          args = (c_r, c_g, c_b, d_src, Int32(pixels)), sync = false, shmem_size = 0)
        nStage2dDWT(c_r, out_r, tmp, pixWidth, pixHeight, dwtLvls, forward)
        nStage2dDWT(c_g, out_g, tmp, pixWidth, pixHeight, dwtLvls, forward)
        nStage2dDWT(c_b, out_b, tmp, pixWidth, pixHeight, dwtLvls, forward)
        JACC.synchronize()
        if output
            for (c, sfx) in ((out_r, ".r"), (out_g, ".g"), (out_b, ".b"))
                writeVisual != 0 ? writeNStage2DDWT(c, pixWidth, pixHeight, dwtLvls, outFilename, sfx) :
                                   writeLinear(c, pixWidth, pixHeight, outFilename, sfx)
            end
        end
    elseif components == 1
        c_r = JACC.zeros(Int32, pixels)
        alignedSize = divandrnd(pixels, THREADS) * THREADS
        @assert alignedSize % (THREADS * 3) == 0
        # the original launches alignedSize / 9 work items, so it converts only
        # that many pixels (the rest stay 0); a size that is not a multiple of
        # the work-group size is an invalid nd_range in SYCL
        if (alignedSize ÷ 9) % THREADS != 0 || alignedSize % 9 != 0
            println(stderr, "error: invalid nd_range for bwToComponent (", alignedSize ÷ 9, " work items)")
            exit(1)
        end
        d_src = JACC.array(srcImg[1:pixels])
        JACC.parallel_for(range = alignedSize ÷ 9, f = copy_src_to_component,
                          args = (c_r, d_src, Int32(pixels)), sync = false, shmem_size = 0)
        println("bwToComponent has finished")
        nStage2dDWT(c_r, out_r, tmp, pixWidth, pixHeight, dwtLvls, forward)
        JACC.synchronize()
        if output
            writeVisual != 0 ? writeNStage2DDWT(out_r, pixWidth, pixHeight, dwtLvls, outFilename, ".r") :
                               writeLinear(out_r, pixWidth, pixHeight, outFilename, ".r")
        end
    end
    for a in (out_r, tmp)
        finalize(a)
    end
end

function main(args)
    pixWidth = 0; pixHeight = 0
    compCount = 3; bitDepth = 8; dwtLvls = 3
    forward = 1; dwt97 = 0; writeVisual = 0
    positional = String[]
    longopts = Dict("dimension" => 'd', "components" => 'c', "depth" => 'b', "level" => 'l',
                    "device" => 'D', "forward" => 'f', "reverse" => 'r', "97" => '9', "53" => '5',
                    "write-visual" => 'w', "help" => 'h')
    k = 1
    while k <= length(args)
        a = args[k]
        if startswith(a, "--") && length(a) > 2
            name, val = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], nothing)
            haskey(longopts, name) || (println(stderr, "unrecognized option '", a, "'"); exit(255))
            ch = longopts[name]
        elseif startswith(a, "-") && length(a) > 1
            ch = a[2]
            val = length(a) > 2 ? a[3:end] : nothing
        else
            push!(positional, a); k += 1; continue
        end
        if ch in "dcblD"
            if val === nothing
                k += 1
                k <= length(args) || (println(stderr, "option requires an argument -- '", ch, "'"); exit(255))
                val = args[k]
            end
            if ch == 'd'
                m = match(r"^\s*([+-]?\d*)", val)
                pixWidth = something(tryparse(Int, m[1]), 0)
                pos = findfirst('x', val)
                if pos === nothing || pixWidth == 0 || pos == 1
                    usage(); exit(255)
                end
                pixHeight = something(tryparse(Int, match(r"^\s*([+-]?\d*)", val[pos + 1:end])[1]), 0)
            elseif ch == 'c'
                compCount = parse(Int, val)
            elseif ch == 'b'
                bitDepth = parse(Int, val)
            elseif ch == 'l'
                dwtLvls = parse(Int, val)
            end  # -D: device, ignored
        elseif ch == 'f'
            forward = 1
        elseif ch == 'r'
            forward = 0
        elseif ch == '9'
            dwt97 = 1
        elseif ch == '5'
            dwt97 = 0
        elseif ch == 'w'
            writeVisual = 1
        elseif ch == 'h'
            usage(); exit(0)
        else
            println(stderr, "invalid option -- '", ch, "'"); exit(255)
        end
        k += 1
    end

    if isempty(positional)
        println("Please supply src file name")
        usage(); exit(255)
    end
    if pixWidth <= 0 || pixHeight <= 0
        println("Wrong or missing dimensions")
        usage(); exit(255)
    end
    forward == 0 && (writeVisual = 0)

    srcFilename = positional[1]
    outFilename = length(positional) == 1 ? srcFilename * ".dwt" : positional[2]

    @printf("\nSource file:\t\t%s\n", srcFilename)
    @printf(" Dimensions:\t\t%dx%d\n", pixWidth, pixHeight)
    @printf(" Components count:\t%d\n", compCount)
    @printf(" Bit depth:\t\t%d\n", bitDepth)
    @printf(" DWT levels:\t\t%d\n", dwtLvls)
    @printf(" Forward transform:\t%d\n", forward)
    @printf(" 9/7 transform:\t\t%d\n", dwt97)

    # getImg: raw bytes of the file (a .bmp header included), short reads leave 0
    inputSize = pixWidth * pixHeight * compCount
    path = "../data/dwt2d/" * srcFilename
    if !isfile(path)
        println(stderr, "main.jl: cannot open ", path, ": No such file or directory")
        exit(255)
    end
    srcImg = zeros(UInt8, inputSize)
    open(path) do io
        readbytes!(io, srcImg, inputSize)
    end

    if dwt97 == 1
        println(stderr, "Warnning: dwt97 is not implemented in SYCL")
        exit(0)
    end

    # JIT warm-up on a small image (the timed region is the whole offload)
    redirect_stdout(devnull) do
        processDWT(zeros(UInt8, 48 * 48 * compCount), 48, 48, compCount, min(dwtLvls, 3), forward, 0, "")
    end
    GC.gc()

    offload_start = time()
    processDWT(srcImg, pixWidth, pixHeight, compCount, dwtLvls, forward, writeVisual, outFilename)
    offload_end = time()
    @printf("Device offloading time = %f(s)\n", offload_end - offload_start)
end

main(ARGS)
