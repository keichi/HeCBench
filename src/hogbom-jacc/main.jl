# hogbom: Hogbom CLEAN deconvolution (find peak, subtract scaled PSF).
# Ported from hogbom-omp/-cuda. Usage: main.jl <dirty image> <PSF file> <repeat>
# The check against the serial golden version runs with VERIFY=yes (Makefile VERIFY = no).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const gain = 0.1f0
const threshold = 0.00001f0
const findPeakNBlocks = 128
const findPeakWidth = 256

# k_findPeak part 1: one work item per CUDA thread, grid-stride scan.
@inline function find_peak_partial(t, image, size, pval, ppos)
    val = 0.0f0
    pos = 0
    idx = t - 1
    while idx < size
        @inbounds v = image[idx + 1]
        if abs(v) > abs(val)
            val = v
            pos = idx
        end
        idx += findPeakWidth * findPeakNBlocks
    end
    @inbounds pval[t] = val
    @inbounds ppos[t] = pos
    return nothing
end

# k_findPeak part 2: thread 0 of each block folds its 256 partials in order.
@inline function find_peak_fold(b, pval, ppos, bval, bpos)
    val = 0.0f0
    pos = 0
    base = (b - 1) * findPeakWidth
    for i in 1:findPeakWidth
        @inbounds v = pval[base + i]
        if abs(v) > abs(val)
            val = v
            @inbounds pos = ppos[base + i]
        end
    end
    @inbounds bval[b] = val
    @inbounds bpos[b] = pos
    return nothing
end

function find_peak(d_image, size, s)
    JACC.parallel_for(range = findPeakNBlocks * findPeakWidth, f = find_peak_partial,
                      args = (d_image, size, s.pval, s.ppos), sync = false, shmem_size = 0,
                      threads = findPeakWidth)
    JACC.parallel_for(range = findPeakNBlocks, f = find_peak_fold,
                      args = (s.pval, s.ppos, s.bval, s.bpos), sync = false, shmem_size = 0)
    copyto!(s.hval, s.bval)
    copyto!(s.hpos, s.bpos)
    val = 0.0f0
    pos = 0
    for i in 1:findPeakNBlocks
        if abs(s.hval[i]) > abs(val)
            val = s.hval[i]
            pos = s.hpos[i]
        end
    end
    return val, pos
end

@inline function subtract_psf_kernel(i, d_psf, psfWidth, d_residual, residualWidth,
                                     startx, starty, nx, diffx, diffy, absPeakVal, gain)
    yo, xo = divrem((i - 1) % Int32, nx)
    x = startx + xo
    y = starty + yo
    @inbounds d_residual[y * residualWidth + x + 1] -= gain * absPeakVal *
        d_psf[(y - diffy) * psfWidth + (x - diffx) + 1]
    return nothing
end

# Both start* and stop* are inclusive. diffy = ry - px is the original's (as in -cuda/-omp).
function psf_window(peakPos, psfPeakPos, psfWidth, residualWidth)
    ry, rx = divrem(Int32(peakPos), Int32(residualWidth))
    py, px = divrem(Int32(psfPeakPos), Int32(psfWidth))
    diffx = rx - px
    diffy = ry - px
    startx = max(Int32(0), rx - px)
    starty = max(Int32(0), ry - py)
    stopx = min(Int32(residualWidth) - Int32(1), rx + (Int32(psfWidth) - px - Int32(1)))
    stopy = min(Int32(residualWidth) - Int32(1), ry + (Int32(psfWidth) - py - Int32(1)))
    return startx, starty, stopx, stopy, diffx, diffy
end

function subtract_psf!(d_psf, psfWidth, d_residual, residualWidth, peakPos, psfPeakPos, absPeakVal, gain)
    startx, starty, stopx, stopy, diffx, diffy = psf_window(peakPos, psfPeakPos, psfWidth, residualWidth)
    nx = stopx - startx + Int32(1)
    ny = stopy - starty + Int32(1)
    nx > 0 && ny > 0 || return
    JACC.parallel_for(range = Int(nx) * Int(ny), f = subtract_psf_kernel,
                      args = (d_psf, Int32(psfWidth), d_residual, Int32(residualWidth),
                              startx, starty, nx, diffx, diffy, absPeakVal, gain),
                      sync = false, shmem_size = 0)
end

function golden_find_peak(image)
    maxVal = 0.0f0
    maxPos = 0
    for i in eachindex(image)
        if abs(image[i]) > abs(maxVal)
            maxVal = image[i]
            maxPos = i - 1
        end
    end
    return maxVal, maxPos
end

function golden_deconvolve(dirty, dirtyWidth, psf, psfWidth, model, niters)
    residual = copy(dirty)
    psfPeakVal, psfPeakPos = golden_find_peak(psf)
    @printf("Found peak of PSF: Maximum = %g at location %d,%d\n", psfPeakVal,
            psfPeakPos % psfWidth, psfPeakPos ÷ psfWidth)
    for _ in 1:niters
        absPeakVal, absPeakPos = golden_find_peak(residual)
        if abs(absPeakVal) < threshold
            println("Reached stopping threshold")
            break
        end
        model[absPeakPos + 1] += absPeakVal * gain
        startx, starty, stopx, stopy, diffx, diffy = psf_window(absPeakPos, psfPeakPos, psfWidth, dirtyWidth)
        for y in starty:stopy, x in startx:stopx
            residual[y * dirtyWidth + x + 1] -= gain * absPeakVal *
                psf[(y - diffy) * psfWidth + (x - diffx) + 1]
        end
    end
    return residual
end

function clean!(d_psf, psfWidth, d_residual, dirtyWidth, psfPeakPos, model, s, niters)
    for _ in 1:niters
        peakVal, peakPos = find_peak(d_residual, length(d_residual), s)
        @assert peakPos <= length(d_residual)
        if abs(peakVal) < threshold
            println("Reached stopping threshold")
        end
        subtract_psf!(d_psf, psfWidth, d_residual, dirtyWidth, peakPos, psfPeakPos, peakVal, gain)
        model[peakPos + 1] += peakVal * gain
    end
end

function device_deconvolve(dirty, dirtyWidth, psf, psfWidth, model, niters)
    d_psf = JACC.array(psf)
    d_residual = JACC.array(dirty)
    n = findPeakNBlocks * findPeakWidth
    s = (pval = JACC.array(Float32, n), ppos = JACC.array(Int, n),
         bval = JACC.array(Float32, findPeakNBlocks), bpos = JACC.array(Int, findPeakNBlocks),
         hval = Vector{Float32}(undef, findPeakNBlocks), hpos = Vector{Int}(undef, findPeakNBlocks))

    psfPeakVal, psfPeakPos = find_peak(d_psf, length(psf), s)
    @printf("Found peak of PSF: Maximum = %g at location %d,%d\n", psfPeakVal,
            psfPeakPos % psfWidth, psfPeakPos ÷ psfWidth)
    @assert psfPeakPos <= length(psf)

    # JIT warm-up of subtract_psf on a scratch copy (the loop updates in place)
    scratch = JACC.array(dirty)
    subtract_psf!(d_psf, psfWidth, scratch, dirtyWidth, 0, psfPeakPos, 0.0f0, gain)
    JACC.synchronize()
    finalize(scratch)

    clean!(d_psf, psfWidth, d_residual, dirtyWidth, psfPeakPos, model, s, 0)  # compile the loop
    loop = () -> clean!(d_psf, psfWidth, d_residual, dirtyWidth, psfPeakPos, model, s, niters)
    time = elapsed_ns(loop) * 1e-9
    @printf("    Time %g (s) \n", time)
    @printf("    Time per cycle %g (ms)\n", time / niters * 1000)
    @printf("    Cleaning rate  %g (iterations per second)\n", niters / time)
    println("Done")
    return Array(d_residual)
end

function read_image(filename)
    if !isfile(filename)
        println(stderr, "Error: Could not stat ", filename)
        exit(1)
    end
    return reinterpret(Float32, read(filename))[1:filesize(filename) ÷ 4]
end

function check_square(v)
    d = isqrt(length(v))
    if d * d != length(v)
        println(stderr, "Error: Image is not square")
        exit(1)
    end
    return d
end

function compare(expected, actual)
    for i in eachindex(expected)
        if abs(Float64(expected[i]) - Float64(actual[i])) > 1e-3
            @printf("Fail (Expected %g got %g at index %d)\n", expected[i], actual[i], i - 1)
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 3
        println("Usage: ", PROGRAM_FILE, " <dirty image> <PSF file> <repeat>")
        exit(1)
    end
    niters = parse(Int, args[3])
    verify = get(ENV, "VERIFY", "no") == "yes"
    println("Reading dirty image and psf image")
    dirty = read_image(args[1])
    dim = check_square(dirty)
    psf = read_image(args[2])
    psfDim = check_square(psf)
    println("Iterations = ", niters)
    println("Image dimensions = ", dim, "x", dim)

    if verify
        goldenModel = zeros(Float32, length(dirty))
        println("+++++ Serial processing on a CPU +++++")
        t0 = time_ns()
        goldenResidual = golden_deconvolve(dirty, dim, psf, psfDim, goldenModel, niters)
        t = (time_ns() - t0) * 1e-9
        @printf("    Time %g (s) \n", t)
        @printf("    Time per cycle %g (ms)\n", t / niters * 1000)
        @printf("    Cleaning rate  %g (iterations per second)\n", niters / t)
        println("Done")
    end

    deviceModel = zeros(Float32, length(dirty))
    println("+++++ Offload processing on a device +++++")
    deviceResidual = device_deconvolve(dirty, dim, psf, psfDim, deviceModel, niters)

    if verify
        print("Verifying model...")
        println(compare(goldenModel, deviceModel) ? "PASS" : "FAIL")
        print("Verifying residual...")
        println(compare(goldenResidual, deviceResidual) ? "PASS" : "FAIL")
    end
end

main(ARGS)
