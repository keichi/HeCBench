# dpid: detail-preserving image downscaling (guidance pass + L2-reweighted
# downsampling) of a random 8192x8192 RGB image.
# Ported from dpid-cuda. Usage: julia --project=../jacc-common main.jl <oWidth> <oHeight> <lambda> <repeat>
#
# CUDA gives each output patch one warp: lanes accumulate strided pixels, then
# a __shfl_down tree (16..1) sums them. Here blocks of 128 work items (4 patches)
# keep that order with a shared-memory tree of the same strides.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THREADS = Int32(128)
const WSIZE = Int32(32)
const TSIZE = THREADS ÷ WSIZE

powf_host(x::Float32, y::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), x, y)
powf_dev(x::Float32, y::Float32) = x^y   # libdevice powf on CUDA

# float -> unsigned char (values are in 0..255)
@inline u8(x::Float32) = unsafe_trunc(Int32, x) % UInt8

# patch bounds (struct Local)
@inline function local_bounds(px::Int32, py::Int32, pW::Float32, pH::Float32, iW::Int32, eyMax::Float32)
    sx = max(Float32(px) * pW, 0.0f0)
    ex = min(Float32(px + Int32(1)) * pW, Float32(iW))
    sy = max(Float32(py) * pH, 0.0f0)
    ey = min(Float32(py + Int32(1)) * pH, eyMax)
    sxr = unsafe_trunc(Int32, floor(sx))
    syr = unsafe_trunc(Int32, floor(sy))
    exr = unsafe_trunc(Int32, ceil(ex))
    eyr = unsafe_trunc(Int32, ceil(ey))
    xCount = exr - sxr
    yCount = eyr - syr
    return sx, ex, sy, ey, sxr, syr, xCount, xCount * yCount
end

@inline function contribution(sx, ex, sy, ey, f::Float32, x::Int32, y::Int32)
    fx = Float32(x)
    fy = Float32(y)
    if fx < sx
        f *= 1.0f0 - (sx - fx)
    end
    if (fx + 1.0f0) > ex
        f *= 1.0f0 - ((fx + 1.0f0) - ex)
    end
    if fy < sy
        f *= 1.0f0 - (sy - fy)
    end
    if (fy + 1.0f0) > ey
        f *= 1.0f0 - ((fy + 1.0f0) - ey)
    end
    return f
end

@inline function lambdaf(powf, lam::Float32, dist::Float32)
    lam == 0.0f0 && return 1.0f0
    lam == 1.0f0 && return dist
    return powf(dist, lam)
end

@inline function distance(ax, ay, az, cx::Float32, cy::Float32, cz::Float32)
    x = ax - cx
    y = ay - cy
    z = az - cz
    return sqrt(x * x + y * y + z * z) / 441.6729559f0
end

@inline function addp(a::NTuple{4,Float32}, patches, b::Int32, w::Float32)
    @inbounds (a[1] + Float32(patches[b+1]) * w, a[2] + Float32(patches[b+2]) * w,
               a[3] + Float32(patches[b+3]) * w, a[4] + w)
end

# calcAverage over the 3x3 neighbourhood of guidance patches
Base.@propagate_inbounds function calc_average(patches, px::Int32, py::Int32, oW::Int32, oH::Int32)
    a = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
    idx(qx, qy) = Int32(3) * (qx + qy * oW)
    corner, edge, center = 1.0f0, 2.0f0, 4.0f0
    o = Int32(1)
    if py > 0
        px > 0 && (a = addp(a, patches, idx(px - o, py - o), corner))
        a = addp(a, patches, idx(px, py - o), edge)
        px + o < oW && (a = addp(a, patches, idx(px + o, py - o), corner))
    end
    px > 0 && (a = addp(a, patches, idx(px - o, py), edge))
    a = addp(a, patches, idx(px, py), center)
    px + o < oW && (a = addp(a, patches, idx(px + o, py), edge))
    if py + o < oH
        px > 0 && (a = addp(a, patches, idx(px - o, py + o), corner))
        a = addp(a, patches, idx(px, py + o), edge)
        px + o < oW && (a = addp(a, patches, idx(px + o, py + o), corner))
    end
    return (a[1] / a[4], a[2] / a[4], a[3] / a[4])
end

# ---- device ----

@inline function block_ids(i, nbx::Int32)
    b, tx = divrem((i - 1) % Int32, THREADS)
    py, bx = divrem(b, nbx)
    return tx, bx * TSIZE + tx ÷ WSIZE, py
end

# warp tree of __shfl_down 16..1 over the 4 float4 components; lane 0 ends with the sum
@inline function warp_reduce!(sh, tx::Int32, c::NTuple{4,Float32})
    lane = tx % WSIZE
    @inbounds for k in 1:4
        sh[Int32(4) * tx + k] = c[k]
    end
    d = Int32(16)
    while d > Int32(0)
        JACC.sync_workgroup()
        if lane < d
            @inbounds for k in 1:4
                sh[Int32(4) * tx + k] = sh[Int32(4) * tx + k] + sh[Int32(4) * (tx + d) + k]
            end
        end
        d >>= 1
    end
    JACC.sync_workgroup()
    @inbounds return (sh[Int32(4) * tx + 1], sh[Int32(4) * tx + 2], sh[Int32(4) * tx + 3], sh[Int32(4) * tx + 4])
end

function guidance_kernel(i, input, patches, oW::Int32, oH::Int32, iW::Int32, pW::Float32, pH::Float32,
                         eyMax::Float32, nbx::Int32)
    sh = shared_inline(SharedZeros{Float32,4 * 128}())
    tx, px, py = block_ids(i, nbx)
    active = px < oW && py < oH
    cx = cy = cz = cw = 0.0f0
    if active
        sx, ex, sy, ey, sxr, syr, xCount, pixelCount = local_bounds(px, py, pW, pH, iW, eyMax)
        k = (tx % WSIZE) % UInt32   # unsigned as in CUDA (signed division is slower)
        xc = xCount % UInt32
        while k < pixelCount % UInt32
            x = sxr + (k % xc) % Int32
            y = syr + (k ÷ xc) % Int32
            f = contribution(sx, ex, sy, ey, 1.0f0, x, y)
            b = Int32(3) * (x + y * iW)
            @inbounds begin
                cx += Float32(input[b+1]) * f
                cy += Float32(input[b+2]) * f
                cz += Float32(input[b+3]) * f
            end
            cw += f
            k += UInt32(32)
        end
    end
    r = warp_reduce!(sh, tx, (cx, cy, cz, cw))
    if active && tx % WSIZE == 0
        b = Int32(3) * (px + py * oW)
        @inbounds begin
            patches[b+1] = u8(r[1] / r[4])
            patches[b+2] = u8(r[2] / r[4])
            patches[b+3] = u8(r[3] / r[4])
        end
    end
    return nothing
end

function downsampling_kernel(i, input, patches, output, oW::Int32, oH::Int32, iW::Int32, pW::Float32,
                             pH::Float32, eyMax::Float32, lam::Float32, nbx::Int32)
    sh = shared_inline(SharedZeros{Float32,4 * 128}())
    tx, px, py = block_ids(i, nbx)
    active = px < oW && py < oH
    cx = cy = cz = cw = 0.0f0
    avg = (0.0f0, 0.0f0, 0.0f0)
    if active
        sx, ex, sy, ey, sxr, syr, xCount, pixelCount = local_bounds(px, py, pW, pH, iW, eyMax)
        avg = @inbounds calc_average(patches, px, py, oW, oH)
        k = (tx % WSIZE) % UInt32   # unsigned as in CUDA (signed division is slower)
        xc = xCount % UInt32
        while k < pixelCount % UInt32
            x = sxr + (k % xc) % Int32
            y = syr + (k ÷ xc) % Int32
            b = Int32(3) * (x + y * iW)
            p1, p2, p3 = @inbounds (Float32(input[b+1]), Float32(input[b+2]), Float32(input[b+3]))
            f = distance(avg[1], avg[2], avg[3], p1, p2, p3)
            f = lambdaf(powf_dev, lam, f)
            f = contribution(sx, ex, sy, ey, f, x, y)
            cx += p1 * f
            cy += p2 * f
            cz += p3 * f
            cw += f
            k += UInt32(32)
        end
    end
    r = warp_reduce!(sh, tx, (cx, cy, cz, cw))
    if active && tx % WSIZE == 0
        b = Int32(3) * (px + py * oW)
        o = r[4] == 0.0f0 ? avg : (r[1] / r[4], r[2] / r[4], r[3] / r[4])
        @inbounds begin
            output[b+1] = u8(o[1])
            output[b+2] = u8(o[2])
            output[b+3] = u8(o[3])
        end
    end
    return nothing
end

# ---- CPU reference (reference.h) ----

function ref_guidance!(patches, input, oW::Int32, oH::Int32, iW::Int32, pW::Float32, pH::Float32)
    eyMax = Float32(oH) * pH
    Threads.@threads for py in Int32(0):oH-Int32(1)
        for px in Int32(0):oW-Int32(1)
            sx, ex, sy, ey, sxr, syr, xCount, pixelCount = local_bounds(px, py, pW, pH, iW, eyMax)
            cx = cy = cz = cw = 0.0f0
            for k in Int32(0):pixelCount-Int32(1)
                x = sxr + k % xCount
                y = syr + k ÷ xCount
                b = Int32(3) * (x + y * iW)
                f = contribution(sx, ex, sy, ey, 1.0f0, x, y)
                cx += Float32(input[b+1]) * f
                cy += Float32(input[b+2]) * f
                cz += Float32(input[b+3]) * f
                cw += f
            end
            b = Int32(3) * (px + py * oW)
            patches[b+1] = u8(cx / cw)
            patches[b+2] = u8(cy / cw)
            patches[b+3] = u8(cz / cw)
        end
    end
end

function ref_downsampling!(output, input, patches, oW::Int32, oH::Int32, iW::Int32, pW::Float32,
                           pH::Float32, lam::Float32)
    eyMax = Float32(oH) * pH
    Threads.@threads for py in Int32(0):oH-Int32(1)
        for px in Int32(0):oW-Int32(1)
            sx, ex, sy, ey, sxr, syr, xCount, pixelCount = local_bounds(px, py, pW, pH, iW, eyMax)
            avg = calc_average(patches, px, py, oW, oH)
            cx = cy = cz = cw = 0.0f0
            for k in Int32(0):pixelCount-Int32(1)
                x = sxr + k % xCount
                y = syr + k ÷ xCount
                b = Int32(3) * (x + y * iW)
                p1, p2, p3 = Float32(input[b+1]), Float32(input[b+2]), Float32(input[b+3])
                f = distance(avg[1], avg[2], avg[3], p1, p2, p3)
                f = lambdaf(powf_host, lam, f)
                f = contribution(sx, ex, sy, ey, f, x, y)
                cx += p1 * f
                cy += p2 * f
                cz += p3 * f
                cw += f
            end
            b = Int32(3) * (px + py * oW)
            o = cw == 0.0f0 ? avg : (cx / cw, cy / cw, cz / cw)
            output[b+1] = u8(o[1])
            output[b+2] = u8(o[2])
            output[b+3] = u8(o[3])
        end
    end
end

function gen_input(n)
    m = UInt64(9223372036854775808)
    a = UInt64(2806196910506780709)
    seed = UInt64(123)
    h = Vector{UInt8}(undef, 3 * n)
    @inbounds for i in 1:3*n
        seed = (a * seed + UInt64(1)) % m
        h[i] = unsafe_trunc(Int32, 256 * (Float64(seed) / Float64(m))) % UInt8
    end
    return h
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <output image width> <output image height> ", PROGRAM_FILE)
        @printf("<lambda> <repeat>\n")
        exit(1)
    end
    oW = UInt32(parse(Int, args[1]) % UInt32)
    oH = UInt32(parse(Int, args[2]) % UInt32)
    lam = Float32(parse(Float64, args[3]))
    repeat = parse(Int, args[4]) % UInt32
    if oW == 0 && oH == 0
        @printf("only one dimension (width or height) can be 0!\n")
        exit(1)
    end
    iW = UInt32(8192)
    iH = UInt32(8192)
    if oW == 0
        oW = round(UInt32, (oH / Float64(iH)) * iW, RoundNearestTiesAway)
    end
    if oH == 0
        oH = round(UInt32, (oW / Float64(iW)) * iH, RoundNearestTiesAway)
    end
    pW = Float32(iW) / Float32(oW)
    pH = Float32(iH) / Float32(oH)

    hInput = gen_input(Int(iW) * Int(iH))

    oW32, oH32, iW32 = Int32(oW), Int32(oH), Int32(iW)
    nOut = 3 * Int(oW) * Int(oH)
    dInput = JACC.array(hInput)
    dOutput = JACC.array(UInt8, nOut)
    dGuidance = JACC.array(UInt8, nOut)
    nbx = Int32(ceil(oW / Float32(TSIZE)))
    range = Int(nbx) * Int(THREADS) * Int(oH)
    eyMax = Float32(iH)
    launch() = begin
        JACC.parallel_for(range = range, f = guidance_kernel, threads = Int(THREADS), shmem_size = 4 * 4 * 128,
                          args = (dInput, dGuidance, oW32, oH32, iW32, pW, pH, eyMax, nbx), sync = false)
        JACC.parallel_for(range = range, f = downsampling_kernel, threads = Int(THREADS), shmem_size = 4 * 4 * 128,
                          args = (dInput, dGuidance, dOutput, oW32, oH32, iW32, pW, pH, eyMax, lam, nbx),
                          sync = false)
    end
    launch()   # JIT warm-up (idempotent)
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time %f (s)\n", (Float32(Int(t)) * 1.0f-9) / Float32(repeat))
    hOutput = Array(dOutput)

    hRef = Vector{UInt8}(undef, nOut)
    patches = Vector{UInt8}(undef, nOut)
    ref_guidance!(patches, hInput, oW32, oH32, iW32, pW, pH)
    ref_downsampling!(hRef, hInput, patches, oW32, oH32, iW32, pW, pH, lam)
    mismatches = UInt32(0)
    maxDiff = 0
    for i in 0:Int(oW)*Int(oH)-1
        dx = abs(Int(hOutput[3i+1]) - Int(hRef[3i+1]))
        dy = abs(Int(hOutput[3i+2]) - Int(hRef[3i+2]))
        dz = abs(Int(hOutput[3i+3]) - Int(hRef[3i+3]))
        if dx > 0 || dy > 0 || dz > 0
            mismatches += UInt32(1)
        end
        maxDiff = max(maxDiff, dx, dy, dz)
    end
    total = oW * oH
    if mismatches == 0
        @printf("Verification PASS: GPU matches CPU reference exactly.\n")
    else
        @printf("Verification: %u / %u pixels differ (%.2f%%), max channel diff = %d\n",
                mismatches, total, 100.0 * mismatches / total, maxDiff)
        if maxDiff <= 1
            @printf("  -> within rounding tolerance (maxDiff<=1, likely OK)\n")
        else
            @printf("  -> WARNING: differences exceed rounding tolerance\n")
        end
    end
end

main(ARGS)
