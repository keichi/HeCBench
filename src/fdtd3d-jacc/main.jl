# fdtd3d: 3D finite-difference time-domain stencil of radius 4.
# Ported from fdtd3d-cuda. Usage: julia --project=../jacc-common main.jl [--dimx=N] [--dimy=N] [--dimz=N] [--timesteps=N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MEMORY_SIZE = 134217728
const k_localWorkX = 32
const k_dim_min = 96
const k_dim_max = 376
const k_dim_qa = 248
const k_radius_default = 4
const k_timesteps_min = 1
const k_timesteps_max = 10
const k_timesteps_default = 5

# shrLog: the original also appends to SdkConsoleLog.txt; this port only prints.
shrlog(s) = print(s)

# The CUDA kernel runs 32x8 blocks of threads, each marching along z through
# its (x, y) column with the 2 * 4 z-neighbours in registers, and the
# block's xy-plane (plus halo) staged in a shared tile between
# __syncthreads. Here each work item marches its column the same way but
# reads the in-plane neighbours from global memory (cached; no block
# cooperation), and only over KC planes: the original's NX * NY threads are
# too few to hide the global loads. Each run of 256 consecutive work items
# covers one 32x8 tile, as a CUDA block does.
const KC = 16
const BX = k_localWorkX
const BY = 256 ÷ k_localWorkX

@inline function finite_difference(t, output, input, coef, dimx::Int32, dimy::Int32, dimz::Int32, padding::Int32)
    R = Int32(k_radius_default)
    blk, r = divrem((t - 1) % Int32, Int32(BX * BY))
    nbx = (dimx + Int32(BX - 1)) ÷ Int32(BX)
    nby = (dimy + Int32(BY - 1)) ÷ Int32(BY)
    kc, blk = divrem(blk, nbx * nby)
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(r, Int32(BX))
    gtidx = bx * Int32(BX) + tx
    gtidy = by * Int32(BY) + ty
    (gtidx < dimx && gtidy < dimy) || return nothing

    stride_y = dimx + Int32(2) * R
    stride_z = stride_y * (dimy + Int32(2) * R)
    # element (gtidx, gtidy) of the outer plane iz + R, 1-based
    p0 = padding + R * stride_y + R + gtidy * stride_y + gtidx + R * stride_z + Int32(1)
    @inline p(iz) = p0 + iz * stride_z

    @inbounds c_0, c_1, c_2, c_3, c_4 = coef[1], coef[2], coef[3], coef[4], coef[5]
    z0 = kc * Int32(KC)
    zend = min(z0 + Int32(KC), dimz)
    # window for plane z0 - 1 (its farthest "behind" value is never used)
    b_4 = 0.0f0
    @inbounds b_3, b_2, b_1 = input[p(z0 - Int32(4))], input[p(z0 - Int32(3))], input[p(z0 - Int32(2))]
    @inbounds current = input[p(z0 - Int32(1))]
    @inbounds f_1, f_2, f_3, f_4 = input[p(z0)], input[p(z0 + Int32(1))], input[p(z0 + Int32(2))], input[p(z0 + Int32(3))]
    for iz in z0:(zend - Int32(1))
        b_4 = b_3; b_3 = b_2; b_2 = b_1; b_1 = current
        current = f_1; f_1 = f_2; f_2 = f_3; f_3 = f_4
        q = p(iz)
        @inbounds f_4 = input[q + Int32(4) * stride_z]
        value = c_0 * current
        Base.Cartesian.@nexprs 4 i -> begin
            @inbounds s = f_i + b_i + input[q - Int32(i) * stride_y] + input[q + Int32(i) * stride_y] +
                          input[q - Int32(i)] + input[q + Int32(i)]
            value = muladd(c_i, s, value)
        end
        @inbounds output[q] = value
    end
    return nothing
end

function fdtdGPU(output, input, coeff, dimx, dimy, dimz, radius, timesteps)
    outerDimx = dimx + 2 * radius
    outerDimy = dimy + 2 * radius
    outerDimz = dimz + 2 * radius
    volumeSize = outerDimx * outerDimy * outerDimz
    # Ensure that the inner data starts on a 128B boundary
    padding = 128 ÷ sizeof(Float32) - radius
    paddedVolumeSize = volumeSize + padding

    bufferOut = JACC.zeros(Float32, paddedVolumeSize)
    bufferIn = JACC.zeros(Float32, paddedVolumeSize)
    bufferCoef = JACC.array(coeff)

    blockSize = (k_localWorkX, 256 ÷ k_localWorkX)
    gridSize = (ceil(Int, Float32(dimx) / blockSize[1]), ceil(Int, Float32(dimy) / blockSize[2]))
    shrlog(@sprintf(" set block size to %dx%d\n", blockSize[1], blockSize[2]))
    shrlog(@sprintf(" set grid size to %dx%d\n", gridSize[1], gridSize[2]))
    n = gridSize[1] * gridSize[2] * 256 * cld(dimz, KC)
    args(o, i) = (o, i, bufferCoef, Int32(dimx), Int32(dimy), Int32(dimz), Int32(padding))

    load!() = (copyto!(bufferIn, padding + 1, input, 1, volumeSize);
               copyto!(bufferOut, padding + 1, input, 1, volumeSize))  # the output halo
    load!()
    JACC.parallel_for(range = n, f = finite_difference, args = args(bufferOut, bufferIn), shmem_size = 0)  # warm-up
    load!()

    shrlog(" GPU FDTD loop\n")
    # swap local copies: reassigning captured variables would box them
    # (dynamic dispatch on every launch)
    c, w, h, d, pd = bufferCoef, Int32(dimx), Int32(dimy), Int32(dimz), Int32(padding)
    time = elapsed_ns() do
        bin, bout = bufferIn, bufferOut
        for _ in 1:timesteps
            JACC.parallel_for(range = n, f = finite_difference, args = (bout, bin, c, w, h, d, pd),
                              sync = false, threads = 256, shmem_size = 0)
            bin, bout = bout, bin
        end
    end
    @printf("Average kernel execution time %f (s)\n", (time * 1.0f-9) / timesteps)

    # result is in bufferIn after the final toggle
    copyto!(output, 1, iseven(timesteps) ? bufferIn : bufferOut, padding + 1, volumeSize)
    return true
end

function generateRandomData(data, dimx, dimy, dimz, lowerBound, upperBound)
    g = CRand(0)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for k in 1:(dimx * dimy * dimz)
        data[k] = lowerBound + (Float32(crand(g)) / rmax) * (upperBound - lowerBound)
    end
end

function fdtdReference(output, input, coeff, dimx, dimy, dimz, radius, timesteps)
    outerDimx = dimx + 2 * radius
    outerDimy = dimy + 2 * radius
    outerDimz = dimz + 2 * radius
    stride_y = outerDimx
    stride_z = stride_y * outerDimy
    shrlog(" calloc intermediate\n")
    intermediate = zeros(Float32, length(output))
    bufsrc = input
    bufdst, bufdstnext = timesteps % 2 == 0 ? (intermediate, output) : (output, intermediate)
    shrlog(" Host FDTD loop\n")
    for it in 0:(timesteps - 1)
        shrlog(@sprintf("\tt = %d\n", it))
        src, dst = bufsrc, bufdst
        # planes are independent within a timestep
        Threads.@threads for iz in -radius:(dimz + radius - 1)
            for iy in -radius:(dimy + radius - 1), ix in -radius:(dimx + radius - 1)
                k = (iz + radius) * stride_z + (iy + radius) * stride_y + (ix + radius) + 1
                if ix >= 0 && ix < dimx && iy >= 0 && iy < dimy && iz >= 0 && iz < dimz
                    value = src[k] * coeff[1]
                    for ir in 1:radius
                        value += coeff[ir + 1] * (src[k + ir] + src[k - ir])                              # horizontal
                        value += coeff[ir + 1] * (src[k + ir * stride_y] + src[k - ir * stride_y])        # vertical
                        value += coeff[ir + 1] * (src[k + ir * stride_z] + src[k - ir * stride_z])        # in front & behind
                    end
                    dst[k] = value
                else
                    dst[k] = src[k]
                end
            end
        end
        tmp = bufdst
        bufdst = bufdstnext
        bufdstnext = tmp
        bufsrc = tmp
    end
    shrlog("\n")
    return true
end

function compareData(output, reference, dimx, dimy, dimz, radius, tolerance)
    k = 0
    for iz in -radius:(dimz + radius - 1), iy in -radius:(dimy + radius - 1), ix in -radius:(dimx + radius - 1)
        k += 1
        if ix >= 0 && ix < dimx && iy >= 0 && iy < dimy && iz >= 0 && iz < dimz
            difference = abs(reference[k] - output[k])
            error = reference[k] != 0 ? difference / reference[k] : difference
            if error > tolerance
                shrlog(@sprintf("Data error at point (%d,%d,%d)\t%f instead of %f\n", ix, iy, iz, output[k], reference[k]))
                return false
            end
        end
    end
    return true
end

function showHelp()
    println()
    println(PROGRAM_FILE)
    println()
    println("Syntax:")
    for (a, d) in (("--dimx=<N>", "Specify number of elements in x direction (excluding halo)"),
                   ("--dimy=<N>", "Specify number of elements in y direction (excluding halo)"),
                   ("--dimz=<N>", "Specify number of elements in z direction (excluding halo)"),
                   ("--radius=<N>", "Specify radius of stencil"),
                   ("--timesteps=<N>", "Specify number of timesteps"),
                   ("--noprompt", "Skip prompt before exit"))
        println("    ", rpad(a, 20), d)
    end
    println()
end

# shrGetCmdLineArgumentstr / shrCheckCmdLineFlag: -name or --name[=value]
function cmdarg(args, name)
    for a in args
        s = lstrip(a, '-')
        length(s) < length(a) || continue
        k, v = occursin('=', s) ? split(s, '=', limit = 2) : (s, nothing)
        k == name && return v === nothing ? "" : v
    end
    return nothing
end

function runTest(args)
    ok = true
    lowerBound, upperBound = 0.0f0, 1.0f0

    memsize = MEMORY_SIZE ÷ 2
    defaultDim = floor(Int, (memsize / (2.0 * sizeof(Float32)))^(1.0 / 3.0))
    roundTarget = 128 ÷ sizeof(Float32)
    defaultDim = defaultDim ÷ roundTarget * roundTarget
    defaultDim -= k_radius_default * 2
    if defaultDim < k_dim_min
        shrlog(@sprintf("\tinsufficient device memory (maximum volume on device is %d, must be between %d and %d).\n",
                        defaultDim, k_dim_min, k_dim_max))
        ok = false
    elseif defaultDim > k_dim_max
        defaultDim = k_dim_max
    end
    if ok && cmdarg(args, "qatest") !== nothing
        defaultDim = min(defaultDim, k_dim_qa)
    end

    dims = Dict{String, Int}()
    if ok
        for (name, code) in (("dimx", -1001), ("dimy", -1002), ("dimz", -1003))
            v = cmdarg(args, name)
            d = v === nothing ? defaultDim : something(tryparse(Int, v), 0)  # atoi
            if v !== nothing && (d < k_dim_min || d > k_dim_max)
                shrlog(@sprintf("\t%s out of range (%d requested, must be between %d and %d), see header files for details.\n",
                                name, d, k_dim_min, k_dim_max))
                ok = false
            end
            dims[name] = d
        end
    end
    radius = k_radius_default
    timesteps = k_timesteps_default
    if ok
        v = cmdarg(args, "timesteps")
        if v !== nothing
            timesteps = something(tryparse(Int, v), 0)
            # the original checks radius, not timesteps, against the maximum
            if timesteps < k_timesteps_min || radius >= k_timesteps_max
                shrlog(@sprintf("\ttimesteps out of range (%d requested, must be between %d and %d), see header files for details.\n",
                                timesteps, k_timesteps_min, k_timesteps_max))
                ok = false
            end
        end
    end
    ok || return false
    dimx, dimy, dimz = dims["dimx"], dims["dimy"], dims["dimz"]

    volumeSize = (dimx + 2 * radius) * (dimy + 2 * radius) * (dimz + 2 * radius)
    shrlog(" calloc host_output\n")
    host_output = zeros(Float32, volumeSize)
    shrlog(" malloc input\n")
    input = Vector{Float32}(undef, volumeSize)
    shrlog(" malloc coeff\n")
    coeff = fill(0.1f0, radius + 1)

    shrlog(" generateRandomData\n\n")
    generateRandomData(input, dimx + 2 * radius, dimy + 2 * radius, dimz + 2 * radius, lowerBound, upperBound)

    shrlog(@sprintf("FDTD on %d x %d x %d volume with symmetric filter radius %d for %d timesteps...\n\n",
                    dimx, dimy, dimz, radius, timesteps))

    shrlog("fdtdReference...\n")
    ok = fdtdReference(host_output, input, coeff, dimx, dimy, dimz, radius, timesteps)
    shrlog("fdtdReference complete\n")

    shrlog(" calloc device_output\n")
    device_output = zeros(Float32, volumeSize)

    shrlog("fdtdGPU...\n")
    ok = fdtdGPU(device_output, input, coeff, dimx, dimy, dimz, radius, timesteps)
    shrlog("fdtdGPU complete\n")

    if ok
        tolerance = 0.0001f0
        shrlog(@sprintf("\nCompareData (tolerance %f)...\n", tolerance))
        ok = compareData(device_output, host_output, dimx, dimy, dimz, radius, tolerance)
    end
    return ok
end

function main(args)
    if cmdarg(args, "help") !== nothing
        shrlog("Displaying help on console\n")
        showHelp()
        return
    end
    bTestResult = runTest(args)
    println(bTestResult ? "PASS" : "FAIL")
end

main(ARGS)
