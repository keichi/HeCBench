# dxtc2: DXT1 texture compression (best-fit-line sort, then exhaustive
# evaluation of 992 four-color and 160 three-color index permutations per 4x4 block).
# Ported from dxtc2-omp, with the arithmetic, block count and output of dxtc2-cuda.
# Usage: julia --project=../jacc-common main.jl <path to image> <path to reference image> <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs, @ntuple
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ERROR_THRESHOLD = 0.02f0
const NUM_THREADS = Int32(64)  # threads per block in the original

const alphaTable4 = (9.0f0, 0.0f0, 6.0f0, 3.0f0)
const alphaTable3 = (4.0f0, 0.0f0, 2.0f0, 2.0f0)
const prods4 = (Int32(0x090000), Int32(0x000900), Int32(0x040102), Int32(0x010402))
const prods3 = (Int32(0x040000), Int32(0x000400), Int32(0x040101), Int32(0x010401))

const F3 = NTuple{3, Float32}
@inline f3add(a::F3, b::F3) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline f3sub(a::F3, b::F3) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])
@inline f3mul(a::F3, b::F3) = (a[1] * b[1], a[2] * b[2], a[3] * b[3])
@inline f3mul(a::F3, s::Float32) = (a[1] * s, a[2] * s, a[3] * s)
@inline f3mul(s::Float32, a::F3) = (s * a[1], s * a[2], s * a[3])

@inline fmaxf(a::Float32, b::Float32) = ifelse(a > b || isnan(b), a, b)  # C fmaxf (ignores NaN)
@inline saturatef(x::Float32) = ifelse(x > 1.0f0, 1.0f0, ifelse(x > 0.0f0, x, 0.0f0))  # NaN -> 0

# Power method for the first eigenvector of the 3x3 covariance (6 entries).
@inline function firstEigenVector(m)
    v = (1.0f0, 1.0f0, 1.0f0)
    for _ in 1:8
        x = v[1] * m[1] + v[2] * m[2] + v[3] * m[3]
        y = v[1] * m[2] + v[2] * m[4] + v[3] * m[5]
        z = v[1] * m[3] + v[2] * m[5] + v[3] * m[6]
        mx = fmaxf(fmaxf(x, y), z)
        iv = 1.0f0 / mx
        v = (x * iv, y * iv, z * iv)
    end
    return v
end

# Round color to RGB565 and expand; returns (expanded color, 565 word).
@inline function roundAndExpand(v::F3)
    x = round(saturatef(v[1]) * 31.0f0)
    y = round(saturatef(v[2]) * 63.0f0)
    z = round(saturatef(v[3]) * 31.0f0)
    w = (unsafe_trunc(UInt16, x) << 11) | (unsafe_trunc(UInt16, y) << 5) | unsafe_trunc(UInt16, z)
    return (x * 0.03227752766457f0, y * 0.01583151765563f0, z * 0.03227752766457f0), w
end

# evalPermutation4 (weight 9) and evalPermutation3 (weight 4) of the original.
@inline function evalPermutation(colors, permutation::UInt32, color_sum::F3, table, prods,
                                 weight::Float32, scale::Float32)
    alphax_sum = (0.0f0, 0.0f0, 0.0f0)
    akku = Int32(0)
    @nexprs 16 i -> begin
        bits = (permutation >> (2 * (i - 1))) & 0x3
        alphax_sum = f3add(alphax_sum, f3mul(@inbounds(table[bits + 1]), colors[i]))
        akku += @inbounds prods[bits + 1]
    end
    alpha2_sum = Float32(akku >> 16)
    beta2_sum = Float32((akku >> 8) & 0xff)
    alphabeta_sum = Float32(akku & 0xff)
    betax_sum = f3sub(f3mul(weight, color_sum), alphax_sum)

    factor = 1.0f0 / (alpha2_sum * beta2_sum - alphabeta_sum * alphabeta_sum)
    a = f3mul(f3sub(f3mul(alphax_sum, beta2_sum), f3mul(betax_sum, alphabeta_sum)), factor)
    b = f3mul(f3sub(f3mul(betax_sum, alpha2_sum), f3mul(alphax_sum, alphabeta_sum)), factor)
    a, start = roundAndExpand(a)
    b, stop = roundAndExpand(b)

    e = f3add(f3add(f3mul(f3mul(a, a), alpha2_sum), f3mul(f3mul(b, b), beta2_sum)),
              f3mul(2.0f0, f3sub(f3sub(f3mul(f3mul(a, b), alphabeta_sum), f3mul(a, alphax_sum)), f3mul(b, betax_sum))))
    return scale * (e[1] + e[2] + e[3]), start, stop
end

# One work item per 4x4 block does the work of the original's 64-thread block:
# the 16-thread steps (load, sums, covariance tree, sort) serially in registers,
# then the permutations of each of the 64 threads in turn. The original's
# min-reduction tree (strict <, pairs (idx, idx + d), d = 32 .. 1) breaks ties
# by the bit-reversed thread index, so the threads are visited in that order
# and the first with the smallest error wins.
@inline function compress(w, permutations, image, result, blockOffset::Int32)
    bid = (w - 1) % Int32 + blockOffset

    @nexprs 16 i -> begin
        c = @inbounds image[bid * Int32(16) + Int32(i)]
        col_i = (Float32((c >> 0) & 0xff) * (1.0f0 / 255.0f0),
                 Float32((c >> 8) & 0xff) * (1.0f0 / 255.0f0),
                 Float32((c >> 16) & 0xff) * (1.0f0 / 255.0f0))
    end
    sums = col_1
    @nexprs 15 i -> (sums = f3add(sums, col_{i + 1}))

    # covariance per color, then the tree reduction d = 8, 4, 2, 1
    @nexprs 16 i -> begin
        diff = f3sub(col_i, f3mul(sums, 1.0f0 / 16.0f0))
        cov_i = (diff[1] * diff[1], diff[1] * diff[2], diff[1] * diff[3],
                 diff[2] * diff[2], diff[2] * diff[3], diff[3] * diff[3])
    end
    @nexprs 8 i -> (cov_i = cov_i .+ cov_{i + 8})
    @nexprs 4 i -> (cov_i = cov_i .+ cov_{i + 4})
    @nexprs 2 i -> (cov_i = cov_i .+ cov_{i + 2})
    cov_1 = cov_1 .+ cov_2
    axis = firstEigenVector(cov_1)

    @nexprs 16 i -> (dps_i = col_i[1] * axis[1] + col_i[2] * axis[2] + col_i[3] * axis[3])
    @nexprs 16 i -> begin
        xr_i = Int32(0)
        @nexprs 16 k -> (xr_i += dps_k < dps_i ? Int32(1) : Int32(0))
    end
    # Resolve elements with the same index.
    @nexprs 15 i -> begin
        @nexprs 16 k -> (if k > i && xr_k == xr_i; xr_k += Int32(1); end)
    end
    # colors[xrefs[i]] = colors[i]
    colors = @ntuple 16 k -> begin
        v = col_1
        @nexprs 16 i -> (v = xr_i == k - 1 ? col_i : v)
        v
    end

    bestError = floatmax(Float32)
    bestStart = UInt16(0)
    bestEnd = UInt16(0)
    bestPermutation = UInt32(0)
    for r in 0x00:UInt8(NUM_THREADS - Int32(1))
        idx = Int32(bitreverse(r) >> 2)  # 6-bit reversal
        tError = floatmax(Float32)
        tStart = UInt16(0)
        tEnd = UInt16(0)
        tPerm = UInt32(0)
        for i in Int32(0):Int32(15)
            pidx = idx + NUM_THREADS * i
            pidx >= Int32(992) && break
            permutation = @inbounds permutations[pidx + Int32(1)]
            err, start, stop = evalPermutation(colors, permutation, sums, alphaTable4, prods4, 9.0f0, 0.111111111111f0)
            if err < tError
                tError, tPerm, tStart, tEnd = err, permutation, start, stop
            end
        end
        if tStart < tEnd
            tStart, tEnd = tEnd, tStart
            tPerm ⊻= 0x55555555  # Flip indices.
        end
        for i in Int32(0):Int32(2)
            pidx = idx + NUM_THREADS * i
            pidx >= Int32(160) && break
            permutation = @inbounds permutations[pidx + Int32(1)]
            err, start, stop = evalPermutation(colors, permutation, sums, alphaTable3, prods3, 4.0f0, 0.25f0)
            if err < tError
                tError, tPerm, tStart, tEnd = err, permutation, start, stop
                if tStart > tEnd
                    tStart, tEnd = tEnd, tStart
                    tPerm ⊻= (~tPerm >> 1) & 0x55555555  # Flip indices.
                end
            end
        end
        if tError < bestError
            bestError, bestStart, bestEnd, bestPermutation = tError, tStart, tEnd, tPerm
        end
    end

    # saveBlockDXT1
    permutation = bestStart == bestEnd ? UInt32(0) : bestPermutation
    indices = UInt32(0)
    @nexprs 16 i -> (indices |= ((permutation >> (2 * xr_i)) & 0x3) << (2 * (i - 1)))
    @inbounds result[2 * bid + Int32(1)] = (UInt32(bestEnd) << 16) | UInt32(bestStart)
    @inbounds result[2 * bid + Int32(2)] = indices
    return nothing
end

function computePermutations()
    permutations = zeros(UInt32, 1024)
    indices = zeros(Int, 16)
    num = 0
    # 3 element permutations
    for i in 15:-1:0
        for m in i:15
            indices[m + 1] = 2
        end
        jmax = i == 0 ? 15 : 16
        for j in jmax:-1:i
            j < 16 && (indices[j + 1] = 1)
            p = UInt32(0)
            for q in 0:15
                p |= UInt32(indices[q + 1]) << (q * 2)
            end
            permutations[num += 1] = p
        end
    end
    @assert num == 151
    for _ in 1:9
        permutations[num += 1] = 0x000AA555
    end
    @assert num == 160
    # 4 element permutations
    fill!(indices, 0)
    for i in 15:-1:0
        for m in i:15
            indices[m + 1] = 2
        end
        jmax = i == 0 ? 15 : 16
        for j in jmax:-1:i
            for m in j:15
                indices[m + 1] = 3
            end
            kmax = j == 0 ? 15 : 16
            for k in kmax:-1:j
                k < 16 && (indices[k + 1] = 1)
                p = UInt32(0)
                hasThree = false
                for q in 0:15
                    p |= UInt32(indices[q + 1]) << (q * 2)
                    indices[q + 1] == 3 && (hasThree = true)
                end
                hasThree && (permutations[num += 1] = p)
            end
        end
    end
    @assert num == 975
    for _ in 1:49
        permutations[num += 1] = 0x00AAFF55
    end
    @assert num == 1024
    return permutations
end

# shrLoadPPM4ub: binary PPM (P6) to 4-byte pixels (r, g, b, 0) packed in a UInt32.
function loadPPM4ub(path)
    isfile(path) || return nothing
    open(path, "r") do io
        startswith(readline(io), "P6") || return nothing
        vals = Int[]
        while length(vals) < 3
            line = readline(io)
            startswith(line, "#") && continue
            append!(vals, parse.(Int, split(line)))
        end
        w, h = vals[1], vals[2]
        rgb = read(io, 3 * w * h)
        img = [UInt32(rgb[3i + 1]) | UInt32(rgb[3i + 2]) << 8 | UInt32(rgb[3i + 3]) << 16 for i in 0:w*h-1]
        return img, w, h
    end
end

# BlockDXT1::decompress (block.cpp): 16 colors as (r, g, b) Ints.
function decompress(col0::UInt16, col1::UInt16, indices::UInt32)
    expand(c) = (((c >> 11) & 31) << 3 | ((c >> 11) & 31) >> 2,   # r
                 ((c >> 5) & 63) << 2 | ((c >> 5) & 63) >> 4,     # g
                 (c & 31) << 3 | (c & 31) >> 2)                   # b
    p0 = Int.(expand(col0))
    p1 = Int.(expand(col1))
    if col0 > col1
        p2 = (2 .* p0 .+ p1) .÷ 3
        p3 = (2 .* p1 .+ p0) .÷ 3
    else
        p2 = (p0 .+ p1) .÷ 2
        p3 = (0, 0, 0)
    end
    palette = (p0, p1, p2, p3)
    return [palette[(indices >> (2i)) & 3 + 1] for i in 0:15]
end

function compareBlock(b0, b1)
    b0 == b1 && return 0
    c0 = decompress(b0[1] % UInt16, (b0[1] >> 16) % UInt16, b0[2])
    c1 = decompress(b1[1] % UInt16, (b1[1] >> 16) % UInt16, b1[2])
    s = 0
    for i in 1:16
        s += sum((c0[i] .- c1[i]) .^ 2)
    end
    return s
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <path to image> <path to reference image> <repeat>")
        exit(1)
    end
    image_path, reference_image_path = args[1], args[2]
    numIterations = parse(Int, args[3])

    loaded = loadPPM4ub(image_path)
    if loaded === nothing
        @printf("Error: unable to open source image file <%s>\n", image_path)
        exit(1)
    end
    data, w, h = loaded
    if w % 4 != 0 || h % 4 != 0
        println("Error: the image dimensions must be a multiple of 4.")
        exit(1)
    end
    if w > 16384 || h > 16384
        println("Error: the image dimensions exceed the maximum values.")
        exit(1)
    end
    @printf("Image Loaded '%s', %d x %d pixels\n\n", image_path, w, h)

    # Convert linear image to block linear.
    block_image = Vector{UInt32}(undef, w * h)
    for by in 0:h÷4-1, bx in 0:w÷4-1, i in 0:15
        x = i & 3
        y = i ÷ 4
        block_image[(by * (w ÷ 4) + bx) * 16 + i + 1] = data[(by * 4 + y) * 4 * (w ÷ 4) + bx * 4 + x + 1]
    end

    compressedSize = (w ÷ 4) * (h ÷ 4) * 8
    d_permutations = JACC.array(computePermutations())
    d_data = JACC.array(block_image)
    d_result = JACC.zeros(UInt32, compressedSize ÷ 4)

    blocks = (w ÷ 4) * (h ÷ 4)
    blocksPerLaunch = min(blocks, 768 * 24)

    @printf("Running DXT Compression on %u x %u image...\n", w, h)
    @printf("\n%u Blocks, %u Threads per Block, %u Threads in Grid...\n\n", blocks, NUM_THREADS, blocks * NUM_THREADS)

    launch(j) = JACC.parallel_for(range = min(blocksPerLaunch, blocks - j), f = compress,
                                  args = (d_permutations, d_data, d_result, Int32(j)),
                                  sync = false, threads = Int(NUM_THREADS), shmem_size = 0)
    launch(0)  # warmup
    t = elapsed_ns() do
        for _ in 1:numIterations
            for j in 0:blocksPerLaunch:blocks-1
                launch(j)
            end
        end
    end
    @printf("Average kernel execution time %f (us)\n", (Float32(t) * 1.0f-3) / numIterations)

    h_result = Array(d_result)

    # Write out result data to DDS file
    output_filename = image_path[1:end-3] * "dds"
    flags = 0x00000004 | 0x00000002 | 0x00000001 | 0x00001000 | 0x00080000
    fourcc(s) = reinterpret(UInt32, codeunits(s))[1]
    header = UInt32[fourcc("DDS "), 124, flags, h, w, compressedSize, 0, 0,
                    zeros(UInt32, 11)...,
                    32, 0x00000004, fourcc("DXT1"), 0, 0, 0, 0, 0,  # pixel format
                    0x00001000, 0, 0, 0,                            # caps
                    0]
    open(output_filename, "w") do io
        write(io, header)
        write(io, h_result)
    end

    if !isfile(reference_image_path)
        println("Error, unable to open reference image")
        exit(1)
    end
    reference = open(reference_image_path, "r") do io
        seek(io, 128)  # sizeof(DDSHeader)
        reinterpret(UInt32, read(io, compressedSize))
    end

    println("\nChecking accuracy...")
    rms = 0.0f0
    for y in 0:4:h-1, x in 0:4:w-1
        b = (y ÷ 4) * (w ÷ 4) + (x ÷ 4)
        cmp = compareBlock((h_result[2b + 1], h_result[2b + 2]), (reference[2b + 1], reference[2b + 2]))
        rms += cmp
    end
    rms /= Float32(w * h * 3)

    @printf("RMS(reference, result) = %f\n\n", rms)
    println(rms <= ERROR_THRESHOLD ? "PASS" : "FAIL")
    exit(rms > ERROR_THRESHOLD ? 1 : 0)
end

main(ARGS)
