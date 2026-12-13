# nms: work-efficient parallel non-maximum suppression (bitmap + reduction).
# Ported from nms-omp (checked against nms-cuda). Usage: main.jl <detections.txt> <output.txt> <repeat>
# reduce_nms_bitmap's __syncthreads_and over a 4096-byte row (128 threads x 32
# partitions) becomes two launches: set each row's flag, then 32 lanes per row
# test the row as UInt64 words and clear the flag on a zero byte.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_DETECTIONS = 4096
const N_PARTITIONS = 32

function print_help()
    @printf("\nUsage: nmstest  <detections.txt>  <output.txt>\n\n")
    @printf("               detections.txt -> Input file containing the coordinates, width, and scores of detected objects\n")
    @printf("               output.txt     -> Output file after performing NMS\n")
    @printf("               repeat         -> Kernel execution count\n\n")
end

# CUDA fminf/fmaxf: a NaN operand yields the other one
@inline fminf(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))
@inline fmaxf(a, b) = isnan(a) ? b : (isnan(b) ? a : max(a, b))

# bitmap entry (i, j), or `old` where the original leaves it unwritten
@inline function nms_entry(old::UInt8, i, j, rx, ry, rz, rw, othreshold)
    @inbounds begin
        xi = rx[i + 1]; yi = ry[i + 1]; zi = rz[i + 1]; wi = rw[i + 1]
        xj = rx[j + 1]; yj = ry[j + 1]; zj = rz[j + 1]; wj = rw[j + 1]
    end
    if wi < wj
        area = (zj + 1.0f0) * (zj + 1.0f0)
        w = fmaxf(0.0f0, fminf(xi + zi, xj + zj) - fmaxf(xi, xj) + 1.0f0)
        h = fmaxf(0.0f0, fminf(yi + zi, yj + zj) - fmaxf(yi, yj) + 1.0f0)
        return UInt8(((w * h) / area) < othreshold && zj != 0.0f0)
    end
    return old
end

# one work item per 4 consecutive j of row i (limit is a multiple of 16): read-modify-write
# of one 32-bit word, so bytes the original leaves unwritten keep their value
@inline function generate_nms_bitmap(k, rx, ry, rz, rw, bitmap32, othreshold, limit4)
    t = (k - 1) % Int32
    i = t ÷ limit4
    j = (t % limit4) * Int32(4)
    idx = i * Int32(MAX_DETECTIONS ÷ 4) + (j >> 2) + Int32(1)
    old = @inbounds bitmap32[idx]
    b0 = nms_entry(old % UInt8, i, j, rx, ry, rz, rw, othreshold)
    b1 = nms_entry((old >> 8) % UInt8, i, j + Int32(1), rx, ry, rz, rw, othreshold)
    b2 = nms_entry((old >> 16) % UInt8, i, j + Int32(2), rx, ry, rz, rw, othreshold)
    b3 = nms_entry((old >> 24) % UInt8, i, j + Int32(3), rx, ry, rz, rw, othreshold)
    @inbounds bitmap32[idx] = UInt32(b0) | (UInt32(b1) << 8) | (UInt32(b2) << 16) | (UInt32(b3) << 24)
    return nothing
end

const LANES = 32  # work items per bitmap row in the reduction

@inline set_one(b, pointsbitmap) = (@inbounds pointsbitmap[b] = 0x01; nothing)

# pointsbitmap[row] = AND over the row's 4096 bytes (0 or 1): each lane tests 16
# words (lane-strided, coalesced) and clears the row's flag if one has a zero byte
@inline function reduce_nms_bitmap(k, words, pointsbitmap)
    t = (k - 1) % Int32
    row = t ÷ Int32(LANES)
    lane = t % Int32(LANES)
    base = row * Int32(MAX_DETECTIONS ÷ 8) + lane + Int32(1)
    allset = true
    for m in Int32(0):Int32(MAX_DETECTIONS ÷ 8 ÷ LANES - 1)
        w = @inbounds words[base + m * Int32(LANES)]
        allset &= ((w - 0x0101010101010101) & ~w & 0x8080808080808080) == 0  # no zero byte
    end
    allset || (@inbounds pointsbitmap[row + Int32(1)] = 0x00)
    return nothing
end

function get_optimal_dim(val)
    neg = 1
    div = 16
    cntneg = div
    cntpos = div
    for i in 0:4
        val % div == 0 && return div
        if neg != 0
            cntneg -= 1
            div = cntneg
            neg = 0
        else
            cntpos += 1
            div = cntpos
            neg = 1
        end
    end
    return 16
end

function get_upper_limit(val, mul)
    cnt = mul
    while cnt < val
        cnt += mul
    end
    cnt > MAX_DETECTIONS && (cnt = MAX_DETECTIONS)
    return cnt
end

function main(args)
    if length(args) != 3
        print_help()
        return
    end
    lines = try
        readlines(args[1])
    catch
        @printf("Error: Unable to open file %s for input detection coordinates.\n", args[1])
        exit(255)
    end
    rx = zeros(Float32, MAX_DETECTIONS); ry = zeros(Float32, MAX_DETECTIONS)
    rz = zeros(Float32, MAX_DETECTIONS); rw = zeros(Float32, MAX_DETECTIONS)
    ndetections = 0
    for l in lines
        isempty(strip(l)) && continue  # fscanf's "\n" skips blank trailing lines
        f = split(l, ',')
        if length(f) != 4
            @printf("Error: Invalid file format in line %d when reading %s\n", ndetections, args[1])
            exit(255)
        end
        ndetections += 1
        rx[ndetections] = Float32(parse(Int32, f[1]))
        ry[ndetections] = Float32(parse(Int32, f[2]))
        rz[ndetections] = Float32(parse(Int32, f[3]))
        rw[ndetections] = parse(Float32, f[4])
    end
    @printf("Number of detections read from input file (%s): %d\n", args[1], ndetections)

    d_rx, d_ry, d_rz, d_rw = JACC.array(rx), JACC.array(ry), JACC.array(rz), JACC.array(rw)
    nmsbitmap = JACC.ones(UInt8, MAX_DETECTIONS * MAX_DETECTIONS)
    words = reinterpret(UInt64, nmsbitmap)
    pointsbitmap = JACC.zeros(UInt8, MAX_DETECTIONS)

    repeat = parse(Int, args[3])
    limit = Int32(get_upper_limit(ndetections, 16))
    @assert limit % get_optimal_dim(limit) == 0  # CUDA grid covers exactly limit x limit

    bitmap32 = reinterpret(UInt32, nmsbitmap)
    gen() = JACC.parallel_for(range = Int(limit) * (limit ÷ 4), f = generate_nms_bitmap,
                              args = (d_rx, d_ry, d_rz, d_rw, bitmap32, 0.3f0, limit ÷ Int32(4)),
                              sync = false, shmem_size = 0)
    function red()
        JACC.parallel_for(range = ndetections, f = set_one, args = (pointsbitmap,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = ndetections * LANES, f = reduce_nms_bitmap,
                          args = (words, pointsbitmap), sync = false, shmem_size = 0)
    end
    # JIT warm-up; both kernels are idempotent
    gen()
    ndetections > 0 && red()

    t = elapsed_ns() do
        for _ in 1:repeat
            gen()
        end
    end
    @printf("Average kernel execution time (generate_nms_bitmap): %f (s)\n", (Float32(t) * 1.0f-9) / repeat)
    t = elapsed_ns() do
        for _ in 1:repeat
            ndetections > 0 && red()
        end
    end
    @printf("Average kernel execution time (reduce_nms_bitmap): %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    pb = Array(pointsbitmap)
    fp = try
        open(args[2], "w")
    catch
        @printf("Error: Unable to open file %s for detection outcome.\n", args[2])
        exit(255)
    end
    totaldets = 0
    for i in 1:ndetections
        if pb[i] != 0
            @printf(fp, "%d,%d,%d,%f\n", unsafe_trunc(Int32, rx[i]), unsafe_trunc(Int32, ry[i]),
                    unsafe_trunc(Int32, rz[i]), rw[i])
            totaldets += 1
        end
    end
    close(fp)
    @printf("Detections after NMS: %d\n", totaldets)
end

main(ARGS)
