# marchingCubes: Parallel Marching Blocks on a 1024^3 implicit field.
# Ported from marchingCubes-cuda (no -omp). Usage: main.jl <repeat>
# Only generatingTriangles is timed; it keeps CUDA's 4x4x8 blocks with JACC.shared (value cache,
# vertex indices, block scan as a shared Hillis-Steele scan of packed vertex/triangle counts).
# The untimed min/max and compaction kernels use one work item per block and atomic tickets.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
include(joinpath(@__DIR__, "tables.jl"))

const N = UInt32(1024)
const Nd2 = N ÷ UInt32(2)
const voxelXLv1 = UInt32(16)
const voxelYLv1 = UInt32(16)
const voxelZLv1 = UInt32(64)
const gridXLv1 = (N - UInt32(1)) ÷ (voxelXLv1 - UInt32(1))
const gridYLv1 = (N - UInt32(1)) ÷ (voxelYLv1 - UInt32(1))
const gridZLv1 = (N - UInt32(1)) ÷ (voxelZLv1 - UInt32(1))
const blockNum = gridXLv1 * gridYLv1 * gridZLv1

const voxelXLv2 = UInt32(4)
const voxelYLv2 = UInt32(4)
const voxelZLv2 = UInt32(8)
const blockXLv2 = UInt32(5)
const blockYLv2 = UInt32(5)
const blockZLv2 = UInt32(9)
const voxelNumLv2 = blockXLv2 * blockYLv2 * blockZLv2
const gridXLv2 = gridXLv1 * blockXLv2
const gridYLv2 = gridYLv1 * blockYLv2
const threadNum = Int32(voxelXLv2 * voxelYLv2 * voxelZLv2)  # 128

@inline function f(x::UInt32, y::UInt32, z::UInt32)
    d = 2.0f0 / Float32(N)
    xf = Float32(reinterpret(Int32, x - Nd2)) * d  # [-1, 1)
    yf = Float32(reinterpret(Int32, z - Nd2)) * d  # z, as in the original
    zf = Float32(reinterpret(Int32, z - Nd2)) * d
    return 1.0f0 - 16.0f0 * xf * yf * zf - 4.0f0 * (xf * xf + yf * yf + zf * zf)
end

@inline zeroPoint(x::UInt32, v0::Float32, v1::Float32, isoValue::Float32) =
    ((Float32(x) * (v1 - isoValue) + Float32(x + UInt32(1)) * (isoValue - v0)) / (v1 - v0) -
     Float32(Nd2)) * (2.0f0 / Float32(N))

@inline transformToCoord(x::UInt32) =
    Float32(reinterpret(Int32, x) - reinterpret(Int32, Nd2)) * (2.0f0 / Float32(N))

# One work item per level-1 block: min and max over its 16 x 16 x 64 samples.
@inline function computeMinMaxLv1(i, minMax)
    b = UInt32(i - 1)
    bx = b % gridXLv1
    by = (b ÷ gridXLv1) % gridYLv1
    bz = b ÷ (gridXLv1 * gridYLv1)
    z = bz * (voxelZLv1 - UInt32(1))
    minV = Inf32
    maxV = -Inf32
    for ty in UInt32(0):voxelYLv1-UInt32(1), tx in UInt32(0):voxelXLv1-UInt32(1)
        x = bx * (voxelXLv1 - UInt32(1)) + tx
        y = by * (voxelYLv1 - UInt32(1)) + ty
        for c0 in UInt32(0):voxelZLv1-UInt32(1)
            v = f(x, y, z + c0)
            v < minV && (minV = v)
            v > maxV && (maxV = v)
        end
    end
    @inbounds minMax[2 * b + 1] = minV
    @inbounds minMax[2 * b + 2] = maxV
    return nothing
end

@inline function compactLv1(i, isoValue::Float32, minMax, blockIndices, counted)
    b = UInt32(i - 1)
    @inbounds if minMax[2 * b + 1] <= isoValue && minMax[2 * b + 2] >= isoValue
        pos = (JACC.@atomic :monotonic counted[1] += UInt32(1)) - UInt32(1)
        blockIndices[pos + 1] = b
    end
    return nothing
end

# One work item per (level-1 block, z slab c0, sub-block): min and max over 4 x 4 x 8 samples.
@inline function computeMinMaxLv2(i, blockIndicesLv1, minMax)
    k = UInt32(i - 1)
    voxelOffset = k % (blockXLv2 * blockYLv2)
    c0 = (k ÷ (blockXLv2 * blockYLv2)) % blockZLv2
    j = k ÷ voxelNumLv2
    @inbounds tp = blockIndicesLv1[j + 1]
    x0 = (tp % gridXLv1) * (voxelXLv1 - UInt32(1)) + (voxelOffset % UInt32(5)) * (voxelXLv2 - UInt32(1))
    tp ÷= gridXLv1
    y0 = (tp % gridYLv1) * (voxelYLv1 - UInt32(1)) + (voxelOffset ÷ UInt32(5)) * (voxelYLv2 - UInt32(1))
    tp ÷= gridYLv1
    z0 = tp * (voxelZLv1 - UInt32(1)) + c0 * (voxelZLv2 - UInt32(1))
    minV = Inf32
    maxV = -Inf32
    for ty in UInt32(0):UInt32(3), tx in UInt32(0):UInt32(3), c1 in UInt32(0):voxelZLv2-UInt32(1)
        v = f(x0 + tx, y0 + ty, z0 + c1)
        v < minV && (minV = v)
        v > maxV && (maxV = v)
    end
    @inbounds minMax[2 * k + 1] = minV
    @inbounds minMax[2 * k + 2] = maxV
    return nothing
end

@inline function compactLv2(i, isoValue::Float32, minMax, blockIndicesLv1, blockIndicesLv2, counted)
    id0 = UInt32(i - 1)
    id1 = id0 ÷ voxelNumLv2
    @inbounds if minMax[2 * id0 + 1] <= isoValue && minMax[2 * id0 + 2] >= isoValue
        tp1 = blockIndicesLv1[id1 + 1]
        tp2 = id0 % voxelNumLv2
        x1 = tp1 % gridXLv1
        x2 = tp2 % blockXLv2
        tp1 ÷= gridXLv1
        tp2 ÷= blockXLv2
        y1 = tp1 % gridYLv1
        y2 = tp2 % blockYLv2
        z1 = tp1 ÷ gridYLv1
        z2 = tp2 ÷ blockYLv2
        bIdx2 = x2 + blockXLv2 * (x1 + gridXLv1 * (y2 + blockYLv2 * (y1 + gridYLv1 * (z1 * blockZLv2 + z2))))
        pos = (JACC.@atomic :monotonic counted[1] += UInt32(1)) - UInt32(1)
        blockIndicesLv2[pos + 1] = bIdx2
    end
    return nothing
end

# Shared layout (UInt32 words): value[9][5][5] floats, vertexIndices[8][4][4], two scan buffers,
# the two block bases from the global counters.
const VAL = Int32(0)
const VIDX = Int32(225)
const SCANA = Int32(353)
const SCANB = Int32(481)
const BASES = Int32(609)
const SHWORDS = 611

@inline vofs(z, y, x) = VAL + (Int32(z) * Int32(5) + Int32(y)) * Int32(5) + Int32(x) + Int32(1)
@inline setv!(sh, z, y, x, v::Float32) = (@inbounds sh[vofs(z, y, x)] = reinterpret(UInt32, v); nothing)
@inline getv(sh, z, y, x) = @inbounds reinterpret(Float32, sh[vofs(z, y, x)])

@inline function generatingTriangles(i, isoValue::Float32, blockIndicesLv2, distinctEdges_t,
                                     triTable_t, edgeIDTable_t, countedVerticesNum,
                                     countedTrianglesNum, triangles, coordX, coordY, coordZ,
                                     coordZP, tmpl)
    sh = shared_inline(tmpl)
    blk = (Int32(i) - Int32(1)) ÷ threadNum
    tid = (Int32(i) - Int32(1)) % threadNum
    tx = UInt32(tid & Int32(3))
    ty = UInt32((tid >> 2) & Int32(3))
    tz = UInt32(tid >> 4)

    @inbounds tp = blockIndicesLv2[blk + 1]
    x = (tp % gridXLv2) * (voxelXLv2 - UInt32(1)) + tx
    tp ÷= gridXLv2
    y = (tp % gridYLv2) * (voxelYLv2 - UInt32(1)) + ty
    z = (tp ÷ gridYLv2) * (voxelZLv2 - UInt32(1)) + tz
    eds = UInt32(7)
    v = f(x, y, z)
    setv!(sh, tz, ty, tx, v)
    if tx == voxelXLv2 - 1
        eds &= UInt32(6)
        setv!(sh, tz, ty, voxelXLv2, f(x + UInt32(1), y, z))
        if ty == voxelYLv2 - 1
            setv!(sh, tz, voxelYLv2, voxelXLv2, f(x + UInt32(1), y + UInt32(1), z))
        end
    end
    if ty == voxelYLv2 - 1
        eds &= UInt32(5)
        setv!(sh, tz, voxelYLv2, tx, f(x, y + UInt32(1), z))
        if tz == voxelZLv2 - 1
            setv!(sh, voxelZLv2, voxelYLv2, tx, f(x, y + UInt32(1), z + UInt32(1)))
        end
    end
    if tz == voxelZLv2 - 1
        eds &= UInt32(3)
        setv!(sh, voxelZLv2, ty, tx, f(x, y, z + UInt32(1)))
        if tx == voxelXLv2 - 1
            setv!(sh, voxelZLv2, ty, voxelXLv2, f(x + UInt32(1), y, z + UInt32(1)))
        end
    end
    eds <<= 13
    JACC.sync_workgroup()
    cubeCase = UInt32(0)
    getv(sh, tz, ty, tx) < isoValue && (cubeCase |= UInt32(1))
    getv(sh, tz, ty, tx + 1) < isoValue && (cubeCase |= UInt32(2))
    getv(sh, tz, ty + 1, tx + 1) < isoValue && (cubeCase |= UInt32(4))
    getv(sh, tz, ty + 1, tx) < isoValue && (cubeCase |= UInt32(8))
    getv(sh, tz + 1, ty, tx) < isoValue && (cubeCase |= UInt32(16))
    getv(sh, tz + 1, ty, tx + 1) < isoValue && (cubeCase |= UInt32(32))
    getv(sh, tz + 1, ty + 1, tx + 1) < isoValue && (cubeCase |= UInt32(64))
    getv(sh, tz + 1, ty + 1, tx) < isoValue && (cubeCase |= UInt32(128))

    @inbounds distinctEdges = eds != 0 ? UInt32(distinctEdges_t[cubeCase + 1]) : UInt32(0)
    numTriangles = eds != 0xe000 ? UInt32(0) : distinctEdges & UInt32(7)
    distinctEdges &= eds
    numVertices = UInt32(count_ones(distinctEdges))

    # Inclusive block scan of (triangles << 16) | vertices (both stay below 2^16 per block).
    packed = (numTriangles << 16) | numVertices
    @inbounds sh[SCANA + tid + 1] = packed
    JACC.sync_workgroup()
    src = SCANA
    dst = SCANB
    off = Int32(1)
    while off < threadNum
        @inbounds s = sh[src + tid + 1]
        if tid >= off
            @inbounds s += sh[src + tid - off + 1]
        end
        @inbounds sh[dst + tid + 1] = s
        JACC.sync_workgroup()
        src, dst = dst, src
        off <<= 1
    end
    @inbounds incl = sh[src + tid + 1]
    sumVertices = incl & 0xffff
    sumTriangles = incl >> 16
    if eds == 0
        @inbounds sh[BASES + 1] = (JACC.@atomic :monotonic countedVerticesNum[1] += sumVertices) - sumVertices
        @inbounds sh[BASES + 2] = (JACC.@atomic :monotonic countedTrianglesNum[1] += sumTriangles) - sumTriangles
    end
    interOffsetVertices = sumVertices - numVertices
    @inbounds sh[VIDX + tid + 1] = (interOffsetVertices | distinctEdges) & 0xffff
    JACC.sync_workgroup()
    @inbounds baseV = sh[BASES + 1]

    # Summed per work item, one atomic (CUDA adds each index; nvcc merges a warp's adds).
    tsum = UInt64(0)
    c0 = UInt32(0)
    while c0 < numTriangles
        for c1 in UInt32(0):UInt32(2)
            @inbounds edgeID = triTable_t[UInt32(16) * cubeCase + UInt32(3) * c0 + c1 + UInt32(1)]
            @inbounds ep = edgeIDTable_t[edgeID + 1]
            vi = @inbounds sh[VIDX + Int32(((tz + ep[3]) * UInt32(4) + ty + ep[2]) * UInt32(4) + tx + ep[1]) + Int32(1)]
            t = UInt32(count_ones(vi >> (16 - ep[4]))) + (vi & UInt32(0x1fff))
            tsum += UInt64(baseV + t)
        end
        c0 += UInt32(1)
    end
    if numTriangles != 0
        @inbounds JACC.@atomic :monotonic triangles[1] += tsum
    end

    zp = 0.0f0
    cx = 0.0f0
    cy = 0.0f0
    cz = 0.0f0
    if distinctEdges & (UInt32(1) << 15) != 0
        zp = zeroPoint(x, v, getv(sh, tz, ty, tx + 1), isoValue)
        cy = transformToCoord(y)
        cz = transformToCoord(z)
    end
    if distinctEdges & (UInt32(1) << 14) != 0
        cx = transformToCoord(x)
        zp += zeroPoint(y, v, getv(sh, tz, ty + 1, tx), isoValue)
        cz += transformToCoord(z)
    end
    if distinctEdges & (UInt32(1) << 13) != 0
        cx += transformToCoord(x)
        cy += transformToCoord(y)
        zp += zeroPoint(z, v, getv(sh, tz + 1, ty, tx), isoValue)
    end
    @inbounds JACC.@atomic :monotonic coordX[1] += cx
    @inbounds JACC.@atomic :monotonic coordY[1] += cy
    @inbounds JACC.@atomic :monotonic coordZ[1] += cz
    @inbounds JACC.@atomic :monotonic coordZP[1] += zp
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])

    minMaxLv1 = JACC.array(Float32, Int(blockNum) * 2)
    blockIndicesLv1 = JACC.array(UInt32, Int(blockNum))
    countedBlockNumLv1D = JACC.zeros(UInt32, 1)
    countedBlockNumLv2D = JACC.zeros(UInt32, 1)
    d_distinct = JACC.array(distinctEdgesTable)
    d_tri = JACC.array(triTable)
    d_edgeID = JACC.array(edgeIDTable)
    countedVerticesNumD = JACC.zeros(UInt32, 1)
    countedTrianglesNumD = JACC.zeros(UInt32, 1)
    trianglesD = JACC.zeros(UInt64, 1)
    coordXD = JACC.zeros(Float32, 1)
    coordYD = JACC.zeros(Float32, 1)
    coordZD = JACC.zeros(Float32, 1)
    coordZPD = JACC.zeros(Float32, 1)
    tmpl = SharedZeros{UInt32,SHWORDS}()

    isoValue = -0.9f0
    cnt1 = UInt32(0)
    cnt2 = UInt32(0)
    cntV = UInt32(0)
    cntT = UInt32(0)
    h = zeros(UInt32, 1)
    time = 0.0f0

    # Untimed warm-up of all kernels (JIT).
    for it in 0:repeat
        JACC.synchronize()
        for a in (countedBlockNumLv1D, countedBlockNumLv2D, countedVerticesNumD, countedTrianglesNumD,
                  trianglesD, coordXD, coordYD, coordZD, coordZPD)
            fill!(a, 0)
        end
        JACC.parallel_for(range = Int(blockNum), f = computeMinMaxLv1, args = (minMaxLv1,),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(blockNum), f = compactLv1,
                          args = (isoValue, minMaxLv1, blockIndicesLv1, countedBlockNumLv1D),
                          sync = false, shmem_size = 0)
        copyto!(h, countedBlockNumLv1D)
        cnt1 = h[1]
        nLv2 = Int(cnt1) * Int(voxelNumLv2)
        minMaxLv2 = JACC.array(Float32, nLv2 * 2)
        blockIndicesLv2 = JACC.array(UInt32, nLv2)
        if nLv2 > 0
            JACC.parallel_for(range = nLv2, f = computeMinMaxLv2, args = (blockIndicesLv1, minMaxLv2),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = nLv2, f = compactLv2,
                              args = (isoValue, minMaxLv2, blockIndicesLv1, blockIndicesLv2,
                                      countedBlockNumLv2D),
                              sync = false, shmem_size = 0)
        end
        copyto!(h, countedBlockNumLv2D)
        cnt2 = h[1]

        ktime = elapsed_ns() do
            if cnt2 > 0
                JACC.parallel_for(range = Int(cnt2) * Int(threadNum), f = generatingTriangles,
                                  args = (isoValue, blockIndicesLv2, d_distinct, d_tri, d_edgeID,
                                          countedVerticesNumD, countedTrianglesNumD, trianglesD,
                                          coordXD, coordYD, coordZD, coordZPD, tmpl),
                                  sync = false, threads = Int(threadNum), shmem_size = SHWORDS * 4)
            end
        end
        it > 0 && (time += Float32(ktime))

        copyto!(h, countedVerticesNumD)
        cntV = h[1]
        copyto!(h, countedTrianglesNumD)
        cntT = h[1]
    end

    @printf("Block Lv1: %u\nBlock Lv2: %u\n", cnt1, cnt2)
    @printf("Vertices Size: %u\n", cnt2 * UInt32(304))
    @printf("Triangles Size: %u\n", cnt2 * UInt32(315 * 3))
    @printf("Vertices: %u\nTriangles: %u\n", cntV, cntT)
    @printf("Average kernel execution time (generatingTriangles): %f (s)\n",
            (time * 1.0f-9) / Float32(repeat))

    # specific to the problem size
    ok = cnt1 == 8296 && cnt2 == 240380 && cntV == 4856560 && cntT == 6101640
    println(ok ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
