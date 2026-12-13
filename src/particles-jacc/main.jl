# particles: particle simulation on a uniform grid (CUDA SDK "particles"):
# integrate, hash, bitonic sort by cell, find cell bounds, collide.
# Ported from particles-cuda (particles-omp has the same kernels).
# Usage: main.jl <iterations>
# The bitonic sort keeps CUDA's shared-memory kernels (JACC.shared, 256-item
# groups); findCellBoundsAndReorderK's shared hash cache reads global memory.
# The original has no check; DEBUG=yes prints its #ifdef DEBUG dump.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GRID_SIZE = 64
const NUM_PARTICLES = 16384
const LOCAL_SIZE_LIMIT = UInt32(512)
const Float4 = NTuple{4,VecElement{Float32}}

@inline f4(x, y, z, w) = (VecElement(x), VecElement(y), VecElement(z), VecElement(w))
@inline f4x(a) = a[1].value
@inline f4y(a) = a[2].value
@inline f4z(a) = a[3].value
@inline f4w(a) = a[4].value

struct SimParams  # runtime values, as CUDA's simParams_t kernel argument
    colliderPos::NTuple{3,Float32}
    colliderRadius::Float32
    gravity::NTuple{3,Float32}
    globalDamping::Float32
    particleRadius::Float32
    gridSize::NTuple{3,UInt32}
    worldOrigin::NTuple{3,Float32}
    cellSize::NTuple{3,Float32}
    spring::Float32
    damping::Float32
    shear::Float32
    attraction::Float32
    boundaryDamping::Float32
end

# ------------------------------------------------------------------ kernels
@inline function integrate_kernel(i, d_Pos, d_Vel, p::SimParams, deltaTime::Float32)
    @inbounds pos = d_Pos[i]
    @inbounds vel = d_Vel[i]
    px, py, pz = f4x(pos), f4y(pos), f4z(pos)
    vx, vy, vz = f4x(vel), f4y(vel), f4z(vel)
    vw = 0.0f0
    vx += p.gravity[1] * deltaTime
    vy += p.gravity[2] * deltaTime
    vz += p.gravity[3] * deltaTime
    vw += 0.0f0 * deltaTime
    vx *= p.globalDamping; vy *= p.globalDamping; vz *= p.globalDamping; vw *= p.globalDamping
    px += vx * deltaTime; py += vy * deltaTime; pz += vz * deltaTime
    pw = 1.0f0 + vw * deltaTime
    r = p.particleRadius
    if px < -1.0f0 + r
        px = -1.0f0 + r; vx *= p.boundaryDamping
    end
    if px > 1.0f0 - r
        px = 1.0f0 - r; vx *= p.boundaryDamping
    end
    if py < -1.0f0 + r
        py = -1.0f0 + r; vy *= p.boundaryDamping
    end
    if py > 1.0f0 - r
        py = 1.0f0 - r; vy *= p.boundaryDamping
    end
    if pz < -1.0f0 + r
        pz = -1.0f0 + r; vz *= p.boundaryDamping
    end
    if pz > 1.0f0 - r
        pz = 1.0f0 - r; vz *= p.boundaryDamping
    end
    @inbounds d_Pos[i] = f4(px, py, pz, pw)
    @inbounds d_Vel[i] = f4(vx, vy, vz, vw)
    return nothing
end

@inline function grid_pos(x, y, z, p::SimParams)
    gx = unsafe_trunc(Int32, floor((x - p.worldOrigin[1]) / p.cellSize[1]))
    gy = unsafe_trunc(Int32, floor((y - p.worldOrigin[2]) / p.cellSize[2]))
    gz = unsafe_trunc(Int32, floor((z - p.worldOrigin[3]) / p.cellSize[3]))
    return gx, gy, gz
end

@inline function grid_hash(gx::Int32, gy::Int32, gz::Int32, p::SimParams)
    x = (gx % UInt32) & (p.gridSize[1] - 0x1)
    y = (gy % UInt32) & (p.gridSize[2] - 0x1)
    z = (gz % UInt32) & (p.gridSize[3] - 0x1)
    return (z * p.gridSize[2] + y) * p.gridSize[1] + x
end

@inline function calc_hash_kernel(i, d_Hash, d_Index, d_Pos, p::SimParams)
    @inbounds pos = d_Pos[i]
    gx, gy, gz = grid_pos(f4x(pos), f4y(pos), f4z(pos), p)
    @inbounds d_Hash[i] = grid_hash(gx, gy, gz, p)
    @inbounds d_Index[i] = (i - 1) % UInt32
    return nothing
end

@inline function memset_kernel(i, d, val::UInt32)
    @inbounds d[i] = val
    return nothing
end

@inline function cell_bounds_kernel(i, d_CellStart, d_CellEnd, d_ReorderedPos, d_ReorderedVel,
                                    d_Hash, d_Index, d_Pos, d_Vel, numParticles::UInt32)
    index = (i - 1) % UInt32
    o = UInt32(1)
    @inbounds begin
        hash = d_Hash[index + o]
        if index == 0
            d_CellStart[hash + o] = 0
        else
            prev = d_Hash[index]
            if hash != prev
                d_CellStart[hash + o] = index
                d_CellEnd[prev + o] = index
            end
        end
        if index == numParticles - o
            d_CellEnd[hash + o] = numParticles
        end
        sortedIndex = d_Index[index + o]
        d_ReorderedPos[index + o] = d_Pos[sortedIndex + o]
        d_ReorderedVel[index + o] = d_Vel[sortedIndex + o]
    end
    return nothing
end

@inline function collide_spheres(ax, ay, az, bx, by, bz, vax, vay, vaz, vbx, vby, vbz,
                                 radiusA, radiusB, spring, damping, shear, attraction)
    rx = bx - ax; ry = by - ay; rz = bz - az
    dist = sqrt(rx * rx + ry * ry + rz * rz)
    collideDist = radiusA + radiusB
    fx = fy = fz = 0.0f0
    if dist < collideDist
        nx = rx / dist; ny = ry / dist; nz = rz / dist
        uvx = vbx - vax; uvy = vby - vay; uvz = vbz - vaz
        relVelDotNorm = uvx * nx + uvy * ny + uvz * nz
        tx = uvx - relVelDotNorm * nx
        ty = uvy - relVelDotNorm * ny
        tz = uvz - relVelDotNorm * nz
        springFactor = -spring * (collideDist - dist)
        fx = springFactor * nx + damping * uvx + shear * tx + attraction * rx
        fy = springFactor * ny + damping * uvy + shear * ty + attraction * ry
        fz = springFactor * nz + damping * uvz + shear * tz + attraction * rz
    end
    return fx, fy, fz
end

@inline function collide_kernel(i, d_Vel, d_ReorderedPos, d_ReorderedVel, d_Index,
                                d_CellStart, d_CellEnd, p::SimParams)
    index = (i - 1) % UInt32
    o = UInt32(1)
    @inbounds begin
        pos = d_ReorderedPos[index + o]
        vel = d_ReorderedVel[index + o]
        px, py, pz = f4x(pos), f4y(pos), f4z(pos)
        vx, vy, vz = f4x(vel), f4y(vel), f4z(vel)
        fx = fy = fz = fw = 0.0f0
        gx, gy, gz = grid_pos(px, py, pz, p)
        for z in Int32(-1):Int32(1), y in Int32(-1):Int32(1), x in Int32(-1):Int32(1)
            hash = grid_hash(gx + x, gy + y, gz + z, p)
            startI = d_CellStart[hash + o]
            startI == 0xFFFFFFFF && continue
            endI = d_CellEnd[hash + o]
            j = startI
            while j < endI
                if j != index
                    pos2 = d_ReorderedPos[j + o]
                    vel2 = d_ReorderedVel[j + o]
                    cx, cy, cz = collide_spheres(px, py, pz, f4x(pos2), f4y(pos2), f4z(pos2),
                                                 vx, vy, vz, f4x(vel2), f4y(vel2), f4z(vel2),
                                                 p.particleRadius, p.particleRadius,
                                                 p.spring, p.damping, p.shear, p.attraction)
                    fx += cx; fy += cy; fz += cz; fw += 0.0f0
                end
                j += o
            end
        end
        c = p.colliderPos
        cx, cy, cz = collide_spheres(px, py, pz, c[1], c[2], c[3], vx, vy, vz, 0.0f0, 0.0f0, 0.0f0,
                                     p.particleRadius, p.colliderRadius,
                                     p.spring, p.damping, p.shear, p.attraction)
        fx += cx; fy += cy; fz += cz; fw += 0.0f0
        d_Vel[d_Index[index + o] + o] = f4(vx + fx, vy + fy, vz + fz, f4w(vel) + fw)
    end
    return nothing
end

# ------------------------------------------------------------------ bitonic sort
# shared: l_key[512] at 1.., l_val[512] at 513..
const SH_N = Int(2 * LOCAL_SIZE_LIMIT)

Base.@propagate_inbounds function comparator!(sh, a::UInt32, b::UInt32, dir::UInt32)
    ka = sh[a + 0x1]; kb = sh[b + 0x1]
    if UInt32(ka > kb) == dir
        sh[a + 0x1] = kb; sh[b + 0x1] = ka
        va = sh[LOCAL_SIZE_LIMIT + a + 0x1]
        sh[LOCAL_SIZE_LIMIT + a + 0x1] = sh[LOCAL_SIZE_LIMIT + b + 0x1]
        sh[LOCAL_SIZE_LIMIT + b + 0x1] = va
    end
end

Base.@propagate_inbounds function load_tile!(sh, src_key, src_val, base::UInt32, tid::UInt32)
    H = LOCAL_SIZE_LIMIT ÷ 0x2
    sh[tid + 0x1] = src_key[base + tid + 0x1]
    sh[LOCAL_SIZE_LIMIT + tid + 0x1] = src_val[base + tid + 0x1]
    sh[tid + H + 0x1] = src_key[base + tid + H + 0x1]
    sh[LOCAL_SIZE_LIMIT + tid + H + 0x1] = src_val[base + tid + H + 0x1]
end

Base.@propagate_inbounds function store_tile!(dst_key, dst_val, sh, base::UInt32, tid::UInt32)
    H = LOCAL_SIZE_LIMIT ÷ 0x2
    dst_key[base + tid + 0x1] = sh[tid + 0x1]
    dst_val[base + tid + 0x1] = sh[LOCAL_SIZE_LIMIT + tid + 0x1]
    dst_key[base + tid + H + 0x1] = sh[tid + H + 0x1]
    dst_val[base + tid + H + 0x1] = sh[LOCAL_SIZE_LIMIT + tid + H + 0x1]
end

@inline function bitonic_sort_local1(i, dst_key, dst_val, src_key, src_val, tmpl)
    sh = shared_inline(tmpl)
    g = (i - 1) % UInt32
    H = LOCAL_SIZE_LIMIT ÷ 0x2
    blk = g ÷ H
    tid = g % H
    base = blk * LOCAL_SIZE_LIMIT
    @inbounds begin
        load_tile!(sh, src_key, src_val, base, tid)
        comparatorI = g & (H - 0x1)
        size = UInt32(2)
        while size < LOCAL_SIZE_LIMIT
            ddd = UInt32((comparatorI & (size ÷ 0x2)) != 0)
            stride = size ÷ 0x2
            while stride > 0
                JACC.sync_workgroup()
                pos = 0x2 * tid - (tid & (stride - 0x1))
                comparator!(sh, pos, pos + stride, ddd)
                stride >>= 1
            end
            size <<= 1
        end
        ddd = blk & 0x1
        stride = H
        while stride > 0
            JACC.sync_workgroup()
            pos = 0x2 * tid - (tid & (stride - 0x1))
            comparator!(sh, pos, pos + stride, ddd)
            stride >>= 1
        end
        JACC.sync_workgroup()
        store_tile!(dst_key, dst_val, sh, base, tid)
    end
    return nothing
end

@inline function bitonic_merge_global(i, dst_key, dst_val, src_key, src_val,
                                      arrayLength::UInt32, size::UInt32, stride::UInt32, dir::UInt32)
    g = (i - 1) % UInt32
    comparatorI = g & (arrayLength ÷ 0x2 - 0x1)
    ddd = dir ⊻ UInt32((comparatorI & (size ÷ 0x2)) != 0)
    pos = 0x2 * g - (g & (stride - 0x1))
    @inbounds begin
        keyA = src_key[pos + 0x1]; valA = src_val[pos + 0x1]
        keyB = src_key[pos + stride + 0x1]; valB = src_val[pos + stride + 0x1]
        if UInt32(keyA > keyB) == ddd
            keyA, keyB = keyB, keyA
            valA, valB = valB, valA
        end
        dst_key[pos + 0x1] = keyA; dst_val[pos + 0x1] = valA
        dst_key[pos + stride + 0x1] = keyB; dst_val[pos + stride + 0x1] = valB
    end
    return nothing
end

@inline function bitonic_merge_local(i, dst_key, dst_val, src_key, src_val, arrayLength::UInt32,
                                     size::UInt32, stride0::UInt32, dir::UInt32, tmpl)
    sh = shared_inline(tmpl)
    g = (i - 1) % UInt32
    H = LOCAL_SIZE_LIMIT ÷ 0x2
    tid = g % H
    base = (g ÷ H) * LOCAL_SIZE_LIMIT
    @inbounds begin
        load_tile!(sh, src_key, src_val, base, tid)
        comparatorI = g & (arrayLength ÷ 0x2 - 0x1)
        ddd = dir ⊻ UInt32((comparatorI & (size ÷ 0x2)) != 0)
        stride = stride0
        while stride > 0
            JACC.sync_workgroup()
            pos = 0x2 * tid - (tid & (stride - 0x1))
            comparator!(sh, pos, pos + stride, ddd)
            stride >>= 1
        end
        JACC.sync_workgroup()
        store_tile!(dst_key, dst_val, sh, base, tid)
    end
    return nothing
end

# bitonicSort(d_Hash, d_Index, d_Hash, d_Index, batch = 1, N, dir = 0), N > 512
function bitonic_sort!(key, val, arrayLength::UInt32, dir::UInt32)
    tmpl = SharedZeros{UInt32,SH_N}()
    nh = Int(arrayLength ÷ 0x2)
    JACC.parallel_for(range = nh, f = bitonic_sort_local1, args = (key, val, key, val, tmpl),
                      sync = false, threads = Int(LOCAL_SIZE_LIMIT ÷ 0x2), shmem_size = SH_N * 4)
    size = 0x2 * LOCAL_SIZE_LIMIT
    while size <= arrayLength
        stride = size ÷ 0x2
        while stride > 0
            if stride >= LOCAL_SIZE_LIMIT
                JACC.parallel_for(range = nh, f = bitonic_merge_global,
                                  args = (key, val, key, val, arrayLength, size, stride, dir),
                                  sync = false, threads = Int(LOCAL_SIZE_LIMIT ÷ 0x4), shmem_size = 0)
            else
                JACC.parallel_for(range = nh, f = bitonic_merge_local,
                                  args = (key, val, key, val, arrayLength, size, stride, dir, tmpl),
                                  sync = false, threads = Int(LOCAL_SIZE_LIMIT ÷ 0x2), shmem_size = SH_N * 4)
                break
            end
            stride >>= 1
        end
        size <<= 1
    end
end

function step!(dPos, dVel, dReorderedPos, dReorderedVel, dHash, dIndex, dCellStart, dCellEnd,
               params, timestep, numParticles, numGridCells)
    n = Int(numParticles)
    JACC.parallel_for(range = n, f = integrate_kernel, args = (dPos, dVel, params, timestep),
                      sync = false, threads = 64, shmem_size = 0)
    JACC.parallel_for(range = n, f = calc_hash_kernel, args = (dHash, dIndex, dPos, params),
                      sync = false, threads = 64, shmem_size = 0)
    bitonic_sort!(dHash, dIndex, numParticles, UInt32(0))
    JACC.parallel_for(range = Int(numGridCells), f = memset_kernel, args = (dCellStart, 0xFFFFFFFF),
                      sync = false, threads = 64, shmem_size = 0)
    JACC.parallel_for(range = n, f = cell_bounds_kernel,
                      args = (dCellStart, dCellEnd, dReorderedPos, dReorderedVel, dHash, dIndex,
                              dPos, dVel, numParticles),
                      sync = false, threads = 64, shmem_size = 0)
    JACC.parallel_for(range = n, f = collide_kernel,
                      args = (dVel, dReorderedPos, dReorderedVel, dIndex, dCellStart, dCellEnd, params),
                      sync = false, threads = 64, shmem_size = 0)
end

# ------------------------------------------------------------------ host
frand(g) = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)

function init_grid!(hPos, hVel, particleRadius::Float32, spacing::Float32, numParticles)
    jitter = particleRadius * 0.01f0
    s = unsafe_trunc(Int, ceil(Float32(numParticles)^(1.0f0 / 3.0f0)))
    g = CRand(1973)
    for z in 0:s-1, y in 0:s-1, x in 0:s-1
        i = z * s * s + y * s + x
        if i < numParticles
            hPos[i*4+1] = (spacing * Float32(x)) + particleRadius - 1.0f0 + (frand(g) * 2.0f0 - 1.0f0) * jitter
            hPos[i*4+2] = (spacing * Float32(y)) + particleRadius - 1.0f0 + (frand(g) * 2.0f0 - 1.0f0) * jitter
            hPos[i*4+3] = (spacing * Float32(z)) + particleRadius - 1.0f0 + (frand(g) * 2.0f0 - 1.0f0) * jitter
            hPos[i*4+4] = 1.0f0
            hVel[i*4+1] = hVel[i*4+2] = hVel[i*4+3] = hVel[i*4+4] = 0.0f0
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    iterations = parse(Int, args[1])
    numParticles = UInt32(NUM_PARTICLES)
    gd = UInt32(GRID_SIZE)
    numGridCells = gd * gd * gd
    pr = 0.023f0
    cellSize = pr * 2.0f0
    params = SimParams((1.2f0, -0.8f0, 0.8f0), 0.17f0, (0.0f0, -0.0003f0, 0.0f0), 1.0f0, pr,
                       (gd, gd, gd), (1.0f0, -1.0f0, -1.0f0), (cellSize, cellSize, cellSize),
                       0.5f0, 0.02f0, 0.1f0, 0.0f0, -0.5f0)
    timestep = 0.5f0
    @printf(" grid: %d x %d x %d = %d cells\n", gd, gd, gd, numGridCells)
    @printf(" particles: %d\n\n", numParticles)

    n = Int(numParticles)
    hPos = zeros(Float32, 4n)
    hVel = zeros(Float32, 4n)
    init_grid!(hPos, hVel, pr, pr * 2.0f0, n)

    dPos = JACC.array(collect(reinterpret(Float4, hPos)))
    dVel = JACC.array(collect(reinterpret(Float4, hVel)))
    dReorderedPos = JACC.array(fill(f4(0.0f0, 0.0f0, 0.0f0, 0.0f0), n))
    dReorderedVel = JACC.array(fill(f4(0.0f0, 0.0f0, 0.0f0, 0.0f0), n))
    dHash = JACC.zeros(UInt32, n)
    dIndex = JACC.zeros(UInt32, n)
    dCellStart = JACC.zeros(UInt32, Int(numGridCells))
    dCellEnd = JACC.zeros(UInt32, Int(numGridCells))

    # untimed JIT warm-up on copies of the state (results depend on the iteration count)
    wPos = JACC.array(collect(reinterpret(Float4, hPos)))
    wVel = JACC.array(collect(reinterpret(Float4, hVel)))
    step!(wPos, wVel, dReorderedPos, dReorderedVel, dHash, dIndex, dCellStart, dCellEnd,
          params, timestep, numParticles, numGridCells)
    JACC.synchronize()

    time = Int(elapsed_ns() do
        for _ in 1:iterations
            step!(dPos, dVel, dReorderedPos, dReorderedVel, dHash, dIndex, dCellStart, dCellEnd,
                  params, timestep, numParticles, numGridCells)
        end
    end)
    @printf("Total execution time of %d loop iterations: %f (s)\n", iterations, Float32(time) * 1.0f-9)
    @printf("Average execution time of a loop iteration: %f (us)\n", (Float32(time) * 1.0f-3) / iterations)

    if get(ENV, "DEBUG", "") == "yes"
        hv = Array(dVel); hp = Array(dPos)
        for i in 1:n
            @printf("%d: ", i - 1)
            @printf("pos: (%.4f, %.4f, %.4f, %.4f)\n", f4x(hp[i]), f4y(hp[i]), f4z(hp[i]), f4w(hp[i]))
            @printf("vel: (%.4f, %.4f, %.4f, %.4f)\n", f4x(hv[i]), f4y(hv[i]), f4z(hv[i]), f4w(hv[i]))
        end
    end
    return 0
end

main(ARGS)
