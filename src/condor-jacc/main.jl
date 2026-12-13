# condor: dense temperature field of ORNL Condor (Calculate_Dense_Temperatures /
# T_device): each grid point sums an ellipsoidal Gaussian heat source over the
# beam-snapshot quadrature nodes. Three kernels as in condor-cuda (-omp has a
# different set): warp per point, thread per point, four z points per thread.
# Ported from condor-cuda. The warp kernel's __shfl_down_sync reduction
# becomes the same tree (offsets 16..1) over JACC.shared with a barrier per
# step. The device line prints the JACC backend (no device name in JACC).
# Usage: julia --project=../jacc-common main.jl [--nx N] [--ny N] [--nz N] [--nodes N]
#        [--iters N] [--warmup N] [--block N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ABS_TOL = 1e-8
const REL_TOL = 1e-9
const EXP_ROUNDS_TO_ZERO = -745.13321910194110842
const ZPOINTS = 4
const T_INIT = 300.0

@inline function snapshot_heat(x, y, z, xb, yb, zb, phix, phiy, phiz, dtau, expmod)
    dx = x - xb
    dy = y - yb
    dz = z - zb
    exponent = -3.0 * ((dx * dx * phix) + (dy * dy * phiy) + (dz * dz * phiz)) + expmod
    phi = exponent < EXP_ROUNDS_TO_ZERO ? 0.0 : exp(exponent)
    return dtau * phi
end

# node arrays packed as a NamedTuple of device arrays
@inline heat(x, y, z, nd, n) = @inbounds snapshot_heat(x, y, z, nd.xb[n], nd.yb[n], nd.zb[n],
                                                       nd.phix[n], nd.phiy[n], nd.phiz[n],
                                                       nd.dtau[n], nd.expmod[n])

# dense_temperature_team: one warp per point, lanes stride over the nodes
function team_kernel(i, xp, yp, zp, nd, npoints::Int32, nnodes::Int32, t_init, temperature)
    sh = shared_inline(SharedZeros{Float64,1024}())
    i0 = (i - 1) % Int32
    t = i0 % Int32(1024)       # index in the shared buffer (blocks <= 1024)
    lane = i0 & Int32(31)
    p = i0 >> 5                # warps are numbered across blocks as in CUDA
    dT = 0.0
    if p < npoints
        @inbounds x = xp[p+1]
        @inbounds y = yp[p+1]
        @inbounds z = zp[p+1]
        node = lane
        while node < nnodes
            dT += heat(x, y, z, nd, node + Int32(1))
            node += Int32(32)
        end
    end
    @inbounds sh[t+1] = dT
    JACC.sync_workgroup()
    off = Int32(16)
    while off > Int32(0)
        if lane < off
            @inbounds sh[t+1] += sh[t+off+1]
        end
        JACC.sync_workgroup()
        off >>= 1
    end
    if lane == 0 && p < npoints
        @inbounds temperature[p+1] = t_init + sh[t+1]
    end
    return nothing
end

# dense_temperature_point: one work item per point, nodes in order
function point_kernel(i, xp, yp, zp, nd, nnodes::Int32, t_init, temperature)
    @inbounds x = xp[i]
    @inbounds y = yp[i]
    @inbounds z = zp[i]
    dT = 0.0
    for node in Int32(1):nnodes
        dT += heat(x, y, z, nd, node)
    end
    @inbounds temperature[i] = t_init + dT
    return nothing
end

# snapshot_phi_z: one snapshot at the four z points sharing x and y
@inline function snapshot_phi_z(x, y, z::NTuple{4,Float64}, nd, n)
    @inbounds dx = x - nd.xb[n]
    @inbounds dy = y - nd.yb[n]
    @inbounds xy = (dx * dx * nd.phix[n]) + (dy * dy * nd.phiy[n])
    @inbounds zb = nd.zb[n]
    @inbounds phiz = nd.phiz[n]
    @inbounds expmod = nd.expmod[n]
    return ntuple(Val(ZPOINTS)) do t
        dz = z[t] - zb
        exponent = -3.0 * (xy + (dz * dz * phiz)) + expmod
        exponent < EXP_ROUNDS_TO_ZERO ? 0.0 : exp(exponent)
    end
end

# dT[t] += dtau0 * phi0[t]; dT[t] += dtau1 * phi1[t] (helpers: a reassigned
# tuple captured by an ntuple closure would be boxed)
@inline add2(dT, d0, p0, d1, p1) = ntuple(t -> (dT[t] + d0 * p0[t]) + d1 * p1[t], Val(ZPOINTS))
@inline add1(dT, d0, p0) = ntuple(t -> dT[t] + d0 * p0[t], Val(ZPOINTS))

# dense_temperature_ztile: four consecutive z points per work item, two nodes per step
function ztile_kernel(i, xp, yp, zp, nd, nnodes::Int32, nz::Int32, t_init, temperature)
    ntiles = nz ÷ Int32(ZPOINTS)
    id = (i - 1) % Int32
    row = id ÷ ntiles
    tile = id - row * ntiles
    p0 = row * nz + tile * Int32(ZPOINTS)
    @inbounds x = xp[p0+1]
    @inbounds y = yp[p0+1]
    z = ntuple(t -> @inbounds(zp[p0+t]), Val(ZPOINTS))
    dT = ntuple(_ -> 0.0, Val(ZPOINTS))
    node = Int32(0)
    while node + Int32(1) < nnodes
        phi0 = snapshot_phi_z(x, y, z, nd, node + Int32(1))
        phi1 = snapshot_phi_z(x, y, z, nd, node + Int32(2))
        @inbounds dtau0 = nd.dtau[node+1]
        @inbounds dtau1 = nd.dtau[node+2]
        dT = add2(dT, dtau0, phi0, dtau1, phi1)
        node += Int32(2)
    end
    if node < nnodes
        phi = snapshot_phi_z(x, y, z, nd, node + Int32(1))
        @inbounds w = nd.dtau[node+1]
        dT = add1(dT, w, phi)
    end
    for t in 1:ZPOINTS
        @inbounds temperature[p0+t] = t_init + dT[t]
    end
    return nothing
end

# dense_temperature_ztile_tail: one work item per depth past the last full group
function tail_kernel(i, xp, yp, zp, nd, nnodes::Int32, nz::Int32, t_init, temperature)
    nrem = nz % Int32(ZPOINTS)
    id = (i - 1) % Int32
    row = id ÷ nrem
    k = nz - nrem + (id - row * nrem)
    p = row * nz + k + Int32(1)
    @inbounds x = xp[p]
    @inbounds y = yp[p]
    @inbounds z = zp[p]
    dT = 0.0
    node = Int32(0)
    while node + Int32(1) < nnodes
        dT += heat(x, y, z, nd, node + Int32(1))
        dT += heat(x, y, z, nd, node + Int32(2))
        node += Int32(2)
    end
    if node < nnodes
        dT += heat(x, y, z, nd, node + Int32(1))
    end
    @inbounds temperature[p] = t_init + dT
    return nothing
end

# ---- host setup (condor_host.hpp) ----
function build_scan(nnodes)
    kPi = 3.14159265358979323846
    kXmin, kXmax = 0.0, 2.0e-3
    kAx, kAy, kAz = 80.0e-6, 60.0e-6, 40.0e-6
    kDiffusivity = 5.0e-6
    kHistory = 4.0e-3
    kHeatScale = 2.0e7
    xb, yb, zb, phix, phiy, phiz, dtau, expmod = (zeros(nnodes) for _ in 1:8)
    for node in 0:nnodes-1
        s = nnodes == 1 ? 0.5 : Float64(node) / Float64(nnodes - 1)
        n = node + 1
        xb[n] = kXmin + s * (kXmax - kXmin)
        yb[n] = 20.0e-6 * sin(2.0 * kPi * s)
        zb[n] = 0.0
        tau = (1.0 - s) * kHistory
        ct = 12.0 * kDiffusivity * tau
        phix[n] = 1.0 / (kAx * kAx + ct)
        phiy[n] = 1.0 / (kAy * kAy + ct)
        phiz[n] = 1.0 / (kAz * kAz + ct)
        dtau[n] = (kHistory / Float64(nnodes)) * (0.85 + 0.15 * cos(8.0 * s))
        qmod = kHeatScale * (0.95 + 0.05 * sin(6.0 * s))
        phi_product = phix[n] * phiy[n] * phiz[n]
        expmod[n] = 0.5 * log(qmod * qmod * phi_product)
    end
    return (; xb, yb, zb, phix, phiy, phiz, dtau, expmod)
end

function build_grid(nx, ny, nz)
    kXmin, kXmax = 0.0, 2.0e-3
    kYmin, kYmax = -0.5e-3, 0.5e-3
    kZmin, kZmax = -0.4e-3, 0.0
    xmin = nx == 1 ? kXmax : kXmin
    ymin = ny == 1 ? kYmax : kYmin
    zmin = nz == 1 ? kZmax : kZmin
    xres = nx == 1 ? 0.0 : (kXmax - kXmin) / Float64(nx - 1)
    yres = ny == 1 ? 0.0 : (kYmax - kYmin) / Float64(ny - 1)
    zres = nz == 1 ? 0.0 : (kZmax - kZmin) / Float64(nz - 1)
    np = nx * ny * nz
    xp, yp, zp = zeros(np), zeros(np), zeros(np)
    for i in 0:nx-1, j in 0:ny-1, k in 0:nz-1
        p = i * (ny * nz) + j * nz + k + 1
        xp[p] = xmin + Float64(i) * xres
        yp[p] = ymin + Float64(j) * yres
        zp[p] = zmin + Float64(k) * zres
    end
    return (; nx, ny, nz, xmin, xmax = kXmax, ymin, ymax = kYmax, zmin, zmax = kZmax,
            xres, yres, zres, xp, yp, zp)
end

# condor_reference::temperature (host, Condor's T_host order)
function reference_temperature(nodes, grid, t_init, p)
    i = p ÷ (grid.ny * grid.nz)
    j = (p ÷ grid.nz) % grid.ny
    k = p % grid.nz
    x0 = grid.nx == 1 ? grid.xmax : grid.xmin
    y0 = grid.ny == 1 ? grid.ymax : grid.ymin
    z0 = grid.nz == 1 ? grid.zmax : grid.zmin
    xp = x0 + Float64(i) * grid.xres
    yp = y0 + Float64(j) * grid.yres
    zp = z0 + Float64(k) * grid.zres
    dT = 0.0
    for n in eachindex(nodes.xb)
        dx = xp - nodes.xb[n]
        dy = yp - nodes.yb[n]
        dz = zp - nodes.zb[n]
        phi = exp(-3.0 * ((dx * dx * nodes.phix[n]) + (dy * dy * nodes.phiy[n]) +
                          (dz * dz * nodes.phiz[n])) + nodes.expmod[n])
        dT += nodes.dtau[n] * phi
    end
    return t_init + dT
end

# The reference does not depend on the kernel: compute it once, in parallel.
function reference_field(nodes, grid, t_init)
    np = grid.nx * grid.ny * grid.nz
    ref = Vector{Float64}(undef, np)
    Threads.@threads for p in 0:np-1
        ref[p+1] = reference_temperature(nodes, grid, t_init, p)
    end
    return ref
end

# compare_temperature: stop at the first failing point
function compare_temperature(device_T, ref)
    max_abs = 0.0
    max_rel = 0.0
    for p in eachindex(ref)
        abs_err = abs(device_T[p] - ref[p])
        rel_err = abs_err / max(abs(ref[p]), 1.0)
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        if !(abs_err <= ABS_TOL || rel_err <= REL_TOL)
            return false, max_abs, max_rel
        end
    end
    return true, max_abs, max_rel
end

function usage()
    println(stderr, "usage: $(PROGRAM_FILE) [--nx N] [--ny N] [--nz N] [--nodes N] [--iters N] [--warmup N] [--block N]")
end

function parse_int(text, name, allow_zero)
    v = tryparse(Int, text)
    if v === nothing || v < 0 || v > typemax(Int32) || (!allow_zero && v == 0)
        println(stderr, "invalid $name: $text")
        exit(1)
    end
    return v
end

function parse_options(args)
    cfg = Dict("--nx" => 64, "--ny" => 64, "--nz" => 64, "--nodes" => 512,
               "--iters" => 10, "--warmup" => 2, "--block" => 128)
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--help"
            usage()
            exit(0)
        elseif haskey(cfg, a)
            if i + 1 > length(args)
                println(stderr, "missing value for $a")
                usage()
                exit(1)
            end
            cfg[a] = parse_int(args[i+1], a, a == "--warmup")
            i += 2
        else
            println(stderr, "unknown argument: $a")
            usage()
            exit(1)
        end
    end
    kMaxPoints = 2000000000
    nx, ny, nz = cfg["--nx"], cfg["--ny"], cfg["--nz"]
    if nx > kMaxPoints || ny > kMaxPoints || nz > kMaxPoints || ny > kMaxPoints ÷ nx ||
       nz > kMaxPoints ÷ (nx * ny)
        println(stderr, "grid is too large")
        exit(1)
    end
    if cfg["--nodes"] > typemax(Int32) - 128
        println(stderr, "node count is too large")
        exit(1)
    end
    return cfg
end

function run(cfg)
    nx, ny, nz = cfg["--nx"], cfg["--ny"], cfg["--nz"]
    nnodes, iters, warmup, block = cfg["--nodes"], cfg["--iters"], cfg["--warmup"], cfg["--block"]
    nodes = build_scan(nnodes)
    grid = build_grid(nx, ny, nz)
    npoints = nx * ny * nz

    xp, yp, zp = JACC.array(grid.xp), JACC.array(grid.yp), JACC.array(grid.zp)
    nd = map(JACC.array, nodes)
    temperature = JACC.array(Float64, npoints)
    np32, nn32, nz32 = Int32(npoints), Int32(nnodes), Int32(nz)

    warps_per_block = block ÷ 32
    warp_grid = cld(npoints, warps_per_block)
    z_rows = nx * ny
    ztile_work = z_rows * (nz ÷ ZPOINTS)
    tail_work = z_rows * (nz % ZPOINTS)

    launch_warp() = JACC.parallel_for(range = warp_grid * block, f = team_kernel,
                                      args = (xp, yp, zp, nd, np32, nn32, T_INIT, temperature),
                                      sync = false, threads = block, shmem_size = 1024 * sizeof(Float64))
    launch_point() = JACC.parallel_for(range = npoints, f = point_kernel,
                                       args = (xp, yp, zp, nd, nn32, T_INIT, temperature),
                                       sync = false, threads = block, shmem_size = 0)
    function launch_ztile()
        if ztile_work > 0
            JACC.parallel_for(range = ztile_work, f = ztile_kernel,
                              args = (xp, yp, zp, nd, nn32, nz32, T_INIT, temperature),
                              sync = false, threads = block, shmem_size = 0)
        end
        if tail_work > 0
            JACC.parallel_for(range = tail_work, f = tail_kernel,
                              args = (xp, yp, zp, nd, nn32, nz32, T_INIT, temperature),
                              sync = false, threads = block, shmem_size = 0)
        end
    end

    ref = reference_field(nodes, grid, T_INIT)
    host_T = Vector{Float64}(undef, npoints)
    function check(launch_kernel)
        launch_kernel()
        copyto!(host_T, 1, temperature, 1, npoints)
        return compare_temperature(host_T, ref)
    end
    function average_ms(launch_kernel)
        launch_kernel()   # JIT warm-up (also when --warmup 0)
        for _ in 1:warmup
            launch_kernel()
        end
        ns = elapsed_ns() do
            for _ in 1:iters
                launch_kernel()
            end
        end
        return ns * 1e-6 / iters
    end

    warp_pass, warp_abs, warp_rel = check(launch_warp)
    point_pass, point_abs, point_rel = check(launch_point)
    ztile_pass, ztile_abs, ztile_rel = check(launch_ztile)

    println("device: JACC $(JACC.backend) backend")
    @printf("grid: %d x %d x %d (%d points)  nodes: %d  block: %d\n", nx, ny, nz, npoints, nnodes, block)
    @printf("warmup: %d  iters: %d\n", warmup, iters)
    @printf("warp max abs error: %.3e  max rel error: %.3e\n", warp_abs, warp_rel)
    @printf("warp-agnostic max abs error: %.3e  max rel error: %.3e\n", point_abs, point_rel)
    @printf("z-tile max abs error: %.3e  max rel error: %.3e\n", ztile_abs, ztile_rel)
    if !warp_pass || !point_pass || !ztile_pass
        println("FAIL")
        return 1
    end
    @printf("Average kernel time (warp): %.4f ms\n", average_ms(launch_warp))
    @printf("Average kernel time (warp-agnostic): %.4f ms\n", average_ms(launch_point))
    @printf("Average kernel time (z-tile): %.4f ms\n", average_ms(launch_ztile))
    println("PASS")
    return 0
end

function main(args)
    cfg = parse_options(args)
    b = cfg["--block"]
    if b < 32 || b > 1024 || b % 32 != 0
        println(stderr, "--block must be a multiple of 32 in [32, 1024]")
        exit(1)
    end
    exit(run(cfg))
end

main(ARGS)
