# minimod: acoustic isotropic wave propagation (8th-order stencil) with PML
# boundaries. Ported from minimod-cuda.
# Usage: julia --project=../jacc-common main.jl [--grid N] [--nsteps M] [--niters K] [--warm-up] [--finalio] [--tsize T]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Constants
const _fmax = 25.0f0
const vmin = 1500.0f0
const vmax = 4500.0f0
const cfl = 0.8f0

const R = 4
const NDIM = 8

POW2(x) = x * x
# glibc's expf/logf (correctly rounded); Julia's Float32 exp differs in the last bit
# for some inputs, which shifts the checksum
expf(x::Float32) = ccall(:expf, Float32, (Float32,), x)
logf(x::Float32) = ccall(:logf, Float32, (Float32,), x)

struct Grid
    ntaperx::Int; ntapery::Int; ntaperz::Int
    ndampx::Int; ndampy::Int; ndampz::Int
    nx::Int; ny::Int; nz::Int
    ldimx::Int; ldimy::Int; ldimz::Int
    dx::Int; dy::Int; dz::Int
    x1::Int; x2::Int; x3::Int; x4::Int; x5::Int; x6::Int
    y1::Int; y2::Int; y3::Int; y4::Int; y5::Int; y6::Int
    z1::Int; z2::Int; z3::Int; z4::Int; z5::Int; z6::Int
    lx::Int; ly::Int; lz::Int
    ntx::Int; nty::Int; tsx::Int; tsy::Int
end

function init_grid(nx, ny, nz, tsx, tsy)
    dx = dy = dz = 20
    lx = ly = lz = 4
    ntaperx = ntapery = ntaperz = 3
    # extending x-dim with extra two radius just so that boundary checking can be eliminated
    ldimx = nx + 4 * lx
    ldimy = ny + 2 * ly
    # Padding the Z dimension to align on 128B
    ldimz = ((nz + 2 * lz + 31) ÷ 32) * 32
    @printf("ldimx: %d, ldimy: %d, ldimz: %d\n", ldimx, ldimy, ldimz)
    lambdamax = vmax / _fmax
    ndampx = unsafe_trunc(Int, ntaperx * lambdamax / dx)
    ndampy = unsafe_trunc(Int, ntapery * lambdamax / dy)
    ndampz = unsafe_trunc(Int, ntaperz * lambdamax / dz)
    g = Grid(ntaperx, ntapery, ntaperz, ndampx, ndampy, ndampz, nx, ny, nz,
             ldimx, ldimy, ldimz, dx, dy, dz,
             0, ndampx, ndampx, nx - ndampx, nx - ndampx, nx,
             0, ndampy, ndampy, ny - ndampy, ny - ndampy, ny,
             0, ndampz, ndampz, nz - ndampz, nz - ndampz, nz,
             lx, ly, lz, nx ÷ tsx, ny ÷ tsy, tsx, tsy)
    @printf("ndamp = %d %d %d\n", ndampx, ndampy, ndampz)
    return g
end

# Lead padding needed to align element (0,0,ndampz) on 128B cache line
function getLeadpad(g::Grid)
    align32 = (g.lz + g.ndampz) & 31
    return align32 != 0 ? 32 - align32 : 0
end

gridLen(g::Grid) = g.ldimx * g.ldimy * g.ldimz

# Grids are flat arrays with the lead padding in front: element (i, j, k)
# (0-based, may be negative down to -l) is at IDX3(...) + leadpad + 1.
@inline IDX3(i, j, k, lx, ly, lz, ldimy, ldimz) = ((i + lx) * ldimy + j + ly) * ldimz + k + lz
IDX3_grid(i, j, k, g::Grid) = IDX3(i, j, k, g.lx, g.ly, g.lz, g.ldimy, g.ldimz) + getLeadpad(g) + 1

allocateHostGrid(g::Grid) = zeros(Float32, gridLen(g) + getLeadpad(g))

function init_coef(dx::Float32)
    dx2 = dx * dx
    return (-205.0f0 / 72.0f0 / dx2, 8.0f0 / 5.0f0 / dx2, -1.0f0 / 5.0f0 / dx2,
            8.0f0 / 315.0f0 / dx2, -1.0f0 / 560.0f0 / dx2)
end

function compute_dt_sch(coefx, coefy, coefz)
    ftmp = 0.0f0
    ftmp += abs(coefx[1]) + abs(coefy[1]) + abs(coefz[1])
    for i in 2:5
        ftmp += 2.0f0 * abs(coefx[i])
        ftmp += 2.0f0 * abs(coefy[i])
        ftmp += 2.0f0 * abs(coefz[i])
    end
    return 2.0f0 * cfl / (sqrt(ftmp) * vmax)
end

function gaussian_source(nt, dt)
    sigma = 0.6f0 * _fmax
    tau = 1.0f0
    scale = 8.0f0
    source = Vector{Float32}(undef, nt)
    for it in 1:nt
        t = dt * Float32(it - 1)
        source[it] = -2.0f0 * scale * sigma *
                     (sigma - 2.0f0 * sigma * scale * POW2(sigma * t - tau)) *
                     expf(-scale * POW2(sigma * t - tau))
    end
    return source
end

# profile has dimension [i_min, i_max] (0-based in the original: index + 1 here)
function pml_profile_init!(profile, i_min, i_max, n_first, n_last, scale::Float32)
    n = i_max - i_min + 1
    shift = i_min - 1
    first_beg = 1 + shift
    first_end = n_first + shift
    last_beg = n - n_last + 1 + shift
    last_end = n + shift
    for i in i_min:i_max
        profile[i+1] = 0.0f0
    end
    tmp = scale / Float32(POW2(first_end - first_beg + 1))
    for i in 1:first_end-first_beg+1
        profile[first_end-i+1+1] = Float32(POW2(i)) * tmp
    end
    for i in 1:last_end-last_beg+1
        profile[last_beg+i-1+1] = Float32(POW2(i)) * tmp
    end
end

function pml_profile_extend!(g, eta, etax, etay, etaz, xbeg, xend, ybeg, yend, zbeg, zend)
    n_ghost = 1
    for ix in xbeg-n_ghost:xend+n_ghost, iy in ybeg-n_ghost:yend+n_ghost, iz in zbeg-n_ghost:zend+n_ghost
        eta[IDX3_grid(ix, iy, iz, g)] = etax[ix+1] + etay[iy+1] + etaz[iz+1]
    end
end

function pml_profile_extend_all!(g, eta, etax, etay, etaz, xmin, xmax, ymin, ymax,
                                 x1, x2, x5, x6, y1, y2, y3, y4, y5, y6, z1, z2, z3, z4, z5, z6)
    # Top.
    z1 != -1 && pml_profile_extend!(g, eta, etax, etay, etaz, xmin, xmax, ymin, ymax, z1, z2)
    # Bottom.
    z5 != -5 && pml_profile_extend!(g, eta, etax, etay, etaz, xmin, xmax, ymin, ymax, z5, z6)
    # Front.
    (y1 != -1 && z3 != -3) && pml_profile_extend!(g, eta, etax, etay, etaz, xmin, xmax, y1, y2, z3, z4)
    # Back.
    (y6 != -6 && z3 != -3) && pml_profile_extend!(g, eta, etax, etay, etaz, xmin, xmax, y5, y6, z3, z4)
    # Left.
    (x1 != -1 && y3 != -3 && z3 != -3) && pml_profile_extend!(g, eta, etax, etay, etaz, x1, x2, y3, y4, z3, z4)
    # Right.
    (x6 != -6 && y3 != -3 && z3 != -3) && pml_profile_extend!(g, eta, etax, etay, etaz, x5, x6, y3, y4, z3, z4)
end

function init_eta!(g::Grid, dt_sch::Float32, eta)
    # eta comes from allocateHostGrid already zeroed (the original zeroes -1..n+1)
    l1000 = logf(1000.0f0)
    param = dt_sch * 3.0f0 * vmax * l1000 / (2.0f0 * Float32(g.ndampx) * Float32(g.dx))
    etax = Vector{Float32}(undef, g.nx + 2)
    pml_profile_init!(etax, 0, g.nx + 1, g.ndampx, g.ndampx, param)
    param = dt_sch * 3.0f0 * vmax * l1000 / (2.0f0 * Float32(g.ndampy) * Float32(g.dy))
    etay = Vector{Float32}(undef, g.ny + 2)
    pml_profile_init!(etay, 0, g.ny + 1, g.ndampy, g.ndampy, param)
    param = dt_sch * 3.0f0 * vmax * l1000 / (2.0f0 * Float32(g.ndampz) * Float32(g.dz))
    etaz = Vector{Float32}(undef, g.nz + 2)
    pml_profile_init!(etaz, 0, g.nz + 1, g.ndampz, g.ndampz, param)
    pml_profile_extend_all!(g, eta, etax, etay, etaz, 1, g.nx, 1, g.ny,
                            g.x1 + 1, g.x2, g.x5 + 1, g.x6,
                            g.y1 + 1, g.y2, g.y3 + 1, g.y4, g.y5 + 1, g.y6,
                            g.z1 + 1, g.z2, g.z3 + 1, g.z4, g.z5 + 1, g.z6)
end

# ---- kernels -------------------------------------------------------------
# The original stages u in a shared-memory tile; the stencil only reads the
# star (axes) around each point, so each work item reads u from global memory.
# Index math is Int32 (the 5 grids of any size that fits in GPU memory have
# < 2^31 elements). p = (lx, ly, lz, ldimy, ldimz, leadpad + 1).

@inline function region_ijk(t, x3, y3, z3, nj, nk)
    q = (t - 1) % Int32
    ij = Core.Intrinsics.sdiv_int(q, nk)
    k = q - ij * nk
    i = Core.Intrinsics.sdiv_int(ij, nj)
    j = ij - i * nj
    return i + x3, j + y3, k + z3
end

@inline idx(i, j, k, p) = ((i + p[1]) * p[4] + j + p[2]) * p[5] + k + p[3] + p[6]

@inline function laplacian(u, i, j, k, c, p)
    @inbounds begin
        s(di, dj, dk) = u[idx(i + di, j + dj, k + dk, p)]
        # FMA order as nvcc contracts the original expression (from its SASS)
        lap = muladd(c[1], s(0, 0, 0), c[2] * (s(1, 0, 0) + s(-1, 0, 0)))
        lap = muladd(c[6], s(0, 1, 0) + s(0, -1, 0), lap)
        lap = muladd(c[10], s(0, 0, 1) + s(0, 0, -1), lap)
        lap = muladd(c[3], s(2, 0, 0) + s(-2, 0, 0), lap)
        lap = muladd(c[7], s(0, 2, 0) + s(0, -2, 0), lap)
        lap = muladd(c[11], s(0, 0, 2) + s(0, 0, -2), lap)
        lap = muladd(c[4], s(3, 0, 0) + s(-3, 0, 0), lap)
        lap = muladd(c[8], s(0, 3, 0) + s(0, -3, 0), lap)
        lap = muladd(c[12], s(0, 0, 3) + s(0, 0, -3), lap)
        lap = muladd(c[5], s(4, 0, 0) + s(-4, 0, 0), lap)
        lap = muladd(c[9], s(0, 4, 0) + s(0, -4, 0), lap)
        lap = muladd(c[13], s(0, 0, 4) + s(0, 0, -4), lap)
    end
    return lap
end

@inline function target_inner_3d_kernel(t, x3, y3, z3, nj, nk, c, p, u, v, vp)
    i, j, k = region_ijk(t, x3, y3, z3, nj, nk)
    lap = laplacian(u, i, j, k, c, p)
    n = idx(i, j, k, p)
    @inbounds v[n] = muladd(2.0f0, u[n], vp[n] * lap) - v[n]
    return nothing
end

@inline function target_pml_3d_kernel(t, x3, y3, z3, nj, nk, c, p, h, u, v, vp, phi, eta)
    i, j, k = region_ijk(t, x3, y3, z3, nj, nk)
    lap = laplacian(u, i, j, k, c, p)
    n = idx(i, j, k, p)
    @inbounds begin
        s_eta_c = eta[n]
        uc = u[n]
        v[n] = muladd(muladd(-s_eta_c, s_eta_c, muladd(s_eta_c, 2.0f0, 2.0f0)), uc,
                      muladd(vp[n], lap + phi[n], -v[n])) / muladd(2.0f0, s_eta_c, 1.0f0)
        ex = eta[idx(i + 1, j, k, p)] - eta[idx(i - 1, j, k, p)]
        ey = eta[idx(i, j + 1, k, p)] - eta[idx(i, j - 1, k, p)]
        ez = eta[idx(i, j, k + 1, p)] - eta[idx(i, j, k - 1, p)]
        ux = u[idx(i + 1, j, k, p)] - u[idx(i - 1, j, k, p)]
        uy = u[idx(i, j + 1, k, p)] - u[idx(i, j - 1, k, p)]
        uz = u[idx(i, j, k + 1, p)] - u[idx(i, j, k - 1, p)]
        sm = muladd(ez * uz, h[3], muladd(ex * ux, h[1], ey * uy * h[2]))
        phi[n] = (phi[n] - sm) / (1.0f0 + s_eta_c)
    end
    return nothing
end

@inline function kernel_add_source_kernel(t, g_u, n, source)
    @inbounds g_u[n] += source
    return nothing
end

# region [x3, x4) x [y3, y4) x [z3, z4), z fastest as in the CUDA launch
function launch!(pml, x3, x4, y3, y4, z3, z4, c, p, h, u, v, vp, phi, eta)
    ni, nj, nk = x4 - x3, y4 - y3, z4 - z3
    (ni <= 0 || nj <= 0 || nk <= 0) && return
    r = (Int32(x3), Int32(y3), Int32(z3), Int32(nj), Int32(nk), c, p)
    if pml
        JACC.parallel_for(range = ni * nj * nk, f = target_pml_3d_kernel,
                          args = (r..., h, u, v, vp, phi, eta), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = ni * nj * nk, f = target_inner_3d_kernel,
                          args = (r..., u, v, vp), sync = false, shmem_size = 0)
    end
end

function target(nsteps, g::Grid, sx, sy, sz, hdx_2, hdy_2, hdz_2, coefx, coefy, coefz,
                u, v, vp, phi, eta, source)
    d_u = JACC.zeros(Float32, length(u))
    d_v = JACC.zeros(Float32, length(u))
    d_phi = JACC.array(phi)
    d_eta = JACC.array(eta)
    d_vp = JACC.array(vp)

    xmin, xmax = 0, g.nx
    ymin, ymax = 0, g.ny
    c = (coefx[1] + coefy[1] + coefz[1], coefx[2], coefx[3], coefx[4], coefx[5],
         coefy[2], coefy[3], coefy[4], coefy[5], coefz[2], coefz[3], coefz[4], coefz[5])
    p = Int32.((g.lx, g.ly, g.lz, g.ldimy, g.ldimz, getLeadpad(g) + 1))
    h = (hdx_2, hdy_2, hdz_2)
    src_idx = IDX3_grid(sx, sy, sz, g)

    JACC.synchronize()
    start = time_ns()
    for istep in 1:nsteps
        launch!(true, xmin, xmax, ymin, ymax, g.z1, g.z2, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # front
        launch!(true, xmin, xmax, g.y1, g.y2, g.z3, g.z4, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # top
        launch!(true, g.x1, g.x2, g.y3, g.y4, g.z3, g.z4, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # left
        launch!(false, g.x3, g.x4, g.y3, g.y4, g.z3, g.z4, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)  # center
        launch!(true, g.x5, g.x6, g.y3, g.y4, g.z3, g.z4, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # right
        launch!(true, xmin, xmax, g.y5, g.y6, g.z3, g.z4, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # bottom
        launch!(true, xmin, xmax, ymin, ymax, g.z5, g.z6, c, p, h, d_u, d_v, d_vp, d_phi, d_eta)   # back
        JACC.parallel_for(range = 1, f = kernel_add_source_kernel, args = (d_v, src_idx, source[istep]),
                          sync = false, shmem_size = 0)
        d_u, d_v = d_v, d_u
    end
    JACC.synchronize()
    time_kernel = (time_ns() - start) / 1.0e9

    copyto!(u, Array(d_u))
    for a in (d_u, d_v, d_vp, d_phi, d_eta)
        finalize(a)
    end
    return time_kernel
end

function find_min_max_u(g::Grid, u)
    u_size = (g.nx + 2 * g.lx) * (g.ny + 2 * g.ly) * (g.nz + 2 * g.lz)
    lp = getLeadpad(g)
    min_val = floatmax(Float32)
    for i in 1:u_size
        min_val = min(u[lp+i], min_val)
    end
    max_val = floatmin(Float32)  # FLT_MIN, as in the original
    for i in 1:u_size
        max_val = max(u[lp+i], max_val)
    end
    return min_val, max_val
end

function write_io(g::Grid, u, istep)
    open(@sprintf("snapshot.it%u.n%d.raw", istep, g.nz), "w") do f
        for i in 0:g.nx-1, j in 0:g.ny-1
            n = IDX3_grid(i, j, 0, g)
            write(f, view(u, n:n+g.nz-1))
        end
    end
end

function main(args)
    nx = ny = nz = 100
    tsx = tsy = 10
    nsteps = 1
    niters = 1
    disable_warm_up_iter = true
    finalio = false

    isempty(args) && print("Usage:\n ./main --grid N --nsteps M --finalio\nUsing default values, no IO.\n\n")
    i = 1
    while i <= length(args)
        if args[i] == "--grid"
            i += 1
            nx = ny = nz = parse(Int, args[i])
        elseif args[i] == "--tsize"
            i += 1
            tsx = tsy = parse(Int, args[i])
            @printf("tsx, tsy = %d, %d\n", tsx, tsy)
        elseif args[i] == "--nsteps"
            i += 1
            nsteps = parse(Int, args[i])
            @printf("nsteps = %d\n", nsteps)
        elseif args[i] == "--niters"
            i += 1
            niters = parse(Int, args[i])
            @printf("niters = %d\n", niters)
        elseif args[i] == "--warm-up"
            disable_warm_up_iter = false
            print("warm up iteration is enabled\n")
        elseif args[i] == "--finalio"
            finalio = true
            print("writing final wavefile is enabled\n")
        end
        i += 1
    end

    total_kernel_time = 0.0
    total_modeling_time = 0.0
    warm_up_iter = !disable_warm_up_iter

    for iiter in 1:(disable_warm_up_iter ? niters : niters + 1)
        g = init_grid(nx, ny, nz, tsx, tsy)
        @printf("grid = %d %d %d\n", g.nx, g.ny, g.nz)
        sx, sy, sz = nx ÷ 2, ny ÷ 2, nz ÷ 2

        u = allocateHostGrid(g)
        phi = allocateHostGrid(g)
        eta = allocateHostGrid(g)
        vp = allocateHostGrid(g)

        coefx = init_coef(Float32(g.dx))
        coefy = init_coef(Float32(g.dy))
        coefz = init_coef(Float32(g.dz))

        dt_sch = compute_dt_sch(coefx, coefy, coefz)
        # Init vp and phi (phi is already zero)
        vp_all = POW2(2000.0f0 * dt_sch)
        for i in 0:nx-1, j in 0:ny-1, k in 0:nz-1
            vp[IDX3_grid(i, j, k, g)] = vp_all
        end
        source = gaussian_source(nsteps, dt_sch)
        # Init PML
        init_eta!(g, dt_sch, eta)

        hdx_2 = 1.0f0 / (4.0f0 * Float32(POW2(g.dx)))
        hdy_2 = 1.0f0 / (4.0f0 * Float32(POW2(g.dy)))
        hdz_2 = 1.0f0 / (4.0f0 * Float32(POW2(g.dz)))

        start_m = time_ns()
        kernel_time = target(nsteps, g, sx, sy, sz, hdx_2, hdy_2, hdz_2, coefx, coefy, coefz,
                             u, nothing, vp, phi, eta, source)
        warm_up_iter && (kernel_time = 0.0)
        end_m = time_ns()
        if !warm_up_iter
            total_modeling_time += (end_m - start_m) / 1.0e9
            total_kernel_time += kernel_time
        end

        min_u, max_u = find_min_max_u(g, u)
        @printf("Checksum: min_u,  max_u = %f, %f\n", min_u, max_u)

        finalio && write_io(g, u, nsteps)
        warm_up_iter = false
        GC.gc()
    end

    @printf("Average kernel time per iteration: %g s\n", total_kernel_time / niters)
    @printf("Average modeling time per iteration: %g s\n", total_modeling_time / niters)
    return 0
end

exit(main(ARGS))
