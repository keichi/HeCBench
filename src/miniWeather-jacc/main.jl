# miniWeather: dry, stratified, compressible, non-hydrostatic fluid flow
# (rising thermal), dimensionally split 3-stage Runge-Kutta.
# Ported from miniWeather-cuda (CMake defines NX=400 NZ=200 SIM_TIME=600
# DATA_SPEC=DATA_SPEC_THERMAL). Single MPI rank: the x halo exchange with
# itself is a host copy. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const pi_ = 3.14159265358979323846264338327
const grav = 9.8
const cp = 1004.0
const cv = 717.0
const rd = 287.0
const p0 = 1.e5
const C0 = 27.5629410929725921310572974482
const gamm = 1.40027894002789400278940027894
const xlen = 2.e4
const zlen = 1.e4
const hv_beta = 0.25
const cfl = 1.50
const max_speed = 450.0
const hs = Int32(2)
const sten_size = Int32(4)

const NUM_VARS = Int32(4)
const ID_DENS = Int32(0)
const ID_UMOM = Int32(1)
const ID_WMOM = Int32(2)
const ID_RHOT = Int32(3)
const DIR_X = 1
const DIR_Z = 2
const DATA_SPEC_COLLISION = 1
const DATA_SPEC_THERMAL = 2
const DATA_SPEC_MOUNTAIN = 3
const DATA_SPEC_TURBULENCE = 4
const DATA_SPEC_DENSITY_CURRENT = 5
const DATA_SPEC_INJECTION = 6

const NX = 400
const NZ = 200
const SIM_TIME = 600
const DATA_SPEC = DATA_SPEC_THERMAL

const nqpoints = 3
const qpoints = (0.112701665379258311482073460022E0, 0.500000000000000000000000000000E0, 0.887298334620741688517926539980E0)
const qweights = (0.277777777777777777777777777779E0, 0.444444444444444444444444444444E0, 0.277777777777777777777777777779E0)

# host math through glibc, as the original's initialisation
cpow(x, y) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)
cexp(x) = ccall((:exp, "libm.so.6"), Float64, (Float64,), x)
ccos(x) = ccall((:cos, "libm.so.6"), Float64, (Float64,), x)

# ---------------------------------------------------------------------------
# Kernels (one work item per CUDA thread inside the bounds; i fastest)

@inline function interp(state, base, step)
    @inbounds s0 = state[base + 1]
    @inbounds s1 = state[base + step + 1]
    @inbounds s2 = state[base + 2step + 1]
    @inbounds s3 = state[base + 3step + 1]
    val = -s0 / 12 + 7 * s1 / 12 + 7 * s2 / 12 - s3 / 12
    d3 = -s0 + 3 * s1 - 3 * s2 + s3
    return val, d3
end

@inline function compute_flux_x(idx, state, flux, hy_dens_cell, hy_dens_theta_cell, hv_coef, nx::Int32, nz::Int32)
    k, i = divrem((idx - 1) % Int32, nx + Int32(1))
    vs = ntuple(Val(4)) do l
        ll = Int32(l - 1)
        interp(state, ll * (nz + 2hs) * (nx + 2hs) + (k + hs) * (nx + 2hs) + i, Int32(1))
    end
    @inbounds r = vs[1][1] + hy_dens_cell[k + hs + 1]
    u = vs[2][1] / r
    w = vs[3][1] / r
    @inbounds t = (vs[4][1] + hy_dens_theta_cell[k + hs + 1]) / r
    p = C0 * (r * t)^gamm
    f = (nz + Int32(1)) * (nx + Int32(1))
    o = k * (nx + Int32(1)) + i + 1
    @inbounds begin
        flux[ID_DENS * f + o] = r * u - hv_coef * vs[1][2]
        flux[ID_UMOM * f + o] = r * u * u + p - hv_coef * vs[2][2]
        flux[ID_WMOM * f + o] = r * u * w - hv_coef * vs[3][2]
        flux[ID_RHOT * f + o] = r * u * t - hv_coef * vs[4][2]
    end
    return nothing
end

@inline function compute_tend_x(idx, flux, tend, nx::Int32, nz::Int32, dx::Int32)
    i0 = (idx - 1) % Int32
    ll, r = divrem(i0, nz * nx)
    k, i = divrem(r, nx)
    indf1 = ll * (nz + Int32(1)) * (nx + Int32(1)) + k * (nx + Int32(1)) + i
    @inbounds tend[i0 + 1] = -(flux[indf1 + 2] - flux[indf1 + 1]) / dx
    return nothing
end

@inline function compute_flux_z(idx, state, flux, hy_dens_int, hy_pressure_int, hy_dens_theta_int,
                                hv_coef, nx::Int32, nz::Int32)
    k, i = divrem((idx - 1) % Int32, nx)
    vs = ntuple(Val(4)) do l
        ll = Int32(l - 1)
        interp(state, ll * (nz + 2hs) * (nx + 2hs) + k * (nx + 2hs) + i + hs, nx + 2hs)
    end
    @inbounds r = vs[1][1] + hy_dens_int[k + 1]
    u = vs[2][1] / r
    w = vs[3][1] / r
    @inbounds t = (vs[4][1] + hy_dens_theta_int[k + 1]) / r
    @inbounds p = C0 * (r * t)^gamm - hy_pressure_int[k + 1]
    d3_dens = vs[1][2]
    if k == 0 || k == nz
        w = 0.0
        d3_dens = 0.0
    end
    f = (nz + Int32(1)) * (nx + Int32(1))
    o = k * (nx + Int32(1)) + i + 1
    @inbounds begin
        flux[ID_DENS * f + o] = r * w - hv_coef * d3_dens
        flux[ID_UMOM * f + o] = r * w * u - hv_coef * vs[2][2]
        flux[ID_WMOM * f + o] = r * w * w + p - hv_coef * vs[3][2]
        flux[ID_RHOT * f + o] = r * w * t - hv_coef * vs[4][2]
    end
    return nothing
end

@inline function compute_tend_z(idx, state, flux, tend, nx::Int32, nz::Int32, dz::Int32)
    i0 = (idx - 1) % Int32
    ll, r = divrem(i0, nz * nx)
    k, i = divrem(r, nx)
    indf1 = ll * (nz + Int32(1)) * (nx + Int32(1)) + k * (nx + Int32(1)) + i
    indf2 = indf1 + nx + Int32(1)
    @inbounds t = -(flux[indf2 + 1] - flux[indf1 + 1]) / dz
    if ll == ID_WMOM
        inds = ID_DENS * (nz + 2hs) * (nx + 2hs) + (k + hs) * (nx + 2hs) + i + hs
        @inbounds t = t - state[inds + 1] * grav
    end
    @inbounds tend[i0 + 1] = t
    return nothing
end

@inline function pack_send_buf(idx, state, sendbuf_l, sendbuf_r, nx::Int32, nz::Int32)
    i0 = (idx - 1) % Int32
    ll, r = divrem(i0, nz * hs)
    k, s = divrem(r, hs)
    b = ll * (nz + 2hs) * (nx + 2hs) + (k + hs) * (nx + 2hs)
    @inbounds sendbuf_l[i0 + 1] = state[b + hs + s + 1]
    @inbounds sendbuf_r[i0 + 1] = state[b + nx + s + 1]
    return nothing
end

@inline function unpack_recv_buf(idx, state, recvbuf_l, recvbuf_r, nx::Int32, nz::Int32)
    i0 = (idx - 1) % Int32
    ll, r = divrem(i0, nz * hs)
    k, s = divrem(r, hs)
    b = ll * (nz + 2hs) * (nx + 2hs) + (k + hs) * (nx + 2hs)
    @inbounds state[b + s + 1] = recvbuf_l[i0 + 1]
    @inbounds state[b + nx + hs + s + 1] = recvbuf_r[i0 + 1]
    return nothing
end

@inline function update_state_x(idx, state, hy_dens_cell, hy_dens_theta_cell, nx::Int32, nz::Int32,
                                k_beg::Int32, dz)
    k, i = divrem((idx - 1) % Int32, hs)
    z = (k_beg + k + 0.5) * dz
    if abs(z - 3 * zlen / 4) <= zlen / 16
        b = (k + hs) * (nx + 2hs) + i + 1
        n = (nz + 2hs) * (nx + 2hs)
        @inbounds begin
            state[ID_UMOM * n + b] = (state[ID_DENS * n + b] + hy_dens_cell[k + hs + 1]) * 50.0
            state[ID_RHOT * n + b] = (state[ID_DENS * n + b] + hy_dens_cell[k + hs + 1]) * 298.0 -
                                     hy_dens_theta_cell[k + hs + 1]
        end
    end
    return nothing
end

@inline function update_state_z(idx, state, data_spec_int::Int32, i_beg::Int32, nx::Int32, nz::Int32,
                                dx, mnt_width)
    ll, i = divrem((idx - 1) % Int32, nx + 2hs)
    n = (nz + 2hs) * (nx + 2hs)
    row(kk) = ll * n + kk * (nx + 2hs) + i + 1
    @inbounds if ll == ID_WMOM
        state[row(Int32(0))] = 0.0
        state[row(Int32(1))] = 0.0
        state[row(nz + hs)] = 0.0
        state[row(nz + hs + Int32(1))] = 0.0
        if data_spec_int == DATA_SPEC_MOUNTAIN
            x = (i_beg + i - hs + 0.5) * dx
            if abs(x - xlen / 4) < mnt_width
                xloc = (x - (xlen / 4)) / mnt_width
                mnt_deriv = -pi_ * cos(pi_ * xloc / 2) * sin(pi_ * xloc / 2) * 10 / dx
                u = state[ID_UMOM * n + hs * (nx + 2hs) + i + 1]
                state[ID_WMOM * n + i + 1] = mnt_deriv * u
                state[ID_WMOM * n + (nx + 2hs) + i + 1] = mnt_deriv * u
            end
        end
    else
        state[row(Int32(0))] = state[row(hs)]
        state[row(Int32(1))] = state[row(hs)]
        state[row(nz + hs)] = state[row(nz + hs - Int32(1))]
        state[row(nz + hs + Int32(1))] = state[row(nz + hs - Int32(1))]
    end
    return nothing
end

@inline function acc_mass_te(idx, mass, te, state, hy_dens_cell, hy_dens_theta_cell, nx::Int32, nz::Int32, dx, dz)
    k, i = divrem((idx - 1) % Int32, nx)
    n = (nz + 2hs) * (nx + 2hs)
    b = (k + hs) * (nx + 2hs) + i + hs + 1
    @inbounds r = state[ID_DENS * n + b] + hy_dens_cell[hs + k + 1]
    @inbounds u = state[ID_UMOM * n + b] / r
    @inbounds w = state[ID_WMOM * n + b] / r
    @inbounds th = (state[ID_RHOT * n + b] + hy_dens_theta_cell[hs + k + 1]) / r
    p = C0 * (r * th)^gamm
    t = th / (p0 / p)^(rd / cp)
    ke = r * (u * u + w * w)
    ie = r * cv * t
    @inbounds JACC.@atomic :monotonic mass[1] += r * dx * dz
    @inbounds JACC.@atomic :monotonic te[1] += (ke + ie) * dx * dz
    return nothing
end

@inline function update_fluid_state(idx, state_init, state_out, tend, nx::Int32, nz::Int32, dt)
    i0 = (idx - 1) % Int32
    ll, r = divrem(i0, nz * nx)
    k, i = divrem(r, nx)
    inds = ll * (nz + 2hs) * (nx + 2hs) + (k + hs) * (nx + 2hs) + i + hs + 1
    @inbounds state_out[inds] = state_init[inds] + dt * tend[i0 + 1]
    return nothing
end

# ---------------------------------------------------------------------------
# Host

struct Model{A}
    nx::Int32
    nz::Int32
    i_beg::Int32
    k_beg::Int32
    dx::Float64
    dz::Float64
    data_spec_int::Int32
    d_hy_dens_cell::A
    d_hy_dens_theta_cell::A
    d_hy_dens_int::A
    d_hy_dens_theta_int::A
    d_hy_pressure_int::A
    d_flux::A
    d_tend::A
    d_sendbuf_l::A
    d_sendbuf_r::A
    d_recvbuf_l::A
    d_recvbuf_r::A
    sendbuf_l::Vector{Float64}
    sendbuf_r::Vector{Float64}
end

launch(n, f, args...) = JACC.parallel_for(range = Int(n), f = f, args = args, sync = false, shmem_size = 0)

function set_halo_values_x(m::Model, d_state)
    nx, nz = m.nx, m.nz
    nb = Int(hs * nz * NUM_VARS)
    launch(nb, pack_send_buf, d_state, m.d_sendbuf_l, m.d_sendbuf_r, nx, nz)
    copyto!(m.sendbuf_l, 1, m.d_sendbuf_l, 1, nb)
    copyto!(m.sendbuf_r, 1, m.d_sendbuf_r, 1, nb)
    # MPI with one rank: left = right = self; sendbuf_l arrives in recvbuf_r
    copyto!(m.d_recvbuf_l, 1, m.sendbuf_r, 1, nb)
    copyto!(m.d_recvbuf_r, 1, m.sendbuf_l, 1, nb)
    launch(nb, unpack_recv_buf, d_state, m.d_recvbuf_l, m.d_recvbuf_r, nx, nz)
    if m.data_spec_int == DATA_SPEC_INJECTION   # myrank == 0
        launch(hs * nz, update_state_x, d_state, m.d_hy_dens_cell, m.d_hy_dens_theta_cell, nx, nz, m.k_beg, m.dz)
    end
end

function set_halo_values_z(m::Model, d_state)
    mnt_width = xlen / 8
    launch((m.nx + 2hs) * NUM_VARS, update_state_z, d_state, m.data_spec_int, m.i_beg, m.nx, m.nz, m.dx, mnt_width)
end

function compute_tendencies_x(m::Model, d_state, dt_glob)
    hv_coef = -hv_beta * m.dx / (16 * dt_glob)
    launch((m.nx + 1) * m.nz, compute_flux_x, d_state, m.d_flux, m.d_hy_dens_cell, m.d_hy_dens_theta_cell,
           hv_coef, m.nx, m.nz)
    launch(NUM_VARS * m.nz * m.nx, compute_tend_x, m.d_flux, m.d_tend, m.nx, m.nz, unsafe_trunc(Int32, m.dx))
end

function compute_tendencies_z(m::Model, d_state, dt_glob)
    hv_coef = -hv_beta * m.dz / (16 * dt_glob)
    launch(m.nx * (m.nz + 1), compute_flux_z, d_state, m.d_flux, m.d_hy_dens_int, m.d_hy_pressure_int,
           m.d_hy_dens_theta_int, hv_coef, m.nx, m.nz)
    launch(NUM_VARS * m.nz * m.nx, compute_tend_z, d_state, m.d_flux, m.d_tend, m.nx, m.nz, unsafe_trunc(Int32, m.dz))
end

function semi_discrete_step(m::Model, dt, dt_glob, dir, d_state_init, d_state_forcing, d_state_out)
    if dir == DIR_X
        set_halo_values_x(m, d_state_forcing)
        compute_tendencies_x(m, d_state_forcing, dt_glob)
    elseif dir == DIR_Z
        set_halo_values_z(m, d_state_forcing)
        compute_tendencies_z(m, d_state_forcing, dt_glob)
    end
    launch(NUM_VARS * m.nz * m.nx, update_fluid_state, d_state_init, d_state_out, m.d_tend, m.nx, m.nz, dt)
end

# dt: this step's; the tendencies' hyperviscosity uses the same global dt
function perform_timestep(m::Model, d_state, d_state_tmp, dt, direction_switch)
    if direction_switch
        semi_discrete_step(m, dt / 3, dt, DIR_X, d_state, d_state, d_state_tmp)
        semi_discrete_step(m, dt / 2, dt, DIR_X, d_state, d_state_tmp, d_state_tmp)
        semi_discrete_step(m, dt / 1, dt, DIR_X, d_state, d_state_tmp, d_state)
        semi_discrete_step(m, dt / 3, dt, DIR_Z, d_state, d_state, d_state_tmp)
        semi_discrete_step(m, dt / 2, dt, DIR_Z, d_state, d_state_tmp, d_state_tmp)
        semi_discrete_step(m, dt / 1, dt, DIR_Z, d_state, d_state_tmp, d_state)
    else
        semi_discrete_step(m, dt / 3, dt, DIR_Z, d_state, d_state, d_state_tmp)
        semi_discrete_step(m, dt / 2, dt, DIR_Z, d_state, d_state_tmp, d_state_tmp)
        semi_discrete_step(m, dt / 1, dt, DIR_Z, d_state, d_state_tmp, d_state)
        semi_discrete_step(m, dt / 3, dt, DIR_X, d_state, d_state, d_state_tmp)
        semi_discrete_step(m, dt / 2, dt, DIR_X, d_state, d_state_tmp, d_state_tmp)
        semi_discrete_step(m, dt / 1, dt, DIR_X, d_state, d_state_tmp, d_state)
    end
    return !direction_switch
end

function time_loop(m::Model, d_state, d_state_tmp, dt, etime, sim_time)
    direction_switch = true
    while etime < sim_time
        # If the time step leads to exceeding the simulation time, shorten it for the last step
        if etime + dt > sim_time
            dt = sim_time - etime
        end
        direction_switch = perform_timestep(m, d_state, d_state_tmp, dt, direction_switch)
        etime = etime + dt
    end
end

function reductions(m::Model, d_state)
    d_mass = JACC.zeros(Float64, 1)
    d_te = JACC.zeros(Float64, 1)
    launch(m.nx * m.nz, acc_mass_te, d_mass, d_te, d_state, m.d_hy_dens_cell, m.d_hy_dens_theta_cell,
           m.nx, m.nz, m.dx, m.dz)
    mass = Array(d_mass)[1]
    te = Array(d_te)[1]
    finalize(d_mass)
    finalize(d_te)
    return mass, te
end

# --- initial conditions (host, as the original)
function hydro_const_theta(z)
    theta0 = 300.0
    exner0 = 1.0
    t = theta0
    exner = exner0 - grav * z / (cp * theta0)
    p = p0 * cpow(exner, (cp / rd))
    rt = cpow((p / C0), (1.0 / gamm))
    return rt / t, t
end

function hydro_const_bvfreq(z, bv_freq0)
    theta0 = 300.0
    exner0 = 1.0
    t = theta0 * cexp(bv_freq0 * bv_freq0 / grav * z)
    exner = exner0 - grav * grav / (cp * bv_freq0 * bv_freq0) * (t - theta0) / (t * theta0)
    p = p0 * cpow(exner, (cp / rd))
    rt = cpow((p / C0), (1.0 / gamm))
    return rt / t, t
end

function sample_ellipse_cosine(x, z, amp, x0, z0, xrad, zrad)
    dist = sqrt(((x - x0) / xrad) * ((x - x0) / xrad) + ((z - z0) / zrad) * ((z - z0) / zrad)) * pi_ / 2.0
    return dist <= pi_ / 2.0 ? amp * cpow(ccos(dist), 2.0) : 0.0
end

# returns r, u, w, t, hr, ht
function init_point(spec, x, z)
    if spec == DATA_SPEC_MOUNTAIN
        hr, ht = hydro_const_bvfreq(z, 0.02)
        return 0.0, 15.0, 0.0, 0.0, hr, ht
    end
    hr, ht = hydro_const_theta(z)
    t = 0.0
    if spec == DATA_SPEC_COLLISION
        t = t + sample_ellipse_cosine(x, z, 20.0, xlen / 2, 2000.0, 2000.0, 2000.0)
        t = t + sample_ellipse_cosine(x, z, -20.0, xlen / 2, 8000.0, 2000.0, 2000.0)
    elseif spec == DATA_SPEC_THERMAL
        t = t + sample_ellipse_cosine(x, z, 3.0, xlen / 2, 2000.0, 2000.0, 2000.0)
    elseif spec == DATA_SPEC_DENSITY_CURRENT
        t = t + sample_ellipse_cosine(x, z, -20.0, xlen / 2, 5000.0, 4000.0, 2000.0)
    end
    return 0.0, 0.0, 0.0, t, hr, ht
end

function main()
    nx_glob = NX
    nz_glob = NZ
    sim_time = Float64(SIM_TIME)
    spec = DATA_SPEC

    dx = xlen / nx_glob
    dz = zlen / nz_glob
    nranks, myrank = 1, 0
    nper = Float64(nx_glob) / nranks
    i_beg = round(Int, nper * myrank, RoundNearestTiesAway)
    i_end = round(Int, nper * (myrank + 1), RoundNearestTiesAway) - 1
    nx = i_end - i_beg + 1
    k_beg = 0
    nz = nz_glob

    ns = (nx + 2hs) * (nz + 2hs) * NUM_VARS
    state = zeros(Float64, ns)
    hy_dens_cell = zeros(Float64, nz + 2hs)
    hy_dens_theta_cell = zeros(Float64, nz + 2hs)
    hy_dens_int = zeros(Float64, nz + 1)
    hy_dens_theta_int = zeros(Float64, nz + 1)
    hy_pressure_int = zeros(Float64, nz + 1)

    dt = min(dx, dz) / max_speed * cfl
    etime = 0.0

    @printf("nx_glob, nz_glob: %d %d\n", nx_glob, nz_glob)
    @printf("dx,dz: %lf %lf\n", dx, dz)
    @printf("dt: %lf\n", dt)

    W = (nz + 2hs) * (nx + 2hs)
    for k in 0:(nz + 2hs - 1), i in 0:(nx + 2hs - 1)
        for kk in 1:nqpoints, ii in 1:nqpoints
            x = (i_beg + i - hs + 0.5) * dx + (qpoints[ii] - 0.5) * dx
            z = (k_beg + k - hs + 0.5) * dz + (qpoints[kk] - 0.5) * dz
            r, u, w, t, hr, ht = init_point(spec, x, z)
            o = k * (nx + 2hs) + i + 1
            state[ID_DENS * W + o] = state[ID_DENS * W + o] + r * qweights[ii] * qweights[kk]
            state[ID_UMOM * W + o] = state[ID_UMOM * W + o] + (r + hr) * u * qweights[ii] * qweights[kk]
            state[ID_WMOM * W + o] = state[ID_WMOM * W + o] + (r + hr) * w * qweights[ii] * qweights[kk]
            state[ID_RHOT * W + o] = state[ID_RHOT * W + o] + ((r + hr) * (t + ht) - hr * ht) * qweights[ii] * qweights[kk]
        end
    end
    for k in 0:(nz + 2hs - 1)
        for kk in 1:nqpoints
            z = (k_beg + k - hs + 0.5) * dz
            _, _, _, _, hr, ht = init_point(spec, 0.0, z)
            hy_dens_cell[k + 1] = hy_dens_cell[k + 1] + hr * qweights[kk]
            hy_dens_theta_cell[k + 1] = hy_dens_theta_cell[k + 1] + hr * ht * qweights[kk]
        end
    end
    for k in 0:nz
        z = (k_beg + k) * dz
        _, _, _, _, hr, ht = init_point(spec, 0.0, z)
        hy_dens_int[k + 1] = hr
        hy_dens_theta_int[k + 1] = hr * ht
        hy_pressure_int[k + 1] = C0 * cpow((hr * ht), gamm)
    end

    d_state_tmp = JACC.array(state)
    d_state = JACC.array(state)
    nb = hs * nz * NUM_VARS
    m = Model(Int32(nx), Int32(nz), Int32(i_beg), Int32(k_beg), dx, dz, Int32(spec),
              JACC.array(hy_dens_cell), JACC.array(hy_dens_theta_cell), JACC.array(hy_dens_int),
              JACC.array(hy_dens_theta_int), JACC.array(hy_pressure_int),
              JACC.array(Float64, (nz + 1) * (nx + 1) * NUM_VARS), JACC.array(Float64, nz * nx * NUM_VARS),
              JACC.array(Float64, nb), JACC.array(Float64, nb), JACC.array(Float64, nb), JACC.array(Float64, nb),
              zeros(Float64, nb), zeros(Float64, nb))

    mass0, te0 = reductions(m, d_state)

    # JIT warm-up: one time step (both directions) on scratch copies, untimed
    w_state = JACC.array(state)
    w_tmp = JACC.array(state)
    perform_timestep(m, w_state, w_tmp, dt, true)
    finalize(w_state)
    finalize(w_tmp)

    c_time = elapsed_ns(() -> time_loop(m, d_state, d_state_tmp, dt, etime, sim_time))
    @printf("Total main time step loop: %lf sec\n", c_time * 1e-9)

    mass, te = reductions(m, d_state)
    d_mass = (mass - mass0) / mass0
    d_te = (te - te0) / te0
    @printf("d_mass: %le\n", d_mass)
    @printf("d_te:   %le\n", d_te)
    ok = check_output(d_mass, d_te)
    @printf("%s\n", ok ? "PASS" : "FAIL")
    return 0
end

function check_output(d_mass, d_te)
    if isnan(d_mass)
        @printf("Mass change is NaN\n")
        return false
    end
    if abs(d_mass) > 1e-9
        @printf("Mass change magnitude is too large\n")
        return false
    end
    if isnan(d_te)
        @printf("Total energy change is NaN\n")
        return false
    end
    if d_te >= 0
        @printf("Total energy change must be negative\n")
        return false
    end
    if abs(d_te) > 4.5e-5
        @printf("Total energy change magnitude is too large\n")
        return false
    end
    return true
end

exit(main())
