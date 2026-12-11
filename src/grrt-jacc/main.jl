# grrt: general-relativistic ray tracing (Odyssey): disk redshift image (task1)
# and thermal synchrotron luminosity image (task2) around a Kerr black hole.
# Ported from grrt-cuda. Usage: julia --project=../jacc-common main.jl
# Writes Output_task1.txt and Output_task2.txt like the original.
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @ntuple
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N = 6
const PI = 3.14159265
const C_c = 2.99792458e+10
const C_rgeo = 1.4774e+05
const C_h = 6.6260755e-27
const C_kB = 1.380658e-16
const C_e = 4.8032068e-10
const C_me = 9.1093897e-28
const C_mp = 1.6726231e-24
const C_Jansky = 1e-23
const C_pc = 3.086e18
const C_sgrA_mbh = 4.3e6
const C_sgrA_d = 8500
const IMAGE_SIZE = 1024

# C sqrt: NaN for negative input (Julia's sqrt throws DomainError, also in kernels)
@inline csqrt(x::Float64) = Base.Math.sqrt_llvm(x)

# VariablesIn: A, INCLINATION, SIZE, freq_obs are kernel arguments.
# Variables[] (per ray) is the NamedTuple V: r0, theta0, a2, Rhor, Rmstable, L, kappa.

@inline function geodesic(V, A, y)
    r = y[1]; theta = y[2]; pr = y[5]; ptheta = y[6]
    a2 = V.a2; L = V.L; kappa = V.kappa
    r2 = r * r
    twor = 2.0 * r
    sintheta = sin(theta)
    costheta = cos(theta)
    cos2 = costheta * costheta
    sin2 = sintheta * sintheta
    sigma = r2 + a2 * cos2
    delta = r2 - twor + a2
    sd = sigma * delta
    siginv = 1.0 / sigma
    bot = 1.0 / sd
    # avoid problems near the axis
    if sintheta < 1e-8
        sintheta = 1e-8
        sin2 = 1e-16
    end
    return (-pr * delta * siginv,
            -ptheta * siginv,
            -(twor * A + (sigma - twor) * L / sin2) * bot,
            -(1.0 + (twor * (r2 + a2) - twor * A * L) * bot),
            -(((r - 1.0) * (-kappa) + twor * (r2 + a2) - 2.0 * A * L) * bot - 2.0 * pr * pr * (r - 1.0) * siginv),
            -sintheta * costheta * (L * L / (sin2 * sin2) - a2) * siginv)
end

@inline function rkstep(V, A, y, dydx, h)
    hd = @ntuple 6 i -> h * dydx[i]
    ytemp1 = @ntuple 6 i -> y[i] + 0.2 * hd[i]
    ytemp2 = @ntuple 6 i -> y[i] + (3.0/40.0) * hd[i]
    ytemp3 = @ntuple 6 i -> y[i] + 0.3 * hd[i]
    ytemp4 = @ntuple 6 i -> y[i] - (11.0/54.0) * hd[i]
    ytemp5 = @ntuple 6 i -> y[i] + (1631.0/55296.0) * hd[i]
    yout = @ntuple 6 i -> y[i] + (37.0/378.0) * hd[i]
    yerr = @ntuple 6 i -> ((37.0/378.0) - (2825.0/27648.0)) * hd[i]

    ak = geodesic(V, A, ytemp1)
    yt = @ntuple 6 i -> h * ak[i]
    ytemp2 = @ntuple 6 i -> ytemp2[i] + (9.0/40.0) * yt[i]
    ytemp3 = @ntuple 6 i -> ytemp3[i] - 0.9 * yt[i]
    ytemp4 = @ntuple 6 i -> ytemp4[i] + 2.5 * yt[i]
    ytemp5 = @ntuple 6 i -> ytemp5[i] + (175.0/512.0) * yt[i]

    ak = geodesic(V, A, ytemp2)
    yt = @ntuple 6 i -> h * ak[i]
    ytemp3 = @ntuple 6 i -> ytemp3[i] + 1.2 * yt[i]
    ytemp4 = @ntuple 6 i -> ytemp4[i] - (70.0/27.0) * yt[i]
    ytemp5 = @ntuple 6 i -> ytemp5[i] + (575.0/13824.0) * yt[i]
    yout = @ntuple 6 i -> yout[i] + (250.0/621.0) * yt[i]
    yerr = @ntuple 6 i -> yerr[i] + ((250.0/621.0) - (18575.0/48384.0)) * yt[i]

    ak = geodesic(V, A, ytemp3)
    yt = @ntuple 6 i -> h * ak[i]
    ytemp4 = @ntuple 6 i -> ytemp4[i] + (35.0/27.0) * yt[i]
    ytemp5 = @ntuple 6 i -> ytemp5[i] + (44275.0/110592.0) * yt[i]
    yout = @ntuple 6 i -> yout[i] + (125.0/594.0) * yt[i]
    yerr = @ntuple 6 i -> yerr[i] + ((125.0/594.0) - (13525.0/55296.0)) * yt[i]

    ak = geodesic(V, A, ytemp4)
    yt = @ntuple 6 i -> h * ak[i]
    ytemp5 = @ntuple 6 i -> ytemp5[i] + (253.0/4096.0) * yt[i]
    yerr = @ntuple 6 i -> yerr[i] - (277.0/14336.0) * yt[i]

    ak = geodesic(V, A, ytemp5)
    yt = @ntuple 6 i -> h * ak[i]
    yout = @ntuple 6 i -> yout[i] + (512.0/1771.0) * yt[i]
    yerr = @ntuple 6 i -> yerr[i] + ((512.0/1771.0) - 0.25) * yt[i]
    return yout, yerr
end

# returns (new y, hnext); hdid is unused by the callers
@inline function rk5(V, A, y, dydx, htry, escal, yscal)
    h = htry
    errmax = 0.0
    ytemp = y
    while true
        ytemp, yerr = rkstep(V, A, y, dydx, h)
        errmax = 0.0
        for i in 1:N
            temp = abs(yerr[i] / yscal[i])
            if temp > errmax
                errmax = temp
            end
        end
        errmax *= escal
        errmax <= 1.0 && break
        htemp = 0.9 * h / csqrt(csqrt(errmax))
        h *= 0.1
        if h >= 0.0
            if htemp > h
                h = htemp
            end
        else
            if htemp < h
                h = htemp
            end
        end
    end
    hnext = errmax > 1.89e-4 ? 0.9 * h * errmax^(-0.2) : 5.0 * h
    return ytemp, hnext
end

@inline function initial(r0, theta0, a2, A, grid_x, grid_y)
    alpha = grid_x
    beta = grid_y
    x = csqrt(r0 * r0 + a2) * sin(theta0) - beta * cos(theta0)
    y = alpha
    z = r0 * cos(theta0) + beta * sin(theta0)
    w = x * x + y * y + z * z - a2

    y00 = csqrt((w + csqrt(w * w + (2.0 * A * z) * (2.0 * A * z))) / 2.0)
    y01 = acos(z / y00)
    y02 = atan(y, x)
    r = y00
    theta = y01
    phi = y02

    sigma = r * r + (A * cos(theta)) * (A * cos(theta))
    u = csqrt(a2 + r * r)
    v = -sin(theta0) * cos(phi)
    zdot = -1.0

    rdot0 = zdot * (-u * u * cos(theta0) * cos(theta) + r * u * v * sin(theta)) / sigma
    thetadot0 = zdot * (cos(theta0) * r * sin(theta) + u * v * cos(theta)) / sigma
    phidot0 = zdot * sin(theta0) * sin(phi) / (u * sin(theta))

    sintheta = sin(theta)
    sin2 = sintheta * sintheta
    r2 = r * r
    delta = r2 - 2.0 * r + a2
    s1 = sigma - 2.0 * r

    y04 = rdot0 * sigma / delta
    y05 = thetadot0 * sigma

    energy2 = s1 * (rdot0 * rdot0 / delta + thetadot0 * thetadot0) + delta * sin2 * phidot0 * phidot0
    energy = csqrt(energy2)

    y04 = y04 / energy
    y05 = y05 / energy

    L = ((sigma * delta * phidot0 - 2.0 * A * r * energy) * sin2 / s1) / energy
    kappa = y05 * y05 + a2 * sin2 + L * L / sin2
    y0 = (y00, y01, y02, 0.0, y04, y05)
    ydot0 = (rdot0, thetadot0, phidot0, 0.0, 0.0, 0.0)  # dydx[3..5] are not written; overwritten before use
    return y0, ydot0, L, kappa
end

# returns float in the original
@inline function ISCO(A)
    z1 = 1 + (1 - A * A)^(1 / 3.0) * (1 + A)^(1 / 3.0) + (1 - A)^(1 / 3.0)
    z2 = csqrt(3 * A * A + z1 * z1)
    return Float64(Float32(3.0 + z2 - csqrt((3 - z1) * (3 + z1 + 2 * z2))))
end

const Te_min = 0.1
const Te_max = 100.0
const Te_grids = 50.0

const K2_tab = (
    -10.747001, -9.362569, -8.141373, -7.061568, -6.104060, -5.252153, -4.491244,
    -3.808555, -3.192909, -2.634534, -2.124893, -1.656543, -1.223007, -0.818668,
    -0.438676, -0.078863, +0.264332, +0.593930, +0.912476, +1.222098, +1.524560,
    +1.821311, +2.113537, +2.402193, +2.688050, +2.971721, +3.253692, +3.534347,
    +3.813984, +4.092839, +4.371092, +4.648884, +4.926323, +5.203493, +5.480457,
    +5.757264, +6.033952, +6.310550, +6.587078, +6.863554, +7.139990, +7.416395,
    +7.692778, +7.969143, +8.245495, +8.521837, +8.798171, +9.074500, +9.350824,
    +9.627144)

@inline function K2_find(Te)
    d = Te_grids * (log(Te / Te_min) / log(Te_max / Te_min))
    i = unsafe_trunc(Int32, floor(d))
    return (1 - (d - i)) * K2_tab[i+1] + (d - i) * K2_tab[i+2]
end

@inline function K2(Te)
    # avoid the boundary effect when T~T_max
    Te > 85.0 && return 2.0 * Te * Te
    Te < Te_min && return exp(-11.0)  # dummy value
    return exp(K2_find(Te))
end

@inline function pix_str(SIZE, ima_width)
    distance = C_sgrA_d * C_pc
    theta = atan(ima_width * C_sgrA_mbh * C_rgeo / distance)
    return theta / (SIZE / 2.0) * theta / (SIZE / 2.0), distance
end
@inline Jansky_Correction(SIZE, ima_width) = pix_str(SIZE, ima_width)[1] / C_Jansky
@inline function Luminosity_Correction(SIZE, freq_obs, ima_width)
    p, distance = pix_str(SIZE, ima_width)
    return p * distance * distance * 4.0 * PI * freq_obs
end

@inline function task1fun_GetZ(V, A, y)
    r1 = y[1]
    E_local = -(r1 * r1 + A * csqrt(r1)) / (r1 * csqrt(r1 * r1 - 3.0 * r1 + 2.0 * A * csqrt(r1))) +
              V.L / csqrt(r1) / csqrt(r1 * r1 - 3.0 * r1 + 2.0 * A * csqrt(r1))
    E_inf = -1.0
    return E_local / E_inf
end

# Ray setup shared by both tasks: Variables[] and the initial state.
@inline function setup(A, INCLINATION, SIZE, ima_width, X1, Y1)
    r0 = 1000.0
    theta0 = (PI / 180.0) * INCLINATION
    a2 = A * A
    Rhor = 1.0 + csqrt(1.0 - a2) + 1e-5
    Rmstable = ISCO(A)
    s1 = ima_width
    s2 = 2.0 * ima_width / (unsafe_trunc(Int32, SIZE) + 1.0)
    grid_x = -s1 + s2 * (X1 + 1.0)
    grid_y = -s1 + s2 * (Y1 + 1.0)
    y, dydx, L, kappa = initial(r0, theta0, a2, A, grid_x, grid_y)
    V = (r0 = r0, theta0 = theta0, a2 = a2, Rhor = Rhor, Rmstable = Rmstable, L = L, kappa = kappa)
    return V, y, dydx, grid_x, grid_y
end

# launch geometry: blocks of 100 x 1 threads, grid 1 x 50, as in the original
@inline function pixel(i, GridIdxX, GridIdxY)
    tx, by = Core.Intrinsics.srem_int((i - 1) % Int32, Int32(100)), Core.Intrinsics.sdiv_int((i - 1) % Int32, Int32(100))
    return GridIdxX * Int32(100) + tx, GridIdxY * Int32(50) + by
end

@inline function task1(i, ResultsPixel, A, INCLINATION, SIZE, GridIdxX, GridIdxY)
    X1, Y1 = pixel(i, GridIdxX, GridIdxY)
    (X1 >= SIZE || Y1 >= SIZE) && return nothing
    htry = 0.5; escal = 1e14
    Rdisk = 50.0
    ima_width = 55.0
    V, y, dydx, grid_x, grid_y = setup(A, INCLINATION, SIZE, ima_width, X1, Y1)
    o = 3 * (IMAGE_SIZE * Y1 + X1)
    @inbounds ResultsPixel[o+1] = grid_x
    @inbounds ResultsPixel[o+2] = grid_y
    @inbounds ResultsPixel[o+3] = 0.0
    while true
        ylaststep = y
        dydx = geodesic(V, A, y)
        yscal = @ntuple 6 k -> abs(y[k]) + abs(dydx[k] * htry) + 1.0e-3
        y, hnext = rk5(V, A, y, dydx, htry, escal, yscal)
        # hit the disk, compute redshift
        if y[1] < Rdisk && y[1] > V.Rmstable && (ylaststep[2] - PI / 2.0) * (y[2] - PI / 2.0) < 0.0
            @inbounds ResultsPixel[o+3] = 1.0 / task1fun_GetZ(V, A, y)
            break
        end
        # inside the event horizon radius or escape to infinity
        ((y[1] > V.r0) && (dydx[1] > 0)) && break
        y[1] < V.Rhor && break
        htry = hnext
    end
    return nothing
end

@inline function task2fun_GetZ(V, A, y)
    a2 = V.a2; Rmstable = V.Rmstable
    E_inf = -1.0
    r = y[1]; theta = y[2]; pr = y[5]
    r2 = r * r
    twor = 2.0 * r
    sintheta = sin(theta)
    costheta = cos(theta)
    cos2 = costheta * costheta
    sin2 = sintheta * sintheta
    sigma = r2 + a2 * cos2
    delta = r2 - twor + a2
    ssig = (r2 + a2) * (r2 + a2) - a2 * delta * sin2

    gtt = -(1.0 - 2.0 * r / sigma)
    gtph = -2.0 * A * r * sin2 / sigma
    grr = sigma / delta
    gphph = ssig * sin2 / sigma

    # Keplerian flow: outside ISCO
    ut_k = (r * r + A * csqrt(r)) / (r * csqrt(r * r - 3.0 * r + 2.0 * A * csqrt(r)))
    ur_k = 0.0
    uphi_k = 1.0 / (csqrt(r) * csqrt(r * r - 3.0 * r + 2.0 * A * csqrt(r)))

    # Keplerian flow: inside ISCO
    if r < Rmstable
        delta = r * r - 2.0 * r + a2
        lambda = (Rmstable * Rmstable - 2.0 * A * csqrt(Rmstable) + a2) / (csqrt(Rmstable * Rmstable * Rmstable) - 2.0 * csqrt(Rmstable) + A)
        gamma = csqrt(1 - 2.0 / 3.0 / Rmstable)
        h = (2.0 * r - A * lambda) / delta
        ut_k = gamma * (1.0 + 2 / r * (1.0 + h))
        ur_k = -csqrt(2.0 / 3.0 / Rmstable) * csqrt((Rmstable / r - 1.0)^3.0)
        uphi_k = gamma / r / r * (lambda + A * h)
    end

    ut = ut_k
    uphi = uphi_k
    ur = ur_k
    omega = uphi / ut
    k0 = -(gtt + omega * omega * gphph + 2.0 * omega * gtph)
    ut = csqrt(((1.0 + grr * ur * ur) / k0))
    uphi = omega * ut
    E_local = -ut + V.L * uphi + pr * ur
    return E_local / E_inf
end

@inline function task2(i, ResultsPixel, A, INCLINATION, SIZE, freq_obs, GridIdxX, GridIdxY)
    X1, Y1 = pixel(i, GridIdxX, GridIdxY)
    (X1 >= SIZE || Y1 >= SIZE) && return nothing
    htry = 0.5; escal = 1e14
    Rdisk = 500.0
    ima_width = 10.0
    Jy_corr = Jansky_Correction(SIZE, ima_width)  # unused, as in the original
    L_corr = Luminosity_Correction(SIZE, freq_obs, ima_width)
    V, y, dydx, grid_x, grid_y = setup(A, INCLINATION, SIZE, ima_width, X1, Y1)
    o = 3 * (IMAGE_SIZE * Y1 + X1)
    @inbounds ResultsPixel[o+1] = grid_x
    @inbounds ResultsPixel[o+2] = grid_y
    @inbounds ResultsPixel[o+3] = 0.0

    ds = 0.0
    dtau = 0.0
    dI = 0.0
    while true
        dydx = geodesic(V, A, y)
        yscal = @ntuple 6 k -> abs(y[k]) + abs(dydx[k] * htry) + 1.0e-3
        y, hnext = rk5(V, A, y, dydx, htry, escal, yscal)

        if ((y[1] > V.r0) && (dydx[1] > 0)) || y[1] < V.Rhor
            @inbounds ResultsPixel[o+3] = dI * freq_obs * freq_obs * freq_obs * L_corr
            break
        end

        r = y[1]
        theta = y[2]
        if y[1] < Rdisk
            zzz = task2fun_GetZ(V, A, y)  # zzz = E_em/E_obs
            freq_local = freq_obs * zzz

            # thermal synchrotron
            nth0 = 3e7
            zc = r * cos(theta)
            rc = r * sin(theta)
            nth = nth0 * exp(-zc * zc / 2.0 / rc / rc) * r^(-1.1)
            Te = 1.7e11 * r^(-0.84)
            b = csqrt(8.0 * PI * 0.1 * nth * C_mp * C_c * C_c / 6.0 / r)

            vb = C_e * b / 2.0 / PI / C_me / C_c
            theta_E = C_kB * Te / C_me / C_c / C_c
            v = freq_local
            x = 2.0 * v / 3.0 / vb / theta_E / theta_E

            K_value = K2(theta_E)

            comp1 = 4.0 * PI * nth * C_e * C_e * v / csqrt(3.0) / K_value / C_c
            comp2 = 4.0505 / x^(1.0 / 6.0) * (1.0 + 0.4 / x^0.25 + 0.5316 / csqrt(x)) * exp(-1.8899 * x^(1.0 / 3.0))
            j_nu = comp1 * comp2
            B_nu = 2.0 * v * v * v * C_h / C_c / C_c / (exp(C_h * v / C_kB / Te) - 1.0)

            # integrate intensity along ray
            ds = htry
            dtau = dtau + ds * C_sgrA_mbh * C_rgeo * j_nu / B_nu * zzz
            dI = dI + ds * C_sgrA_mbh * C_rgeo * j_nu / freq_local / freq_local / freq_local * exp(-dtau) * zzz
        end
        htry = hnext
    end
    return nothing
end

function write_output(fname, header, Results)
    open(fname, "w") do fp
        println(fp, header)
        for j in 0:IMAGE_SIZE-1, i in 0:IMAGE_SIZE-1
            o = 3 * (IMAGE_SIZE * j + i)
            @printf(fp, "%f\t%f\t%f\n", Float32(Results[o+1]), Float32(Results[o+2]), Float32(Results[o+3]))
        end
    end
end

function main()
    A = 0.0
    INCLINATION = acos(0.25) / PI * 180.0
    SIZE = Float64(IMAGE_SIZE)
    @printf("task1: image size = %d  x  %d  pixels\n", IMAGE_SIZE, IMAGE_SIZE)

    BlockDimX, BlockDimY, GridDimX, GridDimY = 100, 1, 1, 50
    nitems = BlockDimX * BlockDimY * GridDimX * GridDimY
    ImaDimX = ceil(Int, IMAGE_SIZE / (BlockDimX * GridDimX))
    ImaDimY = ceil(Int, IMAGE_SIZE / (BlockDimY * GridDimY))

    Results = Vector{Float64}(undef, IMAGE_SIZE * IMAGE_SIZE * 3)
    d_ResultsPixel = JACC.array(Float64, IMAGE_SIZE * IMAGE_SIZE * 3)

    l1(gx, gy, A, INCLINATION) = JACC.parallel_for(range = nitems, f = task1,
        args = (d_ResultsPixel, A, INCLINATION, SIZE, Int32(gx), Int32(gy)),
        sync = false, threads = BlockDimX, shmem_size = 0)
    l2(gx, gy, A, INCLINATION, freq_obs) = JACC.parallel_for(range = nitems, f = task2,
        args = (d_ResultsPixel, A, INCLINATION, SIZE, freq_obs, Int32(gx), Int32(gy)),
        sync = false, threads = BlockDimX, shmem_size = 0)
    # JIT warm-up: one tile of each task (overwritten by the timed runs)
    l1(0, 0, A, INCLINATION); l2(0, 0, 0.0, 45.0, 340e9)
    JACC.synchronize()

    time = elapsed_ns() do
        for GridIdxY in 0:ImaDimY-1, GridIdxX in 0:ImaDimX-1
            l1(GridIdxX, GridIdxY, A, INCLINATION)
        end
    end
    @printf("Total kernel execution time (task1) %f (s)\n", Float32(time) * 1.0f-9)
    copyto!(Results, d_ResultsPixel)
    write_output("Output_task1.txt", "###output data:(alpha,  beta,  redshift)", Results)

    A2 = 0.0
    INCLINATION2 = 45.0
    freq_obs = 340e9
    @printf("task2: image size = %d  x  %d  pixels\n", IMAGE_SIZE, IMAGE_SIZE)
    time = elapsed_ns() do
        for GridIdxY in 0:ImaDimY-1, GridIdxX in 0:ImaDimX-1
            l2(GridIdxX, GridIdxY, A2, INCLINATION2, freq_obs)
        end
    end
    @printf("Total kernel execution time (task2) %f (s)\n", Float32(time) * 1.0f-9)
    copyto!(Results, d_ResultsPixel)
    write_output("Output_task2.txt", "###output data:(alpha,  beta, Luminosity (erg/sec))", Results)
end

main()
