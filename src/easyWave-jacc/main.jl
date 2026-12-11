# easyWave: tsunami propagation (linear shallow-water equations on a lon/lat
# grid) from an Okada fault source, with an expanding computational area.
# Ported from easyWave-cuda (main.cu, kernels.cuh and the host classes it uses).
# Usage: julia --project=../jacc-common main.jl -grid <GRD> -source <faults> -time <min> [options]
#
# Not ported (stderr + exit 1 when requested): POIs (-poi), a GRD file as
# source, and the effective symmetric source (fault without strike).
# Errors go to stderr instead of the original's error.msg file. Host math
# (Okada, grid setup) calls glibc's libm, as the original, so the initial
# state is bit-identical.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---------------------------------------------------------------- constants
const Re = 6384.e+3
const Gravity = 9.81
const Omega = 7.29e-5
const MAX_VARS_PER_NODE = Int32(12)
const iD, iH, iHmax, iM, iN, iR1, iR2, iR3, iR4, iR5, iTime, iTopo = Int32.(0:11)
const RealMax = 1.e+30
const My_PI = 3.14159265358979
const DISPLMAX = 1000

const LIBM = "libm.so.6"
c_sin(x::Float64) = ccall((:sin, LIBM), Float64, (Float64,), x)
c_cos(x::Float64) = ccall((:cos, LIBM), Float64, (Float64,), x)
c_tan(x::Float64) = ccall((:tan, LIBM), Float64, (Float64,), x)
c_atan(x::Float64) = ccall((:atan, LIBM), Float64, (Float64,), x)
c_log(x::Float64) = ccall((:log, LIBM), Float64, (Float64,), x)
c_log10(x::Float64) = ccall((:log10, LIBM), Float64, (Float64,), x)
c_pow(x::Float64, y::Float64) = ccall((:pow, LIBM), Float64, (Float64, Float64), x, y)

g2r(x) = Float64(x) * My_PI / 180
r2g(x) = Float64(x) / My_PI * 180
cosdeg(x) = c_cos(g2r(x))
sindeg(x) = c_sin(g2r(x))
tandeg(x) = c_tan(g2r(x))

# 0-based node m, variable k -> 1-based index into the flat node array
@inline nd(m, k) = m * MAX_VARS_PER_NODE + k + Int32(1)

# ---------------------------------------------------------------- log (cLog)
mutable struct Logger
    fname::Union{Nothing, String}
end
const Log = Logger(nothing)
function logprint(s::AbstractString)
    Log.fname === nothing && return
    open(Log.fname, "a") do io
        println(io, s)
    end
end
macro logf(fmt, args...)
    :(logprint(@sprintf($fmt, $(map(esc, args)...))))
end

fail(msg) = (println(stderr, msg); exit(1))

# utlCheckCommandLineOption: 1-based position of the option in args, or 0
function check_option(args, option, letters)
    for (k, a) in enumerate(args)
        (startswith(a, "-") || startswith(a, "/")) || continue
        strncmp_eq(codeunits(a)[2:end], codeunits(option), letters) && return k
    end
    return 0
end

# strncmp(a, b, n) == 0 for NUL-terminated strings
function strncmp_eq(a, b, n)
    for k in 1:n
        ca = k <= length(a) ? a[k] : 0x00
        cb = k <= length(b) ? b[k] : 0x00
        ca != cb && return false
        ca == 0x00 && return true
    end
    return true
end

# utlReadNextRecord over a whole file: records that are not blank or ';' comments
records(fname) = [rstrip(l, ['\r']) for l in eachline(fname)
                  if (s = lstrip(l, [' ', '\t']); !isempty(s) && s[1] != '\r' && s[1] != ';')]

function time_split_string(t::Int)
    h = t ÷ 3600
    mi = (t - h * 3600) ÷ 60
    s = t - h * 3600 - mi * 60
    return @sprintf("%2.2d:%2.2d:%2.2d", h, mi, s)
end

# ---------------------------------------------------------------- cOgrd (subset)
mutable struct Grd
    nx::Int; ny::Int
    xmin::Float64; xmax::Float64; ymin::Float64; ymax::Float64
    dx::Float64; dy::Float64
    val::Vector{Float64}
end
Grd() = Grd(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Float64[])
@inline gidx(g::Grd, i, j) = g.ny * i + j + 1
getX(g::Grd, i) = g.xmin + i * g.dx
getY(g::Grd, j) = g.ymin + j * g.dy

function grd_initialize!(g::Grd, xmin, xmax, dx, ymin, ymax, dy)
    g.xmin, g.xmax, g.dx = xmin, xmax, dx
    g.nx = unsafe_trunc(Int, (xmax - xmin) / dx + 1.e-10) + 1
    g.ymin, g.ymax, g.dy = ymin, ymax, dy
    g.ny = unsafe_trunc(Int, (ymax - ymin) / dy + 1.e-10) + 1
    g.val = zeros(Float64, g.nx * g.ny)  # DEFAULT_NOVAL = 0
end

# bilinear interpolation; noval (0) outside
function getVal(g::Grd, x, y)
    i0 = unsafe_trunc(Int, (x - g.xmin) / g.dx)
    (i0 < 0 || (i0 + 1) >= g.nx) && return 0.0
    j0 = unsafe_trunc(Int, (y - g.ymin) / g.dy)
    (j0 < 0 || (j0 + 1) >= g.ny) && return 0.0
    fx = (x - (g.xmin + g.dx * i0)) / g.dx
    fy = (y - (g.ymin + g.dy * j0)) / g.dy
    v = g.val
    val_l = (1 - fy) * v[gidx(g, i0, j0)] + fy * v[gidx(g, i0, j0 + 1)]
    val_r = (1 - fy) * v[gidx(g, i0 + 1, j0)] + fy * v[gidx(g, i0 + 1, j0 + 1)]
    return (1 - fx) * val_l + fx * val_r
end

function getMaxAbsVal(g::Grd)
    vmax = -RealMax
    for v in g.val
        abs(v) > vmax && (vmax = abs(v))
    end
    return vmax
end

# ---------------------------------------------------------------- Okada (okada.cpp, uz only)
struct OkadaGeom
    sdip::Float64; cdip::Float64; p::Float64; q::Float64
    width::Float64; length::Float64; elast::Float64
end

fun_R(o, ksi, eta) = sqrt(ksi * ksi + eta * eta + o.q * o.q)
fun_X(o, ksi, eta) = sqrt(ksi * ksi + o.q * o.q)
fun_dp(o, ksi, eta) = eta * o.sdip - o.q * o.cdip

function fun_I4(o, ksi, eta)
    R = fun_R(o, ksi, eta)
    dp = fun_dp(o, ksi, eta)
    if o.cdip != 0
        return o.elast / o.cdip * (c_log(R + dp) - o.sdip * c_log(R + eta))
    else
        return -o.elast * o.q / (R + dp)
    end
end

function fun_I5(o, ksi, eta)
    ksi == 0 && return 0.0
    R = fun_R(o, ksi, eta)
    X = fun_X(o, ksi, eta)
    dp = fun_dp(o, ksi, eta)
    q, sdip, cdip = o.q, o.sdip, o.cdip
    if cdip != 0
        return o.elast * 2 / cdip * c_atan((eta * (X + q * cdip) + X * (R + X) * sdip) / (ksi * (R + X) * cdip))
    else
        return -o.elast * ksi * sdip / (R + dp)
    end
end

function f_ssUz(o, ksi, eta)
    R = fun_R(o, ksi, eta)
    I4 = fun_I4(o, ksi, eta)
    dp = fun_dp(o, ksi, eta)
    q = o.q
    return dp * q / R / (R + eta) + q * o.sdip / (R + eta) + I4 * o.sdip
end

function f_dsUz(o, ksi, eta)
    R = fun_R(o, ksi, eta)
    I5 = fun_I5(o, ksi, eta)
    dp = fun_dp(o, ksi, eta)
    q = o.q
    if q * R == 0
        if ksi * eta == 0
            term2 = 0.0
        else
            term2 = ksi * eta * q * R > 0 ? My_PI : -My_PI
        end
    else
        term2 = c_atan(ksi * eta / q / R)
    end
    return dp * q / R / (R + ksi) + o.sdip * term2 - I5 * o.sdip * o.cdip
end

chinnery(f, o, x, y) = f(o, x, o.p) - f(o, x, o.p - o.width) - f(o, x - o.length, o.p) + f(o, x - o.length, o.p - o.width)

function okada_uz(L, W, D, sinD, cosD, U1, U2, x, y)
    sdip = abs(sinD) < 1.e-10 ? 0.0 : sinD
    cdip = abs(cosD) < 1.e-10 ? 0.0 : cosD
    o = OkadaGeom(sdip, cdip, y * cdip + D * sdip, y * sdip - D * cdip, W, L, 0.5)
    U1z = U2z = 0.0
    if U1 != 0
        U1z = -U1 / 2 / My_PI * chinnery(f_ssUz, o, x, y)
        abs(U1z) > DISPLMAX && (U1z = 0.0)
    end
    if U2 != 0
        U2z = -U2 / 2 / My_PI * chinnery(f_dsUz, o, x, y)
        abs(U2z) > DISPLMAX && (U2z = 0.0)
    end
    return U1z + U2z
end

# ---------------------------------------------------------------- cOkadaFault
const FLT_POS_C, FLT_POS_MT, FLT_POS_BT, FLT_POS_BB, FLT_POS_MB = 0, 1, 2, 3, 4
const FLT_ERR_DATA, FLT_ERR_ZTOP, FLT_ERR_INTERNAL, FLT_ERR_STRIKE = 1, 3, 4, 6

Base.@kwdef mutable struct Fault
    lat::Float64 = RealMax; lon::Float64 = RealMax; depth::Float64 = RealMax
    strike::Float64 = RealMax; dip::Float64 = RealMax; rake::Float64 = RealMax
    mw::Float64 = 0.0; slip::Float64 = 0.0; length::Float64 = 0.0; width::Float64 = 0.0
    adjust_depth::Bool = false
    refpos::Int = FLT_POS_C
    mu::Float64 = 3.5e+10
    zbot::Float64 = 0.0; sind::Float64 = 0.0; cosd::Float64 = 0.0; sins::Float64 = 0.0
    coss::Float64 = 0.0; tand::Float64 = 0.0; coslat::Float64 = 0.0; wp::Float64 = 0.0
    dslip::Float64 = 0.0; sslip::Float64 = 0.0
    checked::Bool = false
end

# sscanf( strstr(record, opt), "%*s %lf ..." ): n numbers after the option word
function opt_values(record, opt, n)
    r = findfirst(opt, record)
    r === nothing && return nothing
    w = split(record[first(r):end])
    length(w) < n + 1 && return false
    v = [tryparse(Float64, s) for s in w[2:n+1]]
    any(isnothing, v) && return false
    return Float64.(v)
end

function fault_read(record)
    f = Fault()
    bad(what) = fail("cOkadaFault::read: " * what)
    v = opt_values(record, "-location", 3)
    if v !== nothing
        v === false && bad("position")
        f.lon, f.lat, f.depth = v
        f.depth *= 1000
    end
    occursin("-adjust_depth", record) && (f.adjust_depth = true)
    r = findfirst("-refpos", record)
    if r !== nothing
        w = split(record[first(r):end])
        length(w) < 2 && bad("refpos")
        f.refpos = get(Dict("C" => FLT_POS_C, "c" => FLT_POS_C, "MT" => FLT_POS_MT, "mt" => FLT_POS_MT,
                            "BT" => FLT_POS_BT, "bt" => FLT_POS_BT, "BB" => FLT_POS_BB, "bb" => FLT_POS_BB,
                            "MB" => FLT_POS_MB, "mb" => FLT_POS_MB), w[2], -1)
        f.refpos < 0 && bad("refpos")
    end
    for (opt, name, field) in (("-mw", "mw", :mw), ("-slip", "slip", :slip), ("-strike", "strike", :strike),
                               ("-dip", "dip", :dip), ("-rake", "rake", :rake), ("-rigidity", "rigidity", :mu))
        v = opt_values(record, opt, 1)
        v === nothing && continue
        v === false && bad(name)
        setfield!(f, field, v[1])
        field == :slip && f.slip < 1.e-6 && (f.slip = 1.e-6)
    end
    v = opt_values(record, "-size", 2)
    if v !== nothing
        v === false && bad("size")
        f.length, f.width = v[1] * 1000, v[2] * 1000
    end
    return f
end

mw2m0(f) = c_pow(10.0, 3.0 * f.mw / 2 + 9.1)

# cOkadaFault::check; returns 0 or an FLT_ERR_* code (messages go to stderr when loud)
function fault_check!(f, loud)
    err(msg, code) = (loud && println(stderr, "cOkadaFault::check: ", msg); code)
    f.lon == RealMax && return err("lon", FLT_ERR_DATA)
    f.lat == RealMax && return err("lat", FLT_ERR_DATA)
    f.depth == RealMax && return err("depth", FLT_ERR_DATA)
    f.strike == RealMax && return err("strike", FLT_ERR_STRIKE)
    f.rake == RealMax && return err("rake", FLT_ERR_DATA)
    f.dip == RealMax && return err("dip", FLT_ERR_DATA)

    f.sind = sindeg(f.dip)
    f.cosd = cosdeg(f.dip)
    f.sins = sindeg(90 - f.strike)
    f.coss = cosdeg(90 - f.strike)
    f.tand = tandeg(f.dip)
    f.coslat = cosdeg(f.lat)

    mw, slip = f.mw != 0, f.slip != 0
    L, W = f.length != 0, f.width != 0
    if !mw && !slip
        return err("not enough data", FLT_ERR_DATA)
    elseif !mw && slip
        !L && !W && return err("not enough data", FLT_ERR_DATA)
        L && !W && (f.width = f.length / 2)
        !L && W && (f.length = 2 * f.width)
        f.mw = 2.0 / 3.0 * (c_log10(f.mu * f.length * f.width * f.slip) - 9.1)
    elseif mw && !slip
        if !L && !W
            f.length = c_pow(10.0, -1.80 + 0.5 * f.mw) * 1000
            f.width = f.length / 2
        elseif L && !W
            f.width = f.length / 2
        elseif !L && W
            f.length = 2 * f.width
        end
        f.slip = mw2m0(f) / f.mu / f.length / f.width
    else
        if !L && !W
            area = mw2m0(f) / f.mu / f.slip
            f.length = sqrt(2 * area)
            f.width = f.length / 2
        elseif L && !W
            f.width = mw2m0(f) / f.mu / f.slip / f.length
        elseif !L && W
            f.length = mw2m0(f) / f.mu / f.slip / f.width
        elseif abs(1 - f.mu * f.slip * f.length * f.width / mw2m0(f)) > 0.01
            return err("data inconsistency", FLT_ERR_DATA)
        end
    end

    if f.refpos == FLT_POS_C
        ztop = f.depth - f.width / 2 * f.sind
        if ztop < 0
            f.adjust_depth || return err("negative ztop", FLT_ERR_ZTOP)
            ztop = 0.0
            f.depth = ztop + f.width / 2 * f.sind
        end
        f.zbot = f.depth + f.width / 2 * f.sind
    elseif f.refpos == FLT_POS_MT || f.refpos == FLT_POS_BT
        f.zbot = f.depth + f.width * f.sind
    else  # BB, MB
        ztop = f.depth - f.width * f.sind
        if ztop < 0
            f.adjust_depth || return err("negative ztop", FLT_ERR_ZTOP)
            ztop = 0.0
            f.depth = ztop + f.width * f.sind
        end
        f.zbot = f.depth
    end

    f.dslip = f.slip * sindeg(f.rake)
    f.sslip = f.slip * cosdeg(f.rake)
    f.wp = f.width * f.cosd
    f.checked = true
    return 0
end

# cOkadaEarthquake::finalizeInput: 0 or 10 * fault index + error code
function finalize_input!(faults, loud)
    for (n, f) in enumerate(faults)
        ierr = fault_check!(f, loud)
        if ierr != 0
            loud && println(stderr, "Fault number: ", n)
            return 10 * (n - 1) + ierr
        end
    end
    return 0
end

function global2local(f, glon, glat)
    y = Re * g2r(glat - f.lat)
    x = Re * f.coslat * g2r(glon - f.lon)
    lx = x * f.coss + y * f.sins
    ly = -x * f.sins + y * f.coss
    rp = f.refpos
    if rp == FLT_POS_C
        lx = lx + f.length / 2; ly = ly + f.wp / 2
    elseif rp == FLT_POS_MT
        lx = lx + f.length / 2; ly = ly + f.wp
    elseif rp == FLT_POS_BT
        ly = ly + f.wp
    elseif rp == FLT_POS_MB
        lx = lx + f.length / 2
    end
    return lx, ly
end

function local2global(f, lx, ly)
    rp = f.refpos
    x, y = lx, ly
    if rp == FLT_POS_C
        x = lx - f.length / 2; y = ly - f.wp / 2
    elseif rp == FLT_POS_MT
        x = lx - f.length / 2; y = ly - f.wp
    elseif rp == FLT_POS_BT
        y = ly - f.wp
    elseif rp == FLT_POS_MB
        x = lx - f.length / 2
    end
    gx = x * f.coss + y * (-f.sins)
    gy = -x * (-f.sins) + y * f.coss
    glat = r2g(gy / Re) + f.lat
    glon = r2g(gx / Re / cosdeg(f.lat)) + f.lon
    return glon, glat
end

function fault_deform_area(f)
    dxC = 2 * f.length  # FLT_NL
    l2 = f.length / 2
    dyC = 5 * f.wp      # FLT_NW
    w2 = f.wp / 2
    glon, glat = local2global(f, dxC + l2, dyC + w2)
    lonmin = lonmax = glon
    latmin = latmax = glat
    for (a, b) in ((-dxC + l2, dyC + w2), (-dxC + l2, -dyC + w2), (dxC + l2, -dyC + w2))
        glon, glat = local2global(f, a, b)
        glon < lonmin && (lonmin = glon); glon > lonmax && (lonmax = glon)
        glat < latmin && (latmin = glat); glat > latmax && (latmax = glat)
    end
    return lonmin, lonmax, latmin, latmax
end

fault_uz(f, lon0, lat0) = okada_uz(f.length, f.width, f.zbot, f.sind, f.cosd, f.sslip, f.dslip,
                                   global2local(f, lon0, lat0)...)

# cOkadaEarthquake::calculate( cOgrd& uZ ) with uZ.dx/dy set and an empty extent
function eq_calculate!(uZ::Grd, faults)
    lonmin = latmin = RealMax
    lonmax = latmax = -RealMax
    for f in faults
        xmin, xmax, ymin, ymax = fault_deform_area(f)
        xmin < lonmin && (lonmin = xmin); xmax > lonmax && (lonmax = xmax)
        ymin < latmin && (latmin = ymin); ymax > latmax && (latmax = ymax)
    end
    grd_initialize!(uZ, floor(lonmin), ceil(lonmax), uZ.dx, floor(latmin), ceil(latmax), uZ.dy)
    Threads.@threads for i in 0:uZ.nx-1  # independent columns; fault sum order kept
        for j in 0:uZ.ny-1
            for f in faults
                k = gidx(uZ, i, j)
                uZ.val[k] = uZ.val[k] + fault_uz(f, getX(uZ, i), getY(uZ, j))
            end
        end
    end
end

# ---------------------------------------------------------------- kernels
# kernel (mass conservation); 1D items, j fastest as CUDA's x dimension
@inline function kernel1(t, node, R6, Imin, Jmin, nj, NLat, zeroThr, arrivalThr, time)
    di = Core.Intrinsics.sdiv_int((t - 1) % Int32, nj)
    dj = (t - 1) % Int32 - di * nj
    j = Jmin + dj
    i = Imin + di
    m = (i - Int32(1)) * NLat + j - Int32(1)
    @inbounds begin
        node[nd(m, iD)] == 0 && return nothing
        h = node[nd(m, iH)] - node[nd(m, iR1)] * (node[nd(m, iM)] - node[nd(m - NLat, iM)] +
                                                  node[nd(m, iN)] * R6[j + 1] - node[nd(m - Int32(1), iN)] * R6[j])
        absH = abs(h)
        absH < zeroThr && (h = 0.0f0)
        node[nd(m, iH)] = h
        h > node[nd(m, iHmax)] && (node[nd(m, iHmax)] = h)
        if arrivalThr != 0 && node[nd(m, iTime)] < 0 && absH > arrivalThr
            node[nd(m, iTime)] = Float32(time)
        end
    end
    return nothing
end

# kernel2: open boundary conditions, one work item (as <<<1, 1>>>)
@inline kidx(j, i, NLat) = (i - Int32(1)) * NLat + j - Int32(1)

@inline function kernel2(t, node, C1, C2, C3, C4, Imin, Jmin, Imax, Jmax, NLat, NLon)
    @inbounds begin
        if Jmin <= 2
            for i in Int32(2):NLon-Int32(1)
                m = kidx(Int32(1), i, NLat)
                a = node[nd(m, iN)]; b = node[nd(m, iM)] + node[nd(m - NLat, iM)]
                h = sqrt(a * a + 0.25f0 * (b * b)) * C1[i + 1]
                node[nd(m, iN)] > 0 && (h = -h)
                node[nd(m, iH)] = h
            end
        end
        if Imin <= 2
            for j in Int32(2):NLat-Int32(1)
                m = kidx(j, Int32(1), NLat)
                a = node[nd(m, iM)]; b = node[nd(m, iN)] + node[nd(m - Int32(1), iN)]
                h = sqrt(a * a + 0.25f0 * (b * b)) * C2[j + 1]
                node[nd(m, iM)] > 0 && (h = -h)
                node[nd(m, iH)] = h
            end
        end
        if Jmax >= NLat - 1
            for i in Int32(2):NLon-Int32(1)
                m = kidx(NLat, i, NLat)
                a = node[nd(m - Int32(1), iN)]; b = node[nd(m, iM)] + node[nd(m - Int32(1), iM)]
                h = sqrt(a * a + 0.25f0 * (b * b)) * C3[i + 1]
                node[nd(m - Int32(1), iN)] < 0 && (h = -h)
                node[nd(m, iH)] = h
            end
        end
        if Imax >= NLon - 1
            for j in Int32(2):NLat-Int32(1)
                m = kidx(j, NLon, NLat)
                a = node[nd(m - NLat, iM)]; b = node[nd(m, iN)] + node[nd(m - Int32(1), iN)]
                h = sqrt(a * a + 0.25f0 * (b * b)) * C4[j + 1]
                node[nd(m - NLat, iM)] < 0 && (h = -h)
                node[nd(m, iH)] = h
            end
        end
        if Jmin <= 2
            m = kidx(Int32(1), Int32(1), NLat)
            a = node[nd(m, iM)]; b = node[nd(m, iN)]
            h = sqrt(a * a + b * b) * C1[2]
            node[nd(m, iN)] > 0 && (h = -h)
            node[nd(m, iH)] = h
            m = kidx(Int32(1), NLon, NLat)
            a = node[nd(m - NLat, iM)]; b = node[nd(m, iN)]
            h = sqrt(a * a + b * b) * C1[NLon + 1]
            node[nd(m, iN)] > 0 && (h = -h)
            node[nd(m, iH)] = h
        end
        if Jmin >= NLat - 1  # sic: the original tests Jmin here
            m = kidx(NLat, Int32(1), NLat)
            a = node[nd(m, iM)]; b = node[nd(m - Int32(1), iN)]
            h = sqrt(a * a + b * b) * C3[2]
            node[nd(m - Int32(1), iN)] < 0 && (h = -h)
            node[nd(m, iH)] = h
            m = kidx(NLat, NLon, NLat)
            a = node[nd(m - NLat, iM)]; b = node[nd(m - Int32(1), iN)]
            h = sqrt(a * a + b * b) * C3[NLon + 1]
            node[nd(m - Int32(1), iN)] < 0 && (h = -h)
            node[nd(m, iH)] = h
        end
    end
    return nothing
end

# kernel3 (momentum conservation)
@inline function kernel3(t, node, Imin, Jmin, nj, NLat)
    di = Core.Intrinsics.sdiv_int((t - 1) % Int32, nj)
    dj = (t - 1) % Int32 - di * nj
    j = Jmin + dj
    i = Imin + di
    m = (i - Int32(1)) * NLat + j - Int32(1)
    @inbounds begin
        d = node[nd(m, iD)]
        h = node[nd(m, iH)]
        if d * node[nd(m + NLat, iD)] != 0
            node[nd(m, iM)] = node[nd(m, iM)] - node[nd(m, iR2)] * (node[nd(m + NLat, iH)] - h)
        end
        if d * node[nd(m + Int32(1), iD)] != 0
            node[nd(m, iN)] = node[nd(m, iN)] - node[nd(m, iR4)] * (node[nd(m + Int32(1), iH)] - h)
        end
    end
    return nothing
end

@inline function upd_M!(node, m, NLat)
    @inbounds node[nd(m, iM)] = node[nd(m, iM)] - node[nd(m, iR2)] * (node[nd(m + NLat, iH)] - node[nd(m, iH)])
end
@inline function upd_N!(node, m)
    @inbounds node[nd(m, iN)] = node[nd(m, iN)] - node[nd(m, iR4)] * (node[nd(m + Int32(1), iH)] - node[nd(m, iH)])
end

# kernel4: boundary momentum and growth of the computational area, one work
# item; bnd = (Imin, Imax, Jmin, Jmax)
@inline function kernel4(t, node, bnd, NLat, NLon, clipThr)
    @inbounds begin
        Imin, Imax, Jmin, Jmax = bnd[1], bnd[2], bnd[3], bnd[4]
        if Jmin <= 2
            for i in Int32(1):NLon-Int32(1); upd_M!(node, kidx(Int32(1), i, NLat), NLat); end
        end
        if Imin <= 2
            for j in Int32(1):NLat; upd_M!(node, kidx(j, Int32(1), NLat), NLat); end
        end
        if Jmax >= NLat - 1
            for i in Int32(1):NLon-Int32(1); upd_M!(node, kidx(NLat, i, NLat), NLat); end
        end
        if Imin <= 2
            for j in Int32(1):NLat-Int32(1); upd_N!(node, kidx(j, Int32(1), NLat)); end
        end
        if Jmin <= 2
            for i in Int32(1):NLon; upd_N!(node, kidx(Int32(1), i, NLat)); end
        end
        if Imax >= NLon - 1
            for j in Int32(1):NLat-Int32(1); upd_N!(node, kidx(j, NLon, NLat)); end
        end

        # calculation area for the next step
        if Imin > 2
            enlarge = false
            for j in Jmin:Jmax
                if abs(node[nd(kidx(j, Imin + Int32(2), NLat), iH)]) > clipThr; enlarge = true; break; end
            end
            if enlarge; Imin -= Int32(1); Imin < 2 && (Imin = Int32(2)); end
        end
        if Imax < NLon - 1
            enlarge = false
            for j in Jmin:Jmax
                if abs(node[nd(kidx(j, Imax - Int32(2), NLat), iH)]) > clipThr; enlarge = true; break; end
            end
            if enlarge; Imax += Int32(1); Imax > NLon - 1 && (Imax = NLon - Int32(1)); end
        end
        if Jmin > 2
            enlarge = false
            for i in Imin:Imax
                if abs(node[nd(kidx(Jmin + Int32(2), i, NLat), iH)]) > clipThr; enlarge = true; break; end
            end
            if enlarge; Jmin -= Int32(1); Jmin < 2 && (Jmin = Int32(2)); end
        end
        if Jmax < NLat - 1
            enlarge = false
            for i in Imin:Imax
                if abs(node[nd(kidx(Jmax - Int32(2), i, NLat), iH)]) > clipThr; enlarge = true; break; end
            end
            if enlarge; Jmax += Int32(1); Jmax > NLat - 1 && (Jmax = NLat - Int32(1)); end
        end
        bnd[1], bnd[2], bnd[3], bnd[4] = Imin, Imax, Jmin, Jmax
    end
    return nothing
end

# one time step of the main loop; bnd_h = [Imin, Imax, Jmin, Jmax] is updated
function step!(d, bnd_h, NLat, NLon, zeroThr, arrivalThr, clipThr, time)
    Imin, Imax, Jmin, Jmax = bnd_h
    nj = Jmax - Jmin + Int32(1)
    n = Int(nj) * (Imax - Imin + 1)
    JACC.parallel_for(range = n, f = kernel1,
                      args = (d.node, d.R6, Imin, Jmin, nj, NLat, zeroThr, arrivalThr, time),
                      threads = 256, sync = false, shmem_size = 0)
    JACC.parallel_for(range = 1, f = kernel2,
                      args = (d.node, d.C1, d.C2, d.C3, d.C4, Imin, Jmin, Imax, Jmax, NLat, NLon),
                      threads = 1, sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = kernel3, args = (d.node, Imin, Jmin, nj, NLat),
                      threads = 256, sync = false, shmem_size = 0)
    copyto!(d.bnd, bnd_h)
    JACC.parallel_for(range = 1, f = kernel4, args = (d.node, d.bnd, NLat, NLon, clipThr),
                      threads = 1, sync = false, shmem_size = 0)
    copyto!(bnd_h, d.bnd)
end

device_arrays(node, R6, C1, C2, C3, C4) =
    (node = JACC.array(node), R6 = JACC.array(R6), C1 = JACC.array(C1), C2 = JACC.array(C2),
     C3 = JACC.array(C3), C4 = JACC.array(C4), bnd = JACC.array(Int32, 4))

# JIT warm-up of step! on a small all-water grid (untimed; not in the original)
function warmup()
    NLat = NLon = Int32(8)
    node = zeros(Float32, Int(NLat) * NLon * MAX_VARS_PER_NODE)
    node[nd.(Int32.(0:NLat*NLon-1), iD)] .= 1.0f0
    v(n) = ones(Float32, n + 1)
    d = device_arrays(node, v(NLat), v(NLon), v(NLat), v(NLon), v(NLat))
    step!(d, Int32[2, 7, 2, 7], NLat, NLon, 1.0f-5, 1.0f-3, 1.0f-4, 0)
end

# ---------------------------------------------------------------- bathymetry
function read_bathymetry(fname)
    bytes = read(fname)
    label = String(bytes[1:min(4, end)])
    if label == "DSBB"
        io = IOBuffer(bytes); skip(io, 4)
        NLon = Int(read(io, UInt16)); NLat = Int(read(io, UInt16))
        LonMin, LonMax, LatMin, LatMax = (read(io, Float64) for _ in 1:4)
        read(io, Float64); read(io, Float64)  # zmin zmax
        buf = zeros(Float32, NLat * NLon)  # fread leaves a short file's rest unset
        nread = min(length(buf), bytesavailable(io) ÷ 4)
        buf[1:nread] .= reinterpret(Float32, read(io, 4 * nread))
        return true, NLon, NLat, LonMin, LonMax, LatMin, LatMax, buf
    elseif label == "DSAA"
        tok = Iterators.Stateful(eachsplit(String(bytes), isspace; keepempty = false))
        popfirst!(tok)
        NLon = parse(Int, popfirst!(tok)); NLat = parse(Int, popfirst!(tok))
        LonMin = parse(Float64, popfirst!(tok)); LonMax = parse(Float64, popfirst!(tok))
        LatMin = parse(Float64, popfirst!(tok)); LatMax = parse(Float64, popfirst!(tok))
        popfirst!(tok); popfirst!(tok)  # zmin zmax
        buf = Vector{Float32}(undef, NLat * NLon)  # row j, column i, as fscanf reads
        fval = 0.0f0  # a failing fscanf keeps the last value
        for k in eachindex(buf)
            isempty(tok) || (fval = parse(Float32, popfirst!(tok)))
            buf[k] = fval
        end
        return false, NLon, NLat, LonMin, LonMax, LatMin, LatMax, buf
    end
    fail("$fname: not GRD-file!")
end

function append_idx(file, n, tm, bnd)
    open(file, "a") do io
        @printf(io, "%3.3d %s %d %d %d %d\n", n, time_split_string(tm), bnd...)
    end
end

# ---------------------------------------------------------------- main
function usage()
    print("""Usage: easywave  -grid ...  -source ...  -time ... [optional parameters]
-grid ...         bathymetry in GoldenSoftware(C) GRD format (text or binary)
-source ...       input wave either als GRD-file or file with Okada faults
-time ...         simulation time in [min]
Optional parameters:
-step ...         simulation time step, default- estimated from bathymetry
-coriolis         use Coriolis force, default- no
-poi ...          POIs file
-label ...        model name, default- 'eWave'
-progress ...     show simulation progress each ... minutes, default- 10
-propagation ...  write wave propagation grid each ... minutes, default- 5
-dump ...         make solution dump each ... physical seconds, default- 0
-nolog            deactivate logging
-poi_dt_out ...   output time step for mariograms in [sec], default- 30
-poi_search_dist ...  in [km], default- 10
-poi_min_depth ...    in [m], default- 1
-poi_max_depth ...    in [m], default- 10 000
-poi_report       enable POIs loading report, default- disabled
-ssh0_rel ...     relative threshold for initial wave, default- 0.01
-ssh0_abs ...     absolute threshold for initial wave in [m], default- 0
-ssh_arrival ...  threshold for arrival times in [m], default- 0.001
                  negative value considered as relative threshold
-gpu              start GPU version of EasyWave
-verbose          generate verbose output on stdout

Example:
\t easyWave -grid gebcoIndonesia.grd  -source fault.inp  -time 120

""")
    exit(255)  # the original returns -1
end

function main(args)
    print("\neasyWave ver.2013-04-11\n")

    opt(name, n) = check_option(args, name, n)
    val(name, n) = (k = opt(name, n); k == 0 ? nothing : args[k+1])
    atof(s) = parse(Float64, s)
    atoi(s) = parse(Int, s)

    fileBathymetry = val("grid", 4)
    fileBathymetry === nothing && usage()
    fileSource = val("source", 6)
    fileSource === nothing && usage()
    t = val("time", 4)
    t === nothing && usage()
    timeMax = atoi(t) * 60

    modelName = something(val("label", 3), "eWave")
    if opt("nolog", 5) == 0
        Log.fname = "easywave.log"
        logprint(" =============  Starting new log at " * Libc.strftime("%a %b %e %H:%M:%S %Y", time()))
    end
    v = val("progress", 4); outProgress = v === nothing ? 600 : unsafe_trunc(Int, atof(v) * 60)
    v = val("propagation", 4); outPropagation = v === nothing ? 300 : unsafe_trunc(Int, atof(v) * 60)
    v = val("min_depth", 9); dmin = v === nothing ? 10.0f0 : Float32(atof(v))
    v = val("step", 4); dt = v === nothing ? 0 : atoi(v)
    v = val("ssh0_rel", 8); ssh0ThresholdRel = v === nothing ? 0.01f0 : Float32(atof(v))
    v = val("ssh0_abs", 8); ssh0ThresholdAbs = v === nothing ? 0.0f0 : Float32(atof(v))
    v = val("ssh_arrival", 9); sshArrivalThreshold = v === nothing ? 0.001f0 : Float32(atof(v))
    v = val("ssh_clip", 8); sshClipThreshold = v === nothing ? 1.0f-4 : Float32(atof(v))
    v = val("ssh_zero", 8); sshZeroThreshold = v === nothing ? 1.0f-5 : Float32(atof(v))
    v = val("ssh_transparency", 8); sshTransparencyThreshold = v === nothing ? 0.0f0 : Float32(atof(v))
    opt("poi", 3) != 0 && fail("-poi: points of interest are not ported")
    v = val("poi_search_dist", 15); poiDistMax = (v === nothing ? 10.0f0 : Float32(atof(v))) * 1000.0f0
    v = val("poi_min_depth", 13); poiDepthMin = v === nothing ? 1.0f0 : Float32(atof(v))
    v = val("poi_max_depth", 13); poiDepthMax = v === nothing ? 10000.0f0 : Float32(atof(v))
    poiReport = opt("poi_report", 7) != 0
    v = val("poi_dt_out", 10); poiDt = v === nothing ? 30 : atoi(v)
    adjustZtop = opt("adjust_ztop", 11) != 0
    verbose = opt("verbose", 7) != 0

    logprint("Command line: " * join(" " .* args))
    logprint("Loading bathymetry from $fileBathymetry")

    isfile(fileBathymetry) || fail("Cannot open file $fileBathymetry")
    isBin, NLon, NLat, LonMin, LonMax, LatMin, LatMax, buf = read_bathymetry(fileBathymetry)

    DLon = (LonMax - LonMin) / (NLon - 1)
    DLat = (LatMax - LatMin) / (NLat - 1)
    Dx = Re * g2r(DLon)
    Dy = Re * g2r(DLat)

    idx(j, i) = (i - 1) * NLat + j - 1
    getLon(i) = LonMin + (i - 1) * DLon
    getLat(j) = LatMin + (j - 1) * DLat

    node = Vector{Float32}(undef, NLat * NLon * Int(MAX_VARS_PER_NODE))
    N(m, k) = node[nd(m, k)]
    R6 = Vector{Float32}(undef, NLat + 1)  # R6[j] of the original is R6[j + 1]
    C1 = Vector{Float32}(undef, NLon + 1); C3 = Vector{Float32}(undef, NLon + 1)
    C2 = Vector{Float32}(undef, NLat + 1); C4 = Vector{Float32}(undef, NLat + 1)
    R6[1] = C1[1] = C2[1] = C3[1] = C4[1] = 0.0f0  # unused slot 0

    for i in 1:NLon, j in 1:NLat
        m = idx(j, i)
        fval = buf[(j - 1) * NLon + i]
        node[nd(m, iTopo)] = fval
        node[nd(m, iTime)] = -1
        d = -fval
        if d < 0
            d = 0.0f0
        elseif d < dmin
            d = dmin
        end
        node[nd(m, iD)] = d
        for k in 1:MAX_VARS_PER_NODE-3
            node[nd(m, k)] = 0
        end
    end

    if dt == 0  # time step not explicitly defined
        dtLoc = RealMax
        for i in 1:NLon, j in 1:NLat
            m = idx(j, i)
            N(m, iD) == 0.0f0 && continue
            dtLoc = min(dtLoc, 0.8 * (Dx * cosdeg(getLat(j))) / sqrt(Gravity * N(m, iD)))
        end
        if dtLoc > 15; dt = 15
        elseif dtLoc > 10; dt = 10
        elseif dtLoc > 5; dt = 5
        elseif dtLoc > 2; dt = 2
        elseif dtLoc > 1; dt = 1
        else fail("Bathymetry requires too small time step (<1sec)")
        end
        @logf("Stable CFL time step: %g sec", dtLoc)
    end

    # Correct bathymetry for edge artefacts
    for i in 1:NLon
        N(idx(1, i), iD) != 0 && N(idx(2, i), iD) == 0 && (node[nd(idx(1, i), iD)] = 0)
        N(idx(NLat, i), iD) != 0 && N(idx(NLat - 1, i), iD) == 0 && (node[nd(idx(NLat, i), iD)] = 0)
    end
    for j in 1:NLat
        N(idx(j, 1), iD) != 0 && N(idx(j, 2), iD) == 0 && (node[nd(idx(j, 1), iD)] = 0)
        N(idx(j, NLon), iD) != 0 && N(idx(j, NLon - 1), iD) == 0 && (node[nd(idx(j, NLon), iD)] = 0)
    end

    # Calculate caching grid parameters for speedup
    for j in 1:NLat
        R6[j+1] = cosdeg(LatMin + (j - 0.5) * DLat)
    end
    for i in 1:NLon, j in 1:NLat
        m = idx(j, i)
        D = N(m, iD)
        D == 0 && continue
        r6 = Float64(R6[j+1])
        node[nd(m, iR1)] = dt / Dy / r6
        if i != NLon
            if N(m + NLat, iD) != 0
                node[nd(m, iR2)] = 0.5 * Gravity * dt / Dy / r6 * (D + N(m + NLat, iD))
                node[nd(m, iR3)] = 0.5 * dt * Omega * sindeg(LatMin + (j - 0.5) * DLat)
            end
        else
            node[nd(m, iR2)] = 0.5 * Gravity * dt / Dy / r6 * D * 2
            node[nd(m, iR3)] = 0.5 * dt * Omega * sindeg(LatMin + (j - 0.5) * DLat)
        end
        if j != NLat
            if N(m + 1, iD) != 0
                node[nd(m, iR4)] = 0.5 * Gravity * dt / Dy * (D + N(m + 1, iD))
                node[nd(m, iR5)] = 0.5 * dt * Omega * sindeg(LatMin + j * DLat)
            end
        else  # FIXME in the original: sets R2/R3, not R4/R5
            node[nd(m, iR2)] = 0.5 * Gravity * dt / Dy * D * 2
            node[nd(m, iR3)] = 0.5 * dt * Omega * sindeg(LatMin + j * DLat)
        end
    end

    for i in 1:NLon
        C1[i+1] = N(idx(1, i), iD) != 0 ? 1.0 / sqrt(Gravity * N(idx(1, i), iD)) : 0
        C3[i+1] = N(idx(NLat, i), iD) != 0 ? 1.0 / sqrt(Gravity * N(idx(NLat, i), iD)) : 0
    end
    for j in 1:NLat
        C2[j+1] = N(idx(j, 1), iD) != 0 ? 1.0 / sqrt(Gravity * N(idx(j, 1), iD)) : 0
        C4[j+1] = N(idx(j, NLon), iD) != 0 ? 1.0 / sqrt(Gravity * N(idx(j, NLon), iD)) : 0
    end

    # Init tsunami with faults
    isfile(fileSource) || fail("Cannot open file $fileSource")
    lab = String(read(fileSource, 4))
    (lab == "DSAA" || lab == "DSBB") && fail("$fileSource: a GRD file as source is not ported")

    faults = [fault_read(r) for r in records(fileSource)]
    if adjustZtop
        ierr = finalize_input!(faults, false)
        while ierr != 0
            i = ierr ÷ 10
            ierr -= 10 * i
            ierr == FLT_ERR_STRIKE && fail("No strike on input: the effective symmetric source model is not ported")
            ierr == FLT_ERR_ZTOP || (finalize_input!(faults, true); exit(1))
            logprint("Automatic depth correction to fault top @ 10 km")
            f = faults[i+1]
            f.depth = f.width / 2 * sindeg(f.dip) + 10.e3
            ierr = finalize_input!(faults, false)
        end
    else
        ierr = finalize_input!(faults, false)
        if ierr != 0
            ierr % 10 == FLT_ERR_STRIKE &&
                fail("No strike on input: the effective symmetric source model is not ported")
            finalize_input!(faults, true)
            exit(1)
        end
    end

    uZ = Grd()
    uZ.dx = DLon; uZ.dy = DLat
    eq_calculate!(uZ, faults)

    # remove noise in the source
    absuzmax = getMaxAbsVal(uZ)
    if ssh0ThresholdRel + ssh0ThresholdAbs != 0
        absuzmin = RealMax
        ssh0ThresholdRel != 0 && (absuzmin = ssh0ThresholdRel * absuzmax)
        ssh0ThresholdAbs != 0 && ssh0ThresholdAbs < absuzmin && (absuzmin = Float64(ssh0ThresholdAbs))
        for k in eachindex(uZ.val)
            abs(uZ.val[k]) < absuzmin && (uZ.val[k] = 0)
        end
    end
    sshArrivalThreshold < 0 && (sshArrivalThreshold = Float32(absuzmax * abs(sshArrivalThreshold)))

    # transfer uplift onto tsunami grid and define deformed area for acceleration
    Imin, Imax, Jmin, Jmax = NLon, 1, NLat, 1
    for i in 1:NLon, j in 1:NLat
        lon = getLon(i); lat = getLat(j)
        h = N(idx(j, i), iD) != 0.0 ? Float32(getVal(uZ, lon, lat)) : 0.0f0
        node[nd(idx(j, i), iH)] = h
        if abs(Float64(h)) > sshClipThreshold
            Imin = min(Imin, i); Imax = max(Imax, i)
            Jmin = min(Jmin, j); Jmax = max(Jmax, j)
        end
    end
    Imin == NLon && fail("Zero initial displacement")
    Imin = max(Imin - 2, 2)
    Imax = min(Imax + 2, NLon - 1)
    Jmin = max(Jmin - 2, 2)
    Jmax = min(Jmax + 2, NLat - 1)

    logprint("Read source from $fileSource")
    logprint("\nModel parameters for this simulation:")
    @logf("timestep: %d sec", dt)
    @logf("max time: %g min", Float32(timeMax) / 60)
    @logf("poi_dt_out: %d sec", poiDt)
    @logf("poi_report: %s", poiReport ? "yes" : "no")
    @logf("poi_search_dist: %g km", poiDistMax / 1000.0)
    @logf("poi_min_depth: %g m", poiDepthMin)
    @logf("poi_max_depth: %g m", poiDepthMax)
    @logf("min_depth: %g m", dmin)
    @logf("ssh0_rel: %g", ssh0ThresholdRel)
    @logf("ssh0_abs: %g m", ssh0ThresholdAbs)
    @logf("ssh_arrival: %g m", sshArrivalThreshold)
    @logf("ssh_clip: %g m", sshClipThreshold)
    @logf("ssh_zero: %g m", sshZeroThreshold)
    @logf("ssh_transparency: %g m\n", sshTransparencyThreshold)

    IndexFile = "$modelName.2D.idx"
    Nrec2DOutput = 0
    if outPropagation != 0
        open(IndexFile, "w") do io
            @printf(io, "%g %g %d %g %g %d\n", LonMin, LonMax, NLon, LatMin, LatMax, NLat)
        end
    end

    logprint("Starting main loop...")

    warmup()
    # format once so printf compilation is not timed
    @sprintf("Model time = %s,   elapsed: %ld msec", time_split_string(0), UInt64(0))
    tmp = tempname(); append_idx(tmp, 0, 0, Int32[0, 0, 0, 0]); rm(tmp)

    NLat32, NLon32 = Int32(NLat), Int32(NLon)
    bnd = Int32[Imin, Imax, Jmin, Jmax]
    start = time_ns()

    d = device_arrays(node, R6, C1, C2, C3, C4)

    tm = 0
    lastProgress = outProgress
    lastPropagation = outPropagation
    while tm <= timeMax
        step!(d, bnd, NLat32, NLon32, sshZeroThreshold, sshArrivalThreshold, sshClipThreshold, tm)

        elapsed = (time_ns() - start) ÷ 1_000_000
        if outProgress != 0 && lastProgress >= outProgress
            s = @sprintf("Model time = %s,   elapsed: %ld msec", time_split_string(tm), elapsed)
            println(s)
            logprint(s)
            lastProgress = 0
        end
        flush(stdout)

        if outPropagation != 0 && lastPropagation >= outPropagation
            Nrec2DOutput += 1
            append_idx(IndexFile, Nrec2DOutput, tm, bnd)
            lastPropagation = 0
        end
        tm += dt; lastProgress += dt; lastPropagation += dt
    end

    copyto!(node, d.node)
    foreach(finalize, d)
    stop = time_ns()
    logprint("Finishing main loop")
    logprint("Final dump...")

    Imin, Imax, Jmin, Jmax = bnd
    nOutI = Int16(Imax - Imin + 1); nOutJ = Int16(Jmax - Jmin + 1)
    hdr = (Float64(getLon(Imin)), Float64(getLon(Imax)), Float64(getLat(Jmin)), Float64(getLat(Jmax)), 0.0, 1.0)
    for (suffix, var, scale) in (("sshmax", iHmax, 1), ("time", iTime, 60))
        open("$modelName.2D.$suffix", "w") do io
            write(io, "DSBB", nOutI, nOutJ, hdr...)
            for j in Jmin:Jmax, i in Imin:Imax
                write(io, N(idx(j, i), var) / Float32(scale))  # time: -1/60 where never reached
            end
        end
    end

    verbose && @printf("Runtime: %.3f\n", (stop - start) * 1.0e-6)
end

main(ARGS)
