# egs: CUDA EGS photon transport (Monte Carlo X-ray imaging of a voxel phantom).
# Ported from egs-cuda. Each CUDA warp (32 photons sharing one MTGP random
# number generator and stepping in lockstep under warp votes) is one JACC work
# group of 32 work items: __all_sync/__any_sync/__ballot_sync become a shared
# atomic counter per vote with one sync_workgroup, and the warp-synchronous
# MTGP update is replayed step by step with a barrier between reads and writes.
# Usage: julia --project=../jacc-common main.jl   (reads ../egs-cuda/data/)
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DATA = joinpath(@__DIR__, "..", "egs-cuda")
const egsphant_file = "./data/EGS_phantom_32.egsphant"
const pegs_file = "./data/EGS_phantom.pegs4dat"
const MT_params_file = "./data/MTGP_3217_0-8191.bin"
const photon_xsections = "./data/si"
const atomic_ff_file = "./data/pgs4form.dat"
const spec_file = "./data/tungsten-80kVp-4mmAl.spectrum"
datapath(f) = joinpath(DATA, f)

# configuration (EGS.h)
const WARP_SIZE = 32
const NUM_MULTIPROC = 80
const SIMULATION_WARPS_PER_BLOCK = 16
const SIMULATION_BLOCKS_PER_MULTIPROC = 1
const SIMULATION_ITERATIONS = 32768
const SIMULATION_NUM_BLOCKS = SIMULATION_BLOCKS_PER_MULTIPROC * NUM_MULTIPROC
const NUM_WARPS = SIMULATION_NUM_BLOCKS * SIMULATION_WARPS_PER_BLOCK
const NUM_PARTICLES = NUM_WARPS * WARP_SIZE

const ELECTRON_REST_MASS_FLOAT = 0.5110034f0
const ELECTRON_REST_MASS_DOUBLE = 0.5110034
const HC_INVERSE = 80.65506856998f0
const TWICE_HC2 = 0.000307444456f0

const p_cutoff_discard = 0x00
const p_user_discard = 0x01
const p_photon_step = 0x02
const p_rayleigh = 0x03
const p_compton = 0x04
const p_photo = 0x05
const p_pair = 0x06
const p_new_particle = 0x07
const p_empty = 0x08
const NUM_CAT = 9
const NUM_DETECTOR_CAT = 4
const categories = "pcrmt"

const MT_EXP = 3217
const MT_N = MT_EXP ÷ 32 + 1
const MT_NUM_STATUS = ((MT_N - 1) ÷ WARP_SIZE + 1) * WARP_SIZE
const MT_NUM_PER_THREAD = MT_N ÷ WARP_SIZE
const MT_TABLE_SIZE = 16

const VACUUM = 0xFFFF
const VACUUM_STEP = 1.0f8
const EPSGMFP = 1.0f-5
const SMALL_POLAR_ANGLE_THRESHOLD = 1.0f-20
const f_rayleigh = 0x0001

const MXGE = 200
const MXRAYFF = 100
const RAYCDFSIZE = 100
const MXELEMENT = 100
const MXSHELL = 6

# glibc libm on the host, as the original's double-precision initialisation
cexp(x::Float64) = ccall((:exp, "libm.so.6"), Float64, (Float64,), x)
clog(x::Float64) = ccall((:log, "libm.so.6"), Float64, (Float64,), x)
cpow(x::Float64, y::Float64) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)

# ------------------------------------------------------------------ host input

# whitespace-separated tokens, read in order (fscanf / operator>> style)
mutable struct Tokens
    s::String
    pos::Int
end
Tokens(s::String) = Tokens(s, 1)
function next_token(tk::Tokens)
    s = tk.s; n = ncodeunits(s); i = tk.pos
    while i <= n && isspace(Char(codeunit(s, i)))
        i += 1
    end
    j = i
    while j <= n && !isspace(Char(codeunit(s, j)))
        j += 1
    end
    tk.pos = j
    return SubString(s, i, j - 1)
end
next_f64(tk) = parse(Float64, next_token(tk))
next_f32(tk) = parse(Float32, next_token(tk))
next_int(tk) = parse(Int, next_token(tk))
# fscanf("%1d"): skip whitespace, one digit
function next_digit(tk::Tokens)
    s = tk.s; i = tk.pos
    while isspace(Char(codeunit(s, i)))
        i += 1
    end
    tk.pos = i + 1
    return Int(codeunit(s, i) - UInt8('0'))
end

# sscanf("%lf"/"%d") on a field value: the leading number of the string
function scan_number(T, v)
    m = match(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", v)
    m === nothing && return nothing
    return T === Float64 ? parse(Float64, m.captures[1]) : parse(T, m.captures[1])
end

struct Element
    z::Float64
    wa::Float64
    pz::Float64
    rhoz::Float64
end

mutable struct Medium
    name::String
    rho::Float64
    rlc::Float64
    ae::Float64
    ap::Float64
    ue::Float64
    up::Float64
    ne::Int
    elements::Vector{Element}
end

# fgets(buf, 80, f): at most 79 characters, up to and including '\n'
function cfgets(io::IO)
    eof(io) && return nothing
    buf = IOBuffer()
    n = 0
    while n < 79 && !eof(io)
        c = read(io, UInt8)
        write(buf, c); n += 1
        c == UInt8('\n') && break
    end
    return String(take!(buf))
end

# parse "NAME=value, NAME=value" fields as read_pegs_file does
function pegs_fields(line)
    out = Dict{String,String}()
    for entry in split(line, ',')
        p = findfirst('=', entry)
        p === nothing && continue
        out[replace(entry[1:p - 1], " " => "")] = entry[p + 1:end]
    end
    return out
end

function read_pegs_file(file, media_names)
    nmed = length(media_names)
    media = Vector{Medium}(undef, nmed)
    found = falses(nmed)
    io = IOBuffer(read(file))
    media_found = 0
    while media_found < nmed && !eof(io)
        line = cfgets(io)
        line === nothing && break
        startswith(line, " MEDIUM=") || continue
        name_ws = line[9:min(end, 32)]
        sp = findfirst(' ', name_ws)
        name = sp === nothing ? name_ws : name_ws[1:sp - 1]
        med_idx = findfirst(==(name), media_names)
        med_idx === nothing && continue
        m = Medium(name, 0, 0, 0, 0, 0, 0, 0, Element[])
        f = pegs_fields(cfgets(io))
        ok = true
        for (key, T, set) in (("RHO", Float64, v -> m.rho = v), ("NE", Int, v -> m.ne = v))
            haskey(f, key) || continue
            v = scan_number(T, f[key]); v === nothing ? (ok = false) : set(v)
        end
        ok || continue
        for _ in 1:m.ne
            ef = pegs_fields(cfgets(io))
            g(k) = scan_number(Float64, ef[k])
            push!(m.elements, Element(g("Z"), g("A"), g("PZ"), g("RHOZ")))
        end
        # fscanf("%lf %lf %lf %lf %lf\n"): five numbers, then skip whitespace
        rest = String(read(io))
        tk = Tokens(rest)
        m.rlc, m.ae, m.ap, m.ue, m.up = (next_f64(tk) for _ in 1:5)
        i = tk.pos
        while i <= ncodeunits(rest) && isspace(Char(codeunit(rest, i)))
            i += 1
        end
        io = IOBuffer(rest[i:end])
        found[med_idx] = true
        media[med_idx] = m
        media_found += 1
    end
    return media, found, media_found
end

function read_xsec_data(file)
    tk = Tokens(read(file, String))
    ndat = zeros(Int, MXELEMENT)
    data = Vector{Vector{NTuple{2,Float64}}}(undef, MXELEMENT)
    for i in 1:MXELEMENT
        n = next_int(tk)
        ndat[i] = n
        data[i] = [(next_f64(tk), next_f64(tk)) for _ in 1:n]
    end
    return ndat, data
end

function read_ff_data(file)
    tk = Tokens(read(file, String))
    xval = [next_f64(tk) for _ in 1:MXRAYFF]
    aff = zeros(MXELEMENT, MXRAYFF)
    for i in 1:MXELEMENT, j in 1:MXRAYFF
        aff[i, j] = next_f64(tk)
    end
    return xval, aff
end

function heap_sort!(values, indices)
    n = length(values)
    for i in 1:n
        indices[i] = i
    end
    n < 2 && return
    l = n ÷ 2 + 1
    idx = n
    while true
        if l > 1
            l -= 1
            last_value = values[l]; last_idx = l
        else
            last_value = values[idx]; last_idx = indices[idx]
            values[idx] = values[1]; indices[idx] = indices[1]
            idx -= 1
            if idx == 0
                values[1] = last_value; indices[1] = last_idx
                return
            end
        end
        i = l; j = 2 * l
        while true
            j > idx && break
            if j < idx && values[j] < values[j + 1]
                j += 1
            end
            if last_value < values[j]
                values[i] = values[j]; indices[i] = indices[j]
                i = j; j = 2 * j
            else
                j = idx + 1
            end
        end
        values[i] = last_value; indices[i] = last_idx
    end
end

function get_data(flag, ne, ndat, data, z_sorted, pz_sorted, ge)
    res = zeros(MXGE)
    for i in 1:ne
        z = unsafe_trunc(Int, z_sorted[i] + 0.5) - 1
        n = ndat[z + 1]
        local eth
        if flag == 0
            in_dat = copy(data[z + 1])
        else
            in_dat = Vector{NTuple{2,Float64}}(undef, n + 1)
            for j in 1:n
                in_dat[j + 1] = data[z + 1][j]
            end
            eth = flag == 1 ? 2.0 * Float64(ELECTRON_REST_MASS_FLOAT) : 4.0 * Float64(ELECTRON_REST_MASS_FLOAT)
            n += 1
            for j in 2:n
                in_dat[j] = (in_dat[j][1], in_dat[j][2] - 3.0 * clog(1.0 - eth / cexp(in_dat[j][1])))
            end
            in_dat[1] = (clog(eth), in_dat[2][2])
        end
        sig = 0.0
        for j in 0:MXGE - 1
            gle = (Float64(j) - ge[1]) / ge[2]
            e = cexp(gle)
            if gle < in_dat[1][1] || gle >= in_dat[n][1]
                if flag == 0
                    @printf("Energy %f is outside the available data range of %f to %f.\n", e, cexp(in_dat[1][1]), cexp(in_dat[n][1]))
                else
                    sig = gle < in_dat[1][1] ? 0.0 : cexp(in_dat[n][2])
                end
            else
                k = 0
                while k < n - 1
                    (gle >= in_dat[k + 1][1] && gle < in_dat[k + 2][1]) && break
                    k += 1
                end
                p = (gle - in_dat[k + 1][1]) / (in_dat[k + 2][1] - in_dat[k + 1][1])
                sig = cexp(p * in_dat[k + 2][2] + (1.0 - p) * in_dat[k + 1][2])
            end
            if flag != 0 && e > eth
                sig *= (1.0 - eth / e) * (1.0 - eth / e) * (1.0 - eth / e)
            end
            res[j + 1] += pz_sorted[i] * sig
        end
    end
    return res
end

function kn_sigma0(e)
    con = 0.1274783851f0
    ko = e / Float64(ELECTRON_REST_MASS_FLOAT)
    if ko < 0.01
        return 8.0 * con / 3.0 * (1.0 - ko * (2.0 - ko * (5.2 - 13.3 * ko))) / Float64(ELECTRON_REST_MASS_FLOAT)
    end
    c1 = 1.0 / (ko * ko)
    c2 = 1.0 - 2.0 * (1.0 + ko) * c1
    c3 = (1.0 + 2.0 * ko) * c1
    eps2 = 1.0
    eps1 = 1.0 / (1.0 + 2.0 * ko)
    return (c1 * (1.0 / eps1 - 1.0 / eps2) + c2 * clog(eps2 / eps1) + eps2 * (c3 + 0.5 * eps2) -
            eps1 * (c3 + 0.5 * eps1)) / e * Float64(con)
end

f2(a, b) = (Float32(a), Float32(b))

function init_user_photon(media)
    nmed = length(media)
    photo_ndat, photo = read_xsec_data(datapath(photon_xsections * "_photo.data"))
    ray_ndat, ray = read_xsec_data(datapath(photon_xsections * "_rayleigh.data"))
    pair_ndat, pair = read_xsec_data(datapath(photon_xsections * "_pair.data"))
    trip_ndat, trip = read_xsec_data(datapath(photon_xsections * "_triplet.data"))
    h_ge = Vector{NTuple{2,Float64}}(undef, nmed)
    h_gmfp = Vector{NTuple{2,Float64}}(undef, nmed * MXGE)
    h_gbr1 = similar(h_gmfp); h_gbr2 = similar(h_gmfp); h_cohe = similar(h_gmfp)
    for i in 1:nmed
        m = media[i]
        gy = Float64(MXGE - 1) / clog(m.up / m.ap)
        gx = -gy * clog(m.ap)
        h_ge[i] = (gx, gy)
        sumA = 0.0; sumZ = 0.0
        z_sorted = zeros(m.ne)
        for j in 1:m.ne
            z_sorted[j] = m.elements[j].z
            sumA += m.elements[j].pz * m.elements[j].wa
            sumZ += m.elements[j].pz * m.elements[j].z
        end
        con2 = m.rho / (sumA * Float64(1.6605655f0))
        sorted = zeros(Int, m.ne)
        heap_sort!(z_sorted, sorted)
        pz_sorted = [m.elements[sorted[j]].pz for j in 1:m.ne]
        sig_photo = get_data(0, m.ne, photo_ndat, photo, z_sorted, pz_sorted, h_ge[i])
        sig_ray = get_data(0, m.ne, ray_ndat, ray, z_sorted, pz_sorted, h_ge[i])
        sig_pair = get_data(1, m.ne, pair_ndat, pair, z_sorted, pz_sorted, h_ge[i])
        sig_trip = get_data(2, m.ne, trip_ndat, trip, z_sorted, pz_sorted, h_ge[i])
        gmfp_old = gbr1_old = gbr2_old = cohe_old = 0.0
        gle = gmfp = gbr1 = gbr2 = cohe = 0.0
        base = (i - 1) * MXGE
        for j in 0:MXGE - 1
            gle = (Float64(j) - gx) / gy
            e = cexp(gle)
            sig_kn = sumZ * kn_sigma0(e)
            sig_p = sig_pair[j + 1] + sig_trip[j + 1]
            sigma = sig_kn + sig_p + sig_photo[j + 1]
            gmfp = 1.0 / (sigma * con2)
            gbr1 = sig_p / sigma
            gbr2 = gbr1 + sig_kn / sigma
            cohe = sigma / (sig_ray[j + 1] + sigma)
            if j > 0
                k = base + j   # 1-based index of entry j - 1
                y = (gmfp - gmfp_old) * gy; h_gmfp[k] = (gmfp - y * gle, y)
                y = (gbr1 - gbr1_old) * gy; h_gbr1[k] = (gbr1 - y * gle, y)
                y = (gbr2 - gbr2_old) * gy; h_gbr2[k] = (gbr2 - y * gle, y)
                y = (cohe - cohe_old) * gy; h_cohe[k] = (cohe - y * gle, y)
            end
            gmfp_old = gmfp; gbr1_old = gbr1; gbr2_old = gbr2; cohe_old = cohe
        end
        k = base + MXGE
        y = h_gmfp[k - 1][2]; h_gmfp[k] = (gmfp - y * gle, y)
        y = h_gbr1[k - 1][2]; h_gbr1[k] = (gbr1 - y * gle, y)
        y = h_gbr2[k - 1][2]; h_gbr2[k] = (gbr2 - y * gle, y)
        y = h_cohe[k - 1][2]; h_cohe[k] = (cohe - y * gle, y)
    end
    cv(v) = [f2(a...) for a in v]
    return cv(h_ge), cv(h_gmfp), cv(h_gbr1), cv(h_gbr2), cv(h_cohe)
end

function init_rayleigh_data(media)
    nmed = length(media)
    xval, aff = read_ff_data(datapath(atomic_ff_file))
    h_ff = zeros(MXRAYFF * nmed); h_xgrid = zeros(MXRAYFF * nmed); h_fcum = zeros(MXRAYFF * nmed)
    h_b = zeros(MXRAYFF * nmed); h_c = zeros(MXRAYFF * nmed)
    h_i = zeros(UInt32, RAYCDFSIZE * nmed)
    h_pe = zeros(MXGE * nmed)
    h_pmax = Vector{NTuple{2,Float64}}(undef, MXGE * nmed)
    for i in 0:nmed - 1
        m = media[i + 1]
        R = i * MXRAYFF
        for j in 0:MXRAYFF - 1
            ff_val = 0.0
            h_xgrid[R + j + 1] = xval[j + 1]
            for k in 1:m.ne
                z = unsafe_trunc(Int, m.elements[k].z) - 1
                ff_val += m.elements[k].pz * aff[z + 1, j + 1] * aff[z + 1, j + 1]
            end
            h_ff[R + j + 1] = sqrt(ff_val)
        end
        if h_xgrid[R + 1] < 1e-6
            h_xgrid[R + 1] = Float64(0.0001f0)
        end
        gy = Float64(MXGE - 1) / clog(m.up / m.ap)
        gx = -gy * clog(m.ap)
        emin = cexp(-gx / gy)
        emax = cexp((Float64(MXGE) - 1.0 - gx) / gy)
        for j in 0:MXRAYFF - 1
            if reinterpret(UInt64, h_ff[R + j + 1]) == 0
                h_ff[R + j + 1] = reinterpret(Float64, UInt64(1))
            end
        end
        sum0 = 0.0
        h_fcum[R + 1] = 0.0
        for j in 0:MXRAYFF - 2
            b = clog(h_ff[R + j + 2] / h_ff[R + j + 1]) / clog(h_xgrid[R + j + 2] / h_xgrid[R + j + 1])
            h_b[R + j + 1] = b
            x1 = h_xgrid[R + j + 1]; x2 = h_xgrid[R + j + 2]
            pow_x1 = cpow(x1, 2.0 * b); pow_x2 = cpow(x2, 2.0 * b)
            sum0 += h_ff[R + j + 1] * h_ff[R + j + 1] * (x2 * x2 * pow_x2 - x1 * x1 * pow_x1) / ((1.0 + b) * pow_x1)
            h_fcum[R + j + 2] = sum0
        end
        h_b[R + MXRAYFF] = 0.0
        dle = clog(emax / emin) / (Float64(MXGE) - 1.0)
        idx = 1
        G = i * MXGE
        for j in 1:MXGE
            e = emin * cexp(dle * (Float64(j) - 1.0))
            xmax = 20.607544 * 2.0 * e / ELECTRON_REST_MASS_DOUBLE
            k = 1
            while k <= MXRAYFF - 1
                (xmax >= h_xgrid[R + k] && xmax < h_xgrid[R + k + 1]) && break
                k += 1
            end
            idx = k
            b = h_b[R + idx]
            x1 = h_xgrid[R + idx]; x2 = xmax
            pow_x1 = cpow(x1, 2.0 * b); pow_x2 = cpow(x2, 2.0 * b)
            h_pe[G + j] = h_fcum[R + idx] + h_ff[R + idx] * h_ff[R + idx] * (x2 * x2 * pow_x2 - x1 * x1 * pow_x1) / ((1.0 + b) * pow_x1)
        end
        h_i[i * RAYCDFSIZE + RAYCDFSIZE] = idx
        anorm = 1.0 / sqrt(h_pe[G + MXGE])
        anorm1 = 1.005 / h_pe[G + MXGE]
        anorm2 = 1.0 / h_pe[G + MXGE]
        for j in 1:MXGE
            h_pe[G + j] *= anorm1
            h_pe[G + j] > 1.0 && (h_pe[G + j] = 1.0)
        end
        for j in 1:MXRAYFF
            h_ff[R + j] *= anorm
            h_fcum[R + j] *= anorm2
            h_c[R + j] = (1.0 + h_b[R + j]) / ((h_xgrid[R + j] * h_ff[R + j]) * (h_xgrid[R + j] * h_ff[R + j]))
        end
        dw = 1.0 / (Float64(RAYCDFSIZE) - 1.0)
        xold = h_xgrid[R + 1]
        ibin = 1
        b = h_b[R + 1]
        pow_x1 = cpow(h_xgrid[R + 1], 2.0 * b)
        h_i[R + 1] = 1
        for j in 2:RAYCDFSIZE - 1
            w = dw
            while true
                x1 = xold
                x2 = h_xgrid[R + ibin + 1]
                t = x1 * x1 * cpow(x1, 2.0 * b)
                pow_x2 = cpow(x2, 2.0 * b)
                aux = h_ff[R + ibin] * h_ff[R + ibin] * (x2 * x2 * pow_x2 - t) / ((1.0 + b) * pow_x1)
                if aux > w
                    xold = cexp(clog(t + w * (1.0 + b) * pow_x1 / (h_ff[R + ibin] * h_ff[R + ibin])) / (2.0 + 2.0 * b))
                    h_i[i * RAYCDFSIZE + j] = ibin
                    break
                end
                w -= aux
                xold = x2
                ibin += 1
                b = h_b[R + ibin]
                pow_x1 = cpow(xold, 2.0 * b)
            end
        end
        for j in 1:MXRAYFF
            h_b[R + j] = 0.5 / (1.0 + h_b[R + j])
        end
        for j in 0:MXGE - 2
            gle = (Float64(j) - gx) / gy
            y = (h_pe[G + j + 2] - h_pe[G + j + 1]) * gy
            h_pmax[G + j + 1] = (h_pe[G + j + 1] - y * gle, y)
        end
        h_pmax[G + MXGE] = h_pmax[G + MXGE - 1]
    end
    rd = [(Float32(h_xgrid[k]), Float32(h_fcum[k]), Float32(h_b[k]), Float32(h_c[k])) for k in 1:nmed * MXRAYFF]
    return rd, h_i, [f2(a...) for a in h_pmax]
end

function init_media(media_names)
    media, found, media_found = read_pegs_file(datapath(pegs_file), media_names)
    nmed = length(media_names)
    if media_found < nmed
        print(nmed - media_found > 1 ? "\nERROR: The following media were not found or could not be read from the PEGS file:" :
              "\nERROR: The following mediun was not found or could not be read from the PEGS file:")
        for i in 1:nmed
            found[i] || print(" ", media_names[i])
        end
        exit(10029)
    end
    return media, init_user_photon(media), init_rayleigh_data(media)
end

struct RegionData
    med::UInt16
    flags::UInt16
    rhof::Float32
    pcut::Float32
    ecut::Float32
end

function init_phantom()
    tk = Tokens(read(datapath(egsphant_file), String))
    nmed = next_int(tk)
    names = String[]
    # the names are whole lines: read them line by line after the count line
    lines = split(tk.s, '\n')
    li = 2
    for _ in 1:nmed
        push!(names, filter(c -> c >= ' ', lines[li])); li += 1
    end
    li += 1   # dummy line
    tk.pos = sum(ncodeunits(lines[k]) + 1 for k in 1:li - 1) + 1
    nx, ny, nz = next_int(tk), next_int(tk), next_int(tk)
    x_bounds = [next_f32(tk) for _ in 0:nx]
    y_bounds = [next_f32(tk) for _ in 0:ny]
    z_bounds = [next_f32(tk) for _ in 0:nz]
    media_indices = [next_digit(tk) for _ in 1:nx * ny * nz]   # x fastest, then y, then z
    densities = [next_f32(tk) for _ in 1:nx * ny * nz]
    media, photon, rayleigh = init_media(names)
    nreg = nx * ny * nz
    regions = Vector{RegionData}(undef, nreg + 1)
    regions[1] = RegionData(VACUUM, 0, 0.0f0, 0.0f0, 0.0f0)
    for i in 1:nreg
        med = (media_indices[i] - 1) % UInt16
        if med == VACUUM
            regions[i + 1] = RegionData(med, 0, 0.0f0, 0.0f0, 0.0f0)
        else
            m = media[med + 1]
            rhof = densities[i] == 0.0f0 ? 1.0f0 : densities[i] / Float32(m.rho)
            regions[i + 1] = RegionData(med, f_rayleigh, rhof, Float32(m.ap), Float32(m.ae))
        end
    end
    return (nx, ny, nz), x_bounds, y_bounds, z_bounds, regions, photon, rayleigh
end

function init_MTs(seed::UInt32)
    raw = reinterpret(UInt32, read(datapath(MT_params_file)))
    params = zeros(UInt32, 4 * NUM_WARPS)
    statuses = zeros(UInt32, MT_NUM_STATUS * NUM_WARPS)
    tables = zeros(UInt32, 32 * NUM_WARPS)
    for g in 0:NUM_WARPS - 1
        inp = raw[g * 15 + 1:g * 15 + 15]   # mexp bit_size id M sh1 sh2 tbl[4] tmp_tbl[4] mask
        tbl = inp[7:10]; tmp_tbl = inp[11:14]
        rec = zeros(UInt32, 16); tem = zeros(UInt32, 16)
        for i in 1:MT_TABLE_SIZE - 1
            j = 1; k = 0
            while j <= i
                if i & j != 0
                    rec[i + 1] ⊻= tbl[k + 1]
                    tem[i + 1] ⊻= tmp_tbl[k + 1]
                end
                j <<= 1; k += 1
            end
        end
        for i in 1:MT_TABLE_SIZE
            tem[i] = (tem[i] >> 9) | 0x3F800001
        end
        tables[g * 32 + 1:g * 32 + 16] = rec
        tables[g * 32 + 17:g * 32 + 32] = tem
        params[g * 4 + 1:g * 4 + 4] = [inp[4], inp[5], inp[6], inp[15]]   # M sh1 sh2 mask
        hidden_seed = rec[5] ⊻ (rec[9] << 16)
        tmp = hidden_seed
        tmp += tmp >> 16
        tmp += tmp >> 8
        st = view(statuses, g * MT_NUM_STATUS + 1:g * MT_NUM_STATUS + MT_N)
        fill!(st, (tmp & 0xFF) * 0x01010101)
        st[1] = seed
        st[2] = hidden_seed
        for i in 1:MT_N - 1
            st[i + 1] ⊻= 0x6C078965 * (st[i] ⊻ (st[i] >> 30)) + UInt32(i)
        end
    end
    return params, statuses, tables
end

function init_source()
    lines = readlines(datapath(spec_file))
    tk = Tokens(join(lines[2:end], '\n'))
    nbin = next_int(tk); dum = next_f64(tk); mode = next_int(tk)
    f_array = zeros(nbin + 1)   # + 1: the original reads f[nbin] past its end (zero here)
    if mode == 0 || mode == 1
        en_array = zeros(nbin + 2); en_array[1] = dum; ibin = 1   # + 1 past the end, read as zero
    else
        en_array = zeros(nbin + 1); ibin = 0
    end
    for j in 0:nbin - 1
        en_array[ibin + 1] = next_f64(tk); f_array[j + 1] = next_f64(tk); ibin += 1
        if mode == 0
            f_array[j + 1] /= (en_array[ibin] - en_array[ibin - 1])
        end
    end
    itype = mode == 2 ? 0 : 1
    nb = itype == 1 ? nbin + 1 : nbin
    n = nb; np = n
    xi = zeros(n + 1); fi = zeros(n); wi = zeros(n); bin = zeros(Int32, n)
    for i in 1:np
        xi[i] = en_array[i]; fi[i] = f_array[i]
    end
    itype != 0 && (xi[np + 1] = en_array[np + 1])
    fcum = zeros(np); not_done = trues(np)
    s = 0.0; s1 = 0.0
    for i in 1:np
        fcum[i] = itype == 0 ? fi[i] : fi[i] * (xi[i + 1] - xi[i])
        s += fcum[i]; wi[i] = 1; bin[i] = 0
    end
    s /= np
    for _ in 1:np - 1
        jh = 1
        while jh <= np - 1
            (not_done[jh] && fcum[jh] > s) && break
            jh += 1
        end
        jl = 1
        while jl <= np - 1
            (not_done[jl] && fcum[jl] < s) && break
            jl += 1
        end
        aux = s - fcum[jl]
        fcum[jh] -= aux; not_done[jl] = false
        wi[jl] = fcum[jl] / s; bin[jl] = jh - 1
    end
    # device xi gets one zero past the end: the original's kernel can read xi[n]
    return n, vcat(Float32.(xi[1:n]), 0.0f0), Float32.(wi), bin
end

# ------------------------------------------------------------------ device

struct Consts
    src_n::UInt32
    src_point::NTuple{3,Float32}
    rect_z::Float32
    rect_min::NTuple{2,Float32}
    rect_size::NTuple{2,Float32}
    rect_area::Float32
    det_center::NTuple{3,Float32}
    det_d::NTuple{2,Float32}
    det_N::NTuple{2,UInt32}
    ph_N::NTuple{3,UInt32}
end

struct Particle
    status::UInt8
    charge::Int8
    e::Float32
    wt::Float32
    region::UInt32
    latch::UInt32
    x::Float32
    y::Float32
    z::Float32
    u::Float32
    v::Float32
    w::Float32
end

# per-group shared buffer (UInt32 words)
const SH_ST = 0      # MT status, MT_N words
const SH_RA = 104    # random array, 96 floats as bits
const SH_TB = 200    # recursion[16], tempering[16]
const SH_PAR = 232   # M sh1 sh2 mask
const SH_VT = 236    # 3 vote counters (ring)
const SH_WL = 240    # weight list, 32 floats as bits
const SH_RC = 272    # per-lane vote round
const SH_RI = 304    # per-lane random index (all lanes hold the warp's value)
const SH_LEN = 336

@inline shget(sh, k) = @inbounds sh[k + 1]
@inline shset!(sh, k, v) = (@inbounds sh[k + 1] = v; nothing)

# One warp vote: every lane adds val; returns the warp total. A ring of 3
# counters, lane 0 clearing the one used by the previous vote, needs one barrier.
@inline function vote(sh, t::Int32, val::UInt32)
    r = shget(sh, SH_RC + t)
    shset!(sh, SH_RC + t, r + 0x00000001)
    s = SH_VT + Int32(r % 0x00000003)
    @inbounds JACC.@atomic :monotonic sh[s + 1] += val
    JACC.sync_workgroup()
    v = shget(sh, s)
    if t == 0
        shset!(sh, SH_VT + Int32((r + 0x00000002) % 0x00000003), 0x00000000)
    end
    return v
end
@inline vote_all(sh, t, flag::Bool) = vote(sh, t, UInt32(flag)) == 0x00000020

# MT_generate_array: the warp-synchronous MTGP update; each 32-wide step reads
# the old status words of all lanes before any lane writes.
@inline function mt_step(sh, i::Int32, M::Int32, mask::UInt32, sh1::UInt32, sh2::UInt32, wrap::Bool)
    N = Int32(MT_N)
    i1 = i + Int32(1); iM = i + M; iM1 = i + M - Int32(1)
    if wrap
        i1 >= N && (i1 -= N)
        iM >= N && (iM -= N)
        iM1 >= N && (iM1 -= N)
    end
    x = (shget(sh, SH_ST + i) & mask) ⊻ shget(sh, SH_ST + i1)
    x ⊻= x << (sh1 & 0x1f)
    x ⊻= shget(sh, SH_ST + iM) >> (sh2 & 0x1f)
    x ⊻= shget(sh, SH_TB + Int32(x & 0x0f))
    tt = shget(sh, SH_ST + iM1)
    tt ⊻= tt >> 16
    tt ⊻= tt >> 8
    tt = ((x >> 9) ⊻ shget(sh, SH_TB + Int32(16) + Int32(tt & 0x0f))) | 0x00000001
    return x, tt
end

@inline function mt_generate!(sh, t::Int32)
    M = reinterpret(Int32, shget(sh, SH_PAR))
    sh1 = shget(sh, SH_PAR + 1); sh2 = shget(sh, SH_PAR + 2); mask = shget(sh, SH_PAR + 3)
    NR = Int32(WARP_SIZE * MT_NUM_PER_THREAD)
    first_bound = min(Int32(MT_N) - M, NR)
    base = Int32(0)
    while base < first_bound
        i = base + t
        active = i < first_bound
        x = tt = 0x00000000
        if active
            x, tt = mt_step(sh, i, M, mask, sh1, sh2, false)
        end
        JACC.sync_workgroup()
        if active
            shset!(sh, SH_RA + i, reinterpret(UInt32, reinterpret(Float32, tt) - 1.0f0))
            shset!(sh, SH_ST + i, x)
        end
        JACC.sync_workgroup()
        base += Int32(WARP_SIZE)
    end
    base = first_bound
    while base < Int32(MT_N)
        i = base + t
        active = i < Int32(MT_N)
        x = tt = 0x00000000
        if active
            x, tt = mt_step(sh, i, M, mask, sh1, sh2, true)
        end
        JACC.sync_workgroup()
        if active
            if i < NR
                shset!(sh, SH_RA + i, reinterpret(UInt32, reinterpret(Float32, tt) - 1.0f0))
            end
            shset!(sh, SH_ST + i, x)
        end
        JACC.sync_workgroup()
        base += Int32(WARP_SIZE)
    end
end

@inline function get_rand(sh, t::Int32)
    i = reinterpret(Int32, shget(sh, SH_RI + t)) + Int32(1)
    if i >= Int32(MT_NUM_PER_THREAD)
        mt_generate!(sh, t)
        i = Int32(0)
    end
    shset!(sh, SH_RI + t, reinterpret(UInt32, i))
    return reinterpret(Float32, shget(sh, SH_RA + i * Int32(WARP_SIZE) + t))
end

@inline fmaxf(a::Float32, b::Float32) = isnan(a) ? b : (isnan(b) ? a : max(a, b))
@inline f2i(x::Float32) = unsafe_trunc(Int32, x)

@inline function almost_equal(A::Float32, B::Float32)
    a = reinterpret(Int32, A)
    a < 0 && (a = reinterpret(Int32, 0x80000000 - reinterpret(UInt32, a)))
    b = reinterpret(Int32, B)
    b < 0 && (b = reinterpret(Int32, 0x80000000 - reinterpret(UInt32, b)))
    return abs(a - b) <= Int32(20)
end

@inline function is_where(p::Float32, nreg::UInt32, bounds)
    @inbounds ((p < bounds[1]) || (p > bounds[nreg + 1])) && return Int32(-1)
    nreg == 1 && return Int32(0)
    ml = Int32(0); mu = reinterpret(Int32, nreg)
    while mu - ml > 1
        mav = (ml + mu) ÷ Int32(2)
        @inbounds if p <= bounds[mav + 1]
            mu = mav
        else
            ml = mav
        end
    end
    return mu - Int32(1)
end

# howfar: distance t to the next voxel boundary and the region entered
@inline function howfar(D, C::Consts, p::Particle, t::Float32)
    xb = D.x_bounds; yb = D.y_bounds; zb = D.z_bounds
    Nx, Ny, Nz = C.ph_N
    if p.region > 0
        ir = p.region - 0x00000001
        iz = reinterpret(Int32, ir ÷ (Nx * Ny))
        ir -= reinterpret(UInt32, iz) * Nx * Ny
        iy = reinterpret(Int32, ir ÷ Nx)
        ix = reinterpret(Int32, ir) - iy * reinterpret(Int32, Nx)
        inew = p.region
        @inbounds begin
            if p.u > 0.0f0
                d = (xb[ix + 2] - p.x) / p.u
                if d <= t
                    t = d; inew = ix + 1 < reinterpret(Int32, Nx) ? p.region + 0x00000001 : 0x00000000
                end
            elseif p.u < 0.0f0
                d = (xb[ix + 1] - p.x) / p.u
                if d <= t
                    t = d; inew = ix - 1 >= 0 ? p.region - 0x00000001 : 0x00000000
                end
            end
            if p.v > 0.0f0
                d = (yb[iy + 2] - p.y) / p.v
                if d <= t
                    t = d; inew = iy + 1 < reinterpret(Int32, Ny) ? p.region + Nx : 0x00000000
                end
            elseif p.v < 0.0f0
                d = (yb[iy + 1] - p.y) / p.v
                if d <= t
                    t = d; inew = iy - 1 >= 0 ? p.region - Nx : 0x00000000
                end
            end
            if p.w > 0.0f0
                d = (zb[iz + 2] - p.z) / p.w
                if d <= t
                    t = d; inew = iz + 1 < reinterpret(Int32, Nz) ? p.region + Nx * Ny : 0x00000000
                end
            elseif p.w < 0.0f0
                d = (zb[iz + 1] - p.z) / p.w
                if d <= t
                    t = d; inew = iz - 1 >= 0 ? p.region - Nx * Ny : 0x00000000
                end
            end
        end
        return inew, t
    end
    NxI = reinterpret(Int32, Nx); NyI = reinterpret(Int32, Ny)
    t1 = 0.0f0
    ix = Int32(-1)
    @inbounds if p.x <= xb[1] && p.u > 0.0f0
        t1 = (xb[1] - p.x) / p.u; ix = Int32(0)
    elseif p.x >= xb[Nx + 1] && p.u < 0.0f0
        t1 = (xb[Nx + 1] - p.x) / p.u; ix = NxI - Int32(1)
    end
    if ix >= 0 && t1 <= t
        iy = is_where(p.y + p.v * t1, Ny, yb)
        if iy >= 0
            iz = is_where(p.z + p.w * t1, Nz, zb)
            if iz >= 0
                return reinterpret(UInt32, ix + iy * NxI + iz * NxI * NyI + Int32(1)), t1
            end
        end
    end
    iy = Int32(-1)
    @inbounds if p.y <= yb[1] && p.v > 0.0f0
        t1 = (yb[1] - p.y) / p.v; iy = Int32(0)
    elseif p.y >= yb[Ny + 1] && p.v < 0.0f0
        t1 = (yb[Ny + 1] - p.y) / p.v; iy = NyI - Int32(1)
    end
    if iy >= 0 && t1 <= t
        ix = is_where(p.x + p.u * t1, Nx, xb)
        if ix >= 0
            iz = is_where(p.z + p.w * t1, Nz, zb)
            if iz >= 0
                return reinterpret(UInt32, ix + iy * NxI + iz * NxI * NyI + Int32(1)), t1
            end
        end
    end
    iz = Int32(-1)
    @inbounds if p.z <= zb[1] && p.w > 0.0f0
        t1 = (zb[1] - p.z) / p.w; iz = Int32(0)
    elseif p.z >= zb[Nz + 1] && p.w < 0.0f0
        t1 = (zb[Nz + 1] - p.z) / p.w; iz = reinterpret(Int32, Nz) - Int32(1)
    end
    if iz >= 0 && t1 <= t
        ix = is_where(p.x + p.u * t1, Nx, xb)
        if ix >= 0
            iy = is_where(p.y + p.v * t1, Ny, yb)
            if iy >= 0
                return reinterpret(UInt32, ix + iy * NxI + iz * NxI * NyI + Int32(1)), t1
            end
        end
    end
    return 0x00000000, t
end

# uphi21 (all lanes)
@inline function uphi21(sh, t, costhe::Float32, sinthe::Float32, p::Particle, process::Bool)
    r1 = get_rand(sh, t)
    process || return p
    phi = 2.0f0 * 3.14159265f0 * r1
    sinphi = Base.FastMath.sin_fast(phi)
    cosphi = Base.FastMath.cos_fast(phi)
    u = p.u; v = p.v; w = p.w
    sinps2 = u * u + v * v
    if sinps2 < SMALL_POLAR_ANGLE_THRESHOLD
        nu = sinthe * cosphi; nv = sinthe * sinphi; nw = w * costhe
    else
        sinpsi = sqrt(sinps2)
        us = sinthe * cosphi
        vs = sinthe * sinphi
        sindel = v / sinpsi
        cosdel = u / sinpsi
        nu = w * cosdel * us - sindel * vs + u * costhe
        nv = w * sindel * us + cosdel * vs + v * costhe
        nw = -sinpsi * us + w * costhe
    end
    return Particle(p.status, p.charge, p.e, p.wt, p.region, p.latch, p.x, p.y, p.z, nu, nv, nw)
end

@inline function score_pixel(D, C::Consts, b::Int32, x::Int32, y::Int32, cat::Int32, wt::Float32, e::Float32)
    Nx = reinterpret(Int32, C.det_N[1]); Ny = reinterpret(Int32, C.det_N[2])
    if x >= 0 && x < Nx && y >= 0 && y < Ny
        k = (b * Int32(NUM_DETECTOR_CAT) + cat) * Nx * Ny + y * Nx + x + Int32(1)
        @inbounds JACC.@atomic :monotonic D.scores_count[k] += wt
        @inbounds JACC.@atomic :monotonic D.scores_energy[k] += e
    end
end

@inline function new_particle(sh, t, D, C::Consts, p::Particle, process::Bool)
    r1 = get_rand(sh, t)
    r2 = get_rand(sh, t)
    r3 = get_rand(sh, t)
    r4 = get_rand(sh, t)
    if !process
        shset!(sh, SH_WL + t, reinterpret(UInt32, 0.0f0))
        return p
    end
    aj = r3 * Float32(C.src_n)
    j = f2i(aj)
    aj -= Float32(j)
    @inbounds if aj > D.src_wi[j + 1]
        j = D.src_bin[j + 1]
    end
    @inbounds x = D.src_xi[j + 1]
    @inbounds dx = D.src_xi[j + 2] - x
    e = x + dx * r4
    px, py, pz = C.src_point
    tx = C.rect_min[1] + C.rect_size[1] * r1
    ty = C.rect_min[2] + C.rect_size[2] * r2
    tz = C.rect_z
    u = tx - px; v = ty - py; w = tz - pz
    d2i = 1.0f0 / (u * u + v * v + w * w)
    di = sqrt(d2i)
    u *= di; v *= di; w *= di
    wt = C.rect_area * abs(w) * d2i
    shset!(sh, SH_WL + t, reinterpret(UInt32, wt))
    return Particle(p_photon_step, Int8(0), e, wt, 0x00000000, 0x00000000, px, py, pz, u, v, w)
end

@inline function user_discard(D, C::Consts, b::Int32, p::Particle)
    p = Particle(p_empty, p.charge, p.e, p.wt, p.region, p.latch, p.x, p.y, p.z, p.u, p.v, p.w)
    (p.charge != 0 || p.region != 0 || p.w == 0.0f0) && return p
    delta = (C.det_center[3] - p.z) / p.w
    delta < 0.0f0 && return p
    posx = p.x + delta * p.u
    posy = p.y + delta * p.v
    pixx = (posx - C.det_center[1]) / C.det_d[1] + Float32(C.det_N[1]) / 2.0f0
    pixy = (posy - C.det_center[2]) / C.det_d[2] + Float32(C.det_N[2]) / 2.0f0
    lx = floor(pixx); ly = floor(pixy); ux = ceil(pixx); uy = ceil(pixy)
    split = Int32(0)
    if almost_equal(pixx, lx)
        split += Int32(1); px = f2i(lx)
    elseif almost_equal(pixx, ux)
        split += Int32(1); px = f2i(ux)
    else
        px = f2i(lx)
    end
    if almost_equal(pixy, ly)
        split += Int32(2); py = f2i(ly)
    elseif almost_equal(pixy, uy)
        split += Int32(2); py = f2i(uy)
    else
        py = f2i(ly)
    end
    num_compton = p.latch & 0xFFFF
    num_rayleigh = (p.latch >> 16) & 0xFFFF
    cat = (num_compton == 0 && num_rayleigh == 0) ? Int32(0) :
          (num_compton == 1 && num_rayleigh == 0) ? Int32(1) :
          (num_compton == 0 && num_rayleigh == 1) ? Int32(2) : Int32(3)
    wt = p.wt; e = p.e
    if split == 0
        score_pixel(D, C, b, px, py, cat, wt, e * wt)
    elseif split == 1
        wt /= 2.0f0; e *= wt
        score_pixel(D, C, b, px, py, cat, wt, e)
        score_pixel(D, C, b, px - Int32(1), py, cat, wt, e)
    elseif split == 2
        wt /= 2.0f0; e *= wt
        score_pixel(D, C, b, px, py, cat, wt, e)
        score_pixel(D, C, b, px, py - Int32(1), cat, wt, e)
    else
        wt /= 4.0f0; e *= wt
        score_pixel(D, C, b, px, py, cat, wt, e)
        score_pixel(D, C, b, px - Int32(1), py, cat, wt, e)
        score_pixel(D, C, b, px, py - Int32(1), cat, wt, e)
        score_pixel(D, C, b, px - Int32(1), py - Int32(1), cat, wt, e)
    end
    return Particle(p.status, p.charge, e, wt, p.region, p.latch, p.x, p.y, p.z, p.u, p.v, p.w)
end

@inline function photon_step(sh, t, D, C::Consts, p::Particle, process::Bool)
    @inbounds reg = D.region_data[p.region + 1]
    status = p.status
    if process
        if p.e <= reg.pcut
            status = p_cutoff_discard
        elseif p.wt <= 0.0f0
            status = p_user_discard
        end
    end
    r1 = get_rand(sh, t)
    dpmfp = -log(r1)
    gle = log(p.e)
    lgle = Int32(0)
    gmfp_val = 0.0f0
    cohfac = 0.0f0
    old_medium = reg.med
    region = p.region
    x = p.x; y = p.y; z = p.z
    if process && status == p_photon_step
        if reg.med == VACUUM
            tstep = VACUUM_STEP
        else
            med = Int32(reg.med)
            @inbounds ge_dat = D.ge[med + 1]
            lgle = f2i(ge_dat[1] + ge_dat[2] * gle)
            @inbounds gmfp_dat = D.gmfp[med * Int32(MXGE) + lgle + 1]
            gmfpr0 = gmfp_dat[1] + gmfp_dat[2] * gle
            gmfp_val = gmfpr0 / reg.rhof
            if (reg.flags & f_rayleigh) > 0
                @inbounds cohe_dat = D.cohe[med * Int32(MXGE) + lgle + 1]
                cohfac = cohe_dat[1] + cohe_dat[2] * gle
                gmfp_val *= cohfac
            end
            tstep = gmfp_val * dpmfp
        end
        new_region, tstep = howfar(D, C, p, tstep)
        idisc = Int32(0)
        if new_region == 0
            idisc = reg.med == VACUUM ? Int32(1) : Int32(-1)
        end
        if idisc > 0
            region = 0x00000000
            status = p_user_discard
        else
            x += p.u * tstep
            y += p.v * tstep
            z += p.w * tstep
            if reg.med != VACUUM
                dpmfp = fmaxf(0.0f0, dpmfp - tstep / gmfp_val)
            end
            old_medium = reg.med
            if new_region != region
                region = new_region
                @inbounds reg = D.region_data[new_region + 1]
            end
            if p.e <= reg.pcut
                status = p_cutoff_discard
            elseif idisc < 0
                status = p_user_discard
            end
        end
    end
    proc = process && status == p_photon_step
    if proc && (reg.med != old_medium || reg.med == VACUUM || dpmfp >= EPSGMFP)
        status = p_photon_step
        proc = false
    end
    r2 = get_rand(sh, t)
    if proc && (reg.flags & f_rayleigh) > 0
        if r2 < 1.0f0 - cohfac
            status = p_rayleigh
            proc = false
        end
    end
    r3 = get_rand(sh, t)
    if proc
        med = Int32(reg.med)
        @inbounds gbr1_dat = D.gbr1[med * Int32(MXGE) + lgle + 1]
        gbr1_val = gbr1_dat[1] + gbr1_dat[2] * gle
        @inbounds gbr2_dat = D.gbr2[med * Int32(MXGE) + lgle + 1]
        gbr2_val = gbr2_dat[1] + gbr2_dat[2] * gle
        if r3 <= gbr1_val && p.e > 2.0f0 * ELECTRON_REST_MASS_FLOAT
            status = p_pair
        else
            status = r3 < gbr2_val ? p_compton : p_photo
        end
    end
    return Particle(status, p.charge, p.e, p.wt, region, p.latch, x, y, z, p.u, p.v, p.w)
end

@inline function rayleigh(sh, t, D, p::Particle, process::Bool)
    med = Int32(0)
    status = p.status; latch = p.latch
    if process
        @inbounds med = Int32(D.region_data[p.region + 1].med)
        status = p_photon_step
        latch += UInt32(1) << 16
    end
    xmax = 0.0f0
    pmax_val = 0.0f0
    if process
        gle = log(p.e)
        @inbounds ge_dat = D.ge[med + 1]
        lgle = f2i(ge_dat[1] + ge_dat[2] * gle)
        @inbounds pmax_dat = D.pmax[med * Int32(MXGE) + lgle + 1]
        pmax_val = pmax_dat[1] + pmax_dat[2] * gle
        xmax = HC_INVERSE * p.e
    end
    dwi = Int32(RAYCDFSIZE - 1)
    xv = 0.0f0
    costhe = 0.0f0
    costhe2 = 0.0f0
    loop_done = !process
    while true
        inner_loop_done = loop_done
        while true
            r1 = get_rand(sh, t)
            if !inner_loop_done
                temp = r1 * pmax_val
                ibin = f2i(temp * Float32(dwi))
                @inbounds ib = reinterpret(Int32, D.i_array[med * Int32(RAYCDFSIZE) + ibin + 1]) - Int32(1)
                @inbounds next_ib = reinterpret(Int32, D.i_array[med * Int32(RAYCDFSIZE) + ibin + 2]) - Int32(1)
                if next_ib > ib
                    while true
                        @inbounds rd = D.rayleigh_data[med * Int32(MXRAYFF) + ib + 2]
                        (temp < rd[2] || ib >= Int32(RAYCDFSIZE - 2)) && break
                        ib += Int32(1)
                    end
                end
                @inbounds rd = D.rayleigh_data[med * Int32(MXRAYFF) + ib + 1]
                temp = (temp - rd[2]) * rd[4]
                xv = rd[1] * exp(log(1.0f0 + temp) * rd[3])
                if xv < xmax
                    inner_loop_done = true
                end
            end
            vote_all(sh, t, inner_loop_done) && break
        end
        r2 = get_rand(sh, t)
        if !loop_done
            xv = xv / p.e
            costhe = 1.0f0 - TWICE_HC2 * xv * xv
            costhe2 = costhe * costhe
            if 2.0f0 * r2 < 1.0f0 + costhe2
                loop_done = true
            end
        end
        vote_all(sh, t, loop_done) && break
    end
    sinthe = sqrt(1.0f0 - costhe2)
    q = Particle(status, p.charge, p.e, p.wt, p.region, latch, p.x, p.y, p.z, p.u, p.v, p.w)
    return uphi21(sh, t, costhe, sinthe, q, process)
end

@inline function compton(sh, t, p::Particle, process::Bool)
    status = p.status; latch = p.latch
    if process
        status = p_photon_step
        latch += 0x00000001
    end
    ko = p.e / ELECTRON_REST_MASS_FLOAT
    broi = 1.0f0 + 2.0f0 * ko
    bro = 1.0f0 / broi
    loop_done = !process
    sinthe = 0.0f0
    costhe = 0.0f0
    br = 0.0f0
    while true
        r1 = get_rand(sh, t)
        r2 = get_rand(sh, t)
        r3 = get_rand(sh, t)
        if !loop_done
            if ko > 2.0f0
                broi2 = broi * broi
                alph1 = log(broi)
                alph2 = ko * (broi + 1.0f0) * bro * bro
                alpha = alph1 + alph2
                if r1 * alpha < alph1
                    br = exp(alph1 * r2) * bro
                else
                    br = sqrt(r2 * broi2 + 1.0f0 - r2) * bro
                end
                costhe = (1.0f0 - br) / (ko * br)
                sinthe = fmaxf(0.0f0, costhe * (2.0f0 - costhe))
                aux = 1.0f0 + br * br
                rejf3 = aux - br * sinthe
                if r3 * aux < rejf3
                    loop_done = true
                end
            else
                bro1 = 1.0f0 - bro
                rejmax = broi + bro
                br = bro + bro1 * r1
                costhe = (1.0f0 - br) / (ko * br)
                sinthe = fmaxf(0.0f0, costhe * (2.0f0 - costhe))
                rejf3 = 1.0f0 + br * br - br * sinthe
                if r2 * br * rejmax < rejf3
                    loop_done = true
                end
            end
        end
        vote_all(sh, t, loop_done) && break
    end
    costhe = 1.0f0 - costhe
    sinthe = sqrt(sinthe)
    e = process ? p.e * br : p.e
    q = Particle(status, p.charge, e, p.wt, p.region, latch, p.x, p.y, p.z, p.u, p.v, p.w)
    return uphi21(sh, t, costhe, sinthe, q, process)
end

@inline set_status(p::Particle, s::UInt8) = Particle(s, p.charge, p.e, p.wt, p.region, p.latch, p.x, p.y, p.z, p.u, p.v, p.w)

# Packed vote: low 16 bits count processing lanes, high 16 bits lanes done.
@inline pack(process::Bool, done::Bool) = UInt32(process) | (UInt32(done) << 16)

function simulation_step_kernel(gi, D, C::Consts, init::Bool, limit_reached::Bool, iterations::Int32)
    sh = shared_inline(SharedZeros{UInt32,SH_LEN}())
    gid = Int32(gi - 1)
    t = gid % Int32(WARP_SIZE)
    g = gid ÷ Int32(WARP_SIZE)                  # warp index b * 16 + w
    b = g ÷ Int32(SIMULATION_WARPS_PER_BLOCK)    # CUDA block

    # MT_read_status
    if t < 4
        @inbounds shset!(sh, SH_PAR + t, D.mt_params[g * Int32(4) + t + Int32(1)])
    end
    i = t
    while i < Int32(MT_N)
        @inbounds shset!(sh, SH_ST + i, D.mt_status[g * Int32(MT_NUM_STATUS) + i + Int32(1)])
        i += Int32(WARP_SIZE)
    end
    @inbounds shset!(sh, SH_TB + t, D.mt_tables[g * Int32(32) + t + Int32(1)])
    JACC.sync_workgroup()
    mt_generate!(sh, t)

    k = gid + Int32(1)
    @inbounds p = D.stack[k]
    if init
        p = set_status(p, p_new_particle)
    end

    sc0 = sc1 = sc2 = sc3 = sc4 = sc5 = sc6 = sc7 = 0x00000000
    list_depth = 0x00000000
    num_it = 0x00000000
    combined_weight = 0.0

    it = Int32(0)
    while it < iterations
        it += Int32(1)
        num_it += 0x00000001
        done = false
        if p.status == p_empty && !limit_reached
            p = set_status(p, p_new_particle)
        end

        # photon step
        process = p.status == p_photon_step
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            p = photon_step(sh, t, D, C, p, process)
            sc2 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # new particle
        process = p.status == p_new_particle
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            p = new_particle(sh, t, D, C, p, process)
            JACC.sync_workgroup()
            if t == 0
                cw = 0.0
                for j in 0:WARP_SIZE - 1
                    cw += Float64(reinterpret(Float32, shget(sh, SH_WL + j)))
                end
                combined_weight += cw
            end
            sc7 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # user discard
        process = p.status == p_user_discard
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            if process
                p = user_discard(D, C, b, p)
            end
            sc1 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # compton
        process = p.status == p_compton
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            p = compton(sh, t, p, process)
            sc4 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # photoelectric effect
        process = p.status == p_photo
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            process && (p = set_status(p, p_empty))
            sc5 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # rayleigh
        process = p.status == p_rayleigh
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            p = rayleigh(sh, t, D, p, process)
            sc3 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # pair production
        process = p.status == p_pair
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            process && (p = set_status(p, p_empty))
            sc6 += v & 0xFFFF; list_depth += 0x00000001
        end
        v >> 16 == 32 && continue

        # cutoff discard
        process = p.status == p_cutoff_discard
        done |= process
        v = vote(sh, t, pack(process, done))
        if v & 0xFFFF != 0
            process && (p = set_status(p, p_empty))
            sc0 += v & 0xFFFF; list_depth += 0x00000001
        end
        (v >> 16 == 0 && limit_reached) && break
    end

    if t == 0
        c = g * Int32(NUM_CAT)
        @inbounds begin
            D.warp_counts[c + 1] = sc0; D.warp_counts[c + 2] = sc1; D.warp_counts[c + 3] = sc2
            D.warp_counts[c + 4] = sc3; D.warp_counts[c + 5] = sc4; D.warp_counts[c + 6] = sc5
            D.warp_counts[c + 7] = sc6; D.warp_counts[c + 8] = sc7; D.warp_counts[c + 9] = 0x00000000
            D.warp_weight[g + 1] = combined_weight
            D.warp_list_depth[g + 1] = list_depth
            D.warp_num_it[g + 1] = num_it
        end
    end
    @inbounds D.stack[k] = p
    # MT_write_status
    i = t
    while i < Int32(MT_N)
        @inbounds D.mt_status[g * Int32(MT_NUM_STATUS) + i + Int32(1)] = shget(sh, SH_ST + i)
        i += Int32(WARP_SIZE)
    end
    return nothing
end

# end of simulation_step_kernel: combine each block's 16 warps (CUDA does it
# after a __syncthreads, in warp order)
function combine_kernel(i, D)
    b = Int32(i - 1)
    for c in 0:NUM_CAT - 1
        tot = 0x00000000
        for w in 0:SIMULATION_WARPS_PER_BLOCK - 1
            @inbounds tot += D.warp_counts[(b * Int32(SIMULATION_WARPS_PER_BLOCK) + w) * Int32(NUM_CAT) + c + 1]
        end
        @inbounds D.total_step_counts[b * Int32(NUM_CAT) + c + 1] = tot
    end
    tw = 0.0
    ld = 0x00000000; ni = 0x00000000
    for w in 0:SIMULATION_WARPS_PER_BLOCK - 1
        g = b * Int32(SIMULATION_WARPS_PER_BLOCK) + w + Int32(1)
        @inbounds tw += D.warp_weight[g]
        @inbounds ld += D.warp_list_depth[g]
        @inbounds ni += D.warp_num_it[g]
    end
    if tw > 0.0
        @inbounds D.total_weights[b + 1] += tw
    end
    @inbounds D.total_list_depth[b + 1] = UInt64(ld)
    @inbounds D.total_num_it[b + 1] = UInt64(ni)
    return nothing
end

@inline function zero_kernel(i, a, b)
    @inbounds a[i] = 0.0f0
    @inbounds b[i] = 0.0f0
    return nothing
end

# sum_detector_scores_kernel: one work item per (count/energy, category, pixel)
function sum_kernel(i, scores_count, scores_energy, totals_count, totals_energy, npix::Int32)
    i0 = Int32(i - 1)
    pix = i0 % npix
    r = i0 ÷ npix
    cat = r % Int32(NUM_DETECTOR_CAT)
    do_count = r >= Int32(NUM_DETECTOR_CAT)
    scores = do_count ? scores_count : scores_energy
    totals = do_count ? totals_count : totals_energy
    tot = 0.0
    for j in 0:SIMULATION_NUM_BLOCKS - 1
        @inbounds tot += Float64(scores[(Int32(j) * Int32(NUM_DETECTOR_CAT) + cat) * npix + pix + Int32(1)])
    end
    @inbounds totals[cat * npix + pix + Int32(1)] += tot
    return nothing
end

function simulation_step!(D, C, init, limit_reached, iterations)
    n = length(D.scores_count)
    JACC.parallel_for(range = n, f = zero_kernel, args = (D.scores_count, D.scores_energy), sync = false, shmem_size = 0)
    JACC.parallel_for(range = NUM_PARTICLES, f = simulation_step_kernel,
        args = (D, C, init, limit_reached, Int32(iterations)), sync = false, threads = WARP_SIZE,
        shmem_size = SH_LEN * sizeof(UInt32))
    JACC.parallel_for(range = SIMULATION_NUM_BLOCKS, f = combine_kernel, args = (D,), sync = false, shmem_size = 0)
end

function sum_scores!(D, npix)
    JACC.parallel_for(range = 2 * NUM_DETECTOR_CAT * npix, f = sum_kernel,
        args = (D.scores_count, D.scores_energy, D.totals_count, D.totals_energy, Int32(npix)),
        sync = false, shmem_size = 0)
end

# ------------------------------------------------------------------ output

function write_bmp(filename, width, height, rgb::Vector{UInt8})
    bytesPerLine = (3 * (width + 1) ÷ 4) * 4
    open(filename, "w") do io
        write(io, UInt8('B'), UInt8('M'))
        write(io, Int32(54 + bytesPerLine * height), Int32(0), Int32(54), Int32(40), Int32(width), Int32(height),
              Int16(1), Int16(24), Int32(0), Int32(bytesPerLine * height), Int32(0), Int32(0), Int32(0), Int32(0))
        line = zeros(UInt8, bytesPerLine)
        for i in height - 1:-1:0
            for j in 0:width - 1
                ipos = 3 * (width * i + j)
                line[3j + 1] = rgb[ipos + 3]; line[3j + 2] = rgb[ipos + 2]; line[3j + 3] = rgb[ipos + 1]
            end
            write(io, line)
        end
    end
end

function save_bitmap(path, data::Vector{Float32}, N)
    highest = Float64(data[1])
    for v in data
        v > highest && (highest = Float64(v))
    end
    rgb = Vector{UInt8}(undef, 3 * length(data))
    for i in eachindex(data)
        val = unsafe_trunc(Int32, data[i] / highest * 255) % UInt8
        rgb[3i - 2] = val; rgb[3i - 1] = val; rgb[3i] = val
    end
    write_bmp(path, Int(N[1]), Int(N[2]), rgb)
end

function write_output(base, type, data, N)
    for i in 0:NUM_DETECTOR_CAT
        fname = base * type * "_" * categories[i + 1]
        df = Float32.(data[i + 1])
        open(fname * ".bin", "w") do io
            write(io, UInt32(N[1]), UInt32(N[2]))
            write(io, df)
        end
        save_bitmap(fname * ".bmp", df, N)
    end
end

# ------------------------------------------------------------------ main

function main()
    tic = time_ns()
    seed = UInt32(1325631759)

    @printf("  Phantom . . . . . . . . . . %s\n", egsphant_file)
    @printf("  PEGS4 file  . . . . . . . . %s\n", pegs_file)
    num_histories = UInt64(100000000)
    @printf("  Histories . . . . . . . . . %d\n", num_histories)
    @printf("  MT parameter file . . . . . %s\n", MT_params_file)
    @printf("  Photon xsections  . . . . . %s\n", photon_xsections)
    @printf("  Atomic ff file  . . . . . . %s\n", atomic_ff_file)
    @printf("  Spectrum file  . . . . . . %s\n", spec_file)
    @printf("\nSettings\n")
    @printf("  Warps per block . . . . . . %d\n", SIMULATION_WARPS_PER_BLOCK)
    @printf("  Blocks per multiprocessor . %d\n", SIMULATION_BLOCKS_PER_MULTIPROC)
    @printf("  Iterations outer loop . . . %d\n", SIMULATION_ITERATIONS)
    @printf("  USE_ENERGY_SPECTRUM . . . . enabled\n")
    @printf("  DO_LIST_DEPTH_COUNT . . . . enabled\n")

    # init
    mt_params, mt_status, mt_tables = init_MTs(seed)
    src_n, src_xi, src_wi, src_bin = init_source()
    src_point = (0.0f0, 0.0f0, -30.0f0)
    rect_min = (-6.4f0, -6.4f0); rect_max = (6.4f0, 6.4f0); rect_z = -6.4f0
    rect_size = (rect_max[1] - rect_min[1], rect_max[2] - rect_min[2])
    rect_area = rect_size[1] * rect_size[2]
    @printf("\nSource\n")
    @printf("  Spectrum file . . . . . . . %s\n", spec_file)
    @printf("  Position  . . . . . . . . . x = %f, y = %f, z = %f\n", src_point...)
    @printf("  Collimator\n")
    @printf("    x . . . . . . . . . . . . min = %f, max = %f\n", rect_min[1], rect_max[1])
    @printf("    y . . . . . . . . . . . . min = %f, max = %f\n", rect_min[2], rect_max[2])
    @printf("    z . . . . . . . . . . . . %f\n", rect_z)
    det_center = (0.0f0, 0.0f0, 30.0f0)
    det_N = (UInt32(512), UInt32(512))
    det_d = (0.1f0, 0.1f0)
    npix = Int(det_N[1] * det_N[2])
    @printf("\nDetector\n")
    @printf("  Position  . . . . . . . . . x = %f, y = %f, z = %f\n", det_center...)
    @printf("  Size (pixels) . . . . . . . x = %d, y = %d\n", det_N...)
    @printf("  Pixel size  . . . . . . . . x = %f, y = %f\n", det_d...)
    ph_N, xb, yb, zb, regions, photon, rayleigh = init_phantom()
    ge, gmfp, gbr1, gbr2, cohe = photon
    rd, i_array, pmax = rayleigh

    C = Consts(UInt32(src_n), src_point, rect_z, rect_min, rect_size, rect_area, det_center, det_d, det_N,
               UInt32.(ph_N))
    zero_particle = Particle(0, 0, 0.0f0, 0.0f0, 0, 0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
    D = (mt_params = JACC.array(mt_params), mt_status = JACC.array(mt_status), mt_tables = JACC.array(mt_tables),
         stack = JACC.array(fill(zero_particle, NUM_PARTICLES)),
         src_xi = JACC.array(src_xi), src_wi = JACC.array(src_wi), src_bin = JACC.array(src_bin),
         x_bounds = JACC.array(xb), y_bounds = JACC.array(yb), z_bounds = JACC.array(zb),
         region_data = JACC.array(regions), ge = JACC.array(ge), gmfp = JACC.array(gmfp), gbr1 = JACC.array(gbr1),
         gbr2 = JACC.array(gbr2), cohe = JACC.array(cohe), pmax = JACC.array(pmax),
         rayleigh_data = JACC.array(rd), i_array = JACC.array(i_array),
         scores_count = JACC.zeros(Float32, SIMULATION_NUM_BLOCKS * NUM_DETECTOR_CAT * npix),
         scores_energy = JACC.zeros(Float32, SIMULATION_NUM_BLOCKS * NUM_DETECTOR_CAT * npix),
         totals_count = JACC.zeros(Float64, NUM_DETECTOR_CAT * npix),
         totals_energy = JACC.zeros(Float64, NUM_DETECTOR_CAT * npix),
         warp_counts = JACC.zeros(UInt32, NUM_WARPS * NUM_CAT), warp_weight = JACC.zeros(Float64, NUM_WARPS),
         warp_list_depth = JACC.zeros(UInt32, NUM_WARPS), warp_num_it = JACC.zeros(UInt32, NUM_WARPS),
         total_step_counts = JACC.zeros(UInt32, SIMULATION_NUM_BLOCKS * NUM_CAT),
         total_weights = JACC.zeros(Float64, SIMULATION_NUM_BLOCKS),
         total_list_depth = JACC.zeros(UInt64, SIMULATION_NUM_BLOCKS),
         total_num_it = JACC.zeros(UInt64, SIMULATION_NUM_BLOCKS))

    init_ref = Ref(true); limit_ref = Ref(false); iters_ref = Ref(1)
    sim_work() = simulation_step!(D, C, init_ref[], limit_ref[], iters_ref[])
    sum_work() = sum_scores!(D, npix)
    # JIT warm-up (one iteration), then restore the state it changed
    elapsed_ns(sim_work)
    elapsed_ns(sum_work)
    iters_ref[] = SIMULATION_ITERATIONS
    copyto!(D.mt_status, mt_status)
    copyto!(D.stack, fill(zero_particle, NUM_PARTICLES))
    fill!(D.total_weights, 0.0); fill!(D.totals_count, 0.0); fill!(D.totals_energy, 0.0)

    tic2 = time_ns()
    time_sim = 0.0; time_sum = 0.0; time_copy = 0
    this_total = zeros(UInt64, NUM_CAT)
    grand_total = zeros(UInt64, NUM_CAT)
    h_counts = zeros(UInt32, SIMULATION_NUM_BLOCKS * NUM_CAT)
    limit_ref[] = grand_total[p_new_particle + 1] >= num_histories
    list_depth = UInt64(0); num_it = UInt64(0)
    print("simulation running, wait for ETA...")
    while true
        time_sim += elapsed_ns(sim_work) * 1e-6
        init_ref[] = false
        time_sum += elapsed_ns(sum_work) * 1e-6

        c0 = time_ns()
        copyto!(h_counts, D.total_step_counts)
        for i in 1:NUM_CAT
            this_total[i] = 0
            for j in 0:SIMULATION_NUM_BLOCKS - 1
                this_total[i] += h_counts[j * NUM_CAT + i]
            end
            grand_total[i] += this_total[i]
        end
        time_copy += time_ns() - c0
        num_finished = grand_total[p_new_particle + 1]
        limit_ref[] = num_finished >= num_histories
        list_depth += sum(Array(D.total_list_depth))
        num_it += sum(Array(D.total_num_it))
        num_in_progress = sum(this_total[1:8])

        elapsed = Float32((time_ns() - tic) * 1e-9)
        complete = Float32(num_finished) / Float32(num_histories)
        eta = max(elapsed / complete - elapsed, 0.0f0)
        @printf("\r%d (%.2f%%) histories started, elapsed time: %.0f, ETA: %.0f   ", num_finished, 100.0f0 * complete, elapsed, eta)
        num_in_progress > 0 || break
    end
    print("\r")
    @printf("\nSimulation step counts\n")
    @printf("  Cutoff discard  . . . . . . %d\n", grand_total[p_cutoff_discard + 1])
    @printf("  User discard  . . . . . . . %d\n", grand_total[p_user_discard + 1])
    @printf("  Photon step . . . . . . . . %d\n", grand_total[p_photon_step + 1])
    @printf("  Rayleigh  . . . . . . . . . %d\n", grand_total[p_rayleigh + 1])
    @printf("  Compton . . . . . . . . . . %d\n", grand_total[p_compton + 1])
    @printf("  Photo . . . . . . . . . . . %d\n", grand_total[p_photo + 1])
    @printf("  Pair  . . . . . . . . . . . %d\n", grand_total[p_pair + 1])
    @printf("  New particles . . . . . . . %d\n", grand_total[p_new_particle + 1])
    @printf("\nDivergence\n")
    @printf("  Total different steps . . . %d\n", list_depth)
    @printf("  Total iterations  . . . . . %d\n", num_it)
    @printf("  Average different steps . . %f\n", Float64(list_depth) / Float64(num_it))
    @printf("  Average active threads  . . %.2f %% (at least)\n", 100.0 * Float64(num_it) / Float64(list_depth))

    c0 = time_ns()
    totals_count = Array(D.totals_count)
    totals_energy = Array(D.totals_energy)
    h_weights = Array(D.total_weights)
    time_copy += time_ns() - c0

    total_weight = 0.0
    for i in 1:SIMULATION_NUM_BLOCKS
        total_weight += h_weights[i]
    end
    average_weight = total_weight / Float64(grand_total[p_new_particle + 1])
    res_count = [totals_count[c * npix + 1:(c + 1) * npix] for c in 0:NUM_DETECTOR_CAT - 1]
    res_energy = [totals_energy[c * npix + 1:(c + 1) * npix] for c in 0:NUM_DETECTOR_CAT - 1]
    push!(res_count, zeros(npix)); push!(res_energy, zeros(npix))
    for i in 1:npix
        tc = 0.0; te = 0.0
        for j in 1:NUM_DETECTOR_CAT
            res_count[j][i] /= average_weight
            res_energy[j][i] /= average_weight
            tc += res_count[j][i]; te += res_energy[j][i]
        end
        res_count[NUM_DETECTOR_CAT + 1][i] = tc
        res_energy[NUM_DETECTOR_CAT + 1][i] = te
    end
    write_output("./", "count", res_count, det_N)
    write_output("./", "energy", res_energy, det_N)

    tac = time_ns()
    time_copy_f = Float32(time_copy * 1e-6)
    total_time = Float32((tac - tic) * 1e-6)
    init_time = Float32((tic2 - tic) * 1e-6)
    total_cpu_time = Float32((tac - tic2) * 1e-6)
    tsim = Float32(time_sim); tsum = Float32(time_sum)
    other = total_time - time_copy_f - tsim - tsum
    @printf("\nTiming statistics\n")
    @printf("  Elapsed time  . . . . . . . %.2f ms (%.2f %%)\n", total_time, 100.0)
    @printf("  Total CPU/GPU . . . . . . . %.2f ms (%.2f %%)\n", total_cpu_time, 100.0f0 * total_cpu_time / total_time)
    @printf("  Simulation kernel . . . . . %.2f ms (%.2f %%)\n", tsim, 100.0f0 * tsim / total_time)
    @printf("  Summing kernel  . . . . . . %.2f ms (%.2f %%)\n", tsum, 100.0f0 * tsum / total_time)
    @printf("  Copying . . . . . . . . . . %.2f ms (%.2f %%)\n", time_copy_f, 100.0f0 * time_copy_f / total_time)
    @printf("  Other . . . . . . . . . . . %.2f ms (%.2f %%)\n", other, 100.0f0 * other / total_time)
    @printf("  Initialization. . . . . . . %.2f ms (%.2f %%)\n", init_time, 100.0f0 * init_time / total_time)
    @printf("\nHistories per ms: %f\n", Float32(grand_total[p_new_particle + 1]) / total_time)
end

main()
