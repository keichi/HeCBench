# cmp: common-midpoint (CMP) seismic stacking: semblance search over velocity parameters per CDP.
# Ported from cmp-cuda (including the SU reader, logger and argument parser).
# Usage: julia --project=../jacc-common main.jl -c0 <C0> -c1 <C1> -nc <NC> -aph <APH> -tau <Tau> -i <Data path> [-v <0-3>]
# Like the original it prints error rates, not a PASS/FAIL verdict.
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const real = Float32
const MAX_W = 16
const EPSILON = 1e-13
const FACTOR = 1e6
const NTHREADS = 128

# ---- logger (log.cpp) -------------------------------------------------------
@enum log_level_t FAIL WARNING INFO
const verbosity = Ref(FAIL)
function log_msg(level, msg)
    if level == WARNING
        verbosity[] >= level && println(stderr, "[WARNING]: ", msg)
    elseif level == INFO
        verbosity[] >= level && println("[INFO]: ", msg)
    else
        println(stderr, "[FAIL]: ", msg)
        exit(1)
    end
end
set_verbosity(level) = (verbosity[] = level == 0 ? FAIL : level == 1 ? WARNING : INFO)
macro LOG(level, msg)
    loc = string(__source__.file, ":", __source__.line, ": ")
    :(log_msg($(esc(level)), $loc * $(esc(msg))))
end

# ---- parser (parser.cpp) ----------------------------------------------------
const arguments = sort(["-c0" => "C0 constant", "-c1" => "C1 constant", "-nc" => "NC constant",
                        "-aph" => "APH constant", "-tau" => "Tau constant", "-i" => "Data path",
                        "-v" => "Verbosity Level 0-3"])
function print_help()
    println("Usage: main.jl [options]")
    println("Options: ")
    for (k, h) in arguments
        println("  ", k, ": ", h)
    end
end
function parse_args(args)
    if length(args) % 2 != 0 || isempty(args)  # argc needs to be even and greater than 1
        print_help(); exit(1)
    end
    raw = Dict{String,String}()
    for i in 1:2:length(args)
        if !any(a -> a.first == args[i], arguments) || args[i] == "-h" || args[i + 1] == "-h"
            print_help(); exit(1)
        end
        haskey(raw, args[i]) || (raw[args[i]] = args[i + 1])  # std::map::insert keeps the first
    end
    return raw
end
function get_arg(raw, arg, required)
    haskey(raw, arg) && return raw[arg]
    required && (print_help(); exit(1))
    return "0"
end

# ---- SU input (su_trace.cpp, su_gather.cpp) --------------------------------
const SU_HEADER_SIZE = 240
struct Trace
    cdp::Int32
    scalco::Int16
    sx::Int32; sy::Int32; gx::Int32; gy::Int32
    ns::UInt16
    dt::UInt16
    data::Vector{Float32}
end
hdr(::Type{T}, h, off) where {T} = ltoh(reinterpret(T, h[off + 1:off + sizeof(T)])[1])

function read_traces(path)
    traces = Trace[]
    open(path) do f
        h = Vector{UInt8}(undef, SU_HEADER_SIZE)
        while true
            readbytes!(f, h) < SU_HEADER_SIZE && break
            ns = hdr(UInt16, h, 114)
            data = Vector{Float32}(undef, ns)
            if readbytes!(f, reinterpret(UInt8, data)) < ns * 4
                @LOG(FAIL, "Bad input data")
            end
            push!(traces, Trace(hdr(Int32, h, 20), hdr(Int16, h, 70), hdr(Int32, h, 72), hdr(Int32, h, 76),
                                hdr(Int32, h, 80), hdr(Int32, h, 84), ns, hdr(UInt16, h, 116), ltoh.(data)))
        end
    end
    return traces
end

fscalco(tr) = tr.scalco == 0 ? 1.0f0 : tr.scalco > 0 ? Float32(tr.scalco) : 1.0f0 / Float32(tr.scalco)
halfoffset_x(tr) = Float32(fscalco(tr) * Float32(tr.gx - tr.sx) * 0.5)
halfoffset_y(tr) = Float32(fscalco(tr) * Float32(tr.gy - tr.sy) * 0.5)

# Traces grouped by cdp (ascending cdp, file order within a cdp), then sorted by
# decreasing number of traces. std::sort is not stable; this uses a stable sort,
# so CDPs of equal size may be in a different order than in the original (the
# device and the reference use the same order, so the results are unaffected).
function su_gather(path, aph, nc)
    by_cdp = Dict{Int32,Vector{Trace}}()
    min_ns = max_ns = -1
    for tr in read_traces(path)
        hx = halfoffset_x(tr)
        hy = halfoffset_y(tr)
        hx * hx + hy * hy > Float32(aph * aph) && continue
        min_ns < 1 && (min_ns = Int(tr.ns))
        max_ns < 1 && (max_ns = Int(tr.ns))
        min_ns = min(min_ns, Int(tr.ns))
        max_ns = max(max_ns, Int(tr.ns))
        push!(get!(by_cdp, tr.cdp, Trace[]), tr)
    end
    @assert min_ns == max_ns
    cdps = [by_cdp[k] for k in sort(collect(keys(by_cdp)))]
    sort!(cdps; by = length, rev = true, alg = Base.Sort.DEFAULT_STABLE)
    return cdps, max_ns
end

# ---- kernels, shared with the CPU reference ---------------------------------
# `fma` selects muladd (nvcc contracts a * b + c in the device code) or plain arithmetic (host reference).
@inline madd(::Val{true}, a, b, c) = muladd(a, b, c)
@inline madd(::Val{false}, a, b, c) = a * b + c

@inline init_c_point(fm, inc::real, c0::real, i::Int32) = madd(fm, inc, real(i), c0)

@inline function init_half_point(fm, _s::real, gx::real, gy::real, sx::real, sy::real)
    if -EPSILON < _s && _s < EPSILON
        _s = 1.0f0
    elseif _s < 0
        _s = 1.0f0 / _s
    end
    hx = (gx - sx) * _s
    hy = (gy - sy) * _s
    return real((0.25f0 * madd(fm, hx, hx, hy * hy)) / FACTOR)
end

# Semblance i (0-based) of one CDP; samples are read from `samples` at 0-based offset `soff`.
@inline function semblance(fm, h, c, samples, soff::Int32, i::Int32, t_id0::Int32, t_idf::Int32,
                           _idt::real, _dt::real, _tau::Int32, _w::Int32, nc::Int32, ns::Int32)
    _den = 0.0f0; _ac_linear = 0.0f0; _ac_squared = 0.0f0; m = 0.0f0
    err = Int32(0)
    t0 = i ÷ nc
    c_id = i % nc

    @inbounds _c = c[c_id + 1]
    _t0 = _dt * real(t0)
    _t0 *= _t0

    # _num[MAX_W] as 16 scalars (fully unrolled, so it stays in registers)
    @nexprs 16 j -> num_j = 0.0f0

    for t_id in t_id0:(t_idf - Int32(1))
        @inbounds t = sqrt(madd(fm, _c, h[t_id + 1], _t0)) * _idt
        it = unsafe_trunc(Int32, t)
        ittau = it - _tau
        x = t - real(it)

        if ittau >= 0 && it + _tau + 1 < ns
            k1 = soff + ittau + (t_id - t_id0) * ns + Int32(1)  # 1-based index of samples[k1]
            @nexprs 16 j -> begin
                if j <= _w
                    @inbounds sk1 = samples[k1 + j - 1]
                    @inbounds sk1p1 = samples[k1 + j]
                    # linear interpolation optmized for this problema
                    v = madd(fm, sk1p1 - sk1, x, sk1)
                    num_j += v
                    _den = madd(fm, v, v, _den)
                    _ac_linear += v
                end
            end
            m += 1
        else
            err += Int32(1)
        end
    end

    # Reduction for num
    @nexprs 16 j -> (j <= _w && (_ac_squared = madd(fm, num_j, num_j, _ac_squared)))

    # Evaluate semblances
    if _den > EPSILON && m > EPSILON && _w > EPSILON && err < 2
        return _ac_squared / (_den * m), _ac_linear / (real(_w) * m)
    else
        return -1.0f0, -1.0f0
    end
end

# Max semblance over the nc velocities of sample t0 (0-based).
@inline function redux_point(num, stt, ctr, str, stk, nc::Int32, cdp_id::Int32, ns::Int32, t0::Int32)
    max_sem = 0.0f0
    max_c = Int32(-1)
    for it in (t0 * nc):((t0 + Int32(1)) * nc - Int32(1))
        @inbounds _num = num[it + 1]
        if _num > max_sem
            max_sem = _num
            max_c = it
        end
    end
    o = cdp_id * ns + t0 + 1
    @inbounds ctr[o] = max_c % nc
    @inbounds str[o] = max_sem
    @inbounds stk[o] = max_c > -1 ? stt[max_c + 1] : 0.0f0
    return nothing
end

@inline function init_c_kernel(i, c, inc, c0)
    @inbounds c[i] = init_c_point(Val(true), inc, c0, (i - 1) % Int32)
    return nothing
end
@inline function init_half_kernel(i, scalco, gx, gy, sx, sy, h)
    @inbounds h[i] = init_half_point(Val(true), scalco[i], gx[i], gy[i], sx[i], sy[i])
    return nothing
end
@inline function compute_semblances_kernel(i, h, c, samples, num, stt, t_id0, t_idf, _idt, _dt, _tau, _w, nc, ns)
    n, s = semblance(Val(true), h, c, samples, Int32(0), (i - 1) % Int32, t_id0, t_idf, _idt, _dt, _tau, _w, nc, ns)
    @inbounds num[i] = n
    @inbounds stt[i] = s
    return nothing
end
@inline redux_semblances_kernel(i, num, stt, ctr, str, stk, nc, cdp_id, ns) =
    redux_point(num, stt, ctr, str, stk, nc, cdp_id, ns, (i - 1) % Int32)

function main(args)
    raw = parse_args(args)
    # Read parameters and input
    c0 = real(parse(Float32, get_arg(raw, "-c0", true)) * FACTOR)
    c1 = real(parse(Float32, get_arg(raw, "-c1", true)) * FACTOR)
    itau = parse(Float32, get_arg(raw, "-tau", true))
    nc = parse(Int32, get_arg(raw, "-nc", true))
    aph = parse(Int32, get_arg(raw, "-aph", true))
    path = get_arg(raw, "-i", true)
    set_verbosity(parse(Int, get_arg(raw, "-v", false)))

    # Reads *.su data and starts gather
    cdps, ns_ = su_gather(path, aph, nc)

    # Linearize gather data in order to improve data coalescence in GPU
    ttraces = sum(length, cdps)  # Total traces
    ncdps = Int32(length(cdps))  # Number of cdps
    ns = Int32(ns_)              # Number of samples
    max_ntrs = maximum(length, cdps)
    ntrs = isodd(max_ntrs) ? max_ntrs + 1 : max_ntrs  # Max number of traces by cdp
    inc = (c1 - c0) * (1.0f0 / real(nc))

    h_gx = Vector{real}(undef, ttraces); h_gy = similar(h_gx); h_sx = similar(h_gx)
    h_sy = similar(h_gx); h_scalco = similar(h_gx)
    h_samples = Vector{real}(undef, ttraces * ns)
    ntraces_by_cdp_id = Vector{Int32}(undef, ncdps)
    dt = real(cdps[1][1].dt)
    @assert dt > 0
    n = 0
    for i in 1:ncdps
        ntraces_by_cdp_id[i] = length(cdps[i]) + (i > 1 ? ntraces_by_cdp_id[i - 1] : 0)
        for tr in cdps[i]
            h_gx[n + 1] = tr.gx; h_gy[n + 1] = tr.gy
            h_sx[n + 1] = tr.sx; h_sy[n + 1] = tr.sy
            h_scalco[n + 1] = tr.scalco
            @assert length(tr.data) == ns
            copyto!(h_samples, n * ns + 1, tr.data, 1, ns)
            n += 1
        end
    end

    dt = dt / 1000000.0f0
    idt = 1.0f0 / dt
    tau = max(unsafe_trunc(Int32, itau * idt), Int32(0))
    w = Int32(2) * tau + Int32(1)
    @assert w <= MAX_W

    @LOG(INFO, "Starting CMP execution")

    d_gx = JACC.array(h_gx); d_gy = JACC.array(h_gy); d_sx = JACC.array(h_sx)
    d_sy = JACC.array(h_sy); d_scalco = JACC.array(h_scalco)
    d_cdpsmpl = JACC.zeros(real, ntrs * ns)
    d_c = JACC.zeros(real, nc)
    d_h = JACC.zeros(real, ttraces)
    d_num = JACC.zeros(real, ns * nc)
    d_stt = JACC.zeros(real, ns * nc)
    d_ctr = JACC.zeros(Int32, ncdps * ns)
    d_str = JACC.zeros(real, ncdps * ns)
    d_stk = JACC.zeros(real, ncdps * ns)

    number_of_semblances = 0
    function device_region()
        # Evaluate Cs - linspace
        JACC.parallel_for(range = nc, f = init_c_kernel, args = (d_c, inc, c0), shmem_size = 0, sync = false)
        # Evaluate halfoffset points in x and y coordinates
        JACC.parallel_for(range = ttraces, f = init_half_kernel,
                          args = (d_scalco, d_gx, d_gy, d_sx, d_sy, d_h), shmem_size = 0, sync = false)
        nsem = 0
        for cdp_id in Int32(0):(ncdps - Int32(1))
            t_id0 = cdp_id > 0 ? ntraces_by_cdp_id[cdp_id] : Int32(0)
            t_idf = ntraces_by_cdp_id[cdp_id + 1]
            stride = t_idf - t_id0
            copyto!(d_cdpsmpl, 1, h_samples, t_id0 * ns + 1, stride * ns)
            # Compute semblances for each c for each sample
            JACC.parallel_for(range = Int(ns * nc), f = compute_semblances_kernel,
                args = (d_h, d_c, d_cdpsmpl, d_num, d_stt, t_id0, t_idf, idt, dt, tau, w, nc, ns),
                threads = NTHREADS, shmem_size = 0, sync = false)
            # Get max C for max semblance for each sample on this cdp
            JACC.parallel_for(range = Int(ns), f = redux_semblances_kernel,
                args = (d_num, d_stt, d_ctr, d_str, d_stk, nc, cdp_id, ns),
                threads = NTHREADS, shmem_size = 0, sync = false)
            nsem += stride
        end
        return nsem
    end

    device_region()  # JIT warm-up (the region rewrites the same results)
    time_ns_ = elapsed_ns() do
        number_of_semblances = device_region()
    end

    h_ctr = Array(d_ctr); h_str = Array(d_str); h_stk = Array(d_stk)

    # Verify
    h_c = Vector{real}(undef, nc)
    h_h = Vector{real}(undef, ttraces)
    h_num = Vector{real}(undef, ns * nc)
    h_stt = Vector{real}(undef, ns * nc)
    r_ctr = Vector{Int32}(undef, ncdps * ns)
    r_str = Vector{real}(undef, ncdps * ns)
    r_stk = Vector{real}(undef, ncdps * ns)

    for i in Int32(0):(nc - Int32(1))
        h_c[i + 1] = init_c_point(Val(false), inc, c0, i)
    end
    for i in 1:ttraces
        h_h[i] = init_half_point(Val(false), h_scalco[i], h_gx[i], h_gy[i], h_sx[i], h_sy[i])
    end
    for cdp_id in Int32(0):(ncdps - Int32(1))
        t_id0 = cdp_id > 0 ? ntraces_by_cdp_id[cdp_id] : Int32(0)
        t_idf = ntraces_by_cdp_id[cdp_id + 1]
        for i in Int32(0):(ns * nc - Int32(1))
            h_num[i + 1], h_stt[i + 1] = semblance(Val(false), h_h, h_c, h_samples, t_id0 * ns, i,
                                                   t_id0, t_idf, idt, dt, tau, w, nc, ns)
        end
        for t0 in Int32(0):(ns - Int32(1))
            redux_point(h_num, h_stt, r_ctr, r_str, r_stk, nc, cdp_id, ns, t0)
        end
    end

    err_ctr = err_str = err_stk = 0
    for i in 1:(ncdps * ns)
        r_ctr[i] != h_ctr[i] && (err_ctr += 1)
        Float64(r_str[i] - h_str[i]) > 1e-3 && (err_str += 1)
        Float64(r_stk[i] - h_stk[i]) > 1e-3 && (err_stk += 1)
    end
    @printf("Error rate: ctr=%e str=%e stk=%e\n", Float32(err_ctr) / (ncdps * ns),
            Float32(err_str) / (ncdps * ns), Float32(err_stk) / (ncdps * ns))

    # Logs stats (semblance-traces per second)
    time = time_ns_ * 1e-9
    stps = (number_of_semblances / 1e9) * (Int32(ns * nc) / time)
    @LOG(INFO, "Giga semblances traces per second: " * @sprintf("%f", stps))
end

main(ARGS)
