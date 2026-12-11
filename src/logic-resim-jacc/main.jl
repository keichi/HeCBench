# logic-resim: timing-aware gate-level logic re-simulation (ICCAD 2020 contest
# problem C). Parses an intermediate netlist file and a VCD testbench, simulates
# the first StartCPU blocks of gates on the device (one work item per gate) and
# the rest on host threads, and writes a SAIF file.
# Ported from logic-resim-cuda. Usage:
#   julia --project=../jacc-common main.jl <intermediate> <input.vcd> <dumpon_time> <dumpoff_time> <result.saif>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TRUTH_SIZE = 1025
const C_THREAD_LIMIT = 32
const C_PARALLEL_LIMIT = 10000
const MAX_INPUT_PORT = 6
const MAX_DTUPLE = 12
const MAX_DTABLE = MAX_DTUPLE * MAX_INPUT_PORT

const VALUE_X = Int8(2)
const VALUE_Z = Int8(3)
const TMAX = typemax(UInt64)  # (tUnit)-1

struct Event  # 16 bytes, as in C
    t::UInt64
    v::Int8
end
const DUMB = Event(TMAX, VALUE_Z)

# ---------------------------------------------------------------- tHistory
mutable struct THist
    ev::Vector{Event}
    deleted::Bool
end
function THist()
    h = THist(Event[], false)
    sizehint!(h.ev, 64)
    push_back!(h, UInt64(0), VALUE_X)
    return h
end
function push_back!(h::THist, t::UInt64, v::Int8)
    ev = h.ev
    while !isempty(ev) && ev[end].t >= t
        pop!(ev)
    end
    !isempty(ev) && ev[end].v == v && return
    push!(ev, Event(t, v))
    return
end
@inline get_time(h::THist, i::Integer) = 0 <= i < length(h.ev) ? (@inbounds h.ev[i + 1].t) : DUMB.t
@inline get_value(h::THist, i::Integer) = 0 <= i < length(h.ev) ? (@inbounds h.ev[i + 1].v) : DUMB.v
push_end!(h::THist) = (h.ev[end].t == TMAX || push!(h.ev, DUMB); nothing)
clear!(h::THist) = (h.ev = Event[]; h.deleted = true; nothing)

function v_encoder(c::UInt8)
    c == UInt8('0') && return Int8(0)
    c == UInt8('1') && return Int8(1)
    c == UInt8('x') && return VALUE_X
    return VALUE_Z
end

# ---------------------------------------------------------------- wires
struct Wire  # sWire (one history) or mWire (a bus)
    his::Vector{THist}
    multi::Bool
end
struct SWire
    name::String
    his::THist
end

# ---------------------------------------------------------------- char parsing (getChar.h)
issep(c::UInt8) = c == UInt8(' ') || c == UInt8('\n')
function jump(b, p, s = 1)
    while s != 0
        issep(b[p]) && (s -= 1)
        p += 1
    end
    return p
end
function jumpline(b, p, s = 1)
    while s != 0
        b[p] == UInt8('\n') && (s -= 1)
        p += 1
    end
    return p
end
function get_string(b, p, s = 1)
    q = p
    while s != 0
        issep(b[q]) && (s -= 1)
        q += 1
    end
    return String(b[p:q - 2]), q  # drop the last separator
end
function get_ull(b, p)
    v = UInt64(0)
    while !issep(b[p])
        v = v * UInt64(10) + UInt64(b[p] - UInt8('0'))
        p += 1
    end
    return v, p + 1
end
function get_int(b, p)
    v, p = get_ull(b, p)
    return Int(v), p
end
my_cmp(b, p, s::String) = all(i -> b[p + i - 1] == codeunit(s, i), 1:3)

read_file(name) = push!(read(name), 0x00)  # mmap of a file not page-aligned: zero after the end

# ---------------------------------------------------------------- device pool
# Device memory for all event histories: one array with a host-side first-fit
# allocator; offsets replace the CUDA pointers (one cudaMalloc per history).
mutable struct Pool
    dev::Any
    top::Int
    free::Vector{Tuple{Int, Int}}  # sorted (offset, length)
end
function palloc!(P::Pool, n::Int)
    for k in eachindex(P.free)
        off, len = P.free[k]
        if len >= n
            len == n ? deleteat!(P.free, k) : (P.free[k] = (off + n, len - n))
            return off
        end
    end
    if P.top + n > length(P.dev)
        nd = JACC.array(Event, max(2 * length(P.dev), P.top + n))
        P.top > 0 && copyto!(nd, 1, P.dev, 1, P.top)
        finalize(P.dev)
        P.dev = nd
    end
    off = P.top
    P.top += n
    return off
end
function pfree!(P::Pool, off::Int, n::Int)
    f = P.free
    k = searchsortedfirst(f, (off, 0))
    insert!(f, k, (off, n))
    if k < length(f) && f[k][1] + f[k][2] == f[k + 1][1]
        f[k] = (off, f[k][2] + f[k + 1][2])
        deleteat!(f, k + 1)
    end
    if k > 1 && f[k - 1][1] + f[k - 1][2] == f[k][1]
        f[k - 1] = (f[k - 1][1], f[k - 1][2] + f[k][2])
        deleteat!(f, k)
        k -= 1
    end
    if f[k][1] + f[k][2] == P.top
        P.top = f[k][1]
        deleteat!(f, k)
    end
    return
end

# ---------------------------------------------------------------- kernel
@inline function simulate_parallel(it, overflow, gfunc, giport, gdtable, oHisArr, oHisMax, oHisSize,
                                   eTable, pool, simLimit::Int, dumpOff::UInt64)
    gid = it - 1
    gid > simLimit - 1 && return nothing
    @inbounds begin
        maxSize = oHisMax[it]
        eb = gfunc[it] * TRUTH_SIZE
        inLen = Int32(eTable[eb + TRUTH_SIZE])
        ob = oHisArr[it]
        gp = gid * MAX_INPUT_PORT
        gd = gid * MAX_DTABLE

        currTime = TMAX
        isInit = true
        delay = typemax(UInt32)
        iVcurr = Int32(0)
        iVprev = Int32(0)
        oVcurr = Int32(0)
        delayIdx = Int32(0)  # C leaves it uninitialised until the first matched edge

        overflow[it] = false
        Base.Cartesian.@nexprs 6 k -> begin
            ip_k = 0
            tn_k = UInt64(0)
            if k <= inLen
                ip_k = giport[gp + k]
                e_k = pool[ip_k + 1]
                iVprev = (iVprev << 2) | Int32(e_k.v)
                tn_k = pool[ip_k + 2].t
                isInit = e_k.t > 0 ? false : isInit
                currTime = tn_k < currTime ? tn_k : currTime
            end
        end

        if isInit
            currSize = 1
            pool[ob + 1] = Event(UInt64(0), VALUE_X)
            oVprev = Int32(VALUE_X)
        else
            currSize = oHisSize[it]
            oVprev = Int32(pool[ob + currSize].v)
        end

        if currTime == TMAX || currTime > dumpOff
            if pool[ob + currSize].t != TMAX
                pool[ob + currSize + 1] = DUMB
                oHisSize[it] = currSize + 1
            end
            return nothing
        end

        while currTime != TMAX && currTime <= dumpOff
            Base.Cartesian.@nexprs 6 k -> begin
                if k <= inLen
                    if tn_k == currTime
                        ip_k += 1
                        tn_k = pool[ip_k + 2].t
                    end
                    iVcurr = (iVcurr << 2) | Int32(pool[ip_k + 1].v)
                end
            end

            oVcurr = (Int32(eTable[eb + (iVcurr >> 2) + 1]) >> ((iVcurr & Int32(3)) * Int32(2))) & Int32(3)

            if oVcurr != oVprev
                sw = (oVprev << 2) | oVcurr
                delayIdx = sw == 1 ? Int32(0) : sw == 4 ? Int32(1) : sw == 2 ? Int32(2) :
                           sw == 9 ? Int32(3) : sw == 6 ? Int32(4) : sw == 8 ? Int32(5) : delayIdx
                Base.Cartesian.@nexprs 6 k -> begin
                    if k <= inLen
                        sh = ((inLen - Int32(k)) << 1) & Int32(31)
                        iTo = (iVcurr >> sh) & Int32(3)
                        iFrom = (iVprev >> sh) & Int32(3)
                        if iTo != iFrom
                            di = gd + MAX_DTUPLE * (k - 1) + delayIdx + 1
                            d = (iFrom == 1 || iTo == 0) ? gdtable[di + 6] : gdtable[di]
                            delay = d < delay ? d : delay
                        end
                    end
                end

                currTime += delay

                while currSize != 0 && pool[ob + currSize].t >= currTime
                    currSize -= 1
                end

                if currSize == 0 || Int32(pool[ob + currSize].v) != oVcurr
                    pool[ob + currSize + 1] = Event(currTime, oVcurr % Int8)
                    currSize += 1
                    if currSize == maxSize
                        overflow[it] = true
                        oHisSize[it] = currSize
                        return nothing
                    end
                end
            end

            iVprev = iVcurr
            oVprev = oVcurr
            iVcurr = Int32(0)
            oVcurr = Int32(0)
            currTime = TMAX
            delay = typemax(UInt32)
            Base.Cartesian.@nexprs 6 k -> begin
                if k <= inLen
                    currTime = tn_k < currTime ? tn_k : currTime
                end
            end
        end
        pool[ob + currSize + 1] = DUMB
        oHisSize[it] = currSize + 1
    end
    return nothing
end

# ---------------------------------------------------------------- simulator state
mutable struct Sim
    dumpOff::UInt64
    pool::Pool
    wireMapper::Dict{Int, Tuple{Int, Int}}  # wire serial -> (offset, length) in pool
    d_eTable::Any
    d_overflow::Any
    d_oHisSize::Any
    d_oHisMax::Any
    d_oHisArr::Any
    d_func::Any
    d_iport::Any
    d_dtable::Any
    h_overflow::Vector{Bool}
    h_oHisSize::Vector{Int}
    h_oHisMax::Vector{Int}
    h_oHisArr::Vector{Int}
    parallelSize::Int
end

function Sim(dumpOff)
    N = C_PARALLEL_LIMIT
    pool = Pool(JACC.array(Event, 1 << 22), 0, Tuple{Int, Int}[])
    s = Sim(dumpOff, pool, Dict{Int, Tuple{Int, Int}}(), nothing,
            JACC.zeros(Bool, N), JACC.zeros(Int, N), JACC.zeros(Int, N), JACC.zeros(Int, N),
            JACC.zeros(Int, N), JACC.zeros(Int, N * MAX_INPUT_PORT), JACC.zeros(UInt32, N * MAX_DTABLE),
            zeros(Bool, N), zeros(Int, N), zeros(Int, N), zeros(Int, N), 0)
    return s
end

function add_eval_mgr!(s::Sim, h_eTable)
    s.d_eTable = JACC.array(h_eTable)
    # JIT warm-up of the kernel and the copies timed in simulate_block! (no gate simulated)
    copyto!(s.d_oHisArr, 1, s.h_oHisArr, 1, 1)
    copyto!(s.d_oHisMax, 1, s.h_oHisMax, 1, 1)
    launch!(s, 0)
    copyto!(s.h_overflow, 1, s.d_overflow, 1, 1)
    JACC.synchronize()
end

launch!(s::Sim, n::Int) =
    JACC.parallel_for(range = max(cld(n, C_THREAD_LIMIT), 1) * C_THREAD_LIMIT, f = simulate_parallel,
                      args = (s.d_overflow, s.d_func, s.d_iport, s.d_dtable, s.d_oHisArr, s.d_oHisMax,
                              s.d_oHisSize, s.d_eTable, s.pool.dev, n, s.dumpOff),
                      sync = false, threads = C_THREAD_LIMIT, shmem_size = 0)

function add_trans!(s::Sim, trans::THist, wireSer::Int)
    push_end!(trans)
    haskey(s.wireMapper, wireSer) && return  # unordered_map::insert keeps the old entry (CUDA leaks the new copy)
    n = length(trans.ev)
    off = palloc!(s.pool, n)
    copyto!(s.pool.dev, off + 1, trans.ev, 1, n)
    s.wireMapper[wireSer] = (off, n)
    return
end

get_trans(s::Sim, wireSer::Int) = s.wireMapper[wireSer][1]

function pop_trans!(s::Sim, wireSer::Int)
    r = pop!(s.wireMapper, wireSer, nothing)
    r === nothing || pfree!(s.pool, r[1], r[2])
    return
end

function add_gate_mgr!(s::Sim, h_func, h_iport, h_dtable, simSize::Int)
    s.parallelSize = simSize
    if simSize > 0
        copyto!(s.d_func, 1, h_func, 1, simSize)
        copyto!(s.d_iport, 1, h_iport, 1, simSize * MAX_INPUT_PORT)
        copyto!(s.d_dtable, 1, h_dtable, 1, simSize * MAX_DTABLE)
    end
end

function simulate_block!(s::Sim, h_oWireArr, oWireSer, expArr)
    n = s.parallelSize
    for i in 1:n
        s.h_oHisMax[i] = expArr[1, i]
        s.h_oHisArr[i] = palloc!(s.pool, s.h_oHisMax[i])
    end

    start = time_ns()
    loop = 1
    while true
        finish = true
        copyto!(s.d_oHisArr, 1, s.h_oHisArr, 1, n)
        copyto!(s.d_oHisMax, 1, s.h_oHisMax, 1, n)
        n > 0 && launch!(s, n)
        copyto!(s.h_overflow, 1, s.d_overflow, 1, n)

        for i in 1:n
            if s.h_overflow[i]
                nsize = s.h_oHisMax[i] + expArr[loop % 3 + 1, i]
                off = palloc!(s.pool, nsize)
                copyto!(s.pool.dev, off + 1, s.pool.dev, s.h_oHisArr[i] + 1, s.h_oHisMax[i])
                pfree!(s.pool, s.h_oHisArr[i], s.h_oHisMax[i])
                s.h_oHisArr[i] = off
                s.h_oHisMax[i] = nsize
                finish = false
            end
        end
        loop += 1
        finish && break
    end
    t = time_ns() - start
    @printf("Total simulation time of %d loops: %f (s)\n", loop, Float32(t) * 1.0f-9)

    copyto!(s.h_oHisSize, 1, s.d_oHisSize, 1, n)
    for i in 1:n
        h = h_oWireArr[i]
        h.ev = Vector{Event}(undef, s.h_oHisSize[i])
        s.h_oHisSize[i] > 0 && copyto!(h.ev, 1, s.pool.dev, s.h_oHisArr[i] + 1, s.h_oHisSize[i])
        if haskey(s.wireMapper, oWireSer[i])  # insert keeps the old entry; the new one leaks
            continue
        end
        s.wireMapper[oWireSer[i]] = (s.h_oHisArr[i], s.h_oHisMax[i])
    end
end

function clean_gpu!(s::Sim)
    for a in (s.d_overflow, s.d_eTable, s.d_oHisSize, s.d_oHisArr, s.d_oHisMax, s.pool.dev,
              s.d_func, s.d_iport, s.d_dtable)
        finalize(a)
    end
    empty!(s.wireMapper)
end

# Host simulation of one gate (Simulator::simulate)
struct CpuGate
    funcSer::Int
    ports::Vector{THist}   # inputs, then the output
    delays::Vector{UInt32} # MAX_DTUPLE per input
end

function simulate_cpu(g::CpuGate, eTable::Vector{UInt8}, dumpOff::UInt64)
    tList = g.ports
    inLen = length(tList) - 1
    eb = g.funcSer * TRUTH_SIZE
    iVcurr = Int32(0)
    iVprev = Int32(0)
    oVprev = Int32(VALUE_X)
    iSize = zeros(Int, inLen)
    iHead = zeros(Int, inLen)
    iTnext = zeros(UInt64, inLen)
    currTime = TMAX
    delay = TMAX
    delayIdx = 0

    for i in 1:inLen
        iVprev = (iVprev << 2) | Int32(get_value(tList[i], 0))
        iSize[i] = length(tList[i].ev)
    end
    for i in 1:inLen
        if 1 < iSize[i]
            iTnext[i] = get_time(tList[i], 1)
            iTnext[i] < currTime && (currTime = iTnext[i])
        end
    end

    while currTime != TMAX && currTime <= dumpOff
        for i in 1:inLen
            if iHead[i] + 1 < iSize[i]
                iTnext[i] == currTime && (iHead[i] += 1)
            end
            iVcurr = (iVcurr << 2) | Int32(get_value(tList[i], iHead[i]))
        end

        oVcurr = (Int32(eTable[eb + (iVcurr >> 2) + 1]) >> ((iVcurr & 3) << 1)) & Int32(3)

        if oVcurr != oVprev
            sw = (oVprev << 2) | oVcurr
            delayIdx = sw == 1 ? 0 : sw == 4 ? 1 : sw == 2 ? 2 : sw == 9 ? 3 : sw == 6 ? 4 : sw == 8 ? 5 : delayIdx
            for i in 1:inLen
                sh = (inLen - i) << 1
                iTo = (iVcurr >> sh) & 3
                iFrom = (iVprev >> sh) & 3
                if iTo != iFrom
                    di = MAX_DTUPLE * (i - 1) + delayIdx + 1
                    d = UInt64((iFrom == 1 || iTo == 0) ? g.delays[di + 6] : g.delays[di])
                    d < delay && (delay = d)
                end
            end
            currTime += delay
            push_back!(tList[inLen + 1], currTime, oVcurr % Int8)
        end

        iVprev = iVcurr
        oVprev = oVcurr
        iVcurr = Int32(0)
        currTime = delay = TMAX
        for i in 1:inLen
            if iHead[i] + 1 < iSize[i]
                iTnext[i] = get_time(tList[i], iHead[i] + 1)
                iTnext[i] < currTime && (currTime = iTnext[i])
            end
        end
    end
end

# ---------------------------------------------------------------- SAIF printer
mutable struct Saif
    buffer::Vector{String}
    modC::Int
    filename::String
    dumpOn::UInt64
    dumpOff::UInt64
end
function Saif(on, off, f, mName, modc)
    header = "(SAIFILE\n(SAIFVERSION \"2.0\")\n(DIRECTION \"backward\")\n(DESIGN )\nDIVIDER / )\n(TIMESCALE 1 ps)\n(DURATION " *
             string(off - on) * ")\n" * mName * "(NET\n"
    return Saif([header], modc, f, on, off)
end
function dump!(sp::Saif, w::SWire)
    his = w.his
    his.deleted && return
    T0 = T1 = TX = UInt64(0)
    sz = length(his.ev)
    i = 0
    while i < sz && his.ev[i + 1].t < sp.dumpOn
        i += 1
    end
    prevT, prevV = sp.dumpOn, get_value(his, i - 1)
    currT, currV = get_time(his, i), get_value(his, i)
    while i < sz && currT < sp.dumpOff
        if prevV == 0
            T0 += currT - prevT
        elseif prevV == 1
            T1 += currT - prevT
        elseif prevV == 2 || prevV == 3
            TX += currT - prevT
        end
        prevT, prevV = currT, currV
        i += 1
        currT, currV = get_time(his, i), get_value(his, i)
    end
    if prevV == 0
        T0 += sp.dumpOff - prevT
    elseif prevV == 1
        T1 += sp.dumpOff - prevT
    elseif prevV == 2 || prevV == 3
        TX += sp.dumpOff - prevT
    end
    push!(sp.buffer, "(" * w.name * "\n(T0 " * string(T0) * ") (T1 " * string(T1) * ") (TX " * string(TX) *
                     ")\n(TC  0) (IG 0 )\n)\n")
    return
end
function close!(sp::Saif)
    open(sp.filename, "w") do io
        for s in sp.buffer
            write(io, s)
        end
        for _ in 1:(sp.modC + 2)
            write(io, ")\n")
        end
    end
end

# ---------------------------------------------------------------- intermediate file parser
mutable struct Inter
    b::Vector{UInt8}
    transList::Vector{THist}      # C TransList (serial 4 is index 1 of (*_wMgr)[serial])
    nameMapper::Dict{String, Wire}
    sWireList::Vector{SWire}
    h_eTable::Vector{UInt8}
    truthISize::Vector{Int}
    evalC::Int
    transC::Int
    iWireC::Int
    oWireC::Int
    assignedC::Int
    blockC::Int
    startCPU::Int
end

wire_his(ip::Inter, ser::Int) = ip.transList[ser - 3]  # (*_wMgr)[ser] = TransList[ser - 4]

function add_wire!(ip::Inter, name::String, size::Int, serial::Int, msb::Int, lsb::Int, isInput::Bool)
    if size > 1
        his = THist[]
        for i in 0:(size - 1)
            push!(his, ip.transList[i + serial + 1])
            push!(ip.sWireList, SWire(name * "\\[" * string(msb > lsb ? msb - i : msb + i) * "\\]", ip.transList[i + serial + 1]))
        end
        w = Wire(his, true)
    else
        w = Wire([ip.transList[serial + 1]], false)
        push!(ip.sWireList, SWire(name, ip.transList[serial + 1]))
    end
    isInput && !haskey(ip.nameMapper, name) && (ip.nameMapper[name] = w)
end

function parse_header(sim::Sim, path)
    b = read_file(path)
    p = 1
    vals = zeros(Int, 7)
    for k in 1:7
        vals[k], p = get_int(b, p)
    end
    transC, iWireC, oWireC, assignedC, evalC, blockC, startCPU = vals
    ip = Inter(b, [THist() for _ in 1:transC], Dict{String, Wire}(), SWire[], zeros(UInt8, evalC * TRUTH_SIZE),
               Int[], evalC, transC, iWireC, oWireC, assignedC, blockC, startCPU)

    for serial in 0:(evalC - 1)
        is, p = get_int(b, p)
        push!(ip.truthISize, is)
        head = serial * TRUTH_SIZE
        counter = 0
        while b[p] != UInt8('\n')
            ip.h_eTable[head + (counter >> 2) + 1] |= (b[p] - UInt8('0')) << ((counter & 3) * 2)
            p += 1
            counter += 1
        end
        p += 1
        ip.h_eTable[head + TRUTH_SIZE] = is % UInt8
    end
    add_eval_mgr!(sim, ip.h_eTable)

    for _ in 1:assignedC
        l, p = get_int(b, p)
        r, p = get_int(b, p)
        if r > 3
            ip.transList[l - 3] = ip.transList[r - 3]
        else
            push_back!(ip.transList[l - 3], UInt64(0), r % Int8)
        end
    end

    serial = 0
    for (cnt, isInput) in ((iWireC, true), (oWireC, false))
        for _ in 1:cnt
            size, p = get_int(b, p)
            name, p = get_string(b, p, 1)
            msb = lsb = 0
            if size > 1
                msb, p = get_int(b, p)
                lsb, p = get_int(b, p)
            end
            add_wire!(ip, name, size, serial, msb, lsb, isInput)
            serial += size
        end
    end
    return ip, p
end

# ---------------------------------------------------------------- VCD parser
mutable struct Vcd
    symbolMapper::Dict{String, Wire}
    dumpOff::UInt64
    saifModuleName::String
    modCounter::Int
end

function add_signal!(w::Wire, b, c::Int, t::UInt64)
    if !w.multi
        push_back!(w.his[1], t, v_encoder(b[c]))
        return
    end
    extend = v_encoder(b[c] == UInt8('1') ? UInt8('0') : b[c])
    s = 0
    while b[c + s] != UInt8(' ')
        s += 1
    end
    Size = length(w.his)
    ei = 0
    while ei < Size - s
        push_back!(w.his[ei + 1], t, extend)
        ei += 1
    end
    while ei < Size
        push_back!(w.his[ei + 1], t, v_encoder(b[c]))
        c += 1
        ei += 1
    end
end

function parse_dump(vp::Vcd, b, p, t::UInt64)
    val = p
    if b[p] != UInt8('b')
        p += 1
    else
        p = jump(b, p)
        val += 1
    end
    symbol, p = get_string(b, p)
    add_signal!(vp.symbolMapper[symbol], b, val, t)
    return p
end

function parse_vcd(ip::Inter, path, dumpOff::UInt64)
    vp = Vcd(Dict{String, Wire}(), dumpOff, "", 0)
    b = read_file(path)
    p = 1
    # parseHeader
    while !my_cmp(b, p, "\$timescale")
        p = jump(b, p)
    end
    p = jump(b, p) + 1  # timescale is not used
    while b[p] == UInt8('0')
        p += 1
    end
    while !my_cmp(b, p, "\$scope")
        p = jump(b, p)
    end
    while !my_cmp(b, p, "\$var")
        mName = jump(b, p, 2)
        vp.modCounter += 1
        vp.saifModuleName *= "(INSTANCE " * get_string(b, mName)[1] * "\n"
        _, p = get_string(b, p, 4)
    end
    while !my_cmp(b, p, "\$upscope")  # parseVar
        p = jump(b, p, 2)
        size, p = get_int(b, p)
        symbol, p = get_string(b, p)
        name, p = get_string(b, p)
        size > 1 && (p = jump(b, p))
        haskey(vp.symbolMapper, symbol) || (vp.symbolMapper[symbol] = ip.nameMapper[name])
        p = jump(b, p)
    end
    while !my_cmp(b, p, "\$dumpvars")
        _, p = get_string(b, p)
    end
    _, p = get_string(b, p)
    while !my_cmp(b, p, "\$end")
        p = parse_dump(vp, b, p, UInt64(0))
    end
    p = jump(b, p) + 1
    # time blocks
    while b[p] != 0x00
        time, p = get_ull(b, p)
        time > dumpOff && break
        while b[p] != UInt8('#') && b[p] != 0x00
            p = parse_dump(vp, b, p, time)
        end
        b[p] != 0x00 && (p += 1)
    end
    return vp
end

# ---------------------------------------------------------------- blocks
function parse_inst(sim::Sim, ip::Inter, p::Int, sp::Saif)
    b = ip.b
    h_func = zeros(Int, C_PARALLEL_LIMIT)
    h_iport = zeros(Int, C_PARALLEL_LIMIT * MAX_INPUT_PORT)
    h_dtable = zeros(UInt32, C_PARALLEL_LIMIT * MAX_DTABLE)
    h_oWireArr = Vector{THist}(undef, C_PARALLEL_LIMIT)
    expArray = zeros(Int, 3, C_PARALLEL_LIMIT)
    oWireSer = zeros(Int, C_PARALLEL_LIMIT)
    toBeDel = SWire[]
    gates = CpuGate[]

    for serial in 0:(ip.blockC - 1)
        serial == ip.startCPU && clean_gpu!(sim)
        if serial < ip.startCPU
            popC, p = get_int(b, p)
            for _ in 1:popC
                w, p = get_int(b, p)
                pop_trans!(sim, w)
            end
            delC, p = get_int(b, p)
            for _ in 1:delC
                w, p = get_int(b, p)
                sw = ip.sWireList[w - 3]
                dump!(sp, sw)
                push!(toBeDel, sw)
            end
            foreach(w -> clear!(w.his), toBeDel)
            empty!(toBeDel)
            addC, p = get_int(b, p)
            for _ in 1:addC
                w, p = get_int(b, p)
                add_trans!(sim, wire_his(ip, w), w)
            end

            simulateSize = 0
            for g in 0:(C_PARALLEL_LIMIT - 1)
                funcSer, p = get_int(b, p)
                h_func[g + 1] = funcSer
                if funcSer >= ip.evalC
                    oWireSer[g + 1] = 0
                    continue
                end
                iPortSize = ip.truthISize[funcSer + 1]
                inputSizeArr = zeros(Int, MAX_INPUT_PORT)
                for i in 1:iPortSize
                    w, p = get_int(b, p)
                    h_iport[g * MAX_INPUT_PORT + i] = get_trans(sim, w)
                    inputSizeArr[i] = length(wire_his(ip, w).ev)
                end
                sort!(inputSizeArr)
                expArray[1, g + 1] = sum(inputSizeArr) + 2
                expArray[2, g + 1] = inputSizeArr[1]
                expArray[3, g + 1] = inputSizeArr[1] + 1
                oWireSer[g + 1], p = get_int(b, p)
                h_oWireArr[g + 1] = wire_his(ip, oWireSer[g + 1])
                for i in 1:(iPortSize * MAX_DTUPLE)
                    d, p = get_int(b, p)
                    h_dtable[g * MAX_DTABLE + i] = d % UInt32
                end
                simulateSize += 1
            end
            add_gate_mgr!(sim, h_func, h_iport, h_dtable, simulateSize)
            simulate_block!(sim, h_oWireArr, oWireSer, expArray)
        else
            empty!(gates)
            p = jumpline(b, p)  # pop from device
            delCounter, p = get_int(b, p)
            for _ in 1:delCounter
                w, p = get_int(b, p)
                sw = ip.sWireList[w - 3]
                dump!(sp, sw)
                push!(toBeDel, sw)
            end
            foreach(w -> clear!(w.his), toBeDel)
            empty!(toBeDel)
            p = jumpline(b, p)  # add to device
            for _ in 1:C_PARALLEL_LIMIT
                funcSer, p = get_int(b, p)
                funcSer >= ip.evalC && continue
                inputSize = ip.truthISize[funcSer + 1]
                ports = THist[]
                for _ in 0:inputSize
                    w, p = get_int(b, p)
                    push!(ports, wire_his(ip, w))
                end
                delays = zeros(UInt32, MAX_DTUPLE * inputSize)
                for i in eachindex(delays)
                    d, p = get_int(b, p)
                    delays[i] = d % UInt32
                end
                push!(gates, CpuGate(funcSer, ports, delays))
            end
            # one std::thread per gate in CUDA's host path
            Threads.@threads :dynamic for g in gates
                simulate_cpu(g, ip.h_eTable, sim.dumpOff)
            end
        end
    end

    for w in ip.sWireList
        dump!(sp, w)
    end
    close!(sp)
end

function get_dump_range(s::String)
    t = UInt64(0)
    for c in codeunits(s)
        t = t * UInt64(10) + UInt64(c - UInt8('0'))
    end
    return t
end

function main(args)
    dumpOn = get_dump_range(args[3])
    dumpOff = get_dump_range(args[4])
    outFileName = args[5]

    sim = Sim(dumpOff)
    ip, p = parse_header(sim, args[1])
    vp = parse_vcd(ip, args[2], dumpOff)
    sp = Saif(dumpOn, dumpOff, outFileName, vp.saifModuleName, vp.modCounter)
    parse_inst(sim, ip, p, sp)
    return 0
end

exit(main(ARGS))
