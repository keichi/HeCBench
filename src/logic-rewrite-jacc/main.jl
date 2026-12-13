# logic-rewrite: GPU AIG logic optimization (balance, rewrite, refactor, strash, resyn2).
# Ported from logic-rewrite-cuda (gpuls). Usage:
#   julia --project=../jacc-common main.jl -c "read ./benchmarks/arithmetic/hyp.aig; resyn2; write hyp_resyn2.aig"
# After the script, if it read one file and wrote another, the written AIG is checked
# against the input as the Makefile's `verify` program does (verify.jl).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "balance.jl"))
include(joinpath(@__DIR__, "strash.jl"))
include(joinpath(@__DIR__, "rewrite.jl"))
include(joinpath(@__DIR__, "refactor.jl"))
include(joinpath(@__DIR__, "verify.jl"))

mutable struct AIGMan
    nObjs::Int
    nPIs::Int
    nPOs::Int
    nNodes::Int
    nLevels::Int
    pFanin0::Vector{Int32}
    pFanin1::Vector{Int32}
    pOuts::Vector{Int32}
    pNumFanouts::Vector{Int32}
    moduleName::String
    modulePath::String
    moduleInfo::String
    deviceAllocated::Bool
    d_pFanin0::Any
    d_pFanin1::Any
    d_pOuts::Any
    d_pNumFanouts::Any
    aigCreated::Bool
    prevCmdRewrite::Bool
    prevAlgTime::Float64
    totalAlgTime::Float64
    prevFullTime::Float64
    totalFullTime::Float64
    rwMan::CPUSolver
end

AIGMan() = AIGMan(0, 0, 0, 0, 0, Int32[], Int32[], Int32[], Int32[], "module", "", "", false,
                  nothing, nothing, nothing, nothing, false, false, 0.0, 0.0, 0.0, 0.0, CPUSolver())

function allocHost!(m::AIGMan)
    m.pFanin0 = Vector{Int32}(undef, m.nObjs)
    m.pFanin1 = Vector{Int32}(undef, m.nObjs)
    m.pOuts = Vector{Int32}(undef, m.nPOs)
    m.pNumFanouts = zeros(Int32, m.nObjs)
end
function clearHost!(m::AIGMan)
    if m.nObjs > 0
        m.pFanin0 = Int32[]; m.pFanin1 = Int32[]; m.pOuts = Int32[]; m.pNumFanouts = Int32[]
        m.nObjs = m.nPIs = m.nPOs = m.nNodes = 0
    end
end
function clearDevice!(m::AIGMan)
    if m.deviceAllocated
        finalize(m.d_pFanin0); finalize(m.d_pFanin1); finalize(m.d_pOuts); finalize(m.d_pNumFanouts)
        m.d_pFanin0 = m.d_pFanin1 = m.d_pOuts = m.d_pNumFanouts = nothing
        m.deviceAllocated = false
    end
end
function toDevice!(m::AIGMan)
    clearDevice!(m)
    m.d_pFanin0 = todev(m.pFanin0)
    m.d_pFanin1 = todev(m.pFanin1)
    m.d_pOuts = todev(m.pOuts)
    m.d_pNumFanouts = todev(m.pNumFanouts)
    JACC.synchronize()
    m.deviceAllocated = true
end
function toHost!(m::AIGMan)
    if !m.deviceAllocated
        println("toHost: device data not allocated!")
        return
    end
    nObjs, nPIs, nPOs, nNodes = m.nObjs, m.nPIs, m.nPOs, m.nNodes
    clearHost!(m)
    m.nObjs, m.nPIs, m.nPOs, m.nNodes = nObjs, nPIs, nPOs, nNodes
    m.pFanin0 = tohost(m.d_pFanin0, nObjs)
    m.pFanin1 = tohost(m.d_pFanin1, nObjs)
    m.pNumFanouts = tohost(m.d_pNumFanouts, nObjs)
    m.pOuts = tohost(m.d_pOuts, nPOs)
end

# ---------------- IO ----------------
function aigDecodeBinary(buf::Vector{UInt8}, pos::Int)
    x = UInt32(0); i = 0
    while true
        ch = buf[pos]; pos += 1
        if ch & 0x80 != 0
            x |= (UInt32(ch & 0x7f)) << (7 * i); i += 1
        else
            return (x | (UInt32(ch) << (7 * i)), pos)
        end
    end
end
function aigEncodeBinary!(out::Vector{UInt8}, x::UInt32)
    while (x & ~UInt32(0x7f)) != 0
        push!(out, UInt8((x & 0x7f) | 0x80))
        x >>= 7
    end
    push!(out, UInt8(x))
end
function catoi(buf, pos)
    # atoi: optional spaces and sign, then digits
    while pos <= length(buf) && buf[pos] in (UInt8(' '), UInt8('\t'))
        pos += 1
    end
    neg = false
    if pos <= length(buf) && (buf[pos] == UInt8('-') || buf[pos] == UInt8('+'))
        neg = buf[pos] == UInt8('-'); pos += 1
    end
    v = 0
    while pos <= length(buf) && UInt8('0') <= buf[pos] <= UInt8('9')
        v = 10 * v + (buf[pos] - UInt8('0')); pos += 1
    end
    return neg ? -v : v
end

function readFromMemory!(m::AIGMan, buf::Vector{UInt8})
    clearHost!(m)
    if length(buf) < 4 || String(buf[1:3]) != "aig" || buf[4] != UInt8(' ')
        println("readFromMemory: wrong input file format.")
        return 0
    end
    p = 1
    vals = Int[]
    for k in 1:5
        while buf[p] != UInt8(' '); p += 1; end
        p += 1
        push!(vals, catoi(buf, p))
    end
    nTotal, nInputs, nLatches, nOutputs, nAnds = vals
    while buf[p] != UInt8(' ') && buf[p] != UInt8('\n'); p += 1; end
    @assert nLatches == 0
    @assert buf[p] == UInt8('\n')
    p += 1
    if nTotal != nInputs + nAnds
        println("readFromMemory: the number of objects does not match.")
        return 0
    end
    m.nObjs = nTotal + 1; m.nPIs = nInputs; m.nPOs = nOutputs; m.nNodes = nAnds
    allocHost!(m)
    fill!(m.pFanin0, Int32(-1)); fill!(m.pFanin1, Int32(-1))
    pDrivers = p
    i = 0
    while i < nOutputs
        buf[p] == UInt8('\n') && (i += 1)
        p += 1
    end
    vDelays = fill(-1, m.nObjs)
    vDelays[1:nInputs + 1] .= 0
    maxDelay = -1
    for k in 0:nAnds - 1
        thisIdx = k + 1 + nInputs
        uLit = UInt32(thisIdx << 1)
        d, p = aigDecodeBinary(buf, p)
        uLit1 = uLit - d
        d, p = aigDecodeBinary(buf, p)
        uLit0 = uLit1 - d
        @assert uLit0 <= uLit1
        m.pFanin0[thisIdx + 1] = Int32(invertConstTrueFalse(Int(uLit0)))
        m.pFanin1[thisIdx + 1] = Int32(invertConstTrueFalse(Int(uLit1)))
        i0 = Int(uLit0 >> 1); i1 = Int(uLit1 >> 1)
        m.pNumFanouts[i0 + 1] += 1
        m.pNumFanouts[i1 + 1] += 1
        @assert vDelays[i0 + 1] != -1 && vDelays[i1 + 1] != -1
        vDelays[thisIdx + 1] = 1 + max(vDelays[i0 + 1], vDelays[i1 + 1])
        maxDelay = max(maxDelay, vDelays[thisIdx + 1])
    end
    m.nLevels = maxDelay
    p = pDrivers
    for k in 1:nOutputs
        m.pOuts[k] = Int32(invertConstTrueFalse(catoi(buf, p)))
        m.pNumFanouts[(m.pOuts[k] >> 1) + 1] += 1
        while buf[p] != UInt8('\n'); p += 1; end
        p += 1
    end
    return 1
end

function readFile!(m::AIGMan, path::String)
    if m.deviceAllocated
        println("readFile: old data on device is cleared!")
        clearDevice!(m)
    end
    if !isfile(path)
        println("getFileSize: The file is unavailable (absent or open).")
        return 0
    end
    buf = read(path)
    isempty(buf) && return 0
    ret = readFromMemory!(m, buf)
    m.aigCreated = ret != 0
    m.prevCmdRewrite = false
    if ret != 0
        m.moduleName = path
        m.modulePath = path
    end
    return ret
end

function saveFile!(m::AIGMan, path::String)
    if !m.aigCreated
        println("saveFile: AIG is null! ")
        return
    end
    if m.deviceAllocated
        toHost!(m)
        clearDevice!(m)
    end
    out = UInt8[]
    append!(out, codeunits(@sprintf("aig %d %d 0 %d %d\n", m.nObjs - 1, m.nPIs, m.nPOs, m.nNodes)))
    for k in 1:m.nPOs
        append!(out, codeunits(@sprintf("%d\n", invertConstTrueFalse(Int(m.pOuts[k])))))
    end
    for k in m.nPIs + 1:m.nObjs - 1
        lit0 = invertConstTrueFalse(Int(m.pFanin0[k + 1]))
        lit1 = invertConstTrueFalse(Int(m.pFanin1[k + 1]))
        @assert 2 * k - lit1 >= 0
        @assert lit1 - lit0 >= 0
        aigEncodeBinary!(out, UInt32(2 * k - lit1))
        aigEncodeBinary!(out, UInt32(lit1 - lit0))
    end
    append!(out, codeunits(m.moduleInfo))
    append!(out, codeunits("c\n"))
    write(path, out)
    @printf("Output AIG file saved at path: %s\n", path)
end

function printTime(m::AIGMan)
    @printf("{time} prev cmd: alg %.2f s, full %.2f s; total: alg %.2f s, full %.2f s.\n",
            m.prevAlgTime / NS_PER_SEC, m.prevFullTime / NS_PER_SEC, m.totalAlgTime / NS_PER_SEC, m.totalFullTime / NS_PER_SEC)
end
printStats(m::AIGMan) = @printf("AIG stats: i/o = %d/%d and = %d level = %d\n", m.nPIs, m.nPOs, m.nNodes, m.nLevels)

# ---------------- algorithms ----------------
function balance!(m::AIGMan, sortDecId::Int)
    if !m.aigCreated
        println("balance: AIG is null! ")
        return
    end
    startFullTime = hrClock()
    m.deviceAllocated || toDevice!(m)
    startAlgTime = hrClock()
    res = balancePerformV2(m.nObjs, m.nPIs, m.nPOs, m.nNodes, m.d_pFanin0, m.d_pFanin1, m.d_pOuts, m.d_pNumFanouts, sortDecId)
    m.prevAlgTime = hrClock() - startAlgTime
    m.totalAlgTime += m.prevAlgTime
    if res === nothing
        # balancePerformV2 returned {NULL, NULL, NULL, NULL, 0}
        vF0, vF1, vNfo, vPOs, nEntries = JACC.array(Int32, 1), JACC.array(Int32, 1), JACC.array(Int32, 1), JACC.array(Int32, 1), 0
    else
        vF0, vF1, vNfo, vPOs, nEntries = res
    end
    m.nNodes = nEntries
    m.nObjs = nEntries + m.nPIs + 1
    finalize(m.d_pFanin0); finalize(m.d_pFanin1); finalize(m.d_pOuts); finalize(m.d_pNumFanouts)
    m.d_pFanin0, m.d_pFanin1, m.d_pOuts, m.d_pNumFanouts = vF0, vF1, vPOs, vNfo
    m.nLevels = -1
    m.prevCmdRewrite = false
    m.prevFullTime = hrClock() - startFullTime
    m.totalFullTime += m.prevFullTime
    @printf("balance: alg time %.2f, full time %.2f\n", m.prevAlgTime / NS_PER_SEC, m.prevFullTime / NS_PER_SEC)
end

function strash!(m::AIGMan, fCPU::Bool, fRecordTime::Bool)
    startFullTime = hrClock()
    if fCPU
        if m.deviceAllocated
            toHost!(m); clearDevice!(m)
        end
        startAlgTime = hrClock()
        strash_cpu!(m)
        if fRecordTime
            m.prevAlgTime = hrClock() - startAlgTime
            m.totalAlgTime += m.prevAlgTime
        end
    else
        m.deviceAllocated || toDevice!(m)
        startAlgTime = hrClock()
        nObjsNew, vF0, vF1, vOuts, vNfo, levelCount = strash_gpu(m.d_pFanin0, m.d_pFanin1, m.d_pOuts, m.d_pNumFanouts,
                                                                m.nObjs, m.nPIs, m.nPOs)
        if fRecordTime
            m.prevAlgTime = hrClock() - startAlgTime
            m.totalAlgTime += m.prevAlgTime
        end
        m.nObjs = nObjsNew
        m.nNodes = nObjsNew - m.nPIs - 1
        m.nLevels = levelCount
        finalize(m.d_pFanin0); finalize(m.d_pFanin1); finalize(m.d_pOuts); finalize(m.d_pNumFanouts)
        m.d_pFanin0, m.d_pFanin1, m.d_pOuts, m.d_pNumFanouts = vF0, vF1, vOuts, vNfo
    end
    m.prevCmdRewrite = false
    if fRecordTime
        m.prevFullTime = hrClock() - startFullTime
        m.totalFullTime += m.prevFullTime
    end
end

function strash_cpu!(m::AIGMan)
    nObjs, nPIs, nPOs, nNodes = m.nObjs, m.nPIs, m.nPOs, m.nNodes
    pF0, pF1, pOuts, nfo = m.pFanin0, m.pFanin1, m.pOuts, m.pNumFanouts
    f0New = Vector{Int32}(undef, nObjs); f1New = Vector{Int32}(undef, nObjs)
    outsNew = Vector{Int32}(undef, nPOs); nfoNew = zeros(Int32, nObjs)
    dangling = zeros(Bool, nObjs)
    @printf("CPU strash: start with nNodes = %d\n", nNodes)
    function markDeleteNode(nodeId)
        nodeId <= nPIs && return
        dangling[nodeId + 1] && return
        dangling[nodeId + 1] = true
        i0 = pF0[nodeId + 1] >> 1; i1 = pF1[nodeId + 1] >> 1
        nfo[i0 + 1] -= 1; nfo[i1 + 1] -= 1
        nfo[i0 + 1] == 0 && markDeleteNode(i0)
        nfo[i1 + 1] == 0 && markDeleteNode(i1)
    end
    for k in 0:nNodes - 1
        t = k + 1 + nPIs
        nfo[t + 1] == 0 && markDeleteNode(t)
    end
    table = Dict{UInt64, Int32}()
    sizehint!(table, nNodes)
    oldToNew = fill(Int32(-1), nObjs)
    for k in 0:nPIs
        oldToNew[k + 1] = k
    end
    vDelays = fill(-1, nObjs); vDelays[1:nPIs + 1] .= 0
    idCounter = Int32(1 + nPIs); danglingCounter = 0; maxDelay = -1
    for k in 0:nNodes - 1
        t = k + 1 + nPIs
        if dangling[t + 1]
            danglingCounter += 1
            continue
        end
        lit0 = pF0[t + 1]; lit1 = pF1[t + 1]
        lit0 = AigNodeLitCond(oldToNew[(lit0 >> 1) + 1], lit0 & 1)
        lit1 = AigNodeLitCond(oldToNew[(lit1 >> 1) + 1], lit1 & 1)
        lit0 > lit1 && ((lit0, lit1) = (lit1, lit0))
        key = formAndNodeKey(lit0, lit1)
        r = get(table, key, Int32(-1))
        if r == -1
            table[key] = idCounter
            oldToNew[t + 1] = idCounter
            f0New[idCounter + 1] = lit0; f1New[idCounter + 1] = lit1
            nfoNew[(lit0 >> 1) + 1] += 1; nfoNew[(lit1 >> 1) + 1] += 1
            vDelays[idCounter + 1] = 1 + max(vDelays[(lit0 >> 1) + 1], vDelays[(lit1 >> 1) + 1])
            maxDelay = max(maxDelay, vDelays[idCounter + 1])
            idCounter += Int32(1)
        else
            oldToNew[t + 1] = r
        end
    end
    for k in 1:nPOs
        lit0 = pOuts[k]
        lit0 = AigNodeLitCond(oldToNew[(lit0 >> 1) + 1], lit0 & 1)
        outsNew[k] = lit0
        nfoNew[(lit0 >> 1) + 1] += 1
    end
    m.nObjs = idCounter
    m.nNodes = m.nObjs - nPIs - 1
    m.nLevels = maxDelay
    m.pFanin0, m.pFanin1, m.pOuts, m.pNumFanouts = f0New, f1New, outsNew, nfoNew
    danglingCounter > 0 && @printf("  removed %d dangling nodes\n", danglingCounter)
    @printf("CPU strash: finish with nNodes = %d\n", m.nNodes)
end

# ---------------- commands ----------------
function cmd_balance(m, lits)
    sortDecId = 1
    for k in 2:length(lits)
        if lits[k] == "-s"
            sortDecId = 0
            println("** balance without using id as tie break when sorting.")
        end
    end
    balance!(m, sortDecId)
    return 0
end
function cmd_rewrite(m, lits)
    fUseZeros = false; fGPUDeduplicate = true
    for k in 2:length(lits)
        lits[k] == "-z" && (fUseZeros = true)
        lits[k] == "-d" && (fGPUDeduplicate = true)
    end
    rewrite!(m, fUseZeros, fGPUDeduplicate)
    return 0
end
function cmd_refactor(m, lits)
    fUseZeros = false; fAlgMFFC = false; fCutSize = false; cutSize = 12
    for k in 2:length(lits)
        if lits[k] == "-z"
            fUseZeros = true
        elseif lits[k] == "-m"
            fAlgMFFC = true
        elseif lits[k] == "-K"
            fCutSize = true
            continue
        end
        if fCutSize
            v = tryparse(Int, lits[k])
            if v === nothing
                println("Wrong cut size format! Use default value 12. ")
                cutSize = 12
            else
                cutSize = v
            end
            fCutSize = false
        end
    end
    refactor!(m, fAlgMFFC, fUseZeros, cutSize)
    return 0
end
function cmd_strash(m, lits)
    fCPU = any(==("-c"), lits[2:end])
    strash!(m, fCPU, true)
    return 0
end
function cmd_resyn2(m, lits)
    cutSize = 12
    k = 2
    while k <= length(lits)
        if lits[k] == "-K" && k < length(lits)
            v = tryparse(Int, lits[k + 1])
            v === nothing && return 1
            cutSize = v; k += 2
        elseif lits[k] == "-h" || lits[k] == "--help"
            println("Perform resyn2\nUsage: [OPTIONS]\n\nOptions:\n  -h,--help                   Print this help message and exit\n  -K INT                      maximum cut size used in refactoring (default: 12)")
            return 0
        else
            return 1
        end
    end
    balance!(m, 1)
    rewrite!(m, false, true)
    refactor!(m, true, false, cutSize)
    strash!(m, false, true)
    balance!(m, 1)
    rewrite!(m, false, true)
    rewrite!(m, true, true)
    rewrite!(m, true, true)
    balance!(m, 0)
    refactor!(m, true, true, cutSize)
    strash!(m, false, true)
    rewrite!(m, true, true)
    rewrite!(m, true, true)
    balance!(m, 0)
    strash!(m, false, true)
    return 0
end

const COMMANDS = Dict{String, Function}(
    "read" => (m, l) -> (length(l) < 2 ? 1 : (readFile!(m, l[2]); 0)),
    "write" => (m, l) -> begin
        length(l) < 2 && return 1
        if !endswith(l[2], ".aig")
            println("write: only support .aig format!")
            return 1
        end
        saveFile!(m, l[2]); 0
    end,
    "time" => (m, l) -> (printTime(m); 0),
    "ps" => (m, l) -> (printStats(m); 0),
    "print_stats" => (m, l) -> (printStats(m); 0),
    "b" => cmd_balance, "balance" => cmd_balance,
    "rw" => cmd_rewrite, "rewrite" => cmd_rewrite,
    "rf" => cmd_refactor, "refactor" => cmd_refactor,
    "st" => cmd_strash, "strash" => cmd_strash,
    "resyn2" => cmd_resyn2)

function launchCmd(m::AIGMan, cmd::AbstractString)
    cmd = strip(cmd)
    isempty(cmd) && return
    lits = String.(split(cmd))
    command = lits[1]
    h = get(COMMANDS, command, nothing)
    if h === nothing
        @printf("Command %s not registered, ignored.\n", command)
        return
    end
    if h(m, lits) == 1
        @printf("Command %s not recognized or in wrong format!\n", command)
    end
end

# JIT warm-up (untimed): run every algorithm once on a small AIG (a 12x12 array
# multiplier) with the output going to a scratch file, then start from a fresh manager.
function warmup()
    nb = 12
    nPIs = 2 * nb
    f0 = Int32[]; f1 = Int32[]
    function and!(a, b)
        a > b && ((a, b) = (b, a))
        push!(f0, a); push!(f1, b)
        return Int32(2 * (nPIs + length(f0)))
    end
    or!(a, b) = and!(a ⊻ Int32(1), b ⊻ Int32(1)) ⊻ Int32(1)
    xor!(a, b) = or!(and!(a, b ⊻ Int32(1)), and!(a ⊻ Int32(1), b))
    x = [Int32(2 * k) for k in 1:nb]; y = [Int32(2 * (nb + k)) for k in 1:nb]
    acc = [and!(x[i], y[1]) for i in 1:nb]
    outs = Int32[acc[1]]
    for j in 2:nb
        carry = Int32(1)   # literal 1 = const 0 in this manager's encoding
        nxt = Int32[]
        for i in 1:nb
            a = i < nb ? acc[i + 1] : Int32(1)
            b = and!(x[i], y[j])
            if a == 1 && carry == 1
                push!(nxt, b)
            elseif a == 1
                push!(nxt, xor!(b, carry)); carry = and!(b, carry)
            elseif carry == 1
                push!(nxt, xor!(a, b)); carry = and!(a, b)
            else
                t = xor!(a, b)
                push!(nxt, xor!(t, carry)); carry = or!(and!(a, b), and!(carry, t))
            end
        end
        push!(outs, nxt[1])
        acc = vcat(nxt[2:end], carry)
    end
    append!(outs, acc)
    m = AIGMan()
    m.nPIs = nPIs; m.nPOs = length(outs); m.nNodes = length(f0); m.nObjs = nPIs + length(f0) + 1
    allocHost!(m)
    m.pFanin0[nPIs + 2:end] .= f0; m.pFanin1[nPIs + 2:end] .= f1
    m.pOuts .= outs
    for l in vcat(f0, f1, outs)
        m.pNumFanouts[(l >> 1) + 1] += 1
    end
    m.aigCreated = true
    path = tempname()
    open(path, "w") do io
        redirect_stdout(io) do
            launchCmd(m, "st")
            launchCmd(m, "resyn2")
            launchCmd(m, "b -s")
            launchCmd(m, "st -c")
            launchCmd(m, "ps")
            launchCmd(m, "time")
            launchCmd(m, "write " * path * ".aig")
            verify_main(path * ".aig", path * ".aig")
        end
    end
    rm(path; force = true); rm(path * ".aig"; force = true)
    for r in (ENUM_TIME, EVAL_TIME, REPLACE_TIME, REORDER_TIME, REDUNDANCY_TIME, COPYBACK_TIME, REID_TIME, CHOICE_TIME)
        r[] = 0.0
    end
    JACC.synchronize()
end

function main(args)
    script = ""
    k = 1
    while k <= length(args)
        a = args[k]
        if (a == "-c" || a == "--script") && k < length(args)
            script = args[k + 1]; k += 2
        elseif startswith(a, "--script=")
            script = a[10:end]; k += 1
        else
            k += 1
        end
    end
    if isempty(script)
        println(stderr, "logic-rewrite (JACC): interactive mode is not supported; use -c \"<script>\"")
        exit(1)
    end
    warmup()
    m = AIGMan()
    println("Running in script mode: \"", script, "\".")
    println("============================================")
    cmds = split(script, ";")
    for c in cmds
        launchCmd(m, c)
    end
    # Makefile `run`: ./verify <input.aig> <output.aig> after the script
    reads = String[]; writes = String[]
    for c in cmds
        l = split(strip(c))
        isempty(l) && continue
        l[1] == "read" && length(l) >= 2 && push!(reads, l[2])
        l[1] == "write" && length(l) >= 2 && endswith(l[2], ".aig") && push!(writes, l[2])
    end
    if length(reads) == 1 && !isempty(writes) && isfile(writes[end])
        verify_main(reads[1], writes[end]) == 0 || exit(1)
    end
end

main(ARGS)
