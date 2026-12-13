# verify.cpp: structural checks of the produced AIG and bit-parallel random
# simulation against the input (std::mt19937_64 seeded with 0xC0FFEE).

mutable struct MT19937_64
    mt::Vector{UInt64}
    idx::Int
end
function MT19937_64(seed::UInt64)
    mt = Vector{UInt64}(undef, 312)
    mt[1] = seed
    for i in 2:312
        mt[i] = 0x5851f42d4c957f2d * (mt[i - 1] ⊻ (mt[i - 1] >> 62)) + UInt64(i - 1)
    end
    return MT19937_64(mt, 313)
end
function (g::MT19937_64)()
    mt = g.mt
    if g.idx > 312
        for i in 1:312
            x = (mt[i] & 0xffffffff80000000) | (mt[mod1(i + 1, 312)] & 0x000000007fffffff)
            xa = x >> 1
            isodd(x) && (xa ⊻= 0xb5026f5aa96619e9)
            mt[i] = mt[mod1(i + 156, 312)] ⊻ xa
        end
        g.idx = 1
    end
    y = mt[g.idx]; g.idx += 1
    y ⊻= (y >> 29) & 0x5555555555555555
    y ⊻= (y << 17) & 0x71d67fffeda60000
    y ⊻= (y << 37) & 0xfff7eee000000000
    y ⊻= y >> 43
    return y
end

struct VAig
    M::Int; I::Int; O::Int; A::Int
    outs::Vector{Int}; rhs0::Vector{Int}; rhs1::Vector{Int}
end

function parseAigV(path)
    data = try
        read(path)
    catch
        @printf(stderr, "verify: cannot open %s\n", path)
        return nothing
    end
    p = 1
    hdr = ""
    while p <= length(data) && data[p] != UInt8('\n'); p += 1; end
    hdr = String(data[1:p - 1])
    t = split(hdr)
    if length(t) < 6 || t[1] != "aig"
        @printf(stderr, "verify: bad AIGER header in %s\n", path)
        return nothing
    end
    M, I, L, O, A = parse.(Int, t[2:6])
    if L != 0
        @printf(stderr, "verify: latches unsupported in %s\n", path)
        return nothing
    end
    p += 1
    outs = zeros(Int, O)
    for i in 1:O
        outs[i] = catoi(data, p)
        while p <= length(data) && data[p] != UInt8('\n'); p += 1; end
        p += 1
    end
    rhs0 = zeros(Int, A); rhs1 = zeros(Int, A)
    for k in 0:A - 1
        lhs = 2 * (I + 1 + k)
        d0, p = aigDecodeBinary(data, p)
        d1, p = aigDecodeBinary(data, p)
        r0 = lhs - Int(d0); r1 = r0 - Int(d1)
        rhs0[k + 1] = r0; rhs1[k + 1] = r1
    end
    return VAig(M, I, O, A, outs, rhs0, rhs1)
end

function checkStructure(g::VAig, name)
    ok = true
    if g.M != g.I + g.A
        @printf(stderr, "verify[%s]: header M(%d) != I(%d)+A(%d)\n", name, g.M, g.I, g.A)
        ok = false
    end
    k = 0
    while k < g.A && ok
        lhsVar = g.I + 1 + k
        v0 = g.rhs0[k + 1] >> 1; v1 = g.rhs1[k + 1] >> 1
        if v0 >= lhsVar || v1 >= lhsVar
            @printf(stderr, "verify[%s]: gate %d references non-earlier var\n", name, lhsVar)
            ok = false
        end
        if g.rhs1[k + 1] > g.rhs0[k + 1]
            @printf(stderr, "verify[%s]: gate %d fanins not ordered\n", name, lhsVar)
            ok = false
        end
        k += 1
    end
    for i in 0:g.O - 1
        if (g.outs[i + 1] >> 1) > g.M
            @printf(stderr, "verify[%s]: output %d references undefined var\n", name, i)
            ok = false
        end
    end
    return ok
end

function simulateV(g::VAig, W, piVals)
    nVars = g.M + 1
    val = zeros(UInt64, nVars * W)
    for v in 1:g.I
        copyto!(val, v * W + 1, piVals, (v - 1) * W + 1, W)
    end
    for k in 0:g.A - 1
        gvar = g.I + 1 + k
        l0 = g.rhs0[k + 1]; l1 = g.rhs1[k + 1]
        a = (l0 >> 1) * W; b = (l1 >> 1) * W; o = gvar * W
        ca = isodd(l0) ? ~UInt64(0) : UInt64(0)
        cb = isodd(l1) ? ~UInt64(0) : UInt64(0)
        @inbounds for w in 1:W
            val[o + w] = (val[a + w] ⊻ ca) & (val[b + w] ⊻ cb)
        end
    end
    po = zeros(UInt64, g.O * W)
    for i in 0:g.O - 1
        lit = g.outs[i + 1]
        s = (lit >> 1) * W
        c = isodd(lit) ? ~UInt64(0) : UInt64(0)
        for w in 1:W
            po[i * W + w] = val[s + w] ⊻ c
        end
    end
    return po
end

function verify_main(inPath, outPath, nVec = 4096)
    nVec = max(nVec, 64)
    W = (nVec + 63) ÷ 64
    a = parseAigV(inPath)
    b = parseAigV(outPath)
    (a === nothing || b === nothing) && return 2
    @printf("%s: I/O=%d/%d A=%d\n", inPath, a.I, a.O, a.A)
    @printf("%s: I/O=%d/%d A=%d\n", outPath, b.I, b.O, b.A)
    structOk = checkStructure(a, "input") & checkStructure(b, "output")
    if !structOk
        println("FAIL: structural invariants violated")
        return 1
    end
    if a.I != b.I || a.O != b.O
        println("FAIL: primary I/O counts differ -> not equivalent")
        return 1
    end
    rng = MT19937_64(UInt64(0xC0FFEE))
    piVals = [rng() for _ in 1:a.I * W]
    poA = simulateV(a, W, piVals)
    poB = simulateV(b, W, piVals)
    firstBad = -1
    for i in 0:a.O - 1
        for w in 1:W
            if poA[i * W + w] != poB[i * W + w]
                firstBad = i
                break
            end
        end
    end
    @printf("simulated %d random input vectors over %d outputs\n", W * 64, a.O)
    if firstBad >= 0
        @printf("FAIL: NOT EQUIVALENT (first differing output PO#%d)\n", firstBad)
        return 1
    end
    println("PASS: EQUIVALENT (all outputs match on every random vector)")
    return 0
end
