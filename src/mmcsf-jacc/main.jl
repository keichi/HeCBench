# mmcsf: MTTKRP on a mixed-mode CSF (MM-CSF) sparse tensor, all modes, with
# fiber/slice-level atomics; checked against a COO MTTKRP on the CPU.
# Ported from mmcsf-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl -i <tensor.tns> [-m 0] [-R 32] [-f 128] [-w 4] ...
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

Base.@kwdef mutable struct Options
    R::Int = 32
    mode::Int = 0
    warpPerSlice::Int = 4
    nTile::Int = 1
    gridSize::Int = 512
    TBsize::Int = 128
    MIfbTh::Int = 1
    fiberPerWarp::Int = 1
    verbose::Bool = false
    inFileName::String = ""
    outFileName::String = ""
    m0::String = "012"
    m1::String = "120"
    m2::String = "201"
    natOrdering::Bool = false
    redunMode::Int = -1
    fbrThreashold::Int = 99999999
end

mutable struct Tensor
    ndims::Int
    dims::Vector{Int}
    totNnz::Int
    inds::Vector{Vector{Int32}}  # 0-based, one array per mode (C: size_t)
    vals::Vector{Float32}
    modeOrder::Vector{Int}
    fbrPtr::Vector{Vector{Int}}
    fbrIdx::Vector{Vector{Int}}
    nFibers::Int
    fbrLikeSlcInds::Vector{Int}
end
Tensor(ndims, dims) = Tensor(ndims, dims, 0, Vector{Int32}[], Float32[], Int[], Vector{Int}[], Vector{Int}[], 0, Int[])

function print_help_and_exit()
    print("options:\n      -R rank/feature : set the rank (default 32)\n      -m mode : set the mode of MTTKRP (default 0)\n      -w warp per slice: set number of WARPs assign to per slice  (default 4)\n      -i input file name: e.g., ../dataset/delicious.tns \n      -o output file name: optional dump\n")
    exit(1)
end

function parse_cmd_options(args)
    p = Options()
    i = 1
    while i <= length(args)
        args[i][1] != '-' && break
        i += 1
        i > length(args) && print_help_and_exit()
        v = args[i]
        c = args[i - 1][2]
        atoi(s) = something(tryparse(Int, match(r"^\s*[+-]?\d*", s).match), 0)
        if c == 'R'; p.R = atoi(v)
        elseif c == 'm'; p.mode = atoi(v)
        elseif c == 'w'; p.warpPerSlice = atoi(v)
        elseif c == 'l'; p.nTile = atoi(v)
        elseif c == 'f'; p.fbrThreashold = atoi(v)
        elseif c == 'b'; p.TBsize = atoi(v)
        elseif c == 's'; p.fiberPerWarp = atoi(v)
        elseif c == 'h'; p.MIfbTh = atoi(v)
        elseif c == 'g'; p.gridSize = atoi(v)
        elseif c == 'v'; p.verbose = atoi(v) == 1
        elseif c == 'i'; p.inFileName = v
        elseif c == 'o'; p.outFileName = v
        elseif c == 'p'; p.m0 = v
        elseif c == 'q'; p.m1 = v
        elseif c == 'r'; p.m2 = v
        else
            @printf(stderr, "unknown option: -%c\n", c)
            print_help_and_exit()
        end
        i += 1
    end
    return p
end

function order_tensormode(dims, ndims, opt, mode)
    natMode = [(m + mode) % ndims for m in 0:ndims - 1]
    sortModeLen = [dims[natMode[m + 1] + 1] for m in 0:ndims - 1]
    taken = falses(ndims)
    if opt.natOrdering
        println("Natural mode ordering ")
        return natMode
    end
    for i in 1:ndims - 1, j in i + 1:ndims - 1  # linear sort of dimension length
        if sortModeLen[i + 1] > sortModeLen[j + 1]
            sortModeLen[i + 1], sortModeLen[j + 1] = sortModeLen[j + 1], sortModeLen[i + 1]
        end
    end
    sortMode = zeros(Int, ndims)
    sortMode[1] = mode
    taken[mode + 1] = true
    for i in 1:ndims - 1
        for j in 0:ndims - 1
            if sortModeLen[i + 1] == dims[j + 1] && !taken[j + 1]
                sortMode[i + 1] = j
                taken[j + 1] = true
                break
            end
        end
    end
    if opt.verbose
        println("mode ordering: ", join(sortMode, " "), " ")
    end
    return sortMode
end

# fast whitespace tokenizer for the .tns file
function load_tensor(opt)
    fn = opt.inFileName
    if !isfile(fn)
        println("File ", fn, " does not exist!")
        exit(0)
    end
    buf = read(fn)
    numLines = count(==(UInt8('\n')), buf) + (isempty(buf) || buf[end] == UInt8('\n') ? 0 : 1)
    p = Ref(1)
    function token()
        while p[] <= length(buf) && buf[p[]] in (0x20, 0x09, 0x0a, 0x0d)
            p[] += 1
        end
        s = p[]
        while p[] <= length(buf) && !(buf[p[]] in (0x20, 0x09, 0x0a, 0x0d))
            p[] += 1
        end
        return s, p[] - 1
    end
    function int_tok()
        s, e = token()
        s > e && return nothing
        v = 0
        for k in s:e
            v = 10v + (buf[k] - 0x30)
        end
        return v
    end
    ndims = int_tok()
    dims = [int_tok() for _ in 1:ndims]
    X = Tensor(ndims, dims)
    X.totNnz = numLines - 2
    X.inds = [Vector{Int32}(undef, X.totNnz) for _ in 1:ndims]
    X.vals = Vector{Float32}(undef, X.totNnz)
    n = 0
    while true
        idx = int_tok()
        idx === nothing && break
        n += 1
        X.inds[1][n] = idx - 1
        for i in 2:ndims
            X.inds[i][n] = int_tok() - 1
        end
        s, e = token()
        X.vals[n] = parse(Float32, String(buf[s:e]))
    end
    X.modeOrder = order_tensormode(dims, ndims, opt, opt.mode)
    return X
end

# sort by the first ndims-1 modes of modeOrder (sort_pred_3D/4D). boost's
# sample_sort is not stable: ties (same fiber) keep their previous order here.
function sort_COO!(inds, vals, dims, modeOrder, ndims, totNnz)
    totNnz == 0 && return
    key = zeros(UInt64, totNnz)
    for k in 1:ndims - 1
        m = modeOrder[k] + 1
        d = UInt64(dims[m])
        im = inds[m]
        @inbounds for x in 1:totNnz
            key[x] = key[x] * d + UInt64(im[x])
        end
    end
    perm = sortperm(key; alg = Base.Sort.DEFAULT_STABLE)
    for m in 1:ndims
        permute!(inds[m], perm)
    end
    permute!(vals, perm)
end

# create_TiledHCSR; reads one past the end like the C code (a zero here)
function create_TiledHCSR!(T, opt)
    fbrThreashold = opt.fbrThreashold
    fbrSThreshold = 128
    nd = T.ndims
    T.fbrPtr = [Int[] for _ in 1:nd - 1]
    T.fbrIdx = [Int[] for _ in 1:nd - 1]
    ind(m, idx) = idx < T.totNnz ? Int(T.inds[T.modeOrder[m + 1] + 1][idx + 1]) : 0
    prevId = zeros(Int, nd - 1)
    fbrId = zeros(Int, nd - 1)
    for i in 0:nd - 2
        prevId[i + 1] = ind(i, 0)
        push!(T.fbrPtr[i + 1], 0)
        push!(T.fbrIdx[i + 1], prevId[i + 1])
    end
    idx = 1
    fiberSNnz = 1
    while idx < T.totNnz
        for i in 0:nd - 2
            fbrId[i + 1] = ind(i, idx)
        end
        fiberNnz = 1
        sameFbr = true
        for i in 0:nd - 2
            fbrId[i + 1] != prevId[i + 1] && (sameFbr = false)
        end
        while sameFbr && idx < T.totNnz && fiberNnz < fbrThreashold
            idx += 1
            fiberNnz += 1
            fiberSNnz += 1
            for i in 0:nd - 2
                fbrId[i + 1] = ind(i, idx)
                fbrId[i + 1] != prevId[i + 1] && (sameFbr = false)
            end
        end
        idx == T.totNnz && break
        push!(T.fbrPtr[nd - 1], idx)
        push!(T.fbrIdx[nd - 1], fbrId[nd - 1])
        for i in nd - 3:-1:0
            diffFbr = false
            iDim = i
            while iDim > -1
                if fbrId[iDim + 1] != prevId[iDim + 1]
                    diffFbr = true
                elseif nd == 4 && iDim == 1 && fiberSNnz > fbrSThreshold  # splitting fbrS for 4D
                    diffFbr = true
                end
                iDim -= 1
            end
            if diffFbr
                nd == 4 && i == 1 && (fiberSNnz = 1)
                push!(T.fbrIdx[i + 1], fbrId[i + 1])
                push!(T.fbrPtr[i + 1], length(T.fbrPtr[i + 2]) - 1)
            end
        end
        prevId .= fbrId
        idx += 1
        fiberSNnz += 1
    end
    push!(T.fbrPtr[nd - 1], idx)
    push!(T.fbrIdx[nd - 1], fbrId[nd - 1])
    for i in nd - 3:-1:0
        push!(T.fbrPtr[i + 1], length(T.fbrPtr[i + 2]) - 1)
    end
    T.nFibers = length(T.fbrPtr[2])
end

function create_fbrLikeSlcInds!(T)
    T.fbrLikeSlcInds = zeros(Int, T.nFibers)  # last entry unset in C (malloc)
    for slc in 0:length(T.fbrIdx[1]) - 1
        for fbr in T.fbrPtr[1][slc + 1]:T.fbrPtr[1][slc + 2] - 1
            T.fbrLikeSlcInds[fbr + 1] = T.fbrIdx[1][slc + 1]
        end
    end
end

# ---------------- kernels (one work item per CUDA thread) ----------------
struct KP  # launch constants
    nFibers::Int32
    R::Int32
    warpPerSlice::Int32
    logOfWPC::Int32
    fbrPerWarp::Int32
    logOfFPW::Int32
    bdim::Int32
end

@inline function ids(g, k::KP, fpw::Bool)
    gId = (g - 1) % Int32
    tId = gId % k.bdim
    laneId = tId & Int32(31)
    workId = (tId & ((Int32(1) << (Int32(5) + k.logOfWPC)) - Int32(1))) >> Int32(5)
    f = gId >> (Int32(5) + k.logOfWPC)
    fpw && (f <<= k.logOfFPW)
    return laneId, workId, f
end

@inline atomic_add!(a, i, v) = (@inbounds JACC.@atomic :monotonic a[i] += v; nothing)

# 3D: slice atomics
@inline function k_slc(g, vals, fls, inds2, fbrPtr1, fbrIdx1, dU, u0, u1, u2, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbr = ids(g, k, true)
    tmp = 0.0f0
    @inbounds if fbr < k.nFibers - o
        diffFiber = false
        idx0 = Int32(0)
        fr = Int32(0)
        while fr < k.fbrPerWarp && (fbr + fr) < (k.nFibers - o)
            diffFiber = false
            idx1 = fbrIdx1[fbr + fr + o]
            idx0 = fls[fbr + fr + o]
            tmp_val = 0.0f0
            x = fbrPtr1[fbr + fr + o] + workId
            while x < fbrPtr1[fbr + fr + Int32(2)]
                idx2 = inds2[x + o]
                r = laneId
                while r < R
                    tmp_val += vals[x + o] * dU[u2 + idx2 * R + r + o]
                    r += Int32(32)
                end
                x += k.warpPerSlice
            end
            r = laneId
            while r < R
                tmp += tmp_val * dU[u1 + idx1 * R + r + o]
                r += Int32(32)
            end
            if fls[fbr + fr + o] != fls[fbr + fr + Int32(2)]
                diffFiber = true
                r = laneId
                while r < R
                    atomic_add!(dU, u0 + idx0 * R + r + o, tmp)
                    r += Int32(32)
                end
                tmp = 0.0f0
            end
            fr += o
        end
        if !diffFiber
            r = laneId
            while r < R
                atomic_add!(dU, u0 + idx0 * R + r + o, tmp)
                r += Int32(32)
            end
        end
    end
    return nothing
end

# 4D: slice atomics
@inline function k_slc4(g, vals, fls, inds3, fbrPtr1, fbrIdx1, fbrPtr2, fbrIdx2, dU, u0, u1, u2, u3, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbrS = ids(g, k, true)
    tmp = 0.0f0
    tmp2 = 0.0f0
    @inbounds if fbrS < k.nFibers - o
        diffFiber = false
        idx0 = Int32(0)
        fr = Int32(0)
        while fr < k.fbrPerWarp && (fbrS + fr) < (k.nFibers - o)
            diffFiber = false
            idx1 = fbrIdx1[fbrS + fr + o]
            idx0 = fls[fbrS + fr + o]
            tmp = 0.0f0
            fbr = fbrPtr1[fbrS + fr + o] + workId
            while fbr < fbrPtr1[fbrS + fr + Int32(2)]
                idx2 = fbrIdx2[fbr + o]
                tmp_val = 0.0f0
                for x in fbrPtr2[fbr + o]:fbrPtr2[fbr + Int32(2)] - o
                    idx3 = inds3[x + o]
                    r = laneId
                    while r < R
                        tmp_val += vals[x + o] * dU[u3 + idx3 * R + r + o]
                        r += Int32(32)
                    end
                end
                r = laneId
                while r < R
                    tmp += tmp_val * dU[u2 + idx2 * R + r + o]
                    r += Int32(32)
                end
                fbr += k.warpPerSlice
            end
            r = laneId
            while r < R
                tmp2 += tmp * dU[u1 + idx1 * R + r + o]
                r += Int32(32)
            end
            if fls[fbrS + fr + o] != fls[fbrS + fr + Int32(2)]
                diffFiber = true
                r = laneId
                while r < R
                    atomic_add!(dU, u0 + idx0 * R + r + o, tmp2)
                    r += Int32(32)
                end
                tmp2 = 0.0f0
            end
            fr += o
        end
        if !diffFiber
            r = laneId
            while r < R
                atomic_add!(dU, u0 + idx0 * R + r + o, tmp2)
                r += Int32(32)
            end
        end
    end
    return nothing
end

# 4D: fiber-slice atomics
@inline function k_fbrS4(g, vals, fls, inds3, fbrPtr1, fbrIdx1, fbrPtr2, fbrIdx2, dU, u0, u1, u2, u3, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbrS = ids(g, k, false)
    @inbounds if fbrS < k.nFibers - o
        tmp = 0.0f0
        idx0 = fbrIdx1[fbrS + o]
        idx3 = fls[fbrS + o]
        fbr = fbrPtr1[fbrS + o] + workId
        while fbr < fbrPtr1[fbrS + Int32(2)]
            idx1 = fbrIdx2[fbr + o]
            tmp_val = 0.0f0
            for x in fbrPtr2[fbr + o]:fbrPtr2[fbr + Int32(2)] - o
                idx2 = inds3[x + o]
                r = laneId
                while r < R
                    tmp_val += vals[x + o] * dU[u2 + idx2 * R + r + o]
                    r += Int32(32)
                end
            end
            r = laneId
            while r < R
                tmp += tmp_val * dU[u1 + idx1 * R + r + o]
                r += Int32(32)
            end
            fbr += k.warpPerSlice
        end
        r = laneId
        while r < R
            tmp2 = tmp * dU[u3 + idx3 * R + r + o]
            atomic_add!(dU, u0 + idx0 * R + r + o, tmp2)
            r += Int32(32)
        end
    end
    return nothing
end

# 3D: fiber atomics
@inline function k_fbr(g, vals, fls, inds2, fbrPtr1, fbrIdx1, dU, u0, u1, u2, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbr = ids(g, k, false)
    @inbounds if fbr < k.nFibers - o
        tmp_val = 0.0f0
        idx0 = fbrIdx1[fbr + o]
        idx2 = fls[fbr + o]
        x = fbrPtr1[fbr + o] + workId
        while x < fbrPtr1[fbr + Int32(2)]
            idx1 = inds2[x + o]
            r = laneId
            while r < R
                tmp_val += vals[x + o] * dU[u1 + idx1 * R + r + o]
                r += Int32(32)
            end
            x += k.warpPerSlice
        end
        r = laneId
        while r < R
            tmp = tmp_val * dU[u2 + idx2 * R + r + o]
            atomic_add!(dU, u0 + idx0 * R + r + o, tmp)
            r += Int32(32)
        end
    end
    return nothing
end

# 4D: fiber atomics
@inline function k_fbr4(g, vals, fls, inds3, fbrPtr1, fbrIdx1, fbrPtr2, fbrIdx2, dU, u0, u1, u2, u3, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbrS = ids(g, k, false)
    @inbounds if fbrS < k.nFibers - o
        idx2 = fls[fbrS + o]
        idx3 = fbrIdx1[fbrS + o]
        fbr = fbrPtr1[fbrS + o] + workId
        while fbr < fbrPtr1[fbrS + Int32(2)]
            idx0 = fbrIdx2[fbr + o]
            tmp = 0.0f0
            for x in fbrPtr2[fbr + o]:fbrPtr2[fbr + Int32(2)] - o
                idx1 = inds3[x + o]
                r = laneId
                while r < R
                    tmp += vals[x + o] * dU[u1 + idx1 * R + r + o]
                    r += Int32(32)
                end
            end
            r = laneId
            while r < R
                atomic_add!(dU, u0 + idx0 * R + r + o, tmp * dU[u2 + idx2 * R + r + o] * dU[u3 + idx3 * R + r + o])
                r += Int32(32)
            end
            fbr += k.warpPerSlice
        end
    end
    return nothing
end

# 3D: nonzero atomics
@inline function k_all(g, vals, fls, inds2, fbrPtr1, fbrIdx1, dU, u0, u1, u2, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbr = ids(g, k, false)
    tmp = 0.0f0
    @inbounds if fbr < k.nFibers - o
        idx1 = fls[fbr + o]
        idx2 = fbrIdx1[fbr + o]
        r = laneId
        while r < R
            tmp = dU[u1 + idx1 * R + r + o] * dU[u2 + idx2 * R + r + o]
            r += Int32(32)
        end
        x = fbrPtr1[fbr + o] + workId
        while x < fbrPtr1[fbr + Int32(2)]
            idx0 = inds2[x + o]
            r = laneId
            while r < R
                tmp_val = vals[x + o] * tmp
                atomic_add!(dU, u0 + idx0 * R + r + o, tmp_val)
                r += Int32(32)
            end
            x += k.warpPerSlice
        end
    end
    return nothing
end

# 4D: nonzero atomics
@inline function k_all4(g, vals, fls, inds3, fbrPtr1, fbrIdx1, fbrPtr2, fbrIdx2, dU, u0, u1, u2, u3, k::KP)
    o = Int32(1); R = k.R
    laneId, workId, fbrS = ids(g, k, false)
    tmp_val = 0.0f0
    @inbounds if fbrS < k.nFibers - o
        idx1 = fls[fbrS + o]
        idx2 = fbrIdx1[fbrS + o]
        r = laneId
        while r < R
            tmp_val = dU[u1 + idx1 * R + r + o] * dU[u2 + idx2 * R + r + o]
            r += Int32(32)
        end
        fbr = fbrPtr1[fbrS + o] + workId
        while fbr < fbrPtr1[fbrS + Int32(2)]
            idx3 = fbrIdx2[fbr + o]
            for x in fbrPtr2[fbr + o]:fbrPtr2[fbr + Int32(2)] - o
                idx0 = inds3[x + o]
                r = laneId
                while r < R
                    tmp = vals[x + o] * dU[u3 + idx3 * R + r + o] * tmp_val
                    atomic_add!(dU, u0 + idx0 * R + r + o, tmp)
                    r += Int32(32)
                end
            end
            fbr += k.warpPerSlice
        end
    end
    return nothing
end

dev32(v) = JACC.array(Int32.(v))

# MTTKRP_MIHCSR_GPU: all partitions, all MTTKRP modes; output U[ndims-1]
function mttkrp_gpu(TX, U, opt; quiet = false)
    nd = TX[1].ndims
    parts = [m for m in 1:nd if TX[m].totNnz > 0]
    cat(f) = reduce(vcat, [f(TX[m]) for m in parts])
    dVals = JACC.array(cat(t -> t.vals))
    dFbrLikeSlcInds = dev32(cat(t -> t.fbrLikeSlcInds))
    dfbrPtr1 = dev32(cat(t -> t.fbrPtr[2]))
    dFbrIdx1 = dev32(cat(t -> t.fbrIdx[2]))
    dInds = dev32(cat(t -> t.inds[t.modeOrder[nd] + 1]))  # dInds2 (3D) / dInds3 (4D)
    if nd == 4
        dFbrPtr2 = dev32(cat(t -> t.fbrPtr[3]))
        dFbrIdx2 = dev32(cat(t -> t.fbrIdx[3]))
    end
    szDU = [U[m].nRows * U[m].nCols for m in 1:nd]
    base = [sum(szDU[1:m - 1]; init = 0) for m in 1:nd]
    hU = zeros(Float32, sum(szDU))
    for m in 2:nd
        hU[base[m] + 1:base[m] + szDU[m]] .= U[m].vals
    end
    dU = JACC.array(hU)

    for MTTKRPmode in 0:nd - 1
        if MTTKRPmode > 0
            mode = MTTKRPmode - 1
            fill!(U[mode + 1].vals, Float32(mode + 0.5))
            copyto!(dU, base[mode + 1] + 1, U[mode + 1].vals, 1, szDU[mode + 1])
            copyto!(dU, base[mode + 2] + 1, zeros(Float32, szDU[mode + 2]), 1, szDU[mode + 2])
        end
        dLoc = dFbrLoc = dFbrLoc2 = 0
        for m in 1:nd
            T = TX[m]
            if m > 1 && TX[m - 1].totNnz > 0
                dLoc += TX[m - 1].totNnz
                dFbrLoc += length(TX[m - 1].fbrPtr[2])
                dFbrLoc2 += nd == 4 ? length(TX[m - 1].fbrPtr[3]) : 0
            end
            T.totNnz == 0 && continue
            dULoc = [Int32(base[T.modeOrder[mm] + 1]) for mm in 1:nd]
            B = opt.TBsize
            w = opt.warpPerSlice
            logW = Int32(floor(log2(w)))
            vv = view(dVals, dLoc + 1:dLoc + T.totNnz)
            fls = view(dFbrLikeSlcInds, dFbrLoc + 1:dFbrLoc + length(T.fbrIdx[2]))
            ii = view(dInds, dLoc + 1:dLoc + T.totNnz)
            p1 = view(dfbrPtr1, dFbrLoc + 1:dFbrLoc + length(T.fbrPtr[2]))
            i1 = view(dFbrIdx1, dFbrLoc + 1:dFbrLoc + length(T.fbrIdx[2]))
            if nd == 4
                p2 = view(dFbrPtr2, dFbrLoc2 + 1:dFbrLoc2 + length(T.fbrPtr[3]))
                i2 = view(dFbrIdx2, dFbrLoc2 + 1:dFbrLoc2 + length(T.fbrIdx[3]))
            end
            launch(f, grid, args) = JACC.parallel_for(range = grid * B, f = f, args = args,
                                                      sync = false, shmem_size = 0, threads = B)
            if T.modeOrder[1] == MTTKRPmode
                quiet || print("Run the implemention: Slc atomics\n")
                fpw = opt.fiberPerWarp
                if w > B ÷ 32 || fpw > B ÷ 32
                    print("warpPerFbr (-w) or fbrPerWarp (-s) cannot be higher than threadblock size!\nhint: increase -b!\n")
                    return -1
                end
                k = KP(T.nFibers, opt.R, w, logW, fpw, Int32(floor(log2(fpw))), B)
                grid = (w * 32 * ((T.nFibers + fpw - 1) ÷ fpw) + B - 1) ÷ B
                if nd == 3
                    launch(k_slc, grid, (vv, fls, ii, p1, i1, dU, dULoc[1], dULoc[2], dULoc[3], k))
                else
                    launch(k_slc4, grid, (vv, fls, ii, p1, i1, p2, i2, dU, dULoc[1], dULoc[2], dULoc[3], dULoc[4], k))
                end
            else
                kind = nd == 4 && T.modeOrder[2] == MTTKRPmode ? :fbrS :
                       T.modeOrder[nd - 1] == MTTKRPmode ? :fbr :
                       T.modeOrder[nd] == MTTKRPmode ? :all : :none
                kind == :none && continue
                quiet || print(kind == :fbrS ? "Run the implemention: FbrS atomics\n" :
                               kind == :fbr ? "Run the implemention: Fbr atomics\n" : "Run the implemention: nnz atomics\n")
                if w > B ÷ 32
                    print("warpPerFbr (-w) cannot be higher than threadblock size! hint: increase -b!\n")
                    return -1
                end
                k = KP(T.nFibers, opt.R, w, logW, 1, 0, B)
                grid = (w * 32 * T.nFibers + B - 1) ÷ B
                u = dULoc
                if kind == :fbrS
                    launch(k_fbrS4, grid, (vv, fls, ii, p1, i1, p2, i2, dU, u[2], u[3], u[4], u[1], k))
                elseif kind == :fbr
                    nd == 3 ? launch(k_fbr, grid, (vv, fls, ii, p1, i1, dU, u[2], u[3], u[1], k)) :
                              launch(k_fbr4, grid, (vv, fls, ii, p1, i1, p2, i2, dU, u[3], u[4], u[1], u[2], k))
                else
                    nd == 3 ? launch(k_all, grid, (vv, fls, ii, p1, i1, dU, u[3], u[1], u[2], k)) :
                              launch(k_all4, grid, (vv, fls, ii, p1, i1, p2, i2, dU, u[4], u[1], u[2], u[3], k))
                end
            end
            JACC.synchronize()
        end
    end
    copyto!(U[nd].vals, 1, dU, base[nd] + 1, szDU[nd])

    for a in (dVals, dFbrLikeSlcInds, dfbrPtr1, dFbrIdx1, dInds, dU)
        finalize(a)
    end
    if nd == 4
        finalize(dFbrPtr2); finalize(dFbrIdx2)
    end
    quiet && return 0
    slc = sfb = fb = nnz = 0
    for m in parts
        slc += length(TX[m].fbrIdx[1])
        if nd == 3
            fb += length(TX[m].fbrPtr[2])
        else
            sfb += length(TX[m].fbrPtr[2])
            fb += length(TX[m].fbrPtr[3])
        end
        nnz += TX[m].totNnz
    end
    println("Resource usage: ")
    if nd == 3
        println(" nSlc:", slc, ", nFibers:", fb, ", nnz:", nnz)
    else
        println(" nSlc:", slc, ", nSFibers:", sfb, ", nFibers:", fb, ", nnz:", nnz)
    end
    return 0
end

mutable struct Matrix
    nRows::Int
    nCols::Int
    vals::Vector{Float32}
end

function print_matrix(U, mode)
    println(U[mode + 1].nRows, " x ", U[mode + 1].nCols, " matrix")
    for i in 0:2
        for j in 0:2
            @printf("%.2f\t", U[mode + 1].vals[i * U[mode + 1].nCols + j + 1])
        end
        println()
    end
end

function mttkrp_coo_cpu!(X, U, opt)
    nd = X.ndims
    R = opt.R
    cm = [(m + opt.mode) % nd + 1 for m in 0:nd - 1]
    U0 = U[cm[1]].vals; U1 = U[cm[2]].vals; U2 = U[cm[3]].vals
    I0 = X.inds[cm[1]]; I1 = X.inds[cm[2]]; I2 = X.inds[cm[3]]
    if nd == 3
        @inbounds for x in 1:X.totNnz
            i0 = Int(I0[x]) * R; i1 = Int(I1[x]) * R; i2 = Int(I2[x]) * R
            for r in 1:R
                U0[i0 + r] += X.vals[x] * U1[i1 + r] * U2[i2 + r]
            end
        end
    else
        U3 = U[cm[4]].vals; I3 = X.inds[cm[4]]
        @inbounds for x in 1:X.totNnz
            i0 = Int(I0[x]) * R; i1 = Int(I1[x]) * R; i2 = Int(I2[x]) * R; i3 = Int(I3[x]) * R
            for r in 1:R
                U0[i0 + r] += X.vals[x] * U1[i1 + r] * U2[i2 + r] * U3[i3 + r]
            end
        end
    end
end

function correctness_check(out, COOout, nr, nc)
    mismatch = 0
    maxDiff = 0.0f0
    precision = 0.1f0
    for i in 0:nr - 1, j in 0:nc - 1
        diff = abs(out[i * nc + j + 1] - COOout[i * nc + j + 1])
        if diff > precision
            diff > maxDiff && (maxDiff = diff)
            if mismatch < 5 && j == 0
                @printf("mismatch at (%d,%d) got: %f exp: %f. \n", i, j, out[i * nc + j + 1], COOout[i * nc + j + 1])
            end
            mismatch += 1
        end
    end
    if mismatch == 0
        println("PASS!")
    else
        @printf("%d mismatches found at %f precision. \n", mismatch, precision)
        @printf("Maximum diff %f. \n", maxDiff)
    end
end

randomize_mats!(X, U) = for m in X.modeOrder; fill!(U[m + 1].vals, Float32(m + 0.5)); end

function main(args)
    opt = parse_cmd_options(args)
    print("\nStarting MTTKRP..\n")
    X = load_tensor(opt)
    nd = X.ndims

    t0 = time_ns()
    sort_COO!(X.inds, X.vals, X.dims, X.modeOrder, nd, X.totNnz)
    @printf("Sort time : %.3f sec \n", (time_ns() - t0) * 1e-9)

    if nd > 4
        println("Supported tensor dimension is 3 or 4.")
        exit(0)
    end
    if opt.mode > nd - 1
        println("Mode cannot be larger than tensor dimension.")
        exit(0)
    end
    opt.mode = 0

    U = [Matrix(X.dims[m], opt.R, Vector{Float32}(undef, X.dims[m] * opt.R)) for m in 1:nd]
    randomize_mats!(X, U)

    # arrX[m] share X's index arrays: each sort below reorders X in place
    modeOrders = [order_tensormode(X.dims, nd, opt, m) for m in 0:nd - 1]
    redunMode = -1
    for m in 1:nd - 1
        mo = modeOrders[m + 1]
        for p in m - 1:-1:0  # m == 1: p = 0; m == 2: 0, 1; m == 3: 0, 1, 2
            q = modeOrders[p + 1]
            if mo[2] == q[1] && mo[1] == q[2]
                redunMode = m
            end
        end
    end
    for m in 0:nd - 1
        m != redunMode && sort_COO!(X.inds, X.vals, X.dims, modeOrders[m + 1], nd, X.totNnz)
    end
    opt.redunMode = redunMode

    # mm_partition_reuseBased ends every nonzero's choice with `mode = 2`: all
    # nonzeros go to partition 2. Its fiber statistics (create_HCSR of arrX,
    # nnzPerFiber) only feed that overridden choice, so they are not computed.
    t0 = time_ns()
    TX = [Tensor(nd, copy(X.dims)) for _ in 1:nd]
    for m in 1:nd
        TX[m].modeOrder = modeOrders[m]
        TX[m].inds = [Int32[] for _ in 1:nd]
    end
    TX[3].totNnz = X.totNnz
    TX[3].inds = [copy(X.inds[i]) for i in 1:nd]
    TX[3].vals = copy(X.vals)
    @printf("mm_partition & populate - time: %.3f sec \n", (time_ns() - t0) * 1e-9)

    t0 = time_ns()
    for m in 1:nd
        T = TX[m]
        if T.totNnz > 0
            sort_COO!(T.inds, T.vals, T.dims, T.modeOrder, nd, T.totNnz)
            create_TiledHCSR!(T, opt)
            create_fbrLikeSlcInds!(T)
        end
    end
    @printf("Sort,createCSF,createFbrIND - time: %.3f sec \n", (time_ns() - t0) * 1e-9)

    print("Starting MM-CSF on a GPU\n")
    # warm-up (JIT) with the full call: it restores U itself
    mttkrp_gpu(TX, U, opt; quiet = true)
    randomize_mats!(X, U)
    t0 = time_ns()
    mttkrp_gpu(TX, U, opt)
    @printf("Total GPU time: %.3f sec \n", (time_ns() - t0) * 1e-9)

    if !isempty(opt.outFileName)
        println("Save results to a file")
        open(opt.outFileName, "w") do f
            M = U[opt.mode + 1]
            println(f, M.nRows, " x ", M.nCols, " matrix")
            for i in 0:M.nRows - 1
                for j in 0:M.nCols - 1
                    @printf(f, "%.2f\t", M.vals[i * M.nCols + j + 1])
                end
                println(f)
            end
        end
    end

    opt.mode = nd - 1
    mode = opt.mode
    out = copy(U[mode + 1].vals)
    print_matrix(U, mode)
    randomize_mats!(X, U)
    fill!(U[mode + 1].vals, 0.0f0)
    @printf("Correctness check with COO on mode %d.\n", mode)
    mttkrp_coo_cpu!(X, U, opt)
    print_matrix(U, mode)
    correctness_check(out, U[mode + 1].vals, U[mode + 1].nRows, U[mode + 1].nCols)
end

main(ARGS)
