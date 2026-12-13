# rsmt: rectilinear Steiner minimum tree heuristic (Prim's MST plus Steiner
# point insertion, repeated until no point is added). Ported from rsmt-cuda.
# Each net is processed by one warp as in CUDA (a block of 32 work items here),
# with atomic tickets; shuffles and ballots go through shared memory.
# Usage: julia --project=../jacc-common main.jl file_name
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MaxPins = Int32(256)
const TB = Int32(MaxPins * 2)  # tie-breaker base
const WS = 32

# ---------------------------------------------------------------- input

function read_file(path)
    isfile(path) || (println("ERROR: Cannot open input file!"); exit(-1))
    buf = read(path)
    pos = Ref(1)
    n = length(buf)
    function nextline()
        s = pos[]
        e = s
        while e <= n && buf[e] != UInt8('\n'); e += 1; end
        pos[] = e + 1
        return String(buf[s:min(e, n)])
    end
    t = split(nextline())
    t[1] == "grid" || (println("ERROR: Invalid format of grid!"); exit(-1))
    grid = parse.(Int, t[2:4])
    any(<(1), grid) && (println("ERROR: Grid data should be a reasonable number!"); exit(-1))
    for _ in 1:5; nextline(); end  # capacities, widths, spacings: unused
    llx, lly, tile_wid, tile_height = parse.(Int, split(nextline())[1:4])
    line = nextline()
    while isempty(strip(line)); line = nextline(); end
    t = split(line)
    (t[1] == "num" && t[2] == "net") || (println("ERROR: Invalid format of num net!"); exit(-1))
    num_net = parse(Int, t[3])

    # whitespace-separated integers from here on
    @inline isws(c) = c == UInt8(' ') || c == UInt8('\t') || c == UInt8('\n') || c == UInt8('\r')
    function skiptok()
        p = pos[]
        while isws(buf[p]); p += 1; end
        while p <= n && !isws(buf[p]); p += 1; end
        pos[] = p
    end
    function nextint()
        p = pos[]
        while isws(buf[p]); p += 1; end
        neg = buf[p] == UInt8('-')
        neg && (p += 1)
        v = 0
        while p <= n && UInt8('0') <= buf[p] <= UInt8('9')
            v = 10v + (buf[p] - UInt8('0')); p += 1
        end
        pos[] = p
        return neg ? -v : v
    end
    xmax = grid[1] * tile_wid - 1
    ymax = grid[2] * tile_height - 1
    num_pins = Vector{Int}(undef, num_net)
    xs = Vector{Vector{Int32}}(undef, num_net)
    ys = Vector{Vector{Int32}}(undef, num_net)
    for i in 1:num_net
        skiptok(); nextint()
        np = nextint(); nextint()
        np < 2 && (println("ERROR: Net ID, number of pins and min width should be a reasonable number!"); exit(-1))
        num_pins[i] = np
        xv = Vector{Int32}(undef, np); yv = Vector{Int32}(undef, np)
        for j in 1:np
            x = nextint(); y = nextint(); layer = nextint()
            (x >= llx && x <= xmax) || (x = xmax)
            (y >= lly && y <= ymax) || (y = ymax)
            (layer > 0 && layer <= grid[3]) || (println("ERROR: layer should be within grid!"); exit(-1))
            ((x < 0) || (y < 0) || (x >= typemax(Int32) ÷ (MaxPins * 4)) || (y >= typemax(Int32) ÷ (MaxPins * 4))) &&
                (println("ERROR: x or y out of bounds"); exit(-1))
            xv[j] = x; yv[j] = y
        end
        xs[i] = xv; ys[i] = yv
    end
    return num_net, num_pins, xs, ys
end

# ---------------------------------------------------------------- device
# One CUDA warp = one block of 32 work items here, so __syncwarp becomes
# JACC.sync_workgroup. Per-warp __shared__ arrays live in one Int32 buffer:
# dist[P], cnt[P], mindj, ticket, 32 ballot flags; then as Int16:
# source[P], destin[P], adj[P][8].
shlen(P) = 7 * P + 34

@inline med3(a, b, c) = max(min(a, b), min(max(a, b), c))

@inline function buildMST!(num::Int32, base::Int32, x, y, esrc, edst, sh, sh16, lane, ::Val{P}) where {P}
    o_dist = 0; o_mindj = 2P + 1
    o_src = 2 * (2P + 34); o_dst = o_src + P
    @inbounds begin
        numItems = num - Int32(1)
        j = lane
        while j < numItems
            sh[o_dist + j + 1] = typemax(Int32)  # change if ctype changed
            sh16[o_dst + j + 1] = (j + Int32(1)) % Int16
            j += Int32(WS)
        end
        src = Int32(0)
        for cnt in Int32(0):(num - Int32(2))
            lane == Int32(0) && (sh[o_mindj] = typemax(Int32))
            JACC.sync_workgroup()
            xs = x[base + src + 1]; ys = y[base + src + 1]
            mymin = typemax(Int32)
            j = lane
            while j < numItems
                dst = Int32(sh16[o_dst + j + 1])
                dnew = abs(xs - x[base + dst + 1]) + abs(ys - y[base + dst + 1])
                d = sh[o_dist + j + 1]
                if d > dnew
                    d = dnew
                    sh[o_dist + j + 1] = dnew
                    sh16[o_src + j + 1] = src % Int16
                end
                mymin = min(mymin, d * TB + j)  # tie breaker for determinism
                j += Int32(WS)
            end
            # CUDA: one atomicMin per element; the lane's own minimum first (same result)
            mymin != typemax(Int32) && JACC.@atomic :monotonic sh[o_mindj] min mymin
            JACC.sync_workgroup()
            jm = sh[o_mindj] % TB
            src = Int32(sh16[o_dst + jm + 1])
            numItems -= Int32(1)
            JACC.sync_workgroup()
            if lane == Int32(0)
                esrc[base + cnt + 1] = sh16[o_src + jm + 1]
                edst[base + cnt + 1] = src % Int16
                sh[o_dist + jm + 1] = sh[o_dist + numItems + 1]
                sh16[o_src + jm + 1] = sh16[o_src + numItems + 1]
                sh16[o_dst + jm + 1] = sh16[o_dst + numItems + 1]
            end
        end
    end
    return nothing
end

# Returns the new point count (CUDA's __any_sync(updated): it grew).
@inline function insertSteinerPoints!(num::Int32, base::Int32, x, y, esrc, edst, sh, sh16, lane, ::Val{P}) where {P}
    o_dist = 0; o_cnt = P; o_bal = 2P + 2
    o_adj = 2 * (2P + 34) + 2P
    @inbounds begin
        top = num
        i = lane
        while i < top
            sh[o_cnt + i + 1] = Int32(0)
            i += Int32(WS)
        end
        JACC.sync_workgroup()
        e = lane
        while e < top - Int32(1)
            sh[o_dist + e + 1] = Int32(-1)
            s = Int32(esrc[base + e + 1]); d = Int32(edst[base + e + 1])
            if x[base + d + 1] != x[base + s + 1] || y[base + d + 1] != y[base + s + 1]
                ps = (JACC.@atomic :monotonic sh[o_cnt + s + 1] += Int32(1)) - Int32(1)
                sh16[o_adj + s * 8 + ps + 1] = e % Int16
                pd = (JACC.@atomic :monotonic sh[o_cnt + d + 1] += Int32(1)) - Int32(1)
                sh16[o_adj + d * 8 + pd + 1] = e % Int16
            end
            e += Int32(WS)
        end
        JACC.sync_workgroup()
        # best distance for each triangle
        s = lane
        while s < top
            c = sh[o_cnt + s + 1]
            if c >= Int32(2)
                x0 = x[base + s + 1]; y0 = y[base + s + 1]
                for j in Int32(0):(c - Int32(2))
                    e1 = Int32(sh16[o_adj + s * 8 + j + 1])
                    a1 = Int32(esrc[base + e1 + 1])
                    d1 = s != a1 ? a1 : Int32(edst[base + e1 + 1])
                    x1 = x[base + d1 + 1]; y1 = y[base + d1 + 1]
                    for k in (j + Int32(1)):(c - Int32(1))
                        e2 = Int32(sh16[o_adj + s * 8 + k + 1])
                        a2 = Int32(esrc[base + e2 + 1])
                        d2 = s != a2 ? a2 : Int32(edst[base + e2 + 1])
                        stx = med3(x0, x1, x[base + d2 + 1])
                        sty = med3(y0, y1, y[base + d2 + 1])
                        rd = abs(stx - x0) + abs(sty - y0)
                        if rd > Int32(0)
                            rd1 = rd * TB + e1  # tie breaker
                            rd2 = rd * TB + e2
                            JACC.@atomic :monotonic sh[o_dist + e1 + 1] max rd2
                            JACC.@atomic :monotonic sh[o_dist + e2 + 1] max rd1
                        end
                    end
                end
            end
            s += Int32(WS)
        end
        JACC.sync_workgroup()
        # process "triangles": candidate Steiner points, placed by ballot + popc
        e0 = Int32(0)
        while e0 < top - Int32(2)
            e1 = e0 + lane
            insert = false
            stx = sty = Int32(0)
            if e1 < top - Int32(2)
                d1 = sh[o_dist + e1 + 1]
                if d1 > Int32(0)
                    e2 = d1 % TB
                    if e2 > e1
                        d2 = sh[o_dist + e2 + 1]
                        if e1 == d2 % TB
                            s1 = Int32(esrc[base + e1 + 1]); t1 = Int32(edst[base + e1 + 1])
                            x0 = x[base + s1 + 1]; y0 = y[base + s1 + 1]
                            x1 = x[base + t1 + 1]; y1 = y[base + t1 + 1]
                            s2 = Int32(esrc[base + e2 + 1])
                            x2 = x[base + s2 + 1]; y2 = y[base + s2 + 1]
                            if ((x2 == x0) && (y2 == y0)) || ((x2 == x1) && (y2 == y1))
                                t2 = Int32(edst[base + e2 + 1])
                                x2 = x[base + t2 + 1]; y2 = y[base + t2 + 1]
                            end
                            insert = true
                            stx = med3(x0, x1, x2)
                            sty = med3(y0, y1, y2)
                        end
                    end
                end
            end
            sh[o_bal + lane + 1] = Int32(insert)
            JACC.sync_workgroup()
            before = Int32(0); total = Int32(0)
            for l in Int32(0):Int32(WS - 1)
                f = sh[o_bal + l + 1]
                total += f
                l < lane && (before += f)
            end
            if insert
                x[base + num + before + 1] = stx
                y[base + num + before + 1] = sty
            end
            num += total
            JACC.sync_workgroup()
            e0 += Int32(WS)
        end
    end
    return num
end

@inline function steiner!(num, pout, xout, yout, esrc, edst, sh, sh16, lane, vp)
    while true
        buildMST!(num, pout, xout, yout, esrc, edst, sh, sh16, lane, vp)
        top = num
        num = insertSteinerPoints!(num, pout, xout, yout, esrc, edst, sh, sh16, lane, vp)
        num == top && break
    end
    return nothing
end

# Next work index for this warp: lane 0 takes a ticket, broadcast through shared memory.
@inline function ticket!(sh, lane, counter, k, ::Val{P}) where {P}
    o_t = 2P + 2
    @inbounds begin
        lane == Int32(0) && (sh[o_t] = (JACC.@atomic :monotonic counter[k] += Int32(1)) - Int32(1))
        JACC.sync_workgroup()
        i = sh[o_t]
        JACC.sync_workgroup()
    end
    return i
end

# largeNetKernel<24, 64> in CUDA (all nets; those with more than 32 pins go to the worklist)
function small_net_kernel(t, numnets, idxin, xin, yin, idxout, xout, yout, esrc, edst, wl, wlsize, pos, vp::Val{P}) where {P}
    sh = shared_inline(SharedZeros{Int32, shlen(P)}())
    sh16 = reinterpret(Int16, sh)
    lane = (t - 1) % Int32 % Int32(WS)
    @inbounds while true
        i = ticket!(sh, lane, pos, 1, vp)
        i >= numnets && break
        pin = idxin[i + 1]
        num = idxin[i + 2] - pin
        pout = Int32(2) * pin
        lane == Int32(0) && (idxout[i + 1] = pout)
        j = lane
        while j < num
            xout[pout + j + 1] = xin[pin + j + 1]
            yout[pout + j + 1] = yin[pin + j + 1]
            j += Int32(WS)
        end
        if num == Int32(2)
            lane == Int32(0) && (esrc[pout + 1] = Int16(0); edst[pout + 1] = Int16(1))
        elseif num == Int32(3)
            if lane < Int32(3)
                esrc[pout + lane + 1] = lane % Int16; edst[pout + lane + 1] = Int16(3)
            end
            if lane == Int32(0)
                xout[pout + 4] = med3(xin[pin + 1], xin[pin + 2], xin[pin + 3])
                yout[pout + 4] = med3(yin[pin + 1], yin[pin + 2], yin[pin + 3])
            end
        elseif num <= Int32(32)
            steiner!(num, pout, xout, yout, esrc, edst, sh, sh16, lane, vp)
        else
            lane == Int32(0) && (wl[JACC.@atomic :monotonic wlsize[1] += Int32(1)] = i)
        end
    end
    t == 1 && (idxout[numnets + 1] = Int32(2) * idxin[numnets + 1])
    return nothing
end

# smallNetKernel<3, 512> in CUDA (the worklist)
function large_net_kernel(t, idxin, xout, yout, esrc, edst, wl, wlsize, pos, vp::Val{P}) where {P}
    sh = shared_inline(SharedZeros{Int32, shlen(P)}())
    sh16 = reinterpret(Int16, sh)
    lane = (t - 1) % Int32 % Int32(WS)
    @inbounds while true
        k = ticket!(sh, lane, pos, 2, vp)
        k >= wlsize[1] && break
        i = wl[k + 1]
        pin = idxin[i + 1]
        num = idxin[i + 2] - pin
        steiner!(num, Int32(2) * pin, xout, yout, esrc, edst, sh, sh16, lane, vp)
    end
    return nothing
end

function run!(numnets, d_idxin, d_xin, d_yin, d_idxout, d_xout, d_yout, d_esrc, d_edst, d_wl, d_wlsize, d_pos, blocks)
    fill!(d_xout, Int32(-1))
    fill!(d_yout, Int32(-1))
    fill!(d_esrc, Int16(0))
    fill!(d_edst, Int16(0))
    JACC.parallel_for(range = blocks * 24 * WS, f = small_net_kernel,
                      args = (Int32(numnets), d_idxin, d_xin, d_yin, d_idxout, d_xout, d_yout, d_esrc, d_edst,
                              d_wl, d_wlsize, d_pos, Val(64)),
                      threads = WS, sync = false, shmem_size = 4 * shlen(64))
    JACC.parallel_for(range = blocks * 3 * WS, f = large_net_kernel,
                      args = (d_idxin, d_xout, d_yout, d_esrc, d_edst, d_wl, d_wlsize, d_pos, Val(512)),
                      threads = WS, sync = false, shmem_size = 4 * shlen(512))
end

function treeLength(num, x, y, esrc, edst, off)
    len = Int32(0)
    for i in 0:(num - 2)
        s = esrc[off + i + 1]; d = edst[off + i + 1]
        len += abs(x[off + s + 1] - x[off + d + 1]) + abs(y[off + s + 1] - y[off + d + 1])
    end
    return len
end

function main(args)
    println("A Simple, Fast, and GPU-friendly Steiner-Tree Heuristic")
    println("Copyright 2019-2022 Texas State University\n")
    if length(args) != 1
        @printf("Usage: %s file_name \n", PROGRAM_FILE)
        exit(-1)
    end
    @printf("reading input file: %s\n", args[1])
    numnets, num_pins, xs, ys = read_file(args[1])

    idxin = zeros(Int32, numnets + 1)
    hipin = 0
    pos = 0
    for i in 1:numnets
        num = min(num_pins[i], MaxPins)
        hipin = max(hipin, num)
        pos += num
        idxin[i + 1] = pos
    end
    trunc = count(i -> min(num_pins[i], MaxPins) < num_pins[i], 1:numnets)
    @printf("number of nets: %d\n", numnets)
    @printf("max pins per net: %d\n", hipin)
    @printf("truncated nets: %d\n", trunc)
    if hipin > MaxPins
        @printf("ERROR: hi_pin_count must be no more than %d\n", MaxPins)
        exit(-1)
    end
    nin = idxin[end]
    xin = Vector{Int32}(undef, nin); yin = Vector{Int32}(undef, nin)
    for i in 1:numnets
        num = idxin[i + 1] - idxin[i]
        xin[idxin[i] + 1:idxin[i] + num] .= @view xs[i][1:num]
        yin[idxin[i] + 1:idxin[i] + num] .= @view ys[i][1:num]
    end
    size = 2 * nin

    # shortcut: SM count is not queryable in JACC; 28 (RTX 3060), override with SM_COUNT
    SMs = parse(Int, get(ENV, "SM_COUNT", "28"))
    blocks = SMs * 2
    @printf("launching %d thread blocks with %d threads per block\n", blocks, 24 * WS)

    d_idxin = JACC.array(idxin)
    d_xin = JACC.array(xin); d_yin = JACC.array(yin)
    d_idxout = JACC.array(Int32, numnets + 1)
    d_xout = JACC.array(Int32, size); d_yout = JACC.array(Int32, size)
    d_esrc = JACC.array(Int16, size); d_edst = JACC.array(Int16, size)
    d_wl = JACC.array(Int32, numnets)
    d_wlsize = JACC.zeros(Int32, 1)
    d_pos = JACC.zeros(Int32, 2)  # currpos1, currpos2

    # JIT warm-up, untimed (the outputs are reset and recomputed below)
    run!(numnets, d_idxin, d_xin, d_yin, d_idxout, d_xout, d_yout, d_esrc, d_edst, d_wl, d_wlsize, d_pos, blocks)
    fill!(d_wlsize, Int32(0)); fill!(d_pos, Int32(0))  # CUDA: static __device__ zeros

    ns = elapsed_ns() do
        run!(numnets, d_idxin, d_xin, d_yin, d_idxout, d_xout, d_yout, d_esrc, d_edst, d_wl, d_wlsize, d_pos, blocks)
    end
    runtime = ns * 1e-9
    @printf("compute time: %.6f s\n", runtime)
    @printf("throughput: %.0f nets/sec\n", numnets / runtime)

    idxout = Array(d_idxout)
    xout = Array(d_xout); yout = Array(d_yout)
    esrc = Array(d_esrc); edst = Array(d_edst)

    total_len = 0
    total_pin = 0
    for i in 1:numnets
        num = (idxout[i + 1] - idxout[i]) % Int16
        total_len += treeLength(num, xout, yout, esrc, edst, idxout[i])
        total_pin += min(num_pins[i], MaxPins)
    end
    @printf("total wirelength: %d\n", total_len)
    @printf("total pins: %d\n", total_pin)
end

main(ARGS)
