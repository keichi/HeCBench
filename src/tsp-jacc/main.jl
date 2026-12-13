# tsp: 2-opt hill climbing with random restarts for the symmetric TSP, one climber
# per workgroup. Ported from tsp-cuda (its timing loop and output lines; -omp differs).
# Usage: main.jl <input_file> <restart_count> <repeat>
# The block cooperation stays: workgroups of best_thread_count() items with
# JACC.sync_workgroup and one JACC.shared array holding px_s/py_s (Float32 bits), bf_s
# and buf_s. The j loop over a tile is unrolled 4x with loads first, as nvcc does (one
# 128-item block per SM is latency-bound): global-memory tiles were ~2.7x, unrolled 1.8x,
# shared + unrolled 1.36x (contended GPU). The winner among equal best moves is
# non-deterministic in the original; the port's result matched CUDA's (36963, 13684).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const tilesize = 128

@inline function LCG_random(seed::UInt32)
    m = UInt32(2147483648)
    a = UInt32(26757677)
    c = UInt32(1)
    seed = (a * seed + c) % m
    return Float32(seed) / Float32(m), seed
end

# -use_fast_math: sqrtf is sqrt.approx
@inline dist(px, py, a, b) = unsafe_trunc(Int32, @fastmath sqrt((px[a] - px[b]) * (px[a] - px[b]) +
                                                              (py[a] - py[b]) * (py[a] - py[b])))

@inline idist(ax, ay, bx, by) = unsafe_trunc(Int32, @fastmath sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by)))

@inline function swap!(p, a, b)
    tmp = p[a]; p[a] = p[b]; p[b] = tmp
end

@inline function twoopt(gi, cities::Int32, nthr::Int32, posx, posy, gbuf, gpx, gpy, shtmpl,
                        climbs, best)
    # one dynamic shared array (JACC.shared views all start at offset 0):
    # px_s, py_s (Float32 bits), bf_s (tilesize each), then buf_s (nthr)
    sh = shared_inline(shtmpl)
    o = Int32(1)
    t = (gi - 1) % Int32
    tid = t % nthr
    bid = t ÷ nthr
    buf = view(gbuf, bid * cities + o:(bid + o) * cities)
    px = view(gpx, bid * (cities + o) + o:(bid + o) * (cities + o))
    py = view(gpy, bid * (cities + o) + o:(bid + o) * (cities + o))
    bs = view(sh, Int32(3 * tilesize) + o:Int32(3 * tilesize) + nthr)

    @inbounds begin
        i = tid
        while i < cities
            px[i + o] = posx[i + o]; i += nthr
        end
        i = tid
        while i < cities
            py[i + o] = posy[i + o]; i += nthr
        end
        JACC.sync_workgroup()

        if tid == 0  # serial permutation
            seed = bid % UInt32
            for i in UInt32(1):(cities - o) % UInt32
                r, seed = LCG_random(seed)
                j = unsafe_trunc(Int32, r * Float32(cities - o)) + o
                swap!(px, i + o, j + o)
                swap!(py, i + o, j + o)
            end
            px[cities + o] = px[o]
            py[cities + o] = py[o]
        end
        JACC.sync_workgroup()

        minchange = Int32(0)
        while true
            i = tid
            while i < cities
                buf[i + o] = -dist(px, py, i + o, i + Int32(2)); i += nthr
            end
            JACC.sync_workgroup()

            minchange = Int32(0)
            mini = Int32(1)
            minj = Int32(0)
            ii = Int32(0)
            pxi0 = pyi0 = pxi1 = pyi1 = pxj1 = pyj1 = 0.0f0
            while ii < cities - Int32(2)
                i = ii + tid
                if i < cities - Int32(2)
                    minchange -= buf[i + o]
                    pxi0 = px[i + o]
                    pyi0 = py[i + o]
                    pxi1 = px[i + Int32(2)]
                    pyi1 = py[i + Int32(2)]
                    pxj1 = px[cities + o]
                    pyj1 = py[cities + o]
                end
                jj = cities - o
                while jj >= ii + Int32(2)
                    bound = jj - Int32(tilesize) + o
                    k = tid
                    while k < Int32(tilesize)
                        if k + bound >= ii + Int32(2)
                            sh[k + o] = reinterpret(Int32, px[k + bound + o])
                            sh[k + Int32(tilesize) + o] = reinterpret(Int32, py[k + bound + o])
                            sh[k + Int32(2 * tilesize) + o] = buf[k + bound + o]
                        end
                        k += nthr
                    end
                    JACC.sync_workgroup()
                    lower = bound
                    lower < i + Int32(2) && (lower = i + Int32(2))
                    j = jj
                    while j - Int32(3) >= lower
                        Base.Cartesian.@nexprs 4 u -> begin
                            jm_u = j - Int32(u - 1) - bound
                            qx_u = reinterpret(Float32, sh[jm_u + o])
                            qy_u = reinterpret(Float32, sh[jm_u + Int32(tilesize) + o])
                            b_u = sh[jm_u + Int32(2 * tilesize) + o]
                        end
                        Base.Cartesian.@nexprs 4 u -> begin
                            change = b_u + idist(pxi0, pyi0, qx_u, qy_u) + idist(pxi1, pyi1, pxj1, pyj1)
                            pxj1 = qx_u
                            pyj1 = qy_u
                            if minchange > change
                                minchange = change
                                mini = i
                                minj = j - Int32(u - 1)
                            end
                        end
                        j -= Int32(4)
                    end
                    while j >= lower
                        jm = j - bound
                        pxj0 = reinterpret(Float32, sh[jm + o])
                        pyj0 = reinterpret(Float32, sh[jm + Int32(tilesize) + o])
                        change = sh[jm + Int32(2 * tilesize) + o] +
                            unsafe_trunc(Int32, @fastmath sqrt((pxi0 - pxj0) * (pxi0 - pxj0) + (pyi0 - pyj0) * (pyi0 - pyj0))) +
                            unsafe_trunc(Int32, @fastmath sqrt((pxi1 - pxj1) * (pxi1 - pxj1) + (pyi1 - pyj1) * (pyi1 - pyj1)))
                        pxj1 = pxj0
                        pyj1 = pyj0
                        if minchange > change
                            minchange = change
                            mini = i
                            minj = j
                        end
                        j -= o
                    end
                    JACC.sync_workgroup()
                    jj -= Int32(tilesize)
                end
                if i < cities - Int32(2)
                    minchange += buf[i + o]
                end
                ii += nthr
            end
            JACC.sync_workgroup()

            change = minchange
            bs[tid + o] = minchange
            tid == 0 && JACC.@atomic :monotonic climbs[1] += Int32(1)  # stats only
            JACC.sync_workgroup()

            jr = nthr
            while true
                k = (jr + o) ÷ Int32(2)
                if tid + k < jr
                    tmp = bs[tid + k + o]
                    if change > tmp
                        change = tmp
                    end
                    bs[tid + o] = change
                end
                jr = k
                JACC.sync_workgroup()
                jr > o || break
            end

            if minchange == bs[1]
                bs[2] = tid  # non-deterministic winner
            end
            JACC.sync_workgroup()

            if tid == bs[2]
                bs[3] = mini + o
                bs[4] = minj
            end
            JACC.sync_workgroup()

            minchange = bs[1]
            mini = bs[3]
            sum = bs[4] + mini
            i = tid
            while i + i < sum
                if mini <= i
                    j = sum - i
                    swap!(px, i + o, j + o)
                    swap!(py, i + o, j + o)
                end
                i += nthr
            end
            JACC.sync_workgroup()
            minchange < 0 || break
        end

        term = Int32(0)
        i = tid
        while i < cities
            term += dist(px, py, i + o, i + Int32(2)); i += nthr
        end
        bs[tid + o] = term
        JACC.sync_workgroup()

        jr = nthr
        while true
            k = (jr + o) ÷ Int32(2)
            if tid + k < jr
                term += bs[tid + k + o]
            end
            JACC.sync_workgroup()
            if tid + k < jr
                bs[tid + o] = term
            end
            jr = k
            JACC.sync_workgroup()
            jr > o || break
        end

        if tid == 0
            JACC.@atomic :monotonic best[1] min term
        end
    end
    return nothing
end

function best_thread_count(cities)
    max = cities - 2
    max > 256 && (max = 256)
    best = 0
    bthr = 4
    for threads in 1:max
        smem = 4 * threads + 2 * 4 * tilesize + 4 * tilesize
        blocks = (16384 * 2) ÷ smem
        blocks > 16 && (blocks = 16)
        thr = (threads + 31) ÷ 32 * 32
        while blocks * thr > 2048
            blocks -= 1
        end
        perf = threads * blocks
        if perf > best
            best = perf
            bthr = threads
        end
    end
    return bthr
end

function main(args)
    println("2-opt TSP CUDA GPU code v2.3")
    println("Copyright (c) 2014-2020, Texas State University. All rights reserved.")
    if length(args) != 3
        println(stderr, "\narguments: <input_file> <restart_count> <repeat>")
        exit(-1)
    end
    isfile(args[1]) || (println(stderr, "could not open file $(args[1])"); exit(-1))
    restarts = parse(Int, args[2])
    restarts < 1 && (println(stderr, "restart_count is too small: $restarts"); exit(-1))
    repeat = parse(Int, args[3])

    lines = readlines(args[1])
    cities = parse(Int, strip(split(lines[4], ':')[2]))
    if cities < 100
        println(stderr, "the problem size must be at least 100 for this version of the code")
        exit(-1)
    end
    if strip(lines[6]) != "NODE_COORD_SECTION"
        println(stderr, "wrong file format")
        exit(-1)
    end
    posx = Float32[]
    posy = Float32[]
    ln = 7
    while ln <= length(lines)
        f = split(lines[ln])
        (isempty(f) || tryparse(Int, f[1]) === nothing) && break
        push!(posx, parse(Float32, f[2]))
        push!(posy, parse(Float32, f[3]))
        cnt = length(posx)
        cnt > cities && println(stderr, "input too long")
        cnt != parse(Int, f[1]) && println(stderr, "input line mismatch: expected $cnt instead of $(f[1])")
        ln += 1
    end
    cnt = length(posx)
    cnt != cities && println(stderr, "read $cnt instead of $cities cities")
    (ln > length(lines) || strip(lines[ln]) != "EOF") && println(stderr, "didn't see 'EOF' at end of file")

    @printf("configuration: %d cities, %d restarts, %s input\n", cities, restarts, args[1])

    posx_d = JACC.array(posx)
    posy_d = JACC.array(posy)
    climbs_d = JACC.array(Int32, 1)
    best_d = JACC.array(Int32, 1)
    gbuf = JACC.array(Int32, restarts * cities)
    gpx = JACC.array(Float32, restarts * (cities + 1))
    gpy = JACC.array(Float32, restarts * (cities + 1))

    threads = best_thread_count(cities)
    @printf("thread block size: %d\n", threads)
    shtmpl = JACC.zeros(Int32, 3 * tilesize + threads)

    ktime = 0.0
    for i in 0:repeat
        copyto!(climbs_d, Int32[0])
        copyto!(best_d, Int32[typemax(Int32)])
        t = elapsed_ns() do
            JACC.parallel_for(range = restarts * threads, f = twoopt,
                              args = (Int32(cities), Int32(threads), posx_d, posy_d, gbuf, gpx, gpy,
                                      shtmpl, climbs_d, best_d),
                              threads = threads, sync = false, shmem_size = 4 * (3 * tilesize + threads))
        end
        i > 0 && (ktime += t)
    end

    best = Array(best_d)[1]
    climbs = Array(climbs_d)[1]
    moves = Int64(climbs) * (cities - 2) * (cities - 1) ÷ 2

    @printf("Average kernel time: %.4f s\n", ktime * Float64(1.0f-9) / repeat)
    @printf("%.3f Gmoves/s\n", moves * repeat / ktime)
    @printf("Best found tour length is %d with %d climbers\n", best, climbs)

    # for the specific dataset d493.tsp
    if best < 38000 && best >= 35002
        println("PASS")
    else
        println("FAIL")
    end
end

main(ARGS)
