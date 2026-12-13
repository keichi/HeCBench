# metropolis: exchange Monte Carlo (parallel tempering) of the 3D random-field
# Ising model with an adaptive temperature distribution (trueke).
# Ported from metropolis-cuda. Usage:
#   julia --project=../jacc-common main.jl -l L R -t TR dT -a atrials ains apts ams -h h -z seed
#
# kernel_metropolis keeps CUDA's block structure (16x4x4 work items, each owning
# two sites, a shared tile with halo and a barrier between the white and black
# half-updates). The energy reduction sums each x-row serially and adds it
# atomically; the per-site terms are exact integers when h is, so the total
# does not depend on the order.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BX = Int32(16)
const BY = Int32(8)
const BZ = Int32(4)
const BLOCKSIZE1D = 256
const sLx = BX + Int32(2)
const sLy = BY + Int32(2)
const sLz = BZ + Int32(2)
const SVOLUME = Int(sLx * sLy * sLz)
const MCTHREADS = Int(BX * (BY ÷ Int32(2)) * BZ)
const EPSILON = 0.00000000001f0
const INV_UINT_MAX = 2.3283064f-10

@inline C(x, y, z, L) = z * L * L + y * L + x + Int32(1)                       # 1-based
@inline sC(x, y, z) = (z + Int32(1)) * sLy * sLx + (y + Int32(1)) * sLx + (x + Int32(1)) + Int32(1)

# ---- PCG32 (kernel_prng.h), host and device ----
@inline function pcg32(state::UInt64, inc::UInt64)
    old = state
    state = old * 0x5851f42d4c957f2d + inc   # 6364136223846793005ULL
    xorshifted = (((old >> 18) ⊻ old) >> 27) % UInt32
    rot = (old >> 59) % UInt32
    r = (xorshifted >> rot) | (xorshifted << ((-rot) & UInt32(31)))
    return r, state
end

@inline function pcg32_srandom(initstate::UInt64, initseq::UInt64)
    state = UInt64(0)
    inc = (initseq << 1) | UInt64(1)
    _, state = pcg32(state, inc)
    state += initstate
    _, state = pcg32(state, inc)
    return state, inc
end

@inline function rand01(state::UInt64, inc::UInt64)
    r, state = pcg32(state, inc)
    return Float32(r) * INV_UINT_MAX, state
end

@inline function mmhash64_u64(key::UInt64, seed::UInt32)
    m = 0xc6a4a7935bd1e995
    r = 47
    h = UInt64(seed) ⊻ (UInt64(8) * m)
    k = key
    k *= m
    k ⊻= k >> r
    k *= m
    h ⊻= k
    h *= m
    h ⊻= h >> r
    h *= m
    h ⊻= h >> r
    return h
end

# Host-side generator (hpcgs, hpcgi)
mutable struct PCG
    state::UInt64
    inc::UInt64
end
function next!(g::PCG)
    r, g.state = pcg32(g.state, g.inc)
    return r
end
function rand01!(g::PCG)
    r, g.state = rand01(g.state, g.inc)
    return r
end

# ---- kernels ----

function gpupcg_setup_kernel(i, state, inc, off::Int32, seed::UInt64, seq::UInt64)
    x = i - 1
    tseed = UInt64(x) + seed
    hseed = mmhash64_u64(tseed, UInt32(17))
    hseq = mmhash64_u64(seq, UInt32(47))
    s, c = pcg32_srandom(hseed, hseq)
    @inbounds state[off+i] = s
    @inbounds inc[off+i] = c
    return nothing
end

function reset_random_kernel(i, s, N::Int32, state, inc)
    x = (i - 1) % Int32
    @inbounds lstate = state[x+1]
    @inbounds linc = inc[x+1]
    q = N ÷ Int32(4)
    for off in (Int32(0), q, N ÷ Int32(2), Int32(3) * N ÷ Int32(4))
        r, lstate = rand01(lstate, linc)
        v = Float32(unsafe_trunc(Int32, r + 0.5f0))
        @inbounds s[x+off+1] = unsafe_trunc(Int32, 1.0f0 - 2.0f0 * v)
    end
    @inbounds state[x+1] = lstate
    @inbounds inc[x+1] = linc
    return nothing
end

function reset_kernel(i, a, off::Int32, val)
    @inbounds a[off+i] = val
    return nothing
end

@inline signbit_i(x::Float32) = (reinterpret(UInt32, x) >> 31) % Int32

@inline function site_update(ss, sx, yy, sz, hh::Int32, h::Float32, B::Float32, lstate, linc)
    @inbounds begin
        nsum = ss[sC(sx - Int32(1), yy, sz)] + ss[sC(sx + Int32(1), yy, sz)] +
               ss[sC(sx, yy - Int32(1), sz)] + ss[sC(sx, yy + Int32(1), sz)] +
               ss[sC(sx, yy, sz - Int32(1))] + ss[sC(sx, yy, sz + Int32(1))]
        dh = Float32(ss[sC(sx, yy, sz)]) * (Float32(nsum) + h * Float32(hh))
    end
    r, lstate = rand01(lstate, linc)
    c = signbit_i(dh - EPSILON) | signbit_i(r - exp(dh * B))
    @inbounds ss[sC(sx, yy, sz)] *= (Int32(1) - Int32(2) * c)
    return lstate
end

function metropolis_kernel(i, L::Int32, s, soff::Int32, H, h::Float32, B::Float32,
                           state, inc, poff::Int32, alt::Int32, gx::Int32, gy::Int32, gz::Int32)
    ss = shared_inline(SharedZeros{Int32,SVOLUME}())
    b, t = divrem((i - 1) % Int32, Int32(MCTHREADS))
    bxi = b % gx
    byi = b ÷ gx % gy
    bzi = b ÷ gx ÷ gy
    tx = t % BX
    ty = t ÷ BX % (BY ÷ Int32(2))
    tz = t ÷ (BX * (BY ÷ Int32(2)))

    offx = bxi * BX
    offy = (Int32(2) * byi + ((bxi + bzi + alt) & Int32(1))) * BY
    offz = bzi * BZ
    sx = tx
    sy1 = Int32(2) * ty
    sy2 = Int32(2) * ty + Int32(1)
    sz = tz
    x = offx + sx
    y1 = offy + sy1
    y2 = offy + sy2
    z = offz + sz
    tid = z * L * L ÷ Int32(4) + (byi * BY ÷ Int32(2) + ty) * L + x
    o = Int32(1)
    S(xx, yy, zz) = @inbounds s[soff+C(xx, yy, zz, L)]
    @inbounds begin
        ss[sC(sx, sy1, sz)] = S(x, y1, z)
        ss[sC(sx, sy2, sz)] = S(x, y2, z)
        h1 = H[C(x, y1, z, L)]
        h2 = H[C(x, y2, z, L)]
        if ty == 0
            ss[sC(sx, -o, sz)] = offy == 0 ? S(x, L - o, z) : S(x, offy - o, z)
        end
        if ty == BY ÷ Int32(2) - o
            ss[sC(sx, BY, sz)] = offy == L - BY ? S(x, Int32(0), z) : S(x, offy + BY, z)
        end
        if tx == 0
            xs = bxi == 0 ? L - o : offx - o
            ss[sC(-o, sy1, sz)] = S(xs, y1, z)
            ss[sC(-o, sy2, sz)] = S(xs, y2, z)
        end
        if tx == BX - o
            xs = bxi == gx - o ? Int32(0) : offx + BX
            ss[sC(BX, sy1, sz)] = S(xs, y1, z)
            ss[sC(BX, sy2, sz)] = S(xs, y2, z)
        end
        if tz == 0
            zs = bzi == 0 ? L - o : offz - o
            ss[sC(sx, sy1, -o)] = S(x, y1, zs)
            ss[sC(sx, sy2, -o)] = S(x, y2, zs)
        end
        if tz == BZ - o
            zs = bzi == gz - o ? Int32(0) : offz + BZ
            ss[sC(sx, sy1, BZ)] = S(x, y1, zs)
            ss[sC(sx, sy2, BZ)] = S(x, y2, zs)
        end
        lstate = state[poff+tid+1]
        linc = inc[poff+tid+1]
    end
    wy = ((sx + sz) & o) + Int32(2) * ty
    by = ((sx + sz + o) & o) + Int32(2) * ty
    JACC.sync_workgroup()
    # BLOCK_STEPS = 1
    lstate = site_update(ss, sx, wy, sz, h1, h, B, lstate, linc)   # white
    JACC.sync_workgroup()
    lstate = site_update(ss, sx, by, sz, h2, h, B, lstate, linc)   # black
    JACC.sync_workgroup()
    @inbounds begin
        s[soff+C(x, y1, z, L)] = ss[sC(sx, sy1, sz)]
        s[soff+C(x, y2, z, L)] = ss[sC(sx, sy2, sz)]
        state[poff+tid+1] = lstate
        inc[poff+tid+1] = linc
    end
    return nothing
end

# one work item per x-row of the replica; the row sum is added atomically
function redenergy_kernel(i, s, soff::Int32, L::Int32, out, k::Int32, H, h::Float32)
    yz = (i - 1) % Int32
    y = yz % L
    z = yz ÷ L
    acc = 0.0f0
    yn = y + Int32(1) >= L ? Int32(0) : y + Int32(1)
    zn = z + Int32(1) >= L ? Int32(0) : z + Int32(1)
    for x in Int32(0):L-Int32(1)
        id = C(x, y, z, L)
        xn = x + Int32(1) >= L ? Int32(0) : x + Int32(1)
        @inbounds nsum = s[soff+C(xn, y, z, L)] + s[soff+C(x, yn, z, L)] + s[soff+C(x, y, zn, L)]
        @inbounds acc += -(Float32(s[soff+id]) * (Float32(nsum) + h * Float32(H[id])))
    end
    @inbounds JACC.@atomic :monotonic out[k] += acc
    return nothing
end

# ams sweeps of white then black launches over the ar active replicas
function run_mc(ams, ar, mcrange, L32, mdlat, N32, dH, h, Bs, pcga, pcgb, Nq32, gx, gy, gz)
    for _ in 1:ams
        for alt in (Int32(0), Int32(1))
            for k in Int32(0):Int32(ar - 1)
                JACC.parallel_for(range = mcrange, f = metropolis_kernel, threads = MCTHREADS,
                                  shmem_size = 4 * SVOLUME, sync = false,
                                  args = (L32, mdlat, N32 * k, dH, h, Bs[k+1], pcga, pcgb,
                                          Nq32 * k, alt, gx, gy, gz))
            end
            JACC.synchronize()
        end
    end
end

mc_closure(a) = () -> run_mc(a...)

# ---- host utilities (utils.cu, heap.cu) ----

struct FIndex
    f::Int
    i::Int
end

function fgoleft(fr::FIndex, ar)
    f, i = fr.f, fr.i - 1
    if i < 0
        f -= 1
        i = ar - 1
    end
    return f < 0 ? FIndex(-1, -1) : FIndex(f, i)
end
fgetleft(fr::FIndex, ar) = fgoleft(fr, ar)

# min heap of heap.cu, including its PARENT(x) = x / 2
function heap_insert!(hp::Vector{Tuple{Float32,FIndex}}, data::Float32, fr::FIndex)
    push!(hp, (data, fr))
    i = length(hp) - 1
    while i != 0 && data < hp[i÷2+1][1]
        hp[i+1] = hp[i÷2+1]
        i = i ÷ 2
    end
    hp[i+1] = (data, fr)
end

function heapify!(hp, i)
    n = length(hp)
    l, r = 2i + 1, 2i + 2
    smallest = (l < n && hp[l+1][1] < hp[i+1][1]) ? l : i
    if r < n && hp[r+1][1] < hp[smallest+1][1]
        smallest = r
    end
    if smallest != i
        hp[i+1], hp[smallest+1] = hp[smallest+1], hp[i+1]
        heapify!(hp, smallest)
    end
end

function pop_root!(hp)
    node = hp[1]
    hp[1] = hp[end]
    pop!(hp)
    heapify!(hp, 0)
    return node
end

# insert_temps + newtemp; returns (R, ar)
function insert_temps!(aavex, aT, R, ar, ains)
    hp = Tuple{Float32,FIndex}[]
    for j in ar-1:-1:1
        heap_insert!(hp, Float32(aavex[j+1]), FIndex(0, j))
    end
    i = 0
    while i < ains && length(hp) > 0
        nod = pop_root!(hp)
        l = nod[2]
        left = fgetleft(l, ar)
        aT[ar+1] = (aT[l.i+1] + aT[left.i+1]) / 2.0f0
        ar += 1
        R += 1
        i += 1
    end
    return R, ar
end

function rebuild_temps!(aT, R, ar)
    flat = sort(aT[1:R])
    aT[1:ar] .= flat[1:ar]
end

# std::cout << float: %g with 6 significant digits
fmtg(x) = @sprintf("%g", x)

function printarrayfrag(a, m, name)
    print(name, "\t = [")
    for j in 1:m
        print(fmtg(a[j]), ", ")
    end
    print("]\n")
end

function printindexarrayfrag(a, ind, m, name)
    print(name, "\t = [")
    for j in 1:m
        print(fmtg(a[ind[j].i+1]), ", ")
    end
    print("    ")
    print("]\n")
end

function main(args)
    L = 32
    R = 1
    atrials = 1
    ains = 1
    apts = 1
    ams = 1
    seed = UInt64(2)
    TR = 0.1f0
    dT = 0.1f0
    h = 0.1f0
    atoi(s) = something(tryparse(Int, s), 0)
    atof(s) = Float32(something(tryparse(Float64, s), 0.0))
    for i in 1:length(args)
        a = args[i]
        if a == "-l"
            L = atoi(args[i+1])
            if L % 32 != 0
                print(stderr, "lattice dimensional size must be multiples of 32")
                exit(1)
            end
            R = atoi(args[i+2])
        elseif a == "-t"
            TR = atof(args[i+1])
            dT = atof(args[i+2])
        elseif a == "-h"
            h = atof(args[i+1])
        elseif a == "-a"
            atrials = atoi(args[i+1])
            ains = atoi(args[i+2])
            apts = atoi(args[i+3])
            ams = atoi(args[i+4])
        elseif a == "-z"
            seed = atoi(args[i+1]) % UInt64
        end
    end

    N = L * L * L
    Ra = R + atrials * ains
    ar = R
    rpool = Ra

    hpcg = PCG(pcg32_srandom(seed, UInt64(1))...)
    seed = UInt64(next!(hpcg))

    L32, N32 = Int32(L), Int32(N)
    Nq = N ÷ 4
    gx, gy, gz = L32 ÷ BX, L32 ÷ (Int32(2) * BY), L32 ÷ BZ
    mcrange = Int(gx) * Int(gy) * Int(gz) * MCTHREADS

    aex = zeros(Float32, rpool)
    aavex = zeros(Float32, rpool)
    aexE = zeros(Float32, rpool)
    arts = Vector{FIndex}(undef, rpool)
    atrs = Vector{FIndex}(undef, rpool)
    aT = zeros(Float32, rpool)

    dH = JACC.array(Int32, N)
    dE = JACC.zeros(Float32, rpool)
    mdlat = JACC.array(Int32, N * rpool)
    pcga = JACC.array(UInt64, Nq * rpool)
    pcgb = JACC.array(UInt64, Nq * rpool)

    setup!(k, s) = JACC.parallel_for(range = Nq, f = gpupcg_setup_kernel, shmem_size = 0, sync = false,
                                     args = (pcga, pcgb, Int32(Nq * k), s, UInt64(k)))
    for k in 0:rpool-1
        setup!(k, seed + UInt64(Nq * k))
    end

    for j in 0:ar-1
        arts[j+1] = atrs[j+1] = FIndex(0, j)
        aT[j+1] = TR - Float32(R - 1 - j) * dT
        aex[j+1] = 0
    end

    @printf("\tparameters:{\n")
    @printf("\t\tL:                            %i\n", L)
    @printf("\t\tvolume:                       %i\n", N)
    @printf("\t\t[TR,dT]:                      [%f, %f]\n", TR, dT)
    @printf("\t\t[atrials, ains, apts, ams]:   [%i, %i, %i, %i]\n", atrials, ains, apts, ams)
    @printf("\t\tmag_field h:                  %f\n", h)
    @printf("\t\treplicas:                     %i\n", R)
    @printf("\t\tseed:                         %u\n", seed)

    # JIT warm-up of the timed kernel on scratch copies of a replica and its PRNG states
    let s2 = JACC.array(Int32, N), a2 = JACC.array(UInt64, Nq), b2 = JACC.array(UInt64, Nq)
        JACC.parallel_for(range = N, f = reset_kernel, args = (s2, Int32(0), Int32(1)), shmem_size = 0)
        copyto!(a2, Array(pcga)[1:Nq])
        copyto!(b2, Array(pcgb)[1:Nq])
        JACC.parallel_for(range = N, f = reset_kernel, args = (dH, Int32(0), Int32(1)), shmem_size = 0)
        JACC.parallel_for(range = mcrange, f = metropolis_kernel, threads = MCTHREADS,
                          shmem_size = 4 * SVOLUME,
                          args = (L32, s2, Int32(0), dH, h, 1.0f0, a2, b2, Int32(0), Int32(0), gx, gy, gz))
        JACC.synchronize()
    end
    Bs = zeros(Float32, rpool)
    # compile elapsed_ns for the timed closure type (0 sweeps)
    elapsed_ns(mc_closure((0, ar, mcrange, L32, mdlat, N32, dH, h, Bs, pcga, pcgb, Int32(Nq), gx, gy, gz)))

    fw = open("trials.dat", "w")
    @printf(fw, "trial  av  min max\n")

    total_ktime = 0
    start = time_ns()
    for trial in 0:atrials-1
        @printf("[trial %i of %i]\n", trial + 1, atrials)
        flush(stdout)

        JACC.parallel_for(range = Nq, f = reset_random_kernel, args = (dH, N32, pcga, pcgb),
                          shmem_size = 0, sync = false)
        fill!(aex, 0.0f0)
        fill!(aavex, 0.0f0)
        seed = UInt64(next!(hpcg))

        for k in 0:ar-1
            JACC.parallel_for(range = N, f = reset_kernel, args = (mdlat, Int32(N * k), Int32(1)),
                              shmem_size = 0, sync = false)
            setup!(k, seed + (UInt64(Nq * k % Int32)))
        end

        for p in 0:apts-1
            for k in 1:ar
                Bs[k] = -2.0f0 / aT[atrs[k].i+1]
            end
            mc = mc_closure((ams, ar, mcrange, L32, mdlat, N32, dH, h, Bs, pcga, pcgb, Int32(Nq), gx, gy, gz))
            total_ktime += Int(elapsed_ns(mc))

            JACC.parallel_for(range = ar, f = reset_kernel, args = (dE, Int32(0), 0.0f0), shmem_size = 0,
                              sync = false)
            for k in 0:ar-1
                JACC.parallel_for(range = L * L, f = redenergy_kernel, shmem_size = 0, sync = false,
                                  args = (mdlat, Int32(N * k), L32, dE, Int32(k + 1), dH, h))
            end
            copyto!(aexE, 1, dE, 1, ar)

            # exchange phase
            fnow = FIndex(0, ar - 1)
            for k in R-1:-1:1
                if k % 2 == p % 2
                    fnow = fgoleft(fnow, ar)
                    continue
                end
                fleft = fgetleft(fnow, ar)
                delta = Float64((1.0f0 / aT[fnow.i+1] - 1.0f0 / aT[fleft.i+1]) *
                                (aexE[arts[fleft.i+1].i+1] - aexE[arts[fnow.i+1].i+1]))
                randme = Float64(rand01!(hpcg))
                if delta < 0.0 || randme < exp(-delta)
                    t1 = arts[fnow.i+1]
                    t2 = arts[fleft.i+1]
                    taux = atrs[t1.i+1]
                    raux = arts[fnow.i+1]
                    arts[fnow.i+1] = arts[fleft.i+1]
                    arts[fleft.i+1] = raux
                    atrs[t1.i+1] = atrs[t2.i+1]
                    atrs[t2.i+1] = taux
                    aex[fnow.i+1] += 1.0f0
                end
                fnow = fgoleft(fnow, ar)
            end
            @printf("\rpt........%i%%", 100 * (p + 1) ÷ apts)
            flush(stdout)
        end

        avex = 0.0
        for k in 1:ar-1
            aavex[k+1] = Float32(2.0 * aex[k+1] / Float64(apts))
            avex += aavex[k+1]
        end
        avex /= Float64(R - 1)
        minex = 1.0
        for k in 1:ar-1
            if aavex[k+1] < minex
                minex = Float64(aavex[k+1])
            end
        end
        maxex = 0.0
        for k in 1:ar-1
            if aavex[k+1] > maxex
                maxex = Float64(aavex[k+1])
            end
        end
        @printf(fw, "%d %f  %f  %f\n", trial, avex, minex, maxex)
        flush(fw)
        @printf(" [<avg> = %.3f <min> = %.3f <max> = %.3f]\n\n", avex, minex, maxex)
        printarrayfrag(aex, ar, "aex")
        printarrayfrag(aavex, ar, "aavex")
        printindexarrayfrag(aexE, arts, ar, "aexE")

        R, ar = insert_temps!(aavex, aT, R, ar, ains)
        rebuild_temps!(aT, R, ar)
        for j in 0:ar-1
            arts[j+1] = atrs[j+1] = FIndex(0, j)
        end
    end
    t = time_ns() - start
    @printf("Total kernel time (metropolis simulation) %.2f secs\n", total_ktime * 1e-9)
    @printf("Total trial time %.2f secs\n", Int(t) * 1e-9)
    close(fw)
end

main(ARGS)
