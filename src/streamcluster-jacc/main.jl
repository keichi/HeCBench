# streamcluster: PARSEC online k-median clustering; the gain computation
# (compute_cost) runs on the device, the rest on the host.
# Ported from streamcluster-cuda (= streamcluster-omp's host code).
# Usage: julia --project=../jacc-common main.jl k1 k2 d n chunksize clustersize infile outfile nproc
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const SEED = 1
const SP = 1
const ITER = 3
const INT_MAX_F = Float32(2147483647)

lrand48() = ccall((:lrand48, "libc.so.6"), Clong, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)
logf(x::Float32) = ccall((:logf, "libm.so.6"), Float32, (Float32,), x)

# A point's coordinates live in a shared block (coord = offset into it); the
# shuffles swap whole points, coordinate offsets included, as the C structs.
mutable struct Points
    num::Int
    dim::Int
    weight::Vector{Float32}
    coord::Vector{Int}
    assign::Vector{Int}
    cost::Vector{Float32}
    store::Vector{Float32}
end

# Same layout as the CUDA Point_Struct (24 bytes)
struct PointS
    weight::Float32
    assign::Clong
    cost::Float32
end

mutable struct State
    nproc::Int
    switch_membership::Vector{UInt8}
    is_center::Vector{Bool}
    center_table::Vector{Int32}
    k::Int                 # pkmedian's static k
    i::Int                 # pspeedy's static i
    c::Int                 # pgain's call counter
    gpu::Any               # device buffers, made on the first pgain call
end

struct GPUBuf{F, I, C, P}
    work_mem_h::Vector{Float32}
    coord_h::Vector{Float32}
    gl_lower::Vector{Float32}
    p_h::Vector{PointS}
    work_mem_d::F
    center_table_d::I
    switch_membership_d::C
    coord_d::F
    p_d::P
end

function swap_points!(p::Points, i, j)
    for a in (p.weight, p.coord, p.assign, p.cost)
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
    end
end

function shuffle!(points::Points)
    for i in 0:(points.num - 2)
        j = (lrand48() % (points.num - i)) + i
        swap_points!(points, i, j)
    end
end

function intshuffle!(a, length)
    for i in 0:(length - 1)
        j = (lrand48() % (length - i)) + i
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
    end
end

# squared Euclidean distance of points i and j (0-based)
function dist(points::Points, i, j)
    s = points.store
    a = points.coord[i + 1]
    b = points.coord[j + 1]
    result = 0.0f0
    @inbounds for d in 1:points.dim
        result += (s[a + d] - s[b + d]) * (s[a + d] - s[b + d])
    end
    return result
end

function pspeedy(st::State, points::Points, z::Float32, pid)
    bsize = points.num ÷ st.nproc
    k1 = bsize * pid
    k2 = k1 + bsize
    pid == st.nproc - 1 && (k2 = points.num)

    for k in k1:(k2 - 1)
        distance = dist(points, k, 0)
        points.cost[k + 1] = distance * points.weight[k + 1]
        points.assign[k + 1] = 0
    end
    st.k = 1
    costs = zeros(Float32, st.nproc)   # malloc in the original; only costs[pid] is set

    # pid == 0 (no threads): the master opens the centers
    st.i = 1
    while st.i < points.num
        i = st.i
        to_open = (Float32(lrand48()) / INT_MAX_F) < (points.cost[i + 1] / z)
        if to_open
            st.k += 1
            for k in k1:(k2 - 1)
                distance = dist(points, i, k)
                if distance * points.weight[k + 1] < points.cost[k + 1]
                    points.cost[k + 1] = distance * points.weight[k + 1]
                    points.assign[k + 1] = i
                end
            end
        end
        st.i += 1
    end
    mytotal = 0.0f0
    for k in k1:(k2 - 1)
        mytotal += points.cost[k + 1]
    end
    costs[pid + 1] = mytotal
    totalcost = z * Float32(st.k)
    for i in 1:st.nproc
        totalcost += costs[i]
    end
    return totalcost
end

@inline function compute_cost(t, p_d, coord_d, work_mem_d, center_table_d, switch_membership_d,
                              num::Int32, dim::Int32, x::Int32, K::Int32)
    tid = (t - 1) % Int32
    x_cost = 0.0f0
    @inbounds for i in Int32(0):(dim - Int32(1))
        d = coord_d[i * num + tid + 1] - coord_d[i * num + x + 1]   # coord_s_acc: a cache of point x
        x_cost += d * d
    end
    @inbounds pt = p_d[tid + 1]
    x_cost = x_cost * pt.weight
    current_cost = pt.cost
    base = tid * (K + Int32(1))
    @inbounds if x_cost < current_cost
        switch_membership_d[tid + 1] = UInt8('1')
        work_mem_d[base + K + 1] = x_cost - current_cost
    else
        addr_2 = base + center_table_d[pt.assign + 1]
        work_mem_d[addr_2 + 1] += current_cost - x_cost
    end
    return nothing
end

function pgain(st::State, x, points::Points, z::Float32, kmax)
    K = st.k
    num = points.num
    dim = points.dim
    kmax += 1
    count = 0
    for i in 0:(num - 1)
        if st.is_center[i + 1]
            st.center_table[i + 1] = count
            count += 1
        end
    end
    if st.c == 0
        coord_h = Vector{Float32}(undef, num * dim)
        for i in 0:(dim - 1), j in 0:(num - 1)
            coord_h[num * i + j + 1] = points.store[points.coord[j + 1] + i + 1]
        end
        coord_d = JACC.array(Float32, dim * num)
        copyto!(coord_d, coord_h)
        # sizes as the original: once K >= kmax its copies overrun them (UB there,
        # a BoundsError here); not reached with the benchmark's arguments
        st.gpu = GPUBuf(zeros(Float32, kmax * num), coord_h, zeros(Float32, kmax), Vector{PointS}(undef, num),
                        JACC.array(Float32, (kmax + 1) * num), JACC.array(Int32, num), JACC.array(UInt8, num),
                        coord_d, JACC.array(PointS, num))
    end
    return pgain_buf(st, st.gpu, x, points, z, K, num, dim)
end

function pgain_buf(st::State, g::GPUBuf, x, points::Points, z::Float32, K, num, dim)
    is_center = st.is_center
    center_table = st.center_table
    for i in 1:num
        g.p_h[i] = PointS(points.weight[i], points.assign[i], points.cost[i])
    end
    copyto!(g.center_table_d, 1, center_table, 1, num)
    copyto!(g.p_d, 1, g.p_h, 1, num)
    fill!(view(g.switch_membership_d, 1:num), 0x00)
    fill!(view(g.work_mem_d, 1:(num * (K + 1))), 0.0f0)
    JACC.parallel_for(range = num, f = compute_cost,
                      args = (g.p_d, g.coord_d, g.work_mem_d, g.center_table_d, g.switch_membership_d,
                              Int32(num), Int32(dim), Int32(x), Int32(K)),
                      sync = false, shmem_size = 0)
    switch_membership = st.switch_membership
    copyto!(switch_membership, 1, g.switch_membership_d, 1, num)
    work_mem_h = g.work_mem_h
    copyto!(work_mem_h, 1, g.work_mem_d, 1, num * (K + 1))

    numclose = 0
    gl_cost = z
    gl_lower = g.gl_lower
    K1 = K + 1
    @inbounds for i in 0:(num - 1)
        if is_center[i + 1]
            low = z
            ct = center_table[i + 1]
            for j in 0:(num - 1)
                low += work_mem_h[j * K1 + ct + 1]
            end
            gl_lower[ct + 1] = low
            if low > 0
                numclose += 1
                work_mem_h[i * K1 + K + 1] -= low
            end
        end
        gl_cost += work_mem_h[i * K1 + K + 1]
    end

    if gl_cost < 0
        for i in 0:(num - 1)
            close_center = gl_lower[center_table[points.assign[i + 1] + 1] + 1] > 0
            if switch_membership[i + 1] == UInt8('1') || close_center
                points.cost[i + 1] = points.weight[i + 1] * dist(points, i, x)
                points.assign[i + 1] = x
            end
        end
        for i in 0:(num - 1)
            if is_center[i + 1] && gl_lower[center_table[i + 1] + 1] > 0
                is_center[i + 1] = false
            end
        end
        is_center[x + 1] = true
        st.k = st.k + 1 - numclose
    else
        gl_cost = 0.0f0
    end
    st.c += 1
    return -gl_cost
end

function pFL(st::State, points::Points, feasible, numfeasible, z::Float32, kmax, cost::Float32, iter, e::Float32, pid)
    change = cost
    while Float64(change / cost) > 1.0 * e
        change = 0.0f0
        pid == 0 && intshuffle!(feasible, numfeasible)
        for i in 0:(iter - 1)
            x = i % numfeasible
            change += pgain(st, feasible[x + 1], points, z, kmax)
        end
        cost -= change
    end
    return cost
end

function selectfeasible_fast(points::Points, kmin)
    numfeasible = points.num
    lim = Float32(ITER * kmin) * logf(Float32(kmin))
    if Float32(numfeasible) > lim
        numfeasible = unsafe_trunc(Int32, lim)
    end
    feasible = zeros(Int32, numfeasible)
    if numfeasible == points.num
        for i in 0:(numfeasible - 1)
            feasible[i + 1] = i
        end
        return feasible, numfeasible
    end
    accumweight = Vector{Float32}(undef, points.num)
    accumweight[1] = points.weight[1]
    for i in 1:(points.num - 1)
        accumweight[i + 1] = accumweight[i] + points.weight[i + 1]
    end
    totalweight = accumweight[points.num]
    for i in 0:(numfeasible - 1)
        w = (Float32(lrand48()) / INT_MAX_F) * totalweight
        l = 0
        r = points.num - 1
        if accumweight[1] > w
            feasible[i + 1] = 0
            continue
        end
        while l + 1 < r
            k = (l + r) ÷ 2
            if accumweight[k + 1] > w
                r = k
            else
                l = k
            end
        end
        feasible[i + 1] = r
    end
    return feasible, numfeasible
end

function pkmedian(st::State, points::Points, kmin, kmax, pid)
    hizs = zeros(Float32, st.nproc)
    hiz = loz = 0.0f0
    bsize = points.num ÷ st.nproc
    k1 = bsize * pid
    k2 = k1 + bsize
    pid == st.nproc - 1 && (k2 = points.num)

    myhiz = 0.0f0
    for kk in k1:(k2 - 1)
        myhiz += dist(points, kk, 0) * points.weight[kk + 1]
    end
    hizs[pid + 1] = myhiz
    for i in 1:st.nproc
        hiz += hizs[i]
    end
    loz = 0.0f0
    z = Float32((hiz + loz) / 2.0)
    if points.num <= kmax
        for kk in k1:(k2 - 1)
            points.assign[kk + 1] = kk
            points.cost[kk + 1] = 0.0f0
        end
        return 0.0f0, st.k     # kfinal: the static k of the previous call
    end

    pid == 0 && shuffle!(points)
    cost = pspeedy(st, points, z, pid)
    i = 0
    while st.k < kmin && i < SP
        cost = pspeedy(st, points, z, pid)
        i += 1
    end
    while st.k < kmin
        if i >= SP
            hiz = z
            z = Float32((hiz + loz) / 2.0)
            i = 0
        end
        pid == 0 && shuffle!(points)
        cost = pspeedy(st, points, z, pid)
        i += 1
    end

    feasible, numfeasible = selectfeasible_fast(points, kmin)
    for i in 0:(points.num - 1)
        st.is_center[points.assign[i + 1] + 1] = true
    end

    iter = unsafe_trunc(Int, Float32(ITER * kmax) * logf(Float32(kmax)))
    while true
        cost = pFL(st, points, feasible, numfeasible, z, kmax, cost, iter, 0.1f0, pid)
        k = st.k
        if ((k <= 1.1 * kmax) && (k >= 0.9 * kmin)) || ((k <= kmax + 2) && (k >= kmin - 2))
            cost = pFL(st, points, feasible, numfeasible, z, kmax, cost, iter, 0.001f0, pid)
        end
        k = st.k
        if k > kmax
            loz = z
            z = Float32((hiz + loz) / 2.0)
            cost += (z - loz) * Float32(k)
        end
        if k < kmin
            hiz = z
            z = Float32((hiz + loz) / 2.0)
            cost += (z - hiz) * Float32(k)
        end
        if ((k <= kmax) && (k >= kmin)) || (loz >= 0.999 * hiz)
            break
        end
    end
    return cost, st.k
end

function contcenters(points::Points)
    s = points.store
    for i in 0:(points.num - 1)
        a = points.assign[i + 1]
        if a != i
            relweight = points.weight[a + 1] + points.weight[i + 1]
            relweight = points.weight[i + 1] / relweight
            ca = points.coord[a + 1]
            ci = points.coord[i + 1]
            for ii in 1:points.dim
                s[ca + ii] = Float32(Float64(s[ca + ii]) * (1.0 - relweight))
                s[ca + ii] += s[ci + ii] * relweight
            end
            points.weight[a + 1] += points.weight[i + 1]
        end
    end
end

function copycenters(points::Points, centers::Points, centerIDs, offset)
    is_a_median = zeros(Bool, points.num)
    for i in 0:(points.num - 1)
        is_a_median[points.assign[i + 1] + 1] = true
    end
    k = centers.num
    for i in 0:(points.num - 1)
        if is_a_median[i + 1]
            copyto!(centers.store, centers.coord[k + 1] + 1, points.store, points.coord[i + 1] + 1, points.dim)
            centers.weight[k + 1] = points.weight[i + 1]
            centerIDs[k + 1] = i + offset
            k += 1
        end
    end
    centers.num = k
end

function local_search(st::State, points::Points, kmin, kmax)
    kfinal = 0
    for _ in 1:st.nproc   # without ENABLE_THREADS every call runs as pid 0
        _, kfinal = pkmedian(st, points, kmin, kmax, 0)
    end
    return kfinal
end

function outcenterIDs(centers::Points, centerIDs, outfile)
    io = IOBuffer()
    is_a_median = zeros(Int32, centers.num)
    for i in 0:(centers.num - 1)
        is_a_median[centers.assign[i + 1] + 1] = 1
    end
    for i in 0:(centers.num - 1)
        if is_a_median[i + 1] != 0
            @printf(io, "%ld\n", centerIDs[i + 1])
            @printf(io, "%lf\n", centers.weight[i + 1])
            for k in 1:centers.dim
                @printf(io, "%lf ", centers.store[centers.coord[i + 1] + k])
            end
            @printf(io, "\n\n")
        end
    end
    write(outfile, take!(io))
end

# SimStream (n > 0) or FileStream
mutable struct Stream
    n::Int
    io::Union{Nothing, IOStream}
    eof::Bool
end

function stream_read!(s::Stream, dest, dim, num)
    if s.io === nothing
        count = 0
        i = 0
        while i < num && s.n > 0
            for k in 0:(dim - 1)
                dest[i * dim + k + 1] = Float32(lrand48()) / INT_MAX_F
            end
            s.n -= 1
            count += 1
            i += 1
        end
        return count
    end
    want = num * dim * 4
    got = readbytes!(s.io, reinterpret(UInt8, dest), want)
    s.eof = got < want
    return got ÷ (dim * 4)
end
stream_feof(s::Stream) = s.io === nothing ? s.n <= 0 : s.eof

function stream_cluster(st::State, stream::Stream, kmin, kmax, dim, chunksize, centersize, outfile)
    block = zeros(Float32, chunksize * dim)
    centerBlock = zeros(Float32, centersize * dim)
    centerIDs = zeros(Int, centersize * dim)

    points = Points(chunksize, dim, zeros(Float32, chunksize), [i * dim for i in 0:(chunksize - 1)],
                    zeros(Int, chunksize), zeros(Float32, chunksize), block)
    centers = Points(0, dim, ones(Float32, centersize), [i * dim for i in 0:(centersize - 1)],
                     zeros(Int, centersize), zeros(Float32, centersize), centerBlock)

    IDoffset = 0
    while true
        numRead = stream_read!(stream, block, dim, chunksize)
        @printf(stderr, "read %zu points\n", numRead)
        if numRead < chunksize && !stream_feof(stream)
            @printf(stderr, "error reading data!\n")
            exit(1)
        end
        points.num = numRead
        for i in 1:points.num
            points.weight[i] = 1.0f0
        end
        st.switch_membership = zeros(UInt8, points.num)
        st.is_center = zeros(Bool, points.num)
        st.center_table = zeros(Int32, points.num)

        kfinal = local_search(st, points, kmin, kmax)
        @printf(stderr, "finish local search\n")
        contcenters(points)
        if kfinal + centers.num > centersize
            @printf(stderr, "oops! no more space for centers\n")
            exit(1)
        end
        copycenters(points, centers, centerIDs, IDoffset)
        IDoffset += numRead
        stream_feof(stream) && break
    end

    st.switch_membership = zeros(UInt8, centers.num)
    st.is_center = zeros(Bool, centers.num)
    st.center_table = zeros(Int32, centers.num)
    local_search(st, centers, kmin, kmax)
    contcenters(centers)
    outcenterIDs(centers, centerIDs, outfile)
end

function main(args)
    @printf("PARSEC Benchmark Suite\n")
    flush(stdout)
    if length(args) < 9
        @printf(stderr, "usage: %s k1 k2 d n chunksize clustersize infile outfile nproc\n", PROGRAM_FILE)
        @printf(stderr, "  k1:          Min. number of centers allowed\n")
        @printf(stderr, "  k2:          Max. number of centers allowed\n")
        @printf(stderr, "  d:           Dimension of each data point\n")
        @printf(stderr, "  n:           Number of data points\n")
        @printf(stderr, "  chunksize:   Number of data points to handle per step\n")
        @printf(stderr, "  clustersize: Maximum number of intermediate centers\n")
        @printf(stderr, "  infile:      Input file (if n<=0)\n")
        @printf(stderr, "  outfile:     Output file\n")
        @printf(stderr, "  nproc:       Number of threads to use\n")
        @printf(stderr, "\n")
        @printf(stderr, "if n > 0, points will be randomly generated instead of reading from infile.\n")
        exit(1)
    end
    kmin, kmax, dim, n, chunksize, clustersize = parse.(Int, args[1:6])
    infilename, outfilename = args[7], args[8]
    nproc = parse(Int, args[9])

    # JIT warm-up (untimed): a small clustering with its own device buffers
    redirect_stderr(devnull) do
        srand48(SEED)
        stream_cluster(State(nproc, UInt8[], Bool[], Int32[], 0, 0, 0, nothing), Stream(2000, nothing, false),
                       kmin, kmax, dim, 2000, clustersize, tempname())
    end
    GC.gc()

    srand48(SEED)
    stream = n > 0 ? Stream(n, nothing, false) : Stream(0, open(infilename, "r"), false)
    st = State(nproc, UInt8[], Bool[], Int32[], 0, 0, 0, nothing)
    sc_time = elapsed_ns(() -> stream_cluster(st, stream, kmin, kmax, dim, chunksize, clustersize, outfilename))
    @printf("Streamcluster time = %lf (s)\n", sc_time * 1e-9)
    if stream.io !== nothing
        @printf("closing file stream\n")
        close(stream.io)
    end
    return 0
end

exit(main(ARGS))
