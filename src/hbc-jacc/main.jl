# hbc: hybrid (vertex-/edge-parallel) Brandes betweenness centrality.
# Ported from hbc-cuda (no -omp). Persistent blocks (one per SM, 1024 threads)
# each take source vertices from a global ticket counter and run BFS +
# dependency accumulation on their own rows, cooperating through shared
# scalars and block barriers: kept with JACC.shared and CUDA's block shape.
# Usage: julia --project=../jacc-common main.jl -i <graph> [-v] [-k <n>] [-p[<file>]]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DIAMETER_SAMPLES = 512
# JACC exposes no device properties: CUDA's launch shape on the RTX 3060.
const NUMBER_OF_SMS = 28
const MAX_THREADS_PER_BLOCK = 1024
const INT_MAX = typemax(Int32)

# ---- graph parsing (parse_edgelist; parse_metis for .graph) ----
struct Graph
    R::Vector{Int32}; C::Vector{Int32}; F::Vector{Int32}
    n::Int; m::Int
    names::Vector{String}  # IDs: id -> name (empty for METIS)
end

function parse_edgelist(file)
    isfile(file) || (println(stderr, "Error opening graph file."); exit(255))
    from = String[]; to = String[]
    for line in eachline(file)
        (startswith(line, "%") || startswith(line, "#")) && continue
        splitvec = split(line, r"[ \t]+")  # boost::split, token_compress_on
        if length(splitvec) != 2
            println(stderr, "Warning: Found a row that does not represent an edge or comment.")
            println(stderr, "Row in question: ")
            foreach(println, splitvec)
            exit(255)
        end
        push!(from, splitvec[1]); push!(to, splitvec[2])
    end
    names = sort!(unique!(vcat(from, to)))  # std::set<std::string> order (bytewise)
    id = Dict(s => Int32(k - 1) for (k, s) in enumerate(names))
    n = length(names); m = length(from)
    edges = Vector{Tuple{Int32,Int32}}(undef, 2m)
    for i in 1:m
        f = id[from[i]]; c = id[to[i]]
        if f == c
            println(stderr, "Error: self edge! ", f, " -> ", c)
            println(stderr, "Aborting. Graphs with self-edges aren't supported.")
            exit(255)
        end
        edges[2i-1] = (f, c)
        edges[2i] = (c, f)
    end
    sort!(edges)
    R = zeros(Int32, n + 1); F = Vector{Int32}(undef, 2m); C = Vector{Int32}(undef, 2m)
    last_node = 0
    for i in 1:2m
        F[i], C[i] = edges[i]
        while edges[i][1] > last_node
            last_node += 1
            R[last_node+1] = i - 1
        end
    end
    R[n+1] = 2m
    return Graph(R, C, F, n, m, names)
end

function parse_metis(file)
    isfile(file) || (println(stderr, "Error opening graph file."); exit(255))
    isnum(s) = !isempty(s) && all(isdigit, s)
    firstline = true
    R = Int32[]; C = Int32[]; F = Int32[]; n = m = 0
    current_node = 0; current_edge = 0
    for line in eachline(file)
        startswith(line, "%") && continue
        splitvec = split(line, r"[ \t]+")
        !isempty(splitvec) && !isnum(splitvec[1]) && popfirst!(splitvec)
        !isempty(splitvec) && !isnum(splitvec[end]) && pop!(splitvec)
        if firstline
            n = parse(Int, splitvec[1]); m = parse(Int, splitvec[2])
            if length(splitvec) > 3 || (length(splitvec) == 3 && parse(Int, splitvec[3]) != 0)
                println(stderr, "Error: Weighted graphs are not yet supported."); exit(254)
            end
            firstline = false
            R = zeros(Int32, n + 1); F = zeros(Int32, 2m); C = zeros(Int32, 2m)
            current_node += 1
        else
            R[current_node+1] = length(splitvec) + R[current_node]
            for s in splitvec
                if !isnum(s)
                    R[current_node+1] -= 1
                    continue
                end
                C[current_edge+1] = parse(Int32, s) - 1
                F[current_edge+1] = current_node - 1
                current_edge += 1
            end
            current_node += 1
        end
    end
    return Graph(R, C, F, n, m, String[])
end

function parse_graph(file)
    occursin(".graph", file) && return parse_metis(file)
    (occursin(".txt", file) || occursin(".edge", file)) && return parse_edgelist(file)
    println(stderr, "Error: Unsupported file type.")
    exit(255)
end

# ---- sequential.cpp ----
function bc_cpu(g::Graph, source_vertices::Vector{Int})
    bc = zeros(Float32, g.n)
    srcs = isempty(source_vertices) ? (0:g.n-1) : source_vertices
    d = Vector{Int32}(undef, g.n); sigma = Vector{UInt64}(undef, g.n)
    delta = Vector{Float32}(undef, g.n)
    Q = Vector{Int32}(undef, g.n); S = Vector{Int32}(undef, g.n)
    R, C = g.R, g.C
    @inbounds for i in srcs
        fill!(d, INT_MAX); d[i+1] = 0
        fill!(sigma, 0); sigma[i+1] = 1
        fill!(delta, 0)
        qh = 1; qt = 1; Q[1] = i; sl = 0
        while qh <= qt
            v = Q[qh]; qh += 1
            sl += 1; S[sl] = v
            for j in R[v+1]+1:R[v+2]
                w = C[j]
                if d[w+1] == INT_MAX
                    qt += 1; Q[qt] = w
                    d[w+1] = d[v+1] + Int32(1)
                end
                if d[w+1] == d[v+1] + Int32(1)
                    sigma[w+1] += sigma[v+1]
                end
            end
        end
        while sl > 0
            w = S[sl]; sl -= 1
            for j in R[w+1]+1:R[w+2]
                v = C[j]
                if d[v+1] == d[w+1] - Int32(1)
                    delta[v+1] += (sigma[v+1] / Float32(sigma[w+1])) * (1 + delta[w+1])
                end
            end
            w != i && (bc[w+1] += delta[w+1])
        end
    end
    bc ./= 2.0f0
    return bc
end

# ---- kernels.cu ----
struct ZeroTemplate <: AbstractVector{Int32} end
const SH_LEN = 16 + DIAMETER_SAMPLES
Base.size(::ZeroTemplate) = (SH_LEN,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)
# shared scalars (1-based slots); diameter_keys follow at DK + 1 ...
const IND, SRC, Q_LEN, Q2_LEN, S_LEN, DEPTH, EP_LEN, SP_DONE, NEXT_INDEX = 1, 2, 3, 4, 5, 6, 7, 8, 9
const DK = 16

struct CompareSwap
    cmp::Int32
end
@inline (c::CompareSwap)(old, new) = old == c.cmp ? new : old

# atomicCAS. A distance never returns to INT_MAX, so a slot already set skips
# the CAS loop (which would otherwise store the same value atomically).
@inline function atomic_cas!(a, k, cmp::Int32, new::Int32)
    cur = JACC.@atomic :monotonic a[k]
    cur != cmp && return cur
    return (JACC.@atomic :monotonic a[k] CompareSwap(cmp) new).first
end

@inline atomic_inc_old!(a, k) = (JACC.@atomic :monotonic a[k] += Int32(1)) - Int32(1)

# bitonic_sort over the shared diameter keys (N = DIAMETER_SAMPLES)
@inline function bitonic_sort(sh, tid::Int32, nthreads::Int32)
    N = Int32(DIAMETER_SAMPLES)
    k = Int32(2)
    while k <= N
        j = k >> 1
        while j > Int32(0)
            idx = tid
            while idx < N
                ixj = idx ⊻ j
                if ixj > idx
                    a = sh[DK+idx+1]; b = sh[DK+ixj+1]
                    if (idx & k) == Int32(0) && a > b
                        sh[DK+idx+1] = b; sh[DK+ixj+1] = a
                    end
                    a = sh[DK+idx+1]; b = sh[DK+ixj+1]
                    if (idx & k) != Int32(0) && a < b
                        sh[DK+idx+1] = b; sh[DK+ixj+1] = a
                    end
                end
                idx += nthreads
            end
            JACC.sync_workgroup()
            j >>= 1
        end
        k <<= 1
    end
end

@inline function bc_kernel(gi, bc, R, C, F, n::Int32, m::Int32, d, sigma, delta, Q, Q2, S,
                           endpoints, next_source, start::Int32, end_::Int32, jia, diameters,
                           source_vertices, approx::Bool, tmpl)
    sh = shared_inline(tmpl)
    nthreads = Int32(MAX_THREADS_PER_BLOCK)
    blk, j = divrem((gi - 1) % Int32, nthreads)
    # row offsets of this block's per-source buffers (CUDA's pitched rows)
    off = blk * n
    eoff = blk * (n + Int32(1))
    @inbounds begin
    if j == Int32(0)
        sh[IND] = blk + start
        sh[SRC] = approx && sh[IND] < end_ ? source_vertices[sh[IND]+1] : sh[IND]  # CUDA reads past the end here
        jia[1] = Int32(0)
    end
    JACC.sync_workgroup()
    if sh[IND] == Int32(0) && j < Int32(DIAMETER_SAMPLES)
        diameters[j+1] = INT_MAX
    end
    JACC.sync_workgroup()

    while sh[IND] < end_
        i = sh[SRC]
        # Initialization
        k = j
        while k < n
            if k == i
                d[off+k+1] = Int32(0); sigma[off+k+1] = UInt64(1)
            else
                d[off+k+1] = INT_MAX; sigma[off+k+1] = UInt64(0)
            end
            delta[off+k+1] = 0.0f0
            k += nthreads
        end
        JACC.sync_workgroup()

        if j == Int32(0)
            Q[off+1] = i
            sh[Q_LEN] = Int32(1)
            sh[Q2_LEN] = Int32(0)
            S[off+1] = i
            sh[S_LEN] = Int32(1)
            endpoints[eoff+1] = Int32(0)
            endpoints[eoff+2] = Int32(1)
            sh[EP_LEN] = Int32(2)
            sh[DEPTH] = Int32(0)
            sh[SP_DONE] = Int32(0)
        end
        JACC.sync_workgroup()

        # First iteration: the source's edges
        r = j + R[i+1]
        while r < R[i+2]
            w = C[r+1]
            if d[off+w+1] == INT_MAX
                d[off+w+1] = Int32(1)
                t = atomic_inc_old!(sh, Q2_LEN)
                Q2[off+t+1] = w
            end
            if d[off+w+1] == d[off+i+1] + Int32(1)
                JACC.@atomic :monotonic sigma[off+w+1] += UInt64(1)
            end
            r += nthreads
        end
        JACC.sync_workgroup()

        if sh[Q2_LEN] == Int32(0)
            sh[SP_DONE] = Int32(1)
        else
            kk = j
            while kk < sh[Q2_LEN]
                Q[off+kk+1] = Q2[off+kk+1]
                S[off+kk+sh[S_LEN]+1] = Q2[off+kk+1]
                kk += nthreads
            end
            JACC.sync_workgroup()
            if j == Int32(0)
                epl = sh[EP_LEN]
                endpoints[eoff+epl+1] = endpoints[eoff+epl] + sh[Q2_LEN]
                sh[EP_LEN] = epl + Int32(1)
                sh[Q_LEN] = sh[Q2_LEN]
                sh[S_LEN] += sh[Q2_LEN]
                sh[Q2_LEN] = Int32(0)
                sh[DEPTH] += Int32(1)
            end
        end
        JACC.sync_workgroup()

        while sh[SP_DONE] == Int32(0)
            if jia[1] != Int32(0) && sh[Q_LEN] > Int32(512)
                k = j
                while k < Int32(2) * m
                    v = F[k+1]
                    if d[off+v+1] == sh[DEPTH]
                        w = C[k+1]
                        dv1 = d[off+v+1] + Int32(1)
                        if atomic_cas!(d, off + w + Int32(1), INT_MAX, dv1) == INT_MAX
                            t = atomic_inc_old!(sh, Q2_LEN)
                            Q2[off+t+1] = w
                        end
                        if d[off+w+1] == d[off+v+1] + Int32(1)
                            JACC.@atomic :monotonic sigma[off+w+1] += sigma[off+v+1]
                        end
                    end
                    k += nthreads
                end
            else
                j == Int32(0) && (sh[NEXT_INDEX] = nthreads)
                JACC.sync_workgroup()
                k = j
                while k < sh[Q_LEN]
                    v = Q[off+k+1]
                    for r in R[v+1]:R[v+2]-Int32(1)
                        w = C[r+1]
                        dv1 = d[off+v+1] + Int32(1)
                        if atomic_cas!(d, off + w + Int32(1), INT_MAX, dv1) == INT_MAX
                            t = atomic_inc_old!(sh, Q2_LEN)
                            Q2[off+t+1] = w
                        end
                        if d[off+w+1] == d[off+v+1] + Int32(1)
                            JACC.@atomic :monotonic sigma[off+w+1] += sigma[off+v+1]
                        end
                    end
                    k = atomic_inc_old!(sh, NEXT_INDEX)
                end
            end
            JACC.sync_workgroup()

            sh[Q2_LEN] == Int32(0) && break
            kk = j
            while kk < sh[Q2_LEN]
                Q[off+kk+1] = Q2[off+kk+1]
                S[off+kk+sh[S_LEN]+1] = Q2[off+kk+1]
                kk += nthreads
            end
            JACC.sync_workgroup()
            if j == Int32(0)
                epl = sh[EP_LEN]
                endpoints[eoff+epl+1] = endpoints[eoff+epl] + sh[Q2_LEN]
                sh[EP_LEN] = epl + Int32(1)
                sh[Q_LEN] = sh[Q2_LEN]
                sh[S_LEN] += sh[Q2_LEN]
                sh[Q2_LEN] = Int32(0)
                sh[DEPTH] += Int32(1)
            end
            JACC.sync_workgroup()
        end

        # The last stack entries are the farthest; start one depth earlier
        if j == Int32(0)
            sh[DEPTH] = d[off+S[off+sh[S_LEN]]+1] - Int32(1)
            if sh[IND] < Int32(DIAMETER_SAMPLES)
                diameters[sh[IND]+1] = sh[DEPTH] + Int32(1)
            end
        end
        JACC.sync_workgroup()

        # Dependency accumulation (successor method)
        while sh[DEPTH] > Int32(0)
            cd = sh[DEPTH]
            stack_iter_len = endpoints[eoff+cd+2] - endpoints[eoff+cd+1]
            if jia[1] != Int32(0) && stack_iter_len > Int32(512)
                kk = j
                while kk < Int32(2) * m
                    w = F[kk+1]
                    if d[off+w+1] == cd
                        v = C[kk+1]
                        if d[off+v+1] == d[off+w+1] + Int32(1)
                            change = (sigma[off+w+1] / Float32(sigma[off+v+1])) * (1.0f0 + delta[off+v+1])
                            JACC.@atomic :monotonic delta[off+w+1] += change
                        end
                    end
                    kk += nthreads
                end
            else
                kk = j + endpoints[eoff+cd+1]
                while kk < endpoints[eoff+cd+2]
                    w = S[off+kk+1]
                    dsw = 0.0f0
                    sw = Float32(sigma[off+w+1])
                    for z in R[w+1]:R[w+2]-Int32(1)
                        v = C[z+1]
                        if d[off+v+1] == d[off+w+1] + Int32(1)
                            dsw += (sw / Float32(sigma[off+v+1])) * (1.0f0 + delta[off+v+1])
                        end
                    end
                    delta[off+w+1] = dsw
                    kk += nthreads
                end
            end
            JACC.sync_workgroup()
            j == Int32(0) && (sh[DEPTH] -= Int32(1))
            JACC.sync_workgroup()
        end

        kk = j
        while kk < n
            JACC.@atomic :monotonic bc[kk+1] += delta[off+kk+1]
            kk += nthreads
        end

        if j == Int32(0)
            ind = atomic_inc_old!(next_source, 1)
            sh[IND] = ind
            sh[SRC] = approx && ind < end_ ? source_vertices[ind+1] : ind
        end
        JACC.sync_workgroup()

        if sh[IND] == Int32(2 * DIAMETER_SAMPLES)
            kk = j
            while kk < Int32(DIAMETER_SAMPLES)
                sh[DK+kk+1] = diameters[kk+1]
                kk += nthreads
            end
            JACC.sync_workgroup()
            bitonic_sort(sh, j, nthreads)
            JACC.sync_workgroup()
            if j == Int32(0)
                log2n = Int32(0)
                tempn = n
                while (tempn >>= 1) != Int32(0)
                    log2n += Int32(1)
                end
                if sh[DK+DIAMETER_SAMPLES÷2+1] < Int32(4) * log2n
                    jia[1] = Int32(1)
                end
            end
        end
        JACC.sync_workgroup()
    end
    end # @inbounds
    return nothing
end

function bc_gpu(g::Graph, approx::Bool, k::Int, source_vertices::Vector{Int}; warmup = false)
    nb = NUMBER_OF_SMS
    n = g.n
    bc_d = JACC.zeros(Float32, n)
    R_d = JACC.array(g.R); C_d = JACC.array(g.C); F_d = JACC.array(g.F)
    d_d = JACC.array(Int32, nb * n)
    sigma_d = JACC.array(UInt64, nb * n)
    delta_d = JACC.array(Float32, nb * n)
    Q_d = JACC.array(Int32, nb * n)
    Q2_d = JACC.array(Int32, nb * n)
    S_d = JACC.array(Int32, nb * n)
    endpoints_d = JACC.array(Int32, nb * (n + 1))
    next_source_d = JACC.array(Int32[nb])
    sv = Int32.(source_vertices)
    source_vertices_d = JACC.array(isempty(sv) ? Int32[0] : sv)
    jia_d = JACC.zeros(Int32, 1)
    diameters_d = JACC.zeros(Int32, DIAMETER_SAMPLES)
    end_ = approx ? k : n
    warmup && (end_ = 0)  # JIT warm-up: every block exits at once
    JACC.synchronize()
    t0 = time_ns()
    JACC.parallel_for(range = nb * MAX_THREADS_PER_BLOCK, f = bc_kernel, threads = MAX_THREADS_PER_BLOCK,
        args = (bc_d, R_d, C_d, F_d, Int32(n), Int32(g.m), d_d, sigma_d, delta_d, Q_d, Q2_d, S_d,
                endpoints_d, next_source_d, Int32(0), Int32(end_), jia_d, diameters_d,
                source_vertices_d, approx, ZeroTemplate()),
        sync = false, shmem_size = SH_LEN * sizeof(Int32))
    JACC.synchronize()
    t = time_ns() - t0
    warmup && return Float32[]
    @printf("Kernel execution time %g (s)\n", Float32(t * 1.0f-9))
    bc = Array(bc_d)
    bc ./= 2.0f0
    return bc
end

function print_bc_scores(g::Graph, bc, outfile)
    io = outfile === nothing ? stdout : open(outfile, "w")
    for i in 1:g.n
        name = i <= length(g.names) ? g.names[i] : string(i - 1)
        @printf(io, "%s %g\n", name, bc[i])
    end
    outfile === nothing || close(io)
end

function main(args)
    infile = nothing; verify = false; printscores = false; scorefile = nothing
    approx = false; k = 256
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-h" || a == "--help"
            println("Usage: main.jl -i <input graph file> [-v verify GPU calculation] [-p <output file> print BC scores]")
            exit(0)
        elseif a == "-i" || a == "--infile" || startswith(a, "--infile=") || (startswith(a, "-i") && length(a) > 2)
            if a == "-i" || a == "--infile"
                infile = args[i+=1]
            else
                infile = startswith(a, "--") ? a[10:end] : a[3:end]
            end
        elseif a == "-k" || a == "--approx"
            approx = true; k = something(tryparse(Int, args[i+=1]), 0)
        elseif a == "-v" || a == "--verify"
            verify = true
        elseif a == "-p" || a == "--printscores"
            printscores = true  # optional argument only as -pFILE / --printscores=FILE
        elseif startswith(a, "--printscores=")
            printscores = true; scorefile = a[15:end]
        elseif startswith(a, "-p")
            printscores = true; scorefile = a[3:end]
        elseif a == "-d" || a == "--device"
            i += 1
        end
        i += 1
    end
    if infile === nothing
        println(stderr, "Command line error: Input graph file is required. Use the -i switch.")
    end

    println("Chosen Device: JACC backend ", JACC.backend)
    println("Number of Multiprocessors: ", NUMBER_OF_SMS)
    println()

    g = parse_graph(infile)
    println("Number of nodes: ", g.n)
    println("Number of edges: ", g.m)

    source_vertices = Int[]
    if approx
        (k > g.n || k < 1) && (k = g.n)
        rng = CRand(1)
        set = Set{Int}()
        while length(set) < k
            push!(set, crand(rng) % g.n)
        end
        source_vertices = sort!(collect(set))
    end

    CPU_time = 0.0f0
    bc = Float32[]
    if verify
        t1 = time_ns()
        bc = bc_cpu(g, source_vertices)
        CPU_time = Float32((time_ns() - t1) ÷ 1000)
    end

    bc_gpu(g, approx, k, source_vertices; warmup = true)
    t1 = time_ns()
    bc_g = bc_gpu(g, approx, k, source_vertices)
    GPU_time = Float32((time_ns() - t1) ÷ 1000)

    if verify
        err = 0.0; max_error = 0.0
        for i in 1:g.n
            cur = Float64(abs(bc[i] - bc_g[i]))
            err += cur * cur
            cur > max_error && (max_error = cur)
        end
        err = err / Float32(g.n)
        err = sqrt(err)
        @printf("RMS Error: %g\n", err)
        @printf("Maximum error: %g\n", max_error)
    end
    printscores && print_bc_scores(g, bc_g, scorefile)

    verify && @printf("Time for CPU execution: %.9g s\n", CPU_time / 1.0e6)
    @printf("Time for GPU execution: %.9g s\n", GPU_time / 1.0e6)
end

main(ARGS)
