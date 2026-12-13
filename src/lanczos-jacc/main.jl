# lanczos: Lanczos eigenvalue iteration on a graph adjacency matrix (CSR SpMV,
# dot products, saxpy), then the serial CPU version for comparison.
# Ported from lanczos-cuda (lanczos-omp is the same algorithm but uses an
# OpenMP reduction for the dot product; the port follows -cuda's per-block
# shared-memory tree and host sum of the block partials).
# Usage: julia --project=../jacc-common main.jl -g <graph> -n <nodes> -k <eigens> [-d]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TPB = 256  # THREADS_PER_BLOCK

pr(x) = @printf("%.15g", x)  # std::cout << setprecision(15)

# ---- graph and CSR ----
# adjacency_matrix_from_graph: "i j" per line, entries with i or j >= n dropped.
function read_graph(path, n)
    isfile(path) || (println(stderr, "Error: failed to open the file: ", path); exit(1))
    buf = read(path)
    rows = Int32[]; cols = Int32[]
    p = 1; len = length(buf)
    @inbounds while p <= len
        # one line: two integers (stringstream >> i >> j)
        vals = (Int32(0), Int32(0))
        for f in 1:2
            while p <= len && (buf[p] == UInt8(' ') || buf[p] == UInt8('\t'))
                p += 1
            end
            v = Int32(0)
            while p <= len && UInt8('0') <= buf[p] <= UInt8('9')
                v = v * Int32(10) + Int32(buf[p] - UInt8('0'))
                p += 1
            end
            vals = f == 1 ? (v, vals[2]) : (vals[1], v)
        end
        while p <= len && buf[p] != UInt8('\n')
            p += 1
        end
        p += 1
        i, j = vals
        (i >= n || j >= n) && continue
        push!(rows, i); push!(cols, j)
    end
    return rows, cols
end

# csr_matrix(coo_matrix): count, prefix sum, then place each entry at
# --row_ptr[row] (so a row's entries end up in reverse file order).
function coo_to_csr(n, rows, cols, ::Type{T}) where {T}
    nnz = length(rows)
    row_ptr = zeros(Int32, n + 1)
    for i in 1:nnz
        row_ptr[rows[i]+1] += 1
    end
    for i in 2:n+1
        row_ptr[i] += row_ptr[i-1]
    end
    col_ind = zeros(Int32, nnz)
    values = ones(T, nnz)  # every weight is 1
    for i in 1:nnz
        r = rows[i] + 1
        row_ptr[r] -= 1
        col_ind[row_ptr[r]+1] = cols[i]
    end
    return row_ptr, col_ind, values
end

# ---- kernels ----
# Stands in for the shared-memory template: every entry is written first.
struct ZeroTemplate{T} <: AbstractVector{T} end
Base.size(::ZeroTemplate) = (TPB,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate{T}, i::Int) where {T} = zero(T)

# dot_product_kernel: block tree reduction in shared memory, one partial per block.
@inline function dot_product_kernel(i, n::Int32, x, y, z, tmpl)
    result = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    blk, tid = divrem(i0, Int32(TPB))
    T = eltype(x)
    @inbounds result[tid+1] = i0 < n ? x[i0+1] * y[i0+1] : zero(T)
    JACC.sync_workgroup()
    half = Int32(TPB ÷ 2)
    while half > Int32(0)
        if tid < half
            @inbounds result[tid+1] += result[tid+half+1]
        end
        JACC.sync_workgroup()
        half ÷= Int32(2)
    end
    tid == Int32(0) && @inbounds(z[blk+1] = result[1])
    return nothing
end

@inline function multiply_inplace_kernel(i, x, k)
    @inbounds x[i] = x[i] * k
    return nothing
end

@inline function saxpy_inplace_kernel(i, y, x, a)
    @inbounds y[i] += a * x[i]
    return nothing
end

# warp_multiply_kernel: G lanes per row, each summing a strided slice, then a
# warp-synchronous tree in shared memory (lane l += lane l + half). JACC has
# no lockstep warps, so a block barrier separates the tree levels (each level
# reads only entries that level does not write, so the order is CUDA's).
@inline function warp_multiply_kernel(i, ::Val{G}, rows::Int32, row_ptr, col_ind, values, x, y, tmpl) where {G}
    result = shared_inline(tmpl)
    index = (i - 1) % Int32
    lid = index % Int32(TPB)
    r, lane = divrem(index, Int32(G))
    T = eltype(values)
    acc = zero(T)  # CUDA accumulates in shared memory; same additions in a register
    if r < rows
        @inbounds start = row_ptr[r+1]
        @inbounds stop = row_ptr[r+2]
        k = start + lane
        @inbounds while k < stop
            acc += values[k+1] * x[col_ind[k+1]+1]
            k += Int32(G)
        end
    end
    @inbounds result[lid+1] = acc
    half = Int32(G ÷ 2)
    while half > Int32(0)
        JACC.sync_workgroup()
        if lane < half
            @inbounds result[lid+1] += result[lid+half+1]
        end
        half ÷= Int32(2)
    end
    (r < rows && lane == Int32(0)) && @inbounds(y[r+1] = result[lid+1])
    return nothing
end

function device_dot_product(n, x, y, scratch, host_scratch, ::Type{T}) where {T}
    blocks = cld(n, TPB)
    JACC.parallel_for(range = blocks * TPB, f = dot_product_kernel, threads = TPB,
        args = (Int32(n), x, y, scratch, ZeroTemplate{T}()), sync = false, shmem_size = TPB * sizeof(T))
    copyto!(host_scratch, scratch)
    result = zero(T)
    for i in 1:blocks
        result += host_scratch[i]
    end
    return result
end

struct Tridiag{T}
    alpha::Vector{T}
    beta::Vector{T}
end
Tridiag{T}(n) where {T} = Tridiag{T}(zeros(T, n), zeros(T, n - 1))
Base.size(t::Tridiag) = length(t.alpha)

function gpu_lanczos(row_ptr_h, col_ind_h, values_h, v::Vector{T}, steps, gv::Val{G}; quiet = false) where {T, G}
    result = Tridiag{T}(steps + 1)
    rows = length(row_ptr_h) - 1
    blocks = cld(rows, TPB)
    row_ptr = JACC.array(row_ptr_h)
    col_ind = JACC.array(col_ind_h)
    values = JACC.array(values_h)
    x = JACC.array(v)
    x_prev = JACC.array(T, rows)
    y = JACC.array(T, rows)
    scratch = JACC.array(T, blocks)
    host_scratch = Vector{T}(undef, blocks)
    groups_per_block = TPB ÷ G
    multiply_blocks = cld(rows, groups_per_block)

    start_time = time_ns()
    for i in 1:steps
        # y_i = M*x_i
        JACC.parallel_for(range = multiply_blocks * TPB, f = warp_multiply_kernel, threads = TPB,
            args = (gv, Int32(rows), row_ptr, col_ind, values, x, y, ZeroTemplate{T}()),
            sync = false, shmem_size = TPB * sizeof(T))
        # alpha_i <- y_i*x_i
        product = device_dot_product(rows, x, y, scratch, host_scratch, T)
        result.alpha[i] = product
        # y_i <- y_i - alpha_i*x_i - beta_i*x_(i-1)
        JACC.parallel_for(range = rows, f = saxpy_inplace_kernel, args = (y, x, -product),
            sync = false, shmem_size = 0)
        if i > 1
            JACC.parallel_for(range = rows, f = saxpy_inplace_kernel,
                args = (y, x_prev, -result.beta[i-1]), sync = false, shmem_size = 0)
        end
        x, x_prev = x_prev, x
        # beta_(i+1) <- ||y_i||
        result.beta[i] = T(sqrt(device_dot_product(rows, y, y, scratch, host_scratch, T)))
        # x_(i+1) <- y_i / beta_(i+1)
        JACC.parallel_for(range = rows, f = multiply_inplace_kernel, args = (y, 1 / result.beta[i]),
            sync = false, shmem_size = 0)
        x, y = y, x
    end
    JACC.synchronize()
    end_time = time_ns()
    if !quiet
        println("GPU Lanczos iterations: ", steps)
        print("GPU Lanczos time: "); pr((end_time - start_time) / 1e9); println(" sec")
    end
    resize!(result.alpha, steps); resize!(result.beta, steps - 1)
    return result
end

function gpu_lanczos_eigen(csr, k, steps, gv)
    row_ptr, col_ind, values = csr
    T = eltype(values)
    v = zeros(T, length(row_ptr) - 1)
    v[1] = one(T)
    return lanczos_no_spurious(gpu_lanczos(row_ptr, col_ind, values, v, steps, gv), k)
end

# ---- host code (eigen.h, linear_algebra.h) ----
function dot_product(a::Vector{T}, b::Vector{T}) where {T}
    s = zero(T)
    @inbounds for i in eachindex(a)
        s += a[i] * b[i]
    end
    return s
end
l2_norm(v::Vector{T}) where {T} = T(sqrt(dot_product(v, v)))

function multiply(row_ptr, col_ind, values::Vector{T}, v::Vector{T}) where {T}
    rows = length(row_ptr) - 1
    product = zeros(T, length(v))
    @inbounds for r in 1:rows
        for i in row_ptr[r]+1:row_ptr[r+1]
            product[r] += values[i] * v[col_ind[i]+1]
        end
    end
    return product
end

function saxpy_inplace!(y::Vector{T}, a::T, x::Vector{T}) where {T}
    @inbounds for i in eachindex(y)
        y[i] += a * x[i]
    end
end

function lanczos_eigen(csr, k, steps)
    row_ptr, col_ind, values = csr
    T = eltype(values)
    n = length(row_ptr) - 1
    @assert n > 0
    @assert steps > 2 * k
    tridiag = Tridiag{T}(steps)
    basis = Vector{Vector{T}}()
    r = zeros(T, n)
    r[1] = one(T)
    beta = l2_norm(r)
    start_time = time_ns()
    for t in 1:steps
        t > 1 && (tridiag.beta[t-1] = beta)
        r .*= 1 / beta
        push!(basis, copy(r))
        r = multiply(row_ptr, col_ind, values, r)
        alpha = dot_product(basis[t], r)
        saxpy_inplace!(r, -alpha, basis[t])
        t > 1 && saxpy_inplace!(r, -beta, basis[t-1])
        tridiag.alpha[t] = alpha
        beta = l2_norm(r)
    end
    end_time = time_ns()
    println("CPU Lanczos iterations: ", steps)
    print("CPU Lanczos time: "); pr((end_time - start_time) / 1e9); println(" sec")
    return lanczos_no_spurious(tridiag, k)
end

function approximate_find(v::Vector{T}, val::T, eps::T) where {T}
    for x in v
        abs(x - val) < eps && return true
    end
    return false
end

function lanczos_no_spurious(tridiag::Tridiag{T}, k; epsilon::T = T(1e-3)) where {T}
    @assert size(tridiag) > 0
    start_time = time_ns()
    eigen = tqlrat_eigen(tridiag)
    deleteat!(tridiag.alpha, 1); deleteat!(tridiag.beta, 1)  # remove_forward(0)
    test_eigen = tqlrat_eigen(tridiag)
    result = T[]
    i = 0; j = 0
    while j <= length(eigen)
        if j < length(eigen) && abs(eigen[j+1] - eigen[i+1]) < epsilon
            j += 1
            continue
        end
        if j - i > 1 || !approximate_find(test_eigen, eigen[i+1], epsilon)
            push!(result, eigen[i+1])
        end
        i = j
        j += 1
    end
    sort!(result, rev = true)
    resize!(result, min(length(result), k))
    end_time = time_ns()
    print("spurious removal time: "); pr((end_time - start_time) / 1e9); println(" sec")
    return result
end

function tqlrat_eigen(m::Tridiag{T}; epsilon::T = T(1e-8)) where {T}
    start_time = time_ns()
    n = size(m)
    d = copy(m.alpha)
    e2 = zeros(T, n)
    for i in 1:n-1
        e2[i] = m.beta[i] * m.beta[i]
    end
    b = zero(T); b2 = zero(T); f = zero(T)
    for k in 1:n
        h = epsilon * epsilon * (d[k] * d[k] + e2[k])
        if b2 < h
            b = sqrt(h)
            b2 = h
        end
        mm = k
        while mm <= n && e2[mm] > b2
            mm += 1
        end
        mm == n + 1 && (mm -= 1)
        if mm > k
            while true
                g = d[k]
                p2 = sqrt(e2[k])
                h = T((d[k+1] - g) / (2.0 * p2))
                r2 = T(sqrt(h * h + 1.0))
                d[k] = h = p2 / (h < 0.0 ? h - r2 : h + r2)
                h = g - h
                f = f + h
                for i in k+1:n
                    d[i] -= h
                end
                h = g = abs(d[mm] - 0.0) < epsilon ? b : d[mm]
                s2 = zero(T)
                for i in mm-1:-1:k
                    p2 = g * h
                    r2 = p2 + e2[i]
                    e2[i+1] = s2 * r2
                    s2 = e2[i] / r2
                    d[i+1] = h + s2 * (h + d[i])
                    g = d[i] - e2[i] / g
                    abs(g - 0.0) < epsilon && (g = b)
                    h = g * p2 / r2
                end
                e2[k] = s2 * g * h
                d[k] = h
                e2[k] > b2 || break
            end
        end
        h = d[k] + f
        j = k
        while j > 1
            h >= d[j-1] && break
            d[j] = d[j-1]
            j -= 1
        end
        d[j] = h
    end
    end_time = time_ns()
    print("TQLRAT time: "); pr((end_time - start_time) / 1e9); println(" sec")
    return d
end

function print_vector(v)
    for x in v
        pr(x); print(" ")
    end
    println()
end

function run(::Type{T}, graph_file, node_count, eigen_count) where {T}
    start_time = time_ns()
    rows, cols = read_graph(graph_file, node_count)
    csr = coo_to_csr(node_count, rows, cols, T)
    end_time = time_ns()
    print("graph load time: "); pr((end_time - start_time) / 1e9); println(" sec")

    a = 2; b1 = 64; b2 = 8; skip = 16
    k = eigen_count
    nnz = length(csr[2])
    row_nonzeros = nnz ÷ node_count
    group_size = row_nonzeros > 16 ? 32 : 16
    group_size = row_nonzeros > 8 ? group_size : 8
    group_size = row_nonzeros > 4 ? group_size : 4
    group_size = row_nonzeros > 2 ? group_size : 2
    gv = Val(group_size)

    # JIT warm-up of every kernel and of the host code path, not printed
    v = zeros(T, node_count); v[1] = one(T)
    gpu_lanczos(csr..., v, 2, gv; quiet = true)

    println("*** running GPU Lanczos ***")
    for steps in a*k+1:skip:b1*k-1
        print_vector(gpu_lanczos_eigen(csr, k, steps, gv))
        println()
    end
    println("*** running CPU Lanczos ***")
    for steps in a*k+1:skip:b2*k-1
        print_vector(lanczos_eigen(csr, k, steps))
        println()
    end
end

function usage()
    println("usage: main.jl [options]")
    println("options:")
    println("  -g --graph <file>")
    println("  -n --nodes <n>")
    println("  -k --eigens <k>")
    println("  -d --double")
end

# getopt_long("g:n:k:dh?"); non-option arguments (the Makefile's "float")
# are ignored, as getopt permutes them to the end.
function main(args)
    graph_file = ""; node_count = 0; eigen_count = 0; double_precision = false
    i = 1
    atoi(s) = something(tryparse(Int, match(r"^\s*[+-]?\d*", s).match), 0)
    while i <= length(args)
        a = args[i]
        if a in ("-g", "--graph", "-n", "--nodes", "-k", "--eigens")
            i == length(args) && (usage(); exit(1))
            val = args[i+=1]
            if a in ("-g", "--graph")
                graph_file = val
            elseif a in ("-n", "--nodes")
                node_count = atoi(val)
            else
                eigen_count = atoi(val)
            end
        elseif a in ("-d", "--double")
            double_precision = true
        elseif a in ("-h", "--help")
            usage(); exit(0)
        elseif startswith(a, "-")
            usage(); exit(1)
        end
        i += 1
    end
    isempty(graph_file) && (println(stderr, "main.jl: missing graph file"); exit(1))
    node_count <= 0 && (println(stderr, "main.jl: invalid node count"); exit(1))
    (eigen_count <= 0 || eigen_count > node_count) &&
        (println(stderr, "main.jl: invalid eigenvalue count"); exit(1))
    run(double_precision ? Float64 : Float32, graph_file, node_count, eigen_count)
end

main(ARGS)
