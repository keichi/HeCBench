# jacobian: full D x D Jacobian of a batched softmax, J[i][j] = y_i * (delta_ij - y_j).
# Ported from jacobian-cuda. Both kernels keep CUDA's shape (one block per sample, block sizes
# 64..1024, softmax staged in JACC.shared, then a block-strided loop over the D*D outputs).
# k1's shared-memory tree reductions are as in CUDA; k2's warp shuffles become shared-memory
# trees inside each warp (strides 16..1, lane 0 gets shfl_down's result, same order).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# one shared buffer for every launch: y[dim] + red[blockDim] + wpart[32], largest dim/block
const NSH = 8192 + 1024 + 32
const V4 = NTuple{4, VecElement{Float32}}  # Vec4<float>: 16-byte stores

@inline fmaxf(a::Float32, b::Float32) = a > b ? a : b

function reference(input, jac, batch_size, dim)
    y = Vector{Float32}(undef, dim)
    for b in 0:batch_size-1
        xo = b * dim
        Jo = b * dim * dim
        maxv = input[xo+1]
        for i in 1:dim-1
            maxv = max(input[xo+i+1], maxv)
        end
        sum = 0.0f0
        for i in 0:dim-1
            sum += exp(input[xo+i+1] - maxv)
        end
        inv = 1.0f0 / sum
        for i in 0:dim-1  # yi, yj as the original computes them (exp(x - max) * inv)
            y[i+1] = exp(input[xo+i+1] - maxv) * inv
        end
        Threads.@threads for i in 0:dim-1
            for j in 0:dim-1
                jac[Jo+i*dim+j+1] = y[i+1] * ((i == j ? 1.0f0 : 0.0f0) - y[j+1])
            end
        end
    end
end

@inline function block_ids(i, nt::Int32)
    i0 = (i - 1) % Int32
    b = i0 ÷ nt
    return b, i0 - b * nt
end

@inline function k1_kernel(i, input, J, dim::Int32, nt::Int32)
    sh = shared_inline(SharedZeros{Float32,NSH}())
    b, tid = block_ids(i, nt)
    xo = Int64(b) * dim
    Jo = Int64(b) * dim * dim
    red = dim  # offset of red[] in sh

    # max reduction
    lmax = -Inf32
    k = tid
    while k < dim
        @inbounds xv = input[xo+k+1]
        lmax = xv > lmax ? xv : lmax
        k += nt
    end
    @inbounds sh[red+tid+1] = lmax
    JACC.sync_workgroup()
    s = nt >> Int32(1)
    while s > 0
        if tid < s
            @inbounds sh[red+tid+1] = fmaxf(sh[red+tid+1], sh[red+tid+s+1])
        end
        JACC.sync_workgroup()
        s >>= Int32(1)
    end
    @inbounds maxv = sh[red+1]
    JACC.sync_workgroup()

    # exp and sum reduction
    lsum = 0.0f0
    k = tid
    while k < dim
        @inbounds e = exp(input[xo+k+1] - maxv)
        @inbounds sh[k+1] = e
        lsum += e
        k += nt
    end
    @inbounds sh[red+tid+1] = lsum
    JACC.sync_workgroup()
    s = nt >> Int32(1)
    while s > 0
        if tid < s
            @inbounds sh[red+tid+1] += sh[red+tid+s+1]
        end
        JACC.sync_workgroup()
        s >>= Int32(1)
    end
    @inbounds inv = 1.0f0 / sh[red+1]
    JACC.sync_workgroup()

    k = tid
    while k < dim
        @inbounds sh[k+1] *= inv
        k += nt
    end
    JACC.sync_workgroup()

    total = dim * dim
    idx = tid
    while idx < total
        ii = idx ÷ dim
        j = idx - ii * dim
        @inbounds J[Jo+idx+1] = sh[ii+1] * ((ii == j ? 1.0f0 : 0.0f0) - sh[j+1])
        idx += nt
    end
    return nothing
end

# __shfl_down_sync tree (offsets 16..1) through shared slots sh[base + tid]; lane 0's slot ends
# with the warp's result. Every work item of the block must call it (barriers).
@inline function warp_tree!(sh, base::Int32, tid::Int32, lane::Int32, v::Float32, op, active::Bool)
    active && @inbounds(sh[base+tid+1] = v)
    JACC.sync_workgroup()
    o = Int32(16)
    while o > 0
        if active && lane < o
            @inbounds sh[base+tid+1] = op(sh[base+tid+1], sh[base+tid+o+1])
        end
        JACC.sync_workgroup()
        o >>= Int32(1)
    end
    return nothing
end

# two-level warp reduction of k2: per-warp tree, then warp 0 combines the partials;
# the result ends in wpart[0]
@inline function block_reduce!(sh, red::Int32, wp::Int32, tid::Int32, lane::Int32, warp::Int32,
                               nwarps::Int32, v::Float32, op, ident::Float32)
    warp_tree!(sh, red, tid, lane, v, op, true)
    lane == 0 && @inbounds(sh[wp+warp+1] = sh[red+tid+1])
    JACC.sync_workgroup()
    @inbounds w = warp == 0 && lane < nwarps ? sh[wp+lane+1] : ident
    warp_tree!(sh, red, tid, lane, w, op, warp == 0)
    tid == 0 && @inbounds(sh[wp+1] = sh[red+1])
    JACC.sync_workgroup()
    return nothing
end

@inline function k2_kernel(i, input, J4, dim::Int32, nt::Int32)
    sh = shared_inline(SharedZeros{Float32,NSH}())
    b, tid = block_ids(i, nt)
    lane = tid & Int32(31)
    warp = tid >> Int32(5)
    nwarps = (nt + Int32(31)) ÷ Int32(32)
    xo = Int64(b) * dim
    red = dim
    wp = dim + nt

    lmax = -Inf32
    k = tid
    while k < dim
        @inbounds xv = input[xo+k+1]
        lmax = xv > lmax ? xv : lmax
        k += nt
    end
    block_reduce!(sh, red, wp, tid, lane, warp, nwarps, lmax, fmaxf, -Inf32)
    @inbounds maxv = sh[wp+1]

    lsum = 0.0f0
    k = tid
    while k < dim
        @inbounds e = exp(input[xo+k+1] - maxv)
        @inbounds sh[k+1] = e
        lsum += e
        k += nt
    end
    block_reduce!(sh, red, wp, tid, lane, warp, nwarps, lsum, +, 0.0f0)
    @inbounds inv = 1.0f0 / sh[wp+1]

    k = tid
    while k < dim
        @inbounds sh[k+1] *= inv
        k += nt
    end
    JACC.sync_workgroup()

    # dim is a multiple of 4 for every benchmarked size (CUDA's scalar fallback is never taken)
    quads_per_row = dim >> Int32(2)
    total_quads = dim * quads_per_row
    J4o = Int64(b) * total_quads
    q = tid
    while q < total_quads
        ii = q ÷ quads_per_row
        qcol = q - ii * quads_per_row
        j0 = qcol << Int32(2)
        @inbounds yi = sh[ii+1]
        @inbounds out = (VecElement(yi * ((ii == j0 ? 1.0f0 : 0.0f0) - sh[j0+1])),
                         VecElement(yi * ((ii == j0 + Int32(1) ? 1.0f0 : 0.0f0) - sh[j0+2])),
                         VecElement(yi * ((ii == j0 + Int32(2) ? 1.0f0 : 0.0f0) - sh[j0+3])),
                         VecElement(yi * ((ii == j0 + Int32(3) ? 1.0f0 : 0.0f0) - sh[j0+4])))
        @inbounds J4[J4o+q+1] = out
        q += nt
    end
    return nothing
end

launch_k1(d_input, d_jac, batch, dim, bs) =
    JACC.parallel_for(range = batch * bs, f = k1_kernel, args = (d_input, d_jac, Int32(dim), Int32(bs)),
                      sync = false, threads = bs, shmem_size = NSH * 4)
launch_k2(d_input, d_jac4, batch, dim, bs) =
    JACC.parallel_for(range = batch * bs, f = k2_kernel, args = (d_input, d_jac4, Int32(dim), Int32(bs)),
                      sync = false, threads = bs, shmem_size = NSH * 4)

function within(a, ref)
    for i in eachindex(ref)
        abs(a[i] - ref[i]) > 1.0f-3 && return false
    end
    return true
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <batch size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    batch_size = parse(Int, args[1])
    repeat = parse(Int, args[2])
    @assert batch_size > 0

    @printf("Batch size: %d\n", batch_size)
    for dim in (128, 512, 2048, 8192)
        @printf("\nSoftmax dimension: %d (Jacobian %d x %d per sample)\n", dim, dim, dim)
        in_elems = batch_size * dim
        jac_elems = batch_size * dim * dim

        g = MinStdRand0(123)
        input = Float32[uniform_float(g, -3.0f0, 3.0f0) for _ in 1:in_elems]
        jac = Vector{Float32}(undef, jac_elems)  # one host buffer for k1, then k2
        jac_ref = Vector{Float32}(undef, jac_elems)
        reference(input, jac_ref, batch_size, dim)

        d_input = JACC.array(input)
        d_jac = JACC.array(Float32, jac_elems)
        d_jac4 = reinterpret(V4, d_jac)

        bs = 64
        while bs <= 1024
            @printf("block size: %d\n", bs)
            fill!(d_jac, 0.0f0)
            launch_k1(d_input, d_jac, batch_size, dim, bs)
            copyto!(jac, d_jac)
            ok = within(jac, jac_ref)
            fill!(d_jac, 0.0f0)
            launch_k2(d_input, d_jac4, batch_size, dim, bs)
            copyto!(jac, d_jac)
            ok &= within(jac, jac_ref)
            println(ok ? "PASS" : "FAIL")
            bs *= 2
        end

        println("Benchmarking..")
        bs = 64
        while bs <= 1024
            @printf("block size: %d\n", bs)
            fill!(d_jac, 0.0f0)
            t = elapsed_ns() do
                for _ in 1:repeat
                    launch_k1(d_input, d_jac, batch_size, dim, bs)
                end
            end
            @printf("Average execution time of softmax Jacobian kernel (k1): %f (us)\n",
                    (Float32(t) * 1.0f-3) / repeat)
            fill!(d_jac, 0.0f0)
            t = elapsed_ns() do
                for _ in 1:repeat
                    launch_k2(d_input, d_jac4, batch_size, dim, bs)
                end
            end
            @printf("Average execution time of softmax Jacobian kernel (k2): %f (us)\n",
                    (Float32(t) * 1.0f-3) / repeat)
            bs *= 2
        end
        finalize(d_input); finalize(d_jac)
    end
end

main(ARGS)
