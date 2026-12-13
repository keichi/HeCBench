# lda: E-step of latent Dirichlet allocation (one block per document).
# Ported from lda-omp, launch shape and reductions from lda-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
#
# The block cooperates heavily (phi, gamma and loss vectors in shared memory,
# many barriers), so the kernel keeps CUDA's structure with JACC.shared:
# BLOCK_DIM work items per block, JACC.sync_workgroup at each __syncthreads.
# ReduceSum's warp shuffles become shared memory: lane 0 of each warp folds its
# warp's 32 partials in shfl_down order, then every work item folds the 8 warp
# sums the same way, so the summation order is CUDA's.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const EPS = 1.0f-6
const BLOCK_CNT = 500
const BLOCK_DIM = 256
const NT = 1000                       # num_topics
const RED = 4 * NT                    # per-thread partials, then 8 warp sums
const SHM = RED + BLOCK_DIM + BLOCK_DIM ÷ 32

# lane 0's result of warp_reduce_sum (shfl_down offsets 16..1)
@inline function tree32(sh, base::Int32)
    v = ntuple(k -> (@inbounds sh[base + Int32(k)]), Val(32))
    v16 = ntuple(k -> v[k] + v[k + 16], Val(16))
    v8 = ntuple(k -> v16[k] + v16[k + 8], Val(8))
    v4 = ntuple(k -> v8[k] + v8[k + 4], Val(4))
    v2 = ntuple(k -> v4[k] + v4[k + 2], Val(2))
    return v2[1] + v2[2]
end

# second stage: lanes 8..31 hold 0.0f0, which leaves the sums unchanged
@inline function tree8(sh, base::Int32)
    v = ntuple(k -> (@inbounds sh[base + Int32(k)]), Val(8))
    v4 = ntuple(k -> v[k] + v[k + 4], Val(4))
    v2 = ntuple(k -> v4[k] + v4[k + 2], Val(2))
    return v2[1] + v2[2]
end

# ReduceSum of sh[off+1 : off+length]; every work item gets the result.
# Race-free: the partial and warp-sum slots are only rewritten after the next
# call's first barrier.
@inline function reduce_sum(sh, off::Int32, length::Int32, t::Int32)
    val = 0.0f0
    k = t
    while k < length
        @inbounds val += sh[off + k + Int32(1)]
        k += Int32(BLOCK_DIM)
    end
    @inbounds sh[Int32(RED) + t + Int32(1)] = val
    JACC.sync_workgroup()
    if t & Int32(31) == Int32(0)
        @inbounds sh[Int32(RED + BLOCK_DIM) + (t >> Int32(5)) + Int32(1)] = tree32(sh, Int32(RED) + t)
    end
    JACC.sync_workgroup()
    return tree8(sh, Int32(RED + BLOCK_DIM))
end

# same, over a global vector (ReduceSum(_gamma, ...))
@inline function reduce_sum_g(sh, g, off::Int32, length::Int32, t::Int32)
    val = 0.0f0
    k = t
    while k < length
        @inbounds val += g[off + k + Int32(1)]
        k += Int32(BLOCK_DIM)
    end
    @inbounds sh[Int32(RED) + t + Int32(1)] = val
    JACC.sync_workgroup()
    if t & Int32(31) == Int32(0)
        @inbounds sh[Int32(RED + BLOCK_DIM) + (t >> Int32(5)) + Int32(1)] = tree32(sh, Int32(RED) + t)
    end
    JACC.sync_workgroup()
    return tree8(sh, Int32(RED + BLOCK_DIM))
end

# reference: http://web.science.mq.edu.au/~mjohnson/code/digamma.c
@inline function digamma(x::Float32)
    result = 0.0f0
    while x < 7.0f0
        result -= 1.0f0 / x
        x += 1.0f0
    end
    x -= 0.5f0
    xx = 1.0f0 / x
    xx2 = xx * xx
    xx4 = xx2 * xx2
    result += log(x) + (1.0f0 / 24.0f0) * xx2 -
              (7.0f0 / 960.0f0) * xx4 + (31.0f0 / 8064.0f0) * xx4 * xx2 -
              (127.0f0 / 30720.0f0) * xx4 * xx4
    return result
end

# atomicCAS(&locks[w], 0, 1) as an Atomix op: stores 1 only when old == 0
struct Cas01 end
@inline (::Cas01)(old::Int32, new::Int32) = old == Int32(0) ? new : old

@inline function estep_kernel(i, cols, indptr, vali, counts, init_gamma::Bool,
                              num_indptr::Int32, num_iters::Int32,
                              alpha, beta, gamma, grad_alpha, new_beta,
                              train_losses, vali_losses, locks, tmpl)
    sh = shared_inline(tmpl)
    bid, t = divrem((i - 1) % Int32, Int32(BLOCK_DIM))
    nt = Int32(NT)
    NG = Int32(0)          # _new_gamma
    PHI = nt               # _phi
    LOSS = Int32(2) * nt   # _loss_vec
    VPS = Int32(3) * nt    # _vali_phi_sum
    ga = nt * bid          # _grad_alpha

    d = bid
    while d < num_indptr
        @inbounds beg = indptr[d + Int32(1)]
        @inbounds en = indptr[d + Int32(2)]
        gm = nt * d        # _gamma
        if init_gamma
            j = t
            while j < nt
                @inbounds gamma[gm + j + Int32(1)] = alpha[j + Int32(1)] + Float32((en - beg) ÷ nt)
                j += Int32(BLOCK_DIM)
            end
        end
        JACC.sync_workgroup()

        j = t
        while j < nt
            @inbounds sh[VPS + j + Int32(1)] = 0.0f0
            j += Int32(BLOCK_DIM)
        end

        for it in Int32(0):num_iters - Int32(1)
            k = t
            while k < nt
                @inbounds sh[NG + k + Int32(1)] = 0.0f0
                k += Int32(BLOCK_DIM)
            end
            JACC.sync_workgroup()

            for kk in beg:en - Int32(1)
                @inbounds w = cols[kk + Int32(1)]
                @inbounds v = vali[kk + Int32(1)]
                @inbounds c = counts[kk + Int32(1)]
                last = it + Int32(1) == num_iters
                if !v || last
                    l = t
                    while l < nt
                        @inbounds sh[PHI + l + Int32(1)] = beta[w * nt + l + Int32(1)] * exp(digamma(gamma[gm + l + Int32(1)]))
                        l += Int32(BLOCK_DIM)
                    end
                    JACC.sync_workgroup()

                    phi_sum = reduce_sum(sh, PHI, nt, t)

                    l = t
                    while l < nt
                        @inbounds p = sh[PHI + l + Int32(1)] / phi_sum
                        @inbounds sh[PHI + l + Int32(1)] = p
                        if v
                            @inbounds sh[VPS + l + Int32(1)] += p * c
                        else
                            @inbounds sh[NG + l + Int32(1)] += p * c
                        end
                        l += Int32(BLOCK_DIM)
                    end
                    JACC.sync_workgroup()
                end

                if last
                    if !v
                        if t == Int32(0)
                            while (@inbounds JACC.@atomic :monotonic locks[w + Int32(1)] Cas01() Int32(1)).first != Int32(0)
                            end
                        end
                        JACC.sync_workgroup()
                        l = t
                        while l < nt
                            @inbounds new_beta[w * nt + l + Int32(1)] += sh[PHI + l + Int32(1)] * c
                            l += Int32(BLOCK_DIM)
                        end
                        JACC.sync_workgroup()
                        if t == Int32(0)
                            @inbounds locks[w + Int32(1)] = Int32(0)
                        end
                        JACC.sync_workgroup()
                    end

                    l = t
                    while l < nt
                        @inbounds p = sh[PHI + l + Int32(1)]
                        @inbounds lv = log(max(beta[w * nt + l + Int32(1)], EPS))
                        lv -= log(max(p, EPS))
                        lv *= p
                        @inbounds sh[LOSS + l + Int32(1)] = lv
                        l += Int32(BLOCK_DIM)
                    end
                    JACC.sync_workgroup()
                    loss = reduce_sum(sh, LOSS, nt, t) * c
                    if t == Int32(0)
                        if v
                            @inbounds vali_losses[bid + Int32(1)] += loss
                        else
                            @inbounds train_losses[bid + Int32(1)] += loss
                        end
                    end
                    JACC.sync_workgroup()
                end
                JACC.sync_workgroup()
            end

            k = t
            while k < nt
                @inbounds gamma[gm + k + Int32(1)] = sh[NG + k + Int32(1)] + alpha[k + Int32(1)]
                k += Int32(BLOCK_DIM)
            end
            JACC.sync_workgroup()
        end

        gamma_sum = reduce_sum_g(sh, gamma, gm, nt, t)
        j = t
        while j < nt
            @inbounds e = digamma(gamma[gm + j + Int32(1)]) - digamma(gamma_sum)
            @inbounds grad_alpha[ga + j + Int32(1)] += e
            @inbounds sh[NG + j + Int32(1)] *= e
            @inbounds sh[VPS + j + Int32(1)] *= e
            j += Int32(BLOCK_DIM)
        end

        train_loss = reduce_sum(sh, NG, nt, t)
        vali_loss = reduce_sum(sh, VPS, nt, t)
        if t == Int32(0)
            @inbounds train_losses[bid + Int32(1)] += train_loss
            @inbounds vali_losses[bid + Int32(1)] += vali_loss
        end
        JACC.sync_workgroup()
        d += Int32(BLOCK_CNT)
    end
    return nothing
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    g = CRand(123)
    num_topics = NT
    num_words = 10266
    num_indptr = BLOCK_CNT
    num_iters = Int32(64)

    alpha = Float32[Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) for _ in 1:num_topics]
    beta = Vector{Float32}(undef, num_topics * num_words)
    for i in eachindex(beta)
        beta[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    indptr = zeros(Int32, num_indptr + 1)
    indptr[num_indptr + 1] = num_words - 1
    for i in num_indptr:-1:1
        t = indptr[i + 1] - 1 - (crand(g) % (num_words ÷ num_indptr))
        t < 0 && break
        indptr[i] = t
    end
    num_cols = num_words
    cols = Int32.(0:num_cols - 1)
    counts = fill(0.5f0, num_cols)

    d_alpha = JACC.array(alpha)
    d_beta = JACC.array(beta)
    d_grad_alpha = JACC.zeros(Float32, num_topics * BLOCK_CNT)
    d_new_beta = JACC.zeros(Float32, num_topics * num_words)
    d_locks = JACC.zeros(Int32, num_words)
    d_cols = JACC.array(cols)
    d_indptr = JACC.array(indptr)
    d_counts = JACC.array(counts)
    d_gamma = JACC.array(Float32, num_indptr * num_topics)
    d_train_losses = JACC.zeros(Float32, BLOCK_CNT)
    d_vali_losses = JACC.zeros(Float32, BLOCK_CNT)
    d_vali = JACC.array(fill(false, num_cols))

    tmpl = SharedZeros{Float32,SHM}()
    launch(init_gamma, nind) = JACC.parallel_for(range = BLOCK_CNT * BLOCK_DIM, f = estep_kernel,
        args = (d_cols, d_indptr, d_vali, d_counts, init_gamma, Int32(nind), num_iters,
                d_alpha, d_beta, d_gamma, d_grad_alpha, d_new_beta,
                d_train_losses, d_vali_losses, d_locks, tmpl),
        sync = false, threads = BLOCK_DIM, shmem_size = SHM * sizeof(Float32))

    # JIT warm-up: zero documents, so no buffer changes
    launch(true, 0)
    JACC.synchronize()

    t = elapsed_ns() do
        for i in 0:repeat - 1
            launch(i == 0, num_indptr)
        end
    end
    @printf("Average kernel execution time (training): %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    # validation
    copyto!(d_vali, fill(true, num_cols))
    ig = repeat == 1   # init_gamma keeps the training loop's last value (i == 0)
    t = elapsed_ns() do
        for i in 1:repeat
            launch(ig, num_indptr)
        end
    end
    @printf("Average kernel execution time (validation): %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    vali_losses = Array(d_vali_losses)
    train_losses = Array(d_train_losses)
    total_train = foldl(+, train_losses; init = 0.0f0)
    total_vali = foldl(+, vali_losses; init = 0.0f0)
    @printf("Total train and validate loss: %f %f\n", total_train, total_vali)
end

main(ARGS)
