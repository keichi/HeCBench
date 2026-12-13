# index-shuffle: MoE routing IndexShuffling (per-token top-k experts, per-expert
# histogram, expert-ordered placement of token indices), fused (one kernel with
# a software grid barrier) or split (histogram, then placement).
# Ported from index-shuffle-cuda (-omp has no fused kernel). CUDA selects each
# token's top-k with a segment of lanes and an XOR shuffle butterfly; here one
# work item scans its token's row serially with the same comparison (highest
# score, ties to the smaller expert), which picks the same experts.
# Usage: julia --project=../jacc-common main.jl tokens experts topk repeat [fused|split]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK = 256  # kBlockSize
# shortcut: cudaDeviceProp::multiProcessorCount is not expressible in JACC; RTX 3060
# value, override with SM_COUNT on another GPU.
const NUM_SMS = parse(Int, get(ENV, "SM_COUNT", "28"))

# std::shuffle (libstdc++) with std::mt19937 (from src/segment-reduce2-jacc)
function cpp_shuffle!(a, g)
    n = length(a)
    n == 0 && return a
    if typemax(UInt32) ÷ UInt64(n) < UInt64(n)
        for i in 1:n-1
            j = uniform_int(g, 0, i)
            a[i+1], a[j+1] = a[j+1], a[i+1]
        end
        return a
    end
    i = 1
    if n % 2 == 0
        j = uniform_int(g, 0, 1)
        a[i+1], a[j+1] = a[j+1], a[i+1]
        i += 1
    end
    while i != n
        swap_range = i + 1
        x = uniform_int(g, 0, swap_range * (swap_range + 1) - 1)
        j1, j2 = x ÷ (swap_range + 1), x % (swap_range + 1)
        a[i+1], a[j1+1] = a[j1+1], a[i+1]
        i += 1
        a[i+1], a[j2+1] = a[j2+1], a[i+1]
        i += 1
    end
    return a
end

function make_routing_scores(num_tokens, num_experts)
    scores = Vector{Float32}(undef, num_tokens * num_experts)
    gen = MT19937(19937)
    row = Vector{Float32}(undef, num_experts)
    for t in 0:num_tokens-1
        for e in 0:num_experts-1
            row[e+1] = Float32(e)
        end
        cpp_shuffle!(row, gen)
        for e in 0:num_experts-1
            scores[t*num_experts+e+1] = row[e+1] + 0.01f0 * Float32(t)
        end
    end
    return scores
end

# The token's top-k experts in selection order. select_topk_segment picks, K
# times, the best remaining expert by (higher score, then smaller index), a
# strict total order; one pass keeping the K best in that order, sorted,
# gives the same list while reading the row once.
@inline better(s1, e1, s2, e2) = s1 > s2 || (s1 == s2 && e1 < e2)
@inline function select_topk(scores, row0::Int32, ::Val{E}, ::Val{K}) where {E,K}
    bs = ntuple(_ -> -Inf32, Val(K))
    be = ntuple(_ -> typemax(Int32), Val(K))
    # rows are E floats (E % 4 == 0): read them as 16-byte vectors
    for q in Int32(0):Int32(E ÷ 4 - 1)
        @inbounds v4 = scores[(row0 >> 2)+q+Int32(1)]
        for c in 1:4
        e = q * Int32(4) + Int32(c - 1)
        s = v4[c].value
        if better(s, e, bs[K], be[K])
            # insert (s, e) into the sorted list, dropping the last entry
            ins = true
            nbs = bs
            nbe = be
            for p in 1:K
                if ins && better(s, e, bs[p], be[p])
                    nbs = Base.setindex(nbs, s, p)
                    nbe = Base.setindex(nbe, e, p)
                    ins = false
                elseif !ins
                    nbs = Base.setindex(nbs, bs[p-1], p)
                    nbe = Base.setindex(nbe, be[p-1], p)
                end
            end
            bs = nbs
            be = nbe
        end
        end
    end
    return be
end

# Fused kernel: one 256-item block per CTA of the original's cooperative grid.
# counts = [E histogram bins, grid check-in, num_selected_tokens]
function fused_kernel(i, ::Val{E}, ::Val{K}, scores, nt::Int32, ntpc::Int32,
                      buf_e, buf_t, counts, sh_e, sh_t) where {E,K}
    cums = shared_inline(SharedZeros{Int32,E}())
    i0 = (i - 1) % Int32
    tidx = i0 & Int32(BLOCK - 1)
    bidx = i0 >> 8
    range_begin = min(bidx * ntpc, nt)
    range_end = min(bidx * ntpc + ntpc, nt)

    token = range_begin + tidx
    while token < range_end
        picked = select_topk(scores, token * Int32(E), Val(E), Val(K))
        for k in 1:K
            expert = picked[k]
            slot = token * Int32(K) + Int32(k)
            @inbounds buf_e[slot] = expert
            rank = (@inbounds JACC.@atomic :monotonic counts[expert+Int32(1)] + Int32(1)).first
            @inbounds buf_t[slot] = rank
        end
        token += Int32(BLOCK)
    end

    # software grid barrier: thread 0 checks the block's tokens in and spins
    JACC.sync_workgroup()
    if tidx == 0
        @inbounds JACC.@atomic :release counts[E+1] += range_end - range_begin
        processed = @inbounds JACC.@atomic :acquire counts[E+1]
        while processed != nt
            processed = @inbounds JACC.@atomic :acquire counts[E+1]
        end
    end
    JACC.sync_workgroup()

    j = tidx
    while j < Int32(E)
        @inbounds cums[j+1] = counts[j+1]
        j += Int32(BLOCK)
    end
    JACC.sync_workgroup()
    if tidx == 0
        for e in 2:E
            @inbounds cums[e] += cums[e-1]
        end
    end
    JACC.sync_workgroup()

    # expert range is [0, E): prefix(0) = 0
    token = range_begin + tidx
    while token < range_end
        for k in 1:K
            slot = token * Int32(K) + Int32(k)
            @inbounds expert = buf_e[slot]
            @inbounds rank = buf_t[slot]
            @inbounds out = (expert == 0 ? Int32(0) : cums[expert]) + rank
            @inbounds sh_e[out+1] = expert
            @inbounds sh_t[out+1] = token
        end
        token += Int32(BLOCK)
    end
    if tidx == 0 && bidx == 0
        @inbounds counts[E+2] = cums[E]
    end
    return nothing
end

# Split path, histogram: one work item per token
function hist_kernel(i, ::Val{E}, ::Val{K}, scores, counts, chosen) where {E,K}
    token = (i - 1) % Int32
    picked = select_topk(scores, token * Int32(E), Val(E), Val(K))
    for k in 1:K
        @inbounds chosen[token*Int32(K)+Int32(k)] = picked[k]
        @inbounds JACC.@atomic :monotonic counts[picked[k]+Int32(1)] += Int32(1)
    end
    return nothing
end

# Split path, placement: each 256-item block scans the histogram in shared memory
function place_kernel(i, ::Val{E}, ::Val{K}, chosen, counts, pos_off::Int32,
                      sh_e, sh_t, nt::Int32) where {E,K}
    offs = shared_inline(SharedZeros{Int32,E}())
    i0 = (i - 1) % Int32
    tidx = i0 & Int32(BLOCK - 1)
    if tidx < Int32(E)
        @inbounds offs[tidx+1] = counts[tidx+1]
    end
    JACC.sync_workgroup()
    if tidx == 0
        sum = Int32(0)
        for e in 1:E
            @inbounds c = offs[e]
            @inbounds offs[e] = sum
            sum += c
        end
        if i0 >> 8 == 0
            @inbounds counts[E+2] = sum
        end
    end
    JACC.sync_workgroup()
    if i0 < nt * Int32(K)
        token = i0 ÷ Int32(K)
        @inbounds expert = chosen[i0+1]
        rank = (@inbounds JACC.@atomic :monotonic counts[pos_off+expert+Int32(1)] + Int32(1)).first
        @inbounds out = offs[expert+1] + rank
        @inbounds sh_e[out+1] = expert
        @inbounds sh_t[out+1] = token
    end
    return nothing
end

zero_kernel(i, a) = (@inbounds a[i] = Int32(0); nothing)

# ---- reference.h ----
function select_topk_experts(scores, num_tokens, num_experts, top_k)
    chosen = fill(-1, num_tokens * top_k)
    for t in 0:num_tokens-1
        row = t * num_experts
        for k in 0:top_k-1
            best_e = -1
            best_s = -Inf32
            for e in 0:num_experts-1
                already = false
                for p in 0:k-1
                    if chosen[t*top_k+p+1] == e
                        already = true
                        break
                    end
                end
                already && continue
                s = scores[row+e+1]
                if s > best_s || (s == best_s && (best_e < 0 || e < best_e))
                    best_s = s
                    best_e = e
                end
            end
            chosen[t*top_k+k+1] = best_e
        end
    end
    return chosen
end

function verify_index_shuffling(scores, num_tokens, num_experts, top_k, counts, sh_e, sh_t)
    chosen = select_topk_experts(scores, num_tokens, num_experts, top_k)
    expected = zeros(Int, num_experts)
    for i in 1:num_tokens*top_k
        expected[chosen[i]+1] += 1
    end
    for e in 0:num_experts-1
        if counts[e+1] != expected[e+1]
            @printf("FAIL: token_count[%d]=%d expected %d\n", e, counts[e+1], expected[e+1])
            return 1
        end
    end
    total = num_tokens * top_k
    if counts[num_experts+2] != total
        @printf("FAIL: num_selected_tokens=%d expected %d\n", counts[num_experts+2], total)
        return 1
    end
    offset = 0
    for e in 0:num_experts-1
        for i in 0:expected[e+1]-1
            if sh_e[offset+i+1] != e
                @printf("FAIL: shuffled_expert_indices[%d]=%d expected %d\n", offset + i, sh_e[offset+i+1], e)
                return 1
            end
        end
        offset += expected[e+1]
    end
    seen = zeros(Int, total)
    for i in 0:total-1
        token = sh_t[i+1]
        expert = sh_e[i+1]
        if token < 0 || token >= num_tokens
            @printf("FAIL: shuffled_token_indices[%d]=%d out of range\n", i, token)
            return 1
        end
        slot = -1
        for k in 0:top_k-1
            if chosen[token*top_k+k+1] == expert
                slot = k
                break
            end
        end
        if slot < 0
            @printf("FAIL: token %d at pos %d has expert %d not in its top-%d\n", token, i, expert, top_k)
            return 1
        end
        key = token * top_k + slot
        if seen[key+1] != 0
            @printf("FAIL: duplicate placement for token %d expert-slot %d\n", token, slot)
            return 1
        end
        seen[key+1] = 1
    end
    for i in 0:total-1
        if seen[i+1] == 0
            @printf("FAIL: missing placement for flattened index %d\n", i)
            return 1
        end
    end
    return 0
end

function run_case(::Val{E}, ::Val{K}, num_tokens::Int, repeat::Int, split::Bool) where {E,K}
    total = num_tokens * K
    h_scores = make_routing_scores(num_tokens, E)
    d_scores = reinterpret(NTuple{4,VecElement{Float32}}, JACC.array(h_scores))
    d_counts = JACC.array(Int32, 2E + 2)      # counts, then positions
    d_sh_e = JACC.array(Int32, total)
    d_sh_t = JACC.array(Int32, total)
    d_buf_e = JACC.array(Int32, total)
    d_buf_t = JACC.array(Int32, total)
    reset_len = E + 2 + (split ? E : 0)
    nt = Int32(num_tokens)

    # launch configuration of launch_index_shuffling / _split (warp size 32)
    width = min(E, 32)
    tokens_per_step = BLOCK ÷ width
    num_ctas = min(cld(num_tokens, tokens_per_step), max(NUM_SMS, 1))
    ntpc = Int32(cld(num_tokens, num_ctas))
    place_blocks = cld(total, BLOCK)

    function launch()
        JACC.parallel_for(range = reset_len, f = zero_kernel, args = (d_counts,),
                          sync = false, shmem_size = 0)
        if split
            JACC.parallel_for(range = num_tokens, f = hist_kernel,
                              args = (Val(E), Val(K), d_scores, d_counts, d_buf_e),
                              sync = false, shmem_size = 0, threads = BLOCK)
            JACC.parallel_for(range = place_blocks * BLOCK, f = place_kernel,
                              args = (Val(E), Val(K), d_buf_e, d_counts, Int32(E + 2),
                                      d_sh_e, d_sh_t, nt),
                              sync = false, shmem_size = E * sizeof(Int32), threads = BLOCK)
        else
            # all num_ctas (<= SM count) blocks are resident, as the cooperative launch ensures
            JACC.parallel_for(range = num_ctas * BLOCK, f = fused_kernel,
                              args = (Val(E), Val(K), d_scores, nt, ntpc, d_buf_e, d_buf_t,
                                      d_counts, d_sh_e, d_sh_t),
                              sync = false, shmem_size = E * sizeof(Int32), threads = BLOCK)
        end
    end

    launch()
    h_counts = Array(d_counts)[1:E+2]
    h_sh_e = Array(d_sh_e)
    h_sh_t = Array(d_sh_t)
    err = verify_index_shuffling(h_scores, num_tokens, E, K, h_counts, h_sh_e, h_sh_t)
    println(err != 0 ? "FAIL" : "PASS")
    err != 0 && exit(1)

    for _ in 1:100   # warmup
        launch()
    end
    ns = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of the index shuffle kernel (tokens %d, experts %d, topk %d, %s): %f (us)\n",
            num_tokens, E, K, split ? "split" : "fused", (ns * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 4 && length(args) != 5
        @printf("Usage: %s <number of tokens> <number of experts> <top K> <repeat> [fused|split]\n", PROGRAM_FILE)
        println("  experts must be 16, 32, or 128; top K must be 1, 2, or 4")
        println("  fused (default) is one cooperative kernel; split is histogram then placement")
        exit(1)
    end
    num_tokens = Int(parse(Int32, args[1]))
    num_experts = Int(parse(Int32, args[2]))
    top_k = Int(parse(Int32, args[3]))
    repeat = Int(parse(Int32, args[4]))
    split = false
    if length(args) == 5
        if args[5] == "split"
            split = true
        elseif args[5] != "fused"
            println("implementation must be fused or split")
            exit(1)
        end
    end
    valid = num_tokens > 0 && num_experts in (16, 32, 128) && top_k in (1, 2, 4) &&
            num_tokens <= typemax(Int32) ÷ num_experts && num_tokens <= typemax(Int32) ÷ top_k
    if repeat <= 0 || !valid
        println("tokens and repeat must be positive; experts must be 16, 32, or 128; " *
                "top K must be 1, 2, or 4; shape products must fit int")
        exit(1)
    end
    run_case(Val(num_experts), Val(top_k), num_tokens, repeat, split)
end

main(ARGS)
