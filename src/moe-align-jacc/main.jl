# moe-align: vLLM/sglang moe_align_block_size (group token ids by expert,
# pad each expert's count to a multiple of block_size) over token, expert
# and topk counts. The CUDA kernel counts in shared memory and scans with
# cub::BlockScan inside one 1024-thread block (or, for small batches, one
# block with per-thread count rows); here both modes become the same three
# launches: fill + global atomic counts, a per-item prefix over the (<= 128)
# expert counts that also fills expert_ids, and the atomic scatter of token
# ids (which also clears the counts for the next call).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline ceildiv(x, y) = (x + y - Int32(1)) ÷ y

# sorted_token_ids = numel everywhere; count tokens per expert
@inline function fill_count_kernel(i, topk_ids, sorted_ids, counts, numel, num_experts, npad)
    i <= npad && (sorted_ids[i] = numel)
    if i <= numel
        e = topk_ids[i]
        e < num_experts && JACC.@atomic :monotonic counts[e+1] += Int32(1)
    end
end

# CEILDIV(c, block_size) * block_size; each item sums up to 128 of these, and a
# run-time integer division per term made the launch 9 us.
# shortcut: power-of-two block_size only (the benchmark uses 32), checked on the host
@inline padded(c, block_size) = (c + block_size - Int32(1)) & -block_size

# Sum of the padded counts of experts 1..n; 8 loads in flight per step (a
# plain loop waits for each load in turn: 8-34 us per launch)
@inline function prefix_padded(counts, n, block_size)
    s = Int32(0)
    k = 0
    while k < n
        Base.Cartesian.@nexprs 8 j -> c_j = counts[min(k + j, n)]
        Base.Cartesian.@nexprs 8 j -> (k + j <= n && (s += padded(c_j, block_size)))
        k += 8
    end
    return s
end

# cumsum[e] = sum of padded counts of experts < e (exclusive scan, e = 0..E);
# expert e writes its blocks of expert_ids, as in the CUDA kernel; blocks
# past the total get 0 (inactive_expert_id)
@inline function scan_kernel(i, counts, cumsum, expert_ids, total, num_experts, block_size, mblocks)
    if i <= num_experts + 1
        s = prefix_padded(counts, i - 1, block_size)
        cumsum[i] = s
        if i <= num_experts
            e1 = s + padded(counts[i], block_size)
            b = s
            while b < e1
                expert_ids[Core.Intrinsics.sdiv_int(b, block_size)+1] = Int32(i - 1)
                b += block_size
            end
        else
            total[1] = s
        end
    end
    if i <= mblocks
        s = prefix_padded(counts, num_experts, block_size)
        Int32(i - 1) * block_size >= s && (expert_ids[i] = Int32(0))
    end
end

@inline function sort_kernel(i, topk_ids, sorted_ids, cumsum, counts, numel, num_experts)
    if i <= numel
        e = topk_ids[i]
        if e < num_experts
            rank_post_pad = (JACC.@atomic :monotonic cumsum[e+1] += Int32(1)) - Int32(1)
            sorted_ids[rank_post_pad+1] = Int32(i - 1)
        end
    end
    i <= num_experts && (counts[i] = Int32(0))
end

function moe_align_block_size(topk_ids, num_experts, block_size, sorted_ids, expert_ids,
                              total, counts, cumsum, numel, npad)
    @assert ispow2(block_size)
    mblocks = ceildiv(npad, block_size)
    JACC.parallel_for(range = max(npad, numel), f = fill_count_kernel,
        args = (topk_ids, sorted_ids, counts, numel, num_experts, npad), sync = false, shmem_size = 0)
    JACC.parallel_for(range = max(mblocks, num_experts + Int32(1)), f = scan_kernel,
        args = (counts, cumsum, expert_ids, total, num_experts, block_size, mblocks), sync = false, shmem_size = 0)
    JACC.parallel_for(range = max(numel, num_experts), f = sort_kernel,
        args = (topk_ids, sorted_ids, cumsum, counts, numel, num_experts), sync = false, shmem_size = 0)
    JACC.synchronize()
end

function cpp_shuffle!(a, g)
    n = length(a)
    n == 0 && return a
    if typemax(UInt32) ÷ UInt64(n) < UInt64(n)
        for i in 1:n-1
            j = uniform_int(g, 0, i)
            a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        end
        return a
    end
    i = 1  # 0-based index of the next element to swap
    if n % 2 == 0
        j = uniform_int(g, 0, 1)
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        i += 1
    end
    while i != n
        swap_range = i + 1
        x = uniform_int(g, 0, swap_range * (swap_range + 1) - 1)
        j1, j2 = x ÷ (swap_range + 1), x % (swap_range + 1)
        a[i + 1], a[j1 + 1] = a[j1 + 1], a[i + 1]
        i += 1
        a[i + 1], a[j2 + 1] = a[j2 + 1], a[i + 1]
        i += 1
    end
    return a
end

function randperm!(topk_ids, topk, m, n)
    v = collect(Int32(0):Int32(n - 1))
    gen = MT19937(19937)
    for i in 0:m-1
        cpp_shuffle!(v, gen)
        for j in 0:topk-1
            topk_ids[i * topk + j + 1] = v[j+1]
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    tokens = (1, 3, 256, 4096, 8192)
    experts = (32, 128)
    topks = (2, 3, 4)
    block_sizes = (32,)
    pad_sorted_ids = true

    for m in tokens, num_experts in experts, topk in topks
        block_size = Int32(block_sizes[1])
        topk_ids_size = Int32(m * topk)
        h_topk_ids = Vector{Int32}(undef, topk_ids_size)
        randperm!(h_topk_ids, topk, m, num_experts)
        topk_ids = JACC.array(h_topk_ids)

        npad = topk_ids_size + Int32(num_experts) * (block_size - Int32(1))
        pad_sorted_ids && (npad = ceildiv(npad, block_size) * block_size)
        topk_ids_size < num_experts && (npad = min(topk_ids_size * block_size, npad))

        sorted_ids = JACC.array(Int32, npad)
        mblocks = ceildiv(npad, block_size)
        expert_ids = JACC.array(Int32, mblocks)
        num_tokens_post_pad = JACC.array(Int32, 1)
        counts = JACC.zeros(Int32, num_experts)
        cumsum = JACC.array(Int32, num_experts + 1)

        E = Int32(num_experts)
        call() = moe_align_block_size(topk_ids, E, block_size, sorted_ids, expert_ids,
                                      num_tokens_post_pad, counts, cumsum, topk_ids_size, npad)
        call()  # JIT warm-up (the original has none)
        loop() = for _ in 1:repeat
            call()
        end
        time = elapsed_ns(loop)
        @printf("Average execution time of the kernels (tokens %d, topk: %d, expert: %d, block_size %d): %f (us)\n",
                m, topk, num_experts, block_size, Float32(time * 1.0f-3) / repeat)

        actual_num_tokens = Array(num_tokens_post_pad)[1]
        actual_expert_ids = Array(expert_ids)
        actual_sorted_ids = Array(sorted_ids)

        ok = true
        if actual_num_tokens % block_size != 0
            ok = false
            println("Error: num_tokens_post_pad should be divisible by block_size")
        end
        if actual_num_tokens < topk_ids_size
            ok = false
            println("Error: num_tokens_post_pad should be at least total_tokens")
        end
        for i in 1:mblocks
            if actual_expert_ids[i] < 0 || actual_expert_ids[i] >= num_experts
                ok = false
                println("Error: expert_ids should contain valid expert indices")
                break
            end
        end
        ei = 1
        for t in 0:block_size:npad-1
            eid = actual_expert_ids[ei]
            ei += 1
            for b in 0:block_size-1
                v = actual_sorted_ids[t+b+1]
                v == topk_ids_size && continue
                if eid != h_topk_ids[v+1]
                    ok = false
                    break
                end
            end
        end
        println(ok ? "PASS" : "FAIL")

        finalize(topk_ids); finalize(sorted_ids); finalize(expert_ids)
        finalize(num_tokens_post_pad); finalize(counts); finalize(cumsum)
    end
end

main(ARGS)
