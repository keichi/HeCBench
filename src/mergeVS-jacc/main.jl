# mergeVS: convert vertical/slash sparse-attention indexes into block offsets and
# column indexes (MInference, mergehead variant with per-head NNZ_V/NNZ_S).
# Ported from mergeVS-cuda. Usage: julia main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N_THREADS = 64

@inline function save_blocks(block_offset, base::Int64, range_start::Int64, range_end::Int64,
                             block_size::Int64, input_block_count::Int64, kv_seqlen::Int64)
    range_start >= kv_seqlen && return input_block_count
    range_end > kv_seqlen && (range_end = kv_seqlen)
    current_block_count = input_block_count
    idx = range_start
    while idx < range_end
        @inbounds block_offset[base + current_block_count + 1] = idx % Int32
        current_block_count += 1
        idx += block_size
    end
    return current_block_count
end

# One work item per (batch, head, row block); rows vary fastest (threadIdx.x).
@inline function convert_kernel(i, q_seqlens, kv_seqlens, vertical_indexes, slash_indexes,
                                per_head_vertical_topkv, per_head_slash_topkv,
                                block_count, block_offset, column_count, column_index,
                                N_HEADS::Int64, N_ROWS::Int64, BLOCK_SIZE_M::Int64, BLOCK_SIZE_N::Int64,
                                MAX_NNZ_V::Int64, MAX_NNZ_S::Int64, causal::Bool)
    t = (i - 1) % Int32
    rest, m32 = divrem(t, N_ROWS % Int32)
    batch32, head32 = divrem(rest, N_HEADS % Int32)
    block_idx_m = Int64(m32)
    head_idx = Int64(head32)
    batch_idx = Int64(batch32)

    @inbounds begin
        q_seqlen = Int64(q_seqlens[batch_idx + 1])
        kv_seqlen = Int64(kv_seqlens[batch_idx + 1])
        start_m = block_idx_m * BLOCK_SIZE_M
        start_m >= q_seqlen && return nothing
        end_m = start_m + BLOCK_SIZE_M
        vbase = (batch_idx * N_HEADS + head_idx) * MAX_NNZ_V
        sbase = (batch_idx * N_HEADS + head_idx) * MAX_NNZ_S
        row_offset = (batch_idx * N_HEADS + head_idx) * N_ROWS + block_idx_m
        boff = row_offset * MAX_NNZ_S
        cidx = row_offset * MAX_NNZ_V

        NNZ_S = Int64(per_head_slash_topkv[head_idx + 1])
        NNZ_V = Int64(per_head_vertical_topkv[head_idx + 1])

        has_slash = true
        tmp_col_cnt = Int64(0)
        tmp_blk_cnt = Int64(0)
        s = Int64(0)
        v = Int64(0)
        v_idx = Int64(vertical_indexes[vbase + v + 1]); v += 1
        s_idx = Int64(slash_indexes[sbase + s + 1]); s += 1
        if causal
            while s_idx >= end_m + (kv_seqlen - q_seqlen) && s < NNZ_S
                s_idx = Int64(slash_indexes[sbase + s + 1]); s += 1
            end
            s_idx > end_m + (kv_seqlen - q_seqlen) && (has_slash = false)
            s_idx = max((kv_seqlen - q_seqlen) + end_m - s_idx, BLOCK_SIZE_M)
        else
            while s_idx >= end_m + kv_seqlen && s < NNZ_S
                s_idx = Int64(slash_indexes[sbase + s + 1]); s += 1
            end
            s_idx > end_m + kv_seqlen && (has_slash = false)
            s_idx = max(kv_seqlen + end_m - s_idx, BLOCK_SIZE_M)
        end

        range_start = s_idx - BLOCK_SIZE_M
        range_end = s_idx
        if !has_slash
            if causal
                range_start = (kv_seqlen - q_seqlen) + end_m
                range_end = (kv_seqlen - q_seqlen) + end_m + BLOCK_SIZE_N
            else
                range_start = kv_seqlen
                range_end = kv_seqlen + BLOCK_SIZE_N
            end
        end

        slash_finished = false
        while true
            if v_idx < range_end
                if v_idx < range_start
                    column_index[cidx + tmp_col_cnt + 1] = v_idx % Int32
                    tmp_col_cnt += 1
                end
                if v < NNZ_V
                    v_idx = Int64(vertical_indexes[vbase + v + 1]); v += 1
                else
                    v_idx = causal ? end_m + BLOCK_SIZE_N + (kv_seqlen - q_seqlen) : end_m + BLOCK_SIZE_N + kv_seqlen
                end
            else
                if (s < NNZ_S && causal) || (s < NNZ_S && !causal && slash_indexes[sbase + s + 1] >= start_m)
                    sv = Int64(slash_indexes[sbase + s + 1]); s += 1
                    s_idx = causal ? max((kv_seqlen - q_seqlen) + end_m - sv, BLOCK_SIZE_M) :
                                     max(kv_seqlen + end_m - sv, BLOCK_SIZE_M)
                else
                    if v == NNZ_V || (v_idx > range_start && causal)
                        # add the last vertical if no more slash
                        if v == NNZ_V && !causal && v_idx < kv_seqlen
                            column_index[cidx + tmp_col_cnt + 1] = v_idx % Int32
                            tmp_col_cnt += 1
                        end
                        tmp_blk_cnt = save_blocks(block_offset, boff, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                        break
                    else
                        if causal
                            range_start = (kv_seqlen - q_seqlen) + end_m
                            range_end = (kv_seqlen - q_seqlen) + end_m + BLOCK_SIZE_N
                        else
                            tmp_blk_cnt = save_blocks(block_offset, boff, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                            range_start = kv_seqlen
                            range_end = kv_seqlen + BLOCK_SIZE_N
                        end
                        slash_finished = true
                    end
                end
                if !slash_finished
                    if s_idx > range_end + BLOCK_SIZE_M
                        tmp_blk_cnt = save_blocks(block_offset, boff, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                        range_start = s_idx - BLOCK_SIZE_M
                        range_end = s_idx
                    elseif s_idx > range_end
                        range_end += BLOCK_SIZE_M
                    end
                end
            end
        end

        block_count[row_offset + 1] = tmp_blk_cnt % Int32
        column_count[row_offset + 1] = tmp_col_cnt % Int32
    end
    return nothing
end

function save_blocks_ref(block_offset, base, range_start, range_end, block_size, input_block_count, kv_seqlen)
    range_start >= kv_seqlen && return input_block_count
    range_end > kv_seqlen && (range_end = kv_seqlen)
    current_block_count = input_block_count
    idx = range_start
    while idx < range_end
        block_offset[base + current_block_count + 1] = idx % Int32
        current_block_count += 1
        idx += block_size
    end
    return current_block_count
end

# reference.h as is; note its non-causal path has no initial slash-skipping loop
function reference(q_seqlens, kv_seqlens, vertical_indexes, slash_indexes, per_head_vertical_topkv,
                   per_head_slash_topkv, block_count, block_offset, column_count, column_index,
                   BATCH::Int64, N_HEADS::Int64, N_ROWS::Int64, BLOCK_SIZE_M::Int64, BLOCK_SIZE_N::Int64,
                   MAX_NNZ_V::Int64, MAX_NNZ_S::Int64, causal::Bool)
    Threads.@threads for bh in 0:(BATCH * N_HEADS - 1)
        b, h = divrem(bh, N_HEADS)
        q_seqlen = Int64(q_seqlens[b + 1])
        kv_seqlen = Int64(kv_seqlens[b + 1])
        NNZ_V = Int64(per_head_vertical_topkv[h + 1])
        NNZ_S = Int64(per_head_slash_topkv[h + 1])
        v_base = (b * N_HEADS + h) * MAX_NNZ_V
        s_base = (b * N_HEADS + h) * MAX_NNZ_S
        vb(k) = Int64(vertical_indexes[v_base + k + 1])
        sb(k) = Int64(slash_indexes[s_base + k + 1])
        for block_idx_m in 0:(N_ROWS - 1)
            start_m = block_idx_m * BLOCK_SIZE_M
            start_m >= q_seqlen && break
            end_m = start_m + BLOCK_SIZE_M
            row_offset = (b * N_HEADS + h) * N_ROWS + block_idx_m
            block_offset_ptr = row_offset * MAX_NNZ_S
            column_index_ptr = row_offset * MAX_NNZ_V

            has_slash = true
            tmp_col_cnt = 0
            tmp_blk_cnt = 0
            s = 0
            v = 0
            v_idx = vb(v); v += 1
            s_idx = sb(s); s += 1
            if causal
                while s_idx >= end_m + (kv_seqlen - q_seqlen) && s < NNZ_S
                    s_idx = sb(s); s += 1
                end
                s_idx > end_m + (kv_seqlen - q_seqlen) && (has_slash = false)
                s_idx = max((kv_seqlen - q_seqlen) + end_m - s_idx, BLOCK_SIZE_M)
            else
                s_idx > end_m + kv_seqlen && (has_slash = false)
                s_idx = max(kv_seqlen + end_m - s_idx, BLOCK_SIZE_M)
            end

            range_start = s_idx - BLOCK_SIZE_M
            range_end = s_idx
            if !has_slash
                if causal
                    range_start = (kv_seqlen - q_seqlen) + end_m
                    range_end = range_start + BLOCK_SIZE_N
                else
                    range_start = kv_seqlen
                    range_end = kv_seqlen + BLOCK_SIZE_N
                end
            end

            slash_finished = false
            while true
                if v_idx < range_end
                    if v_idx < range_start
                        column_index[column_index_ptr + tmp_col_cnt + 1] = v_idx % Int32
                        tmp_col_cnt += 1
                    end
                    if v < NNZ_V
                        v_idx = vb(v); v += 1
                    else
                        v_idx = causal ? end_m + BLOCK_SIZE_N + (kv_seqlen - q_seqlen) : end_m + BLOCK_SIZE_N + kv_seqlen
                    end
                else
                    if (s < NNZ_S && causal) || (s < NNZ_S && !causal && sb(s) >= start_m)
                        if causal
                            s_idx = max((kv_seqlen - q_seqlen) + end_m - sb(s), BLOCK_SIZE_M); s += 1
                        else
                            s_idx = max(kv_seqlen + end_m - sb(s), BLOCK_SIZE_M); s += 1
                        end
                    else
                        if v == NNZ_V || (v_idx > range_start && causal)
                            if v == NNZ_V && !causal && v_idx < kv_seqlen
                                column_index[column_index_ptr + tmp_col_cnt + 1] = v_idx % Int32
                                tmp_col_cnt += 1
                            end
                            tmp_blk_cnt = save_blocks_ref(block_offset, block_offset_ptr, range_start, range_end,
                                                          BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                            break
                        else
                            if causal
                                range_start = (kv_seqlen - q_seqlen) + end_m
                                range_end = range_start + BLOCK_SIZE_N
                            else
                                tmp_blk_cnt = save_blocks_ref(block_offset, block_offset_ptr, range_start, range_end,
                                                              BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                                range_start = kv_seqlen
                                range_end = kv_seqlen + BLOCK_SIZE_N
                            end
                            slash_finished = true
                        end
                    end
                    if !slash_finished
                        if s_idx > range_end + BLOCK_SIZE_M
                            tmp_blk_cnt = save_blocks_ref(block_offset, block_offset_ptr, range_start, range_end,
                                                          BLOCK_SIZE_N, tmp_blk_cnt, kv_seqlen)
                            range_start = s_idx - BLOCK_SIZE_M
                            range_end = s_idx
                        elseif s_idx > range_end
                            range_end += BLOCK_SIZE_M
                        end
                    end
                end
            end
            block_count[row_offset + 1] = tmp_blk_cnt % Int32
            column_count[row_offset + 1] = tmp_col_cnt % Int32
        end
    end
end

function init_input(h_vidx, h_sidx, h_vcnt, h_scnt, BATCH, N_HEADS, NNZ_V, NNZ_S, num_cols, num_rows;
                    n_sinks = 2, window_diags = 4)
    eff_v = n_sinks < NNZ_V ? n_sinks : NNZ_V
    eff_s = window_diags < NNZ_S ? window_diags : NNZ_S
    for b in 0:(BATCH - 1), h in 0:(N_HEADS - 1)
        base_v = (b * N_HEADS + h) * NNZ_V
        base_s = (b * N_HEADS + h) * NNZ_S
        for i in 0:(eff_v - 1)
            h_vidx[base_v + i + 1] = i
        end
        for i in 0:(eff_s - 1)
            h_sidx[base_s + i + 1] = num_rows - 1 + i
        end
    end
    for h in 0:(N_HEADS - 1)
        h_vcnt[h + 1] = eff_v
        h_scnt[h + 1] = eff_s
    end
end

const cases = [
    (1, 8, 16, 16, 4096, 64, "case1"),
    (1, 32, 32, 32, 131072, 128, "case2"),
    (4, 64, 64, 64, 16384, 64, "case3"),
    (8, 32, 64, 64, 32768, 64, "case4"),
    (16, 64, 256, 256, 65536, 64, "case5"),
]

function launch(args, n)
    JACC.parallel_for(range = n, f = convert_kernel, args = args, sync = false, threads = N_THREADS, shmem_size = 0)
end

function run_test(repeat, causal, cfg)
    BATCH, N_HEADS, NNZ_V, NNZ_S, context_size, block_size_M, _ = cfg
    block_size_N = block_size_M
    @printf("batch %4d, #heads %3d, nnz_v %3d, nnz_s %3d, context size %6d, block size %3d, causal %d\n",
            BATCH, N_HEADS, NNZ_V, NNZ_S, context_size, block_size_M, causal)
    num_rows = (context_size + block_size_M - 1) ÷ block_size_M
    num_cols = (context_size + block_size_N - 1) ÷ block_size_N

    g = CRand(131072)
    h_q = zeros(Int32, BATCH)
    for i in 1:BATCH
        h_q[i] = (1 + crand(g) % (context_size ÷ block_size_M)) * block_size_M
    end
    h_kv = copy(h_q)

    # zeros: the original leaves the index buffers past the per-head counts uninitialized (never read)
    h_vidx = zeros(Int32, BATCH * N_HEADS * NNZ_V)
    h_sidx = zeros(Int32, BATCH * N_HEADS * NNZ_S)
    h_vcnt = zeros(Int32, N_HEADS)
    h_scnt = zeros(Int32, N_HEADS)
    init_input(h_vidx, h_sidx, h_vcnt, h_scnt, BATCH, N_HEADS, NNZ_V, NNZ_S, num_cols, num_rows)

    n_scalar = BATCH * N_HEADS * num_rows
    n_offset = BATCH * N_HEADS * num_rows * NNZ_S
    n_index = BATCH * N_HEADS * num_rows * NNZ_V

    r_col_cnt = zeros(Int32, n_scalar)
    r_blk_cnt = zeros(Int32, n_scalar)
    r_col_idx = zeros(Int32, n_index)
    r_blk_off = zeros(Int32, n_offset)
    reference(h_q, h_kv, h_vidx, h_sidx, h_vcnt, h_scnt, r_blk_cnt, r_blk_off, r_col_cnt, r_col_idx,
              Int64(BATCH), Int64(N_HEADS), Int64(num_rows), Int64(block_size_M), Int64(block_size_N),
              Int64(NNZ_V), Int64(NNZ_S), causal)

    d_q = JACC.array(h_q); d_kv = JACC.array(h_kv)
    d_vidx = JACC.array(h_vidx); d_sidx = JACC.array(h_sidx)
    d_vcnt = JACC.array(h_vcnt); d_scnt = JACC.array(h_scnt)
    block_count = JACC.zeros(Int32, n_scalar)
    column_count = JACC.zeros(Int32, n_scalar)
    block_offset = JACC.zeros(Int32, n_offset)
    column_index = JACC.zeros(Int32, n_index)

    args = (d_q, d_kv, d_vidx, d_sidx, d_vcnt, d_scnt, block_count, block_offset, column_count, column_index,
            Int64(N_HEADS), Int64(num_rows), Int64(block_size_M), Int64(block_size_N),
            Int64(NNZ_V), Int64(NNZ_S), causal)
    n = BATCH * N_HEADS * num_rows
    launch(args, n)  # untimed JIT warm-up; the kernel's output does not depend on repetitions

    time = elapsed_ns() do
        for _ in 1:repeat
            launch(args, n)
        end
    end
    @printf("Average execution time of the kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

    status = Array(column_count) == r_col_cnt && Array(block_count) == r_blk_cnt &&
             Array(column_index) == r_col_idx && Array(block_offset) == r_blk_off
    println(status ? "PASS" : "FAIL")

    for a in (d_q, d_kv, d_vidx, d_sidx, d_vcnt, d_scnt, block_count, column_count, block_offset, column_index)
        finalize(a)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    for i in 1:5
        run_test(repeat, true, cases[i])
        run_test(repeat, false, cases[i])
    end
    println("----- warmup done -----")
    for i in 1:5
        run_test(repeat, true, cases[i])
        run_test(repeat, false, cases[i])
    end
end

main(ARGS)
