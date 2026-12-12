# ans: MULTIANS massively parallel tANS decoding (phase 1 intra-sequence sync,
# phase 2 inter-sequence sync, phase 3 prefix sum on the host, phase 4 decode),
# with the host table generator and single-state tANS encoder for test data.
# Ported from ans-cuda (-omp is the same design). Usage:
#   julia --project=../jacc-common main.jl <size of input in megabytes>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_SYMBOLS = 256
const NUM_STATES = 1024
const SEED = 5
const SUBSEQUENCE_SIZE = UInt32(4)
const THREADS_PER_BLOCK = 128
const MAX_CODEWORD_LENGTH = 11
const BITS_IN_UNIT = UInt32(32)

cexp(x::Float64) = ccall((:exp, "libm.so.6"), Float64, (Float64,), x)

# std::uniform_real_distribution<double>(0, 1) with mt19937 (two draws)
function uniform_double(g::MT19937)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return u
end

# ---------------------------------------------------------------- host side

# HeCBenchJACC's MT19937 draw without bounds checks and mod1 in the twist (same
# sequence; generate_test_data's 21M draws per table dominate the timed loop)
function mt_next!(g::MT19937)
    mt = g.mt
    @inbounds if g.idx > 624
        for i in 1:624
            y = (mt[i] & 0x80000000) | (mt[i == 624 ? 1 : i + 1] & 0x7fffffff)
            j = i + 397
            v = mt[j > 624 ? j - 624 : j] ⊻ (y >> 1)
            mt[i] = isodd(y) ? v ⊻ 0x9908b0df : v
        end
        g.idx = 1
    end
    y = @inbounds mt[g.idx]
    g.idx += 1
    y ⊻= y >> 11
    y ⊻= (y << 7) & 0x9d2c5680
    y ⊻= (y << 15) & 0xefc60000
    return y ⊻ (y >> 18)
end

# HeCBenchJACC's uniform_int(::MT19937, 0, b) (libstdc++ Lemire) on mt_next!
@inline function uniform_int_fast(g::MT19937, b::Integer)
    range = UInt32(b + 1)
    product = UInt64(mt_next!(g)) * range
    low = product % UInt32
    if low < range
        threshold = (-range) % range
        while low < threshold
            product = UInt64(mt_next!(g)) * range
            low = product % UInt32
        end
    end
    return Int(product >> 32)
end

# ANSTableGenerator::generate_distribution: (prob_ans, distr)
function generate_distribution(seed, n, N, fun)
    engine = MT19937(seed)
    prob = [fun(Float64(i)) for i in 0:n-1]
    prob = [x < 0.001 ? x + 0.001 : x for x in prob]
    s = 0.0f0                          # std::accumulate(..., 0.0f): float accumulator
    for x in prob
        s = Float32(Float64(s) + x)
    end
    prob ./= Float64(s)
    distr = [unsafe_trunc(UInt64, ceil(x * N)) for x in prob]
    acc = Int32(0)                     # std::accumulate(..., 0): int accumulator
    for d in distr
        acc = (UInt64(reinterpret(UInt32, acc)) + d) % Int32
    end
    del = UInt64(Int64(acc)) - UInt64(N)
    while del > 0
        idx = unsafe_trunc(UInt64, floor(uniform_double(engine) * n))
        uniform_double(engine)
        while distr[idx+1] == 1
            idx = unsafe_trunc(UInt64, floor(uniform_double(engine) * n))
            uniform_double(engine)
        end
        distr[idx+1] -= 1
        del -= 1
    end
    return [Float64(x) / N for x in distr], distr
end

# ANSTableGenerator::generate_test_data (buffer of size + 8)
function generate_test_data(distr, size, num_states, seed)
    buffer = zeros(UInt8, size + 8)
    symbols = Vector{UInt8}(undef, num_states)
    index = 1
    for i in eachindex(distr), _ in 1:distr[i]
        symbols[index] = (i - 1) % UInt8
        index += 1
    end
    engine = MT19937(seed)
    for i in 1:size
        @inbounds buffer[i] = symbols[uniform_int_fast(engine, num_states - 1) + 1]
        uniform_int_fast(engine, num_states - 1)
    end
    return buffer
end

# ANSTableGenerator::generate_table (symbols == nullptr) followed by
# generate_encoder_table: per symbol and state (next_state, code_sequence, code_length)
function generate_table(P_s, L_s, num_symbols, num_states)
    next_state = zeros(UInt32, num_states, num_symbols)
    code_seq = zeros(UInt32, num_states, num_symbols)
    code_len = zeros(UInt32, num_states, num_symbols)
    qp = [0.5 / P_s[i] for i in 1:num_symbols]
    X_s = [UInt32(L_s[i]) for i in 1:num_symbols]
    pre_s = zeros(Int, 2 * num_states)
    pre_x = zeros(UInt32, 2 * num_states)
    for i in num_states:2*num_states-1
        idx = 1                        # std::min_element: first minimum
        for k in 2:num_symbols
            qp[k] < qp[idx] && (idx = k)
        end
        qp[idx] = qp[idx] + (1 / P_s[idx])
        pre_s[i+1] = idx
        pre_x[i+1] = X_s[idx]
        X_s[idx] += UInt32(1)
    end
    N2 = UInt32(2 * num_states)
    for i in UInt32(num_states):N2-UInt32(1)
        symbol = pre_s[i+1]
        slide = pre_x[i+1]
        shift = UInt32(0)
        while slide < N2
            for rem in UInt32(0):(UInt32(1) << shift)-UInt32(1)
                if num_states <= slide + rem && slide + rem < N2
                    idx2 = slide + rem - num_states
                    next_state[idx2+1, symbol] = i
                    code_seq[idx2+1, symbol] = rem
                    code_len[idx2+1, symbol] = shift
                end
            end
            shift += UInt32(1)
            slide *= UInt32(2)
        end
    end
    return next_state, code_seq, code_len
end

# ANSTableGenerator::get_decoder_table: CUHDCodetableItem
# {uint16 next_state, uint8 symbol, uint8 min_num_bits} packed little-endian into a uint32
function get_decoder_table(next_state, code_len, num_symbols, num_states)
    tab = zeros(UInt32, num_states)
    for i in 1:num_symbols, j in 0:num_states-1
        prev = next_state[j+1, i] - UInt32(num_states)
        len = code_len[j+1, i]
        ns = ((UInt32(num_states) + UInt32(j)) >> len) % UInt16
        old_bits = (tab[prev+1] >> 24) % UInt8
        bits = old_bits == 0 && len > 0 ? len % UInt8 : old_bits
        tab[prev+1] = UInt32(ns) | (UInt32(i - 1) << 16) | (UInt32(bits) << 24)
    end
    return tab
end

# x86 shifts of a 32-bit register use the count mod 32 (counts >= 32 are UB in C)
shl32(x::UInt32, n) = x << (n & 31)
shr32(x::UInt32, n) = x >> (n & 31)

# ANSEncoder::encode_memory + CUHDInputBuffer: returns (reversed units with 4 zero
# units of padding, compressed size, first bit, first state)
function encode(inp, size_in, next_state, code_seq, code_len, num_symbols, num_states)
    max_len = code_len[num_states, num_symbols]
    sz = (UInt64(max_len) * size_in) ÷ 8 + 1
    size_out = sz % 4 == 0 ? sz ÷ 4 : sz ÷ 4 + 1
    out = zeros(UInt32, size_out)
    window = UInt32(0)
    state = UInt32(0)
    final_state = UInt32(0)
    final_bit = UInt64(0)
    final_size = UInt64(0)
    if size_in > 0 && code_len[1, inp[1]+1] == 0
        for s in 0:num_states-1
            if code_len[s+1, inp[1]+1] > 0
                state = UInt32(s)
                break
            end
        end
        @assert code_len[state+1, inp[1]+1] > 0 "no state yields a non-empty codeword for the first symbol"
    end
    at = UInt64(0)
    in_unit = 1                        # 1-based position in inp
    i = UInt64(0)
    @inbounds while i < size_out && in_unit <= size_in + 1
        sym = inp[in_unit] + 1
        nxt = next_state[state+1, sym]; rem = code_seq[state+1, sym]; shift = code_len[state+1, sym]
        state = nxt - UInt32(num_states)
        while at + shift < 32 && in_unit <= size_in
            window = shl32(window, shift)
            window += rem
            at += shift
            in_unit += 1
            if in_unit <= size_in
                sym = inp[in_unit] + 1
                nxt = next_state[state+1, sym]; rem = code_seq[state+1, sym]; shift = code_len[state+1, sym]
                state = nxt - UInt32(num_states)
            end
            final_state = nxt
        end
        diff = at + shift - UInt64(32)   # size_t: wraps when at + shift < 32
        final_bit = at
        final_size = i
        window = shl32(window, UInt64(shift) - diff)
        window += shr32(rem, diff)
        out[i+1] = window
        window = rem & ~(shl32(0xffffffff, diff))  # ~0 << diff as a 32-bit int
        at = diff
        in_unit += 1
        i += 1
    end
    size = final_size + 1
    buf = zeros(UInt32, size + 4)
    for k in 1:size                    # std::reverse_copy
        buf[k] = out[size - k + 1]
    end
    return buf, size, final_bit, final_state
end

# ---------------------------------------------------------------- device side

const MASK = 0xffffffff

# decode_subsequence; the reference arguments come in and go out as a tuple
# (in_pos, window, next, state, last_word_unit, last_word_bit, num_symbols,
#  out_pos, last_at, last_state). Julia's shifts by >= 32 give 0, as PTX's do.
@inline function decode_subsequence(subsequence_size::UInt32, current_subsequence::UInt32,
                                    subsequences_processed::UInt32, start_bit::UInt32,
                                    in_pos::UInt32, in_ptr, window::UInt32, next::UInt32,
                                    state::UInt32, last_word_unit::UInt32, last_word_bit::UInt32,
                                    out_pos::UInt32, out_ptr, next_out_pos::UInt32, table,
                                    number_of_states::UInt32, last_state::UInt32,
                                    overflow::Bool, write_output::Bool)
    current_unit = UInt32(0)
    at = start_bit
    num_symbols_l = UInt32(0)
    copy_next = next

    # shift to start
    if current_subsequence == 0 || subsequences_processed == 0
        copy_next <<= BITS_IN_UNIT - at
        next >>= at
        window >>= at
        window |= copy_next
    end

    # perform overflow from previous subsequence
    if overflow && current_subsequence > 0 && subsequences_processed == 0
        hit_p = @inbounds table[state - number_of_states + 1]
        next_state_p = hit_p & 0x0000ffff
        taken = hit_p >> 24
        state = (next_state_p << taken) | (~(MASK << taken) & window)
        while state < number_of_states
            shift_w = window >> taken
            taken += UInt32(1)
            state = (state << 1) | (~(MASK << 1) & shift_w)
        end
        if at == 0
            num_symbols_l += UInt32(1)
            if write_output && out_pos < next_out_pos
                @inbounds out_ptr[out_pos + 1] = ((hit_p & 0x00ff0000) >> 16) % UInt8
                out_pos += UInt32(1)
            end
        end
        copy_next = taken > 0 ? next << (BITS_IN_UNIT - taken) : UInt32(0)
        next >>= taken
        window >>= taken
        at += taken
        window |= copy_next
        # overflow
        if at > BITS_IN_UNIT
            in_pos += UInt32(1)
            window = @inbounds in_ptr[in_pos + 1]
            next = @inbounds in_ptr[in_pos + 2]
            copy_next = next
            at -= BITS_IN_UNIT
            window >>= at
            next >>= at
            copy_next <<= BITS_IN_UNIT - at
            window |= copy_next
        end
        if at == BITS_IN_UNIT
            in_pos += UInt32(1)
            window = @inbounds in_ptr[in_pos + 1]
            next = @inbounds in_ptr[in_pos + 2]
            copy_next = next
            at = UInt32(0)
        end
    end

    while current_unit < subsequence_size
        while at < BITS_IN_UNIT
            last_state = state
            hit = @inbounds table[state - number_of_states + 1]
            next_state = hit & 0x0000ffff
            taken = hit >> 24
            state = (next_state << taken) | (~(MASK << taken) & window)
            while state < number_of_states
                shift = window >> taken
                taken += UInt32(1)
                state = (state << 1) | (~(MASK << 1) & shift)
            end
            num_symbols_l += UInt32(1)
            if write_output && out_pos < next_out_pos
                @inbounds out_ptr[out_pos + 1] = ((hit & 0x00ff0000) >> 16) % UInt8
                out_pos += UInt32(1)
            end
            copy_next = taken > 0 ? next << (BITS_IN_UNIT - taken) : UInt32(0)
            next >>= taken
            window >>= taken
            last_word_bit = at
            at += taken
            window |= copy_next
            last_word_unit = current_unit
        end

        # refill decoder window if necessary
        current_unit += UInt32(1)
        in_pos += UInt32(1)
        window = @inbounds in_ptr[in_pos + 1]
        next = @inbounds in_ptr[in_pos + 2]
        copy_next = next
        if at == BITS_IN_UNIT
            at = UInt32(0)
        else
            at -= BITS_IN_UNIT
            window >>= at
            next >>= at
            copy_next <<= BITS_IN_UNIT - at
            window |= copy_next
        end
    end
    return (in_pos, window, next, state, last_word_unit, last_word_bit, num_symbols_l,
            out_pos, at, last_state)
end

# sync points: uint4 {x = last word unit, y = last word bit, z = number of symbols,
# w = last state}, stored as sp[4s + 1 .. 4s + 4]
@inline load_sp(sp, s::UInt32) = @inbounds (sp[4s+1], sp[4s+2], sp[4s+3], sp[4s+4])
@inline function store_sp!(sp, s::UInt32, v)
    @inbounds sp[4s+1] = v[1]; @inbounds sp[4s+2] = v[2]
    @inbounds sp[4s+3] = v[3]; @inbounds sp[4s+4] = v[4]
end

# Phase 1: thread gid decodes subsequences 4 gid, 4 gid + 4, ... of its block,
# four per step, until it meets a sync point written in an earlier step; the
# block's __syncthreads between steps becomes one launch per step, with the
# thread's registers kept in st (10 fields, field-major).
const NFIELDS = 10
@inline function phase1_step(i, step::UInt32, st, nthreads::UInt32, subsequence_size::UInt32,
                             total_num_subsequences::UInt32, in_ptr, table, sync_points,
                             number_of_states::UInt32, initial_state::UInt32, initial_bit::UInt32)
    gid = (i - 1) % UInt32
    f(k) = (k - 1) * nthreads + gid + 1
    if step == 0
        in_pos = gid * subsequence_size * UInt32(4)
        window = @inbounds in_ptr[in_pos + 1]
        next = @inbounds in_ptr[in_pos + 2]
        state = initial_state
        last_word_unit = UInt32(0); last_word_bit = UInt32(0); num_symbols = UInt32(0)
        last_at = gid == 0 ? BITS_IN_UNIT - initial_bit : UInt32(0)
        last_state = UInt32(0)
        synchronised_flag = false
    else
        @inbounds st[f(10)] != 0 && return nothing   # synchronised: idle until the last step
        @inbounds begin
            in_pos = st[f(1)]; window = st[f(2)]; next = st[f(3)]; state = st[f(4)]
            last_word_unit = st[f(5)]; last_word_bit = st[f(6)]; num_symbols = st[f(7)]
            last_at = st[f(8)]; last_state = st[f(9)]
        end
        synchronised_flag = false
    end

    subsequences_processed = step * UInt32(4)
    current_subsequence = gid * UInt32(4) + subsequences_processed
    blk = gid ÷ UInt32(THREADS_PER_BLOCK)
    last_subsequence = min(UInt32(THREADS_PER_BLOCK) * (blk + UInt32(1)) * UInt32(4), total_num_subsequences)

    Base.Cartesian.@nexprs 4 k -> begin
        wrt_k = false
        if !synchronised_flag && current_subsequence < last_subsequence
            in_pos, window, next, state, last_word_unit, last_word_bit, num_symbols, _, last_at, last_state =
                decode_subsequence(subsequence_size, current_subsequence + UInt32(k - 1),
                                   subsequences_processed + UInt32(k - 1), last_at, in_pos, in_ptr,
                                   window, next, state, last_word_unit, last_word_bit, UInt32(0),
                                   in_ptr, UInt32(0), table, number_of_states, last_state, false, false)
            if subsequences_processed >= 4
                p = load_sp(sync_points, current_subsequence + UInt32(k - 1))
                if p[1] == last_word_unit && p[2] == last_word_bit && p[4] == last_state
                    synchronised_flag = true
                end
            end
            s_k = (last_word_unit, last_word_bit, num_symbols, last_state)
            wrt_k = true
        end
    end
    Base.Cartesian.@nexprs 4 k -> (wrt_k && store_sp!(sync_points, current_subsequence + UInt32(k - 1), s_k))

    @inbounds begin
        st[f(1)] = in_pos; st[f(2)] = window; st[f(3)] = next; st[f(4)] = state
        st[f(5)] = last_word_unit; st[f(6)] = last_word_bit; st[f(7)] = num_symbols
        st[f(8)] = last_at; st[f(9)] = last_state; st[f(10)] = UInt32(synchronised_flag)
    end
    return nothing
end

# Phase 2's start points: the last sync point of each preceding block, read
# before the launch (in CUDA, seam gid + 1 races with seam gid, which rewrites it)
@inline function phase2_snapshot(gid, start, sync_points, block::UInt32)
    s = UInt32(gid) * block - UInt32(1)   # (seam + 1) * block - 1, seam = gid - 1
    v = load_sp(sync_points, s)
    store_sp!(start, UInt32(gid - 1), v)
    return nothing
end

# Phase 2: one item per seam (the CUDA block's 128 threads all repeat the same
# work and race on its writes; one thread's result is kept)
@inline function phase2_synchronise_blocks(i, subsequence_size::UInt32, block::UInt32, in_ptr, table,
                                           sync_points, start, block_synchronised,
                                           number_of_states::UInt32)
    gid = (i - 1) % UInt32
    current_subsequence = (gid + UInt32(1)) * block
    sync_point = load_sp(start, gid)
    in_pos = (current_subsequence - UInt32(1)) * subsequence_size
    last_word_unit = in_pos + sync_point[1]
    last_word_bit = sync_point[2]
    state = sync_point[4]
    last_state = UInt32(0)
    last_at = sync_point[2]
    in_pos += sync_point[1]
    window = @inbounds in_ptr[in_pos + 1]
    next = @inbounds in_ptr[in_pos + 2]
    subsequences_processed = UInt32(0)
    while subsequences_processed < block
        in_pos, window, next, state, last_word_unit, last_word_bit, num_symbols, _, last_at, last_state =
            decode_subsequence(subsequence_size, current_subsequence, subsequences_processed, last_at,
                               in_pos, in_ptr, window, next, state, last_word_unit, last_word_bit,
                               UInt32(0), in_ptr, UInt32(0), table, number_of_states, last_state,
                               true, false)
        p = load_sp(sync_points, current_subsequence)
        if p[1] == last_word_unit && p[2] == last_word_bit && p[4] == last_state
            store_sp!(sync_points, current_subsequence, (p[1], p[2], num_symbols, p[4]))
            @inbounds block_synchronised[gid + 2] = 0x01
            break
        else
            store_sp!(sync_points, current_subsequence, (last_word_unit, last_word_bit, num_symbols, last_state))
            @inbounds block_synchronised[gid + 2] = 0x00
        end
        current_subsequence += UInt32(1)
        subsequences_processed += UInt32(1)
    end
    return nothing
end

@inline function phase3_to_aux(i, sync_points, sizes)
    @inbounds sizes[i] = sync_points[4(i - 1) + 3]
    return nothing
end

@inline function phase3_from_aux(i, sync_points, sizes)
    @inbounds sync_points[4(i - 1) + 3] = sizes[i]
    return nothing
end

@inline function phase4_decode_write_output(i, subsequence_size::UInt32, total_num_subsequences::UInt32,
                                            in_ptr, out_ptr, output_size::UInt32, table, sync_points,
                                            number_of_states::UInt32, initial_state::UInt32,
                                            initial_bit::UInt32)
    gid = (i - 1) % UInt32
    state = initial_state
    current_subsequence = gid
    in_pos = current_subsequence * subsequence_size
    sync_point = load_sp(sync_points, current_subsequence)
    out_pos = sync_point[3]
    next_out_pos = gid == total_num_subsequences - UInt32(1) ? output_size :
                   load_sp(sync_points, current_subsequence + UInt32(1))[3]
    if gid > 0
        sync_point = load_sp(sync_points, current_subsequence - UInt32(1))
        in_pos = (current_subsequence - UInt32(1)) * subsequence_size
        state = sync_point[4]
    end
    start = BITS_IN_UNIT - initial_bit
    if gid > 0
        in_pos += sync_point[1]
        start = sync_point[2]
    end
    window = @inbounds in_ptr[in_pos + 1]
    next = @inbounds in_ptr[in_pos + 2]
    decode_subsequence(subsequence_size, current_subsequence, UInt32(0), start, in_pos, in_ptr,
                       window, next, state, UInt32(0), UInt32(0), out_pos, out_ptr, next_out_pos,
                       table, number_of_states, UInt32(0), true, true)
    return nothing
end

sdiv(a, b) = (a + b - 1) ÷ b

# cuhd::CUHDGPUDecoder::decode
function gpu_decode(d_in, input_size, d_out, output_size, d_table, d_sync, d_start, d_st, d_sizes,
                    d_synced, h_synced, initial_state, initial_bit, number_of_states)
    num_subseq = sdiv(input_size, Int(SUBSEQUENCE_SIZE))
    num_sequences = sdiv(num_subseq, THREADS_PER_BLOCK)
    S = UInt32(num_subseq)
    N = UInt32(number_of_states)
    blk = UInt32(THREADS_PER_BLOCK)

    # phase 1 (intra-sequence synchronisation)
    n1 = sdiv(num_subseq, 4)
    for step in UInt32(0):UInt32(THREADS_PER_BLOCK - 1)
        JACC.parallel_for(range = n1, f = phase1_step,
                          args = (step, d_st, UInt32(n1), SUBSEQUENCE_SIZE, S, d_in, d_table, d_sync,
                                  N, UInt32(initial_state), UInt32(initial_bit)),
                          threads = THREADS_PER_BLOCK, sync = false, shmem_size = 0)
    end

    # phase 2 (inter-sequence synchronisation)
    while true
        if num_sequences > 1
            JACC.parallel_for(range = num_sequences - 1, f = phase2_snapshot, args = (d_start, d_sync, blk),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = num_sequences - 1, f = phase2_synchronise_blocks,
                              args = (SUBSEQUENCE_SIZE, blk, d_in, d_table, d_sync, d_start, d_synced, N),
                              threads = 32, sync = false, shmem_size = 0)
        end
        copyto!(h_synced, 1, d_synced, 1, num_sequences)
        zero_found = false
        for k in 2:num_sequences-1
            if h_synced[k] == 0
                zero_found = true
                break
            end
        end
        zero_found || break
    end

    # phase 3 (prefix sum, on the host as in the original)
    JACC.parallel_for(range = num_subseq, f = phase3_to_aux, args = (d_sync, d_sizes),
                      sync = false, shmem_size = 0)
    h_sizes = Vector{UInt32}(undef, num_subseq + 1)
    h_sizes[1] = 0
    copyto!(h_sizes, 2, d_sizes, 1, num_subseq)
    for k in 2:num_subseq
        h_sizes[k] += h_sizes[k-1]
    end
    copyto!(d_sizes, 1, h_sizes, 1, num_subseq)
    JACC.parallel_for(range = num_subseq, f = phase3_from_aux, args = (d_sync, d_sizes),
                      sync = false, shmem_size = 0)

    # phase 4 (final decoding)
    JACC.parallel_for(range = num_subseq, f = phase4_decode_write_output,
                      args = (SUBSEQUENCE_SIZE, S, d_in, d_out, UInt32(output_size), d_table, d_sync, N,
                              UInt32(initial_state), UInt32(initial_bit)),
                      threads = THREADS_PER_BLOCK, sync = false, shmem_size = 0)
end

function run(io, input_size)
    print(io, "λ | compressed size (bytes) | ")
    print(io, "\n\n")

    t0 = time_ns()
    lambda = 0.1f0
    while lambda < 2.5f0
        print(io, rpad(@sprintf("%g", lambda), 5))
        lam = Float64(lambda)
        prob, dist = generate_distribution(SEED, NUM_SYMBOLS, NUM_STATES, x -> lam * cexp(-lam * x))
        random_data = generate_test_data(dist, input_size, NUM_STATES, SEED)
        next_state, code_seq, code_len = generate_table(prob, dist, NUM_SYMBOLS, NUM_STATES)
        decoder_table = get_decoder_table(next_state, code_len, NUM_SYMBOLS, NUM_STATES)
        in_buf, compressed_size, first_bit, first_state =
            encode(random_data, input_size, next_state, code_seq, code_len, NUM_SYMBOLS, NUM_STATES)

        num_subseq = sdiv(compressed_size, Int(SUBSEQUENCE_SIZE))
        num_blocks = sdiv(num_subseq, THREADS_PER_BLOCK)
        # zero padding past the input and the sync points: the last block's phase 1/2
        # threads read and write past the CUDA buffers (compressed_size + 4 units,
        # num_subseq sync points)
        padded_units = max(length(in_buf), num_blocks * THREADS_PER_BLOCK * Int(SUBSEQUENCE_SIZE) + 8)
        h_in = zeros(UInt32, padded_units)
        copyto!(h_in, in_buf)
        d_in = JACC.array(h_in)
        d_table = JACC.array(decoder_table)
        d_out = JACC.array(UInt8, input_size)
        d_sync = JACC.zeros(UInt32, 4 * (num_blocks * THREADS_PER_BLOCK + 4))
        d_start = JACC.array(UInt32, 4 * max(num_blocks - 1, 1))
        d_st = JACC.array(UInt32, NFIELDS * sdiv(num_subseq, 4))
        d_sizes = JACC.array(UInt32, num_subseq)
        d_synced = JACC.zeros(UInt8, num_blocks)
        h_synced = Vector{UInt8}(undef, num_blocks)

        gpu_decode(d_in, compressed_size, d_out, input_size, d_table, d_sync, d_start, d_st, d_sizes,
                   d_synced, h_synced, first_state, first_bit, NUM_STATES)

        output = Array(d_out)
        reverse!(output)
        ok = true
        for k in 1:input_size
            if random_data[k] != output[k]
                println(io, "mismatch at: ", k - 1)
                ok = false
                break
            end
        end
        ok || println(io, "********* MISMATCH ************")
        print(io, rpad(string(compressed_size * 4), 10), "\n")

        for a in (d_in, d_table, d_out, d_sync, d_start, d_st, d_sizes, d_synced)
            finalize(a)
        end
        lambda = Float32(Float64(lambda) + 0.16)
    end
    t = time_ns() - t0
    print(io, "Total elapsed time ", @sprintf("%g", (t * 1.0f-9)), " (s)\n")
end

function main(args)
    if length(args) < 2 - 1
        println("USAGE: ", PROGRAM_FILE, "<size of input in megabytes> ")
        exit(1)
    end
    size = parse(Int, args[1]) * 1024 * 1024
    if size < 1
        println("USAGE: ", PROGRAM_FILE, "<size of input in megabytes> ")
        exit(1)
    end
    # JIT warm-up of the whole timed loop with a small input (output discarded)
    run(IOBuffer(), 64 * 1024)
    print(stdout, "")
    run(stdout, size)
end

main(ARGS)
