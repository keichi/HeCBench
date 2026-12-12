import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs, @ntuple
import AcceleratedKernels as AK
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Per-row top-k (largest) by radix select. The original's one-block-per-row
# kernel (cub BlockScan/BlockReduce, shared histograms of 11-bit digits, and
# candidate buffers) becomes a portable multi-launch radix select:
#   8 passes of 4-bit digits: each of W lanes per row counts its strided
#   elements that match the prefix chosen so far into 16 packed register
#   counters and adds them atomically to the row's 16-bin histogram; one item
#   per row then picks the digit holding the k-th largest key;
#   a final filter writes every key above the k-th and enough keys equal to it,
#   reserving output slots with one atomic per lane.
# Rows with row_len <= k are copied as is and padded with index -1 / value 0,
# as in the original.
# Fixed-extent rows (the timed topk lines) find the k-th largest value with
# AcceleratedKernels' select! (its RadixSelect: 8-bit MSD passes that compact
# candidates) instead of the 8 passes above; the ragged sweep keeps them,
# because select! applies the same rank to every slice.

const NPASS = 8

@inline function okey(x::Float32)
    b = reinterpret(UInt32, x)
    return (b & 0x80000000) != 0 ? ~b : b | 0x80000000
end

@inline function row_length(row, len, seq_lens, next_n)
    # Phase::Decode when seq_lens is given (next_n > 0), else the full width
    next_n == 0 && return len
    r = (row - 1) % Int32
    return seq_lens[r÷next_n+1] - next_n + (r % next_n) + Int32(1)
end

@inline function init_rows(row, len, k, seq_lens, next_n, rlen, prefix, krem, cnt, part)
    rlen[row] = row_length(row, len, seq_lens, next_n)
    @nexprs 16 b -> part[(row-1)*16+b] = UInt32(0)
    prefix[row] = UInt32(0)
    krem[row] = k
    cnt[2row-1] = Int32(0)
    cnt[2row] = Int32(0)
    return nothing
end

@inline function short_rows(t, x, len, k, rlen, out, out_idx)
    row, it = divrem((t - 1) % Int32, k)
    row_len = rlen[row+1]
    row_len > k && return nothing
    o = row * k + it + 1
    out_idx[o] = it < row_len ? it : Int32(-1)
    out[o] = it < row_len ? x[row*len+it+1] : 0.0f0
    return nothing
end

@inline function hist_kernel(t, x, len, k, W, rlen, prefix, part, shift, himask)
    row, lane = divrem((t - 1) % Int32, W)
    row_len = rlen[row+1]
    row_len <= k && return nothing
    p = prefix[row+1]
    @nexprs 4 q -> h_q = UInt64(0)  # 16 bins x 16-bit counters, 4 per word
    base = row * len
    i = lane
    while i < row_len
        key = okey(x[base+i+1])
        if (key ⊻ p) & himask == 0
            d = (key >> shift) & 0xf
            inc = UInt64(1) << (16 * (d & 0x3))
            w = d >> 0x2
            @nexprs 4 q -> h_q += ifelse(w == q - 1, inc, UInt64(0))
        end
        i += W
    end
    o = row * 16
    @nexprs 4 q -> @nexprs 4 r -> begin
        c = ((h_q >> (16(r-1))) % UInt32) & 0xffff
        c != 0 && JACC.@atomic :monotonic part[o+(q-1)*4+r] += c
    end
    return nothing
end

@inline function choose_kernel(row, k, W, rlen, prefix, krem, part, shift)
    rlen[row] <= k && return nothing
    o = (row - 1) * 16
    @nexprs 16 b -> (c_b = part[o+b]; part[o+b] = UInt32(0))  # cleared for the next pass
    c = @ntuple 16 b -> c_b
    kr = krem[row]
    cum = Int32(0)
    d = 0
    for b in 15:-1:0
        cb = c[b+1] % Int32
        if cum + cb >= kr
            d = b
            break
        end
        cum += cb
    end
    krem[row] = kr - cum
    prefix[row] = prefix[row] | (UInt32(d) << shift)
    return nothing
end

@inline function filter_kernel(t, x, len, k, W, rlen, prefix, krem, cnt, out, out_idx)
    row, lane = divrem((t - 1) % Int32, W)
    row_len = rlen[row+1]
    row_len <= k && return nothing
    kth = prefix[row+1]
    kr = krem[row+1]
    base = row * len
    ngt = Int32(0); neq = Int32(0)
    i = lane
    while i < row_len
        key = okey(x[base+i+1])
        ngt += key > kth
        neq += key == kth
        i += W
    end
    gt0 = Int32(0); take = Int32(0); eq0 = Int32(0)
    if ngt > 0
        gt0 = (JACC.@atomic :monotonic cnt[2row+1] += ngt) - ngt
    end
    if neq > 0
        eq0 = (JACC.@atomic :monotonic cnt[2row+2] += neq) - neq
        take = clamp(kr - eq0, Int32(0), neq)
    end
    (ngt == 0 && take == 0) && return nothing
    pgt = row * k + gt0
    peq = row * k + (k - kr) + eq0
    i = lane
    while i < row_len
        v = x[base+i+1]
        key = okey(v)
        if key > kth
            out[pgt+1] = v; out_idx[pgt+1] = i
            pgt += Int32(1)
        elseif key == kth && take > 0
            out[peq+1] = v; out_idx[peq+1] = i
            peq += Int32(1); take -= Int32(1)
        end
        i += W
    end
    return nothing
end

# lanes per row: at most 256 elements per lane, and at least ~64K items per launch
lanes_for(rows, len) = clamp(nextpow(2, max(cld(len, 256), cld(1 << 16, rows))), 32, 1024)

function make_work(rows, len)
    W = Int32(lanes_for(rows, len))
    return (W = W, rlen = JACC.array(Int32, rows), prefix = JACC.array(UInt32, rows),
            krem = JACC.array(Int32, rows), cnt = JACC.array(Int32, 2rows),
            part = JACC.array(UInt32, rows * 16))
end

function free_work(w)
    finalize(w.rlen); finalize(w.prefix); finalize(w.krem); finalize(w.cnt); finalize(w.part)
end

function radix_topk(x, rows, len, k, seq_lens, next_n, out, out_idx, rlen, prefix, krem, cnt,
                    part, W)
    JACC.parallel_for(range = rows, f = init_rows,
                      args = (len, k, seq_lens, next_n, rlen, prefix, krem, cnt, part),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows * Int(k), f = short_rows, args = (x, len, k, rlen, out, out_idx),
                      sync = false, shmem_size = 0)
    for pass in 0:NPASS-1
        shift = UInt32(28 - 4pass)
        himask = pass == 0 ? UInt32(0) : 0xffffffff << (shift + 0x4)
        JACC.parallel_for(range = rows * Int(W), f = hist_kernel,
                          args = (x, len, k, W, rlen, prefix, part, shift, himask),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = rows, f = choose_kernel,
                          args = (k, W, rlen, prefix, krem, part, shift),
                          threads = 64, sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = rows * Int(W), f = filter_kernel,
                      args = (x, len, k, W, rlen, prefix, krem, cnt, out, out_idx),
                      sync = false, shmem_size = 0)
end

radix_topk(x, rows, len, k, seq_lens, next_n, out, out_idx, w::NamedTuple) =
    radix_topk(x, rows, len, k, seq_lens, next_n, out, out_idx, w.rlen, w.prefix, w.krem, w.cnt,
               w.part, w.W)

# Fixed-extent rows (row_len == len > k): count, per lane, the keys above and
# equal to the k-th largest and reserve their slots; then write them.
@inline function sel_count(t, x, len, W, kv, cnt, lscr)
    row, lane = divrem((t - 1) % Int32, W)
    kth = okey(kv[row+1])
    base = row * len
    ngt = Int32(0); neq = Int32(0)
    i = lane
    while i < len
        key = okey(x[base+i+1])
        ngt += key > kth
        neq += key == kth
        i += W
    end
    gt0 = ngt > 0 ? (JACC.@atomic :monotonic cnt[2row+1] += ngt) - ngt : Int32(0)
    eq0 = neq > 0 ? (JACC.@atomic :monotonic cnt[2row+2] += neq) - neq : Int32(0)
    o = 4 * (t - 1)
    lscr[o+1] = ngt; lscr[o+2] = neq; lscr[o+3] = gt0; lscr[o+4] = eq0
    return nothing
end

@inline function sel_write(t, x, len, k, W, kv, cnt, lscr, out, out_idx)
    row, lane = divrem((t - 1) % Int32, W)
    o = 4 * (t - 1)
    ngt = lscr[o+1]; neq = lscr[o+2]; gt0 = lscr[o+3]; eq0 = lscr[o+4]
    kr = k - cnt[2row+1]                      # keys equal to the k-th that are taken
    take = clamp(kr - eq0, Int32(0), neq)
    (ngt == 0 && take == 0) && return nothing
    kth = okey(kv[row+1])
    base = row * len
    pgt = row * k + gt0
    peq = row * k + (k - kr) + eq0
    i = lane
    while i < len
        v = x[base+i+1]
        key = okey(v)
        if key > kth
            out[pgt+1] = v; out_idx[pgt+1] = i
            pgt += Int32(1)
        elseif key == kth && take > 0
            out[peq+1] = v; out_idx[peq+1] = i
            peq += Int32(1); take -= Int32(1)
        end
        i += W
    end
    return nothing
end

# Dense selections (8k >= len): mark the selected elements (coalesced); ties at the k-th value are taken in
# element order per lane, up to the row's remaining count.
@inline function sel_mask(t, x, len, k, W, kv, cnt, lscr, mask)
    row, lane = divrem((t - 1) % Int32, W)
    o = 4 * (t - 1)
    neq = lscr[o+2]; eq0 = lscr[o+4]
    kr = k - cnt[2row+1]                      # keys equal to the k-th that are taken
    take = clamp(kr - eq0, Int32(0), neq)
    kth = okey(kv[row+1])
    base = row * len
    i = lane
    while i < len
        key = okey(x[base+i+1])
        sel = key > kth
        if key == kth
            sel = take > 0
            take -= Int32(1)
        end
        mask[base+i+1] = sel
        i += W
    end
    return nothing
end

# The j-th selected element overall is in row (j-1) ÷ k: every row has exactly k
@inline function sel_gather(j, x, len, idx, out, out_idx)
    e = idx[j] - 1
    out[j] = x[e+1]
    out_idx[j] = (e % len) % Int32
    return nothing
end

# topk_radix: the original allocates its workspace, launches, synchronizes and
# frees on every call
function topk_radix(x, topk_ids, topk_out, topk, batch, max_len, dummy)
    @assert max_len > topk  # every fixed-extent row is longer than k
    W = Int32(lanes_for(batch, max_len))
    kv = JACC.array(Float32, 1, batch)
    cnt = JACC.zeros(Int32, 2batch)
    lscr = JACC.array(Int32, 4 * batch * Int(W))
    AK.select!(kv, reshape(x, max_len, batch), [Int(topk)]; dims = 1, rev = true)
    JACC.parallel_for(range = batch * Int(W), f = sel_count,
                      args = (x, Int32(max_len), W, kv, cnt, lscr), sync = false, shmem_size = 0)
    if 8 * topk >= max_len
        # dense: lane-strided writes would scatter, so mark and compact (2-3x faster here)
        mask = JACC.array(Bool, batch * max_len)
        JACC.parallel_for(range = batch * Int(W), f = sel_mask,
                          args = (x, Int32(max_len), Int32(topk), W, kv, cnt, lscr, mask),
                          sync = false, shmem_size = 0)
        idx = findall(mask)  # generic stream compaction
        @assert length(idx) == batch * topk
        JACC.parallel_for(range = length(idx), f = sel_gather,
                          args = (x, Int32(max_len), idx, topk_out, topk_ids),
                          sync = false, shmem_size = 0)
        JACC.synchronize()
        finalize(mask); finalize(idx)
    else
        # sparse: each lane writes its keys straight to reserved slots (no full-row mask)
        JACC.parallel_for(range = batch * Int(W), f = sel_write,
                          args = (x, Int32(max_len), Int32(topk), W, kv, cnt, lscr, topk_out,
                                  topk_ids), sync = false, shmem_size = 0)
    end
    JACC.synchronize()
    finalize(kv); finalize(cnt); finalize(lscr)
end

# ---------------------------------------------------------------------------
# Input: x = arange(hidden).repeat(batch), then a per-row xorshift shuffle
# ---------------------------------------------------------------------------
@inline function xorshift32(s::UInt32)
    s ⊻= s << 13
    s ⊻= s >> 17
    s ⊻= s << 5
    return s
end

@inline function init_x(i, x, hidden_size)
    x[i] = Float32(((i - 1) % Int32) % hidden_size)
    return nothing
end

@inline function shuffle_rows(b, x, hidden_size, seed)
    state = seed ⊻ ((b - 1) % UInt32)
    base = (b - 1) * hidden_size
    i = hidden_size - Int32(1)
    while i > 0
        state = xorshift32(state)
        j = (state % UInt32(i + 1)) % Int32
        tmp = x[base+i+1]
        x[base+i+1] = x[base+j+1]
        x[base+j+1] = tmp
        i -= Int32(1)
    end
    return nothing
end

function make_input(rows, hidden)
    total = Int(rows) * hidden
    d_x = JACC.array(Float32, total)
    JACC.parallel_for(range = total, f = init_x, args = (d_x, Int32(hidden)), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(rows), f = shuffle_rows, args = (d_x, Int32(hidden), UInt32(5678)),
                      threads = 1, sync = false, shmem_size = 0)
    JACC.synchronize()
    return d_x
end

# ---------------------------------------------------------------------------
# Ragged sweep (ragged_config.h)
# ---------------------------------------------------------------------------
const RAGGED_HIDDEN = (4096, 32768)
const RAGGED_NEXT_N = (1, 4)
const RAGGED_TOPKS = (64, 2048)
const RAGGED_MAX_REQUESTS = 256
const RAGGED_POISON_BYTE = 0xAB
const RAGGED_UNTOUCHED = reinterpret(Int32, 0x01010101 * UInt32(RAGGED_POISON_BYTE))
const RAGGED_DISTS = (:uniform, :bimodal, :skewed, :random)

ragged_request_count(batch_size) = max(1, min(batch_size, RAGGED_MAX_REQUESTS))

# uniform_real_distribution<double>(0, 1) on mt19937 (two draws)
function u01(g::MT19937)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return u * (1.0 - 0.0) + 0.0
end

function ragged_make_case(d, num_req, max_len, next_n, seed = 1234)
    lo = max(next_n, 8)
    rng = MT19937(seed)
    seq_lens = zeros(Int32, num_req)
    for b in 0:num_req-1
        v = if d == :uniform
            max_len
        elseif d == :bimodal
            (b % 2) != 0 ? max_len : lo
        elseif d == :skewed
            (u01(rng) < 0.9) ? lo + unsafe_trunc(Int32, u01(rng) * (max_len ÷ 16)) :
                               max_len ÷ 2 + unsafe_trunc(Int32, u01(rng) * (max_len ÷ 2))
        else
            uniform_int(rng, lo, max_len)
        end
        seq_lens[b+1] = min(max(v, lo), max_len)
    end
    rows = num_req * next_n
    row_lens = Int32[min(max(seq_lens[i÷next_n+1] - next_n + (i % next_n) + 1, 0), max_len)
                     for i in 0:rows-1]
    return (dist = d, max_len = max_len, next_n = next_n, rows = rows, seq_lens = seq_lens,
            row_lens = row_lens)
end

function ragged_verify(h_x, h_val, h_ids, c, k)
    chk = (ok = false, first_bad = -1, pad_slots = 0, pad_neg1 = 0, pad_untouched = 0,
           pad_other = 0, pad_sample = 0)
    pad_slots = 0; pad_neg1 = 0; pad_untouched = 0; pad_other = 0; pad_sample = Int32(0)
    for r in 0:c.rows-1
        len = c.max_len
        L = c.row_lens[r+1]
        nv = min(k, L)
        prefix = h_x[r*len+1:r*len+L]
        partialsort!(prefix, 1:nv, rev = true)
        got = sort!(h_val[r*k+1:r*k+nv], rev = true)
        if prefix[1:nv] != got
            return merge(chk, (first_bad = r,))
        end
        for i in 0:nv-1
            id = h_ids[r*k+i+1]
            (id < 0 || id >= L) && return merge(chk, (first_bad = r,))
        end
        for i in nv:k-1
            id = h_ids[r*k+i+1]
            pad_slots += 1
            if id == -1
                pad_neg1 += 1
            elseif id == RAGGED_UNTOUCHED
                pad_untouched += 1
            else
                pad_other == 0 && (pad_sample = id)
                pad_other += 1
            end
        end
    end
    return (ok = true, first_bad = -1, pad_slots = pad_slots, pad_neg1 = pad_neg1,
            pad_untouched = pad_untouched, pad_other = pad_other, pad_sample = pad_sample)
end

function ragged_print_banner(batch_size, num_req)
    print("\n\n================ ragged (variable valid length) ================\n")
    num_req != batch_size &&
        @printf("requests capped at %d (argv gave %d); rows = requests * next_n\n", num_req, batch_size)
    print("Each row selects only over its own prefix; the kernel derives that prefix from\n" *
          "seq_lens and next_n. `uniform` is the control: full-width rows reached through\n" *
          "the ragged path, so it is the sweep above with the ragged machinery engaged.\n")
end

function ragged_print_config(c, k)
    mean = 0.0; mx = 0; below = 0
    for v in c.row_lens
        mean += v
        mx = max(mx, v)
        v < k && (below += 1)
    end
    mean /= length(c.row_lens)
    @printf("\nhidden size: %d, next_n: %d, rows: %d, dist: %s, topk: %d\n",
            c.max_len, c.next_n, c.rows, String(c.dist), k)
    @printf("  imbalance(max/mean)=%.2f  rows with row_len<k: %d/%d\n", mx / mean, below, c.rows)
end

function ragged_print_result(us, c)
    @printf("  average execution time of ragged topk: %9.2f (us)  %s", us, c.ok ? "PASS" : "FAIL")
    !c.ok && @printf(" (first bad row %d)", c.first_bad)
    if c.pad_slots != 0
        @printf("  [unfillable k>row_len: %d -> sentinel(-1): %d, untouched: %d, real idx: %d",
                c.pad_slots, c.pad_neg1, c.pad_untouched, c.pad_other)
        c.pad_other != 0 && @printf(" e.g. %d", c.pad_sample)
        print("]")
    end
    print("\n")
end

function run_ragged_sweep(batch_size, repeat)
    num_req = ragged_request_count(batch_size)
    ragged_print_banner(batch_size, num_req)
    for max_len in RAGGED_HIDDEN, next_n in RAGGED_NEXT_N
        rows = num_req * next_n
        total = rows * max_len
        d_x = make_input(rows, max_len)
        d_seq_lens = JACC.array(Int32, num_req)
        h_x = Array(d_x)
        w = make_work(rows, max_len)  # workspace allocated once per shape, as in the original
        for dist in RAGGED_DISTS
            rc = ragged_make_case(dist, num_req, max_len, next_n)
            copyto!(d_seq_lens, rc.seq_lens)
            for k in RAGGED_TOPKS
                k > max_len && continue
                ragged_print_config(rc, k)
                d_val = JACC.array(Float32, rows * k)
                d_ids = JACC.array(Int32, rows * k)
                fill!(d_ids, RAGGED_UNTOUCHED)
                launch = () -> radix_topk(d_x, rows, Int32(max_len), Int32(k), d_seq_lens,
                                          Int32(next_n), d_val, d_ids, w)
                for i in 1:10
                    launch()
                end
                JACC.synchronize()
                t = elapsed_ns() do
                    for i in 1:repeat
                        launch()
                    end
                end
                h_val = Array(d_val)
                h_ids = Array(d_ids)
                ragged_print_result(t * 1e-3 / repeat, ragged_verify(h_x, h_val, h_ids, rc, k))
                finalize(d_val); finalize(d_ids)
            end
        end
        free_work(w)
        finalize(d_x); finalize(d_seq_lens)
        GC.gc()
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <batch_size> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    batch_size = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    HIDDENSIZES = (3072, 4096, 8192, 16384, 32768, 65536, 131072)
    TOPKS = (2048, 1024)
    dummy = JACC.array(Int32, 1)

    for hidden_size in HIDDENSIZES, topk in TOPKS
        @printf("\nbatch size: %d, hidden size: %d, topk: %d\n", batch_size, hidden_size, topk)
        # should_use_topk_radix(len, k): asserted in the original (Makefile build)
        n = Float64(hidden_size); K = Float64(topk)
        @assert K * log2(K)^2 >= 4.8n / max(0.0001, log2(n) - 9.5)

        d_x = make_input(batch_size, hidden_size)
        d_topk_ids = JACC.array(Int32, batch_size * topk)
        d_topk_value = JACC.array(Float32, batch_size * topk)
        h_x = Array(d_x)

        for i in 1:100  # warmup
            topk_radix(d_x, d_topk_ids, d_topk_value, topk, batch_size, hidden_size, dummy)
        end
        work = () -> begin
            for i in 1:repeat
                topk_radix(d_x, d_topk_ids, d_topk_value, topk, batch_size, hidden_size, dummy)
            end
        end
        time = elapsed_ns(work)
        @printf("Average execution time of topk : %f (us)\n", (time * 1.0f-3) / repeat)

        h_out = Array(d_topk_value)
        ok = Threads.Atomic{Bool}(true)
        Threads.@threads for b in 0:batch_size-1
            row = view(h_x, b*hidden_size+1:(b+1)*hidden_size)
            partialsort!(row, 1:topk, rev = true)
            o = sort!(h_out[b*topk+1:(b+1)*topk], rev = true)
            view(row, 1:topk) == o || (ok[] = false)
        end
        println(ok[] ? "PASS" : "FAIL")
        finalize(d_x); finalize(d_topk_ids); finalize(d_topk_value)
        GC.gc()
    end

    run_ragged_sweep(batch_size, repeat)
    return 0
end

exit(main(ARGS))
