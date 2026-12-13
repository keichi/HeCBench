# minimap2: chaining DP of minimap2 on anchor tiles (one 64-item block per read).
# Ported from minimap2-omp/-cuda. Usage: julia --project=../jacc-common main.jl infile outfile
# (USE_HOST_KERNEL=1 runs the host chaining kernel instead, as in the original).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BACK_SEARCH_COUNT = 65
const BACK_SEARCH_COUNT_GPU = 64
const NEG_INF_SCORE = -Int32(0x3FFFFFFF)
const BLOCK_NUM = 1792
const PE_NUM = BLOCK_NUM
const TILE_SIZE = 1024
const TILE_SIZE_ACTUAL = TILE_SIZE + BACK_SEARCH_COUNT
const TILE_NUM_NULL = 0xFFFF
const ANCHOR_NULL = -1

# ---------------------------------------------------------------- input / output

# fscanf-like reader over the whole file
mutable struct Reader
    buf::Vector{UInt8}
    pos::Int
end

@inline isspace_c(c::UInt8) = c == 0x20 || (0x09 <= c <= 0x0d)

function skipws!(r::Reader)
    while r.pos <= length(r.buf) && isspace_c(r.buf[r.pos])
        r.pos += 1
    end
end

function token!(r::Reader)
    skipws!(r)
    s = r.pos
    while r.pos <= length(r.buf) && !isspace_c(r.buf[r.pos])
        r.pos += 1
    end
    return s <= length(r.buf) ? view(r.buf, s:r.pos-1) : nothing
end

function int!(r::Reader)
    skipws!(r)
    neg = false
    if r.pos <= length(r.buf) && (r.buf[r.pos] == UInt8('-') || r.buf[r.pos] == UInt8('+'))
        neg = r.buf[r.pos] == UInt8('-')
        r.pos += 1
    end
    v = 0
    ok = false
    while r.pos <= length(r.buf) && UInt8('0') <= r.buf[r.pos] <= UInt8('9')
        v = 10v + (r.buf[r.pos] - UInt8('0'))
        r.pos += 1
        ok = true
    end
    return ok ? (neg ? -v : v) : nothing
end

function skip_to_EOR!(r::Reader)
    loc = b"EOR"
    k = 1
    while k <= 3
        r.pos > length(r.buf) && error("unexpected end of input")  # C's fgetc loop never ends here
        r.buf[r.pos] == loc[k] && (k += 1)
        r.pos += 1
    end
end

struct Call
    n::Int
    avg_qspan::Float32
    max_dist_x::Int32
    max_dist_y::Int32
    bw::Int32
    tag::Vector{UInt32}
    x::Vector{Int32}
    w::Vector{Int32}
    y::Vector{Int32}
end

const NULL_CALL = Call(ANCHOR_NULL, 0.0f0, 0, 0, 0, UInt32[], Int32[], Int32[], Int32[])

function read_call(r::Reader)
    n = int!(r)
    n === nothing && return NULL_CALL
    t = token!(r)
    t === nothing && return NULL_CALL
    q = parse(Float32, String(copy(t)))
    mx = int!(r); my = int!(r); bw = int!(r)
    (mx === nothing || my === nothing || bw === nothing) && return NULL_CALL
    tag = Vector{UInt32}(undef, n); x = Vector{Int32}(undef, n)
    w = Vector{Int32}(undef, n); y = Vector{Int32}(undef, n)
    for i in 1:n
        tag[i] = int!(r) % UInt32
        x[i] = int!(r) % Int32
        w[i] = int!(r) % Int32
        y[i] = int!(r) % Int32
    end
    skip_to_EOR!(r)
    return Call(n, q, mx, my, bw, tag, x, w, y)
end

function print_return(io, n, scores, parents)
    @printf(io, "%lld\n", n)
    for i in 1:n
        @printf(io, "%d\t%d\n", scores[i], parents[i])
    end
    print(io, "EOR\n")
end

# ---------------------------------------------------------------- host kernel

const LogTable256 = Int8[Int8[-1, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
                         fill(4, 16); fill(5, 32); fill(6, 64); fill(7, 128)]

function ilog2_32(v::UInt32)
    tt = v >> 16
    if tt != 0
        t = tt >> 8
        return t != 0 ? 24 + LogTable256[t+1] : 16 + LogTable256[tt+1]
    end
    t = v >> 8
    return t != 0 ? 8 + LogTable256[t+1] : Int(LogTable256[v+1])
end

function host_chain_kernel(c::Call)
    n = c.n
    f = zeros(Int32, n)
    p = zeros(Int32, n)
    max_tracker = zeros(Int32, BACK_SEARCH_COUNT)
    j_tracker = zeros(Int32, BACK_SEARCH_COUNT)
    for i in 0:n-1
        max_f = max_tracker[i%BACK_SEARCH_COUNT+1]
        max_j = j_tracker[i%BACK_SEARCH_COUNT+1]
        if c.w[i+1] >= max_f
            max_f = c.w[i+1]
            max_j = Int32(-1)
        end
        f[i+1] = max_f
        p[i+1] = max_j
        j = i + 1
        row = 1
        while j < n && row < BACK_SEARCH_COUNT
            dist_x = c.x[j+1] - c.x[i+1]
            dist_y = c.y[j+1] - c.y[i+1]
            dd = dist_x > dist_y ? dist_x - dist_y : dist_y - dist_x
            min_d = dist_y < dist_x ? dist_y : dist_x
            sc = min_d > c.w[j+1] ? c.w[j+1] : min_d
            log_dd = dd != 0 ? Int32(ilog2_32(dd % UInt32)) : Int32(0)
            sc -= unsafe_trunc(Int32, dd * 0.01 * c.avg_qspan) + (log_dd >> 1)
            if (dist_x == 0 || dist_x > c.max_dist_x) || (dist_y > c.max_dist_y || dist_y <= 0) ||
               (dd > c.bw) || (c.tag[i+1] != c.tag[j+1])
                sc = NEG_INF_SCORE
            end
            sc += f[i+1]
            if sc >= max_tracker[j%BACK_SEARCH_COUNT+1]
                max_tracker[j%BACK_SEARCH_COUNT+1] = sc
                j_tracker[j%BACK_SEARCH_COUNT+1] = i
            end
            j += 1
            row += 1
        end
        max_tracker[i%BACK_SEARCH_COUNT+1] = 0
        j_tracker[i%BACK_SEARCH_COUNT+1] = 0
    end
    return f, p
end

# ---------------------------------------------------------------- scheduler

# anchor_dt {x, y, w, tag} (uint16 each) packed little-endian into a UInt64
@inline pack_anchor(x, y, w, tag) =
    UInt64(x % UInt16) | UInt64(y % UInt16) << 16 | UInt64(w % UInt16) << 32 | UInt64(tag) << 48

function scheduler(r::Reader)
    ctl_q = Float32[]; ctl_tile = UInt16[]; ctl_new = Bool[]
    data = UInt64[]
    ns = Int[]
    pre_tag = zeros(UInt32, PE_NUM)       # format_anchor's static state
    tag_compressed = zeros(UInt16, PE_NUM)
    pe_q = zeros(Float32, PE_NUM); pe_tile = zeros(UInt16, PE_NUM); pe_new = fill(true, PE_NUM)
    calls = Vector{Call}(undef, PE_NUM)
    start = ones(Int, PE_NUM)  # first unprocessed anchor of each call (C erases the front)
    max_dist_x = max_dist_y = bw = Int32(0)
    for i in 1:PE_NUM
        c = read_call(r)
        calls[i] = c
        push!(ns, c.n)
        pe_q[i] = c.avg_qspan
        # FIXME in the original: all reads assumed to share these. A NULL call (end of input)
        # leaves them uninitialized in C; CUDA's output shows the last read's values survive.
        c.n != ANCHOR_NULL && ((max_dist_x, max_dist_y, bw) = (c.max_dist_x, c.max_dist_y, c.bw))
    end
    while true
        finished = true
        for i in 1:PE_NUM
            if calls[i].n != ANCHOR_NULL
                finished = false
            else
                pe_tile[i] = TILE_NUM_NULL
            end
        end
        finished && break
        append!(ctl_q, pe_q); append!(ctl_tile, pe_tile); append!(ctl_new, pe_new)
        for i in 1:PE_NUM
            c = calls[i]
            if c.n == ANCHOR_NULL
                append!(data, zeros(UInt64, TILE_SIZE_ACTUAL))
                continue
            end
            remaining = c.n - start[i] + 1
            for j in 0:TILE_SIZE_ACTUAL-1
                if j < remaining
                    k = start[i] + j
                    if c.tag[k] != pre_tag[i] || (pe_tile[i] == 0 && j == 0)
                        tag_compressed[i] += 0x0001
                    end
                    pre_tag[i] = c.tag[k]
                    push!(data, pack_anchor(c.x[k], c.y[k], c.w[k], tag_compressed[i]))
                else
                    push!(data, UInt64(0))
                end
            end
            if remaining > TILE_SIZE
                start[i] += TILE_SIZE
            else
                start[i] = c.n + 1
            end
            if start[i] > c.n
                nc = read_call(r)
                calls[i] = nc
                start[i] = 1
                push!(ns, nc.n)
                pe_tile[i] = 0
                pe_q[i] = nc.avg_qspan
                pe_new[i] = true
            else
                pe_tile[i] += 0x0001
                pe_new[i] = false
            end
        end
    end
    return ctl_q, ctl_tile, ctl_new, data, ns, max_dist_x, max_dist_y, bw
end

function descheduler(ctl_tile, ctl_new, scores, parents, ns)
    batch_size = PE_NUM * TILE_SIZE
    batch_count = length(scores) ÷ batch_size
    rets_n = Int[]; rets_s = Vector{Vector{Int32}}(); rets_p = Vector{Vector{Int32}}()
    read_id = zeros(Int, PE_NUM)
    for batch in 0:batch_count-1
        for i in 0:PE_NUM-1
            ci = batch * PE_NUM + i + 1
            ctl_tile[ci] == TILE_NUM_NULL && continue
            if ctl_new[ci]
                push!(rets_n, ns[length(rets_n)+1])
                push!(rets_s, Int32[]); push!(rets_p, Int32[])
                read_id[i+1] = length(rets_n)
            end
            base = batch * batch_size + i * TILE_SIZE
            append!(rets_s[read_id[i+1]], view(scores, base+1:base+TILE_SIZE))
            append!(rets_p[read_id[i+1]], view(parents, base+1:base+TILE_SIZE))
        end
    end
    return rets_n, rets_s, rets_p
end

# ---------------------------------------------------------------- device kernel

@inline function device_ilog2(v::Int32)
    v < 2 && return Int32(0)
    v < 4 && return Int32(1)
    v < 8 && return Int32(2)
    v < 16 && return Int32(3)
    v < 32 && return Int32(4)
    v < 64 && return Int32(5)
    v < 128 && return Int32(6)
    v < 256 && return Int32(7)
    return Int32(8)
end

# Shared layout (Int32): active x, y, w, tag (64 each), max_tracker, j_tracker.
const NSH = 6 * BACK_SEARCH_COUNT_GPU
struct ZeroTemplate <: AbstractVector{Int32} end
Base.size(::ZeroTemplate) = (NSH,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

@inline unpack16(a::UInt64, k) = ((a >> (16 * k)) % UInt16) % Int32

Base.@propagate_inbounds function chain_dp_score(sh, cx, cy, ctag, avg_qspan, max_dist_x, max_dist_y, bw, id)
    B = Int32(BACK_SEARCH_COUNT_GPU)
    ax = sh[id]; ay = sh[id+B]; aw = sh[id+2B]; atag = sh[id+3B]
    ctag != atag && return NEG_INF_SCORE
    dist_x = ax - cx
    (dist_x == 0 || dist_x > max_dist_x) && return NEG_INF_SCORE
    dist_y = ay - cy
    (dist_y > max_dist_y || dist_y <= 0) && return NEG_INF_SCORE
    dd = dist_x > dist_y ? dist_x - dist_y : dist_y - dist_x
    dd > bw && return NEG_INF_SCORE
    min_d = dist_y < dist_x ? dist_y : dist_x
    log_dd = device_ilog2(dd)
    sc = min_d > aw ? aw : min_d
    sc -= unsafe_trunc(Int32, Float32(dd) * (0.01f0 * avg_qspan)) + (log_dd >> 1)
    return sc
end

@inline function device_chain_tiled(gi, ret_s, ret_p, a, ctl_q, ctl_tile, ctl_new,
                                    max_tracker_g, j_tracker_g, max_dist_x::Int32,
                                    max_dist_y::Int32, bw::Int32, roff::Int, aoff::Int,
                                    coff::Int, tmpl)
    B = Int32(BACK_SEARCH_COUNT_GPU)
    sh = shared_inline(tmpl)
    g0 = (gi - 1) % Int32
    ofs = g0 ÷ B
    id = g0 % B + Int32(1)  # 1-based threadIdx.x
    @inbounds begin
        q = ctl_q[coff+ofs+1]
        tile_num = Int32(ctl_tile[coff+ofs+1])
        a0 = a[aoff+ofs*Int32(TILE_SIZE_ACTUAL)+id]
        sh[id] = unpack16(a0, 0); sh[id+B] = unpack16(a0, 1)
        sh[id+2B] = unpack16(a0, 2); sh[id+3B] = unpack16(a0, 3)
        if ctl_new[coff+ofs+1]
            sh[id+4B] = Int32(0)
            sh[id+5B] = Int32(-1)
        else
            sh[id+4B] = max_tracker_g[ofs*B+id]
            sh[id+5B] = j_tracker_g[ofs*B+id]
        end
        i = B
        curr_idx = Int32(0)
        while curr_idx < Int32(TILE_SIZE)
            JACC.sync_workgroup()
            slot = i % B + Int32(1)
            cx = sh[slot]; cy = sh[slot+B]; cw = sh[slot+2B]; ctag = sh[slot+3B]
            f_curr = sh[slot+4B]
            p_curr = sh[slot+5B]
            if cw >= f_curr
                f_curr = cw
                p_curr = Int32(-1)
            end
            JACC.sync_workgroup()
            if id == slot
                an = a[aoff+ofs*Int32(TILE_SIZE_ACTUAL)+i+1]
                sh[id] = unpack16(an, 0); sh[id+B] = unpack16(an, 1)
                sh[id+2B] = unpack16(an, 2); sh[id+3B] = unpack16(an, 3)
                sh[id+4B] = Int32(0)
                sh[id+5B] = Int32(-1)
            end
            JACC.sync_workgroup()
            sc = chain_dp_score(sh, cx, cy, ctag, q, max_dist_x, max_dist_y, bw, id)
            JACC.sync_workgroup()
            if sc + f_curr >= sh[id+4B]
                sh[id+4B] = sc + f_curr
                sh[id+5B] = curr_idx + tile_num * Int32(TILE_SIZE)
            end
            JACC.sync_workgroup()
            if id == curr_idx % B + Int32(1)
                ret_s[roff+ofs*Int32(TILE_SIZE)+curr_idx+1] = f_curr
                ret_p[roff+ofs*Int32(TILE_SIZE)+curr_idx+1] = p_curr
            end
            i += Int32(1)
            curr_idx += Int32(1)
        end
        JACC.sync_workgroup()
        max_tracker_g[ofs*B+id] = sh[id+4B]
        j_tracker_g[ofs*B+id] = sh[id+5B]
    end
    return nothing
end

launch_batch(batch, d_s, d_p, d_a, d_q, d_tile, d_new, d_mt, d_jt, mdx, mdy, bw) =
    JACC.parallel_for(range = BLOCK_NUM * BACK_SEARCH_COUNT_GPU, f = device_chain_tiled,
                      threads = BACK_SEARCH_COUNT_GPU,
                      args = (d_s, d_p, d_a, d_q, d_tile, d_new, d_mt, d_jt, mdx, mdy, bw,
                              batch * PE_NUM * TILE_SIZE, batch * PE_NUM * TILE_SIZE_ACTUAL,
                              batch * PE_NUM, ZeroTemplate()),
                      sync = false, shmem_size = NSH * sizeof(Int32))

function device_chain_kernel_wrapper(ctl_q, ctl_tile, ctl_new, data, mdx, mdy, bw)
    batch_count = length(ctl_q) ÷ PE_NUM
    nret = batch_count * TILE_SIZE * PE_NUM
    d_q = JACC.array(ctl_q); d_tile = JACC.array(ctl_tile); d_new = JACC.array(ctl_new)
    d_a = JACC.array(data)
    d_s = JACC.array(Int32, nret); d_p = JACC.array(Int32, nret)
    d_mt = JACC.array(Int32, PE_NUM * BACK_SEARCH_COUNT_GPU)
    d_jt = JACC.array(Int32, PE_NUM * BACK_SEARCH_COUNT_GPU)
    # untimed JIT warm-up: batch 0 starts every PE as a new read, so rerunning it is harmless
    launch_batch(0, d_s, d_p, d_a, d_q, d_tile, d_new, d_mt, d_jt, mdx, mdy, bw)
    t = elapsed_ns() do
        for batch in 0:batch_count-1
            launch_batch(batch, d_s, d_p, d_a, d_q, d_tile, d_new, d_mt, d_jt, mdx, mdy, bw)
        end
    end
    @printf("Total kernel execution time: %f (s)\n", t * 1e-9)
    return Array(d_s), Array(d_p)
end

function main(args)
    if length(args) == 0
        inp = read(stdin); out = stdout
    elseif length(args) == 2
        inp = try read(args[1]) catch; nothing end
        out = try open(args[2], "w") catch; nothing end
        if inp === nothing || out === nothing
            println(stderr, "ERROR: failed to open the input or output file")
            exit(1)
        end
    else
        println(stderr, "ERROR: main.jl [infile] [outfile]")
        exit(1)
    end
    r = Reader(inp, 1)
    if haskey(ENV, "USE_HOST_KERNEL")
        println(stderr, "WARN: using host kernel")
        while true
            c = read_call(r)
            c.n == ANCHOR_NULL && break
            f, p = host_chain_kernel(c)
            print_return(out, c.n, f, p)
        end
    else
        ctl_q, ctl_tile, ctl_new, data, ns, mdx, mdy, bw = scheduler(r)
        scores, parents = device_chain_kernel_wrapper(ctl_q, ctl_tile, ctl_new, data, mdx, mdy, bw)
        rets_n, rets_s, rets_p = descheduler(ctl_tile, ctl_new, scores, parents, ns)
        for k in eachindex(rets_n)
            print_return(out, rets_n[k], rets_s[k], rets_p[k])
        end
    end
    out === stdout || close(out)
    return 0
end

main(ARGS)
