# ssm2: Mamba-2 SSD forward pass (chunked cumulative decay, chunk-entry
# states, output) over the chunk sizes 32, 64 and 128.
# Ported from ssm2-cuda (no -omp version). On sm_80+ CUDA runs its WMMA path
# (BF16 and TF32 tensor cores) for these shapes. Tensor cores are not
# expressible in JACC: the port computes the same decomposition with FP32
# FMAs, rounding the operands to BF16/TF32 where the WMMA path does (each such
# product is exact in FP32, ssm2_types.h; only the accumulation order differs).
# chunk_cumsum keeps CUDA's shared-memory Hillis-Steele scan; the state pass
# is one work item per (batch, head, 16 head channels, state channel); C @ B^T
# one work item per element; output one JACC block per (batch, head, chunk,
# 16 head channels) with dt * x staged in shared memory.
# Usage: julia --project=../jacc-common main.jl <repeat> [batch tokens heads groups head_size state_size]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kLog2e = 1.4426950408889634f0
const PT = 16   # head channels per state/output work item (WMMA tile width)

# ---- bf16 / tf32 (ssm2_types.h) ----
@inline bf(u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
@inline function to_bf16(v::Float32)   # ssm2_to_bf16: RNE, NaN stays NaN
    u = reinterpret(UInt32, v)
    r = ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
    return ifelse((u & 0x7fffffff) > 0x7f800000, ((u >> 16) | 0x00000040) % UInt16, r)
end
@inline round_bf16(v::Float32) = bf(to_bf16(v))
@inline function round_tf32(v::Float32)  # cvt.rna.tf32.f32; Inf and NaN pass through
    u = reinterpret(UInt32, v)
    return ifelse((u & 0x7f800000) == 0x7f800000, v,
                  reinterpret(Float32, (u + 0x00001000) & 0xffffe000))
end

# ---- index helpers (0-based, as reference.h) ----
@inline x_idx(b, t, h, p, T, H, P) = ((Int64(b) * T + t) * H + h) * P + p
@inline bc_idx(b, t, g, n, T, G, N) = ((Int64(b) * T + t) * G + g) * N + n
@inline dt_idx(b, t, h, T, H) = (Int64(b) * T + t) * H + h
@inline st_idx(b, h, p, n, H, P, N) = ((Int64(b) * H + h) * P + p) * N + n
@inline hid_idx(b, h, c, p, n, H, nch, P, N) = (((Int64(b) * H + h) * nch + c) * P + p) * N + n
@inline cb_idx(b, c, g, i, j, nch, G, ch) = ((Int64(b) * nch + c) * G + g) * ch * ch + Int64(i) * ch + j

# Template for JACC.shared: every entry is written before it is read
struct ZeroLen <: AbstractVector{Float32}
    n::Int32
end
Base.size(z::ZeroLen) = (Int(z.n),)
Base.@propagate_inbounds Base.getindex(::ZeroLen, i::Int) = 0.0f0

struct Dims
    B::Int32; T::Int32; H::Int32; G::Int32; P::Int32; N::Int32
    chunk::Int32; nchunks::Int32; hpg::Int32
end

# chunk_cumsum_kernel: inclusive Hillis-Steele scan of a[h] * dt per chunk
# (one block of `chunk` work items per (batch, chunk, head)). Also stores
# dt * exp2(d_last - d), the per-token weight of the state update.
function cumsum_kernel(i, d::Dims, a, dt, decay, wdt)
    loc = (i - 1) % Int32 % d.chunk
    blk = (i - 1) % Int32 ÷ d.chunk
    sm = shared_inline(ZeroLen(d.chunk))
    @inbounds begin
        h = blk % d.H
        blk ÷= d.H
        ci = blk % d.nchunks
        b = blk ÷ d.nchunks
        t = ci * d.chunk + loc
        idx = dt_idx(b, t, h, d.T, d.H) + 1
        dtv = bf(dt[idx])
        sm[loc+1] = a[h+1] * dtv
        JACC.sync_workgroup()
        off = Int32(1)
        while off < d.chunk
            add = loc >= off ? sm[loc-off+1] : 0.0f0
            JACC.sync_workgroup()
            sm[loc+1] += add
            JACC.sync_workgroup()
            off <<= 1
        end
        dec = sm[loc+1] * kLog2e
        decay[idx] = dec
        d_last = sm[d.chunk] * kLog2e
        wdt[idx] = dtv * exp2(d_last - dec)
    end
    return nothing
end

# loop bodies as functions of the accumulators (a tuple reassigned in a loop
# and captured by an ntuple closure would be boxed). Shared rows of 16 floats
# are read as 4 float4 (broadcast within a warp).
const F4 = NTuple{4,VecElement{Float32}}
@inline row16(sv, r) = @inbounds (sv[4r+1]..., sv[4r+2]..., sv[4r+3]..., sv[4r+4]...)
@inline fma16(acc::NTuple{16,Float32}, w::Float32, v::NTuple{16,VecElement{Float32}}) =
    ntuple(k -> fma(v[k].value, w, acc[k]), Val(16))
@inline fma16(acc::NTuple{16,Float32}, v::NTuple{16,VecElement{Float32}}, w::Float32) =
    ntuple(k -> fma(w, v[k].value, acc[k]), Val(16))

# fwd_wmma: the state entering each chunk goes to hiddens (BF16), then
# state = state * exp2(d_last) + X^T @ bf16(B * dt * exp2(d_last - d)).
# One block of NB work items (state channels) per (batch, head, 16 head
# channels, channel block); the chunk's X tile is staged in shared memory.
const NB = 128
function state_kernel(i, d::Dims, x, bm, init_state, decay, wdt, hiddens, final_state)
    loc = (i - 1) % Int32 % Int32(NB)
    r = (i - 1) % Int32 ÷ Int32(NB)
    nbs = cld(d.N, Int32(NB))
    n = (r % nbs) * Int32(NB) + loc
    r ÷= nbs
    nps = cld(d.P, Int32(PT))
    pt = r % nps
    bh = r ÷ nps
    h = bh % d.H
    b = bh ÷ d.H
    g = h ÷ d.hpg
    p0 = pt * Int32(PT)
    sm = shared_inline(ZeroLen(d.chunk * Int32(PT + 1)))
    xs = reinterpret(F4, view(sm, Int32(1):d.chunk*Int32(PT)))
    WS = d.chunk * Int32(PT)
    act = n < d.N
    @inbounds begin
        st = ntuple(k -> act && p0 + Int32(k - 1) < d.P ?
                         init_state[st_idx(b, h, p0 + Int32(k - 1), n, d.H, d.P, d.N)+1] : 0.0f0, Val(PT))
        for ci in Int32(0):d.nchunks-Int32(1)
            t0 = ci * d.chunk
            JACC.sync_workgroup()   # previous chunk's tile fully read
            e = loc
            while e < d.chunk * Int32(PT)
                tt = e ÷ Int32(PT)
                pi = e % Int32(PT)
                sm[e+1] = p0 + pi < d.P ? bf(x[x_idx(b, t0 + tt, h, p0 + pi, d.T, d.H, d.P)+1]) : 0.0f0
                e += Int32(NB)
            end
            e = loc
            while e < d.chunk
                sm[WS+e+1] = wdt[dt_idx(b, t0 + e, h, d.T, d.H)+1]
                e += Int32(NB)
            end
            JACC.sync_workgroup()
            if act
                for k in 1:PT
                    p = p0 + Int32(k - 1)
                    p < d.P && (hiddens[hid_idx(b, h, ci, p, n, d.H, d.nchunks, d.P, d.N)+1] = to_bf16(st[k]))
                end
                scale = exp2(decay[dt_idx(b, t0 + d.chunk - Int32(1), h, d.T, d.H)+1])
                st = map(v -> v * scale, st)
                st = state_chunk(st, d, bm, xs, sm, WS, b, g, n, t0)
            end
        end
        if act
            for k in 1:PT
                p = p0 + Int32(k - 1)
                p < d.P && (final_state[st_idx(b, h, p, n, d.H, d.P, d.N)+1] = st[k])
            end
        end
    end
    return nothing
end

@inline function state_chunk(st, d, bm, xs, sm, WS, b, g, n, t0)
    bb = bc_idx(b, t0, g, n, d.T, d.G, d.N) + 1
    for tt in Int32(0):d.chunk-Int32(1)
        @inbounds wb = round_bf16(bf(bm[bb+tt*d.G*d.N]) * sm[WS+tt+1])
        st = fma16(st, wb, row16(xs, tt))
    end
    return st
end

# cb_wmma: raw C @ B^T per (batch, chunk, group), BF16 products in FP32
function cb_kernel(i, d::Dims, c, bm, cb)
    j = (i - 1) % Int32 % d.chunk
    r = (i - 1) % Int32 ÷ d.chunk
    row = r % d.chunk
    r ÷= d.chunk
    g = r % d.G
    r ÷= d.G
    ci = r % d.nchunks
    b = r ÷ d.nchunks
    t0 = ci * d.chunk
    cr = bc_idx(b, t0 + row, g, 0, d.T, d.G, d.N) + 1
    br = bc_idx(b, t0 + j, g, 0, d.T, d.G, d.N) + 1
    acc = 0.0f0
    for n in Int32(0):d.N-Int32(1)
        @inbounds acc = fma(bf(c[cr+n]), bf(bm[br+n]), acc)
    end
    @inbounds cb[cb_idx(b, ci, g, row, j, d.nchunks, d.G, d.chunk)+1] = acc
    return nothing
end

# out_wmma: (C @ H^T) * exp2(d_i) + sum_{j <= i} tf32(CB_ij * exp2(d_i - d_j)) *
# bf16(dt_j * x_j) + D * x. One block per (batch, head, chunk, 16 head
# channels) with `chunk` x S work items: token tid ÷ S, and of the four
# groups of 4 head channels those congruent to tid mod S (S = 128 ÷ chunk
# keeps 128-item blocks; the S work items of a token share its C row loads). The H tile (transposed), dt * x and the decays
# are staged in shared memory.
function out_kernel(i, ::Val{S}, d::Dims, x, dt, c, hiddens, decay, cb, dskip, out) where {S}
    nt = d.chunk * Int32(S)
    tid = (i - 1) % Int32 % nt
    r = (i - 1) % Int32 ÷ nt
    loc = tid ÷ Int32(S)
    sub = tid % Int32(S)
    nps = cld(d.P, Int32(PT))
    pt = r % nps
    r ÷= nps
    ci = r % d.nchunks
    bh = r ÷ d.nchunks
    h = bh % d.H
    b = bh ÷ d.H
    g = h ÷ d.hpg
    t0 = ci * d.chunk
    p0 = pt * Int32(PT)
    HS = d.chunk * Int32(PT)            # H tile [N][16] after dt * x [chunk][16]
    DEC = HS + d.N * Int32(PT)          # decays [chunk]
    sm = shared_inline(ZeroLen(DEC + d.chunk))
    sv = reinterpret(F4, sm)
    @inbounds begin
        e = tid
        while e < d.chunk * Int32(PT)
            tt = e ÷ Int32(PT)
            pi = e % Int32(PT)
            v = 0.0f0
            if p0 + pi < d.P
                dtv = bf(dt[dt_idx(b, t0 + tt, h, d.T, d.H)+1])
                xv = bf(x[x_idx(b, t0 + tt, h, p0 + pi, d.T, d.H, d.P)+1])
                v = round_bf16(dtv * xv)
            end
            sm[e+1] = v
            e += nt
        end
        e = tid
        while e < d.N * Int32(PT)
            pi = e ÷ d.N
            n = e % d.N
            sm[HS+n*Int32(PT)+pi+1] = p0 + pi < d.P ?
                bf(hiddens[hid_idx(b, h, ci, p0 + pi, n, d.H, d.nchunks, d.P, d.N)+1]) : 0.0f0
            e += nt
        end
        tid < d.chunk && (sm[DEC+tid+1] = decay[dt_idx(b, t0 + tid, h, d.T, d.H)+1])
        JACC.sync_workgroup()

        t = t0 + loc
        acc = ch_dot(Val(4 ÷ S), d, c, sv, HS ÷ Int32(4) + sub, S, b, g, t)
        di = sm[DEC+loc+1]
        ed = exp2(di)
        acc = map(v -> v * ed, acc)
        acc = causal(acc, d, cb, sv, sub, S, sm, b, g, ci, loc, di, DEC)
        skip = dskip[h+1]
        Base.Cartesian.@nexprs 16 m -> begin
            if m <= length(acc)
                p = p0 + (sub + Int32(((m - 1) ÷ 4) * S)) * Int32(4) + Int32((m - 1) % 4)
                if p < d.P
                    idx = x_idx(b, t, h, p, d.T, d.H, d.P) + 1
                    out[idx] = to_bf16(fma(skip, bf(x[idx]), acc[m]))
                end
            end
        end
    end
    return nothing
end

# C @ H^T for one token and 4 x KQ head channels (BF16 products in FP32)
@inline function ch_dot(::Val{KQ}, d, c, sv, hb, S, b, g, t) where {KQ}
    acc = ntuple(_ -> 0.0f0, Val(4 * KQ))
    cr = bc_idx(b, t, g, 0, d.T, d.G, d.N) + 1
    for n in Int32(0):d.N-Int32(1)
        acc = fmaq(acc, bf(@inbounds c[cr+n]), sv, hb + n * Int32(4), S)
    end
    return acc
end

# causal TF32 term: masked decayed C @ B^T times staged bf16(dt * x)
@inline function causal(acc, d, cb, sv, sub, S, sm, b, g, ci, loc, di, DEC)
    cr = cb_idx(b, ci, g, loc, 0, d.nchunks, d.G, d.chunk) + 1
    for j in Int32(0):loc
        @inbounds w = round_tf32(cb[cr+j] * exp2(di - sm[DEC+j+1]))
        acc = fmaq(acc, w, sv, j * Int32(4) + sub, S)
    end
    return acc
end

# acc[4(m-1) + k] += w * row[quad q0 + (m-1) S][k]
@inline function fmaq(acc::NTuple{K,Float32}, w::Float32, sv, q0, S) where {K}
    v = ntuple(m -> @inbounds(sv[q0+Int32((m - 1) * S)+1]), Val(K ÷ 4))
    ntuple(Val(K)) do k
        @inline
        fma(w, v[(k-1)÷4+1][(k-1)%4+1].value, acc[k])
    end
end

function launch_forward(d::Dims, x, a, bm, c, dskip, dt, init_state, decay, wdt, cb, hiddens,
                        final_state, out)
    chunk = Int(d.chunk)
    nps = cld(Int(d.P), PT)
    JACC.parallel_for(range = Int(d.B) * d.nchunks * d.H * chunk, f = cumsum_kernel,
                      args = (d, a, dt, decay, wdt), sync = false, threads = chunk,
                      shmem_size = chunk * 4)
    JACC.parallel_for(range = Int(d.B) * d.H * nps * cld(Int(d.N), NB) * NB, f = state_kernel,
                      args = (d, x, bm, init_state, decay, wdt, hiddens, final_state),
                      sync = false, threads = NB, shmem_size = chunk * (PT + 1) * 4)
    JACC.parallel_for(range = Int(d.B) * d.nchunks * d.G * chunk * chunk, f = cb_kernel,
                      args = (d, c, bm, cb), sync = false, shmem_size = 0)
    S = max(1, 128 ÷ chunk)   # 32 -> 4, 64 -> 2, 128 -> 1
    @assert S in (1, 2, 4)
    JACC.parallel_for(range = Int(d.B) * d.H * d.nchunks * nps * chunk * S, f = out_kernel,
                      args = (Val(S), d, x, dt, c, hiddens, decay, cb, dskip, out), sync = false,
                      threads = chunk * S, shmem_size = (chunk * (PT + 1) + Int(d.N) * PT) * 4)
end

# ---- CPU reference (reference.h), threaded over batch/head chains ----
const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)

function ref_chain(x, a, bm, c, dskip, dt, out, fs, chain, T, H, G, P, N)
    hpg = H ÷ G
    batch = chain ÷ H
    h = chain - batch * H
    group = h ÷ hpg
    ah = a[h+1]
    skip = dskip[h+1]
    @inbounds for t in 0:T-1
        dtv = dt[dt_idx(batch, t, h, T, H)+1]
        decay = expf(ah * dtv)
        bv = bc_idx(batch, t, group, 0, T, G, N)
        for p in 0:P-1
            xv = x[x_idx(batch, t, h, p, T, H, P)+1]
            xdt = xv * dtv
            hs = st_idx(batch, h, p, 0, H, P, N)
            y = skip * xv
            for n in 0:N-1
                hsn = decay * fs[hs+n+1] + xdt * bm[bv+n+1]
                fs[hs+n+1] = hsn
                y += c[bv+n+1] * hsn
            end
            out[x_idx(batch, t, h, p, T, H, P)+1] = y
        end
    end
end

function ssm2_reference!(out, fs, x, a, bm, c, dskip, dt, init_state, B, T, H, G, P, N)
    copyto!(fs, init_state)
    Threads.@threads :static for chain in 0:B*H-1
        ref_chain(x, a, bm, c, dskip, dt, out, fs, chain, T, H, G, P, N)
    end
end

function all_close(got, ref, tol::Float32)
    bad = 0
    for i in eachindex(got)
        close = isfinite(got[i]) && isfinite(ref[i]) && abs(got[i] - ref[i]) <= tol + tol * abs(ref[i])
        bad += !close
    end
    return bad == 0
end

function round_to_bf16!(v, out)
    for i in eachindex(v)
        out[i] = to_bf16(v[i])
        v[i] = bf(out[i])
    end
end

function parse_positive(text, name)
    v = tryparse(Int, text)
    if v === nothing || v <= 0 || v > 1000000000
        println(stderr, "Invalid $name: $text")
        exit(1)
    end
    return v
end

function main(args)
    if length(args) != 1 && length(args) != 7
        println(stderr, "Usage: $PROGRAM_FILE <repeat> [batch tokens heads groups head_size state_size]\n" *
                        "Defaults: repeat=100 B=2 T=256 H=8 G=2 P=32 N=64\n" *
                        "Sweeps chunk sizes 32, 64, and 128.")
        exit(1)
    end
    repeat = parse_positive(args[1], "repeat")
    B, T, H, G, P, N = 2, 256, 8, 2, 32, 64
    if length(args) == 7
        B, T, H, G, P, N = (parse_positive(args[k+1], nm) for (k, nm) in
                            enumerate(("batch", "tokens", "heads", "groups", "head_size", "state_size")))
    end
    if H % G != 0
        println(stderr, "heads ($H) must be divisible by groups ($G)")
        exit(1)
    end
    x_elems = B * T * H * P
    dt_elems = B * T * H
    bc_elems = B * T * G * N
    st_elems = B * H * P * N
    sweep = (32, 64, 128)

    @printf("ssm2 Mamba-2 SSD forward\n")
    @printf("B=%d T=%d H=%d G=%d P=%d N=%d repeat=%d\n", B, T, H, G, P, N, repeat)
    print("Chunk sweep:")
    for ch in sweep
        @printf(" %d", ch)
    end
    println()

    h_x = Vector{Float32}(undef, x_elems)
    h_dt = Vector{Float32}(undef, dt_elems)
    h_a = Vector{Float32}(undef, H)
    h_d = Vector{Float32}(undef, H)
    h_b = Vector{Float32}(undef, bc_elems)
    h_c = Vector{Float32}(undef, bc_elems)
    h_init = Vector{Float32}(undef, st_elems)
    gen = MT19937(19937)
    for i in 1:x_elems
        h_x[i] = uniform_float(gen, -0.5f0, 0.5f0)
    end
    for i in 1:dt_elems
        h_dt[i] = uniform_float(gen, 0.02f0, 0.08f0)
    end
    for i in 1:H
        h_a[i] = uniform_float(gen, -0.8f0, -0.1f0)
        h_d[i] = uniform_float(gen, -0.5f0, 0.5f0)
    end
    for i in 1:bc_elems
        h_b[i] = uniform_float(gen, -0.5f0, 0.5f0)
        h_c[i] = uniform_float(gen, -0.5f0, 0.5f0)
    end
    for i in 1:st_elems
        h_init[i] = uniform_float(gen, -0.1f0, 0.1f0)
    end
    h_x16 = Vector{UInt16}(undef, x_elems)
    h_dt16 = Vector{UInt16}(undef, dt_elems)
    h_b16 = Vector{UInt16}(undef, bc_elems)
    h_c16 = Vector{UInt16}(undef, bc_elems)
    round_to_bf16!(h_x, h_x16)
    round_to_bf16!(h_dt, h_dt16)
    round_to_bf16!(h_b, h_b16)
    round_to_bf16!(h_c, h_c16)

    # the reference is skipped above ~2e9 scalar steps per host thread
    ref_threads = Threads.nthreads()
    ref_limit = max(ref_threads, 1) * 2000000000
    ref_work = B * T * H * P * N
    check = ref_work <= ref_limit
    h_out_ref = Vector{Float32}(undef, x_elems)
    h_state_ref = Vector{Float32}(undef, st_elems)
    if check
        t0 = time_ns()
        ssm2_reference!(h_out_ref, h_state_ref, h_x, h_a, h_b, h_c, h_d, h_dt, h_init,
                        B, T, H, G, P, N)
        @printf("Reference (OpenMP, %d threads) time: %.3f ms\n", ref_threads,
                (time_ns() - t0) * 1e-6)
    else
        @printf("Reference skipped (B*T*H*P*N=%d > %d); validation will fail\n", ref_work, ref_limit)
    end

    d_x = JACC.array(h_x16)
    d_dt = JACC.array(h_dt16)
    d_a = JACC.array(h_a)
    d_d = JACC.array(h_d)
    d_b = JACC.array(h_b16)
    d_c = JACC.array(h_c16)
    d_init = JACC.array(h_init)
    d_decay = JACC.array(Float32, dt_elems)
    d_wdt = JACC.array(Float32, dt_elems)
    d_state = JACC.array(Float32, st_elems)
    d_out = JACC.array(UInt16, x_elems)

    println(stderr, "ssm2-jacc: the wmma rows run the WMMA path's BF16/TF32-rounded decomposition " *
                    "with FP32 FMAs (no tensor cores in JACC)")
    @printf("Launch policy is heuristic; benchmark tile and thread choices for each target GPU.\n")
    ok = check
    ran = 0
    h_out16 = Vector{UInt16}(undef, x_elems)
    h_out = Vector{Float32}(undef, x_elems)
    h_state = Vector{Float32}(undef, st_elems)
    @printf("\nchunk  chunks  path          ms  check\n")
    for chunk in sweep
        if T % chunk != 0
            @printf("%5d  skipped (tokens %% chunk != 0)\n", chunk)
            continue
        end
        nchunks = T ÷ chunk
        d = Dims(B, T, H, G, P, N, chunk, nchunks, H ÷ G)
        d_cb = JACC.array(Float32, B * nchunks * G * chunk * chunk)
        d_hiddens = JACC.array(UInt16, B * H * nchunks * P * N)
        fwd() = launch_forward(d, d_x, d_a, d_b, d_c, d_d, d_dt, d_init, d_decay, d_wdt, d_cb,
                               d_hiddens, d_state, d_out)
        fwd()
        JACC.synchronize()
        copyto!(h_out16, d_out)
        copyto!(h_state, d_state)
        check_text = "skipped"
        if check
            for i in 1:x_elems
                h_out[i] = bf(h_out16[i])
            end
            chunk_ok = all_close(h_out, h_out_ref, 2.0f-2) && all_close(h_state, h_state_ref, 1.0f-2)
            ok = ok && chunk_ok
            check_text = chunk_ok ? "PASS" : "FAIL"
        end
        for _ in 1:100   # warmup
            fwd()
        end
        work = () -> (for _ in 1:repeat; fwd(); end)
        ms = elapsed_ns(work) * 1e-6 / repeat
        path = chunk % 16 == 0 && P % 16 == 0 && N % 16 == 0 ? "wmma" : "scalar"
        @printf("%5d  %6d  %-12s  %8.3f  %s\n", chunk, nchunks, path, ms, check_text)
        ran += 1
        finalize(d_cb)
        finalize(d_hiddens)
    end
    if ran == 0
        println(stderr, "No sweep chunk divides tokens ($T)")
        ok = false
    end
    exit(ok ? 0 : 1)
end

main(ARGS)
