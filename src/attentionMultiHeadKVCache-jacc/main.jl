# attentionMultiHeadKVCache: FlashInfer single-request decode attention with a
# KV cache (GQA groups 8, 4, 1; NHD/HND layouts; no or Llama RoPE) on FP16 and
# BF16 data, swept over 504 shapes per type.
# Ported from attentionMultiHeadKVCache-cuda (no -omp version). FlashInfer's
# kernel (cp.async pipelines, warp shuffles, online softmax per block, then
# MergeStates over KV chunks) is restructured as four launches with the same
# math (base-2 logits scaled by sm_scale * log2e, ex2.approx, __sincosf RoPE,
# __powf frequencies, per-chunk max and sum merged by log-sum-exp):
#   1. q (with RoPE) to FP32, laid out [kv head][dim][group head]
#   2. logits for all heads of the group: L = D/16 lanes per KV row, partial
#      dot products summed in shared memory
#   3. per (chunk of CH positions, KV head) block: chunk max, p = exp2(s - max)
#      into shared memory, then p * V with 8 dims per work item, the position
#      subsets folded in shared memory
#   4. merge of the chunks per (head, dim)
# CUDA's partial outputs are rounded to the output type in its tmp buffer; the
# port keeps them in FP32. Inputs are Julia randn from a seeded Xoshiro (CUDA
# seeds std::mt19937 from std::random_device, so its data differ run to run);
# the check is the original's (CPU reference, 90% of elements within 1e-2).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Random

const NT = 128      # work items per block (logits and PV kernels)
const CH = 256     # KV positions per chunk (pv_kernel block)
const LOG2E = 1.44269504088896340736f0

# ---- half / bf16 stored as UInt16 ----
@inline tof(::Val{false}, u::UInt16) = Float32(reinterpret(Float16, u))
@inline tof(::Val{true}, u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
@inline function f32_to_bf16(f::Float32)  # __float2bfloat16 (RNE)
    u = reinterpret(UInt32, f)
    r = ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
    return ifelse(isnan(f), 0x7fff, r)
end
@inline tobits(::Val{false}, f::Float32) = reinterpret(UInt16, Float16(f))
@inline tobits(::Val{true}, f::Float32) = f32_to_bf16(f)

const V16 = NTuple{4,VecElement{UInt32}}   # 8 half/bf16 values (16-byte load)
const ZERO16 = ntuple(_ -> VecElement(0x00000000), 4)
@inline function unpack8(bf::Val, w::V16)
    ntuple(Val(8)) do m
        @inline
        u = w[(m+1)>>1].value
        tof(bf, (isodd(m) ? u : u >> 16) % UInt16)
    end
end

# Template for JACC.shared: every entry is written before it is read
struct ZeroLen <: AbstractVector{Float32}
    n::Int32
end
Base.size(z::ZeroLen) = (Int(z.n),)
Base.@propagate_inbounds Base.getindex(::ZeroLen, i::Int) = 0.0f0

# freq[i] = rope_rcp_scale * __powf(rope_rcp_theta, float(2 * (i % (D/2))) / float(D))
@inline rope_freq(i::Int32, D::Int32) =
    @fastmath 1.0f0 * (1.0f0 / 1.0f4)^(Float32(Int32(2) * (i % (D ÷ Int32(2)))) / Float32(D))

# 1. q -> FP32 (vec_apply_llama_rope at offset seq_len - 1), layout [kv][dim][g]
function q_kernel(i, ::Val{D}, ::Val{G}, ::Val{ROPE}, bf, q, qr, seq_len::Int32) where {D,G,ROPE}
    d = (i - 1) % Int32 % Int32(D)
    qo = (i - 1) % Int32 ÷ Int32(D)
    @inbounds begin
        x = tof(bf, q[qo*Int32(D)+d+1])
        if ROPE
            half = Int32(D ÷ 2)
            lo = d < half
            perm = tof(bf, q[qo*Int32(D)+(lo ? d + half : d - half)+1])
            s, c = @fastmath sincos(Float32(seq_len - Int32(1)) * rope_freq(d, Int32(D)))
            x = x * c + (lo ? -perm : perm) * s
        end
        kv = qo ÷ Int32(G)
        qr[(kv*Int32(D)+d)*Int32(G)+qo%Int32(G)+1] = x
    end
    return nothing
end

const F4 = NTuple{4,VecElement{Float32}}

# q in shared: [dim÷8][dim%8][g], each 8-dim group padded by 4 floats so the
# lanes' float4 reads of consecutive groups fall in different banks
@inline qstride(G) = Int32(8 * G + 4)

# s[h] += sum_e q[h][i0 + e] * k[e] for the G heads (i0 % 8 == 0), q read as
# 2G float4
@inline function qdot8(acc::NTuple{G,Float32}, sh4, i0::Int32, k::NTuple{8,Float32}) where {G}
    qv = ntuple(m -> @inbounds(sh4[((i0÷Int32(8))*qstride(G))÷Int32(4)+m]), Val(2 * G))
    Base.Cartesian.@nexprs 8 e -> (acc = qstep(acc, qv, Val(e), k[e]))
    return acc
end
@inline qstep(acc::NTuple{G,Float32}, qv, ::Val{E}, ke::Float32) where {G,E} =
    ntuple(Val(G)) do h
        @inline
        f = (E - 1) * G + h - 1
        fma(qv[f÷4+1][f%4+1].value, ke, acc[h])
    end

# 2. logits (log2 domain) for all G heads of a KV head. As in CUDA, the lanes
# of a row split it (L = D/16 lanes, each with 8 dims of the first half and
# the matching 8 of the second, which RoPE pairs), so a warp reads whole rows;
# the L partial dot products are summed through shared memory. A block of NT
# work items covers PB positions in passes of NT/L rows.
const PB = 128
function logits_kernel(i, ::Val{D}, ::Val{G}, ::Val{ROPE}, bf, k16, qr, S, seq_len::Int32,
                       nblk::Int32, stride_n::Int32, stride_h::Int32,
                       scale_log2::Float32) where {D,G,ROPE}
    L = Int32(D ÷ 16)
    RP = Int32(NT) ÷ L
    tid = (i - 1) % Int32 % Int32(NT)
    blk = (i - 1) % Int32 ÷ Int32(NT)
    kvh = blk ÷ nblk
    p0 = (blk % nblk) * Int32(PB)
    r = tid ÷ L
    cl = tid % L
    RED = Int32(D ÷ 8) * qstride(G)
    sh = shared_inline(ZeroLen(Int32((D ÷ 8) * (8 * G + 4) + (NT ÷ (D ÷ 16)) * G * (D ÷ 16 + 1))))
    sh4 = reinterpret(F4, sh)   # q area: the first RED entries
    half = Int32(D ÷ 2)
    @inbounds begin
        e = tid
        while e < Int32(D * G)
            sh[(e÷Int32(8*G))*qstride(G)+e%Int32(8*G)+1] = qr[kvh*Int32(D*G)+e+1]
            e += Int32(NT)
        end
        JACC.sync_workgroup()
        for pass in Int32(0):Int32(PB)÷RP-Int32(1)
            pb = p0 + pass * RP
            pos = pb + r
            acc = ntuple(_ -> 0.0f0, Val(G))
            if pos < seq_len
                row = (Int64(pos) * stride_n + Int64(kvh) * stride_h) ÷ 8   # 16-byte units
                lo = unpack8(bf, k16[row+cl+1])
                hi = unpack8(bf, k16[row+L+cl+1])
                acc = rope_pair(acc, sh4, lo, hi, cl * Int32(8), half, pos, Val(ROPE))
            end
            for h in 1:G
                sh[RED+(r*Int32(G)+Int32(h - 1))*(L+Int32(1))+cl+1] = acc[h]
            end
            JACC.sync_workgroup()
            pr = tid
            while pr < RP * Int32(G)
                r2 = pr ÷ Int32(G)
                h = pr % Int32(G)
                if pb + r2 < seq_len
                    t = 0.0f0
                    for c in Int32(0):L-Int32(1)
                        t += sh[RED+pr*(L+Int32(1))+c+1]
                    end
                    S[(kvh*Int32(G)+h)*seq_len+pb+r2+1] = t * scale_log2
                end
                pr += Int32(NT)
            end
            JACC.sync_workgroup()
        end
    end
    return nothing
end

# elements i0..i0+7 (first half) and i0+D/2.. of a K row, with Llama RoPE at
# `pos` (both halves use the same angle: freq depends on i % (D/2))
@inline function rope_pair(acc, sh4, lo::NTuple{8,Float32}, hi::NTuple{8,Float32}, i0::Int32,
                           half::Int32, pos::Int32, ::Val{ROPE}) where {ROPE}
    if ROPE
        sc = ntuple(e -> @fastmath(sincos(Float32(pos) * rope_freq(i0 + Int32(e - 1), Int32(2) * half))), Val(8))
        klo = ntuple(e -> lo[e] * sc[e][2] + (-hi[e]) * sc[e][1], Val(8))
        khi = ntuple(e -> hi[e] * sc[e][2] + lo[e] * sc[e][1], Val(8))
    else
        klo = lo
        khi = hi
    end
    acc = qdot8(acc, sh4, i0, klo)
    return qdot8(acc, sh4, i0 + half, khi)
end

# 3. per (chunk, KV head): m = max s, then sum_j exp2(s_j - m) * V_j and sum_j exp2(s_j - m)
function pv_kernel(i, ::Val{D}, ::Val{G}, bf, v16, S, O, Mx, Dn, seq_len::Int32, nch::Int32,
                   stride_n::Int32, stride_h::Int32, num_qo::Int32) where {D,G}
    tid = (i - 1) % Int32 % Int32(NT)
    blk = (i - 1) % Int32 ÷ Int32(NT)
    c = blk % nch
    kvh = blk ÷ nch
    c0 = c * Int32(CH)
    c1 = min(c0 + Int32(CH), seq_len)
    DG = Int32(D ÷ 8)           # work items per V row
    NS = Int32(NT) ÷ DG         # position subsets
    sub = tid ÷ DG
    dg = tid % DG
    # [0, NT*8): fold area (and max trees); then NT*G sums; then PA: p = exp2(s - m)
    # for the chunk, [position][g]
    PA = Int32(NT * 8 + NT * G)
    sh = shared_inline(ZeroLen(Int32(NT * 8 + NT * G + CH * G)))
    sh4 = reinterpret(F4, sh)
    @inbounds begin
        # chunk max per head: strided maxima, then a shared tree
        for h in 1:G
            sb = (kvh * Int32(G) + Int32(h - 1)) * seq_len
            m = -5.0f4
            j = c0 + tid
            while j < c1
                m = max(m, S[sb+j+1])
                j += Int32(NT)
            end
            sh[(h-1)*NT+tid+1] = m
        end
        JACC.sync_workgroup()
        st = Int32(NT ÷ 2)
        while st > Int32(0)
            if tid < st
                for h in 1:G
                    sh[(h-1)*NT+tid+1] = max(sh[(h-1)*NT+tid+1], sh[(h-1)*NT+tid+st+1])
                end
            end
            JACC.sync_workgroup()
            st >>= 1
        end
        mh = ntuple(h -> @inbounds(sh[(h-1)*NT+1]), Val(G))
        e = tid
        while e < (c1 - c0) * Int32(G)
            h = e % Int32(G)
            sh[PA+e+1] = @fastmath exp2(S[(kvh*Int32(G)+h)*seq_len+c0+e÷Int32(G)+1] - mh[h+1])
            e += Int32(NT)
        end
        JACC.sync_workgroup()   # the max area is reused below; p is ready

        acc = ntuple(_ -> 0.0f0, Val(8 * G))
        dsum = ntuple(_ -> 0.0f0, Val(G))
        j = c0 + sub
        while j < c1
            # 4 rows per step, loads first (latency)
            Base.Cartesian.@nexprs 4 u -> begin
                j_u = j + Int32(u - 1) * NS
                w_u = j_u < c1 ? v16[(Int64(j_u) * stride_n + Int64(kvh) * stride_h) ÷ 8 + dg + 1] : ZERO16
            end
            Base.Cartesian.@nexprs 4 u -> if j_u < c1
                p_u = pload(sh, sh4, PA + (j_u - c0) * Int32(G), Val(G))
                acc = pv_step(acc, p_u, unpack8(bf, w_u))
                dsum = map(+, dsum, p_u)
            end
            j += Int32(4) * NS
        end
        # fold the NS position subsets, one head at a time: shared [sub][dim]
        # (unrolled over h so that acc is indexed by constants, in registers)
        Base.Cartesian.@nexprs 8 h -> if h <= G
            Base.Cartesian.@nexprs 8 e -> (sh[sub*Int32(D)+dg*Int32(8)+e] = acc[(h-1)*8+e])
            if dg == Int32(0)
                sh[NT*8+sub*Int32(G)+h] = dsum[h]
            end
            JACC.sync_workgroup()
            fold_store!(O, sh, tid, NS, (Int64(c) * num_qo + kvh * Int32(G) + Int32(h - 1)) * Int32(D), Val(D))
            JACC.sync_workgroup()
        end
        if tid < Int32(G)
            t = 0.0f0
            for s in Int32(0):NS-Int32(1)
                t += sh[NT*8+s*Int32(G)+tid+1]
            end
            qo = kvh * Int32(G) + tid
            Dn[c*num_qo+qo+1] = t
            Mx[c*num_qo+qo+1] = mh[tid+1]
        end
    end
    return nothing
end

# O[base + o] = sum over the NS subsets of the fold area, o < D
@inline function fold_store!(O, sh, tid::Int32, NS::Int32, base::Int64, ::Val{D}) where {D}
    o = tid
    @inbounds while o < Int32(D)
        t = 0.0f0
        for s in Int32(0):NS-Int32(1)
            t += sh[s*Int32(D)+o+1]
        end
        O[base+o+1] = t
        o += Int32(NT)
    end
end

# the G values of p at shared offset `base` (float4 reads when G % 4 == 0)
@inline function pload(sh, sh4, base::Int32, ::Val{G}) where {G}
    if G % 4 == 0
        v = ntuple(m -> @inbounds(sh4[base÷Int32(4)+m]), Val(G ÷ 4))
        return ntuple(h -> v[(h-1)÷4+1][(h-1)%4+1].value, Val(G))
    end
    return ntuple(h -> @inbounds(sh[base+h]), Val(G))
end

@inline pv_step(acc::NTuple{K,Float32}, p::NTuple{G,Float32}, vv::NTuple{8,Float32}) where {K,G} =
    ntuple(Val(K)) do k
        @inline
        fma(p[(k-1)÷8+1], vv[(k-1)%8+1], acc[k])
    end

# 4. merge the chunk states (state_t::merge, then normalize) per (head, dim)
function merge_kernel(i, ::Val{D}, bf, O, Mx, Dn, out, nch::Int32, num_qo::Int32) where {D}
    d = (i - 1) % Int32 % Int32(D)
    qo = (i - 1) % Int32 ÷ Int32(D)
    @inbounds begin
        m = -5.0f4
        dd = 1.0f0
        o = 0.0f0
        for c in Int32(0):nch-Int32(1)
            om = Mx[c*num_qo+qo+1]
            od = Dn[c*num_qo+qo+1]
            oo = O[(Int64(c) * num_qo + qo)*Int32(D)+d+1]
            mp = m
            m = max(mp, om)
            a = @fastmath exp2(mp - m)
            b = @fastmath exp2(om - m)
            dd = dd * a + od * b
            o = o * a + oo * b
        end
        out[qo*Int32(D)+d+1] = tobits(bf, @fastmath(o / dd))
    end
    return nothing
end

struct Bufs{A,B,C}
    qr::A
    S::A
    O::A
    Mx::A
    Dn::A
    q::B
    k16::C
    v16::C
    out::B
end

function decode!(::Val{D}, ::Val{G}, ::Val{ROPE}, bf, b::Bufs, num_qo, num_kv, seq_len,
                 stride_n, stride_h) where {D,G,ROPE}
    scale_log2 = (1.0f0 / sqrt(Float32(D))) * LOG2E
    nch = cld(seq_len, CH)
    nblk = cld(seq_len, PB)
    JACC.parallel_for(range = num_qo * D, f = q_kernel,
                      args = (Val(D), Val(G), Val(ROPE), bf, b.q, b.qr, Int32(seq_len)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = num_kv * nblk * NT, f = logits_kernel,
                      args = (Val(D), Val(G), Val(ROPE), bf, b.k16, b.qr, b.S, Int32(seq_len),
                              Int32(nblk), Int32(stride_n), Int32(stride_h), scale_log2),
                      sync = false, threads = NT, shmem_size = ((D ÷ 8) * (8 * G + 4) + (NT ÷ (D ÷ 16)) * G * (D ÷ 16 + 1)) * 4)
    JACC.parallel_for(range = nch * num_kv * NT, f = pv_kernel,
                      args = (Val(D), Val(G), bf, b.v16, b.S, b.O, b.Mx, b.Dn, Int32(seq_len),
                              Int32(nch), Int32(stride_n), Int32(stride_h), Int32(num_qo)),
                      sync = false, threads = NT, shmem_size = (NT * 8 + NT * G + CH * G) * 4)
    JACC.parallel_for(range = num_qo * D, f = merge_kernel,
                      args = (Val(D), bf, b.O, b.Mx, b.Dn, b.out, Int32(nch), Int32(num_qo)),
                      sync = false, shmem_size = 0)
end

# ---- CPU reference (cpu_reference.h single_mha, qo_len 1, not causal) ----
const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, libm), Float32, (Float32, Float32), x, y)
cosf(x::Float32) = ccall((:cosf, libm), Float32, (Float32,), x)
sinf(x::Float32) = ccall((:sinf, libm), Float32, (Float32,), x)

function llama_rope!(rst, bf, x, off, D, offset)
    for k in 0:D-1
        perm = k < D ÷ 2 ? -tof(bf, x[off+k+D÷2+1]) : tof(bf, x[off+k-D÷2+1])
        inv_freq = (Float32(offset) / 1.0f0) / powf(1.0f4, Float32(2 * (k % (D ÷ 2))) / Float32(D))
        rst[k+1] = cosf(inv_freq) * tof(bf, x[off+k+1]) + sinf(inv_freq) * perm
    end
end

function ref_head(o, bf, q, k, v, qo, kv_len, g, D, stride_n, stride_h, rope, sm_scale)
    kvh = qo ÷ g
    att = Vector{Float32}(undef, kv_len)
    qrot = Vector{Float32}(undef, D)
    krot = Vector{Float32}(undef, D)
    rope && llama_rope!(qrot, bf, q, qo * D, D, kv_len - 1)
    max_val = -5.0f4
    for j in 0:kv_len-1
        kb = j * stride_n + kvh * stride_h
        a = 0.0f0
        if rope
            llama_rope!(krot, bf, k, kb, D, j)
            for f in 1:D
                a += qrot[f] * krot[f] * sm_scale
            end
        else
            for f in 0:D-1
                a += tof(bf, q[qo*D+f+1]) * tof(bf, k[kb+f+1]) * sm_scale
            end
        end
        att[j+1] = a
        max_val = max(max_val, a)
    end
    denom = 0.0f0
    for j in 1:kv_len
        att[j] = expf(att[j] - max_val)
        denom += att[j]
    end
    for j in 1:kv_len
        att[j] /= denom
    end
    for f in 0:D-1
        of = 0.0f0
        for j in 0:kv_len-1
            of += att[j+1] * tof(bf, v[j*stride_n+kvh*stride_h+f+1])
        end
        o[qo*D+f+1] = tobits(bf, of)
    end
end

function single_mha(bf, q, k, v, kv_len, num_qo, num_kv, D, stride_n, stride_h, rope)
    sm_scale = 1.0f0 / sqrt(Float32(D))
    o = Vector{UInt16}(undef, num_qo * D)
    g = num_qo ÷ num_kv
    Threads.@threads for qo in 0:num_qo-1
        ref_head(o, bf, q, k, v, qo, kv_len, g, D, stride_n, stride_h, rope, sm_scale)
    end
    return o
end

isclose(a, b, rtol, atol) = abs(a - b) <= (atol + rtol * abs(b))

function test_decode(bf, gen, repeat, num_qo, num_kv, seq_len, D, layout, rope)
    q_h = map(x -> tobits(bf, x), randn(gen, Float32, num_qo * D))
    k_h = map(x -> tobits(bf, x), randn(gen, Float32, seq_len * num_kv * D))
    v_h = map(x -> tobits(bf, x), randn(gen, Float32, seq_len * num_kv * D))
    stride_n = layout == 0 ? num_kv * D : D
    stride_h = layout == 0 ? D : seq_len * D

    o_ref = single_mha(bf, q_h, k_h, v_h, seq_len, num_qo, num_kv, D, stride_n, stride_h, rope)

    g = num_qo ÷ num_kv
    nch = cld(seq_len, CH)
    qd = JACC.array(q_h)
    kd = JACC.array(k_h)
    vd = JACC.array(v_h)
    b = Bufs(JACC.array(Float32, num_qo * D), JACC.array(Float32, num_qo * seq_len),
             JACC.array(Float32, nch * num_qo * D), JACC.array(Float32, nch * num_qo),
             JACC.array(Float32, nch * num_qo), qd, reinterpret(V16, kd), reinterpret(V16, vd),
             JACC.array(UInt16, num_qo * D))
    run_once = () -> decode!(Val(D), Val(g), Val(rope), bf, b, num_qo, num_kv, seq_len,
                             stride_n, stride_h)
    run_once()
    o_h = Array(b.out)

    errors = 0
    nan_detected = false
    for i in 1:num_qo*D
        isnan(tof(bf, o_h[i])) && (nan_detected = true)
        errors += !isclose(tof(bf, o_h[i]), tof(bf, o_ref[i]), 1.0f-2, 1.0f-2)
    end
    acc = 1.0 - Float32(errors) / Float32(num_qo * D)
    @printf("num_qo_heads=%d, num_kv_heads=%d, seq_len=%d, head_dim=%d, kv_layout=%s, pos_encoding_mode=%s, result accuracy (atol=1e-3, rtol=1e-3)=%g",
            num_qo, num_kv, seq_len, D, layout == 0 ? "NHD" : "HND", rope ? "Llama" : "None",
            Float32(acc))
    flush(stdout)
    print(stderr, acc < 0.90 ? " FAIL " : " PASS ")
    nan_detected && print(stderr, "NaN detected.")
    println()

    work = () -> (for _ in 1:repeat; run_once(); end)
    time = elapsed_ns(work)
    @printf("Average execution time of SingleDecodeWithKVCache: %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)
    for a in (qd, kd, vd, b.qr, b.S, b.O, b.Mx, b.Dn, b.out)
        finalize(a)
    end
end

function single_decode_kernel(bf, repeat)
    gen = Xoshiro(1234)   # CUDA seeds std::mt19937 from std::random_device
    for num_qo in (32), num_kv in (4, 8, 32),
        seq_len in (1, 3, 9, 27, 81, 129, 257, 512, 1024, 2048, 4096, 8192, 16384, 32768),
        D in (64, 128, 256), layout in (0, 1), rope in (false, true)
        test_decode(bf, gen, repeat, num_qo, num_kv, seq_len, D, layout, rope)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    println("FlashInfer: SingleDecodeKernel (FP16)")
    single_decode_kernel(Val(false), repeat)
    println()
    println("FlashInfer: SingleDecodeKernel (BF16)")
    single_decode_kernel(Val(true), repeat)
    return 0
end

main(ARGS)
