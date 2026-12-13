# attention-paged: vLLM paged attention v1 (decode, one query token per
# sequence, ALiBi) on FP32 (block size 16) and BF16 (block size 32) KV caches.
# Ported from attention-paged-cuda (no -omp version). One JACC block of 128
# work items per (head, sequence) as in CUDA, logits and q in JACC.shared memory.
# The q.k dot products run one token per work item (CUDA: 2 lanes per token
# for FP32, combined with one xor shuffle; same value). The shuffle and
# cross-warp reductions go through shared memory in CUDA's tree order.
# bf16 is stored as UInt16, rounded in integer ops.
# Usage: julia --project=../jacc-common main.jl <batch> <query heads> [kv heads] <head size> <max_seq_len> <cache blocks> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NT = Int32(128)   # NUM_THREADS
const NW = Int32(4)     # NUM_WARPS
const WS = Int32(32)    # WARP_SIZE

# ---- element types: Float32, or bfloat16 stored as UInt16 bits ----
@inline tof(x::Float32) = x
@inline tof(u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
@inline function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even)
    u = reinterpret(UInt32, f)
    r = ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
    return ifelse(isnan(f), 0x7fff, r)
end
@inline cvt(::Type{Float32}, f::Float32) = f
@inline cvt(::Type{UInt16}, f::Float32) = f32_to_bf16(f)
# a bf16 value rounded through bf16 (logits_vec, __hmul2 products); identity for FP32
@inline rnd(::Type{Float32}, f::Float32) = f
@inline rnd(::Type{UInt16}, f::Float32) = tof(f32_to_bf16(f))

# Template for JACC.shared: every entry is written before it is read
struct ZeroLen <: AbstractVector{Float32}
    n::Int32
end
Base.size(z::ZeroLen) = (Int(z.n),)
Base.@propagate_inbounds Base.getindex(::ZeroLen, i::Int) = 0.0f0

# ---- random fills (kvcache.h) ----
@inline function xorshift32(s::UInt32)
    s ⊻= s << 13
    s ⊻= s >> 17
    s ⊻= s << 5
    return s
end
@inline u32_to_uniform(x::UInt32) = Float32(x >> 8) * Float32(0x1.0p-24)

function uniform_fill_kernel(i, data::AbstractVector{T}, low::Float32, high::Float32,
                             seed::UInt32) where {T}
    rng = seed ⊻ ((i - 1) % UInt32)
    u = u32_to_uniform(xorshift32(rng))
    @inbounds data[i] = cvt(T, fma(high - low, u, low))
end

function norm_fill_kernel(i, data, seed::UInt32)
    rng = seed ⊻ ((i - 1) % UInt32)
    rng = xorshift32(rng)
    u1 = u32_to_uniform(rng)
    rng = xorshift32(rng)
    u2 = u32_to_uniform(rng)
    r = sqrt(-2.0f0 * log(u1))
    theta = 6.28318530718f0 * u2
    @inbounds data[i] = r * cos(theta)
end

# ---- paged_attention_v1_kernel ----
# K, V and q are read as 16-byte vectors (K_vec, V_vec loads): 4 Float32 or 8 bf16
const V16 = NTuple{4,VecElement{UInt32}}
const zero16 = ntuple(_ -> VecElement(0x00000000), 4)
@inline unpack(::Type{Float32}, w::V16) = ntuple(m -> reinterpret(Float32, w[m].value), Val(4))
@inline unpack(::Type{UInt16}, w::V16) =
    ntuple(m -> reinterpret(Float32, isodd(m) ? w[(m+1)>>1].value << 16 :
                                     w[(m+1)>>1].value & 0xffff0000), Val(8))
@inline qkstep(acc::NTuple{X,Float32}, a::NTuple{X,Float32}, b::NTuple{X,Float32}) where {X} =
    ntuple(m -> fma(a[m], b[m], acc[m]), Val(X))
# x == THREAD_GROUP_SIZE * VEC_SIZE elements of one 16-byte chunk: lane g of a
# thread group holds elements g*VEC .. g*VEC+VEC-1. sum(qk_vec) per lane, then
# the xor shuffle over the group. FP32 (block 16): 2 lanes x float2; BF16
# (block 32): 1 lane x Float8_.
@inline qksum(::Type{Float32}, a) = (a[1] + a[2]) + (a[3] + a[4])
@inline qksum(::Type{UInt16}, a) = (((((((a[1] + a[2]) + a[3]) + a[4]) + a[5]) + a[6]) + a[7]) + a[8])

# accs[k] += dot(logits_vec, v_vec) for the rows of one lane; all V vectors
# are loaded first so they are in flight together
@inline function vrows(accs::NTuple{NR,Float32}, v16, vbase::Int64,
                       lrow::Int32, lv::NTuple{VV,Float32}, ntok::Int32,
                       ::Type{T}, ::Val{H}, ::Val{BS}) where {NR,VV,T,H,BS}
    RPI = Int32(WS ÷ (BS ÷ VV))   # NUM_ROWS_PER_ITER
    # with H a multiple of RPI every row exists (row < HEAD_SIZE is static)
    ok(k) = H % RPI == 0 || lrow + Int32((k - 1) * RPI) < H
    vw = ntuple(k -> ok(k) ? @inbounds(v16[(vbase+Int64((lrow + Int32((k - 1) * RPI)) * BS))÷VV+1]) :
                             zero16, Val(NR))
    ntuple(Val(NR)) do k
        @inline
        vv = unpack(T, vw[k])
        # v elements past the context are zeroed (they may hold NaNs)
        p = ntuple(@inline(e -> rnd(T, lv[e] * (Int32(e - 1) < ntok ? vv[e] : 0.0f0))), Val(VV))
        s = p[1]
        for e in 2:VV
            s += p[e]
        end
        ok(k) ? accs[k] + s : accs[k]
    end
end

const F4 = NTuple{4,VecElement{Float32}}
@inline f4(v::F4) = ntuple(m -> v[m].value, Val(4))
@inline qchunk(::Type{Float32}, sq, j) = @inbounds f4(sq[j+1])
@inline qchunk(::Type{UInt16}, sq, j) = @inbounds (f4(sq[2j+1])..., f4(sq[2j+2])...)

# q is read from shared memory (q_vecs), already widened to Float32
@inline function qkdot(::Type{T}, ::Val{H}, ::Val{BS}, sq, k16, kc0::Int64) where {T,H,BS}
    X = 16 ÷ sizeof(T)
    # unrolled (k_vecs[] in CUDA): the K loads are in flight together
    N = H ÷ X
    acc = ntuple(_ -> 0.0f0, Val(X))
    Base.Cartesian.@nexprs 64 j -> (kv_j = j <= N ? @inbounds(k16[kc0+Int64((j - 1) * BS)+1]) : zero16)
    Base.Cartesian.@nexprs 64 j -> (j <= N && (acc = qkstep(acc, qchunk(T, sq, Int32(j - 1)), unpack(T, kv_j))))
    return qksum(T, acc)
end

function paged_attention_kernel(i, ::Val{H}, ::Val{BS}, out::AbstractVector{T}, q, k16, v16,
                                num_kv_heads::Int32, scale::Float32, block_tables, seq_lens,
                                max_blocks::Int32, alibi, q_stride::Int32,
                                kv_block_stride::Int32, kv_head_stride::Int32,
                                num_heads::Int32, LS::Int32) where {H,BS,T}
    X = Int32(16 ÷ sizeof(T))
    VV = min(16 ÷ sizeof(T), BS)                               # V_VEC_SIZE
    NVR = Int32(BS ÷ VV)                                       # NUM_V_VECS_PER_ROW
    NR = cld(H, Int(WS) ÷ (BS ÷ VV))                           # NUM_ROWS_PER_THREAD
    tid = (i - 1) % Int32 % NT
    bid = (i - 1) % Int32 ÷ NT
    head_idx = bid % num_heads
    seq_idx = bid ÷ num_heads
    sh = shared_inline(ZeroLen(LS + Int32(2) * NT + Int32(H)))
    sq = reinterpret(F4, view(sh, LS+Int32(2)*NT+Int32(1):LS+Int32(2)*NT+Int32(H)))
    @inbounds begin
        seq_len = seq_lens[seq_idx+1]
        num_seq_blocks = cld(seq_len, Int32(BS))
        kv_head_idx = head_idx ÷ (num_heads ÷ num_kv_heads)
        alibi_slope = alibi[head_idx+1]
        qc = seq_idx * q_stride + head_idx * Int32(H)
        btab = seq_idx * max_blocks
        kvh = Int64(kv_head_idx) * kv_head_stride

        qd = LS + Int32(2) * NT
        for d in tid:NT:Int32(H)-Int32(1)
            sh[qd+d+1] = tof(q[qc+d+1])
        end
        JACC.sync_workgroup()
        # q.k for each token, one token per work item
        qk_max = -floatmax(Float32)
        t = tid
        while t < num_seq_blocks * Int32(BS)
            blk = t ÷ Int32(BS)
            off = t % Int32(BS)
            pbn = Int64(block_tables[btab+blk+1])
            qk = qkdot(T, Val(H), Val(BS), sq, k16, (pbn * kv_block_stride + kvh) ÷ X + off)
            qk = scale * qk
            qk += alibi_slope != 0.0f0 ? alibi_slope * Float32(t - seq_len + Int32(1)) : 0.0f0
            mask = t >= seq_len
            sh[t+1] = mask ? 0.0f0 : qk
            qk_max = mask ? qk_max : max(qk_max, qk)
            t += NT
        end
        # block max (exact in any order)
        red = LS
        sh[red+tid+1] = qk_max
        JACC.sync_workgroup()
        s = NT >> 1
        while s > Int32(0)
            if tid < s
                sh[red+tid+1] = max(sh[red+tid+1], sh[red+tid+s+1])
            end
            JACC.sync_workgroup()
            s >>= 1
        end
        qk_max = sh[red+1]

        exp_sum = 0.0f0
        t = tid
        while t < seq_len
            val = @fastmath exp(sh[t+1] - qk_max)   # __expf
            sh[t+1] = val
            exp_sum += val
            t += NT
        end
        # block_sum: xor-shuffle tree in each warp (lane 0's order), then
        # (w0 + w2) + (w1 + w3)
        red2 = LS + NT
        sh[red2+tid+1] = exp_sum
        JACC.sync_workgroup()
        s = WS >> 1
        while s > Int32(0)
            if tid % WS < s
                sh[red2+tid+1] += sh[red2+tid+s+1]
            end
            JACC.sync_workgroup()
            s >>= 1
        end
        exp_sum = (sh[red2+1] + sh[red2+2*WS+1]) + (sh[red2+WS+1] + sh[red2+3*WS+1])
        inv_sum = @fastmath 1.0f0 / (exp_sum + 1.0f-6)   # __fdividef
        t = tid
        while t < seq_len
            sh[t+1] *= inv_sum
            t += NT
        end
        JACC.sync_workgroup()

        # logits x V, CUDA's lane layout
        warp_idx = tid ÷ WS
        lane = tid % WS
        pbo = (lane % NVR) * Int32(VV)
        lrow = lane ÷ NVR
        accs = ntuple(_ -> 0.0f0, Val(NR))
        blk = warp_idx
        while blk < num_seq_blocks
            pbn = Int64(block_tables[btab+blk+1])
            token = blk * Int32(BS) + pbo
            lv = ntuple(e -> rnd(T, @inbounds(sh[token+e])), Val(VV))
            ntok = blk == num_seq_blocks - Int32(1) ? seq_len - token : Int32(VV)
            vbase = pbn * kv_block_stride + kvh + pbo
            accs = vrows(accs, v16, vbase, lrow, lv, ntok, T, Val(H), Val(BS))
            blk += NW
        end
        JACC.sync_workgroup()   # the logits space is reused for the partial sums
        for k in 1:NR
            sh[(k-1)*NT+tid+1] = accs[k]
        end
        JACC.sync_workgroup()
        obase = (seq_idx * num_heads + head_idx) * Int32(H)
        r = tid
        while r < Int32(H)
            k = r ÷ (WS ÷ NVR)
            l0 = (r % (WS ÷ NVR)) * NVR
            # lanes l0..l0+3: xor 2 then 1; warps: (w0 + w2) + (w1 + w3)
            wsum = ntuple(Val(4)) do w
                @inline
                b = k * NT + Int32(w - 1) * WS + l0 + 1
                @inbounds (sh[b] + sh[b+2]) + (sh[b+1] + sh[b+3])
            end
            out[obase+r+1] = cvt(T, (wsum[1] + wsum[3]) + (wsum[2] + wsum[4]))
            r += NT
        end
    end
    return nothing
end

function launch_pa!(::Val{H}, ::Val{BS}, out, q, kc, vc, num_kv_heads, scale, block_tables,
                    seq_lens, max_seq_len, alibi, q_stride, kv_block_stride, kv_head_stride,
                    num_seqs, num_heads, max_blocks) where {H,BS}
    padded = cld(max_seq_len, BS) * BS
    NR = cld(H, 8)
    LS = max(padded, Int(NT) * NR)
    JACC.parallel_for(range = Int(NT) * num_heads * num_seqs, f = paged_attention_kernel,
                      args = (Val(H), Val(BS), out, q, kc, vc, Int32(num_kv_heads), scale,
                              block_tables, seq_lens, Int32(max_blocks), alibi,
                              Int32(q_stride), Int32(kv_block_stride), Int32(kv_head_stride),
                              Int32(num_heads), Int32(LS)),
                      sync = false, threads = Int(NT), shmem_size = (LS + 2 * Int(NT) + H) * 4)
end

const HEAD_SIZES = (32, 64, 80, 96, 112, 120, 128, 192, 256)

# ---- CPU reference (reference.h; its key index is [block, head, dim, offset]) ----
const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, libm), Float32, (Float32, Float32), x, y)

function softmax!(scores, len)
    max_val = -Inf32
    for i in 1:len
        max_val = max(max_val, scores[i])
    end
    sum = 0.0f0
    for i in 1:len
        scores[i] = expf(scores[i] - max_val)
        sum += scores[i]
    end
    for i in 1:len
        scores[i] /= sum
    end
end

function reference!(out::Vector{T}, query, key_cache, value_cache, block_tables, seq_lens,
                    alibi, num_seqs, nqh, nkvh, hs, bs, mbps, scale) where {T}
    qpk = nqh ÷ nkvh
    logits = Vector{Float32}(undef, maximum(seq_lens))
    for i in 0:num_seqs-1
        seq_len = Int(seq_lens[i+1])
        bt = i * mbps
        for h in 0:nqh-1
            kv_h = h ÷ qpk
            for t in 0:seq_len-1
                block_idx = Int(block_tables[bt+t÷bs+1])
                off = t % bs
                score = 0.0f0
                for d in 0:hs-1
                    qv = query[i*nqh*hs+h*hs+d+1]
                    kv = key_cache[block_idx*nkvh*hs*bs+kv_h*hs*bs+d*bs+off+1]
                    score += tof(qv) * tof(kv)
                end
                score *= scale
                slope = alibi[h+1]
                bias = slope * Float32(t - seq_len + 1)
                score += bias
                logits[t+1] = score
            end
            softmax!(logits, seq_len)
            for d in 0:hs-1
                res = 0.0f0
                for t in 0:seq_len-1
                    block_idx = Int(block_tables[bt+t÷bs+1])
                    off = t % bs
                    vv = value_cache[block_idx*nkvh*hs*bs+kv_h*hs*bs+d*bs+off+1]
                    res += logits[t+1] * tof(vv)
                end
                out[i*nqh*hs+h*hs+d+1] = cvt(T, res)
            end
        end
    end
end

# out_h[i] - out_r[i] in T (host __hsub for bf16: float difference rounded to bf16)
@inline diff(a::Float32, b::Float32) = a - b
@inline diff(a::UInt16, b::UInt16) = tof(f32_to_bf16(tof(a) - tof(b)))

function attention_page(::Type{T}, ::Val{BS}, num_seqs, num_query_heads, num_kv_heads,
                        head_size, max_seq_len, num_blocks, repeat) where {T,BS}
    @printf("kv cache block size = %d\n", BS)
    seed = UInt32(1234)
    threads = 256
    @assert num_query_heads % num_kv_heads == 0
    scale = 1.0f0 / sqrt(Float32(head_size))

    query_elems = num_seqs * num_query_heads * head_size
    q_stride = num_query_heads * head_size
    query_d = JACC.array(T, query_elems)
    JACC.parallel_for(range = query_elems, f = uniform_fill_kernel,
                      args = (query_d, -scale, scale, seed), shmem_size = 0)
    query_h = Array(query_d)
    out_d = JACC.array(T, query_elems)

    alibi_d = JACC.array(Float32, num_query_heads)
    JACC.parallel_for(range = num_query_heads, f = norm_fill_kernel, args = (alibi_d, seed),
                      shmem_size = 0)
    alibi_h = Array(alibi_d)

    g = CRand(1234)
    seq_lens_h = Int32[crand(g) % max_seq_len + 1 for _ in 1:num_seqs]
    seq_lens_d = JACC.array(seq_lens_h)
    max_num_blocks_per_seq = cld(max_seq_len, BS)
    block_tables_h = Int32[crand(g) % num_blocks for _ in 1:num_seqs*max_num_blocks_per_seq]
    block_tables_d = JACC.array(block_tables_h)

    # create_kv_caches_with_random (one layer)
    kscale = powf(Float32(head_size), -0.5f0)
    x = 16 ÷ sizeof(T)
    key_elems = Int64(num_blocks) * num_kv_heads * (head_size ÷ x) * BS * x
    kv_block_stride = Int32(key_elems ÷ num_blocks)
    kv_head_stride = kv_block_stride ÷ Int32(num_kv_heads)
    value_elems = Int64(num_blocks) * num_kv_heads * head_size * BS
    key_cache_d = JACC.array(T, key_elems)
    value_cache_d = JACC.array(T, value_elems)
    JACC.parallel_for(range = key_elems, f = uniform_fill_kernel,
                      args = (key_cache_d, -kscale, kscale, seed), shmem_size = 0)
    JACC.parallel_for(range = value_elems, f = uniform_fill_kernel,
                      args = (value_cache_d, -kscale, kscale, seed), shmem_size = 0)
    key_cache_h = Array(key_cache_d)
    value_cache_h = Array(value_cache_d)

    if head_size in HEAD_SIZES
        hv = Val(head_size)
        for a in (query_d, key_cache_d, value_cache_d)
            @assert UInt(pointer(a)) % 16 == 0   # 16-byte vector loads
        end
        k16 = reinterpret(V16, key_cache_d)
        v16 = reinterpret(V16, value_cache_d)
        launch() = launch_pa!(hv, Val(BS), out_d, query_d, k16, v16,
                              num_kv_heads, scale, block_tables_d, seq_lens_d, max_seq_len,
                              alibi_d, q_stride, kv_block_stride, kv_head_stride, num_seqs,
                              num_query_heads, max_num_blocks_per_seq)
        launch()   # JIT warm-up
        work = () -> (for _ in 1:repeat; launch(); end)
    else
        work = () -> (for _ in 1:repeat; @printf("Error: unsupported head size: %d\n", head_size); end)
    end
    time = elapsed_ns(work)
    @printf("Average execution time of the kernel: %f (us)\n", (Float32(time) * 1.0f-3) / repeat)

    out_h = Array(out_d)
    out_r = Vector{T}(undef, query_elems)
    reference!(out_r, query_h, key_cache_h, value_cache_h, block_tables_h, seq_lens_h, alibi_h,
               num_seqs, num_query_heads, num_kv_heads, head_size, BS, max_num_blocks_per_seq,
               scale)
    atol = 1.0f-3
    rtol = 1.0f-5
    ok = true
    for i in 1:query_elems
        if abs(diff(out_h[i], out_r[i])) > atol + rtol * abs(tof(out_r[i]))
            @printf("Mismatch at index %d: %f %f\n", i - 1, tof(out_h[i]), tof(out_r[i]))
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    return out_h
end

function main(args)
    if length(args) != 6 && length(args) != 7
        @printf("Usage: %s <batch size> <number of query heads> [number of kv heads] ", PROGRAM_FILE)
        @printf("<head size> <max_seq_len> <number of cache blocks> <repeat>\n")
        @printf("head size choices [32, 64, 80, 96, 112, 120, 128, 192, 256]\n")
        @printf("The query-head count must be a positive multiple of the KV-head count.\n")
        @printf("With seven arguments the KV-head count equals the query-head count.\n")
        exit(1)
    end
    a = [parse(Int, s) for s in args]
    num_seqs, num_query_heads = a[1], a[2]
    if length(a) == 7
        num_kv_heads, head_size, max_seq_len, num_blocks, repeat = a[3:7]
    else
        num_kv_heads = num_query_heads
        head_size, max_seq_len, num_blocks, repeat = a[3:6]
    end
    if num_kv_heads <= 0 || num_query_heads <= 0 || num_query_heads % num_kv_heads != 0
        @printf("query-head count (%d) must be a positive multiple of the KV-head count (%d)\n",
                num_query_heads, num_kv_heads)
        exit(1)
    end
    @printf("query shape = [%d (num_seqs), %d (num_query_heads), %d (head_size)]\n",
            num_seqs, num_query_heads, head_size)
    @printf("Number of kv heads = %d\n", num_kv_heads)
    @printf("Number of kv cache blocks = %d\n", num_blocks)
    @printf("max_seq_len = %d\n", max_seq_len)

    @printf("\n-------------------\nFP32 PageAttention v1\n--------------------\n")
    attention_page(Float32, Val(16), num_seqs, num_query_heads, num_kv_heads, head_size,
                   max_seq_len, num_blocks, repeat)
    @printf("\n-------------------\nBF16 PageAttention v1\n--------------------\n")
    attention_page(UInt16, Val(32), num_seqs, num_query_heads, num_kv_heads, head_size,
                   max_seq_len, num_blocks, repeat)
    return 0
end

main(ARGS)
