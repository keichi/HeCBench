# rmsnorm-rope: fused per-head QK RMSNorm and rotate-half interleaved MRoPE on
# bf16 (stored as UInt16 bits).
# Ported from rmsnorm-rope-cuda (same kernel as -omp). One work item per CUDA
# thread, blocks of the original's block size. The xor-shuffle reduction of the
# sum of squares goes through shared memory (one barrier per step, alternating
# buffers; one barrier and a 32-value fold per lane was slower at block 1024);
# the indexed shuffle of the rotate-half partner is replaced by reading the
# partner's x and weight from global memory and normalising them locally.
# Usage: julia --project=../jacc-common main.jl <tokens> <heads> <head_dim> <section_t> <section_h> <section_w> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VEC = 8
const V4 = NTuple{4,VecElement{UInt32}}   # uint4: eight bf16
const I4 = NTuple{4,VecElement{Int32}}    # int4
const BLOCK_SIZES = (64, 128, 256, 512, 1024)

@inline bf2f(u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
# __float2bfloat16 (round to nearest even, NaN -> 0x7fff) in integer ops: the LLVM
# fptrunc to bfloat is cvt.rn.bf16.f32 on NVPTX (half the instructions) but LLVM 18
# lowers it to a truncation on AMDGPU, so the portable rounding is spelled out
@inline function f2bf(f::Float32)
    u = reinterpret(UInt32, f)
    isnan(f) && return 0x7fff
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end
round_bf16(x::Float32) = bf2f(f2bf(x))

@inline bf16_lo(u::UInt32) = reinterpret(Float32, u << 16)
@inline bf16_hi(u::UInt32) = reinterpret(Float32, u & 0xffff0000)
@inline pack_bf16x2(a::Float32, b::Float32) = UInt32(f2bf(a)) | (UInt32(f2bf(b)) << 16)
@inline unpack8(v::V4) = (bf16_lo(v[1].value), bf16_hi(v[1].value), bf16_lo(v[2].value),
                          bf16_hi(v[2].value), bf16_lo(v[3].value), bf16_hi(v[3].value),
                          bf16_lo(v[4].value), bf16_hi(v[4].value))

function interleaved_limit(section, half)
    section >= (half + 2) ÷ 3 && return half
    return 3 * section
end

function build_axis_map(half, section_h, section_w)
    axis = zeros(Int32, half)
    limit_h = interleaved_limit(section_h, half)
    limit_w = interleaved_limit(section_w, half)
    for lane in 1:3:limit_h-1
        axis[lane+1] = 1
    end
    for lane in 2:3:limit_w-1
        axis[lane+1] = 2
    end
    return axis
end

# qk_rmsnorm_mrope<HEAD_DIM, BLOCK>
function qk_kernel(i, ::Val{HD}, ::Val{BLOCK}, q, k, q_out, k_out, q_weight, k_weight, cache,
                   positions, axis_map, tokens::Int32, heads::Int32, pos_stride::Int32,
                   eps::Float32) where {HD,BLOCK}
    G = Int32(HD ÷ VEC)
    HPB = Int32(BLOCK) ÷ G
    HALF = Int32(HD ÷ 2)
    B = Int32(BLOCK)
    sh = shared_inline(SharedZeros{UInt32,2 * BLOCK}())
    t = (i - 1) % Int32
    tid = t % B
    g = tid % G
    nheads = heads * Int32(2)
    total = tokens * nheads
    gh = Int64(t ÷ B) * HPB + tid ÷ G
    valid = gh < total
    ghc = valid ? gh % Int32 : Int32(0)
    token = ghc ÷ nheads
    head = ghc % nheads
    is_k = head >= heads
    loc = is_k ? head - heads : head
    d0 = g * Int32(VEC)
    in_v = is_k ? k : q
    w_v = is_k ? k_weight : q_weight
    out_v = is_k ? k_out : q_out
    vidx = ((Int64(token) * heads + loc) * HD + d0) >> 3 + 1

    # closures below carry their own @inbounds (it does not reach into them)
    @inbounds begin
        xv = in_v[vidx]
        wv = w_v[g+1]

        h8 = HALF ÷ Int32(VEC)
        first = g < h8
        c0 = first ? d0 : d0 - HALF
        cv = ntuple(Val(3)) do a
            @inline
            pos = @inbounds positions[Int64(a - 1) * pos_stride + token + 1]
            @inbounds cache[(pos * HD + c0) >> 3 + 1]
        end
        sv = ntuple(Val(3)) do a
            @inline
            pos = @inbounds positions[Int64(a - 1) * pos_stride + token + 1]
            @inbounds cache[(pos * HD + HALF + c0) >> 3 + 1]
        end

        x = unpack8(xv)
        w = unpack8(wv)
        ss = 0.0f0
        for j in 1:VEC
            ss += x[j] * x[j]
        end
        # shfl_xor(ss, m, G) for m = G/2 .. 1
        m = G >> 1
        step = Int32(0)
        while m > Int32(0)
            buf = (step & Int32(1)) * B
            sh[buf+tid+1] = reinterpret(UInt32, ss)
            JACC.sync_workgroup()
            ss += reinterpret(Float32, sh[buf+xor(tid, m)+1])
            m >>= 1
            step += Int32(1)
        end
        inv_rms = @fastmath 1.0f0 / sqrt(ss / Float32(HD) + eps)  # rsqrtf

        # shfl_idx(n, src, G): the partner's x and w are read from global memory
        # and normalised here with the same (group-wide) inv_rms
        src = first ? g + h8 : g - h8
        xp = unpack8(in_v[vidx-g+src])
        wp = unpack8(w_v[src+1])
        n = ntuple(j -> pack_bf16x2(x[2j-1] * inv_rms * w[2j-1], x[2j] * inv_rms * w[2j]), Val(4))
        p = ntuple(j -> pack_bf16x2(xp[2j-1] * inv_rms * wp[2j-1], xp[2j] * inv_rms * wp[2j]), Val(4))

        a_lo = axis_map[c0>>2+1]
        a_hi = axis_map[c0>>2+2]
        axes = (a_lo[1].value, a_lo[2].value, a_lo[3].value, a_lo[4].value,
                a_hi[1].value, a_hi[2].value, a_hi[3].value, a_hi[4].value)
        cr = (unpack8(cv[1]), unpack8(cv[2]), unpack8(cv[3]))
        sr = (unpack8(sv[1]), unpack8(sv[2]), unpack8(sv[3]))
        c = ntuple(j -> axes[j] == 0 ? cr[1][j] : (axes[j] == 1 ? cr[2][j] : cr[3][j]), Val(8))
        s = ntuple(j -> axes[j] == 0 ? sr[1][j] : (axes[j] == 1 ? sr[2][j] : sr[3][j]), Val(8))

        r = ntuple(Val(4)) do j
            @inline
            me0 = bf16_lo(n[j]); me1 = bf16_hi(n[j])
            pa0 = bf16_lo(p[j]); pa1 = bf16_hi(p[j])
            if first
                o0 = me0 * c[2j-1] - pa0 * s[2j-1]
                o1 = me1 * c[2j] - pa1 * s[2j]
            else
                o0 = me0 * c[2j-1] + pa0 * s[2j-1]
                o1 = me1 * c[2j] + pa1 * s[2j]
            end
            pack_bf16x2(o0, o1)
        end

        if valid
            out_v[vidx] = (VecElement(r[1]), VecElement(r[2]), VecElement(r[3]), VecElement(r[4]))
        end
    end
    return nothing
end

function launch!(::Val{HD}, ::Val{BLOCK}, d, tokens, heads, pos_stride, eps) where {HD,BLOCK}
    hpb = BLOCK ÷ (HD ÷ 8)
    total = Int64(tokens) * heads * 2
    blocks = (total + hpb - 1) ÷ hpb
    JACC.parallel_for(range = blocks * BLOCK, f = qk_kernel,
                      args = (Val(HD), Val(BLOCK), d..., Int32(tokens), Int32(heads),
                              Int32(pos_stride), eps),
                      sync = false, threads = BLOCK, shmem_size = 2 * BLOCK * 4)
end

function launch_hd(hdv::Val, block_size, d, tokens, heads, pos_stride, eps, n)
    bv = block_size == 64 ? Val(64) : block_size == 128 ? Val(128) :
         block_size == 256 ? Val(256) : block_size == 512 ? Val(512) : Val(1024)
    launch_n(hdv, bv, d, tokens, heads, pos_stride, eps, n)
end
function launch_n(hdv::Val, bv::Val, d, tokens, heads, pos_stride, eps, n)
    for _ in 1:n
        launch!(hdv, bv, d, tokens, heads, pos_stride, eps)
    end
end

# qk_rmsnorm_rope_host
function qk_rmsnorm_rope_host!(out, red, normed, inp, ioff, weight, head_dim, cache, positions,
                               axis_map, pos_stride, token, eps::Float32)
    for i in 1:head_dim
        x = bf2f(inp[ioff+i])
        red[i] = x * x
    end
    stride = head_dim ÷ 2
    while stride > 0
        for i in 1:stride
            red[i] += red[i+stride]
        end
        stride >>= 1
    end
    inv_rms = 1.0f0 / sqrt(red[1] / Float32(head_dim) + eps)
    for i in 1:head_dim
        x = bf2f(inp[ioff+i])
        w = bf2f(weight[i])
        normed[i] = round_bf16(x * inv_rms * w)
    end
    half = head_dim ÷ 2
    for i in 0:head_dim-1
        lane = i < half ? i : i - half
        axis = axis_map[lane+1]
        pos = positions[Int64(axis) * pos_stride + token + 1]
        row = pos * head_dim
        cs = bf2f(cache[row+lane+1])
        sn = bf2f(cache[row+half+lane+1])
        x1 = normed[lane+1]
        x2 = normed[half+lane+1]
        out[i+1] = i < half ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn)
    end
end

close_enough(got::Float32, ref::Float32) = abs(got - ref) <= 2.0f-2 + 2.0f-2 * abs(ref)

function count_faults(block_size, which, h_in, h_w, h_out, h_cache, h_pos, axis_map, ref, red,
                      normed, tokens, heads, head_dim, pos_stride, eps, t, nfaults)
    for h in 0:heads-1
        nfaults >= 8 && break
        off = (Int64(t) * heads + h) * head_dim
        qk_rmsnorm_rope_host!(ref, red, normed, h_in, off, h_w, head_dim, h_cache, h_pos,
                              axis_map, pos_stride, t, eps)
        for i in 0:head_dim-1
            gv = bf2f(h_out[off+i+1])
            if !close_enough(gv, ref[i+1])
                @printf("block_size %d: mismatch of %s at token %d head %d dim %d: CPU_ref %f vs GPU %f\n",
                        block_size, which, t, h, i, ref[i+1], gv)
                nfaults += 1
                nfaults >= 8 && break
            end
        end
    end
    return nfaults
end

function run_bench(tokens, heads, head_dim, section_t, section_h, section_w, repeat)
    if tokens <= 0 || heads <= 0 || repeat <= 0
        println("tokens, heads, and repeat must be positive")
        return 1
    end
    if Int64(tokens) * heads * 2 > typemax(Int32)
        println("tokens * heads * 2 must fit in int")
        return 1
    end
    if head_dim != 64 && head_dim != 128 && head_dim != 256
        println("head_dim must be 64, 128, or 256")
        return 1
    end
    if section_t < 0 || section_h < 0 || section_w < 0
        println("sections must be non-negative")
        return 1
    end
    half = head_dim ÷ 2
    eps = 1.0f-5
    max_pos = 512

    axis_map = build_axis_map(half, section_h, section_w)
    axis_counts = [count(==(a), axis_map) for a in 0:2]
    if sum(axis_counts) != half
        @printf("axis map does not cover %d lanes\n", half)
        return 1
    end
    span = section_t + section_h + section_w
    if span <= half
        prefix = [count(==(a), view(axis_map, 1:span)) for a in 0:2]
        if prefix != [section_t, section_h, section_w]
            @printf("sections %d %d %d do not match the first %d lanes (%d %d %d)\n", section_t,
                    section_h, section_w, span, prefix[1], prefix[2], prefix[3])
            return 1
        end
    end

    qk_n = tokens * heads * head_dim
    pos_n = 3 * tokens
    cache_n = max_pos * head_dim
    h_q = Vector{UInt16}(undef, qk_n); h_k = similar(h_q)
    h_qw = Vector{UInt16}(undef, head_dim); h_kw = similar(h_qw)
    h_cache = Vector{UInt16}(undef, cache_n)
    h_qo = similar(h_q); h_ko = similar(h_q)
    h_pos = Vector{Int64}(undef, pos_n)

    g = CRand(123)
    rnd() = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * 2.0f0 - 1.0f0
    for i in 1:qk_n
        h_q[i] = f2bf(rnd())
        h_k[i] = f2bf(rnd())
    end
    for i in 1:head_dim
        h_qw[i] = f2bf(0.5f0 + 0.5f0 * rnd())
        h_kw[i] = f2bf(0.5f0 + 0.5f0 * rnd())
    end
    for p in 0:max_pos-1, lane in 0:half-1
        angle = Float32((p + 1) * (lane + 1)) * 0.01f0
        h_cache[p*head_dim+lane+1] = f2bf(ccall((:cosf, "libm.so.6"), Float32, (Float32,), angle))
        h_cache[p*head_dim+half+lane+1] = f2bf(ccall((:sinf, "libm.so.6"), Float32, (Float32,), angle))
    end
    for t in 0:tokens-1
        h_pos[t+1] = (t * 3 + 1) % max_pos
        h_pos[tokens+t+1] = (t * 5 + 4) % max_pos
        h_pos[2*tokens+t+1] = (t * 7 + 9) % max_pos
    end

    d_q = JACC.array(h_q); d_k = JACC.array(h_k)
    d_qw = JACC.array(h_qw); d_kw = JACC.array(h_kw)
    d_cache = JACC.array(h_cache)
    d_qo = JACC.array(UInt16, qk_n); d_ko = JACC.array(UInt16, qk_n)
    d_pos = JACC.array(h_pos)
    d_axis = JACC.array(axis_map)
    v(a) = reinterpret(V4, a)
    d = (v(d_q), v(d_k), v(d_qo), v(d_ko), v(d_qw), v(d_kw), v(d_cache), d_pos,
         reinterpret(I4, d_axis))
    pos_stride = tokens
    hdv = head_dim == 64 ? Val(64) : head_dim == 128 ? Val(128) : Val(256)
    launch_kernel(bs, n = 1) = launch_hd(hdv, bs, d, tokens, heads, pos_stride, eps, n)

    ref = Vector{Float32}(undef, head_dim)
    red = similar(ref); normed = similar(ref)
    nfaults = 0
    for bs in BLOCK_SIZES
        fill!(d_qo, 0x0000)
        fill!(d_ko, 0x0000)
        launch_kernel(bs)
        copyto!(h_qo, d_qo)
        copyto!(h_ko, d_ko)
        nfaults = 0
        for t in 0:tokens-1
            nfaults >= 8 && break
            nfaults = count_faults(bs, "q", h_q, h_qw, h_qo, h_cache, h_pos, axis_map, ref, red,
                                   normed, tokens, heads, head_dim, pos_stride, eps, t, nfaults)
            nfaults = count_faults(bs, "k", h_k, h_kw, h_ko, h_cache, h_pos, axis_map, ref, red,
                                   normed, tokens, heads, head_dim, pos_stride, eps, t, nfaults)
        end
        nfaults != 0 && break
    end

    status = 0
    if nfaults != 0
        status = 1
        println("FAIL")
    else
        println("PASS")
        @printf("tokens %d heads %d head_dim %d sections %d %d %d axes %d %d %d\n", tokens, heads,
                head_dim, section_t, section_h, section_w, axis_counts[1], axis_counts[2],
                axis_counts[3])
        bytes = 4 * qk_n * 2
        for bs in BLOCK_SIZES
            launch_kernel(bs, 100)
            JACC.synchronize()
            t = elapsed_ns(() -> launch_kernel(bs, repeat))
            ms = Float64(t) * 1e-6 / repeat
            gbps = (bytes / ms) / 1e6
            @printf("block_size %4d | Average kernel execution time: %f (ms) | bandwidth %.2f GB/s\n",
                    bs, ms, gbps)
        end
    end
    return status
end

function main(args)
    if length(args) != 7
        println("Usage: main.jl <tokens> <heads> <head_dim> <section_t> <section_h> <section_w> <repeat>")
        println("  head_dim 64, 128, or 256 (Ideogram v4 uses 256)")
        println("  sections are interleaved MRoPE (t, h, w); Ideogram v4 uses 24 20 20")
        return 1
    end
    a = [something(tryparse(Int, s), 0) for s in args]  # atoi
    return run_bench(a...)
end

exit(main(ARGS))
