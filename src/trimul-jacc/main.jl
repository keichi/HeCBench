# Port of trimul-cuda: AlphaFold Triangle Multiplicative Update forward pass,
# BF16 GEMM operands with FP32 accumulation.
# - The two fused WMMA (tensor-core) sigmoid-gated dual GEMMs become
#   LinearAlgebra.mul! on Core.BFloat16 arrays into Float32 scratch (cuBLAS
#   gemmEx, COMPUTE_32F, tensor-core kernels on CUDA) plus a JACC epilogue
#   kernel (bias + sigmoid gate + mask + BF16 cast + scatter). Not fused: the
#   proj/gate FP32 values round-trip through memory, which the CUDA kernels avoid.
#   The input-side proj and gate weights are stacked so that one mul! does both.
# - cublasGemmStridedBatchedEx (B*D planes of N x N, BF16 tensor cores) has no
#   generic batched call. A loop of 128 BF16 mul! calls costs ~27 us of host
#   time each (3.4 ms per forward at N=256, vs 0.23 ms for the batched call),
#   so it is a JACC kernel instead (8x8 FP32-FMA register tile per item, vector
#   BF16 loads when N % 8 == 0): this step no longer measures cuBLAS.
# - Warp-per-row LayerNorms become stats (strided lane partials + fold, or one
#   item per gathered row) and an elementwise apply launch.
# BF16 is stored as Core.BFloat16 bits written by own round-to-nearest-even
# helpers; BF16 GEMMs need CUDA.jl's BFloat16 support: CUDA backend only, other
# backends untested. The compute-capability >= 8.0 check is dropped (no device
# attributes in JACC).
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, transpose
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BF16 = Core.BFloat16
const TB = 8  # triangle GEMM register tile (TB x TB outputs per item)

@inline bf16_to_f32(x::BF16) = reinterpret(Float32, UInt32(reinterpret(UInt16, x)) << 16)
@inline function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even, no NaN inputs)
    u = reinterpret(UInt32, f)
    return reinterpret(BF16, ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16)
end

function valid_problem_size(B, N, D, repeat)
    (B <= 0 || N <= 0 || D <= 0 || repeat <= 0) && return false
    D > typemax(Int32) ÷ 2 && return false
    nn = Int64(N) * N
    nn > typemax(Int32) && return false
    rows = Int64(B) * nn
    rows > typemax(Int32) && return false
    Int64(B) * D > typemax(Int32) && return false
    rows > (typemax(UInt64) ÷ 4) ÷ D && return false
    return true
end

make_random_float(g, n) = [Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * 2.0f0 - 1.0f0 for _ in 1:n]

# ---------------------------------------------------------------- CPU reference
sigmoidf_ref(v::Float32) = 1.0f0 / (1.0f0 + exp(-v))

function layernorm_row_ref!(out, oo, inp, io, w, b, D, eps)
    mean = 0.0f0
    for d in 1:D; mean += inp[io+d]; end
    mean /= D
    var = 0.0f0
    for d in 1:D; s = inp[io+d] - mean; var += s * s; end
    var /= D
    rstd = 1.0f0 / sqrt(var + eps)
    for d in 1:D
        out[oo+d] = (inp[io+d] - mean) * rstd * w[d] + b[d]
    end
end

function ref_dual_in!(a, bb, xn, mask, p_in_w, p_in_b, g_in_w, g_in_b, B, N, D)
    Threads.@threads for bi in 0:B*N-1
        b, i = divrem(bi, N)
        for k in 0:N-1
            xo = ((b * N + i) * N + k) * D
            m = mask[(b * N + i) * N + k + 1]
            for c in 0:2D-1
                proj = p_in_b[c+1]; gate = g_in_b[c+1]
                for d in 1:D
                    proj += xn[xo+d] * p_in_w[c*D+d]
                    gate += xn[xo+d] * g_in_w[c*D+d]
                end
                v = sigmoidf_ref(gate) * proj * m
                d = c < D ? c : c - D
                dst = c < D ? a : bb
                dst[((b * D + d) * N + i) * N + k + 1] = v
            end
        end
    end
end

function ref_triangle!(tri, a, bb, B, N, D, outgoing)
    NN = N * N
    Threads.@threads for bd in 0:B*D-1
        o = bd * NN
        for i in 0:N-1, j in 0:N-1
            acc = 0.0f0
            if outgoing
                for k in 0:N-1; acc += a[o+i*N+k+1] * bb[o+j*N+k+1]; end
            else
                for k in 0:N-1; acc += a[o+k*N+i+1] * bb[o+k*N+j+1]; end
            end
            tri[o+i*N+j+1] = acc
        end
    end
end

function ref_ln_out!(xout, tri, w, b, B, N, D, eps)
    Threads.@threads for bi in 0:B*N-1
        bb, i = divrem(bi, N)
        tmp = Vector{Float32}(undef, D)
        for j in 0:N-1
            for d in 0:D-1
                tmp[d+1] = tri[((bb * D + d) * N + i) * N + j + 1]
            end
            layernorm_row_ref!(xout, ((bb * N + i) * N + j) * D, tmp, 0, w, b, D, eps)
        end
    end
end

function ref_gate_out!(out, xn, xout, g_out_w, g_out_b, p_out_w, p_out_b, rows, D)
    Threads.@threads for row in 0:rows-1
        ro = row * D
        for dp in 0:D-1
            gate = g_out_b[dp+1]; proj = p_out_b[dp+1]
            for d in 1:D
                gate += xn[ro+d] * g_out_w[dp*D+d]
                proj += xout[ro+d] * p_out_w[dp*D+d]
            end
            out[ro+dp+1] = sigmoidf_ref(gate) * proj
        end
    end
end

function trimul_forward_ref(x_in, mask, norm_in_w, norm_in_b, p_in_w, p_in_b, g_in_w, g_in_b,
                            norm_out_w, norm_out_b, p_out_w, p_out_b, g_out_w, g_out_b,
                            B, N, D, outgoing, eps)
    NN = N * N
    rows = B * NN
    xn = Vector{Float32}(undef, rows * D)
    a = Vector{Float32}(undef, B * D * NN)
    bb = similar(a); tri = similar(a)
    xout = similar(xn)
    out = similar(xn)
    Threads.@threads for row in 0:rows-1
        layernorm_row_ref!(xn, row * D, x_in, row * D, norm_in_w, norm_in_b, D, eps)
    end
    ref_dual_in!(a, bb, xn, mask, p_in_w, p_in_b, g_in_w, g_in_b, B, N, D)
    ref_triangle!(tri, a, bb, B, N, D, outgoing)
    ref_ln_out!(xout, tri, norm_out_w, norm_out_b, B, N, D, eps)
    ref_gate_out!(out, xn, xout, g_out_w, g_out_b, p_out_w, p_out_b, rows, D)
    return out
end

function verify_result(h, ref, name)
    max_abs = max_rel = max_scaled = sse = sref = 0.0
    for i in eachindex(ref)
        e = abs(Float64(ref[i]) - h[i])
        max_abs = max(max_abs, e)
        max_rel = max(max_rel, e / (abs(Float64(ref[i])) + 1e-6))
        max_scaled = max(max_scaled, e / (1.0 + abs(Float64(ref[i]))))
        sse += e * e
        sref += Float64(ref[i]) * ref[i]
    end
    rms_rel = sqrt(sse / (sref + 1e-12))
    @printf("%s: max_abs=%.4g  max_rel=%.4g  max_scaled=%.4g (tolerance 1e-1)  rms_rel=%.4g (tolerance 5e-2)\n",
            name, max_abs, max_rel, max_scaled, rms_rel)
    return max_scaled < 1e-1 && rms_rel < 5e-2
end

# ---------------------------------------------------------------- device kernels
@inline function sigmoidf_dev(v::Float32)
    v >= 0.0f0 && return 1.0f0 / (1.0f0 + exp(-v))
    e = exp(v)
    return e / (1.0f0 + e)
end

# LayerNorm (CUDA: one warp per row, butterfly sums) as stats + apply launches:
# contig rows: 32 lanes per row write strided partials, a fold launch gives
# mean/rstd; gathered rows (channel stride NN) read coalesced with one item per
# row. The apply launch is one item per element, coalesced BF16 writes.
@inline function ln_partials_kernel(i, x, P, D)
    row, lane = divrem((i - 1) % Int32, Int32(32))
    o = row * D + Int32(1)
    s = ss = 0.0f0
    for d in lane:Int32(32):D-Int32(1)
        @inbounds v = x[o+d]
        s += v; ss += v * v
    end
    @inbounds P[2i-1] = s
    @inbounds P[2i] = ss
    return nothing
end

@inline function ln_stats(s, ss, D, eps)
    mean = s / D
    return mean, 1.0f0 / sqrt(ss / D - mean * mean + eps)
end

@inline function ln_fold_kernel(row, P, stats, D, eps)
    s = ss = 0.0f0
    o = (row - 1) * 64
    for l in 1:2:64
        @inbounds s += P[o+l]
        @inbounds ss += P[o+l+1]
    end
    mean, rstd = ln_stats(s, ss, D, eps)
    @inbounds stats[2row-1] = mean
    @inbounds stats[2row] = rstd
    return nothing
end

@inline gather_base(r0, NN, D) = (r0 ÷ NN) * D * NN + r0 % NN + Int32(1)

@inline function ln_gather_stats_kernel(row, tri, stats, NN, D, eps)
    base = gather_base((row - 1) % Int32, NN, D)
    s = ss = 0.0f0
    for d in Int32(0):D-Int32(1)
        @inbounds v = tri[base+d*NN]
        s += v; ss += v * v
    end
    mean, rstd = ln_stats(s, ss, D, eps)
    @inbounds stats[2row-1] = mean
    @inbounds stats[2row] = rstd
    return nothing
end

@inline function ln_apply_kernel(i, x, y, stats, w, b, NN, D, gather::Bool)
    r0, d = divrem((i - 1) % Int32, D)
    @inbounds v = gather ? x[gather_base(r0, NN, D)+d*NN] : x[i]
    @inbounds mean = stats[2r0+Int32(1)]
    @inbounds rstd = stats[2r0+Int32(2)]
    @inbounds y[i] = f32_to_bf16((v - mean) * rstd * w[d+Int32(1)] + b[d+Int32(1)])
    return nothing
end

# S is rows x 4D column-major: proj in columns 0..2D-1, gate in 2D..4D-1.
@inline function epilogue_in_kernel(i, S, pb, gb, mask, a_out, b_out, rows, D, NN)
    c, m = divrem((i - 1) % Int32, rows)
    twoD = Int32(2) * D
    @inbounds proj = S[c*rows+m+Int32(1)] + pb[c+Int32(1)]
    @inbounds gate = S[(c+twoD)*rows+m+Int32(1)] + gb[c+Int32(1)]
    @inbounds v = sigmoidf_dev(gate) * proj * mask[m+Int32(1)]
    bidx, ik = divrem(m, NN)
    if c < D
        @inbounds a_out[(bidx*D+c)*NN+ik+Int32(1)] = f32_to_bf16(v)
    else
        @inbounds b_out[(bidx*D+c-D)*NN+ik+Int32(1)] = f32_to_bf16(v)
    end
    return nothing
end

# Pt, Gt are D x rows column-major (= out's row-major layout).
@inline function epilogue_out_kernel(i, Pt, Gt, pb, gb, out, D)
    dp = (i - 1) % Int32 % D + Int32(1)
    @inbounds out[i] = sigmoidf_dev(Gt[i] + gb[dp]) * (Pt[i] + pb[dp])
    return nothing
end

# Triangle projection, batched over the B*D planes (cublasGemmStridedBatchedEx):
#   tri[p, i, j] = sum_k A[p, i, k] * Bm[p, j, k], FP32 accumulation in k order,
# A[i, k] = a[i*sa + k*sk] (outgoing: a[i, k]; incoming: a[k, i]), same for b.
# One item per TB x TB output block of one plane; a warp covers 4 x 8 blocks
# (fewer distinct rows per load than 32 blocks of one block row; the block
# counts are padded to multiples of 4 and 8, padding items store nothing).
@inline ldbf(x, idx) = @inbounds bf16_to_f32(x[idx])
@inline function triangle_kernel(it, a, b, tri, N, NN, nbi, nbj, sa, sk)
    p, rem_ = divrem((it - 1) % Int32, nbi * nbj)
    w, l = divrem(rem_, Int32(32))
    wi, wj = divrem(w, nbj >> Int32(3))
    ib = wi * Int32(4) + (l >> Int32(3))
    jb = wj * Int32(8) + (l & Int32(7))
    i0 = ib * Int32(TB); j0 = jb * Int32(TB)
    o = p * NN + Int32(1)
    last = N - Int32(1)
    # rows past N (N not a multiple of TB) read row N-1 and are not stored
    @nexprs 8 r -> ai_r = o + min(i0 + Int32(r - 1), last) * sa
    @nexprs 8 r -> bj_r = o + min(j0 + Int32(r - 1), last) * sa
    @nexprs 8 r -> @nexprs 8 c -> acc_r_c = 0.0f0
    for k in Int32(0):last
        kk = k * sk
        @nexprs 8 r -> av_r = ldbf(a, ai_r + kk)
        @nexprs 8 c -> bv_c = ldbf(b, bj_c + kk)
        @nexprs 8 r -> @nexprs 8 c -> acc_r_c = muladd(av_r, bv_c, acc_r_c)
    end
    @nexprs 8 r -> @nexprs 8 c -> begin
        if i0 + Int32(r - 1) < N && j0 + Int32(c - 1) < N
            @inbounds tri[o + (i0 + Int32(r - 1)) * N + j0 + Int32(c - 1)] = acc_r_c
        end
    end
    return nothing
end

# Vector-load variants for N % 8 == 0 (the subset sizes): BF16 pairs unpacked
# from UInt32 words. Incoming: 16-byte loads of 8 consecutive i (or j) per k.
# Outgoing: 8-byte loads of 4 consecutive k per row.
@inline bflo(w::UInt32) = reinterpret(Float32, w << 16)
@inline bfhi(w::UInt32) = reinterpret(Float32, w & 0xffff0000)

@inline function tri_block(it, N, nbi, nbj)
    p, rem_ = divrem((it - 1) % Int32, nbi * nbj)
    w, l = divrem(rem_, Int32(32))
    wi, wj = divrem(w, nbj >> Int32(3))
    ib = wi * Int32(4) + (l >> Int32(3))
    jb = wj * Int32(8) + (l & Int32(7))
    return p, ib * Int32(TB), jb * Int32(TB)
end

# Store the acc_r_c block (rows/columns past N are padding).
macro store_block()
    esc(quote
        @nexprs 8 r -> @nexprs 8 c -> begin
            if i0 + Int32(r - 1) < N && j0 + Int32(c - 1) < N
                @inbounds tri[o + Int32(1) + (i0 + Int32(r - 1)) * N + j0 + Int32(c - 1)] = acc_r_c
            end
        end
    end)
end

@inline function triangle_in_vec_kernel(it, a16, b16, tri, N, NN, nbi, nbj)
    p, i0, j0 = tri_block(it, N, nbi, nbj)
    o = p * NN
    ia = (o + min(i0, N - Int32(8))) >> Int32(3) + Int32(1)
    jb = (o + min(j0, N - Int32(8))) >> Int32(3) + Int32(1)
    n8 = N >> Int32(3)
    @nexprs 8 r -> @nexprs 8 c -> acc_r_c = 0.0f0
    for k in Int32(0):N-Int32(1)
        @inbounds va = a16[ia + k * n8]
        @inbounds vb = b16[jb + k * n8]
        @nexprs 4 q -> (av_{2q-1} = bflo(va[q].value); av_{2q} = bfhi(va[q].value))
        @nexprs 4 q -> (bv_{2q-1} = bflo(vb[q].value); bv_{2q} = bfhi(vb[q].value))
        @nexprs 8 r -> @nexprs 8 c -> acc_r_c = muladd(av_r, bv_c, acc_r_c)
    end
    @store_block
    return nothing
end

@inline function triangle_out_vec_kernel(it, a8, b8, tri, N, NN, nbi, nbj)
    p, i0, j0 = tri_block(it, N, nbi, nbj)
    o = p * NN
    last = N - Int32(1)
    n4 = N >> Int32(2)
    @nexprs 8 r -> ia_r = (o + min(i0 + Int32(r - 1), last) * N) >> Int32(2) + Int32(1)
    @nexprs 8 c -> jb_c = (o + min(j0 + Int32(c - 1), last) * N) >> Int32(2) + Int32(1)
    @nexprs 8 r -> @nexprs 8 c -> acc_r_c = 0.0f0
    for kq in Int32(0):n4-Int32(1)
        @nexprs 8 r -> begin
            @inbounds va = a8[ia_r + kq]
            a_r_1 = bflo(va[1].value); a_r_2 = bfhi(va[1].value)
            a_r_3 = bflo(va[2].value); a_r_4 = bfhi(va[2].value)
        end
        @nexprs 8 c -> begin
            @inbounds vb = b8[jb_c + kq]
            b_c_1 = bflo(vb[1].value); b_c_2 = bfhi(vb[1].value)
            b_c_3 = bflo(vb[2].value); b_c_4 = bfhi(vb[2].value)
        end
        @nexprs 4 s -> @nexprs 8 r -> @nexprs 8 c -> acc_r_c = muladd(a_r_s, b_c_s, acc_r_c)
    end
    @store_block
    return nothing
end
mat(buf, off, r, c) = reshape(view(buf, off+1:off+r*c), r, c)

function trimul_forward(d, B, N, D, eps, outgoing)
    NN = N * N
    rows = B * NN
    rows32, D32, NN32 = Int32(rows), Int32(D), Int32(NN)
    JACC.parallel_for(range = rows * 32, f = ln_partials_kernel,
        args = (d.x, d.P, D32), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows, f = ln_fold_kernel,
        args = (d.P, d.stats, D32, eps), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows * D, f = ln_apply_kernel,
        args = (d.x, d.xn, d.stats, d.norm_in_w, d.norm_in_b, NN32, D32, false), sync = false, shmem_size = 0)
    # proj|gate (rows x 4D) = xn (rows x D) * [p_in; g_in]^T
    mul!(d.S_in, transpose(d.Xn), d.Win)
    JACC.parallel_for(range = rows * 2D, f = epilogue_in_kernel,
        args = (d.S_in, d.p_in_b, d.g_in_b, d.mask, d.a, d.b, rows32, D32, NN32), sync = false, shmem_size = 0)
    nbi = cld(cld(N, TB), 4) * 4
    nbj = cld(cld(N, TB), 8) * 8
    if N % 8 != 0
        sa, sk = outgoing ? (Int32(N), Int32(1)) : (Int32(1), Int32(N))
        JACC.parallel_for(range = B * D * nbi * nbj, f = triangle_kernel,
            args = (d.a, d.b, d.tri, Int32(N), NN32, Int32(nbi), Int32(nbj), sa, sk), sync = false, shmem_size = 0)
    elseif outgoing
        JACC.parallel_for(range = B * D * nbi * nbj, f = triangle_out_vec_kernel,
            args = (d.a8, d.b8, d.tri, Int32(N), NN32, Int32(nbi), Int32(nbj)), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = B * D * nbi * nbj, f = triangle_in_vec_kernel,
            args = (d.a16, d.b16, d.tri, Int32(N), NN32, Int32(nbi), Int32(nbj)), sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = rows, f = ln_gather_stats_kernel,
        args = (d.tri, d.stats, NN32, D32, eps), sync = false, shmem_size = 0)
    JACC.parallel_for(range = rows * D, f = ln_apply_kernel,
        args = (d.tri, d.xout, d.stats, d.norm_out_w, d.norm_out_b, NN32, D32, true), sync = false, shmem_size = 0)
    mul!(d.Pt, transpose(d.Wpo), d.Xout)
    mul!(d.Gt, transpose(d.Wgo), d.Xn)
    JACC.parallel_for(range = rows * D, f = epilogue_out_kernel,
        args = (d.Pt, d.Gt, d.p_out_b, d.g_out_b, d.out, D32), sync = false, shmem_size = 0)
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <batch> <seq_len> <hidden_dim> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    B, N, D, repeat = parse.(Int, args)
    if !valid_problem_size(B, N, D, repeat)
        println("Invalid arguments: <batch>, <seq_len>, <hidden_dim> and <repeat> " *
                "must be positive, and all derived sizes must fit their types")
        exit(1)
    end
    eps = 1.0f-5
    xsz = B * N * N * D
    msz = B * N * N
    NN = N * N
    rows = msz

    g = CRand(0)
    x = make_random_float(g, xsz)
    mask = Vector{Float32}(undef, msz)
    for i in 1:msz
        mask[i] = (Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)) > 0.1f0 ? 1.0f0 : 0.0f0
    end
    norm_in_w = make_random_float(g, D)
    norm_in_b = make_random_float(g, D)
    p_in_w = make_random_float(g, 2D * D)
    p_in_b = make_random_float(g, 2D)
    g_in_w = make_random_float(g, 2D * D)
    g_in_b = make_random_float(g, 2D)
    norm_out_w = make_random_float(g, D)
    norm_out_b = make_random_float(g, D)
    p_out_w = make_random_float(g, D * D)
    p_out_b = make_random_float(g, D)
    g_out_w = make_random_float(g, D * D)
    g_out_b = make_random_float(g, D)

    dev_bf(v) = JACC.array(f32_to_bf16.(v))
    win = dev_bf(vcat(p_in_w, g_in_w))  # (4D, D) row-major
    p_out_bf = dev_bf(p_out_w)
    g_out_bf = dev_bf(g_out_w)
    xn = JACC.array(BF16, xsz); xout = JACC.array(BF16, xsz)
    a = JACC.array(BF16, xsz); b = JACC.array(BF16, xsz)
    tri = JACC.array(Float32, xsz)
    S = JACC.array(Float32, 4 * D * rows)  # proj/gate scratch (the CUDA kernels keep it on chip)
    d = (x = JACC.array(x), mask = JACC.array(mask), tri = tri, out = JACC.array(Float32, xsz),
         xn = xn, xout = xout, a = a, b = b,
         Xn = mat(xn, 0, D, rows), Xout = mat(xout, 0, D, rows), Win = mat(win, 0, D, 4D),
         Wpo = mat(p_out_bf, 0, D, D), Wgo = mat(g_out_bf, 0, D, D),
         S_in = mat(S, 0, rows, 4D), Pt = mat(S, 0, D, rows), Gt = mat(S, D * rows, D, rows),
         a8 = reinterpret(NTuple{2, VecElement{UInt32}}, a), b8 = reinterpret(NTuple{2, VecElement{UInt32}}, b),
         a16 = reinterpret(NTuple{4, VecElement{UInt32}}, a), b16 = reinterpret(NTuple{4, VecElement{UInt32}}, b),
         P = JACC.array(Float32, 64 * rows), stats = JACC.array(Float32, 2 * rows),
         norm_in_w = JACC.array(norm_in_w), norm_in_b = JACC.array(norm_in_b),
         p_in_b = JACC.array(p_in_b), g_in_b = JACC.array(g_in_b),
         norm_out_w = JACC.array(norm_out_w), norm_out_b = JACC.array(norm_out_b),
         p_out_b = JACC.array(p_out_b), g_out_b = JACC.array(g_out_b))
    JACC.synchronize()

    errors = 0
    h = Vector{Float32}(undef, xsz)
    for outgoing in (1, 0)
        dir = outgoing == 1 ? "outgoing" : "incoming"
        ref = trimul_forward_ref(x, mask, norm_in_w, norm_in_b, p_in_w, p_in_b, g_in_w, g_in_b,
                                 norm_out_w, norm_out_b, p_out_w, p_out_b, g_out_w, g_out_b,
                                 B, N, D, outgoing == 1, eps)
        fill!(d.out, 0.0f0)
        trimul_forward(d, B, N, D, eps, outgoing == 1)
        copyto!(h, 1, d.out, 1, xsz)
        verify_result(h, ref, dir) || (errors += 1)

        t = elapsed_ns(() -> for _ in 1:repeat; trimul_forward(d, B, N, D, eps, outgoing == 1); end)
        @printf("Average execution time of trimul (%s): %f (us)\n", dir, t * 1e-3 / repeat)
    end
    println(errors == 0 ? "PASS" : "FAIL")
end

main(ARGS)
