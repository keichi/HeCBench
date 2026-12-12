# Port of mlaDecode-cuda: MLA decode (MQA, DeepSeek dense shapes) as
# S = scale * Q.K^T (batched GEMM), row softmax + LSE, O = P.V (batched GEMM).
# cublasGemmStridedBatchedEx (BF16 in, FP32 / BF16 out, COMPUTE_32F) ->
# a loop over the batch of LinearAlgebra.mul! on Core.BFloat16 views of the
# JACC arrays (cublasGemmEx with COMPUTE_32F on CUDA; BFloat16 arithmetic comes
# from BFloat16s, which only CUDA.jl loads: CUDA-only, other backends untested).
# The cuBLASLt variant does the same math through cublasLtMatmul: the port runs
# the same mul! loop under that label (no cuBLASLt in Julia without CUDA.jl).
# The block-per-row softmax (warp shuffles + shared memory) becomes 3 launches:
# 32 lanes per row write online (max, sum of exp) partials, one item per row
# folds them (max, 1/sum, lse), 32 lanes per row write P.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, transpose
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const D_V = 512
const D_TAIL = 64
const DIM = D_V + D_TAIL
const PAGE = 64
const NEG_LARGE = -3.4028234663852886f38
const L = Int32(32)   # lanes per softmax row

bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even, no NaN inputs)
    u = reinterpret(UInt32, f)
    return UInt16((u + 0x00007fff + ((u >> 16) & 1)) >> 16)
end

# lane partials of row max and sum of exp (online rescaling)
@inline function softmax_partial(i, S, pm, ps, n::Int32)
    row, lane = divrem((i - 1) % Int32, L)
    base = Int64(row) * n
    m = NEG_LARGE
    s = 0.0f0
    for j in lane:L:n - Int32(1)
        x = @inbounds S[base + j + 1]
        if x > m
            s *= @fastmath exp(m - x)
            m = x
        end
        s += @fastmath exp(x - m)
    end
    @inbounds pm[i] = m
    @inbounds ps[i] = s
    return nothing
end

@inline function softmax_fold(row, pm, ps, rmax, rinv, lse)
    b = (row - 1) * L
    mx = NEG_LARGE
    for t in Int32(1):L
        mx = max(mx, @inbounds pm[b + t])
    end
    v = 0.0f0
    for t in Int32(1):L
        v += @inbounds(ps[b + t]) * @fastmath exp(@inbounds(pm[b + t]) - mx)
    end
    @inbounds rmax[row] = mx
    @inbounds rinv[row] = v > 0.0f0 ? 1.0f0 / v : 0.0f0
    @inbounds lse[row] = v > 0.0f0 ? mx + log(v) : NEG_LARGE
    return nothing
end

@inline function softmax_write(i, S, P, rmax, rinv, n::Int32)
    row, lane = divrem((i - 1) % Int32, L)
    base = Int64(row) * n
    mx = @inbounds rmax[row + 1]
    rv = @inbounds rinv[row + 1]
    for j in lane:L:n - Int32(1)
        p = @fastmath exp(@inbounds(S[base + j + 1]) - mx) * rv
        @inbounds P[base + j + 1] = reinterpret(Core.BFloat16, f32_to_bf16(p))
    end
    return nothing
end

# Column-major operands per request, as the cuBLAS calls in kernel.h
function make_launch(B, H, seqlen, scale, dq, dkv, dout, dlse)
    rows = B * H
    need = rows * seqlen
    dS = JACC.array(Float32, need)
    dP = JACC.array(Core.BFloat16, need)
    pm = JACC.array(Float32, rows * L); ps = JACC.array(Float32, rows * L)
    rmax = JACC.array(Float32, rows); rinv = JACC.array(Float32, rows)
    g1 = map(0:B-1) do b
        K = reshape(view(dkv, b*seqlen*DIM+1:(b+1)*seqlen*DIM), DIM, seqlen)
        Q = reshape(view(dq, b*H*DIM+1:(b+1)*H*DIM), DIM, H)
        C = reshape(view(dS, b*H*seqlen+1:(b+1)*H*seqlen), seqlen, H)
        (C, transpose(K), Q)
    end
    g2 = map(0:B-1) do b
        V = view(reshape(view(dkv, b*seqlen*DIM+1:(b+1)*seqlen*DIM), DIM, seqlen), 1:D_V, :)
        Pm = reshape(view(dP, b*H*seqlen+1:(b+1)*H*seqlen), seqlen, H)
        C = reshape(view(dout, b*H*D_V+1:(b+1)*H*D_V), D_V, H)
        (C, V, Pm)
    end
    n = Int32(seqlen)
    return () -> begin
        for (C, A, Bm) in g1
            mul!(C, A, Bm, scale, 0.0f0)
        end
        JACC.parallel_for(range = rows * L, f = softmax_partial, args = (dS, pm, ps, n),
                          sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = rows, f = softmax_fold, args = (pm, ps, rmax, rinv, dlse),
                          sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = rows * L, f = softmax_write, args = (dS, dP, rmax, rinv, n),
                          sync = false, shmem_size = 0, threads = 256)
        for (C, A, Bm) in g2
            mul!(C, A, Bm, 1.0f0, 0.0f0)
        end
    end
end

function reference(q, kv, out, lse, B, H, seqlen, scale)
    Threads.@threads :dynamic for t in 0:B-1
        ref_request!(q, kv, out, lse, t, H, seqlen, scale)
    end
end

function ref_request!(q, kv, out, lse, t, H, seqlen, scale)
    score = Vector{Float32}(undef, seqlen)
    for h in 0:H-1
        qo = (t * H + h) * DIM
        m = NEG_LARGE
        for j in 0:seqlen-1
            ko = (t * seqlen + j) * DIM
            s = 0.0f0
            @inbounds for d in 1:DIM
                s += q[qo+d] * kv[ko+d]
            end
            s *= scale
            score[j+1] = s
            m = max(m, s)
        end
        l = 0.0f0
        for j in 1:seqlen
            score[j] = exp(score[j] - m); l += score[j]
        end
        linv = l > 0.0f0 ? 1.0f0 / l : 0.0f0
        oo = (t * H + h) * D_V
        for d in 0:D_V-1
            a = 0.0f0
            @inbounds for j in 0:seqlen-1
                a += score[j+1] * kv[(t*seqlen+j)*DIM+d+1]
            end
            out[oo+d+1] = a * linv
        end
        lse[t*H+h+1] = l > 0.0f0 ? m + log(l) : NEG_LARGE
    end
end

function run(B, H, seqlen, repeat, verify)
    scale = 1.0f0 / sqrt(Float32(DIM))
    page_per_seq = (seqlen + PAGE - 1) ÷ PAGE
    num_pages = B * page_per_seq
    @printf("B=%d H=%d seqlen=%d num_pages=%d (DIM=%d, D_V=%d, PAGE=%d)\n",
            B, H, seqlen, num_pages, DIM, D_V, PAGE)
    qElems = B * H * DIM; kvElems = num_pages * PAGE * DIM
    oElems = B * H * D_V; lseElems = B * H

    rng = MT19937(19937)
    hq = Vector{UInt16}(undef, qElems); hkv = Vector{UInt16}(undef, kvElems)
    for i in 1:qElems
        hq[i] = f32_to_bf16(uniform_float(rng, -1.0f0, 1.0f0))
    end
    for i in 1:kvElems
        hkv[i] = f32_to_bf16(uniform_float(rng, -1.0f0, 1.0f0))
    end
    hqf = bf16_to_f32.(hq); hkvf = bf16_to_f32.(hkv)

    dq = JACC.array(reinterpret(Core.BFloat16, hq))
    dkv = JACC.array(reinterpret(Core.BFloat16, hkv))
    dout = JACC.array(Core.BFloat16, oElems)
    dlse = JACC.array(Float32, lseElems)

    flops = 2.0 * B * H * Float64(seqlen) * (DIM + D_V)
    bytes = Float64(B) * seqlen * DIM * 2

    ref = zeros(Float32, oElems); refLse = zeros(Float32, lseElems)
    verify && reference(hqf, hkvf, ref, refLse, B, H, seqlen, scale)

    function verify_out(name)
        verify || return
        hout = bf16_to_f32.(reinterpret(UInt16, Array(dout)))
        hlse = Array(dlse)
        maxAbs = 0.0; maxRel = 0.0; maxLse = 0.0
        for i in 1:oElems
            err = abs(Float64(hout[i]) - ref[i])
            maxAbs = max(maxAbs, err)
            maxRel = max(maxRel, err / (abs(Float64(ref[i])) + 5e-2))
        end
        for i in 1:lseElems
            maxLse = max(maxLse, Float64(abs(hlse[i] - refLse[i])))
        end
        ok = maxAbs < 5e-3 && maxLse < 5e-2
        @printf("  [%s] Verify: out max abs err %.4g, max rel err %.4g, lse max abs err %.4g -> %s\n",
                name, maxAbs, maxRel, maxLse, ok ? "PASS" : "FAIL")
    end

    launch = make_launch(B, H, seqlen, scale, dq, dkv, dout, dlse)
    function bench(name)
        fill!(dout, reinterpret(Core.BFloat16, 0x0000))
        launch()
        JACC.synchronize()
        verify_out(name)
        for w in 1:100
            launch()
        end
        JACC.synchronize()
        t = elapsed_ns() do
            for r in 1:repeat
                launch()
            end
        end
        ms = t * 1e-6 / repeat
        @printf("  [%s] Average kernel time %.3f ms | %.1f GFLOP/s | %.1f GB/s\n",
                name, ms, flops / (ms * 1e6), bytes / (ms * 1e6))
    end
    bench("cublas")
    bench("cublasLt")   # same mul! loop: cuBLASLt is not reachable without CUDA.jl
    GC.gc()
end

function main(args)
    repeat = length(args) > 0 ? parse(Int, args[1]) : 100
    H = 128
    run(64, H, 1024, repeat, true)
    run(128, H, 4096, repeat, true)
    run(32, H, 8192, repeat, true)
    return 0
end

main(ARGS)
