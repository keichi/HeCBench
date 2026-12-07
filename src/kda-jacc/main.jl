# kda: KDA (Kimi Delta Attention) fused recurrent forward pass.
# Ported from kda-omp (one work item per state column); the bf16 data type,
# the output text and the checks follow kda-cuda.
# Usage: julia --project=../jacc-common main.jl <batch size> <sequence length> <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_HEADS = 96     # number of key/query heads (H)
const NUM_V_HEADS = 96   # number of value heads (HV), must be a multiple of H
const HEAD_K = 128       # key/query head dimension (K); the kernel unrolls 128 state registers
const HEAD_V = 128       # value head dimension (V)
const KDA_VERIFY_T = 16
const KDA_WARMUP = 100

# bfloat16 stored as UInt16 (__float2bfloat16: round to nearest even)
@inline bf2f(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
@inline function f2bf(x::Float32)
    u = reinterpret(UInt32, x)
    isnan(x) && return UInt16(0x7fc0)
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# The CUDA kernel splits each state column over 32 lanes (warp shuffles) and
# stages q, k, exp(g) per token tile in shared memory. As in the OpenMP
# version, each work item here owns one whole state column S[:, vd] (128
# registers) and reads q/k/g itself (the same addresses across a warp), so it
# evaluates exp(g) once per column instead of once per block.
@inline function kda_kernel(idx, q, k, v, g, beta, o, h_final, store_h_final::Bool, scale::Float32,
                            T::Int32, T_stride::Int32, H::Int32, HV::Int32, V::Int32, G::Int32)
    bh, vd = divrem((idx - 1) % Int32, V)
    b, hv = divrem(bh, HV)
    h = hv ÷ G
    NK = Int32(HEAD_K)
    @nexprs 128 i -> s_i = 0.0f0
    for t in Int32(0):(T - Int32(1))
        tb = b * T_stride + t
        qk_base = (tb * H + h) * NK
        g_base = (tb * HV + hv) * NK
        v_base = (tb * HV + hv) * V + vd + Int32(1)
        prediction = 0.0f0
        @inbounds @nexprs 128 i -> begin
            s_i *= @fastmath exp(g[g_base + Int32(i)])  # __expf
            prediction = fma(bf2f(k[qk_base + Int32(i)]), s_i, prediction)
        end
        @inbounds u = bf2f(v[v_base]) - prediction
        @inbounds bb = bf2f(beta[tb * HV + hv + Int32(1)])
        acc = 0.0f0
        @inbounds @nexprs 128 i -> begin
            s_i = fma(bb * bf2f(k[qk_base + Int32(i)]), u, s_i)
            acc = fma(bf2f(q[qk_base + Int32(i)]) * scale, s_i, acc)
        end
        @inbounds o[v_base] = f2bf(acc)
    end
    if store_h_final
        hbase = (b * HV + hv) * NK
        @inbounds @nexprs 128 i -> h_final[(hbase + Int32(i - 1)) * V + vd + Int32(1)] = s_i
    end
    return nothing
end

function kda_launch!(d, store_h_final, scale, B, T, H, HV, V, G, T_stride = T)
    JACC.parallel_for(range = Int(B) * Int(HV) * Int(V), f = kda_kernel,
                      args = (d.q, d.k, d.v, d.g, d.beta, d.o, d.ht, store_h_final, scale,
                              Int32(T), Int32(T_stride), Int32(H), Int32(HV), Int32(V), Int32(G)),
                      sync = false, shmem_size = 0)
end

# reference.h: double precision, o accumulated in float as in the original
function reference_kda!(o, h_final, q, k, v, g, beta, scale::Float64, B, T, H, HV, K, V, G, T_stride)
    Threads.@threads for bhv in 0:(B * HV - 1)
        b, hv = divrem(bhv, HV)
        h = hv ÷ G
        S = zeros(Float64, K * V)
        u = Vector{Float64}(undef, V)
        for t in 0:(T - 1)
            t_in = b * T_stride + t
            q_i = (t_in * H + h) * K
            k_i = q_i
            g_i = (t_in * HV + hv) * K
            v_i = (t_in * HV + hv) * V
            b_i = Float64(beta[t_in * HV + hv + 1])
            o_i = v_i
            for vd in 1:V
                u[vd] = Float64(v[v_i + vd])
            end
            for kk in 0:(K - 1)
                decay = exp(Float64(g[g_i + kk + 1]))
                kv = Float64(k[k_i + kk + 1])
                for vd in 1:V
                    S[kk * V + vd] *= decay
                    u[vd] -= kv * S[kk * V + vd]
                end
            end
            for vd in 1:V
                o[o_i + vd] = 0.0f0
            end
            for kk in 0:(K - 1)
                bk = b_i * Float64(k[k_i + kk + 1])
                qk = scale * Float64(q[q_i + kk + 1])
                for vd in 1:V
                    S[kk * V + vd] += bk * u[vd]
                    o[o_i + vd] = Float32(Float64(o[o_i + vd]) + qk * S[kk * V + vd])
                end
            end
        end
        hf = bhv * K * V
        for idx in 1:(K * V)
            h_final[hf + idx] = Float32(S[idx])
        end
    end
end

function max_abs_error(actual, expected, off, count)
    maximum = 0.0
    for i in (off + 1):(off + count)
        (isfinite(actual[i]) && isfinite(expected[i])) || return 1.0e300
        maximum = max(maximum, abs(Float64(actual[i]) - Float64(expected[i])))
    end
    return maximum
end

function max_abs_error_time_prefix(actual, expected, B, T, T_check, inner)
    maximum = 0.0
    for b in 0:(B - 1), t in 0:(T_check - 1)
        maximum = max(maximum, max_abs_error(actual, expected, (b * T + t) * inner, inner))
    end
    return maximum
end

function parse_positive_int(text, name)
    v = tryparse(Int, text)
    if v === nothing || v <= 0 || v > typemax(Int32)
        @printf(stderr, "Error: %s must be a positive integer (got '%s')\n", name, text)
        exit(1)
    end
    return v
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <batch size> <sequence length> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    B = parse_positive_int(args[1], "batch size")
    T = parse_positive_int(args[2], "sequence length")
    repeat = parse_positive_int(args[3], "repeat")

    H, HV, K, V = NUM_HEADS, NUM_V_HEADS, HEAD_K, HEAD_V
    if HV % H != 0
        @printf("Error: NUM_V_HEADS (%d) must be a multiple of NUM_HEADS (%d)\n", HV, H)
        exit(1)
    end
    G = HV ÷ H
    scale = 1.0f0 / sqrt(Float32(K))

    println("KDA fused recurrent forward")
    @printf("B=%d T=%d H=%d HV=%d K=%d V=%d (G=%d), repeat=%d\n", B, T, H, HV, K, V, G, repeat)
    println("dtype: q/k/v/beta/o=bf16  g/state=fp32")

    qk_elems = B * T * H * K
    v_elems = B * T * HV * V
    g_elems = B * T * HV * K
    beta_elems = B * T * HV
    st_elems = B * HV * K * V
    @assert max(qk_elems, v_elems, g_elems, st_elems) <= typemax(Int32) "sizes exceed 32-bit indexing"

    gen = MT19937(19937)
    q = Vector{Float32}(undef, qk_elems); k = similar(q)
    for i in 1:qk_elems
        q[i] = uniform_float(gen, -1.0f0, 1.0f0)
        k[i] = uniform_float(gen, -1.0f0, 1.0f0)
    end
    v = Float32[uniform_float(gen, -1.0f0, 1.0f0) for _ in 1:v_elems]
    g = Float32[uniform_float(gen, -0.25f0, 0.0f0) for _ in 1:g_elems]
    beta = Float32[uniform_float(gen, 0.0f0, 1.0f0) for _ in 1:beta_elems]

    # L2-normalize each k head-vector
    for base in 0:K:(qk_elems - 1)
        nrm = 0.0f0
        for i in 1:K
            nrm += k[base + i] * k[base + i]
        end
        nrm = 1.0f0 / sqrt(nrm + 1.0f-6)
        for i in 1:K
            k[base + i] *= nrm
        end
    end

    q_bf, k_bf, v_bf, beta_bf = f2bf.(q), f2bf.(k), f2bf.(v), f2bf.(beta)
    q, k, v, beta = bf2f.(q_bf), bf2f.(k_bf), bf2f.(v_bf), bf2f.(beta_bf)

    d = (q = JACC.array(q_bf), k = JACC.array(k_bf), v = JACC.array(v_bf), g = JACC.array(g),
         beta = JACC.array(beta_bf), o = JACC.zeros(UInt16, v_elems), ht = JACC.zeros(Float32, st_elems))

    println("Launch shape for JACC backend: one work item per state column (",
            B * HV * V, " items)")

    T_check = min(T, KDA_VERIFY_T)
    @printf("Verify T=%d (timed T=%d)\n", T_check, T)

    kda_launch!(d, true, scale, B, T_check, H, HV, V, G, T)
    o = bf2f.(Array(d.o))
    ht = Array(d.ht)

    o_ref = zeros(Float32, v_elems)
    ht_ref = zeros(Float32, st_elems)
    ref_ms = @elapsed(reference_kda!(o_ref, ht_ref, q, k, v, g, beta, Float64(scale),
                                     B, T_check, H, HV, K, V, G, T)) * 1e3
    @printf("Reference (CPU) time: %.3f ms\n", ref_ms)

    max_err_o = max_abs_error_time_prefix(o, o_ref, B, T, T_check, HV * V)
    max_err_h = max_abs_error(ht, ht_ref, 0, st_elems)
    @printf("Max abs error: output=%e  final_state=%e\n", max_err_o, max_err_h)

    tol = 1e-2
    ok = (max_err_o < tol) && (max_err_h < tol)
    println(ok ? "PASS" : "FAIL")

    for _ in 1:KDA_WARMUP  # warmup
        kda_launch!(d, false, scale, B, T, H, HV, V, G)
    end
    t = elapsed_ns() do
        for _ in 1:repeat
            kda_launch!(d, false, scale, B, T, H, HV, V, G)
        end
    end
    @printf("Average kernel execution time: %.3f ms\n", t * 1e-6 / repeat)

    ok || exit(1)
end

main(ARGS)
