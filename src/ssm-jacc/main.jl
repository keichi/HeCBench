import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kBatch = Int32(32)
const kDim = Int32(2048)
const kDstate = Int32(8)
const kSeqLen = Int32(1024)
const kNT = 128
const kNI = 4
const CHUNK = kNT * kNI
const SEG = Int32(32)  # sequence positions per work item in the chunked (vllm-style) path

@inline softplus_f(x) = (x > 20.0f0) ? x : @fastmath log(1.0f0 + exp(x))
@inline silu_f(x) = x / (1.0f0 + @fastmath exp(-x))

# ---------------------------------------------------------------------------
# Base kernel: one item per (b, d), sequential over the sequence
# ---------------------------------------------------------------------------
@inline function selective_scan_base(t, u, delta, A, B, C, D_vec, delta_bias, z,
                                     batch, dim, seqlen, ssm_states, y)
    b, d = divrem((t - 1) % Int32, dim)
    db = delta_bias[d+1]
    Dv = D_vec[d+1]
    sb = b * dim * kDstate + d * kDstate
    @nexprs 8 n -> h_n = ssm_states[sb+n]
    ub = b * dim * seqlen + d * seqlen
    Bb = b * kDstate * seqlen
    for l in Int32(1):seqlen
        u_v = u[ub+l]
        dt = softplus_f(delta[ub+l] + db)
        yv = Dv * u_v
        @nexprs 8 n -> begin
            dA = @fastmath exp(dt * A[d*kDstate+n])
            dB = dt * B[Bb+(n-1)*seqlen+l]
            h_n = dA * h_n + dB * u_v
            yv += C[Bb+(n-1)*seqlen+l] * h_n
        end
        yv *= silu_f(z[ub+l])
        y[ub+l] = yv
    end
    @nexprs 8 n -> ssm_states[sb+n] = h_n
    return nothing
end

# ---------------------------------------------------------------------------
# vllm-style kernel. The cub::BlockScan over (a, b) pairs within a chunk
# becomes three launches: per-segment aggregates (SEG positions per item),
# a serial scan of the segment aggregates per (b, d, n) that also writes the
# per-chunk carries (running_prefix) and the final state, and a recompute
# pass that runs the recurrence from each segment's incoming state.
# Consecutive items take consecutive d (B and C loads are uniform), and
# u, delta, z, y move as float4 like the original's tiles.
# ---------------------------------------------------------------------------
const V4 = NTuple{4, VecElement{Float32}}

@inline function seg_index(t, dim, nseg)
    bs, d = divrem((t - 1) % Int32, dim)
    b, s = divrem(bs, nseg)
    return b, s, d
end

@inline function seg_aggregate(t, u4, delta4, A, B, delta_bias, dim, seqlen, nseg, agg_a, agg_c)
    b, s, d = seg_index(t, dim, nseg)
    db = delta_bias[d+1]
    ub4 = ((b * dim + d) * seqlen + s * SEG) ÷ Int32(4)
    Bb = b * kDstate * seqlen + s * SEG
    @nexprs 8 n -> (a_n = 1.0f0; c_n = 0.0f0; An_n = A[d*kDstate+n])
    for j4 in Int32(0):SEG÷Int32(4)-Int32(1)
        uv = u4[ub4+j4+1]; dv = delta4[ub4+j4+1]
        @nexprs 4 q -> begin
            j = j4 * Int32(4) + q
            u_v = uv[q].value
            dt = softplus_f(dv[q].value + db)
            @nexprs 8 n -> begin
                a_bar = @fastmath exp(dt * An_n)
                b_bar = dt * B[Bb+(n-1)*seqlen+j] * u_v
                # (a, c) <- (a, c) ∘ (a_bar, b_bar), the original's ScanOp
                a_n = a_bar * a_n
                c_n = a_bar * c_n + b_bar
            end
        end
    end
    @nexprs 8 n -> begin
        o = ((b * nseg + s) * kDstate + (n - 1)) * dim + d + 1
        agg_a[o] = a_n
        agg_c[o] = c_n
    end
    return nothing
end

@inline function seg_scan(t, agg_a, agg_c, ssm_states, carry_a, carry_b, dim, nseg,
                          segs_per_chunk, n_chunks)
    bn, d = divrem((t - 1) % Int32, dim)
    b, n = divrem(bn, kDstate)
    bd = b * dim + d
    k = bd * kDstate + n
    ca = 1.0f0
    cb = ssm_states[k+1]
    for s in Int32(0):nseg-Int32(1)
        o = ((b * nseg + s) * kDstate + n) * dim + d + 1
        a = agg_a[o]; c = agg_c[o]
        agg_c[o] = cb  # incoming state of segment s
        ca = a * ca
        cb = a * cb + c
        if (s + Int32(1)) % segs_per_chunk == 0 || s == nseg - Int32(1)
            chunk = s ÷ segs_per_chunk
            ci = bd * kDstate * n_chunks + n * n_chunks + chunk + 1
            carry_a[ci] = ca
            carry_b[ci] = cb
        end
    end
    ssm_states[k+1] = cb
    return nothing
end

@inline function seg_output(t, u4, delta4, A, B, C, D_vec, delta_bias, z4, agg_c, dim, seqlen,
                            nseg, y4)
    b, s, d = seg_index(t, dim, nseg)
    db = delta_bias[d+1]
    Dv = D_vec[d+1]
    ub4 = ((b * dim + d) * seqlen + s * SEG) ÷ Int32(4)
    Bb = b * kDstate * seqlen + s * SEG
    @nexprs 8 n -> (h_n = agg_c[((b*nseg+s)*kDstate+(n-1))*dim+d+1]; An_n = A[d*kDstate+n])
    for j4 in Int32(0):SEG÷Int32(4)-Int32(1)
        uv = u4[ub4+j4+1]; dv = delta4[ub4+j4+1]; zv = z4[ub4+j4+1]
        @nexprs 4 q -> begin
            j = j4 * Int32(4) + q
            u_v = uv[q].value
            dt = softplus_f(dv[q].value + db)
            yv = Dv * u_v
            @nexprs 8 n -> begin
                a_bar = @fastmath exp(dt * An_n)
                b_bar = dt * B[Bb+(n-1)*seqlen+j] * u_v
                h_n = a_bar * h_n + b_bar
                yv += C[Bb+(n-1)*seqlen+j] * h_n
            end
            y_q = yv * silu_f(zv[q].value)
        end
        y4[ub4+j4+1] = (VecElement(y_1), VecElement(y_2), VecElement(y_3), VecElement(y_4))
    end
    return nothing
end

function launch_vllm(d, agg_a, agg_c, carry_a, carry_b, n_chunks)
    nseg = kSeqLen ÷ SEG
    nitems = Int(kBatch) * kDim * nseg
    u4 = reinterpret(V4, d.u); delta4 = reinterpret(V4, d.delta)
    z4 = reinterpret(V4, d.z); y4 = reinterpret(V4, d.y)
    JACC.parallel_for(range = nitems, f = seg_aggregate,
                      args = (u4, delta4, d.A, d.B, d.dbias, kDim, kSeqLen, nseg, agg_a, agg_c),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(kBatch) * kDim * kDstate, f = seg_scan,
                      args = (agg_a, agg_c, d.states, carry_a, carry_b, kDim, nseg,
                              Int32(CHUNK ÷ SEG), Int32(n_chunks)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = nitems, f = seg_output,
                      args = (u4, delta4, d.A, d.B, d.C, d.D, d.dbias, z4, agg_c, kDim, kSeqLen,
                              nseg, y4),
                      sync = false, shmem_size = 0)
end

launch_base(d) = JACC.parallel_for(range = Int(kBatch) * kDim, f = selective_scan_base,
                                   args = (d.u, d.delta, d.A, d.B, d.C, d.D, d.dbias, d.z,
                                           kBatch, kDim, kSeqLen, d.states, d.y),
                                   sync = false, shmem_size = 0)

# ---------------------------------------------------------------------------
# Host reference (reference.h)
# ---------------------------------------------------------------------------
softplus_f_ref(x) = (x > 20.0f0) ? x : log(1.0f0 + exp(x))
silu_f_ref(x) = x / (1.0f0 + exp(-x))

function selective_scan_ref(u, delta, A, B, C, D_vec, delta_bias, z, batch, dim, dstate, seqlen,
                            ssm_states, y)
    Threads.@threads for b in 0:batch-1
        h = zeros(Float32, dstate)
        @inbounds for d in 0:dim-1
            for n in 0:dstate-1
                h[n+1] = ssm_states[b*dim*dstate+d*dstate+n+1]
            end
            db = delta_bias[d+1]
            Dv = D_vec[d+1]
            for l in 0:seqlen-1
                u_v = u[b*dim*seqlen+d*seqlen+l+1]
                dt = delta[b*dim*seqlen+d*seqlen+l+1] + db
                dt = softplus_f_ref(dt)
                yv = Dv * u_v
                for n in 0:dstate-1
                    dA = exp(dt * A[d*dstate+n+1])
                    dB = dt * B[b*dstate*seqlen+n*seqlen+l+1]
                    h[n+1] = dA * h[n+1] + dB * u_v
                    yv += C[b*dstate*seqlen+n*seqlen+l+1] * h[n+1]
                end
                yv *= silu_f_ref(z[b*dim*seqlen+d*seqlen+l+1])
                y[b*dim*seqlen+d*seqlen+l+1] = yv
            end
            for n in 0:dstate-1
                ssm_states[b*dim*dstate+d*dstate+n+1] = h[n+1]
            end
        end
    end
end

function fill_rand(g, n, lo, hi)
    return Float32[lo + (hi - lo) * (Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)) for _ in 1:n]
end

function max_abs_err(a, b)
    e = 0.0f0
    for i in eachindex(a)
        e = max(e, abs(a[i] - b[i]))
    end
    return e
end

function print_result(label, err_y, err_s, tol)
    @printf("  %-22s  err_y=%.3e  err_s=%.3e  %s\n", label, err_y, err_s,
            (err_y < tol && err_s < tol) ? "PASS" : "FAIL")
end

function dev(a)
    d = JACC.array(eltype(a), length(a))
    copyto!(d, a)
    return d
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])
    batch, dim, dstate, seqlen = Int(kBatch), Int(kDim), Int(kDstate), Int(kSeqLen)
    @printf("  batch=%d  dim=%d  dstate=%d  seqlen=%d  z=%s\n\n", batch, dim, dstate, seqlen, "yes")

    N_udz = batch * dim * seqlen
    N_A = dim * dstate
    N_BC = batch * dstate * seqlen
    N_D = dim
    N_st = batch * dim * dstate

    g = CRand(19937)
    h_u = fill_rand(g, N_udz, -1.0f0, 1.0f0)
    h_delta = fill_rand(g, N_udz, -1.0f0, 1.0f0)
    h_A = fill_rand(g, N_A, -1.0f0, 0.0f0)
    h_B = fill_rand(g, N_BC, -1.0f0, 1.0f0)
    h_C = fill_rand(g, N_BC, -1.0f0, 1.0f0)
    h_D = fill_rand(g, N_D, -1.0f0, 1.0f0)
    h_dbias = fill_rand(g, N_D, -1.0f0, 1.0f0)
    h_z = fill_rand(g, N_udz, -2.0f0, 2.0f0)
    h_states0 = zeros(Float32, N_st)

    h_s_ref = copy(h_states0)
    h_y_ref = zeros(Float32, N_udz)
    selective_scan_ref(h_u, h_delta, h_A, h_B, h_C, h_D, h_dbias, h_z, batch, dim, dstate, seqlen,
                       h_s_ref, h_y_ref)

    d = (u = dev(h_u), delta = dev(h_delta), A = dev(h_A), B = dev(h_B), C = dev(h_C), D = dev(h_D),
         dbias = dev(h_dbias), z = dev(h_z), states = dev(h_states0), y = JACC.array(Float32, N_udz))

    launch_base(d)
    h_y_n = Array(d.y)
    h_s_n = Array(d.states)

    copyto!(d.states, h_states0)
    n_chunks = cld(seqlen, CHUNK)
    @assert seqlen % SEG == 0 && CHUNK % SEG == 0  # segments never straddle chunks
    N_carry = batch * dim * dstate * n_chunks
    agg_a = JACC.array(Float32, N_st * (seqlen ÷ SEG))
    agg_c = JACC.array(Float32, N_st * (seqlen ÷ SEG))
    carry_a = JACC.zeros(Float32, N_carry)
    carry_b = JACC.zeros(Float32, N_carry)
    launch_vllm(d, agg_a, agg_c, carry_a, carry_b, n_chunks)
    h_y_v = Array(d.y)
    h_s_v = Array(d.states)
    finalize(carry_a); finalize(carry_b)

    TOL = 1.0f-3
    @printf("  Results vs reference (tolerance=%.0e):\n", TOL)
    print_result("Base kernel", max_abs_err(h_y_ref, h_y_n), max_abs_err(h_s_ref, h_s_n), TOL)
    print_result("VLLM-style kernel", max_abs_err(h_y_ref, h_y_v), max_abs_err(h_s_ref, h_s_v), TOL)

    time = elapsed_ns() do
        for i in 1:repeat
            launch_base(d)
        end
    end
    @printf("Average execution time of base kernel %f (ms)\n", (time * 1.0f-6) / repeat)

    # as in the original, carry buffers are allocated and zeroed every repetition
    time = elapsed_ns() do
        for i in 1:repeat
            ca = JACC.zeros(Float32, N_carry)
            cb = JACC.zeros(Float32, N_carry)
            launch_vllm(d, agg_a, agg_c, ca, cb, n_chunks)
            JACC.synchronize()
            finalize(ca); finalize(cb)
        end
    end
    @printf("Average execution time of vllm-style kernel %f (ms)\n", (time * 1.0f-6) / repeat)
    return 0
end

exit(main(ARGS))
