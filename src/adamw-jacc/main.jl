# adamw: fused AdamW step with 4-bit block-quantized moments (64-element
# blocks with per-block absmax scales). Ported from adamw-cuda (adamw-omp
# has the same kernel; the block absmax uses cub::BlockReduce in -cuda).
# Usage: julia --project=../jacc-common main.jl <vector size> <number of time steps>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK = 64  # threadsPerBlock, fixed at 64

# double literals converted to float, as in the C tables
const EXP_QMAP = Float32.((-0.8875, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0000,
                           0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0000))
const EXP_QMIDPT = Float32.((-0.775, -0.55, -0.325, -0.145, -0.055, -0.019, -0.00275, 0.00275,
                             0.019, 0.055, 0.145, 0.325, 0.55, 0.775, 0.94375))
const SQ_QMAP = Float32.((0.0625, 0.1250, 0.1875, 0.2500, 0.3125, 0.3750, 0.4375, 0.5000,
                          0.5625, 0.6250, 0.6875, 0.7500, 0.8125, 0.8750, 0.9375, 1.0000))
const SQ_QMIDPT = Float32.((0.09375, 0.15625, 0.21875, 0.28125, 0.34375, 0.40625, 0.46875, 0.53125,
                            0.59375, 0.65625, 0.71875, 0.78125, 0.84375, 0.90625, 0.96875))

# binary search for quantization (returns the 0-based level)
@inline function q_mapping(qmap, qmidpt, x::Float32)
    low = Int32(0)
    high = Int32(15)
    x <= @inbounds(qmap[low + 1]) && return low
    @inbounds(qmap[high + 1]) <= x && return high
    while low < high
        mid = (low + high) >> 1
        if @inbounds(qmap[mid + 1]) <= x
            low = mid + Int32(1)
        else
            high = mid
        end
    end
    return @inbounds(qmidpt[low]) < x ? low : low - Int32(1)
end

# Dequantize and update one moment pair (shared by the kernels and the reference).
@inline function moments(e_full::Int8, s_full::Int8, shift, gx, exp_scale, sq_scale, c)
    e_idx = (Int32(e_full) >> shift) & Int32(15)
    s_idx = (Int32(s_full) >> shift) & Int32(15)
    exp_v = @inbounds(EXP_QMAP[e_idx + 1]) * exp_scale
    exp_v = c.beta1 * exp_v + c.resid_beta1 * gx
    sq_v = @inbounds(SQ_QMAP[s_idx + 1]) * sq_scale
    sq_v = c.beta2 * sq_v + c.resid_beta2 * (gx * gx)
    return exp_v, sq_v
end

@inline param(px, exp_v, sq_v, c) =
    px * c.weight_decay_update - (c.step_size * (exp_v / (sqrt(sq_v) / c.correction2_sqrt + c.eps)))

@inline function pack(el, er, absmax)
    ql = q_mapping(EXP_QMAP, EXP_QMIDPT, el / absmax) % Int8
    qr = q_mapping(EXP_QMAP, EXP_QMIDPT, er / absmax) % Int8
    # the original masks the right level with 0xF0, which drops it: kept
    return (ql & Int8(15)) | (qr & (0xf0 % Int8))
end
@inline function pack_sq(sl, sr, absmax)
    ql = q_mapping(SQ_QMAP, SQ_QMIDPT, sl / absmax) % Int8
    qr = q_mapping(SQ_QMAP, SQ_QMIDPT, sr / absmax) % Int8
    return (ql & Int8(15)) | (qr & (0xf0 % Int8))
end

@inline cmax(t, u) = t > u ? t : u  # cub Max functor

# cub::BlockReduce (max of exp and sq over a 64-thread block) becomes LANES
# work items per block that write partial maxima of strided elements; the
# update kernel folds a block's LANES partials (max is exact in any order),
# and its first item stores the new scales into the other array of a
# ping-pong pair (the block's other items still read the old scales).
const LANES = Int32(8)

@inline function partial_absmax_kernel(i, g, exp_qscale, sq_qscale, exp, sq, pe, ps, total_size::Int32, c)
    blk, l = divrem((i - 1) % Int32, LANES)
    @inbounds exp_scale = exp_qscale[blk + 1]
    @inbounds sq_scale = sq_qscale[blk + 1]
    amax_exp = -Inf32
    amax_sq = -Inf32
    for tid in l:LANES:Int32(BLOCK - 1)
        gid = blk * Int32(BLOCK) + tid
        if gid < total_size
            @inbounds e_full, s_full = exp[gid + 1], sq[gid + 1]
            @inbounds gx, gy = g[2gid + 1], g[2gid + 2]
            el, sl = moments(e_full, s_full, 0, gx, exp_scale, sq_scale, c)
            er, sr = moments(e_full, s_full, 4, gy, exp_scale, sq_scale, c)
            amax_exp = cmax(amax_exp, fmaxf(el, er))
            amax_sq = cmax(amax_sq, fmaxf(sl, sr))
        end
    end
    @inbounds pe[i] = amax_exp
    @inbounds ps[i] = amax_sq
    return nothing
end

@inline function update_kernel(i, p, g, exp_qscale, sq_qscale, exp, sq, pe, ps,
                               new_exp_qscale, new_sq_qscale, c)
    gid = (i - 1) % Int32
    b0 = gid ÷ Int32(BLOCK)
    blk = b0 + Int32(1)
    @inbounds e_full, s_full = exp[i], sq[i]
    @inbounds px, py = p[2gid + 1], p[2gid + 2]
    @inbounds gx, gy = g[2gid + 1], g[2gid + 2]
    @inbounds exp_scale, sq_scale = exp_qscale[blk], sq_qscale[blk]
    el, sl = moments(e_full, s_full, 0, gx, exp_scale, sq_scale, c)
    er, sr = moments(e_full, s_full, 4, gy, exp_scale, sq_scale, c)
    absmax_exp = @inbounds pe[b0 * LANES + Int32(1)]
    absmax_sq = @inbounds ps[b0 * LANES + Int32(1)]
    for l in Int32(2):LANES
        absmax_exp = cmax(absmax_exp, @inbounds(pe[b0 * LANES + l]))
        absmax_sq = cmax(absmax_sq, @inbounds(ps[b0 * LANES + l]))
    end
    if gid % Int32(BLOCK) == Int32(0)
        @inbounds new_exp_qscale[blk] = absmax_exp
        @inbounds new_sq_qscale[blk] = absmax_sq
    end
    @inbounds p[2gid + 1] = param(px, el, sl, c)
    @inbounds p[2gid + 2] = param(py, er, sr, c)
    @inbounds exp[i] = pack(el, er, absmax_exp)
    @inbounds sq[i] = pack_sq(sl, sr, absmax_sq)
    return nothing
end

fmaxf(a::Float32, b::Float32) = isnan(a) ? b : isnan(b) ? a : max(a, b)
powf(x::Float32, y::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), x, y)

function reference!(grid_size, p, g, exp_qscale, sq_qscale, exp, sq, total_size, c)
    le = Vector{Float32}(undef, BLOCK); ls = similar(le); re = similar(le); rs = similar(le)
    for block_id in 0:(grid_size - 1)
        absmax_exp = 0.0f0
        absmax_sq = 0.0f0
        for thread_id in 0:(BLOCK - 1)
            gid = block_id * BLOCK + thread_id
            gid >= total_size && break
            gx, gy = g[2gid + 1], g[2gid + 2]
            el, sl = moments(exp[gid + 1], sq[gid + 1], 0, gx, exp_qscale[block_id + 1], sq_qscale[block_id + 1], c)
            er, sr = moments(exp[gid + 1], sq[gid + 1], 4, gy, exp_qscale[block_id + 1], sq_qscale[block_id + 1], c)
            p[2gid + 1] = param(p[2gid + 1], el, sl, c)
            p[2gid + 2] = param(p[2gid + 2], er, sr, c)
            le[thread_id + 1], re[thread_id + 1], ls[thread_id + 1], rs[thread_id + 1] = el, er, sl, sr
            absmax_exp = fmaxf(absmax_exp, fmaxf(el, er))
            absmax_sq = fmaxf(absmax_sq, fmaxf(sl, sr))
        end
        exp_qscale[block_id + 1] = absmax_exp
        sq_qscale[block_id + 1] = absmax_sq
        for thread_id in 0:(BLOCK - 1)
            gid = block_id * BLOCK + thread_id
            gid >= total_size && break
            exp[gid + 1] = pack(le[thread_id + 1], re[thread_id + 1], absmax_exp)
            sq[gid + 1] = pack_sq(ls[thread_id + 1], rs[thread_id + 1], absmax_sq)
        end
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <vector size> <number of time steps>\n", PROGRAM_FILE)
        exit(1)
    end
    vector_size = parse(Int, args[1])
    time_step = parse(Int32, args[2])
    n2 = vector_size * 2

    g = Vector{Float32}(undef, n2); p = similar(g); m_qscale = similar(g); v_qscale = similar(g)
    m = Vector{Int8}(undef, vector_size); v = similar(m)
    gen = MT19937(19937)
    for i in 1:n2
        m_qscale[i] = uniform_float(gen, 0.0f0, 1.0f0)
        v_qscale[i] = uniform_float(gen, 0.0f0, 1.0f0)
        g[i] = uniform_float(gen, 0.0f0, 1.0f0)
        p[i] = uniform_float(gen, 0.0f0, 1.0f0)
    end
    p_ref = copy(p)
    # float -> int8_t outside its range: x86 converts through int32 and keeps the low byte
    for i in 1:vector_size
        m[i] = unsafe_trunc(Int32, 256 * uniform_float(gen, 0.0f0, 1.0f0)) % Int8
        v[i] = unsafe_trunc(Int32, 256 * uniform_float(gen, 0.0f0, 1.0f0)) % Int8
    end

    d_m_qscale = (JACC.array(m_qscale), JACC.array(m_qscale))
    d_v_qscale = (JACC.array(v_qscale), JACC.array(v_qscale))
    d_m = JACC.array(m)
    d_v = JACC.array(v)
    d_g = JACC.array(g)
    d_p = JACC.array(p)
    h_m_qscale, h_v_qscale = copy(m_qscale), copy(v_qscale)

    blocksPerGrid = (vector_size + BLOCK - 1) ÷ BLOCK
    total = Int32(vector_size)
    np = blocksPerGrid * Int(LANES)
    pe = JACC.array(Float32, np)
    ps = JACC.array(Float32, np)

    lr = 1.0f-3; weight_decay = 1.0f-2; beta1 = 0.9f0; beta2 = 0.999f0; eps = 1.0f-8
    consts(step) = (beta1 = beta1, beta2 = beta2, eps = eps,
                    resid_beta1 = 1.0f0 - beta1, resid_beta2 = 1.0f0 - beta2,
                    weight_decay_update = 1.0f0 - lr * weight_decay,
                    correction2_sqrt = sqrt(1.0f0 - powf(beta2, Float32(step))),
                    step_size = lr / (1.0f0 - powf(beta1, Float32(step))))

    cur = Ref(1)  # which of the ping-pong scale arrays holds the current scales
    function fused_4bit(step)
        c = consts(step)
        o = cur[]; nw = 3 - o
        JACC.parallel_for(range = np, f = partial_absmax_kernel,
                          args = (d_g, d_m_qscale[o], d_v_qscale[o], d_m, d_v, pe, ps, total, c),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = vector_size, f = update_kernel,
                          args = (d_p, d_g, d_m_qscale[o], d_v_qscale[o], d_m, d_v, pe, ps,
                                  d_m_qscale[nw], d_v_qscale[nw], c),
                          sync = false, shmem_size = 0)
        cur[] = nw
    end

    for step in 1:time_step
        fused_4bit(step)
        reference!(blocksPerGrid, p_ref, g, h_m_qscale, h_v_qscale, m, v, vector_size, consts(step))
    end

    copyto!(p, d_p)
    absmax_error = 0.0f0
    for i in 1:n2
        absmax_error = fmaxf(absmax_error, abs(p[i] - p_ref[i]))
    end
    @printf("Absolute maximum error: %f\n", absmax_error)
    println(absmax_error > 1.0f-3 ? "FAIL" : "PASS")

    t = elapsed_ns() do
        for step in 1:time_step
            fused_4bit(step)
        end
    end
    @printf("Average kernel execution time %f (ms)\n", t * 1.0f-6 / time_step)
end

main(ARGS)
