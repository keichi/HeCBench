# groupnorm: group normalization forward (two kernels) and backward pass.
# Ported from groupnorm-cuda (groupnorm-omp lacks the forward2 kernel).
# Usage: julia --project=../jacc-common main.jl <batch size> <number of channels> <height> <width> <number of groups> <repeat>
#
# CUDA runs one block per (batch, group) and reduces with cg::reduce (warp
# shuffles) plus shared memory. Here each reduction is two launches: one work
# item per (CUDA warp, k in 0..7) runs the loops of lanes k, k+8, k+16, k+24
# side by side and adds them as the shuffle tree's first two levels do;
# then one work item per block (or channel) finishes each warp's tree from
# those 8 values and folds the warp sums as CUDA does. The summation order is
# CUDA's. Neighbouring work items read neighbouring lanes' elements.
# Measured alternatives (kernel time vs CUDA): JACC.shared in CUDA's shape
# 3.5x (1024 blocks of 256 work items: the per-work-item shared descriptor in
# local memory); per-thread partials in global scratch plus fold launches
# 2.4x; one work item per warp running all 32 lanes 2.7x (backward, strided
# loads thrash L1).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TPB = 1024

@inline rsqrt(x::Float32) = @fastmath 1.0f0 / sqrt(x)   # rsqrtf

# lane 0's result of a 32-lane shuffle tree (offsets 16..1) over the tuple v
@inline function tree32(v::NTuple{32,Float32})
    v16 = ntuple(k -> v[k + 16] + v[k], Val(16))
    v8 = ntuple(k -> v16[k + 8] + v16[k], Val(8))
    v4 = ntuple(k -> v8[k + 4] + v8[k], Val(4))
    v2 = ntuple(k -> v4[k + 2] + v4[k], Val(2))
    return v2[2] + v2[1]
end

# the tree's last three levels from its 8 values after offsets 16 and 8
@inline function tree8_at(a, off::Int32)
    v8 = ntuple(k -> (@inbounds a[off + Int32(k)]), Val(8))
    v4 = ntuple(k -> v8[k + 4] + v8[k], Val(4))
    v2 = ntuple(k -> v4[k + 2] + v4[k], Val(2))
    return v2[2] + v2[1]
end

# one work item per warp: its sum from its 8 values
@inline function warp_sum_kernel(w, w1, w2, ws1, ws2)
    off = (w - 1) % Int32 * Int32(8)
    @inbounds ws1[w] = tree8_at(w1, off)
    @inbounds ws2[w] = tree8_at(w2, off)
    return nothing
end

# second cg::reduce: tree32 over the block's nw warp sums, lanes >= nw give 0
@inline block_tree(a, w0::Int32, nw::Int32) =
    tree32(ntuple(k -> k <= nw ? (@inbounds a[w0 + Int32(k)]) : 0.0f0, Val(32)))

# Item i = (warp, k): the loop "for (t = lane; t < n; t += st)" of lanes
# k + 8m (m = 0..3) of warp w (lane index t0 + k + 8m), with f(t) giving a
# pair of values to sum; out-of-range lanes add 0 (leaves a sum unchanged).
# Returns the pair of v8[k] = (v[k+24] + v[k+8]) + (v[k+16] + v[k]).
@inline function lanes4(f, t0::Int32, k::Int32, n::Int32, st::Int32)
    a = ntuple(_ -> 0.0f0, Val(4))
    b = ntuple(_ -> 0.0f0, Val(4))
    j = t0
    while j < n
        v = step4(f, j + k, n)
        a = addc(a, v, 1)
        b = addc(b, v, 2)
        j += st
    end
    return (a[4] + a[2]) + (a[3] + a[1]), (b[4] + b[2]) + (b[3] + b[1])
end

# (helpers rather than closures: a captured variable the loop reassigns is
# boxed and fails to compile)
@inline lane(f, u::Int32, n::Int32) = u < n ? f(u) : (0.0f0, 0.0f0)
@inline step4(f, t::Int32, n::Int32) =   # unrolled by hand: the ntuple closure was not inlined
    (lane(f, t, n), lane(f, t + Int32(8), n), lane(f, t + Int32(16), n), lane(f, t + Int32(24), n))
@inline addc(a, v, c) = ntuple(m -> a[m] + v[m][c], Val(4))

# groupnorm_forward_kernel2's lane: float4 loads with four accumulators, then
# the scalar tail, for lanes k + 8m
@inline function fwd2_lanes4(x, xo::Int32, t0::Int32, k::Int32, gp::Int32, bs::Int32)
    vec_count = gp ÷ Int32(4)
    z = ntuple(_ -> 0.0f0, Val(4))
    s = ntuple(_ -> z, Val(4))   # s[m][c]: lane m's accumulator of component c
    q = s
    j = t0
    while j < vec_count
        v = load4x4(x, xo, j + k, vec_count)
        s = add44(s, v)
        q = add44sq(q, v)
        j += bs
    end
    a = sum4(s)
    b = sum4(q)
    f = XSq(x, xo)
    j = vec_count * Int32(4) + t0
    while j < gp
        v = step4(f, j + k, gp)
        a = addc(a, v, 1)
        b = addc(b, v, 2)
        j += bs
    end
    return (a[4] + a[2]) + (a[3] + a[1]), (b[4] + b[2]) + (b[3] + b[1])
end
@inline load4x4(x, xo::Int32, t::Int32, vec_count::Int32) = ntuple(Val(4)) do m
    u = t + Int32(8 * (m - 1))
    b = xo + Int32(4) * u
    u < vec_count ? (@inbounds (x[b + Int32(1)], x[b + Int32(2)], x[b + Int32(3)], x[b + Int32(4)])) :
                    (0.0f0, 0.0f0, 0.0f0, 0.0f0)
end
@inline sum4(s) = ntuple(m -> s[m][1] + s[m][2] + s[m][3] + s[m][4], Val(4))  # .x + .y + .z + .w
@inline add44(s, v) = ntuple(m -> ntuple(c -> s[m][c] + v[m][c], Val(4)), Val(4))
@inline add44sq(s, v) = ntuple(m -> ntuple(c -> s[m][c] + v[m][c] * v[m][c], Val(4)), Val(4))

struct XSq{A}
    x::A
    xo::Int32
end
@inline (f::XSq)(t) = (v = @inbounds f.x[f.xo + t + Int32(1)]; (v, v * v))

# work item i = ((block * nw + w) * 8 + k): thread_sum and thread_sum2 of
# groupnorm_forward_kernel (K == 1) or groupnorm_forward_kernel2 (K == 2)
@inline function fwd_lanes_kernel(i, x, w1, w2, gp::Int32, bs::Int32, nw::Int32, ::Val{K}) where {K}
    bw, k = divrem((i - 1) % Int32, Int32(8))
    bid, w = divrem(bw, nw)
    xo = bid * gp
    t0 = w * Int32(32)
    a, b = K == 1 ? lanes4(XSq(x, xo), t0, k, gp, bs) : fwd2_lanes4(x, xo, t0, k, gp, bs)
    @inbounds w1[i] = a
    @inbounds w2[i] = b
    return nothing
end

@inline function fwd_stats_kernel(bid, w1, w2, mean, rstd, gp::Int32, nw::Int32)
    w0 = (bid - 1) % Int32 * nw
    m = block_tree(w1, w0, nw) / Float32(gp)
    block_sum2 = block_tree(w2, w0, nw) / Float32(gp)
    var = block_sum2 - m * m
    @inbounds mean[bid] = m
    @inbounds rstd[bid] = rsqrt(var + 1.0f-5)
    return nothing
end

# elementwise; layout [B, C, img_size], so the channel is i ÷ img_size
# (unsigned divisions: the signed ones made this kernel compute-bound)
@inline function fwd_norm_kernel(i, x, weight, bias, out, mean, rstd,
                                 img_size::UInt32, group_size::UInt32, C::UInt32)
    ch = ((i - 1) % UInt32) ÷ img_size
    bid = ch ÷ group_size + UInt32(1)
    wi = ch % C + UInt32(1)
    @inbounds m = mean[bid]
    @inbounds s = rstd[bid]
    @inbounds n = s * (x[i] - m)
    @inbounds out[i] = n * weight[wi] + bias[wi]
    return nothing
end

struct WDout{A}
    dout::A
    x::A
    weight::A
    xo::Int32
    wo::Int32
    img_size::UInt32
    m_val::Float32
    rstd_val::Float32
end
@inline function (f::WDout)(t)
    c = ((t % UInt32) ÷ f.img_size) % Int32
    @inbounds cur_w_dout = f.weight[f.wo + c + Int32(1)] * f.dout[f.xo + t + Int32(1)]
    @inbounds norm = (f.x[f.xo + t + Int32(1)] - f.m_val) * f.rstd_val
    return cur_w_dout, cur_w_dout * norm
end

# backward: (weight * dout, weight * dout * norm) per lane
@inline function bwd_lanes_kernel(i, dout, x, mean, rstd, weight, w1, w2,
                                  img_size::UInt32, group_size::Int32, n_groups::Int32,
                                  gp::Int32, bs::Int32, nw::Int32)
    bw, k = divrem((i - 1) % Int32, Int32(8))
    bid, w = divrem(bw, nw)
    @inbounds f = WDout(dout, x, weight, bid * gp, (bid % n_groups) * group_size, img_size,
                        mean[bid + Int32(1)], rstd[bid + Int32(1)])
    a, b = lanes4(f, w * Int32(32), k, gp, bs)
    @inbounds w1[i] = a
    @inbounds w2[i] = b
    return nothing
end

@inline function bwd_stats_kernel(bid, w1, w2, wdb, wdnb, gp::Int32, nw::Int32)
    w0 = (bid - 1) % Int32 * nw
    @inbounds wdb[bid] = block_tree(w1, w0, nw) / Float32(gp)
    @inbounds wdnb[bid] = block_tree(w2, w0, nw) / Float32(gp)
    return nothing
end

# CUDA's c = (i / img_size) % group_size, offset by the group's first channel,
# is the global channel modulo C
@inline function bwd_dx_kernel(i, dout, x, mean, rstd, weight, dx, wdb, wdnb,
                               img_size::UInt32, group_size::UInt32, C::UInt32)
    ch = ((i - 1) % UInt32) ÷ img_size
    bid = ch ÷ group_size + UInt32(1)
    wi = ch % C + UInt32(1)
    @inbounds m_val = mean[bid]
    @inbounds rstd_val = rstd[bid]
    @inbounds dout_val = dout[i]
    @inbounds norm = (x[i] - m_val) * rstd_val
    @inbounds w_dout = weight[wi] * dout_val
    @inbounds dx[i] = (w_dout - wdb[bid] - norm * wdnb[bid]) * rstd_val
    return nothing
end

struct DwDb{A}
    dout::A
    x::A
    co::Int32
    m_val::Float32
    rstd_val::Float32
end
@inline function (f::DwDb)(t)
    @inbounds dout_val = f.dout[f.co + t + Int32(1)]
    @inbounds norm = (f.x[f.co + t + Int32(1)] - f.m_val) * f.rstd_val
    return dout_val * norm, dout_val
end

# dweight/dbias: (dout * norm, dout) over channel ch (global index) with
# stride st per lane: img_size % blockDim == 0 runs the whole block per
# channel (st = blockDim), otherwise one warp per channel (st = 32).
@inline function bwd_ch_lanes_kernel(i, dout, x, mean, rstd, w1, w2,
                                     img_size::Int32, group_size::Int32, st::Int32)
    cw, k = divrem((i - 1) % Int32, Int32(8))
    ch, w = divrem(cw, st ÷ Int32(32))
    bid = ch ÷ group_size
    @inbounds f = DwDb(dout, x, ch * img_size, mean[bid + Int32(1)], rstd[bid + Int32(1)])
    a, b = lanes4(f, w * Int32(32), k, img_size, st)
    @inbounds w1[i] = a
    @inbounds w2[i] = b
    return nothing
end

# thread 0's serial sum of the warp sums, then atomicAdd (whole-block branch);
# with nw = 1 the one-warp-per-channel branch (lane 0's atomicAdd)
@inline function bwd_dw_fold_kernel(ch, w1, w2, dweight, dbias, C::Int32, nw::Int32)
    w0 = (ch - 1) % Int32 * nw
    dw_block = 0.0f0
    db_block = 0.0f0
    for w in Int32(1):nw
        @inbounds dw_block += w1[w0 + w]
        @inbounds db_block += w2[w0 + w]
    end
    j = (ch - 1) % Int32 % C + Int32(1)
    @inbounds JACC.@atomic :monotonic dweight[j] += dw_block
    @inbounds JACC.@atomic :monotonic dbias[j] += db_block
    return nothing
end

# device scratch: 8 values per warp, warp sums, per-block sums
struct Scratch{A}
    w1::A
    w2::A
    ws1::A
    ws2::A
    wdb::A
    wdnb::A
end

pf(f, n, args, threads = 256) =
    JACC.parallel_for(range = n, f = f, args = args, sync = false, threads = threads, shmem_size = 0)

function groupnorm_forward(::Val{K}, x, weight, bias, out, mean, rstd, B, C, H, W, n_groups, sc) where {K}
    img_size = H * W
    group_size = C ÷ n_groups
    n_blocks = B * n_groups
    bs = max(min(TPB, img_size * group_size), 32)
    nw = bs ÷ 32   # a partial last warp is dropped, as in CUDA
    gp = Int32(img_size * group_size)
    pf(fwd_lanes_kernel, n_blocks * nw * 8, (x, sc.w1, sc.w2, gp, Int32(bs), Int32(nw), Val(K)))
    pf(warp_sum_kernel, n_blocks * nw, (sc.w1, sc.w2, sc.ws1, sc.ws2), 64)
    pf(fwd_stats_kernel, n_blocks, (sc.ws1, sc.ws2, mean, rstd, gp, Int32(nw)), 32)
    pf(fwd_norm_kernel, n_blocks * Int(gp),
       (x, weight, bias, out, mean, rstd, UInt32(img_size), UInt32(group_size), UInt32(C)))
end

function groupnorm_backward(dout, x, mean, rstd, weight, dx, dweight, dbias, B, C, H, W, n_groups, sc)
    img_size = H * W
    group_size = C ÷ n_groups
    n_blocks = B * n_groups
    bs = max(min(TPB, img_size * group_size), 32 * group_size)
    nw = bs ÷ 32
    gp = Int32(img_size * group_size)
    I = Int32(img_size); G = Int32(group_size)
    pf(bwd_lanes_kernel, n_blocks * nw * 8,
       (dout, x, mean, rstd, weight, sc.w1, sc.w2, UInt32(img_size), G, Int32(n_groups), gp, Int32(bs), Int32(nw)))
    pf(warp_sum_kernel, n_blocks * nw, (sc.w1, sc.w2, sc.ws1, sc.ws2), 64)
    pf(bwd_stats_kernel, n_blocks, (sc.ws1, sc.ws2, sc.wdb, sc.wdnb, gp, Int32(nw)), 32)
    pf(bwd_dx_kernel, n_blocks * Int(gp),
       (dout, x, mean, rstd, weight, dx, sc.wdb, sc.wdnb, UInt32(img_size), UInt32(group_size), UInt32(C)))
    st = img_size % bs == 0 ? bs : 32
    pf(bwd_ch_lanes_kernel, B * C * (st ÷ 32) * 8, (dout, x, mean, rstd, sc.w1, sc.w2, I, G, Int32(st)))
    pf(warp_sum_kernel, B * C * (st ÷ 32), (sc.w1, sc.w2, sc.ws1, sc.ws2), 64)
    pf(bwd_dw_fold_kernel, B * C, (sc.ws1, sc.ws2, dweight, dbias, Int32(C), Int32(st ÷ 32)), 32)
end

function groupnorm_forward_ref!(x, weight, bias, out, mean, rstd, B, C, img_size, n_groups)
    group_size = C ÷ n_groups
    group_pixels = img_size * group_size
    eps = 1.0f-5
    for b in 0:B-1, g in 0:n_groups-1
        block_idx = b * n_groups + g
        xb = block_idx * group_pixels
        wg = g * group_size
        sum = 0.0f0
        sum2 = 0.0f0
        for i in 1:group_pixels
            val = x[xb + i]
            sum += val
            sum2 += val * val
        end
        m = sum / Float32(group_pixels)
        m2 = sum2 / Float32(group_pixels)
        var = m2 - m * m
        s = 1.0f0 / sqrt(var + eps)
        mean[block_idx + 1] = m
        rstd[block_idx + 1] = s
        for i in 0:group_pixels-1
            c = i ÷ img_size
            n = s * (x[xb + i + 1] - m)
            out[xb + i + 1] = n * weight[wg + c + 1] + bias[wg + c + 1]
        end
    end
end

function groupnorm_backward_ref!(dout, x, mean, rstd, weight, dx, dweight, dbias, B, C, img_size, n_groups)
    group_size = C ÷ n_groups
    group_pixels = img_size * group_size
    for b in 0:B-1, g in 0:n_groups-1
        block_idx = b * n_groups + g
        xb = block_idx * group_pixels
        wg = g * group_size
        m_val = mean[block_idx + 1]
        rstd_val = rstd[block_idx + 1]
        w_dout_sum = 0.0f0
        w_dout_norm_sum = 0.0f0
        for i in 0:group_pixels-1
            c = i ÷ img_size
            cur_w_dout = weight[wg + c + 1] * dout[xb + i + 1]
            w_dout_sum += cur_w_dout
            norm = (x[xb + i + 1] - m_val) * rstd_val
            w_dout_norm_sum += cur_w_dout * norm
        end
        w_dout_block = w_dout_sum / Float32(group_pixels)
        w_dout_norm_block = w_dout_norm_sum / Float32(group_pixels)
        for i in 0:group_pixels-1
            c = i ÷ img_size
            dout_val = dout[xb + i + 1]
            norm = (x[xb + i + 1] - m_val) * rstd_val
            w_dout = weight[wg + c + 1] * dout_val
            dx[xb + i + 1] = (w_dout - w_dout_block - norm * w_dout_norm_block) * rstd_val
        end
        for c in 0:group_size-1
            co = xb + c * img_size
            dw = 0.0f0
            db = 0.0f0
            for i in 1:img_size
                dout_val = dout[co + i]
                db += dout_val
                norm = (x[co + i] - m_val) * rstd_val
                dw += dout_val * norm
            end
            dweight[wg + c + 1] += dw
            dbias[wg + c + 1] += db
        end
    end
end

function validate_result(d, ref::Vector{Float32}, name, n, tolerance::Float32)
    h = Array(d)
    nfaults = 0
    for i in 1:n
        if abs(ref[i] - h[i]) > tolerance && isfinite(ref[i])
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, ref[i], h[i])
            nfaults += 1
            nfaults >= 10 && break
        end
    end
    println(nfaults == 0 ? "PASS" : "FAIL")
end

function make_random_float(g, n)
    arr = Vector{Float32}(undef, n)
    for i in 1:n
        arr[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * 2.0f0 - 1.0f0
    end
    return arr
end

# benchmark_kernel: repeat calls, one synchronize at the end
bench(f, repeat, args...) = elapsed_ns(() -> for r in 1:repeat
    f(args...)
end)

function main(args)
    if length(args) != 6
        @printf("Usage: %s <batch size> <number of channels> <height> <width> <number of groups> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    B, C, H, W, n_groups = (parse(Int, a) for a in args[1:5])
    repeat = parse(Int, args[6])
    img_size = H * W
    n = B * C * img_size

    g = CRand(0)
    x = make_random_float(g, n)
    weight = make_random_float(g, C)
    bias = make_random_float(g, C)
    dout = make_random_float(g, n)

    out = Vector{Float32}(undef, n)
    dx = zeros(Float32, n)
    dweight = zeros(Float32, C)
    dbias = zeros(Float32, C)
    mean = Vector{Float32}(undef, B * n_groups)
    rstd = Vector{Float32}(undef, B * n_groups)

    d_x = JACC.array(x)
    d_weight = JACC.array(weight)
    d_bias = JACC.array(bias)
    d_out = JACC.array(Float32, n)
    d_mean = JACC.array(Float32, B * n_groups)
    d_rstd = JACC.array(Float32, B * n_groups)
    d_dout = JACC.array(dout)
    d_dx = JACC.zeros(Float32, n)
    d_dweight = JACC.zeros(Float32, C)
    d_dbias = JACC.zeros(Float32, C)
    nb = B * n_groups
    group_size = C ÷ n_groups
    bs_bwd = max(min(TPB, img_size * group_size), 32 * group_size)
    np = max(nb * max(min(TPB, img_size * group_size), 32), nb * bs_bwd,
             B * C * (img_size % bs_bwd == 0 ? bs_bwd : 32))
    sc = Scratch(JACC.array(Float32, np ÷ 4), JACC.array(Float32, np ÷ 4),
                 JACC.array(Float32, np ÷ 32), JACC.array(Float32, np ÷ 32),
                 JACC.array(Float32, nb), JACC.array(Float32, nb))

    println("Checking forward pass")
    groupnorm_forward_ref!(x, weight, bias, out, mean, rstd, B, C, img_size, n_groups)
    fwd_acc = 1.0f-2
    fwd_args = (d_x, d_weight, d_bias, d_out, d_mean, d_rstd, B, C, H, W, n_groups, sc)
    groupnorm_forward(Val(1), fwd_args...)
    validate_result(d_out, out, "out", n, fwd_acc)

    println("Checking forward2 pass")
    groupnorm_forward(Val(2), fwd_args...)
    validate_result(d_out, out, "out", n, fwd_acc)

    println("Checking backward pass")
    groupnorm_backward_ref!(dout, x, mean, rstd, weight, dx, dweight, dbias, B, C, img_size, n_groups)
    bwd_args = (d_dout, d_x, d_mean, d_rstd, d_weight, d_dx, d_dweight, d_dbias, B, C, H, W, n_groups, sc)
    groupnorm_backward(bwd_args...)
    acc = 1.0f-2
    println("Checking dbias")
    validate_result(d_dbias, dbias, "dbias", C, acc)
    println("Checking dweight")
    validate_result(d_dweight, dweight, "dweight", C, acc)
    println("Checking dx")
    validate_result(d_dx, dx, "dx", n, 1.0f0)
    print("\n─────────────────────────────────────────────────────\n")

    # warm up the timed closures (the kernels ran in the checks above)
    bench(groupnorm_forward, 0, Val(1), fwd_args...)
    bench(groupnorm_forward, 0, Val(2), fwd_args...)
    bench(groupnorm_backward, 0, bwd_args...)

    println("Forward pass benchmarks")
    t = bench(groupnorm_forward, repeat, Val(1), fwd_args...)
    @printf("time %.4f us\n", (Float32(t) * 1.0f-3) / repeat)

    println("Forward2 pass benchmarks")
    t = bench(groupnorm_forward, repeat, Val(2), fwd_args...)
    @printf("time %.4f us\n", (Float32(t) * 1.0f-3) / repeat)

    println("Backward pass benchmarks")
    t = bench(groupnorm_backward, repeat, bwd_args...)
    @printf("time %.4f us\n", (Float32(t) * 1.0f-3) / repeat)
end

main(ARGS)
