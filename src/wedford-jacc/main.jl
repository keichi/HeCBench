# wedford: per-feature mean and biased variance with Welford's algorithm (apex's welford_kernel).
# Ported from wedford-cuda (-omp merges the 512 per-thread partials serially in thread order;
# -cuda merges them with warp shuffles, which this port follows).
# Usage: julia --project=../jacc-common main.jl <batch_size> <spatial_size> <feature_size> <repeat>
# JACC has no warp shuffles: one launch runs the 32x16 per-thread sequential Welford loops of each
# feature's block and writes the partials to global scratch; a second launch (one work item per
# feature) replays CUDA's shuffle-down trees serially in the same merge order: within each warp,
# then over the 16 warp results padded with zero partials to 32 lanes.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const block_x = Int32(32)
const block_y = Int32(16)
const block_size = block_x * block_y

@inline function welford_merge(count::Int32, mean::Float32, m2n::Float32,
                               num_new::Int32, mean_new::Float32, m2n_new::Float32)
    factor = 1.0f0 / Float32(max(Int32(1), count + num_new))
    delta0 = mean - mean_new
    mean = (mean_new * Float32(num_new) + mean * Float32(count)) * factor
    m2n += m2n_new + delta0 * delta0 * Float32(num_new) * Float32(count) * factor
    return count + num_new, mean, m2n
end

# One work item per CUDA thread: block (feature) f, threadIdx (tx, ty).
@inline function welford_partials(i, input, pc, pmean, pm2n, bs::Int32, fs::Int32, ss::Int32)
    f, tid = divrem((i - Int32(1)) % Int32, block_size)
    ty, tx = divrem(tid, block_x)
    count = Int32(0)
    x_mean = 0.0f0
    m_2_n = 0.0f0
    batch_id = ty
    while batch_id < bs
        input_base = f * ss + batch_id * ss * fs
        offset = tx
        while offset < ss
            count += Int32(1)
            @inbounds x_n = input[Int(offset + input_base) + 1]  # bs*ss*fs can be 2^31
            d = x_n - x_mean
            x_mean += d / Float32(count)
            m_2_n += d * (x_n - x_mean)
            offset += block_x
        end
        batch_id += block_y
    end
    @inbounds pc[i] = count
    @inbounds pmean[i] = x_mean
    @inbounds pm2n[i] = m_2_n
    return nothing
end

# warp_reduce_mean_m2n on the 32 lanes at base+1..base+32, in place: lane l takes lane l+off.
@inline function warp_tree!(pc, pmean, pm2n, base::Int32)
    off = Int32(16)
    while off > Int32(0)
        for l in Int32(1):off
            @inbounds c, m, v = welford_merge(pc[base + l], pmean[base + l], pm2n[base + l],
                                              pc[base + l + off], pmean[base + l + off], pm2n[base + l + off])
            @inbounds pc[base + l] = c
            @inbounds pmean[base + l] = m
            @inbounds pm2n[base + l] = v
        end
        off >>= 1
    end
    return nothing
end

# One work item per feature: warp trees, then warp 0's tree over the warp results (lanes >= 16
# hold zeros), as welford_reduce_mean_m2n does for block_size > warpSize.
@inline function welford_fold(f, pc, pmean, pm2n, out_mean, out_var, nwarps::Int32)
    base = (f - Int32(1)) % Int32 * block_size
    for w in Int32(0):Int32(15)
        warp_tree!(pc, pmean, pm2n, base + w * Int32(32))
    end
    # warp 0's lanes now take the warp results (lane 0 already holds warp 0's)
    for l in Int32(1):Int32(31)
        if l < nwarps
            @inbounds pc[base + l + Int32(1)] = pc[base + l * Int32(32) + Int32(1)]
            @inbounds pmean[base + l + Int32(1)] = pmean[base + l * Int32(32) + Int32(1)]
            @inbounds pm2n[base + l + Int32(1)] = pm2n[base + l * Int32(32) + Int32(1)]
        else
            @inbounds pc[base + l + Int32(1)] = Int32(0)
            @inbounds pmean[base + l + Int32(1)] = 0.0f0
            @inbounds pm2n[base + l + Int32(1)] = 0.0f0
        end
    end
    warp_tree!(pc, pmean, pm2n, base)
    @inbounds out_mean[f] = pmean[base + Int32(1)]
    @inbounds out_var[f] = pm2n[base + Int32(1)] / Float32(pc[base + Int32(1)])
    return nothing
end

function welford_reference!(out_mean, out_var, input, bs, fs, ss)
    Threads.@threads for fid in 0:fs-1
        naive_sum = 0.0f0
        naive_sum_square = 0.0f0
        for bid in 0:bs-1, s in 0:ss-1
            @inbounds x_n = input[bid * ss * fs + fid * ss + s + 1]
            naive_sum += x_n
            naive_sum_square += x_n * x_n
        end
        naive_mean = naive_sum / Float32(bs * ss)
        out_mean[fid+1] = naive_mean
        out_var[fid+1] = naive_sum_square / Float32(bs * ss) - naive_mean * naive_mean
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <batch_size> <spatial_size> <feature_size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    batch_size = parse(Int32, args[1])
    spatial_size = parse(Int32, args[2])
    feature_size = parse(Int32, args[3])
    repeat = parse(Int, args[4])

    input_size = Int(batch_size) * spatial_size * feature_size
    input = Vector{Float32}(undef, input_size)
    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    @inbounds for i in 1:input_size
        input[i] = Float32(crand(g)) / rmax
    end

    d_input = JACC.array(input)
    d_mean = JACC.array(Float32, Int(feature_size))
    d_var = JACC.array(Float32, Int(feature_size))
    nthreads = Int(feature_size) * block_size
    pc = JACC.array(Int32, nthreads)
    pmean = JACC.array(Float32, nthreads)
    pm2n = JACC.array(Float32, nthreads)

    run = () -> begin
        JACC.parallel_for(range = nthreads, f = welford_partials,
                          args = (d_input, pc, pmean, pm2n, batch_size, feature_size, spatial_size),
                          sync = false, threads = Int(block_size), shmem_size = 0)
        JACC.parallel_for(range = Int(feature_size), f = welford_fold,
                          args = (pc, pmean, pm2n, d_mean, d_var, block_size ÷ Int32(32)),
                          sync = false, shmem_size = 0)
    end
    run()  # untimed JIT warm-up
    t = elapsed_ns(() -> for _ in 1:repeat
                       run()
                   end)
    @printf("Average kernel execution time %f (ms)\n", t * 1.0f-6 / repeat)

    var = Array(d_var)
    mean = Array(d_mean)
    r_mean = Vector{Float32}(undef, feature_size)
    r_var = Vector{Float32}(undef, feature_size)
    welford_reference!(r_mean, r_var, input, Int(batch_size), Int(feature_size), Int(spatial_size))

    ok = true
    for i in 1:feature_size
        if abs(var[i] - r_var[i]) > 1.0f-3 || abs(mean[i] - r_mean[i]) > 1.0f-3
            @printf("Error at index %d: %f %f %f %f\n", i - 1, var[i], r_var[i], mean[i], r_mean[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
