# rowwiseMoments: per-row (N*G rows of D*H*W floats) Welford mean and
# variance -> mean and rstd. The CUDA kernel runs one 256-thread block per
# row: each thread folds a strided slice, then a warp shuffle-down tree and
# a tree over the 8 warp results (thrust::pair is only a return type). Here:
# one launch with an item per (row, lane) folding the same strided slice
# into scratch partials, then launches with an item per warp and per row
# combining them in the same tree order (shuffle-down: lane l += lane l+offset).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_THREADS = 256
const WARP_SIZE = 32

# WelfordOps::combine on (mean, m2, nf); n is not needed for the result
@inline function combine(a, b)
    a[3] == 0.0f0 && return b
    b[3] == 0.0f0 && return a
    delta = b[1] - a[1]
    new_count = a[3] + b[3]
    nb_over_n = b[3] / new_count
    return (a[1] + delta * nb_over_n, a[2] + b[2] + delta * delta * a[3] * nb_over_n, new_count)
end

@inline function partial_kernel(t, N, X, pm, pm2, pnf)
    i, lane = divrem(t - 1, NUM_THREADS)
    mean = 0.0f0; m2 = 0.0f0; n = Int64(0)
    j = Int64(lane)
    while j < N
        x = X[i * N + j + 1]
        n += 1
        nf = Float32(n)
        delta = x - mean
        mean += delta / nf
        m2 += delta * (x - mean)
        j += NUM_THREADS
    end
    pm[t] = mean; pm2[t] = m2; pnf[t] = Float32(n)
end

# warp shuffle-down tree over 32 values starting at base (lane 0's result)
@inline function warp_reduce(pm, pm2, pnf, base)
    Base.Cartesian.@nexprs 32 l -> v_l = (pm[base + l], pm2[base + l], pnf[base + l])
    Base.Cartesian.@nexprs 16 l -> v_l = combine(v_l, v_{l + 16})
    Base.Cartesian.@nexprs 8 l -> v_l = combine(v_l, v_{l + 8})
    Base.Cartesian.@nexprs 4 l -> v_l = combine(v_l, v_{l + 4})
    Base.Cartesian.@nexprs 2 l -> v_l = combine(v_l, v_{l + 2})
    return combine(v_1, v_2)
end

# one item per warp; its result goes to its lane 0 slot (only this item reads the warp's slots)
@inline function warp_kernel(w, pm, pm2, pnf)
    base = (w - 1) * WARP_SIZE
    r = warp_reduce(pm, pm2, pnf, base)
    pm[base + 1] = r[1]; pm2[base + 1] = r[2]; pnf[base + 1] = r[3]
end

@inline function final_kernel(i, eps, pm, pm2, pnf, mean, rstd)
    base = (i - 1) * NUM_THREADS
    # 8 warp results, the rest of the second warp is the identity (nf = 0)
    Base.Cartesian.@nexprs 8 w -> (k = base + (w - 1) * WARP_SIZE + 1; r_w = (pm[k], pm2[k], pnf[k]))
    Base.Cartesian.@nexprs 4 w -> r_w = combine(r_w, r_{w + 4})
    Base.Cartesian.@nexprs 2 w -> r_w = combine(r_w, r_{w + 2})
    v = combine(r_1, r_2)
    # project: (var, mean) with correction 0
    divisor = v[3] > 0.0f0 ? v[3] : 0.0f0
    var = v[2] / divisor
    rstd[i] = @fastmath 1.0f0 / sqrt(var + eps)  # rsqrt.approx, as CUDA rsqrt (bit-identical rstd)
    mean[i] = v[1]
end

function main(args)
    if length(args) != 6
        @printf("Usage: %s <batch> <channel> <width> <height> <group> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    N, C, W, H, G, repeat = parse.(Int, args)
    D = C ÷ G
    eps = Float32(1e-6)

    input_size = N * C * W * H
    output_size = N * G
    g = CRand(123)
    h_X = Vector{Float32}(undef, input_size)
    for i in 1:input_size
        h_X[i] = Float32(crand(g)) / Float32(typemax(Int32))
    end
    d_X = JACC.array(h_X)
    d_mean = JACC.array(Float32, output_size)
    d_rstd = JACC.array(Float32, output_size)
    nparts = output_size * NUM_THREADS
    pm = JACC.array(Float32, nparts); pm2 = JACC.array(Float32, nparts); pnf = JACC.array(Float32, nparts)

    row = Int64(D * H * W)
    function moments()
        JACC.parallel_for(range = nparts, f = partial_kernel, args = (row, d_X, pm, pm2, pnf),
                          sync = false, shmem_size = 0, threads = NUM_THREADS)
        JACC.parallel_for(range = nparts ÷ WARP_SIZE, f = warp_kernel, args = (pm, pm2, pnf),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = output_size, f = final_kernel, args = (eps, pm, pm2, pnf, d_mean, d_rstd),
                          sync = false, shmem_size = 0)
    end
    moments()  # JIT warm-up (the original has none)
    loop() = for _ in 1:repeat
        moments()
    end
    time = elapsed_ns(loop)
    @printf("Average execution time of RowwiseMoments kernel: %f (us)\n", Float32(time * 1.0f-3) / repeat)

    h_mean = Array(d_mean)
    h_rstd = Array(d_rstd)
    avg_mean = 0.0; avg_rstd = 0.0
    for i in 1:output_size
        avg_mean += h_mean[i]
        avg_rstd += h_rstd[i]
    end
    avg_rstd /= output_size
    avg_mean /= output_size
    @printf("Checksum: mean = %f and rstd = %f\n", avg_mean, avg_rstd)
end

main(ARGS)
