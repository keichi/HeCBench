# vmc: variational Monte Carlo for the helium atom (Metropolis sampling).
# Ported from vmc-cuda (the block sums follow its shared-memory tree).
# Usage: julia --project=../jacc-common main.jl <number of blocks to sample>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NTHR_PER_BLK = Int32(256)
const NBLOCK = Int32(56 * 4)
const Npoint = NBLOCK * NTHR_PER_BLK
const Neq = Int32(100000)
const Ngen_per_block = Int32(5000)
const DELTA = 2.0f0
const FOUR = 4.0f0
const TWO = 2.0f0
const ONE = 1.0f0
const HALF = 0.5f0
const ZERO = 0.0f0

@inline lcg_next(s::UInt32) = (UInt32(26757677) * s + UInt32(1)) % UInt32(2147483648)
@inline lcg_float(s::UInt32) = Float32(s) / Float32(2147483648)

@inline function compute_distances(x1, y1, z1, x2, y2, z2)
    r1 = sqrt(x1 * x1 + y1 * y1 + z1 * z1)
    r2 = sqrt(x2 * x2 + y2 * y2 + z2 * z2)
    xx = x1 - x2
    yy = y1 - y2
    zz = z1 - z2
    r12 = sqrt(xx * xx + yy * yy + zz * zz)
    return r1, r2, r12
end

@inline function wave_function(x1, y1, z1, x2, y2, z2)
    r1, r2, r12 = compute_distances(x1, y1, z1, x2, y2, z2)
    return (ONE + HALF * r12) * exp(-TWO * (r1 + r2))
end

@inline function initran_kernel(i, seed::UInt32, states)
    @inbounds states[i] = lcg_next(seed ⊻ UInt32(i - 1))
    return nothing
end

@inline function zero_stats_kernel(i, stats)
    @inbounds stats[i] = ZERO
    return nothing
end

@inline function initialize_kernel(i, x1, y1, z1, x2, y2, z2, psi, states)
    @inbounds begin
        s = states[i]
        s = lcg_next(s); a1 = (lcg_float(s) - HALF) * FOUR
        s = lcg_next(s); b1 = (lcg_float(s) - HALF) * FOUR
        s = lcg_next(s); c1 = (lcg_float(s) - HALF) * FOUR
        s = lcg_next(s); a2 = (lcg_float(s) - HALF) * FOUR
        s = lcg_next(s); b2 = (lcg_float(s) - HALF) * FOUR
        s = lcg_next(s); c2 = (lcg_float(s) - HALF) * FOUR
        states[i] = s
        x1[i] = a1; y1[i] = b1; z1[i] = c1
        x2[i] = a2; y2[i] = b2; z2[i] = c2
        psi[i] = wave_function(a1, b1, c1, a2, b2, c2)
    end
    return nothing
end

@inline function propagate_kernel(i, nstep::Int32, X1, Y1, Z1, X2, Y2, Z2, P, stats, states)
    @inbounds begin
        x1 = X1[i]; y1 = Y1[i]; z1 = Z1[i]
        x2 = X2[i]; y2 = Y2[i]; z2 = Z2[i]
        p = P[i]
        s = states[i]
        sr1 = stats[i]; sr2 = stats[Npoint + i]; sr12 = stats[2 * Npoint + i]; acc = stats[3 * Npoint + i]
        for step in Int32(1):nstep
            s = lcg_next(s); x1new = x1 + (lcg_float(s) - HALF) * DELTA
            s = lcg_next(s); y1new = y1 + (lcg_float(s) - HALF) * DELTA
            s = lcg_next(s); z1new = z1 + (lcg_float(s) - HALF) * DELTA
            s = lcg_next(s); x2new = x2 + (lcg_float(s) - HALF) * DELTA
            s = lcg_next(s); y2new = y2 + (lcg_float(s) - HALF) * DELTA
            s = lcg_next(s); z2new = z2 + (lcg_float(s) - HALF) * DELTA
            pnew = wave_function(x1new, y1new, z1new, x2new, y2new, z2new)
            s = lcg_next(s)
            if pnew * pnew > p * p * lcg_float(s)
                acc += ONE
                p = pnew
                x1 = x1new; y1 = y1new; z1 = z1new
                x2 = x2new; y2 = y2new; z2 = z2new
            end
            r1, r2, r12 = compute_distances(x1, y1, z1, x2, y2, z2)
            sr1 += r1; sr2 += r2; sr12 += r12
        end
        stats[i] = sr1; stats[Npoint + i] = sr2; stats[2 * Npoint + i] = sr12; stats[3 * Npoint + i] = acc
        X1[i] = x1; Y1[i] = y1; Z1[i] = z1
        X2[i] = x2; Y2[i] = y2; Z2[i] = z2
        P[i] = p
        states[i] = s
    end
    return nothing
end

# One step of SumWithinBlocks' tree, in place on blocks of `bs` values:
# sdata[tid] += sdata[tid + s] for tid < s and tid + s < n (valid count `n`).
@inline function tree_step_kernel(i, data, bs::Int32, s::Int32, n::Int32)
    b, tid = divrem((i - 1) % Int32, s)
    if tid + s < n
        @inbounds data[b * bs + tid + Int32(1)] += data[b * bs + tid + s + Int32(1)]
    end
    return nothing
end

@inline function gather_kernel(i, blocksums, stats)
    @inbounds blocksums[i] = stats[(i - 1) * NTHR_PER_BLK + 1]
    return nothing
end

@inline function result_kernel(i, statsum, blocksums)
    @inbounds statsum[i] = blocksums[(i - 1) * NBLOCK + 1]
    return nothing
end

# sum_stats for all four statistics at once. Each thread of the original
# first sums exactly one element (n == number of threads), so only the trees
# remain. The tree runs in place on `stats`, which is zeroed before reuse.
function sum_stats(stats, statsum, blocksums)
    s = Int32(128)
    while s > 0
        JACC.parallel_for(range = Int(4 * NBLOCK * s), f = tree_step_kernel,
                          args = (stats, NTHR_PER_BLK, s, NTHR_PER_BLK), sync = false, shmem_size = 0)
        s >>= 1
    end
    JACC.parallel_for(range = Int(4 * NBLOCK), f = gather_kernel, args = (blocksums, stats), sync = false, shmem_size = 0)
    s = Int32(128)
    while s > 0
        JACC.parallel_for(range = Int(4 * s), f = tree_step_kernel,
                          args = (blocksums, NBLOCK, s, NBLOCK), sync = false, shmem_size = 0)
        s >>= 1
    end
    JACC.parallel_for(range = 4, f = result_kernel, args = (statsum, blocksums), sync = false, shmem_size = 0)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <number of blocks to sample>\n", PROGRAM_FILE)
        exit(1)
    end
    Nsample = parse(Int, args[1])
    n = Int(Npoint)

    x1, y1, z1, x2, y2, z2, psi = (JACC.array(Float32, n) for _ in 1:7)
    stats = JACC.array(Float32, 4 * n)
    blocksums = JACC.array(Float32, 4 * Int(NBLOCK))
    statsum = JACC.array(Float32, 4)
    ranstates = JACC.array(UInt32, n)

    JACC.parallel_for(range = n, f = initran_kernel, args = (UInt32(5551212), ranstates), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = initialize_kernel, args = (x1, y1, z1, x2, y2, z2, psi, ranstates), sync = false, shmem_size = 0)
    JACC.parallel_for(range = 4 * n, f = zero_stats_kernel, args = (stats,), sync = false, shmem_size = 0)

    # Equilibrate (also the JIT warm-up of propagate)
    JACC.parallel_for(range = n, f = propagate_kernel, args = (Neq, x1, y1, z1, x2, y2, z2, psi, stats, ranstates),
                      threads = Int(NTHR_PER_BLK), sync = false, shmem_size = 0)
    sum_stats(stats, statsum, blocksums)  # JIT warm-up; stats are zeroed below

    r1_tot = 0.0; r1_sq_tot = 0.0
    r2_tot = 0.0; r2_sq_tot = 0.0
    r12_tot = 0.0; r12_sq_tot = 0.0
    naccept = 0.0
    time = 0.0
    s = zeros(Float32, 4)

    for sample in 1:Nsample
        time += elapsed_ns() do
            JACC.parallel_for(range = 4 * n, f = zero_stats_kernel, args = (stats,), sync = false, shmem_size = 0)
            JACC.parallel_for(range = n, f = propagate_kernel,
                              args = (Ngen_per_block, x1, y1, z1, x2, y2, z2, psi, stats, ranstates),
                              threads = Int(NTHR_PER_BLK), sync = false, shmem_size = 0)
            sum_stats(stats, statsum, blocksums)
        end
        copyto!(s, statsum)
        naccept += s[4]
        d = Float32(Ngen_per_block * Npoint)
        sr1 = s[1] / d; sr2 = s[2] / d; sr12 = s[3] / d
        r1_tot += sr1; r1_sq_tot += sr1 * sr1
        r2_tot += sr2; r2_sq_tot += sr2 * sr2
        r12_tot += sr12; r12_sq_tot += sr12 * sr12
    end

    r1_tot /= Nsample; r1_sq_tot /= Nsample
    r2_tot /= Nsample; r2_sq_tot /= Nsample
    r12_tot /= Nsample; r12_sq_tot /= Nsample

    csqrt(x) = Base.Math.sqrt_llvm(x)  # C sqrt: NaN for a tiny negative variance
    r1s = csqrt((r1_sq_tot - r1_tot * r1_tot) / Nsample)
    r2s = csqrt((r2_sq_tot - r2_tot * r2_tot) / Nsample)
    r12s = csqrt((r12_sq_tot - r12_tot * r12_tot) / Nsample)

    @printf(" <r1>  = %.6f +- %.6f\n", r1_tot, r1s)
    @printf(" <r2>  = %.6f +- %.6f\n", r2_tot, r2s)
    @printf(" <r12> = %.6f +- %.6f\n", r12_tot, r12s)
    @printf(" acceptance ratio=%.1f%%\n", 100.0 * naccept / Float64(Npoint) / Float64(Ngen_per_block) / Float64(Nsample))
    @printf("Average execution time of kernels: %f (s)\n", (time * Float64(1.0f-9)) / Nsample)
end

main(ARGS)
