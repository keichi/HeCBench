# bscan: block-wide binary prefix sums (Harris & Garland), every block scanning the same input.
# Ported from bscan-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <repeat>
# JACC has no ballot or warp scan: a first launch computes, per block, each warp's ballot word
# and the exclusive scan of the warp totals (one work item per block, serially); a second launch
# gives each output popc(ballot & lanemask_lt) + its warp's prefix. Every block still does its
# own scan, as in CUDA. A JACC.shared version (predicate bytes + popcounts) was 3.3x slower.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline valid(x) = x > 0

# Per block: each warp's ballot of valid() and the exclusive scan of the warp totals, packed as
# (prefix << 32) | ballot, one word per (block, warp).
@inline function block_ballots(i, ballots, g_idata, N::Int32)
    nw = N >> 5
    b = (i - Int32(1)) % Int32
    s = UInt32(0)
    for w in Int32(0):nw - Int32(1)
        m = UInt32(0)
        for l in Int32(0):Int32(31)
            @inbounds m |= UInt32(valid(g_idata[(w << 5) + l + Int32(1)])) << l
        end
        @inbounds ballots[b * nw + w + Int32(1)] = (UInt64(s) << 32) | m
        s += count_ones(m) % UInt32
    end
    return nothing
end

# Per output: popc(ballot & lanemask_lt) plus the earlier warps' total.
@inline function binary_scan(i, g_odata, ballots, N::Int32)
    i0 = (i - Int32(1)) % Int32
    b, t = divrem(i0, N)
    v = @inbounds ballots[b * (N >> 5) + (t >> 5) + Int32(1)]
    mask = (UInt32(1) << (t & Int32(31))) - UInt32(1)
    @inbounds g_odata[i] = (count_ones(v % UInt32 & mask) + (v >> 32)) % Int32
    return nothing
end

function bscan(N::Int, repeat::Int)
    grid_size = 12 * 7 * 8 * 9 * 10
    h_in = zeros(Int32, N)
    h_out = zeros(Int32, N)
    ref_out = zeros(Int32, N)
    d_in = JACC.array(h_in)
    d_out = JACC.array(Int32, grid_size * N)
    ballots = JACC.array(UInt64, grid_size * (N ÷ 32))
    launch = () -> begin
        JACC.parallel_for(range = grid_size, f = block_ballots, args = (ballots, d_in, Int32(N)),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = grid_size * N, f = binary_scan, args = (d_out, ballots, Int32(N)),
                          sync = false, threads = N, shmem_size = 0)
    end
    launch()  # untimed JIT warm-up
    elapsed_ns(launch)

    ok = true
    time = 0.0
    g = CRand(123)
    valid_count = 0
    for i in 0:repeat-1
        for n in 1:N
            h_in[n] = crand(g) % Int32(N) - Int32(N ÷ 2)
            valid(h_in[n]) && (valid_count += 1)
        end
        copyto!(d_in, h_in)
        time += Int(elapsed_ns(launch))
        copyto!(h_out, 1, d_out, (i % grid_size) * N + 1, N)

        ref_out[1] = 0
        ok &= h_out[1] == ref_out[1]
        for k in 2:N
            ref_out[k] = ref_out[k-1] + (h_in[k-1] > 0)
            ok &= ref_out[k] == h_out[k]
        end
        ok || break
    end

    @printf("Block size = %d, ratio of valid elements = %f, verify = %s\n",
            N, Float32(valid_count) / Float32(N * repeat), ok ? "PASS" : "FAIL")
    if ok
        @printf("Average execution time: %f (us)\n", (time * 1e-3) / repeat)
        @printf("Billion elements per second: %f\n\n", grid_size * N * repeat / time)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    for N in (32, 64, 128, 256, 512, 1024)
        bscan(N, repeat)
    end
end

main(ARGS)
