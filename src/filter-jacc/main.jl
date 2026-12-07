# filter: stream compaction of the positive elements of an array.
# Ported from filter-omp (both kernels and output text from filter-cuda).
# Usage: julia --project=../jacc-common main.jl <number of elements> <block size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The original aggregates the output slots per block (shared-memory counter,
# then one atomicAdd per block on nres) or per warp (coalesced_threads, one
# atomicAdd per warp). Without block cooperation this takes three launches:
# count the positives of each 32-element tile; one item per group of `G` tiles
# (G = block_size / 32 for the shared-memory kernel, 1 for the warp aggregate)
# reserves the group's slots with one atomic add on nres and turns the tile
# counts into tile offsets; then one item per element writes it at its tile's
# offset plus the number of positives before it in the tile. The slot order
# within a block differs from the original's; the check sorts the output, as
# in the original.
const TILE = Int32(32)
const V4 = NTuple{4, VecElement{Int32}}

# bit mask of the positives among the 32 elements of tile `t` (1-based), read
# as eight 16-byte vector loads (src4 is the zero-padded input as V4)
@inline function count_kernel(t, tcnt, tmask, src4)
    m = UInt32(0)
    b = (t - 1) % Int32 * Int32(8)
    Base.Cartesian.@nexprs 8 j -> begin
        @inbounds v_j = src4[b + Int32(j)]
        Base.Cartesian.@nexprs 4 q -> begin
            m |= ifelse(v_j[q].value > Int32(0), UInt32(1) << (4 * (j - 1) + q - 1), UInt32(0))
        end
    end
    @inbounds tmask[t] = m
    @inbounds tcnt[t] = count_ones(m) % Int32
    return nothing
end

@inline function reserve_kernel(g, tcnt, nres, ntiles::Int32, G::Int32)
    t0 = (g - 1) % Int32 * G
    t1 = min(t0 + G, ntiles)
    s = Int32(0)
    for t in t0:(t1 - Int32(1))
        @inbounds c = tcnt[t + Int32(1)]
        @inbounds tcnt[t + Int32(1)] = s
        s += c
    end
    s == Int32(0) && return nothing
    base = (JACC.@atomic :monotonic nres[1] += s) - s  # returns the new value
    for t in t0:(t1 - Int32(1))
        @inbounds tcnt[t + Int32(1)] += base
    end
    return nothing
end

@inline function write_kernel(i, dst, toff, tmask, src)
    e = (i - 1) % Int32
    @inbounds d = src[i]
    d > Int32(0) || return nothing
    t = e >> 5 + Int32(1)
    # positives before this element in its tile
    @inbounds c = count_ones(tmask[t] & ((UInt32(1) << (e & (TILE - Int32(1)))) - UInt32(1))) % Int32
    @inbounds dst[toff[t] + c + Int32(1)] = d
    return nothing
end

function run_filter!(dst, nres, tcnt, tmask, src, src4, n::Int32, G::Int32)
    ntiles = Int32(cld(n, TILE))
    fill!(nres, Int32(0))  # cudaMemset(d_nres, 0, sizeof(int))
    JACC.parallel_for(range = Int(ntiles), f = count_kernel, args = (tcnt, tmask, src4), sync = false, shmem_size = 0)
    JACC.parallel_for(range = cld(Int(ntiles), Int(G)), f = reserve_kernel,
                      args = (tcnt, nres, ntiles, G), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(n), f = write_kernel, args = (dst, tcnt, tmask, src), sync = false, shmem_size = 0)
end

# compare device results with host results
function check(d_nres, d_output, h_nres, h_output)
    nres = Int(Array(d_nres)[1])
    output = Array(view(d_output, 1:nres))
    fill!(view(d_output, 1:nres), Int32(0))  # clear device output
    sort!(output)
    return h_nres == nres && view(h_output, 1:h_nres) == output
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of elements> <block size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_elems, block_size, repeat = parse.(Int32, args)

    input = Int32[i - num_elems ÷ Int32(2) for i in Int32(0):(num_elems - Int32(1))]

    # std::shuffle with std::mt19937 (libstdc++): one uniform_int_distribution(0, i)
    # draw per element when the range is too large for the two-swaps-per-draw path
    g = MT19937(19937)
    @assert (UInt64(typemax(UInt32)) ÷ UInt64(num_elems)) < UInt64(num_elems) "two-swaps-per-draw path of std::shuffle not implemented"
    for i in 1:(length(input) - 1)
        j = uniform_int(g, 0, i)
        input[i + 1], input[j + 1] = input[j + 1], input[i + 1]
    end

    # Generate host output with host filtering code.
    h_output = filter(>(Int32(0)), input)
    h_flt_count = length(h_output)
    sort!(h_output)  # Sort the result for comparison

    # zero padding to whole tiles (zeros are not positive)
    d_input = JACC.array(vcat(input, zeros(Int32, cld(Int(num_elems), Int(TILE)) * Int(TILE) - Int(num_elems))))
    d_input4 = reinterpret(V4, d_input)
    d_output = JACC.zeros(Int32, Int(num_elems))
    d_nres = JACC.zeros(Int32, 1)
    d_tcnt = JACC.zeros(Int32, cld(Int(num_elems), Int(TILE)))
    d_tmask = JACC.zeros(UInt32, cld(Int(num_elems), Int(TILE)))

    for (label, G) in (("shared memory", max(Int32(1), block_size ÷ TILE)), ("global aggregate", Int32(1)))
        run_filter!(d_output, d_nres, d_tcnt, d_tmask, d_input, d_input4, num_elems, G)  # JIT warm-up
        t = elapsed_ns() do
            for _ in 1:repeat
                run_filter!(d_output, d_nres, d_tcnt, d_tmask, d_input, d_input4, num_elems, G)
            end
        end
        @printf("Average execution time of filter (%s) %f (ms)\n", label, (t * 1e-6) / repeat)
        match = check(d_nres, d_output, h_flt_count, h_output)
        println(match ? "PASS" : "FAIL")
    end
end

main(ARGS)
