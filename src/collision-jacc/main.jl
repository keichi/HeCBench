# collision: detect duplicate values across a 32-lane warp with a bitonic sort
# network, as a flag per lane (checkDuplicates) and as a mask of colliding
# lanes (checkDuplicateMask). Ported from collision-cuda (there is no -omp).
# The warp shuffles (__shfl_xor_sync, __shfl_up_sync), __any_sync and
# __ballot_sync become exchanges through JACC.shared in one 32-item block,
# with a barrier on each side of every exchange.
# Usage: julia --project=../jacc-common main.jl repeat
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARP = 32

# value (k, v) held by lane `src`; every lane calls it (it has barriers)
@inline function shfl(sh, lane::Int32, k::Int32, v::Int32, src::Int32)
    @inbounds sh[lane+1] = k
    @inbounds sh[WARP+lane+1] = v
    JACC.sync_workgroup()
    @inbounds k2 = sh[src+1]
    @inbounds v2 = sh[WARP+src+1]
    JACC.sync_workgroup()
    return k2, v2
end

# __ballot_sync over all 32 lanes
@inline function ballot(sh, lane::Int32, pred::Bool)
    @inbounds sh[lane+1] = Int32(pred)
    JACC.sync_workgroup()
    m = 0x00000000
    for j in 0:WARP-1
        @inbounds m |= UInt32(sh[j+1] != 0) << j
    end
    JACC.sync_workgroup()
    return m
end

@inline getbit(val::Int32, pos) = (val >> pos) & Int32(1)

# shflSwap with LessThan<Pair<K, V>>; a plain int key sorts as a pair with v = 0
@inline function shfl_swap(sh, lane, k, v, mask, dir)
    k2, v2 = shfl(sh, lane, k, v, lane ⊻ Int32(mask))
    less = (k < k2) || (k == k2 && v < v2)
    return Int32(less) == dir ? (k2, v2) : (k, v)
end

# warpBitonicSort<Pair, LessThan>
@inline function bitonic(sh, lane::Int32, k::Int32, v::Int32)
    # 2
    k, v = shfl_swap(sh, lane, k, v, 0x01, getbit(lane, 1) ⊻ getbit(lane, 0))
    # 4
    k, v = shfl_swap(sh, lane, k, v, 0x02, getbit(lane, 2) ⊻ getbit(lane, 1))
    k, v = shfl_swap(sh, lane, k, v, 0x01, getbit(lane, 2) ⊻ getbit(lane, 0))
    # 8
    k, v = shfl_swap(sh, lane, k, v, 0x04, getbit(lane, 3) ⊻ getbit(lane, 2))
    k, v = shfl_swap(sh, lane, k, v, 0x02, getbit(lane, 3) ⊻ getbit(lane, 1))
    k, v = shfl_swap(sh, lane, k, v, 0x01, getbit(lane, 3) ⊻ getbit(lane, 0))
    # 16
    k, v = shfl_swap(sh, lane, k, v, 0x08, getbit(lane, 4) ⊻ getbit(lane, 3))
    k, v = shfl_swap(sh, lane, k, v, 0x04, getbit(lane, 4) ⊻ getbit(lane, 2))
    k, v = shfl_swap(sh, lane, k, v, 0x02, getbit(lane, 4) ⊻ getbit(lane, 1))
    k, v = shfl_swap(sh, lane, k, v, 0x01, getbit(lane, 4) ⊻ getbit(lane, 0))
    # 32
    k, v = shfl_swap(sh, lane, k, v, 0x10, getbit(lane, 4))
    k, v = shfl_swap(sh, lane, k, v, 0x08, getbit(lane, 3))
    k, v = shfl_swap(sh, lane, k, v, 0x04, getbit(lane, 2))
    k, v = shfl_swap(sh, lane, k, v, 0x02, getbit(lane, 1))
    k, v = shfl_swap(sh, lane, k, v, 0x01, getbit(lane, 0))
    return k, v
end

# checkDuplicates kernel: warpHasCollision
function dup_kernel(i, v, has_duplicate)
    sh = shared_inline(SharedZeros{Int32,2 * WARP}())
    lane = (i - 1) % Int32
    k, _ = bitonic(sh, lane, @inbounds(v[lane+1]), Int32(0))
    lower, _ = shfl(sh, lane, k, Int32(0), max(lane - Int32(1), Int32(0)))  # __shfl_up_sync(.., 1)
    dup = lower == k && lane != 0
    @inbounds has_duplicate[lane+1] = Int32(ballot(sh, lane, dup) != 0)  # __any_sync
    return nothing
end

# checkDuplicateMask kernel: warpCollisionMask
function mask_kernel(i, v, duplicate_mask)
    sh = shared_inline(SharedZeros{Int32,2 * WARP}())
    lane = (i - 1) % Int32
    k, src = bitonic(sh, lane, @inbounds(v[lane+1]), lane)
    lower, _ = shfl(sh, lane, k, Int32(0), max(lane - Int32(1), Int32(0)))
    dup = Int32(lower == k && lane != 0)
    _, d = bitonic(sh, lane, src, dup)   # sort back by originating lane
    mask = ballot(sh, lane, d != 0)
    if lane == 0
        @inbounds duplicate_mask[1] = mask
    end
    return nothing
end

# __device__ int hasDuplicate[32] and unsigned duplicateMask
const HAS_DUPLICATE = JACC.zeros(Int32, WARP)
const DUPLICATE_MASK = JACC.zeros(UInt32, 1)

function check_duplicates(v::Vector{Int32})
    dev = JACC.array(v)
    JACC.parallel_for(range = WARP, threads = WARP, f = dup_kernel, args = (dev, HAS_DUPLICATE),
                      sync = false, shmem_size = 2 * WARP * sizeof(Int32))
    has = Array(HAS_DUPLICATE)
    finalize(dev)
    return has
end

function check_duplicate_mask(v::Vector{Int32})
    dev = JACC.array(v)
    JACC.parallel_for(range = WARP, threads = WARP, f = mask_kernel, args = (dev, DUPLICATE_MASK),
                      sync = false, shmem_size = 2 * WARP * sizeof(Int32))
    mask = Array(DUPLICATE_MASK)[1]
    finalize(dev)
    return mask
end

# ND - numDups distinct rand() values, then numDups copies of the first
function make_values(g::CRand, ND, numDups)
    v = Int32[]
    for _ in 1:ND-numDups
        r = Int32(0)
        while true
            r = crand(g)
            r in v || break
        end
        push!(v, r)
    end
    for _ in 1:numDups
        push!(v, v[1])
    end
    return v
end

function test_collision(g::CRand, ND)
    for numDups in 0:ND-1
        v = make_values(g, ND, numDups)
        @assert ND == length(v)
        for dup in check_duplicates(v)
            @assert (numDups > 0) == (dup != 0)
        end
    end
end

function test_collision_mask(g::CRand, ND)
    for numDups in 0:ND-1
        v = make_values(g, ND, numDups)
        @assert ND == length(v)
        mask = check_duplicate_mask(v)
        expected = numDups > 0 ? 0xffffffff << (ND - numDups) : 0x00000000
        if expected != mask
            @printf("Error: numDups=%d expected=%x mask=%x\n", numDups, expected, mask)
            break
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    g = CRand(123)
    num_dup = 32
    repeat = parse(Int, args[1])

    # JIT warm-up of both paths on fixed inputs (no rand() draws)
    w = collect(Int32(0):Int32(31))
    check_duplicates(w)
    check_duplicate_mask(w)

    t = elapsed_ns() do
        for _ in 1:repeat
            test_collision(g, num_dup)
        end
    end
    @printf("Average execution time of the function test_collision: %f (us)\n", t * 1.0f-3 / repeat)

    t = elapsed_ns() do
        for _ in 1:repeat
            test_collision_mask(g, num_dup)
        end
    end
    @printf("Average execution time of the function test_collisionMask: %f (us)\n", t * 1.0f-3 / repeat)
end

main(ARGS)
