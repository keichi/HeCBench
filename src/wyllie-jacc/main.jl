# wyllie: list ranking by Wyllie's pointer jumping.
# Ported from wyllie-cuda. Usage: julia --project=../jacc-common main.jl <list size> <0 or 1> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NIL = -1
const MASK = Int64(0xFFFFFFFF)

# Each entry packs (next << 32) | rank, where rank is the distance to next; any
# mix of old and new entries is such a pair, so the unsynchronised jumps of the
# original stay correct. Its __syncthreads (no shared memory) is dropped.
@inline function wyllie(i, list)
    index = i
    while true
        @inbounds node = list[index]
        node >> 32 == NIL && break
        @inbounds next = list[(node >> 32) + 1]
        next >> 32 == NIL && break
        temp = node & MASK
        temp += next & MASK
        temp += (next >> 32) << 32
        @inbounds list[index] = temp
    end
    return nothing
end

function ordered_list!(next)
    n = length(next)
    for i in 0:(n - 2)
        next[i + 1] = i + 1
    end
    next[n] = NIL
end

function random_list!(next)
    g = CRand(123)
    n = length(next)
    nElems = n
    freeList = trues(nElems)
    nil = crand(g) % (nElems - 1) + 1
    freeList[nil + 1] = false
    next[nil + 1] = NIL
    prev_pos = nil
    while (nElems -= 1) > 1
        pos = 0
        while true
            pos = crand(g) % (n - 1) + 1
            freeList[pos + 1] || continue
            break
        end
        freeList[pos + 1] = false
        next[pos + 1] = prev_pos
        prev_pos = pos
    end
    next[1] = prev_pos  # the first element is always the head
end

function main(args)
    if length(args) != 3
        @printf("Usage: ./%s <list size> <0 or 1> <repeat>", PROGRAM_FILE)
        @printf("0 and 1 indicate an ordered list and a random list, respectively\n")
        exit(-1)
    end
    elems = parse(Int32, args[1])
    setRandomList = parse(Int32, args[2])
    repeat = parse(Int, args[3])

    next = Vector{Int32}(undef, elems)
    setRandomList != 0 ? random_list!(next) : ordered_list!(next)
    rank = [x == NIL ? Int32(0) : Int32(1) for x in next]
    list = [(Int64(next[i]) << 32) | Int64(rank[i]) for i in 1:elems]

    d_list = JACC.array(Int64, Int(elems))
    work() = JACC.parallel_for(range = Int(elems), f = wyllie, args = (d_list,),
                               threads = 256, sync = false, shmem_size = 0)

    time = 0.0
    for i in 0:repeat
        copyto!(d_list, list)
        t = elapsed_ns(work)
        if i > 0
            time += t
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (time * 1.0f-6) / repeat)

    d_res = Array(d_list)
    d_res .&= MASK

    # compute distance from the *end* of the list (the first element is the head node)
    h_res = Vector{Int64}(undef, elems)
    h_res[1] = elems - 1
    i = 0
    for r in 1:(elems - 1)
        h_res[next[i + 1] + 1] = elems - 1 - r
        i = next[i + 1]
    end

    println(h_res == d_res ? "PASS" : "FAIL")
end

main(ARGS)
