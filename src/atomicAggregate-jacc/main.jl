# atomicAggregate: warp-aggregated atomic increment (atomicAggInc), where the
# threads of a warp that hit the same address elect a leader that adds the
# group's count once. Ported from atomicAggregate-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
#
# Warp intrinsics (__match_any_sync, __shfl_sync, __popc) are not expressible
# in JACC. Each work item stands for one CUDA thread; its warp is the group of
# 32 consecutive items of a 256-item block. The match mask is derived from the
# address function (threadIdx.x % s): the matching lanes are those congruent
# to threadIdx.x mod s, so the leader (lowest lane) and popc(mask) have closed
# forms. Only the leader adds the group's count atomically, so the atomic
# traffic is the original's (one atomicAdd per warp and address). Evaluating
# all 32 lanes' addresses per item (the generic form) worked too but was
# compute bound: 1.36 ms per launch for every s vs 0.28-1.8 ms in CUDA. The
# old value the original rebuilds with __shfl_sync is discarded by its kernel
# and is not computed.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const nBlocks = 65536
const blockSize = 256

# pointer offset of thread `t` (threadIdx.x) in kernel k: d + threadIdx.x % s
@inline addr(t, s) = Core.Intrinsics.urem_int(t, s)

@inline function k(i, d, s)
    t = (i - 1) % Int32 & Int32(blockSize - 1)  # threadIdx.x
    lane = t & Int32(31)
    wb = t - lane                               # threadIdx.x of lane 0
    a = addr(t, s)
    # __match_any_sync in closed form: the lanes whose threadIdx.x is
    # congruent to t mod s; the leader is the lowest, the count is popc(mask)
    first = wb + addr(a - addr(wb, s) + s, s)
    if t == first
        cnt = Core.Intrinsics.udiv_int(wb + Int32(31) - first, s) + Int32(1)
        JACC.@atomic :monotonic d[a+1] += cnt
    end
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    n = nBlocks * blockSize

    # JIT warm-up on a scratch array
    w = JACC.zeros(Int32, 32)
    JACC.parallel_for(range = n, f = k, args = (w, Int32(32)), threads = blockSize, shmem_size = 0)

    ds = 32
    while ds >= 1
        d_d = JACC.zeros(Int32, ds)
        s = Int32(ds)
        t = elapsed_ns() do
            for _ in 1:repeat
                JACC.parallel_for(range = n, f = k, args = (d_d, s), sync = false,
                                  threads = blockSize, shmem_size = 0)
            end
        end
        @printf("Total kernel time (%d locations): %f (s)\n", ds, Float32(t * 1e-9))

        h_d = Array(d_d)
        # int arithmetic as in C: the count wraps for large repeat on both sides
        ok = all(==(Int32(blockSize ÷ ds) * Int32(nBlocks) * (repeat % Int32)), h_d)
        println(ok ? "PASS" : "FAIL")
        ds ÷= 2
    end
end

main(ARGS)
