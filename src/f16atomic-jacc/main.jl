# f16atomic: cost of 16-bit floating-point (half2 / bfloat162) atomic adds on global memory.
# Ported from f16atomic-cuda (-omp has no bf16 part).
# Usage: julia --project=../jacc-common main.jl <N> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kBlockSize = 256
const kFp16MaxExactInt = 2048
const kBf16MaxExactInt = 256

# Each pair (x, y) is packed into one UInt32 (x in the low half, as __half2).
# JACC exposes no packed half2/bfloat162 atomic add, so the pair is updated
# with a 32-bit CAS loop (the 3-argument @atomic) applying the packed add.
struct FP16 end
struct BF16 end

@inline widen16(::Type{FP16}, h::UInt16) = Float32(reinterpret(Float16, h))
@inline narrow16(::Type{FP16}, f::Float32) = reinterpret(UInt16, Float16(f))
@inline widen16(::Type{BF16}, h::UInt16) = reinterpret(Float32, UInt32(h) << 16)
@inline function narrow16(::Type{BF16}, f::Float32)  # round to nearest even (no NaNs here)
    b = reinterpret(UInt32, f)
    return ((b + (0x00007fff + ((b >> 16) & 0x00000001))) >> 16) % UInt16
end
@inline add16(T, a::UInt16, b::UInt16) = narrow16(T, widen16(T, a) + widen16(T, b))

struct PairAdd{T} end
@inline (::PairAdd{T})(old::UInt32, v::UInt32) where {T} =
    UInt32(add16(T, old % UInt16, v % UInt16)) |
    (UInt32(add16(T, (old >> 16) % UInt16, (v >> 16) % UInt16)) << 16)

@inline function atomic_kernel(tid, result, val::UInt32, op)
    JACC.@atomic :monotonic result[(tid - 1) % Int32 % Int32(kBlockSize) + Int32(1)] op val
    return nothing
end

const ONE = Dict(FP16 => 0x3c00, BF16 => 0x3f80)

function verifyAtomicPairs(T, result, active_threads, max_exact_int)
    base_hits_per_slot = active_threads ÷ kBlockSize
    extra_slots = active_threads % kBlockSize
    for i in 0:(kBlockSize - 1)
        slot_hits = base_hits_per_slot + (i < extra_slots ? 1 : 0)
        expected = Float32(min(slot_hits, max_exact_int))
        even = widen16(T, result[i + 1] % UInt16)
        odd = widen16(T, (result[i + 1] >> 16) % UInt16)
        if even != 0.0f0 || odd != expected
            @printf("FAIL at slot %d: expected (0.0, %f), got (%f, %f)\n", i, expected, even, odd)
            return false
        end
    end
    return true
end

function atomicCost(T, nelems, repeat, max_exact_int)
    d_result = JACC.zeros(UInt32, kBlockSize)
    val = UInt32(ONE[T]) << 16  # {ZERO, ONE}
    op = PairAdd{T}()
    n = nelems ÷ 2
    launch() = JACC.parallel_for(range = n, f = atomic_kernel, args = (d_result, val, op),
                                 sync = false, shmem_size = 0)
    launch()
    pass = verifyAtomicPairs(T, Array(d_result), n, max_exact_int)
    println(pass ? "PASS" : "FAIL")
    pass || return false

    fill!(d_result, UInt32(0))
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of 16-bit floating-point atomic add on global memory: %f (us)\n",
            Float32(time) * 1.0f-3 / repeat)
    return true
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <N> <repeat>\n", PROGRAM_FILE)
        @printf("N: total number of elements (a multiple of 2)\n")
        exit(1)
    end
    nelems = parse(Int, args[1])
    repeat = parse(Int, args[2])
    @assert nelems > 0 && (nelems % 2) == 0

    @printf("\nFP16 atomic add\n")
    fp16_pass = atomicCost(FP16, nelems, repeat, kFp16MaxExactInt)
    @printf("\nBF16 atomic add\n")
    bf16_pass = atomicCost(BF16, nelems, repeat, kBf16MaxExactInt)
    exit((fp16_pass && bf16_pass) ? 0 : 1)
end

main(ARGS)
