# atomicCost: cost of global-memory atomic adds versus plain adds, per type.
# Ported from atomicCost-cuda. Usage: julia --project=../jacc-common main.jl <N> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256

# measure cost of additions without atomics
@inline function woAtomicOnGlobalMem(i, result, size::UInt32)
    tid = (i - 1) % UInt32
    for k in (tid * size):((tid + UInt32(1)) * size - UInt32(1))
        @inbounds result[i] += eltype(result)(k % UInt32(2))
    end
    return nothing
end

# measure cost of additions with atomics (relaxed, as CUDA atomicAdd)
@inline function wiAtomicOnGlobalMem(i, result, size::UInt32)
    tid = (i - 1) % UInt32
    for k in (tid * size):((tid + UInt32(1)) * size - UInt32(1))
        JACC.@atomic :monotonic result[i] += eltype(result)(k % UInt32(2))
    end
    return nothing
end

function atomicCost(::Type{T}, length, size, repeat) where {T}
    @printf("\n\n")
    @printf("Each thread sums up %d elements\n", size)

    num_threads = length ÷ size
    @assert length % size == 0
    @assert num_threads % BLOCK_SIZE == 0

    d_result_wi = JACC.zeros(T, num_threads)
    d_result_wo = JACC.zeros(T, num_threads)
    sz = UInt32(size)

    # JIT warm-up on a scratch array (the results depend on the launch count)
    scratch = JACC.zeros(T, BLOCK_SIZE)
    JACC.parallel_for(range = BLOCK_SIZE, f = wiAtomicOnGlobalMem, args = (scratch, sz), shmem_size = 0)
    JACC.parallel_for(range = BLOCK_SIZE, f = woAtomicOnGlobalMem, args = (scratch, sz), shmem_size = 0)

    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = num_threads, f = wiAtomicOnGlobalMem, args = (d_result_wi, sz),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
        end
    end
    @printf("Average execution time of WithAtomicOnGlobalMem: %f (us)\n", time * 1.0f-3 / repeat)
    result_wi = Array(d_result_wi)

    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = num_threads, f = woAtomicOnGlobalMem, args = (d_result_wo, sz),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
        end
    end
    @printf("Average execution time of WithoutAtomicOnGlobalMem: %f (us)\n", time * 1.0f-3 / repeat)
    result_wo = Array(d_result_wo)

    # memcmp: compare the bit patterns
    diff = reinterpret(UInt8, result_wi) != reinterpret(UInt8, result_wo)
    @printf("%s\n", diff ? "FAIL" : "PASS")
    finalize(d_result_wi); finalize(d_result_wo)
    GC.gc()
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <N> <repeat>\n", PROGRAM_FILE)
        @printf("N: the number of elements to sum per thread (1 - 16)\n")
        exit(1)
    end
    nelems = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    len = 922521600
    @assert len % BLOCK_SIZE == 0

    @printf("\nFP64 atomic add\n")
    atomicCost(Float64, len, nelems, repeat)

    @printf("\nINT32 atomic add\n")
    atomicCost(Int32, len, nelems, repeat)

    @printf("\nFP32 atomic add\n")
    atomicCost(Float32, len, nelems, repeat)
end

main(ARGS)
