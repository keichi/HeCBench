# atomicIntrinsics: every work item applies add, sub, max, min, and, or, xor,
# inc and dec atomically to nine shared counters (Int32, then UInt32).
# Ported from atomicIntrinsics-cuda (-omp has no max/min atomics and no inc/dec).
# Usage: julia --project=../jacc-common main.jl NUM REPEAT  (2^NUM work items)
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# CUDA's atomicInc/atomicDec (on the element read as unsigned int) are LLVM's
# atomicrmw uinc_wrap/udec_wrap (PTX atom.inc/atom.dec). UnsafeAtomics, which
# JACC.@atomic (Atomix) builds on, maps its inc_wrap/dec_wrap ops to them; it is
# reached through Atomix, the module that defines JACC.@atomic (not a new package).
# A custom op instead runs a CAS loop: 2^20 work items took 5.6 s per launch.
const UnsafeAtomics = parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics
const inc_wrap = UnsafeAtomics.inc_wrap
const dec_wrap = UnsafeAtomics.dec_wrap

# Relaxed like CUDA's atomic*; one atomic per operation and work item, as the
# original measures (no aggregation in registers).
@inline function test_kernel(i, g_odata::AbstractVector{T}, g_udata) where {T}
    tid = i - 1
    JACC.@atomic :monotonic g_odata[1] += T(10)
    JACC.@atomic :monotonic g_odata[2] -= T(10)
    JACC.@atomic :monotonic g_odata[3] max tid % T
    JACC.@atomic :monotonic g_odata[4] min tid % T
    JACC.@atomic :monotonic g_odata[5] & ((2 * tid + 7) % T)
    JACC.@atomic :monotonic g_odata[6] | ((Int32(1) << tid) % T)  # 0 for tid >= 32, as PTX shl
    JACC.@atomic :monotonic g_odata[7] ⊻ (tid % T)
    JACC.@atomic :monotonic g_udata[8] inc_wrap UInt32(17)
    JACC.@atomic :monotonic g_udata[9] dec_wrap UInt32(137)
    return nothing
end

function compute_gold(gpuData::Vector{T}, len::Int) where {T}
    ok = true
    fail(what, val, got) = (@printf("%s failed: %d != %d\n", what, val % Int32, got % Int32); ok = false)
    val = zero(T)
    for _ in 1:len; val += T(10); end
    val != gpuData[1] && fail("Add", val, gpuData[1])
    val = zero(T)
    for _ in 1:len; val -= T(10); end
    val != gpuData[2] && fail("Sub", val, gpuData[2])
    val = -256 % T
    for i in 0:(len - 1); val = max(val, i % T); end
    val != gpuData[3] && fail("Max", val, gpuData[3])
    val = T(256)
    for i in 0:(len - 1); val = min(val, i % T); end
    val != gpuData[4] && fail("Min", val, gpuData[4])
    val = T(0xff)
    for i in 0:(len - 1); val &= (2 * i + 7) % T; end
    val != gpuData[5] && fail("And", val, gpuData[5])
    val = zero(T)
    for i in 0:(len - 1); val |= (Int32(1) << i) % T; end
    val != gpuData[6] && fail("Or", val, gpuData[6])
    val = T(0xff)
    for i in 0:(len - 1); val ⊻= i % T; end
    val != gpuData[7] && fail("Xor", val, gpuData[7])
    limit = T(17)
    val = zero(T)
    for _ in 1:len; val = val >= limit ? zero(T) : val + one(T); end
    val != gpuData[8] && fail("atomicInc", val, gpuData[8])
    limit = T(137)
    val = zero(T)
    for _ in 1:len; val = (val == 0 || val > limit) ? limit : val - one(T); end
    val != gpuData[9] && fail("atomicDec", val, gpuData[9])
    println(ok ? "PASS" : "FAIL")
end

function testcase(::Type{T}, num::Int, repeat::Int) where {T}
    len = 1 << num
    numThreads = 256
    numBlocks = (len + numThreads - 1) ÷ numThreads
    gpuData = T[0, 0, -256 % T, 256, 255, 0, 255, 0, 0]
    dOData = JACC.array(T, length(gpuData))

    launch() = JACC.parallel_for(range = len, f = test_kernel, args = (dOData, T === UInt32 ? dOData : reinterpret(UInt32, dOData)), sync = false, shmem_size = 0)
    for _ in 1:repeat  # also the JIT warm-up
        copyto!(dOData, gpuData)
        launch()
    end
    copyto!(gpuData, dOData)
    compute_gold(gpuData, numThreads * numBlocks)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (t * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of atomic operations> <repeat>")
        exit(1)
    end
    num = parse(Int, args[1])
    repeat = parse(Int, args[2])
    testcase(Int32, num, repeat)
    testcase(UInt32, num, repeat)
end

main(ARGS)
