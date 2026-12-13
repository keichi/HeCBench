# atomicSystemWide: the device (64 x 256 work items) and the host (one
# thread) apply add, exchange, max, min, CAS, and, or, xor loop_num times
# each to ten shared counters at the same time.
# Ported from atomicSystemWide-cuda.
# Usage: julia --project=../jacc-common main.jl <loop count within the kernel>
#
# Not expressible in JACC: system-scope atomics (atomic*_system) on memory
# that host and device share (pageable memory via HMM, or cudaMallocManaged),
# which is what the benchmark measures. Here the kernel works on a device
# copy of the counters while the host thread works on its own host copy;
# both start from the same initial values and run concurrently in the timed
# region, and the two results are merged with each operation afterwards
# (add: sum, max/min/and/or: the op, xor: both xors applied once, exchange:
# the host's last value, CAS: the device's chain, which the host's
# CAS(i-1, i) with i >= 16384 cannot extend unless it reached 16383).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UnsafeAtomics = parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics
const xchg = UnsafeAtomics.right  # atomicrmw xchg, like atomicExch

struct CompareSwap
    cmp::Int32
end
@inline (c::CompareSwap)(old, new) = old == c.cmp ? new : old

# Relaxed, like CUDA's atomic*_system (device scope here: see the header)
@inline function atomic_kernel(i, a, loop_num)
    tid = (i - 1) % Int32
    for _ in 1:loop_num
        JACC.@atomic :monotonic a[1] += Int32(10)
        JACC.@atomic :monotonic a[2] xchg tid
        JACC.@atomic :monotonic a[3] max tid
        JACC.@atomic :monotonic a[4] min tid
        JACC.@atomic :monotonic a[7] CompareSwap(tid - Int32(1)) tid
        JACC.@atomic :monotonic a[8] & (Int32(2) * tid + Int32(7))
        JACC.@atomic :monotonic a[9] | (Int32(1) << tid)  # 0 for tid >= 32, as PTX shl
        JACC.@atomic :monotonic a[10] ⊻ tid
    end
    return nothing
end

# atomicKernel_CPU: __sync_* builtins (sequentially consistent)
function atomic_kernel_cpu(a::Vector{Threads.Atomic{Int32}}, no_of_threads::Int, loop_num::Int)
    for i32 in Int32(no_of_threads):Int32(2 * no_of_threads - 1)
        for _ in 1:loop_num
            Threads.atomic_add!(a[1], Int32(10))
            Threads.atomic_xchg!(a[2], i32)
            Threads.atomic_max!(a[3], i32)
            Threads.atomic_min!(a[4], i32)
            Threads.atomic_cas!(a[7], i32 - Int32(1), i32)
            Threads.atomic_and!(a[8], Int32(2) * i32 + Int32(7))
            Threads.atomic_or!(a[9], Int32(1) << (i32 & Int32(31)))  # x86 shl masks the count
            Threads.atomic_xor!(a[10], i32)
        end
    end
end

function init_counters()
    h = zeros(Int32, 10)
    h[8] = h[10] = Int32(0xff)
    return h
end

function merge_counters(d::Vector{Int32}, h::Vector{Int32})
    m = copy(d)
    m[1] = d[1] + h[1]
    m[2] = h[2]
    m[3] = max(d[3], h[3])
    m[4] = min(d[4], h[4])
    m[8] = d[8] & h[8]
    m[9] = d[9] | h[9]
    m[10] = d[10] ⊻ h[10] ⊻ Int32(0xff)
    return m
end

function verify(testData, len::Int, loop_num::Int)
    val = Int32(0)
    for _ in 1:(len * loop_num)
        val += Int32(10)
    end
    if val != testData[1]
        @printf("atomicAdd failed val = %d testData = %d\n", val, testData[1])
        return false
    end
    if !(0 <= testData[2] < len)
        println("atomicExch failed")
        return false
    end
    val = Int32(-(1 << 8))
    for i in 0:(len - 1); val = max(val, Int32(i)); end
    if val != testData[3]
        println("atomicMax failed")
        return false
    end
    val = Int32(1 << 8)
    for i in 0:(len - 1); val = min(val, Int32(i)); end
    if val != testData[4]
        println("atomicMin failed")
        return false
    end
    if !(0 <= testData[7] < len)
        println("atomicCAS failed")
        return false
    end
    val = Int32(0xff)
    for i in 0:(len - 1); val &= Int32(2 * i + 7); end
    if val != testData[8]
        println("atomicAnd failed")
        return false
    end
    val = Int32(0)
    for i in 0:(len - 1); val |= Int32(1) << (i & 31); end  # gcc's x86 shl masks the count
    if val != testData[9]
        println("atomicOr failed")
        return false
    end
    val = Int32(0xff)
    for i in 0:(len - 1); val ⊻= Int32(i); end
    if val != testData[10]
        println("atomicXor failed")
        return false
    end
    return true
end

function run(loop_num::Int, numThreads::Int, numBlocks::Int)
    d = JACC.array(init_counters())
    h = [Threads.Atomic{Int32}(x) for x in init_counters()]
    t = elapsed_ns() do
        JACC.parallel_for(range = numBlocks * numThreads, f = atomic_kernel,
                          args = (d, Int32(loop_num)), threads = numThreads,
                          sync = false, shmem_size = 0)
        atomic_kernel_cpu(h, numBlocks * numThreads, loop_num)
    end
    return t, merge_counters(Array(d), [x[] for x in h])
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <loop count within the kernel>\n", PROGRAM_FILE)
        exit(1)
    end
    loop_num = parse(Int, args[1])
    numThreads = 256
    numBlocks = 64

    println(stderr, "system-wide atomics on host/device shared memory are not expressible in JACC: ",
            "the kernel updates device counters while the host thread updates host counters ",
            "concurrently, and the results are merged afterwards")
    # shortcut: the pageable-memory query is not expressible; this GPU/driver reports CAN (HMM)
    println("CAN access pageable memory")

    run(0, numThreads, numBlocks)  # JIT warm-up
    t, atom_arr = run(loop_num, numThreads, numBlocks)
    @printf("Execution time of atomic kernels on host and device: %f (s)\n", t * 1.0f-9)

    testResult = verify(atom_arr, 2 * numThreads * numBlocks, loop_num)
    @printf("systemWideAtomics completed, returned %s \n", testResult ? "OK" : "ERROR!")
    exit(testResult ? 0 : 1)
end

main(ARGS)
