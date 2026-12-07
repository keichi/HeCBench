# assert: cost of device-side assertions, and a kernel whose assertions fail.
# Ported from assert-cuda (the -omp version swallows the failure and lacks the
# error check). Behaviour of the Makefile build (asserts enabled): the failing
# assertions in testKernel make the device synchronization report an error,
# which is the expected outcome ("returned OK", exit 0). The CMake Release
# build defines NDEBUG, so there the asserts are compiled out and the CUDA
# binary prints "returned ERROR!" and exits 1.
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Tests assert function.
# Thread whose id >= N will fail the assertion.
@inline function testKernel(i, N::Int32)
    gid = (i - 1) % Int32
    @assert gid < N
    return nothing
end

# Performance impact of assert(); nthreads = blockDim.x * gridDim.x
@inline function perfKernel(i, nthreads::Int32)
    gid = (i - 1) % Int32
    @assert gid <= nthreads
    s = Int32(0)
    for n in Int32(1):gid
        s += Int32(1); @assert s <= gid
    end
    return nothing
end

@inline function perfKernel2(i)
    gid = (i - 1) % Int32
    s = Int32(0)
    for n in Int32(1):gid
        s += Int32(1); @assert s <= gid
    end
    return nothing
end

function runPerf()
    Nblocks = 1000
    Nthreads = 256
    n = Nblocks * Nthreads

    # JIT warm-up of both kernels (the CUDA timings include no compilation)
    JACC.parallel_for(range = Nthreads, f = perfKernel, args = (Int32(n),), threads = Nthreads, shmem_size = 0)
    JACC.parallel_for(range = Nthreads, f = perfKernel2, args = (), threads = Nthreads, shmem_size = 0)

    @printf("\nLaunch kernel to evaluate the impact of assertion on performance \n")
    @printf("Each thread in the kernel executes threadID + 1 assertions\n")
    t = elapsed_ns(() -> JACC.parallel_for(range = n, f = perfKernel, args = (Int32(n),),
                                           threads = Nthreads, shmem_size = 0, sync = false))
    @printf("Kernel time : %f\n", Float32(t * 1e-9))

    @printf("Each thread in the kernel executes threadID assertions\n")
    t = elapsed_ns(() -> JACC.parallel_for(range = n, f = perfKernel2, args = (),
                                           threads = Nthreads, shmem_size = 0, sync = false))
    @printf("Kernel time : %f\n", Float32(t * 1e-9))
    return true
end

function runTest()
    Nblocks = 2
    Nthreads = 32

    @printf("\nLaunch kernel to generate assertion failures\n")
    flush(stdout)
    failed = false
    msg = ""
    try
        JACC.parallel_for(range = Nblocks * Nthreads, f = testKernel, args = (Int32(60),),
                          threads = Nthreads, shmem_size = 0, sync = false)
        # Synchronize (flushes assert output).
        @printf("\n-- Begin assert output\n\n")
        flush(stdout)
        JACC.synchronize()
    catch e
        # The original accepts only cudaErrorAssert; CUDA.jl reports a failed
        # device @assert as KernelException (any device-side exception, so
        # slightly coarser). Anything else is an unexpected error.
        failed = nameof(typeof(e)) === :KernelException
        msg = sprint(showerror, e)
        failed || println(stderr, "Unexpected error: ", msg)
    end
    @printf("\n-- End assert output\n\n")

    # Check for errors and failed asserts in the asynchronous kernel launch.
    if failed
        @printf("Device assert failed as expected, CUDA error message is: %s\n\n", msg)
    end
    return failed
end

function main()
    # The test expects no assertError
    runPerf()

    # The test expects assertError
    testResult = runTest()

    @printf("Test assert completed, returned %s\n", testResult ? "OK" : "ERROR!")
    flush(stdout)
    testResult || exit(1)
    exit(0)
end

main()
