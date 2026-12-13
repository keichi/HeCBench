# streamOrderedAllocation: vector add with per-iteration allocation, copies and
# frees: plain (cudaMalloc/cudaFree), stream ordered (cudaMallocAsync/
# cudaFreeAsync on a non-blocking stream, pool release threshold 0), and
# stream ordered with release threshold ULONG_MAX.
# Ported from streamOrderedAllocation-cuda. Usage: julia --project=../jacc-common main.jl
#
# Not expressible in JACC: stream-ordered allocation (cudaMallocAsync/
# cudaFreeAsync), memory pool attributes (release threshold), asynchronous
# copies on a stream. All three sections allocate with JACC.array and free
# with finalize, which with the CUDA backend go through CUDA.jl's own memory
# pool; copies are synchronous copyto! (pageable host memory, as in the
# original); the kernel runs on a JACC stream in sections 2 and 3. So the
# sections differ only in the stream the kernel uses.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const REPEAT = 100

@inline function vector_add(i, a, b, c)
    @inbounds c[i] = a[i] + b[i]
    return nothing
end

function check(name, nelem, a, b, c)
    println("> Checking the results from vectorAddGPU() ...")
    errorNorm = 0.0f0
    refNorm = 0.0f0
    for n in 1:nelem
        ref = a[n] + b[n]
        diff = c[n] - ref
        errorNorm += diff * diff
        refNorm += ref * ref
    end
    errorNorm = Float32(sqrt(Float64(errorNorm)))
    refNorm = Float32(sqrt(Float64(refNorm)))
    ok = errorNorm / refNorm < 1.0f-6
    ok && println("$name PASSED")
    return ok
end

# one iteration: allocate, copy in, add, free inputs, copy out, free output
function iteration(nelem, a, b, c, stream)
    d_a = JACC.array(Float32, nelem)
    d_b = JACC.array(Float32, nelem)
    d_c = JACC.array(Float32, nelem)
    copyto!(d_a, a)
    copyto!(d_b, b)
    if stream === nothing
        JACC.parallel_for(range = nelem, f = vector_add, args = (d_a, d_b, d_c),
                          sync = false, threads = 256, shmem_size = 0)
    else
        JACC.synchronize()   # the copies ran on the default stream
        JACC.parallel_for(range = nelem, f = vector_add, args = (d_a, d_b, d_c),
                          stream = stream, sync = false, threads = 256, shmem_size = 0)
        JACC.synchronize(stream = stream)
    end
    finalize(d_a)
    finalize(d_b)
    copyto!(c, d_c)
    finalize(d_c)
end

function run_section(name, nelem, a, b, c, timing, use_stream)
    println("Starting $name()")
    stream = use_stream ? JACC.create_stream() : nothing
    t = time_ns()
    for i in 1:REPEAT
        iteration(nelem, a, b, c, stream)
    end
    JACC.synchronize()   # cudaStreamSynchronize / cudaMemcpy at the end of each iteration
    t = time_ns() - t
    ok = true
    if timing
        @printf("Total elapsed time: %f (us) over %d iterations\n", Float32(t) * 1.0f-3, REPEAT)
    else
        ok = check(name, nelem, a, b, c)
    end
    stream === nothing || finalize(stream)
    return ok
end

function main()
    println(stderr, "streamOrderedAllocation: cudaMallocAsync/cudaFreeAsync and pool release thresholds " *
                    "are not expressible in JACC; every section uses JACC.array/finalize (CUDA.jl's pool) " *
                    "and synchronous copies")
    nelem = 33554432
    g = CRand()
    a = Vector{Float32}(undef, nelem)
    b = Vector{Float32}(undef, nelem)
    for n in 1:nelem
        a[n] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
        b[n] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end
    c = Vector{Float32}(undef, nelem)

    # disable timing
    r0 = run_section("basicAllocation", nelem, a, b, c, false, false)
    r1 = run_section("basicStreamOrderedAllocation", nelem, a, b, c, false, true)
    r2 = run_section("streamOrderedAllocationPostSync", nelem, a, b, c, false, true)

    # enable timing
    run_section("basicAllocation", nelem, a, b, c, true, false)
    run_section("basicStreamOrderedAllocation", nelem, a, b, c, true, true)
    run_section("streamOrderedAllocationPostSync", nelem, a, b, c, true, true)

    exit(r0 && r1 && r2 ? 0 : 1)
end

main()
