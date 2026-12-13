# rfs: reproducible floating-point summation (Demmel and Nguyen, Algorithm 5):
# truncated elements sum to the same bits in any order.
# Ported from rfs-omp (same as rfs-cuda). Usage: julia --project=../jacc-common main.jl NARRAYS NELEMS
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GRIDS = 256
const BLOCKS = 256

@inline function createRoundingFactor(max::Float32, n::Int32)
    delta = (max * Float32(n)) / (1.0f0 - 2.0f0 * Float32(n) * eps(Float32))
    # frexpf: delta = x * 2^exp with |x| in [0.5, 1), so exp = ceil(log2(delta))
    _, e = frexp(delta)
    return ldexp(1.0f0, e)
end

@inline truncateWithRoundingFactor(roundingFactor::Float32, x::Float32) =
    (roundingFactor + x) - roundingFactor

# The original's grid-stride loop does one atomicAdd per element, all to one
# address: that contention is what sumArray measures, so it is kept (one work
# item per CUDA thread, one atomic per element).
@inline function sumArray_kernel(t, factor::Float32, length::Int32, x, off::Int64, r, n::Int32)
    stride = Int32(GRIDS * BLOCKS)
    i = (t - 1) % Int32
    @inbounds while i < length
        q = truncateWithRoundingFactor(factor, x[off + i + 1])
        JACC.@atomic :monotonic r[n] += q
        i += stride
    end
    return nothing
end

@inline function sumArrays_kernel(i, length::Int32, x, r, maxVal)
    @inbounds begin
        base = Int64(i - 1) * length
        factor = createRoundingFactor(maxVal[i], length)
        s = 0.0f0
        for n in length-Int32(1):Int32(-1):Int32(0)  # sum in reverse order
            s += truncateWithRoundingFactor(factor, x[base + n + 1])
        end
        r[i] = s
    end
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of arrays> <length of each array>")
        exit(1)
    end
    nArrays = parse(Int32, args[1])
    nElems = parse(Int32, args[2])

    arrays = Vector{Float32}(undef, Int64(nArrays) * nElems)
    maxVal = Vector{Float32}(undef, nArrays)
    factor = Vector{Float32}(undef, nArrays)
    result_ref = Vector{Float32}(undef, nArrays)

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for n in 0:nArrays-1
        mx = 0.0f0
        o = Int64(n) * nElems
        for i in 1:nElems
            v = Float32(crand(g)) / rmax
            if crand(g) % 2 != 0
                v = -1.0f0 * v
            end
            arrays[o + i] = v
            mx = max(abs(v), mx)  # fmaxf; no NaNs here
        end
        factor[n+1] = createRoundingFactor(mx, nElems)
        maxVal[n+1] = mx
    end

    for n in 0:nArrays-1
        o = Int64(n) * nElems
        s = 0.0f0
        for i in 1:nElems
            s += truncateWithRoundingFactor(factor[n+1], arrays[o + i])
        end
        result_ref[n+1] = s
    end

    d_arrays = JACC.array(arrays)
    d_maxVal = JACC.array(maxVal)
    d_result = JACC.zeros(Float32, nArrays)
    result = Vector{Float32}(undef, nArrays)

    # JIT warm-up on a scratch result
    d_scratch = JACC.zeros(Float32, 1)
    JACC.parallel_for(range = GRIDS * BLOCKS, f = sumArray_kernel,
                      args = (factor[1], nElems, d_arrays, Int64(0), d_scratch, Int32(1)),
                      threads = BLOCKS, sync = true, shmem_size = 0)
    JACC.parallel_for(range = 1, f = sumArrays_kernel, args = (Int32(1), d_arrays, d_scratch, d_maxVal),
                      threads = BLOCKS, sync = true, shmem_size = 0)

    t = elapsed_ns() do
        for n in 0:nArrays-1
            JACC.parallel_for(range = GRIDS * BLOCKS, f = sumArray_kernel,
                              args = (factor[n+1], nElems, d_arrays, Int64(n) * nElems, d_result, Int32(n + 1)),
                              threads = BLOCKS, sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time (sumArray): %f (s)\n", (t * 1.0f-9) / nArrays)

    copyto!(result, d_result)
    ok = reinterpret(UInt32, result_ref) == reinterpret(UInt32, result)  # memcmp
    println(ok ? "PASS" : "FAIL")

    t = elapsed_ns() do
        JACC.parallel_for(range = Int(nArrays), f = sumArrays_kernel, args = (nElems, d_arrays, d_result, d_maxVal),
                          threads = BLOCKS, sync = false, shmem_size = 0)
    end
    @printf("Kernel execution time (sumArrays): %f (s)\n", t * 1.0f-9)

    copyto!(result, d_result)
    ok = reinterpret(UInt32, result_ref) == reinterpret(UInt32, result)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
