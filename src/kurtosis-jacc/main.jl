# kurtosis: count, mean and central moments M2..M4 of a series of store
# elements, combined pairwise (Chan et al.). Ported from kurtosis-cuda, where
# thrust::transform_reduce does the reduction. Here a JACC kernel reduces
# strided chunks serially per work item (as cub's DeviceReduceKernel does per
# thread, same 700 x 256 grid), then Base.mapreduce combines the partials.
# Base.mapreduce over all elements (AcceleratedKernels' ordered kernel) was
# 2.6x slower than cub and less accurate (M4 0.3% off the Float64 value).
# The reduction tree differs from cub's, so the printed moments differ in the
# last digits.
# Usage: main.jl <elemCount> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct StoreElement  # same 24-byte layout as the C struct
    tag::Int32
    metric::Int32
    time::UInt64
    value::Float32
end

struct KurtosisResult
    count::Int32
    mean::Float32
    m2::Float32
    m3::Float32
    m4::Float32
end
KurtosisResult() = KurtosisResult(Int32(0), 0.0f0, 0.0f0, 0.0f0, 0.0f0)

@inline kurtosis_unary_op(x::StoreElement) = KurtosisResult(Int32(1), x.value, 0.0f0, 0.0f0, 0.0f0)

# Mixed int/float expressions follow C: int products stay (wrapping) Int32,
# then promote to float at the first float operand, left to right.
@inline function kurtosis_binary_op(x::KurtosisResult, y::KurtosisResult)
    # mapreduce also combines its neutral element with itself and with data,
    # which in the original formula gives 0/0 for two empty partials: an empty
    # side is the identity (thrust combines init only once).
    x.count == Int32(0) && return y
    y.count == Int32(0) && return x
    xc, yc = x.count, y.count
    count = Float32(xc + yc)
    count2 = count * count
    count3 = count2 * count

    delta = y.mean - x.mean
    delta2 = delta * delta
    delta3 = delta2 * delta
    delta4 = delta3 * delta

    mean = x.mean + delta * yc / count

    m2 = x.m2 + y.m2
    m2 += delta2 * xc * yc / count

    m3 = x.m3 + y.m3
    m3 += delta3 * xc * yc * (xc - yc) / count2
    m3 += 3.0f0 * delta * (xc * y.m2 - yc * x.m2) / count

    m4 = x.m4 + y.m4
    m4 += delta4 * xc * yc * (xc * xc - xc * yc + yc * yc) / count3
    m4 += 6.0f0 * delta2 * (xc * xc * y.m2 + yc * yc * x.m2) / count2
    m4 += 4.0f0 * delta * (xc * y.m3 - yc * x.m3) / count

    return KurtosisResult(unsafe_trunc(Int32, count), mean, m2, m3, m4)
end

const NPARTIALS = 700 * 256  # cub's grid on this GPU (nsys)

@inline function partial_kernel(i, partials, elem, n::Int32, P::Int32)
    acc = KurtosisResult()
    k = i % Int32
    while k <= n
        @inbounds acc = kurtosis_binary_op(acc, kurtosis_unary_op(elem[k]))
        k += P
    end
    @inbounds partials[i] = acc
    return nothing
end

function kurtosis_reduce(d_elem, partials)
    P = Int32(length(partials))
    JACC.parallel_for(range = length(partials), f = partial_kernel,
                      args = (partials, d_elem, Int32(length(d_elem)), P), sync = false, shmem_size = 0)
    return mapreduce(identity, kurtosis_binary_op, partials; init = KurtosisResult())
end

function kurtosis(d_elem, repeat)
    partials = JACC.array(KurtosisResult, NPARTIALS)
    for _ in 1:(repeat - 1)
        kurtosis_reduce(d_elem, partials)
    end
    return kurtosis_reduce(d_elem, partials)
end

function main(args)
    if length(args) != 2
        print("Usage ./main <elemCount> <repeat>\n")
        exit(1)
    end
    elemCount = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    gen = MT19937(19937)
    elem = Vector{StoreElement}(undef, elemCount)
    for i in 0:(elemCount - 1)
        elem[i + 1] = StoreElement(Int32(i), Int32(0), UInt64(i), uniform_float(gen, 1.0f0, 2.0f0))
    end

    d_elem = JACC.array(elem)

    kurtosis(d_elem, 1)  # JIT warm-up (the CUDA timing includes its first, cold call)
    JACC.synchronize()
    t0 = time_ns()
    result = kurtosis(d_elem, repeat)
    t = time_ns() - t0
    @printf("Total device compute time: %g (s)\n", t * 1e-9)

    print("Results:\n")
    @printf("%d %d %g %g %g\n", sizeof(KurtosisResult), result.count, result.m2, result.m3, result.m4)
end

main(ARGS)
