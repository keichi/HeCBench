# kiss: KISS (64-bit) uniform random number generation, 2^28 values.
# Ported from kiss-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N = UInt64(1) << 28
const SEED = UInt32(42)
const BLOCKS = 4096
const THREADS = 256

@inline function murmur32(x::UInt32)
    x ⊻= x >> 16
    x *= 0x85ebca6b
    x ⊻= x >> 13
    x *= 0xc2b2ae35
    x ⊻= x >> 16
    return x
end

@inline function murmur64(x::UInt64)
    x ⊻= x >> 33
    x *= 0xff51afd7ed558ccd
    x ⊻= x >> 33
    x *= 0xc4ceb9fe1a85ec53
    x ⊻= x >> 33
    return x
end

# The RNG state is carried along each thread's grid-stride loop, so one work
# item per CUDA thread (4096 x 256), each writing out[tid + k * stride].
@inline function kiss_kernel(i, out, n::UInt64, seed::UInt32)
    tid = (i - 1) % UInt32
    local_seed = murmur32(seed + tid)

    # Kiss<uint64_t>(local_seed)
    w = local_seed == 0 ? UInt64(4294967295) : UInt64(local_seed)
    x = y = z = UInt64(0)
    for _ in 1:8
        x = murmur64(w)
        y = murmur64(x)
        z = murmur64(y)
        w = murmur64(z)
    end
    @assert y != 0 && z != 0 && w != 0

    stride = UInt64(BLOCKS * THREADS)
    k = UInt64(tid)
    while k < n
        # next<uint64_t>()
        x = UInt64(6906969069) * x + UInt64(1234567)
        y ⊻= y << 13
        y ⊻= y >> 17
        y ⊻= y << 43
        t = (z << 58) + w
        w = z >> 6
        z += t
        w += UInt64(z < t)
        @inbounds out[k + 1] = x + y + z
        k += stride
    end
    return nothing
end

uniform_distribution(out, n, seed) =
    JACC.parallel_for(range = BLOCKS * THREADS, f = kiss_kernel, args = (out, n, seed),
                      threads = THREADS, sync = false, shmem_size = 0)

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    data_d = JACC.zeros(UInt64, Int(N))

    # JIT warm-up (the original's timed loop starts with a cold launch)
    uniform_distribution(data_d, N, SEED)
    JACC.synchronize()

    t = elapsed_ns() do
        for _ in 1:repeat
            uniform_distribution(data_d, N, SEED)
        end
    end
    @printf("Average execution time of kernel: %f (us)\n", (Float32(t) * 1.0f-3) / repeat)

    # shortcut: copies only the 10 printed values, not the whole 2 GB array; copy all if more is printed
    data_h = Vector{UInt64}(undef, 10)
    copyto!(data_h, 1, data_d, 1, 10)

    @printf("\nThe first 10 random numbers:\n")
    for v in data_h
        @printf("%lu\n", v)
    end
end

main(ARGS)
