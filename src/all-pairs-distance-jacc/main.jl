# all-pairs-distance: Hamming distance between all pairs of instances.
# Ported from all-pairs-distance-omp, with the three kernels and output text of
# all-pairs-distance-cuda. Usage: julia --project=../jacc-common main.jl <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const INSTANCES = Int32(224)   # of instances
const ATTRIBUTES = Int32(4096) # of attributes
const THREADS = Int32(128)     # of threads per block
const W = ATTRIBUTES ÷ Int32(4)  # char4 words per instance

# number of differing bytes of two char4 words (j.x ^ k.x, ...)
@inline function count4(a::UInt32, b::UInt32)
    x = a ⊻ b
    return ((x & 0x000000ff) != 0 ? Int32(1) : Int32(0)) + ((x & 0x0000ff00) != 0 ? Int32(1) : Int32(0)) +
           ((x & 0x00ff0000) != 0 ? Int32(1) : Int32(0)) + ((x & 0xff000000) != 0 ? Int32(1) : Int32(0))
end

# The CUDA kernels give each pair (gx, gy) a block of THREADS threads that
# reduce through atomics (k1, aggregated per warp by nvcc), shared memory (k2)
# or cub (k3). JACC has no block cooperation, and same-address atomics within a
# warp serialise (5x slower), so here every pair is split into SEG segments,
# consecutive work items take different pairs (gy fastest; the 0.9 MB of data
# stays in L2), and each adds its partial count atomically. Loads are 16 bytes
# (4 char4). k1 and k2/k3 differ only in the output layout ([gx][gy] vs [gy][gx]).
const V = W ÷ Int32(4)   # 16-byte vectors per instance
const SEG = Int32(8)     # segments per pair (4: 2x slower; 16: same)

@inline function count16(a, b)
    return count4(a[1].value, b[1].value) + count4(a[2].value, b[2].value) +
           count4(a[3].value, b[3].value) + count4(a[4].value, b[4].value)
end

@inline function pair_kernel(w, data16, distance, k1::Bool)
    seg, p = divrem((w - 1) % Int32, INSTANCES * INSTANCES)
    gx, gy = divrem(p, INSTANCES)
    c = Int32(0)
    for i in (seg * (V ÷ SEG)):((seg + Int32(1)) * (V ÷ SEG) - Int32(1))
        @inbounds c += count16(data16[i + V * gx + Int32(1)], data16[i + V * gy + Int32(1)])
    end
    o = k1 ? INSTANCES * gx + gy : INSTANCES * gy + gx
    JACC.@atomic :monotonic distance[o + Int32(1)] += c
    return nothing
end

@inline zero_kernel(i, a) = (@inbounds a[i] = Int32(0); nothing)

function run!(k1, data16, distance)
    JACC.parallel_for(range = Int(INSTANCES)^2, f = zero_kernel, args = (distance,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(INSTANCES)^2 * Int(SEG), f = pair_kernel, args = (data16, distance, k1),
                      sync = false, threads = 256, shmem_size = 0)
end

function cpu!(data, distance)
    Threads.@threads for j in 0:INSTANCES-1  # independent columns of distance
        for i in 0:INSTANCES-1, k in 0:ATTRIBUTES-1
            distance[i + INSTANCES * j + 1] += data[i * ATTRIBUTES + k + 1] != data[j * ATTRIBUTES + k + 1]
        end
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <iterations>")
        exit(1)
    end
    iterations = parse(Int, args[1])

    g = CRand(2)
    data = Vector{Int32}(undef, INSTANCES * ATTRIBUTES)
    data_char = Vector{Int8}(undef, INSTANCES * ATTRIBUTES)
    for i in 0:ATTRIBUTES-1, j in 0:INSTANCES-1  # serial: the CUDA build has no -fopenmp
        v = crand(g) % Int32(3)
        data[i + ATTRIBUTES * j + 1] = v
        data_char[i + ATTRIBUTES * j + 1] = v % Int8
    end

    cpu_distance = zeros(Int32, INSTANCES * INSTANCES)
    t = @elapsed cpu!(data, cpu_distance)
    @printf("CPU time: %f (us)\n", round(t * 1e6))

    d_data16 = JACC.array(collect(reinterpret(NTuple{4, VecElement{UInt32}}, data_char)))
    d_distance = JACC.zeros(Int32, INSTANCES * INSTANCES)

    status = 0
    for k in (true, false, false)  # k1, k2, k3
        run!(k, d_data16, d_distance)  # warmup
        t = elapsed_ns() do
            for _ in 1:iterations
                run!(k, d_data16, d_distance)
            end
        end
        # the original measures whole microseconds
        @printf("Average kernel execution time: %f (us)\n", Float64(t ÷ 1000) / iterations)
        status = Array(d_distance) == cpu_distance ? 0 : 1
        println(status != 0 ? "FAIL" : "PASS")
    end
    exit(status)
end

main(ARGS)
