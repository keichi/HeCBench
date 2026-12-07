# ert: Empirical Roofline Toolkit GPU kernel (half2, float, double) over
# growing working sets. Ported from ert-cuda.
# Usage: julia --project=../jacc-common main.jl <gpu_blocks> <gpu_threads>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ERT_ALIGN = 256
const ERT_MEMORY_MAX = 33554432
const ERT_WORKING_SET_MIN = 128
const ERT_TRIALS_MIN = 1
const ERT_WSS_MULT = 1.3

const H2 = NTuple{2, VecElement{Float16}}  # half2

lanes(::Type{H2}) = 2
lanes(::Type{T}) where {T} = 1
initval(::Type{H2}, v::Float32) = (VecElement(Float16(v)), VecElement(Float16(v)))
initval(::Type{T}, v::Float32) where {T} = T(v)

# 1 add + 1023 FMAs (KERNEL1, KERNEL2, REP2..REP512 of KERNEL2)
@inline function flops(a::T) where {T <: Union{Float32, Float64}}
    alpha = T(2.0)
    beta = a + alpha
    for _ in 1:1023
        beta = muladd(beta, a, alpha)  # nvcc contracts a * b + c
    end
    return -beta
end

# 1 __hadd2 + 511 __hfma2 per lane (KERNEL2HALF, KERNEL4HALF, REP2..REP256)
@inline function flops(a::H2)
    alpha = Float16(2.0f0)
    a1, a2 = a[1].value, a[2].value
    b1, b2 = a1 + alpha, a2 + alpha
    for _ in 1:511
        b1 = fma(b1, a1, alpha)
        b2 = fma(b2, a2, alpha)
    end
    return (VecElement(-b1), VecElement(-b2))
end

# One work item per CUDA thread of the <<<gpu_blocks, gpu_threads>>> grid,
# striding over the working set as the original does.
@inline function block_stride_kernel(t, ntrials::UInt32, nsize::UInt32, total_thr::UInt32, A)
    elem_per_thr = (nsize + (total_thr - UInt32(1))) ÷ total_thr
    start_idx = (t - 1) % UInt32
    end_idx = start_idx + elem_per_thr * total_thr
    start_idx = min(start_idx, nsize)
    end_idx = min(end_idx, nsize)
    for _ in UInt32(1):ntrials
        i = start_idx
        while i < end_idx
            @inbounds A[i + 1] = flops(A[i + 1])
            i += total_thr
        end
    end
    return nothing
end

function run(::Type{T}, psize::UInt64, buf, gpu_blocks, gpu_threads) where {T}
    nsize = psize & ~UInt64(ERT_ALIGN - 1)
    nsize = nsize ÷ UInt64(sizeof(T))

    d_buf = reinterpret(T, JACC.zeros(UInt8, Int(nsize) * sizeof(T)))  # cudaMalloc + cudaMemset
    total_thr = UInt32(gpu_blocks * gpu_threads)

    n = UInt64(ERT_WORKING_SET_MIN)
    while n <= nsize
        ntrials = nsize ÷ n
        ntrials = max(ntrials, UInt64(ERT_TRIALS_MIN))

        fill!(buf, initval(T, -1.0f0))
        copyto!(d_buf, 1, buf, 1, Int(n))

        t = UInt64(1)
        while t <= ntrials
            JACC.parallel_for(range = Int(total_thr), f = block_stride_kernel,
                              args = (t % UInt32, n % UInt32, total_thr, d_buf),
                              sync = false, threads = gpu_threads, shmem_size = 0)
            t *= 2
        end

        copyto!(buf, 1, d_buf, 1, Int(n))

        nNew = unsafe_trunc(UInt64, ERT_WSS_MULT * n)
        if nNew == n
            nNew = n + 1
        end
        n = nNew
    end
    finalize(d_buf)
    return nothing
end

checksum(buf::Vector{H2}) = sum(Float64(Float32(v[1].value) + Float32(v[2].value)) for v in buf)
checksum(buf) = sum(Float64(v) for v in buf)

function main(args)
    if length(args) != 2
        println(stderr, "Usage: main.jl gpu_blocks gpu_threads")
        exit(255)
    end
    gpu_blocks = parse(Int, args[1])
    gpu_threads = parse(Int, args[2])
    println()
    @printf("GPU_BLOCKS     %d\n", gpu_blocks)
    @printf("GPU_THREADS    %d\n", gpu_threads)

    psize = UInt64(ERT_MEMORY_MAX)
    for (T, name) in ((H2, "half2"), (Float32, "float"), (Float64, "double"))
        # JIT warm-up on a small working set, outside the timed region
        run(T, UInt64(4096), Vector{T}(undef, 4096 ÷ sizeof(T)), gpu_blocks, gpu_threads)

        buf = fill(initval(T, 0.0f0), Int(psize ÷ sizeof(T)))  # calloc
        start = time_ns()
        run(T, psize, buf, gpu_blocks, gpu_threads)
        JACC.synchronize()
        elapsed = time_ns() - start
        @printf("runtime (%s): %f (s)\n", name, elapsed * 1e-9)
        @printf("checksum: %f\n", checksum(buf))
    end
    return 0
end

main(ARGS)
