# rng-wallace: Wallace Gaussian random number generator (Howes and Thomas).
# Ported from rng-wallace-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WALLACE_POOL_SIZE = 2048
const WALLACE_NUM_THREADS = 256  # POOL_SIZE / (4 * RUNS_PER_THREAD)
const WALLACE_NUM_BLOCKS = 16384
const WALLACE_NUM_OUTPUTS_PER_RUN = 1
const WALLACE_NUM_POOL_PASSES = 1
const WALLACE_TOTAL_NUM_THREADS = WALLACE_NUM_BLOCKS * WALLACE_NUM_THREADS
const WALLACE_TOTAL_POOL_SIZE = WALLACE_POOL_SIZE * WALLACE_NUM_BLOCKS
const WALLACE_OUTPUT_SIZE = WALLACE_NUM_OUTPUTS_PER_RUN * 2 * 4 * WALLACE_NUM_THREADS * WALLACE_NUM_BLOCKS
const WALLACE_CHI2_COUNT = WALLACE_NUM_OUTPUTS_PER_RUN * WALLACE_NUM_BLOCKS

# ---------------------------------------------------------------- host RNG
mutable struct Kiss
    z::UInt32
    w::UInt32
    jsr::UInt32
    jcong::UInt32
    cached::Bool
    cn::Float64
end
Kiss() = Kiss(362436069, 521288629, 123456789, 380116160, false, 0.0)

function kiss!(k::Kiss)
    k.z = 0x00009069 * (k.z & 0xffff) + (k.z >> 16)  # 36969
    k.w = 0x00004650 * (k.w & 0xffff) + (k.w >> 16)  # 18000
    mwc = (k.z << 16) + k.w
    k.jsr ⊻= (k.jsr << 17)
    k.jsr ⊻= (k.jsr >> 13)
    k.jsr ⊻= (k.jsr << 5)
    k.jcong = UInt32(69069) * k.jcong + UInt32(1234567)
    return (mwc ⊻ k.jcong) + k.jsr
end

function rand_double!(k::Kiss)
    x = UInt64(kiss!(k))
    x = (x << 32) | kiss!(k)
    return x * 5.4210108624275221703311375920553e-20
end

c_log(x::Float64) = ccall((:log, "libm.so.6"), Float64, (Float64,), x)
c_sin(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)
c_cos(x::Float64) = ccall((:cos, "libm.so.6"), Float64, (Float64,), x)

function randn!(k::Kiss)
    if k.cached
        k.cached = false
        return k.cn
    end
    a = sqrt(-2 * c_log(rand_double!(k)))
    b = 6.283185307179586476925286766559 * rand_double!(k)
    k.cn = c_sin(b) * a
    k.cached = true
    return c_cos(b) * a
end

function make_chi2_scale(k::Kiss, N)
    chic1 = sqrt(sqrt(1.0 - 1.0 / N))
    chic2 = sqrt(1.0 - chic1 * chic1)
    return chic1 + chic2 * randn!(k)
end

# ---------------------------------------------------------------- kernel
@inline function hadamard4x4a(p, q, r, s)
    t = (p + q + r + s) / 2.0f0
    return p - t, q - t, t - r, t - s
end

@inline function hadamard4x4b(p, q, r, s)
    t = (p + q + r + s) / 2.0f0
    return t - p, t - q, r - t, s - t
end

@inline lcg(seed) = (seed * UInt32(241) + UInt32(59)) & UInt32(255)

# One work item per CUDA thread. The CUDA block reads 8 values from random
# slots of its shared pool, synchronises, and writes the transformed values to
# its own 8 slots. With one output per run and one pool pass (the constants
# above) that is one read phase and one write phase per launch, so the pool is
# double-buffered in global memory: read poolIn, write poolOut, swap.
@inline function rng_wallace_kernel(i, m_seed::UInt32, poolIn, poolOut, out, chi2Corrections)
    i0 = (i - 1) % Int32
    blk, tid = divrem(i0, Int32(WALLACE_NUM_THREADS))
    nt = Int32(WALLACE_NUM_THREADS)
    offset = Int32(WALLACE_POOL_SIZE) * blk
    m_seed = UInt32(1664525) * m_seed + UInt32(1013904223)
    intermediate_address = Int32(8) * nt * blk + tid  # loop = 0
    @inbounds chi2CorrAndScale = chi2Corrections[blk + Int32(1)]
    for k in Int32(0):Int32(7)
        @inbounds out[intermediate_address + k * nt + Int32(1)] =
            poolIn[offset + k * nt + tid + Int32(1)] * chi2CorrAndScale
    end
    p = offset + Int32(1)
    seed = (m_seed + tid % UInt32) & UInt32(255)
    seed = lcg(seed); @inbounds rin0_0 = poolIn[p + Int32(seed << 3)]
    seed = lcg(seed); @inbounds rin1_0 = poolIn[p + Int32(seed << 3) + Int32(1)]
    seed = lcg(seed); @inbounds rin2_0 = poolIn[p + Int32(seed << 3) + Int32(2)]
    seed = lcg(seed); @inbounds rin3_0 = poolIn[p + Int32(seed << 3) + Int32(3)]
    seed = lcg(seed); @inbounds rin0_1 = poolIn[p + Int32(seed << 3) + Int32(4)]
    seed = lcg(seed); @inbounds rin1_1 = poolIn[p + Int32(seed << 3) + Int32(5)]
    seed = lcg(seed); @inbounds rin2_1 = poolIn[p + Int32(seed << 3) + Int32(6)]
    seed = lcg(seed); @inbounds rin3_1 = poolIn[p + Int32(seed << 3) + Int32(7)]
    a = hadamard4x4a(rin0_0, rin1_0, rin2_0, rin3_0)
    b = hadamard4x4b(rin0_1, rin1_1, rin2_1, rin3_1)
    q = p + tid
    @inbounds begin
        poolOut[q] = a[1]
        poolOut[q + nt] = a[2]
        poolOut[q + Int32(2) * nt] = a[3]
        poolOut[q + Int32(3) * nt] = a[4]
        poolOut[q + Int32(4) * nt] = b[1]
        poolOut[q + Int32(5) * nt] = b[2]
        poolOut[q + Int32(6) * nt] = b[3]
        poolOut[q + Int32(7) * nt] = b[4]
    end
    return nothing
end

# ---------------------------------------------------------------- reference
@inline function href_a(p, q, r, s)
    t = (p + q + r + s) * 0.5f0
    return p - t, q - t, t - r, t - s
end

@inline function href_b(p, q, r, s)
    t = (p + q + r + s) * 0.5f0
    return t - p, t - q, r - t, s - t
end

function reference_block!(blk, m_seed, globalPool, out, chi2Corrections, pool, rin)
    NT = WALLACE_NUM_THREADS
    t_seed = m_seed
    offset = WALLACE_POOL_SIZE * blk
    for k in 1:WALLACE_POOL_SIZE
        pool[k] = globalPool[offset + k]
    end
    for loop in 0:(WALLACE_NUM_OUTPUTS_PER_RUN - 1)
        t_seed = UInt32(1664525) * t_seed + UInt32(1013904223)
        pool[WALLACE_POOL_SIZE + 1] = chi2Corrections[blk * WALLACE_NUM_OUTPUTS_PER_RUN + loop + 1]
        chi2CorrAndScale = pool[WALLACE_POOL_SIZE + 1]
        for tid in 0:(NT - 1)
            intermediate_address = loop * 8 * WALLACE_TOTAL_NUM_THREADS + 8 * NT * blk + tid
            for k in 0:7
                out[intermediate_address + k * NT + 1] = pool[k * NT + tid + 1] * chi2CorrAndScale
            end
        end
        for pass in 1:WALLACE_NUM_POOL_PASSES
            for tid in 0:(NT - 1)
                seed = (t_seed + UInt32(tid)) & UInt32(255)
                for k in 0:7
                    seed = lcg(seed)
                    rin[k + 1, tid + 1] = pool[Int(seed << 3) + k + 1]
                end
                rin[1, tid + 1], rin[2, tid + 1], rin[3, tid + 1], rin[4, tid + 1] =
                    href_a(rin[1, tid + 1], rin[2, tid + 1], rin[3, tid + 1], rin[4, tid + 1])
            end
            for tid in 0:(NT - 1)
                for k in 0:3
                    pool[k * NT + tid + 1] = rin[k + 1, tid + 1]
                end
                rin[5, tid + 1], rin[6, tid + 1], rin[7, tid + 1], rin[8, tid + 1] =
                    href_b(rin[5, tid + 1], rin[6, tid + 1], rin[7, tid + 1], rin[8, tid + 1])
                for k in 4:7
                    pool[k * NT + tid + 1] = rin[k + 1, tid + 1]
                end
            end
        end
    end
    for k in 1:WALLACE_POOL_SIZE
        globalPool[offset + k] = pool[k]
    end
end

function reference(m_seed, globalPool, out, chi2Corrections, numBlocks)
    Threads.@threads for blk in 0:(numBlocks - 1)  # blocks are independent
        pool = Vector{Float32}(undef, WALLACE_POOL_SIZE + 1)
        rin = Matrix{Float32}(undef, 8, WALLACE_NUM_THREADS)
        reference_block!(blk, m_seed, globalPool, out, chi2Corrections, pool, rin)
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    k = Kiss()
    hostPool = Vector{Float32}(undef, WALLACE_TOTAL_POOL_SIZE)
    for i in 1:WALLACE_TOTAL_POOL_SIZE
        hostPool[i] = Float32(randn!(k))
    end
    Pool_ref = copy(hostPool)

    rngChi2Corrections = Vector{Float32}(undef, WALLACE_CHI2_COUNT)
    for i in 1:WALLACE_CHI2_COUNT
        rngChi2Corrections[i] = Float32(make_chi2_scale(k, UInt32(WALLACE_TOTAL_POOL_SIZE)))
    end
    randomNumbers_ref = Vector{Float32}(undef, WALLACE_OUTPUT_SIZE)

    devPool = JACC.array(hostPool)
    devPool2 = JACC.array(Float32, WALLACE_TOTAL_POOL_SIZE)
    devicerngChi2Corrections = JACC.array(rngChi2Corrections)
    device_randomNumbers = JACC.array(Float32, WALLACE_OUTPUT_SIZE)
    seed = UInt32(1)
    flip = Ref(false)  # pool currently in devPool2

    launch() = begin
        src, dst = flip[] ? (devPool2, devPool) : (devPool, devPool2)
        JACC.parallel_for(range = WALLACE_TOTAL_NUM_THREADS, f = rng_wallace_kernel,
            args = (seed, src, dst, device_randomNumbers, devicerngChi2Corrections),
            sync = false, shmem_size = 0)
        flip[] = !flip[]
    end

    # warmup and quick validation
    for _ in 1:30
        launch()
    end
    for _ in 1:30
        reference(seed, Pool_ref, randomNumbers_ref, rngChi2Corrections, WALLACE_NUM_BLOCKS)
    end

    randomNumbers = Array(device_randomNumbers)
    hostPool = Array(flip[] ? devPool2 : devPool)

    ok = true
    for n in 1:WALLACE_OUTPUT_SIZE
        if abs(randomNumbers_ref[n] - randomNumbers[n]) > 1.0f-3
            @printf("randNumbers mismatch at index %d: %f %f\n", n - 1, randomNumbers_ref[n], randomNumbers[n])
            ok = false
            break
        end
    end
    for n in 1:WALLACE_TOTAL_POOL_SIZE
        if abs(Pool_ref[n] - hostPool[n]) > 1.0f-3
            @printf("Pool mismatch at index %d: %f %f\n", n - 1, Pool_ref[n], hostPool[n])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1e-3) / repeat)
end

main(ARGS)
