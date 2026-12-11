# mt: Mersenne Twister (one twister per work item, MT_NN = 19) and Box-Muller transform.
# Ported from mt-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MT_RNG_COUNT = 4096
const MT_MM = 9
const MT_NN = 19
const MT_WMASK = 0xFFFFFFFF
const MT_UMASK = 0xFFFFFFFE
const MT_LMASK = 0x1
const MT_SHIFT0 = 12
const MT_SHIFTB = 7
const MT_SHIFTC = 15
const MT_SHIFT1 = 18
const PI = 3.14159265358979f0

@inline function temper(x::UInt32, mask_b, mask_c)
    x ⊻= (x >> MT_SHIFT0)
    x ⊻= (x << MT_SHIFTB) & mask_b
    x ⊻= (x << MT_SHIFTC) & mask_c
    x ⊻= (x >> MT_SHIFT1)
    return x
end

@inline to_float(x::UInt32) = (Float32(x) + 1.0f0) / 4294967296.0f0

# The original keeps the state in a per-thread array mt[MT_NN] indexed at run time (local
# memory). Here the loop is unrolled by MT_NN, so every index is a constant and the state
# stays in 19 scalars m_0..m_18; each unrolled step is guarded by iOut < nPerRng.
m(k) = Symbol(:m_, mod(k, MT_NN))
const MT_STEPS = [quote
    if iOut < nPerRng
        x = ($(m(k)) & MT_UMASK) | ($(m(k + 1)) & MT_LMASK)
        x = $(m(k + MT_MM)) ⊻ (x >> 1) ⊻ ((x & 0x1) != 0 ? matrix_a : 0x0)
        $(m(k)) = x
        @inbounds Rand[gid + iOut * MT_RNG_COUNT] = to_float(temper(x, mask_b, mask_c))
    end
    iOut += Int32(1)
end for k in 0:MT_NN-1]
const MT_INIT = [:($(m(k)) = (UInt32(1812433253) * ($(m(k - 1)) ⊻ ($(m(k - 1)) >> 30)) + UInt32($k)) & MT_WMASK)
                 for k in 1:MT_NN-1]

@eval @inline function mt_kernel(gid, MT, Rand, nPerRng)
    @inbounds p = MT[gid]
    matrix_a, mask_b, mask_c = p[1], p[2], p[3]
    m_0 = p[4]
    $(MT_INIT...)
    iOut = Int32(0)
    while iOut < nPerRng
        $(MT_STEPS...)
    end
    return nothing
end

@inline function boxmuller_trans(u1::Float32, u2::Float32)
    r = sqrt(-2.0f0 * log(u1))
    phi = 2 * PI * u2
    return r * cos(phi), r * sin(phi)
end

@inline function boxmuller(gid, Rand, nPerRng)
    for iOut in Int32(0):Int32(2):nPerRng-Int32(1)
        i1 = gid + iOut * MT_RNG_COUNT
        i2 = gid + (iOut + Int32(1)) * MT_RNG_COUNT
        @inbounds Rand[i1], Rand[i2] = boxmuller_trans(Rand[i1], Rand[i2])
    end
    return nothing
end

# --- CPU reference (MT_gold.cu, genmtrand.cu), parameters from MersenneTwister.raw ---
mutable struct MTRef
    aaa::UInt32; mm::Int32; nn::Int32; rr::Int32; ww::Int32
    wmask::UInt32; umask::UInt32; lmask::UInt32
    shift0::Int32; shift1::Int32; shiftB::Int32; shiftC::Int32
    maskB::UInt32; maskC::UInt32; i::Int32
    state::Vector{UInt32}
end

function initMTRef(fname)
    isfile(fname) || (@printf("Failed to open file %s\n", fname); exit(-1))
    w = reinterpret(UInt32, read(fname))  # 16 ints per mt_struct (the last is padding)
    I(x) = x % Int32
    return [MTRef(w[o+1], I(w[o+2]), I(w[o+3]), I(w[o+4]), I(w[o+5]), w[o+6], w[o+7], w[o+8],
                  I(w[o+9]), I(w[o+10]), I(w[o+11]), I(w[o+12]), w[o+13], w[o+14], I(w[o+15]), UInt32[])
            for o in 16 .* (0:MT_RNG_COUNT-1)]
end

function sgenrand_mt(seed::UInt32, mts::MTRef)
    st = mts.state
    st[1] = seed & mts.wmask
    for i in 1:mts.nn-1
        st[i+1] = (UInt32(1812433253) * (st[i] ⊻ (st[i] >> 30)) + UInt32(i)) & mts.wmask
    end
    mts.i = mts.nn
end

function genrand_mt(mts::MTRef)
    st = mts.state
    if mts.i >= mts.nn
        n, m_ = mts.nn, mts.mm
        aa, uuu, lll = mts.aaa, mts.umask, mts.lmask
        k = 0
        while k < n - m_
            x = (st[k+1] & uuu) | (st[k+2] & lll)
            st[k+1] = st[k+m_+1] ⊻ (x >> 1) ⊻ ((x & 0x1) != 0 ? aa : 0x0)
            k += 1
        end
        while k < n - 1
            x = (st[k+1] & uuu) | (st[k+2] & lll)
            st[k+1] = st[k+m_-n+1] ⊻ (x >> 1) ⊻ ((x & 0x1) != 0 ? aa : 0x0)
            k += 1
        end
        x = (st[n] & uuu) | (st[1] & lll)
        st[n] = st[m_] ⊻ (x >> 1) ⊻ ((x & 0x1) != 0 ? aa : 0x0)
        mts.i = 0
    end
    x = st[mts.i+1]
    mts.i += 1
    x ⊻= x >> (mts.shift0 & 31)
    x ⊻= (x << (mts.shiftB & 31)) & mts.maskB
    x ⊻= (x << (mts.shiftC & 31)) & mts.maskC
    x ⊻= x >> (mts.shift1 & 31)
    return x
end

function RandomRef!(h_Rand, MT, nPerRng, seed)
    state = zeros(UInt32, MT_NN)  # one static state buffer shared by all twisters
    for iRng in 0:MT_RNG_COUNT-1
        mts = MT[iRng+1]
        mts.state = state
        sgenrand_mt(seed, mts)
        for iOut in 0:nPerRng-1
            h_Rand[iRng*nPerRng+iOut+1] = to_float(genrand_mt(mts))
        end
    end
end

function BoxMullerRef!(h_Random, nPerRng)
    for i in 1:2:MT_RNG_COUNT*nPerRng
        h_Random[i], h_Random[i+1] = boxmuller_trans(h_Random[i], h_Random[i+1])
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    numIterations = parse(Int, args[1])

    localWorkSize = 128
    seed = UInt32(777)
    nPerRng = Int32(5860)
    nRand = MT_RNG_COUNT * nPerRng

    println("Initialization: load MT parameters and init host buffers...")
    cDatPath = "../data/mt/MersenneTwister.dat"
    isfile(cDatPath) || (@printf("Failed to open file %s\n", cDatPath); exit(-1))
    # mt_struct_stripped: matrix_a, mask_b, mask_c, seed
    h_MT = [(t[1], t[2], t[3], seed) for t in reinterpret(NTuple{4,UInt32}, read(cDatPath))[1:MT_RNG_COUNT]]
    MTref = initMTRef("../data/mt/MersenneTwister.raw")

    h_RandGPU = Vector{Float32}(undef, nRand)
    h_RandCPU = Vector{Float32}(undef, nRand)

    println("Allocate memory...")
    d_MT = JACC.array(h_MT)
    d_Rand = JACC.array(Float32, Int(nRand))

    @printf("Call Mersenne Twister kernel... (%d iterations)\n\n", numIterations)
    launch() = begin
        JACC.parallel_for(range = MT_RNG_COUNT, f = mt_kernel, args = (d_MT, d_Rand, nPerRng),
                          threads = localWorkSize, sync = false, shmem_size = 0)
        JACC.parallel_for(range = MT_RNG_COUNT, f = boxmuller, args = (d_Rand, nPerRng),
                          threads = localWorkSize, sync = false, shmem_size = 0)
    end
    launch()  # untimed JIT warm-up; the original's timed loop includes the first launch
    t = elapsed_ns() do
        for _ in 1:numIterations
            launch()
        end
    end
    gpuTime = t * 1e-9 / numIterations
    @printf("MersenneTwister, Throughput = %.4f GNumbers/s, Time = %.5f s, Size = %u Numbers, Workgroup = %u\n",
            nRand * 1.0E-9 / gpuTime, gpuTime, nRand, localWorkSize)

    println("\nRead back results...")
    copyto!(h_RandGPU, d_Rand)

    println("Compute CPU reference solution...")
    RandomRef!(h_RandCPU, MTref, nPerRng, seed)
    BoxMullerRef!(h_RandCPU, nPerRng)

    println("Compare CPU and GPU results...")
    sum_delta = 0.0
    sum_ref = 0.0
    for i in 0:MT_RNG_COUNT-1, j in 0:nPerRng-1
        rCPU = Float64(h_RandCPU[i*nPerRng+j+1])
        rGPU = Float64(h_RandGPU[i+j*MT_RNG_COUNT+1])
        sum_delta += abs(rCPU - rGPU)
        sum_ref += abs(rCPU)
    end
    L1norm = sum_delta / sum_ref
    @printf("L1 norm: %E\n\n", L1norm)
    println(L1norm < 1e-6 ? "PASS" : "FAIL")
end

main(ARGS)
