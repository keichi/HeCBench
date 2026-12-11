# keccaktreehash: Keccak (32-bit lanes, 22 rounds) tree hash. Each of the
# NB_THREADS * NB_THREADS_BLOCKS work items absorbs NB_INPUT_BLOCK blocks of its
# own data; the host hashes the leaf outputs sequentially (Keccak_top).
# Ported from keccaktreehash-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @ntuple
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NB_THREADS = 64
const NB_THREADS_BLOCKS = 64
const INPUT_BLOCK_SIZE_B = 32
const OUTPUT_BLOCK_SIZE_B = 32
const NB_INPUT_BLOCK = 1024
const IMAX = 8
const cKeccakNumberOfRounds = 22

const KeccakF_RoundConstants = UInt32[
    0x00000001, 0x00008082, 0x0000808a, 0x80008000, 0x0000808b, 0x80000001,
    0x80008081, 0x00008009, 0x0000008a, 0x00000088, 0x80008009, 0x8000000a,
    0x8000808b, 0x0000008b, 0x00008089, 0x00008003, 0x00008002, 0x00000080,
    0x0000800a, 0x8000000a, 0x80008081, 0x00008080]
# Rho Pi of the unrolled KeccakFunr: lane PiLane[k] gets lane PiLane[k-1]
# (lane 1 for k = 1) rotated by RotationConstants[k] (tables from KeccakF.cu)
const KeccakF_PiLane = (10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20,
                        14, 22, 9, 6, 1)
const KeccakF_RotationConstants = (1, 3, 6, 10, 15, 21, 28, 4, 13, 23, 2, 14, 27, 9, 24, 8,
                                   25, 11, 30, 18, 7, 29, 20, 12)
# per lane (0-based): source lane and rotation, lane 0 unchanged
const PI_SRC = ntuple(l -> l == 1 ? 0 :
    (k = findfirst(==(l - 1), KeccakF_PiLane); k == 1 ? 1 : KeccakF_PiLane[k - 1]), 25)
const PI_ROT = ntuple(l -> l == 1 ? 0 :
    KeccakF_RotationConstants[findfirst(==(l - 1), KeccakF_PiLane)], 25)

const State = NTuple{25, UInt32}

# ROL32(a, offset) = (a << offset) ^ (a >> (32 - offset))
@inline rol32(a::UInt32, n) = (a << n) ⊻ (a >> (32 - n))

# One Keccak-f round on a 25-lane state, shared by the kernel and the host.
@inline function keccak_round(s::State, rc::UInt32)
    # Theta
    @inbounds bc = @ntuple 5 x -> s[x] ⊻ s[x + 5] ⊻ s[x + 10] ⊻ s[x + 15] ⊻ s[x + 20]
    @inbounds tmp = @ntuple 5 x -> bc[mod(x + 3, 5) + 1] ⊻ rol32(bc[mod(x, 5) + 1], 1)
    @inbounds s = @ntuple 25 i -> s[i] ⊻ tmp[mod(i - 1, 5) + 1]
    # Rho Pi
    @inbounds s = @ntuple 25 i -> i == 1 ? s[1] : rol32(s[PI_SRC[i] + 1], PI_ROT[i])
    # Chi
    @inbounds s = @ntuple 25 i -> begin
        y = (i - 1) ÷ 5; x = (i - 1) % 5
        s[i] ⊻ ((~s[5y + (x + 1) % 5 + 1]) & s[5y + (x + 2) % 5 + 1])
    end
    # Iota
    return Base.setindex(s, s[1] ⊻ rc, 1)
end

@inline function keccakf(s::State, rcs)
    for round in 1:cKeccakNumberOfRounds
        s = keccak_round(s, @inbounds rcs[round])
    end
    return s
end

const ZERO_STATE = ntuple(_ -> 0x00000000, 25)

# One leaf hash: CUDA thread threadIdx.x = thr of block blk (0-based).
@inline function leaf_hash(thr, blk, inBuffer, outBuffer, rcs)
    s = ZERO_STATE
    for k in 0:NB_INPUT_BLOCK - 1
        base = thr + k * NB_THREADS * (INPUT_BLOCK_SIZE_B ÷ 4) +
               blk * NB_THREADS * (INPUT_BLOCK_SIZE_B ÷ 4) * NB_INPUT_BLOCK
        @inbounds s = @ntuple 25 w -> w <= INPUT_BLOCK_SIZE_B ÷ 4 ?
            s[w] ⊻ inBuffer[base + (w - 1) * NB_THREADS + 1] : s[w]
        s = keccakf(s, rcs)
    end
    @inbounds for w in 0:OUTPUT_BLOCK_SIZE_B ÷ 4 - 1
        outBuffer[thr + w * NB_THREADS + blk * NB_THREADS * (OUTPUT_BLOCK_SIZE_B ÷ 4) + 1] = s[w + 1]
    end
    return nothing
end

@inline function ker_Keccak(i, d_inBuffer, d_outBuffer, rcs)
    blk, thr = divrem((i - 1) % Int32, Int32(NB_THREADS))
    leaf_hash(thr, blk, d_inBuffer, d_outBuffer, rcs)
end

function KeccakTreeCPU(inBuffer, outBuffer)
    Threads.@threads for blkIdx in 0:NB_THREADS_BLOCKS - 1  # independent leaves
        for thrIdx in 0:NB_THREADS - 1
            leaf_hash(thrIdx, blkIdx, inBuffer, outBuffer, KeccakF_RoundConstants)
        end
    end
end

# Keccak_top: absorb block_number output blocks into Kstate sequentially
function Keccak_top(s::State, inBuffer, block_number)
    for k in 0:block_number - 1
        s = @ntuple 25 w -> w <= OUTPUT_BLOCK_SIZE_B ÷ 4 ?
            s[w] ⊻ inBuffer[w + k * (OUTPUT_BLOCK_SIZE_B ÷ 4)] : s[w]
        s = keccakf(s, KeccakF_RoundConstants)
    end
    return s
end

function print_KS_256(s)
    print("\n")
    for x in 1:8
        @printf("%08x ", s[x])
    end
    print("\n")
end

const NWORDS_IN = INPUT_BLOCK_SIZE_B ÷ 4 * NB_INPUT_BLOCK * NB_THREADS * NB_THREADS_BLOCKS
const NWORDS_OUT = OUTPUT_BLOCK_SIZE_B ÷ 4 * NB_THREADS * NB_THREADS_BLOCKS

function TestCPU(reduc)
    Kstate = ZERO_STATE
    h_inBuffer = UInt32.(0:NWORDS_IN - 1)
    h_outBuffer = zeros(UInt32, NWORDS_OUT)
    println("CPU speed test started ")
    t = @elapsed for i in 1:IMAX ÷ reduc
        KeccakTreeCPU(h_inBuffer, h_outBuffer)
        Kstate = Keccak_top(Kstate, h_outBuffer, NB_THREADS * NB_THREADS_BLOCKS)
    end
    print_KS_256(Kstate)
    tf = Float32(t * 1e9) * 1.0f-9
    @printf("CPU speed : %.2f kB/s \n\n",
            (INPUT_BLOCK_SIZE_B * NB_THREADS * NB_THREADS_BLOCKS * NB_INPUT_BLOCK * (IMAX / (reduc * 1000.0))) / tf)
    @printf("CPU time : %.5f s \n\n", tf)
    return Kstate
end

function KeccakTreeGPU(h_inBuffer, d_inBuffer, h_outBuffer, d_outBuffer, d_rcs)
    copyto!(d_inBuffer, h_inBuffer)
    JACC.parallel_for(range = NB_THREADS * NB_THREADS_BLOCKS, f = ker_Keccak,
                      args = (d_inBuffer, d_outBuffer, d_rcs),
                      threads = NB_THREADS, sync = false, shmem_size = 0)
    copyto!(h_outBuffer, d_outBuffer)
end

function TestGPU()
    Kstate = Ref(ZERO_STATE)  # a Ref, not a variable reassigned in the timed closure (Core.Box)
    h_inBuffer = UInt32.(0:NWORDS_IN - 1)
    h_outBuffer = zeros(UInt32, NWORDS_OUT)
    d_inBuffer = JACC.zeros(UInt32, NWORDS_IN)
    d_outBuffer = JACC.zeros(UInt32, NWORDS_OUT)
    d_rcs = JACC.array(KeccakF_RoundConstants)
    println("GPU speed test started")
    KeccakTreeGPU(h_inBuffer, d_inBuffer, h_outBuffer, d_outBuffer, d_rcs)  # JIT warm-up
    t = elapsed_ns() do
        for i in 1:IMAX
            KeccakTreeGPU(h_inBuffer, d_inBuffer, h_outBuffer, d_outBuffer, d_rcs)
            Kstate[] = Keccak_top(Kstate[], h_outBuffer, NB_THREADS * NB_THREADS_BLOCKS)
        end
    end
    print_KS_256(Kstate[])
    tf = Float32(t) * 1.0f-9
    @printf("GPU speed : %.2f kB/s \n\n",
            (INPUT_BLOCK_SIZE_B * NB_THREADS * NB_THREADS_BLOCKS * NB_INPUT_BLOCK * (IMAX / 1000.0)) / tf)
    @printf("GPU time : %.5f s \n\n", tf)
    return Kstate[]
end

function Print_Param()
    @printf("\n")
    @printf("Number of threads per block             NB_THREADS           %u \n", NB_THREADS)
    @printf("Number of thread blocks                 NB_THREADS_BLOCKS    %u \n", NB_THREADS_BLOCKS)
    @printf("\n")
    @printf("Input block size of Keccak (in Byte)    INPUT_BLOCK_SIZE_B   %u \n", INPUT_BLOCK_SIZE_B)
    @printf("Output block size of Keccak (in Byte)   OUTPUT_BLOCK_SIZE_B  %u \n", OUTPUT_BLOCK_SIZE_B)
    @printf("\n")
    @printf("Number of input blocks                  NB_INPUT_BLOCK       %u \n", NB_INPUT_BLOCK)
    @printf("\n")
end

function main()
    Print_Param()
    Kstate_cpu = TestCPU(1)
    Kstate_gpu = TestGPU()
    println(Kstate_cpu == Kstate_gpu ? "PASS" : "FAIL")
end

main()
