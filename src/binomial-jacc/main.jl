# binomial: European call option pricing with binomial trees (single precision).
# Ported from binomial-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# binomialOptions.h
const NUM_STEPS = 2048
const MAX_OPTIONS = 1024
const NUM_ITERATIONS = 1000

# The CUDA kernel prices one option per 128-thread block: each thread keeps
# 16 tree nodes in registers and the block exchanges the boundary node
# through __shared__ memory with two __syncthreads per time step. Without
# block cooperation, the tree is advanced here in bands of W time steps,
# one launch per band (temporal blocking in registers): a work item owns E
# nodes of one option, reads E + W nodes of the band's first step and sweeps
# them from the top down, carrying one node per step of the band in
# registers (o_k), so it advances its E nodes W steps with no exchange (it
# also recomputes the W nodes above them: 1.5x the arithmetic),
# and every band reads and writes the tree once through global memory.
# Sweeping U nodes per iteration with the stores grouped after them lets
# the compiler interleave their dependency chains: 1.6x faster than U = 1.
# W = 64, E = 128, U = 8 were the fastest of the shapes tried (W 32-128,
# E 64-256, U 1-8).
# Nodes are stored node-major (node j of all options is contiguous), so
# consecutive work items (options) access consecutive addresses.
const W = 64   # time steps per launch; divides NUM_STEPS
const E = 128  # nodes per work item
const U = 8    # nodes per sweep iteration
const ROWS = NUM_STEPS + 1 + U  # the sweep reads up to U - 1 rows past the tree

@inline function expiry_kernel(t, buf, opt, optN::Int32)
    o = (t - 1) % Int32
    j, k = divrem(o, optN)
    @inbounds S, X, vDt = opt[k + 1][1], opt[k + 1][2], opt[k + 1][3]
    d = S * (@fastmath exp(vDt * (2.0f0 * j - NUM_STEPS))) - X  # __expf
    @inbounds buf[t] = d > 0.0f0 ? d : 0.0f0
    return nothing
end

# Advances nodes 0 .. s - W of the tree from time step s (src) to s - W (dst).
@eval @inline function band_kernel(t, src, dst, opt, optN::Int32, s::Int32)
    o = (t - 1) % Int32
    q, k = divrem(o, optN)
    lo = q * Int32(E)
    lo > s - Int32(W) && return nothing
    top = min(lo + Int32(E + W - 1), s)
    @inbounds puByDf, pdByDf = opt[k + 1][4], opt[k + 1][5]
    Base.Cartesian.@nexprs $W m -> (o_{m - 1} = 0.0f0)  # node j + 1 at step s - (m - 1); unused at the top
    # U nodes per iteration in straight-line code: their dependency chains
    # are skewed by one step, so the compiler interleaves them (ILP). The
    # sweep starts up to U - 1 nodes above `top`; those only feed nodes that
    # are not written.
    j = lo + Int32(U) * ((top - lo + Int32(U)) ÷ Int32(U)) - Int32(1)
    while j >= lo
        Base.Cartesian.@nexprs $U u -> begin
            jj = j - Int32(u - 1)
            @inbounds v_0 = src[jj * optN + k + Int32(1)]
            # nvcc contracts puByDf * call[j + 1] + pdByDf * call[j] into one FMA
            Base.Cartesian.@nexprs $W m -> (v_m = muladd(pdByDf, v_{m - 1}, puByDf * o_{m - 1}))
            r_u = $(Symbol("v_", W))
            Base.Cartesian.@nexprs $W m -> (o_{m - 1} = v_{m - 1})
        end
        # stores after the U chains, so they form one straight-line block
        Base.Cartesian.@nexprs $U u -> begin
            jj = j - Int32(u - 1)
            if jj < lo + Int32(E) && jj <= s - Int32(W)
                @inbounds dst[jj * optN + k + Int32(1)] = r_u
            end
        end
        j -= Int32(U)
    end
    return nothing
end

function binomial_options_gpu(optionData, optN, numIterations; quiet = false)
    h_OptionData = Vector{NTuple{5, Float32}}(undef, optN)
    for i in 1:optN
        S, X, T, R, V = optionData[i]
        dt = T / Float32(NUM_STEPS)
        vDt = V * sqrt(dt)
        rDt = R * dt
        # Per-step interest and discount factors
        If = exp(rDt)
        Df = exp(-rDt)
        # Values and pseudoprobabilities of upward and downward moves
        u = exp(vDt)
        d = exp(-vDt)
        pu = (If - d) / (u - d)
        pd = 1.0f0 - pu
        h_OptionData[i] = (S, X, vDt, pu * Df, pd * Df)
    end
    d_OptionData = JACC.array(h_OptionData)
    n = Int32(optN)
    buf = (JACC.zeros(Float32, ROWS * optN), JACC.zeros(Float32, ROWS * optN))
    nitems = cld(NUM_STEPS + 1, E) * optN

    time = elapsed_ns() do
        for _ in 1:numIterations
            JACC.parallel_for(range = (NUM_STEPS + 1) * optN, f = expiry_kernel, args = (buf[1], d_OptionData, n),
                              sync = false, shmem_size = 0)
            for b in 0:(NUM_STEPS ÷ W - 1)
                JACC.parallel_for(range = nitems, f = band_kernel,
                                  args = (buf[b % 2 + 1], buf[(b + 1) % 2 + 1], d_OptionData, n, Int32(NUM_STEPS - b * W)),
                                  sync = false, threads = 128, shmem_size = 0)
            end
        end
    end
    quiet || @printf("Average kernel execution time : %f (us)\n", Float32(time * 1.0f-3 / numIterations))

    callValue = Array(view(buf[(NUM_STEPS ÷ W) % 2 + 1], 1:optN))  # node 0 at step 0
    finalize.(buf)
    finalize(d_OptionData)
    return callValue
end

# reference.cu (float with double literals, as the C code)
function CND(d::Float32)
    A1 = 0.31938153f0
    A2 = -0.356563782f0
    A3 = 1.781477937f0
    A4 = -1.821255978f0
    A5 = 1.330274429f0
    RSQRT2PI = 0.39894228040143267793994605993438f0
    K = Float32(1.0 / (1.0 + 0.2316419 * abs(d)))
    cnd = Float32(RSQRT2PI * exp(-0.5 * d * d) * (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5))))))
    if d > 0
        cnd = Float32(1.0 - cnd)
    end
    return cnd
end

function black_scholes_call(o)
    S, X, T, R, V = o
    sqrtT = sqrt(T)
    d1 = (log(S / X) + (R + 0.5f0 * V * V) * T) / (V * sqrtT)
    d2 = d1 - V * sqrtT
    CNDD1 = CND(d1)
    CNDD2 = CND(d2)
    expRT = exp(-R * T)
    return S * CNDD1 - X * expRT * CNDD2
end

expiry_call_value(S, X, vDt, i) = (d = S * exp(vDt * Float32(2 * i - NUM_STEPS)) - X; d > 0.0f0 ? d : 0.0f0)

function binomial_options_cpu(o)
    S, X, T, R, V = o
    dt = T / Float32(NUM_STEPS)
    vDt = V * sqrt(dt)
    rDt = R * dt
    If = exp(rDt)
    Df = exp(-rDt)
    u = exp(vDt)
    d = exp(-vDt)
    pu = (If - d) / (u - d)
    pd = Float32(1.0 - pu)
    puByDf = pu * Df
    pdByDf = pd * Df
    Call = [expiry_call_value(S, X, vDt, i) for i in 0:NUM_STEPS]
    for i in NUM_STEPS:-1:1
        for j in 0:(i - 1)
            Call[j + 1] = puByDf * Call[j + 2] + pdByDf * Call[j + 1]
        end
    end
    return Call[1]
end

function main(args)
    @printf("[%s] - Starting...\n", PROGRAM_FILE)
    OPT_N = MAX_OPTIONS

    @printf("Generating input data...\n")
    g = CRand(123)
    function randData(low, high)
        t = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
        return (1.0f0 - t) * low + t * high
    end
    optionData = Vector{NTuple{5, Float32}}(undef, OPT_N)
    callValueBS = Vector{Float32}(undef, OPT_N)
    for i in 1:OPT_N
        S = randData(5.0f0, 30.0f0)
        X = randData(1.0f0, 100.0f0)
        T = randData(0.25f0, 10.0f0)
        optionData[i] = (S, X, T, 0.06f0, 0.10f0)
        callValueBS[i] = black_scholes_call(optionData[i])
    end

    # JIT warm-up with a small call (the timed call allocates and copies too)
    binomial_options_gpu(optionData, 4, 1; quiet = true)

    @printf("Running GPU binomial tree...\n")
    start = time_ns()
    callValueGPU = binomial_options_gpu(optionData, OPT_N, NUM_ITERATIONS)
    gpuTime = Float32((time_ns() - start) * 1e-9)

    @printf("Options count            : %i     \n", OPT_N)
    @printf("Time steps               : %i     \n", NUM_STEPS)
    @printf("Total binomialOptionsGPU() time: %f msec\n", gpuTime * 1000)
    @printf("Options per second       : %f     \n", OPT_N / gpuTime)

    @printf("Running CPU binomial tree...\n")
    callValueCPU = [binomial_options_cpu(optionData[i]) for i in 1:OPT_N]

    @printf("Comparing the results...\n")
    @printf("GPU binomial vs. Black-Scholes\n")
    sumDelta = 0.0f0
    sumRef = 0.0f0
    for i in 1:OPT_N
        sumDelta += abs(callValueBS[i] - callValueGPU[i])
        sumRef += abs(callValueBS[i])
    end
    if sumRef > 1e-5
        @printf("L1 norm: %E\n", Float64(sumDelta / sumRef))
    else
        @printf("Avg. diff: %E\n", Float64(sumDelta / OPT_N))
    end

    @printf("CPU binomial vs. Black-Scholes\n")
    sumDelta = 0.0f0
    sumRef = 0.0f0
    for i in 1:OPT_N
        sumDelta += abs(callValueBS[i] - callValueCPU[i])
        sumRef += abs(callValueBS[i])
    end
    if sumRef > 1e-5
        @printf("L1 norm: %E\n", sumDelta / sumRef)
    else
        @printf("Avg. diff: %E\n", Float64(sumDelta / OPT_N))
    end

    @printf("CPU binomial vs. GPU binomial\n")
    sumDelta = 0.0f0
    sumRef = 0.0f0
    for i in 1:OPT_N
        sumDelta += abs(callValueGPU[i] - callValueCPU[i])
        sumRef += callValueCPU[i]
    end
    @printf("Avg. diff: %E\n", Float64(sumDelta / OPT_N))
    errorVal = sumDelta / sumRef
    @printf("L1 norm: %E\n", errorVal)
    if errorVal > 5e-4
        @printf("Test failed!\n")
        exit(1)
    end
    @printf("Test passed\n")
    exit(0)
end

main(ARGS)
