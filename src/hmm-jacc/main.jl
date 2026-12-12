# hmm: Viterbi search for the most probable state path of a hidden Markov model.
# Ported from hmm-cuda. Usage: julia --project=../jacc-common main.jl (no arguments)
# Like the original it prints "Success"/"Fail", not PASS/FAIL.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RAND_MAX = HeCBenchJACC.RAND_MAX

# Initialize initial probability, state transition matrix and emission matrix with random numbers.
function initHMM(g, initProb, mtState, mtObs, nState, nEmit)
    (nState <= 0 || nEmit <= 0) && return 0
    for i in 1:nState
        initProb[i] = Float32(crand(g))
    end
    sum = 0.0f0
    for i in 1:nState
        sum += initProb[i]
    end
    for i in 1:nState
        initProb[i] /= sum
    end
    for i in 0:(nState - 1), j in 0:(nState - 1)
        mtState[i * nState + j + 1] = Float32(crand(g))
        mtState[i * nState + j + 1] /= Float32(RAND_MAX)
    end
    for i in 0:(nEmit - 1), j in 0:(nState - 1)
        mtObs[i * nState + j + 1] = Float32(crand(g))
    end
    # normalize the emission matrix
    for j in 0:(nState - 1)
        sum = 0.0f0
        for i in 0:(nEmit - 1)
            sum += mtObs[i * nState + j + 1]
        end
        for i in 0:(nEmit - 1)
            mtObs[i * nState + j + 1] /= sum
        end
    end
    return 1
end

# find the most probable previous state leading to iState (0-based); shared by GPU and CPU.
# Unrolled 16x with the loads first (as nvcc does): the kernel is load-latency bound (8 warps per
# SM), and LLVM's own 2x unroll left it 1.5x slower. Comparisons stay in sequential order, so the
# result is the same.
@inline function best_prev(maxProbOld, mtState, iState::Int32, nState::Int32)
    maxProb = 0.0f0
    maxState = Int32(-1)
    row = iState * nState
    preState = Int32(0)
    while preState + Int32(16) <= nState
        Base.Cartesian.@nexprs 16 k -> @inbounds p_k = maxProbOld[preState + Int32(k)] + mtState[row + preState + Int32(k)]
        Base.Cartesian.@nexprs 16 k -> begin
            better = p_k > maxProb
            maxProb = ifelse(better, p_k, maxProb)
            maxState = ifelse(better, preState + Int32(k - 1), maxState)
        end
        preState += Int32(16)
    end
    while preState < nState
        @inbounds p = maxProbOld[preState + Int32(1)] + mtState[row + preState + Int32(1)]
        if p > maxProb
            maxProb = p
            maxState = preState
        end
        preState += Int32(1)
    end
    return maxProb, maxState
end

@inline function viterbi_kernel(i, maxProbOld, mtState, mtEmit, obs, maxProbNew, path, nState::Int32, t::Int32)
    iState = (i - 1) % Int32
    maxProb, maxState = best_prev(maxProbOld, mtState, iState, nState)
    @inbounds maxProbNew[i] = maxProb + mtEmit[obs[t + Int32(1)] * nState + iState + Int32(1)]
    @inbounds path[(t - Int32(1)) * nState + iState + Int32(1)] = maxState
    return nothing
end

# find the final most probable state and backtrace the Viterbi path
function backtrace!(viterbiPath, maxProbNew, path, nObs, nState)
    maxProb = 0.0f0
    maxState = -1
    for i in 0:(nState - 1)
        if maxProbNew[i + 1] > maxProb
            maxProb = maxProbNew[i + 1]
            maxState = i
        end
    end
    viterbiPath[nObs] = maxState
    for t in (nObs - 2):-1:0
        viterbiPath[t + 1] = path[t * nState + viterbiPath[t + 2] + 1]
    end
    return maxProb
end

function ViterbiGPU(viterbiPath, obs, nObs, initProb, mtState, nState, nEmit, mtEmit)
    d_mtState = JACC.array(mtState)
    d_mtEmit = JACC.array(mtEmit)
    d_obs = JACC.array(obs)
    d_maxProbOld = JACC.array(initProb)  # initial probability
    d_maxProbNew = JACC.zeros(Float32, nState)
    d_path = JACC.zeros(Int32, (nObs - 1) * nState)

    launch(t) = JACC.parallel_for(range = nState, f = viterbi_kernel,
        args = (d_maxProbOld, d_mtState, d_mtEmit, d_obs, d_maxProbNew, d_path, Int32(nState), Int32(t)),
        threads = 256, shmem_size = 0, sync = false)

    launch(1)  # JIT warm-up: step t = 1 rewrites the same values in the timed loop

    time = elapsed_ns() do
        # main iteration of Viterbi algorithm
        for t in 1:(nObs - 1)  # for every input observation
            launch(t)
            copyto!(d_maxProbOld, d_maxProbNew)
        end
    end
    @printf("Device execution time of Viterbi iterations %f (s)\n", Float32(time) * 1.0f-9)

    return backtrace!(viterbiPath, Array(d_maxProbNew), Array(d_path), nObs, nState)
end

function ViterbiCPU(viterbiPath, obs, nObs, initProb, mtState, nState, mtEmit)
    maxProbNew = Vector{Float32}(undef, nState)
    maxProbOld = copy(initProb)
    path = Vector{Int32}(undef, (nObs - 1) * nState)
    for t in 1:(nObs - 1)
        Threads.@threads for iState in Int32(0):Int32(nState - 1)
            maxProb, maxState = best_prev(maxProbOld, mtState, iState, Int32(nState))
            maxProbNew[iState + 1] = maxProb + mtEmit[obs[t + 1] * nState + iState + 1]
            path[(t - 1) * nState + iState + 1] = maxState
        end
        maxProbOld .= maxProbNew
    end
    return backtrace!(viterbiPath, maxProbNew, path, nObs, nState)
end

function main(args)
    nState = 4096  # number of states, must be a multiple of 256
    nEmit = 4096   # number of possible observations

    initProb = Vector{Float32}(undef, nState)
    mtState = Vector{Float32}(undef, nState * nState)
    mtEmit = Vector{Float32}(undef, nEmit * nState)
    initHMM(CRand(1), initProb, mtState, mtEmit, nState, nEmit)  # rand() without srand

    nObs = 250  # size of observational sequence
    obs = Int32[i % 15 for i in 0:(nObs - 1)]
    viterbiPathCPU = Vector{Int32}(undef, nObs)
    viterbiPathGPU = Vector{Int32}(undef, nObs)

    @printf("# of states = %d\n# of possible observations = %d \nSize of observational sequence = %d\n\n",
            nState, nEmit, nObs)

    @printf("\nCompute Viterbi path on GPU\n")
    ViterbiGPU(viterbiPathGPU, obs, nObs, initProb, mtState, nState, nEmit, mtEmit)

    @printf("\nCompute Viterbi path on CPU\n")
    ViterbiCPU(viterbiPathCPU, obs, nObs, initProb, mtState, nState, mtEmit)

    pass = viterbiPathCPU == viterbiPathGPU
    @printf("%s\n", pass ? "Success" : "Fail")
end

main(ARGS)
