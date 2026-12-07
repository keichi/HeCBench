# perplexity: bisection search for the Gaussian bandwidth of each row (t-SNE perplexity search).
# Ported from perplexity-omp. Usage: julia --project=../jacc-common main.jl <number of points> <perplexity> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One work item per row, as in the original (block size 256).
@inline function sigmas_kernel(i, distances, P, desired_entropy::Float32, epochs::Int32,
                               tol::Float32, k::Int32)
    beta_min = -Inf32
    beta_max = Inf32
    beta = 1.0f0
    ik = ((i - 1) % Int32) * k

    for step in Int32(0):(epochs - Int32(1))
        sum_Pi = eps(Float32)

        # Exponentiate to get Gaussian (__expf in the CUDA version)
        for j in Int32(1):k
            @inbounds p = @fastmath exp(-distances[ik + j] * beta)
            @inbounds P[ik + j] = p
            sum_Pi += p
        end

        # Normalize
        sum_disti_Pi = 0.0f0
        div = @fastmath 1.0f0 / sum_Pi
        for j in Int32(1):k
            @inbounds p = P[ik + j] * div
            @inbounds P[ik + j] = p
            @inbounds sum_disti_Pi = muladd(distances[ik + j], p, sum_disti_Pi)
        end

        entropy = muladd(beta, sum_disti_Pi, @fastmath(log(sum_Pi)))
        entropy_diff = entropy - desired_entropy
        if abs(entropy_diff) <= tol
            break
        end

        # Bisection search
        if entropy_diff > 0
            beta_min = beta
            if isinf(beta_max)
                beta *= 2.0f0
            else
                beta = (beta + beta_max) * 0.5f0
            end
        else
            beta_max = beta
            if isinf(beta_min)
                beta *= 0.5f0
            else
                beta = (beta + beta_min) * 0.5f0
            end
        end
    end
    return nothing
end

function perplexity_search!(distances, P, perplexity, epochs, tol, n, k)
    desired_entropy = log(Float32(perplexity))
    # shmem_size = 0: JACC otherwise reserves 48 KB of shared memory per block,
    # which limits occupancy to 2 blocks of 256 per SM (1.9x slower).
    JACC.parallel_for(range = n, f = sigmas_kernel,
                      args = (distances, P, desired_entropy, Int32(epochs), tol, Int32(k)),
                      threads = 256, shmem_size = 0, sync = false)
end

function reference!(distances, P, perplexity, epochs, tol, n, k)
    desired_entropy = log(Float32(perplexity))
    for i in 0:(n - 1)
        beta_min = -Inf32
        beta_max = Inf32
        beta = 1.0f0
        ik = i * k
        for step in 0:(epochs - 1)
            sum_Pi = eps(Float32)
            for j in 1:k
                P[ik + j] = exp(-distances[ik + j] * beta)
                sum_Pi += P[ik + j]
            end
            sum_disti_Pi = 0.0f0
            div = 1.0f0 / sum_Pi
            for j in 1:k
                P[ik + j] *= div
                sum_disti_Pi += distances[ik + j] * P[ik + j]
            end
            entropy = log(sum_Pi) + beta * sum_disti_Pi
            entropy_diff = entropy - desired_entropy
            if abs(entropy_diff) <= tol
                break
            end
            if entropy_diff > 0
                beta_min = beta
                beta = isinf(beta_max) ? beta * 2.0f0 : (beta + beta_max) * 0.5f0
            else
                beta_max = beta
                beta = isinf(beta_min) ? beta * 0.5f0 : (beta + beta_min) * 0.5f0
            end
        end
    end
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of points> <perplexity> <repeat>")
        exit(1)
    end
    n, p, repeat = parse.(Int, args)

    n_nbrs = 4 * p    # neighbors
    max_iter = 100    # maximum number of iterations
    tol = 1.0f-8      # tolerance

    g = CRand(123)
    h_data = Vector{Float32}(undef, n * n_nbrs)
    distance = Vector{Float32}(undef, n * n_nbrs)
    for i in 1:(n * n_nbrs)
        distance[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end

    d_data = JACC.zeros(Float32, n * n_nbrs)
    d_distance = JACC.array(distance)

    # JIT warm-up (the result does not depend on the number of launches)
    perplexity_search!(d_distance, d_data, p, max_iter, tol, n, n_nbrs)
    time = 0.0
    for _ in 1:repeat
        time += elapsed_ns(() -> perplexity_search!(d_distance, d_data, p, max_iter, tol, n, n_nbrs))
    end
    @printf("Average kernel execution time: %f (s)\n", (time * 1.0f-9) / repeat)

    data = Array(d_data)

    # verify
    reference!(distance, h_data, p, max_iter, tol, n, n_nbrs)

    ok = true
    for i in 1:(n * n_nbrs)
        if abs(data[i] - h_data[i]) > 1.0f-3
            @printf("%d %f %f\n", i - 1, data[i], h_data[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
