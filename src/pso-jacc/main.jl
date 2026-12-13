# pso: particle swarm optimisation.
# Ported from pso-cuda. Usage: julia --project=../jacc-common main.jl <number of particles> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DIM = 30
const START_RANGE_MIN = -5.12f0
const START_RANGE_MAX = 5.12f0
const OMEGA = 0.5f0
const c1 = 1.5f0
const c2 = 1.5f0
const phi = 3.1415f0
const RAND_MAX = 2147483647

@inline F(x) = 1.0f0 + (x - 1.0f0) / 4.0f0

# sinf/powf are the device's in kernels and glibc's on the host
@inline function fitness_function(x, sinf, powf)
    y1 = F(x[1])
    yn = F(x[DIM])
    res = powf(sinf(phi * y1), 2.0f0) + powf(yn - 1, 2.0f0)
    for i in 1:(DIM - 1)
        y = F(x[i])
        yp = F(x[i + 1])
        res += powf(y - 1.0f0, 2.0f0) * (1.0f0 + 10.0f0 * powf(sinf(phi * yp), 2.0f0))
    end
    return res
end

@inline dev_pow(a, b) = a^b
host_sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
host_powf(a::Float32, b::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), a, b)
host_fitness_function(x) = fitness_function(x, host_sinf, host_powf)

getRandom(g, low, high) = low + Float32((high - low + 1.0f0) * Float32(crand(g)) / (Float32(RAND_MAX) + 1.0f0))
getRandomClamped(seed) = Float32(crand(CRand(seed))) / Float32(RAND_MAX)

@inline function kernelUpdateParticle(i, positions, velocities, pBests, gBest, rp, rg)
    @inbounds begin
        velocities[i] = OMEGA * velocities[i] +
                        c1 * rp * (pBests[i] - positions[i]) +
                        c2 * rg * (gBest[(i - 1) % Int32(DIM) + 1] - positions[i])
        positions[i] += velocities[i]
    end
    return nothing
end

@inline function kernelUpdatePBest(k, positions, pBests, gBest)
    i = (k - 1) * Int32(DIM)
    t1 = ntuple(j -> @inbounds(positions[i + j]), Val(DIM))
    t2 = ntuple(j -> @inbounds(pBests[i + j]), Val(DIM))
    if fitness_function(t1, sin, dev_pow) < fitness_function(t2, sin, dev_pow)
        for j in 1:DIM
            @inbounds pBests[i + j] = t1[j]
        end
        if fitness_function(t1, sin, dev_pow) < 130.0f0
            for j in 1:DIM
                JACC.@atomic :monotonic gBest[j] += t1[j]
            end
        end
    end
    return nothing
end

function gpu_pso(p, r, positions, velocities, pBests, gBest)
    size = p * DIM
    devPos = JACC.array(positions)
    devVel = JACC.array(velocities)
    devPBest = JACC.array(pBests)
    devGBest = JACC.array(gBest)

    function step(pos, vel, pb, gb, iter)
        rp = getRandomClamped(iter)
        rg = getRandomClamped(r - iter)
        JACC.parallel_for(range = size, f = kernelUpdateParticle,
                          args = (pos, vel, pb, gb, rp, rg), sync = false, shmem_size = 0)
        JACC.parallel_for(range = p, f = kernelUpdatePBest, args = (pos, pb, gb),
                          threads = 256, sync = false, shmem_size = 0)
    end

    # JIT warm-up on scratch copies (the kernels update their inputs)
    step(JACC.array(positions), JACC.array(velocities), JACC.array(pBests), JACC.array(gBest), 0)

    t = elapsed_ns() do
        for iter in 0:(r - 1)
            step(devPos, devVel, devPBest, devGBest, iter)
        end
    end
    @printf("Average kernel execution time %f (us)\n", Float32(t) * 1.0f-3 / r)

    copyto!(gBest, Array(devGBest))
    copyto!(pBests, Array(devPBest))
end

function pso(p, r, positions, velocities, pBests, gBest)
    for iter in 0:(r - 1)
        rp = getRandomClamped(iter)
        rg = getRandomClamped(r - iter)
        for i in 1:(p * DIM)
            velocities[i] = OMEGA * velocities[i] +
                            c1 * rp * (pBests[i] - positions[i]) +
                            c2 * rg * (gBest[(i - 1) % DIM + 1] - positions[i])
            positions[i] += velocities[i]
        end
        for i in 0:DIM:(p * DIM - 1)
            t1 = ntuple(j -> positions[i + j], Val(DIM))
            t2 = ntuple(j -> pBests[i + j], Val(DIM))
            if host_fitness_function(t1) < host_fitness_function(t2)
                for j in 1:DIM
                    pBests[i + j] = t1[j]
                end
                if host_fitness_function(t1) < 130.0f0
                    for j in 1:DIM
                        gBest[j] += t1[j]
                    end
                end
            end
        end
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of particles> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    p = parse(Int32, args[1])
    r = parse(Int32, args[2])

    @printf("Number of particles is %d\n", p)
    @printf("Number of dimensions is %d\n", DIM)

    size = p * DIM
    g = CRand(123)
    positions = Float32[getRandom(g, START_RANGE_MIN, START_RANGE_MAX) for _ in 1:size]
    velocities = zeros(Float32, size)
    pBests = copy(positions)
    pBests_ref = copy(positions)
    gBest = pBests[1:DIM]

    @printf("\nExecute PSO on a device\n")
    gpu_pso(p, r, positions, velocities, pBests, gBest)
    # The result of floating-point atomic adds
    @printf("Result=%f\n", host_fitness_function(gBest))

    @printf("\nExecute PSO on a host. This may take a while for large problem size..\n")
    gBest = pBests_ref[1:DIM]
    pso(p, r, positions, velocities, pBests_ref, gBest)  # positions/velocities are still the initial ones
    # The result of sequential floating-point adds
    @printf("Result=%f\n", host_fitness_function(gBest))

    ok = true
    for i in 1:DIM
        if abs(pBests_ref[i] - pBests[i]) > 1.0f-3
            @printf("@%d %f %f\n", i - 1, pBests_ref[i], pBests[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
