# particlefilter: particle filter tracking an object in a synthetic noisy video.
# Ported from particlefilter-cuda. Usage: julia --project=../jacc-common main.jl -x <dimX> -y <dimY> -z <Nfr> -np <Nparticles>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256
const PI = 3.1415926535897932f0
const A = Int32(1103515245)
const C = Int32(12345)
const M = typemax(Int32)  # INT_MAX
const SCALE_FACTOR = 300.0f0

# glibc's float functions, so the host-generated video matches bit for bit
cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
logf(x::Float32) = ccall((:logf, "libm.so.6"), Float32, (Float32,), x)

# GCC's LCG; int arithmetic wraps, % truncates toward zero
@inline lcg(s::Int32) = rem(A * s + C, M)

function randu(seed, index)
    seed[index] = lcg(seed[index])
    return abs(seed[index] / Float32(M))
end

function randn(seed, index)
    u = randu(seed, index)
    v = randu(seed, index)
    cosine = cosf(2 * PI * v)
    rt = -2 * logf(u)
    return sqrt(rt) * cosine
end

# returns trunc(value) either way: the original's `newValue++` is a post-increment
function roundFloat(value::Float32)
    newValue = unsafe_trunc(Int32, value)
    return Float32(newValue)
end

function setIf(testValue, newValue, array3D)
    for k in eachindex(array3D)
        array3D[k] == testValue && (array3D[k] = newValue)
    end
end

function addNoise(array3D, dimX, dimY, dimZ, seed)
    for x in 0:(dimX - 1), y in 0:(dimY - 1), z in 0:(dimZ - 1)
        idx = x * dimY * dimZ + y * dimZ + z + 1
        # (unsigned char) of a negative float: x86 truncates to int, keeps the low byte
        array3D[idx] = array3D[idx] + unsafe_trunc(Int32, 5 * randn(seed, 1)) % UInt8
    end
end

function strelDisk(disk, radius)
    diameter = radius * 2 - 1
    for x in 0:(diameter - 1), y in 0:(diameter - 1)
        distance = Float32(sqrt(Float64(Float32(x - radius + 1))^2 + Float64(Float32(y - radius + 1))^2))
        disk[x * diameter + y + 1] = distance < radius ? 1 : 0
    end
end

function dilate_matrix(matrix, posX, posY, posZ, dimX, dimY, dimZ, error)
    startX = max(posX - error, 0)
    startY = max(posY - error, 0)
    endX = min(posX + error, dimX)
    endY = min(posY + error, dimY)
    for x in startX:(endX - 1), y in startY:(endY - 1)
        distance = Float32(sqrt(Float64(Float32(x - posX))^2 + Float64(Float32(y - posY))^2))
        if distance < error
            matrix[x * dimY * dimZ + y * dimZ + posZ + 1] = 1
        end
    end
end

function imdilate_disk(matrix, dimX, dimY, dimZ, error, newMatrix)
    for z in 0:(dimZ - 1), x in 0:(dimX - 1), y in 0:(dimY - 1)
        if matrix[x * dimY * dimZ + y * dimZ + z + 1] == 1
            dilate_matrix(newMatrix, x, y, z, dimX, dimY, dimZ, error)
        end
    end
end

function getneighbors(se, numOnes, neighbors, radius)
    neighY = 0
    center = radius - 1
    diameter = radius * 2 - 1
    for x in 0:(diameter - 1), y in 0:(diameter - 1)
        if se[x * diameter + y + 1] != 0
            neighbors[neighY * 2 + 1] = y - center
            neighbors[neighY * 2 + 2] = x - center
            neighY += 1
        end
    end
end

function videoSequence(I, IszX, IszY, Nfr, seed)
    max_size = IszX * IszY * Nfr
    x0 = Int(roundFloat(Float32(IszY / 2.0)))
    y0 = Int(roundFloat(Float32(IszX / 2.0)))
    I[x0 * IszY * Nfr + y0 * Nfr + 1] = 1
    for k in 1:(Nfr - 1)
        xk = abs(x0 + (k - 1))
        yk = abs(y0 - 2 * (k - 1))
        pos = yk * IszY * Nfr + xk * Nfr + k
        pos >= max_size && (pos = 0)
        I[pos + 1] = 1
    end
    newMatrix = zeros(UInt8, IszX * IszY * Nfr)
    imdilate_disk(I, IszX, IszY, Nfr, 5, newMatrix)
    copyto!(I, newMatrix)
    setIf(0, 100, I)
    setIf(1, 228, I)
    addNoise(I, IszX, IszY, Nfr, seed)
end

@inline function kernel_likelihood(i, arrayX, arrayY, xj, yj, ind, objxy, likelihood, I, weights, seed,
                                   Nparticles::Int32, countOnes::Int32, IszY::Int32, Nfr::Int32, k::Int32, max_size::Int32)
    @inbounds begin
        arrayX[i] = xj[i]
        arrayY[i] = yj[i]
        weights[i] = 1.0f0 / Float32(Nparticles)
        s = lcg(seed[i])
        u = abs(s / Float32(M))
        s = lcg(s)
        v = abs(s / Float32(M))
        arrayX[i] += 1.0f0 + 5.0f0 * (sqrt(-2.0f0 * log(u)) * cos(2.0f0 * PI * v))
        s = lcg(s)
        u = abs(s / Float32(M))
        s = lcg(s)
        v = abs(s / Float32(M))
        seed[i] = s
        arrayY[i] += -2.0f0 + 2.0f0 * (sqrt(-2.0f0 * log(u)) * cos(2.0f0 * PI * v))

        base = (i - 1) * countOnes
        for y in Int32(0):(countOnes - Int32(1))
            # rnd_iX is iX either way: the original's `iX++` is a post-increment
            rnd_iX = unsafe_trunc(Int32, arrayX[i])
            rnd_iY = unsafe_trunc(Int32, arrayY[i])
            indX = rnd_iX + objxy[y * 2 + 2]
            indY = rnd_iY + objxy[y * 2 + 1]
            idx = abs(indX * IszY * Nfr + indY * Nfr + k)
            ind[base + y + 1] = idx >= max_size ? Int32(0) : idx
        end
        likelihoodSum = 0.0f0
        for x in Int32(0):(countOnes - Int32(1))
            p = Int32(I[ind[base + x + 1] + 1])
            likelihoodSum += ((p - Int32(100)) * (p - Int32(100)) - (p - Int32(228)) * (p - Int32(228))) / 50.0f0
        end
        likelihood[i] = likelihoodSum / countOnes - SCALE_FACTOR
        weights[i] = weights[i] * exp(likelihood[i])
    end
    return nothing
end

# The original reduces the weights of each 256-thread block in __shared__
# memory (tree order) inside kernel_likelihood. Without block-shared memory
# one work item per block sums its block's weights in order in a separate
# launch. The original has no check on the result (it writes output.txt).
@inline function kernel_block_sum(b, weights, partial_sums, Nparticles::Int32)
    lo = (b - 1) * BLOCK_SIZE
    s = 0.0f0
    for j in (lo + 1):min(lo + BLOCK_SIZE, Int(Nparticles))
        @inbounds s += weights[j]
    end
    @inbounds partial_sums[b] = s
    return nothing
end

@inline function kernel_sum(_, partial_sums, Nparticles::Int32)
    num_blocks = (Nparticles + Int32(BLOCK_SIZE - 1)) ÷ Int32(BLOCK_SIZE)
    s = 0.0f0
    for x in Int32(1):num_blocks
        @inbounds s += partial_sums[x]
    end
    @inbounds partial_sums[1] = s
    return nothing
end

# kernel_normalize_weights of the original lets thread 0 of block 0 build
# the CDF and u[0] while other blocks are still normalizing their weights
# and already reading u[0] (a race across blocks). Here it is three
# launches: normalize, then one item for the CDF and u1, then u.
@inline function kernel_normalize(i, weights, partial_sums)
    @inbounds weights[i] = weights[i] / partial_sums[1]
    return nothing
end

@inline function kernel_cdf(_, weights, CDF, u1, seed, Nparticles::Int32)
    @inbounds begin
        CDF[1] = weights[1]
        for x in Int32(2):Nparticles
            CDF[x] = weights[x] + CDF[x - 1]
        end
        s = lcg(seed[1])
        p = abs(s / Float32(M))
        s = lcg(s)
        q = abs(s / Float32(M))
        seed[1] = s
        u1[1] = (1.0f0 / Float32(Nparticles)) * (sqrt(-2.0f0 * log(p)) * cos(2.0f0 * PI * q))
    end
    return nothing
end

@inline function kernel_u(i, u, u1, Nparticles::Int32)
    @inbounds u[i] = u1[1] + Int32(i - 1) / Float32(Nparticles)
    return nothing
end

@inline function kernel_find_index(i, arrayX, arrayY, CDF, u, xj, yj, Nparticles::Int32)
    index = Int32(-1)
    @inbounds ui = u[i]
    for x in Int32(1):Nparticles
        if @inbounds CDF[x] >= ui
            index = x
            break
        end
    end
    index == Int32(-1) && (index = Nparticles)
    @inbounds xj[i] = arrayX[index]
    @inbounds yj[i] = arrayY[index]
    return nothing
end

function particleFilter(I, IszX, IszY, Nfr, seed, Nparticles; quiet = false)
    max_size = IszX * IszY * Nfr
    xe = roundFloat(Float32(IszY / 2.0))
    ye = roundFloat(Float32(IszX / 2.0))

    radius = 5
    diameter = radius * 2 - 1
    disk = zeros(Int32, diameter * diameter)
    strelDisk(disk, radius)
    countOnes = count(==(1), disk)
    objxy = zeros(Int32, countOnes * 2)
    getneighbors(disk, countOnes, objxy, radius)

    weights = fill(1 / Float32(Nparticles), Nparticles)
    xj = fill(xe, Nparticles)
    yj = fill(ye, Nparticles)

    start = time_ns()
    num_blocks = cld(Nparticles, BLOCK_SIZE)
    likelihood_GPU = JACC.zeros(Float32, Nparticles + 1)
    arrayX_GPU = JACC.zeros(Float32, Nparticles)
    arrayY_GPU = JACC.zeros(Float32, Nparticles)
    xj_GPU = JACC.array(xj)
    yj_GPU = JACC.array(yj)
    CDF_GPU = JACC.zeros(Float32, Nparticles)
    u_GPU = JACC.zeros(Float32, Nparticles)
    u1_GPU = JACC.zeros(Float32, 1)
    ind_GPU = JACC.zeros(Int32, countOnes * Nparticles)
    weights_GPU = JACC.array(weights)
    I_GPU = JACC.array(I)
    seed_GPU = JACC.array(seed)
    partial_sums_GPU = JACC.zeros(Float32, Nparticles + 1)
    objxy_GPU = JACC.array(objxy)
    n = Int32(Nparticles)

    ktime = elapsed_ns() do
        for k in 1:(Nfr - 1)
            JACC.parallel_for(range = Nparticles, f = kernel_likelihood,
                              args = (arrayX_GPU, arrayY_GPU, xj_GPU, yj_GPU, ind_GPU, objxy_GPU, likelihood_GPU,
                                      I_GPU, weights_GPU, seed_GPU, n, Int32(countOnes), Int32(IszY), Int32(Nfr),
                                      Int32(k), Int32(max_size)),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
            JACC.parallel_for(range = num_blocks, f = kernel_block_sum, args = (weights_GPU, partial_sums_GPU, n),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = 1, f = kernel_sum, args = (partial_sums_GPU, n), sync = false, shmem_size = 0)
            JACC.parallel_for(range = Nparticles, f = kernel_normalize, args = (weights_GPU, partial_sums_GPU),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
            JACC.parallel_for(range = 1, f = kernel_cdf, args = (weights_GPU, CDF_GPU, u1_GPU, seed_GPU, n),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = Nparticles, f = kernel_u, args = (u_GPU, u1_GPU, n),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
            JACC.parallel_for(range = Nparticles, f = kernel_find_index,
                              args = (arrayX_GPU, arrayY_GPU, CDF_GPU, u_GPU, xj_GPU, yj_GPU, n),
                              sync = false, threads = BLOCK_SIZE, shmem_size = 0)
        end
    end
    quiet || @printf("Average execution time of kernels: %f (s)\n", ktime * 1e-9 / (Nfr - 1))

    arrayX = Array(arrayX_GPU)
    arrayY = Array(arrayY_GPU)
    weights = Array(weights_GPU)
    foreach(finalize, (likelihood_GPU, arrayX_GPU, arrayY_GPU, xj_GPU, yj_GPU, CDF_GPU, partial_sums_GPU,
                       objxy_GPU, u_GPU, u1_GPU, ind_GPU, seed_GPU, weights_GPU, I_GPU))
    time = time_ns() - start
    quiet && return 0
    @printf("Device offloading time: %f (s)\n", time * 1e-9)

    xe = 0.0f0
    ye = 0.0f0
    for x in 1:Nparticles
        xe += arrayX[x] * weights[x]
        ye += arrayY[x] * weights[x]
    end
    distance = Float32(sqrt(Float64(Float32(xe - Int32(roundFloat(Float32(IszY / 2.0)))))^2 +
                            Float64(Float32(ye - Int32(roundFloat(Float32(IszX / 2.0)))))^2))
    cf(x) = isfinite(x) ? @sprintf("%f", x) : lowercase(string(x))  # glibc prints nan, inf
    open("output.txt", "w") do fid
        println(fid, "XE: ", cf(xe))
        println(fid, "YE: ", cf(ye))
        println(fid, "distance: ", cf(distance))
    end
    return 0
end

function main(args)
    usage = "./main -x <dimX> -y <dimY> -z <Nfr> -np <Nparticles>"
    if length(args) != 8 || args[1] != "-x" || args[3] != "-y" || args[5] != "-z" || args[7] != "-np"
        println(usage)
        return
    end
    IszX, IszY, Nfr, Nparticles = (something(tryparse(Int, args[k]), 0) for k in (2, 4, 6, 8))
    for (v, msg) in ((IszX, "dimX must be > 0"), (IszY, "dimY must be > 0"),
                     (Nfr, "number of frames must be > 0"), (Nparticles, "Number of particles must be > 0"))
        v <= 0 && (println(msg); return)
    end

    seed = Int32[i for i in 1:Nparticles]
    I = zeros(UInt8, IszX * IszY * Nfr)
    start = time_ns()
    videoSequence(I, IszX, IszY, Nfr, seed)
    stop = time_ns()

    # JIT warm-up with a small call (the timed region allocates and copies too)
    particleFilter(I, IszX, IszY, min(Nfr, 2), copy(seed), min(Nparticles, BLOCK_SIZE); quiet = true)

    particleFilter(I, IszX, IszY, Nfr, seed, Nparticles)
    finish = time_ns()
    @printf("VIDEO SEQUENCE TOOK %f (s)\n", (stop - start) * 1e-9)
    @printf("PARTICLE FILTER TOOK %f (s)\n", (finish - stop) * 1e-9)
end

main(ARGS)
