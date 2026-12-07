# aidw: adaptive inverse distance weighting interpolation.
# Ported from aidw-cuda. Usage: julia --project=../jacc-common main.jl <pts> <check> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const a1 = 1.5f0
const a2 = 2.0f0
const a3 = 2.5f0
const a4 = 3.0f0
const a5 = 3.5f0
const R_min = 0.0f0
const R_max = 2.0f0
const BLOCK_SIZE = 256
# accuracy of 1e-1f is not met with the fast math option across compilers
const EPS = 1.0f0

# Adaptive power parameter (half of it), shared by the kernels and the reference.
@inline function half_alpha(r_obs, r_exp)
    R_S0 = r_obs / r_exp  # The nearest neighbor statistic
    u_R = 0.0f0
    if R_S0 >= R_min
        u_R = 0.5f0 - 0.5f0 * cos(3.1415926f0 / R_max * (R_S0 - R_min))
    end
    R_S0 >= R_max && (u_R = 1.0f0)
    alpha = 0.0f0
    (u_R >= 0.0f0 && u_R <= 0.1f0) && (alpha = a1)
    (u_R > 0.1f0 && u_R <= 0.3f0) && (alpha = a1 * (1.0f0 - 5.0f0 * (u_R - 0.1f0)) + a2 * 5.0f0 * (u_R - 0.1f0))
    (u_R > 0.3f0 && u_R <= 0.5f0) && (alpha = a3 * 5.0f0 * (u_R - 0.3f0) + a1 * (1.0f0 - 5.0f0 * (u_R - 0.3f0)))
    (u_R > 0.5f0 && u_R <= 0.7f0) && (alpha = a3 * (1.0f0 - 5.0f0 * (u_R - 0.5f0)) + a4 * 5.0f0 * (u_R - 0.5f0))
    (u_R > 0.7f0 && u_R <= 0.9f0) && (alpha = a5 * 5.0f0 * (u_R - 0.7f0) + a4 * (1.0f0 - 5.0f0 * (u_R - 0.7f0)))
    (u_R > 0.9f0 && u_R <= 1.0f0) && (alpha = a5)
    return alpha * 0.5f0
end

# Both CUDA kernels compute the same sums in the same order; the tiled one
# stages BLOCK_SIZE data points at a time in shared memory. Without block
# cooperation the tiled kernel reads them from global memory (all work
# items of a warp read the same address), so both launch this kernel.
# -use_fast_math: @fastmath on the whole kernel.
@inline function AIDW_Kernel(tid, dx, dy, dz, dnum::Int32, ix, iy, iz, area::Float32, avg_dist)
    @fastmath begin
        @inbounds r_obs = avg_dist[tid]
        r_exp = 0.5f0 / sqrt(Float32(dnum) / area)
        alpha = half_alpha(r_obs, r_exp)
        @inbounds six_t = ix[tid]
        @inbounds siy_t = iy[tid]
        sum_up = 0.0f0
        sum_dn = 0.0f0
        for j in Int32(1):dnum
            @inbounds six_s = six_t - dx[j]
            @inbounds siy_s = siy_t - dy[j]
            dist = muladd(six_s, six_s, siy_s * siy_s)
            t = 1.0f0 / dist^alpha
            sum_dn += t
            @inbounds sum_up = muladd(t, dz[j], sum_up)
        end
        @inbounds iz[tid] = sum_up / sum_dn
    end
    return nothing
end

const AIDW_Kernel_Tiled = AIDW_Kernel

# reference.h (an OpenMP loop in the -fopenmp host build)
function reference(dx, dy, dz, dnum, ix, iy, iz, inum, area, avg_dist)
    Threads.@threads for tid in 1:inum
        r_exp = 1.0f0 / (2.0f0 * sqrt(Float32(dnum) / area))
        alpha = half_alpha(avg_dist[tid], r_exp)
        s = 0.0f0
        z = 0.0f0
        for j in 1:dnum
            dist = (ix[tid] - dx[j]) * (ix[tid] - dx[j]) + (iy[tid] - dy[j]) * (iy[tid] - dy[j])
            t = 1.0f0 / dist^alpha
            s += t
            z += dz[j] * t
        end
        iz[tid] = z / s
    end
end

function verify(gold, test, len, eps)
    for i in 1:len
        if abs(gold[i] - test[i]) > eps
            @printf("%d %f %f\n", i - 1, gold[i], test[i])
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <pts> <check> <iterations>\n", PROGRAM_FILE)
        @printf("pts: number of points (unit: 1K)\n")
        @printf("check: enable verification when the value is 1\n")
        exit(1)
    end
    numk, check, iterations = parse.(Int32, args)
    dnum = numk * Int32(1024)
    inum = dnum

    width, height = 2000.0f0, 2000.0f0
    area = width * height

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    dx = zeros(Float32, dnum); dy = zeros(Float32, dnum); dz = zeros(Float32, dnum)
    ix = zeros(Float32, inum); iy = zeros(Float32, inum)
    avg_dist = zeros(Float32, dnum)
    h_iz = zeros(Float32, inum)
    for i in 1:dnum
        dx[i] = crand(g) / rmax * 1000
        dy[i] = crand(g) / rmax * 1000
        dz[i] = crand(g) / rmax * 1000
    end
    for i in 1:inum
        ix[i] = crand(g) / rmax * 1000
        iy[i] = crand(g) / rmax * 1000
    end
    for i in 1:dnum
        avg_dist[i] = crand(g) / rmax * 3
    end

    @printf("Size = : %d K \n", numk)
    @printf("dnum = : %d\ninum = : %d\n", dnum, inum)

    if check != 0
        @printf("Verification enabled\n")
        reference(dx, dy, dz, dnum, ix, iy, h_iz, inum, area, avg_dist)
    else
        @printf("Verification disabled\n")
    end

    d_dx, d_dy, d_dz = JACC.array(dx), JACC.array(dy), JACC.array(dz)
    d_avg_dist = JACC.array(avg_dist)
    d_ix, d_iy = JACC.array(ix), JACC.array(iy)
    d_iz = JACC.zeros(Float32, inum)
    a = (d_dx, d_dy, d_dz, dnum, d_ix, d_iy, d_iz, area, d_avg_dist)

    JACC.parallel_for(range = inum, f = AIDW_Kernel, args = a, threads = BLOCK_SIZE, shmem_size = 0)
    if check != 0
        ok = verify(Array(d_iz), h_iz, inum, EPS)
        @printf("%s\n", ok ? "PASS" : "FAIL")
    end

    JACC.parallel_for(range = inum, f = AIDW_Kernel_Tiled, args = a, threads = BLOCK_SIZE, shmem_size = 0)
    if check != 0
        ok = verify(Array(d_iz), h_iz, inum, EPS)
        @printf("%s\n", ok ? "PASS" : "FAIL")
    end

    time = elapsed_ns() do
        for _ in 1:iterations
            JACC.parallel_for(range = inum, f = AIDW_Kernel, args = a, sync = false,
                              threads = BLOCK_SIZE, shmem_size = 0)
        end
    end
    @printf("Average execution time of AIDW_Kernel       %f (s)\n", (time * 1.0f-9) / iterations)

    time = elapsed_ns() do
        for _ in 1:iterations
            JACC.parallel_for(range = inum, f = AIDW_Kernel_Tiled, args = a, sync = false,
                              threads = BLOCK_SIZE, shmem_size = 0)
        end
    end
    @printf("Average execution time of AIDW_Kernel_Tiled %f (s)\n", (time * 1.0f-9) / iterations)
end

main(ARGS)
