# Ported from gmm-cuda: EM clustering with a Gaussian mixture model.
# Usage: main.jl num_clusters infile outfile [target_num_clusters]
# gmm-omp lacks the CPU-reference verification that gmm-cuda prints, so this
# follows gmm-cuda. Kernels whose blocks reduce in shared memory (estep2,
# mstep_N, mstep_means, mstep_covariance2, seed_clusters) keep CUDA's
# 256-item groups, the butterfly parallelSum and its order (JACC.shared).
# constants_kernel (one thread inverts each matrix) is one work item per
# cluster on global memory; estep1's grid-stride loop is one work item per
# (cluster, event).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const PI = 3.1415926535897931f0
const COVARIANCE_DYNAMIC_RANGE = 1E6
const NUM_BLOCKS = Int32(24)
const NT = Int32(256)          # NUM_THREADS_ESTEP == NUM_THREADS_MSTEP
const NUM_DIMENSIONS = 24
const NCPB = Int32(6)          # NUM_CLUSTERS_PER_BLOCK
const MAX_ITERS = 200
const MIN_ITERS = 1

logf(x::Float32) = ccall((:logf, "libm.so.6"), Float32, (Float32,), x)
expf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)
log10f(x::Float32) = ccall((:log10f, "libm.so.6"), Float32, (Float32,), x)
@inline fmaxf(a, b) = isnan(a) ? b : (isnan(b) ? a : max(a, b))

struct Clusters{A}
    N::A
    pi::A
    constant::A
    avgvar::A
    means::A
    R::A
    Rinv::A
    memberships::A
end

function setup_cluster(M, E, D)
    f(n) = zeros(Float32, n)
    Clusters(f(M), f(M), f(M), f(M), f(M * D), f(M * D * D), f(M * D * D), f(E * M))
end

function setup_cluster_device(M, E, D)
    f(n) = JACC.array(Float32, n)
    Clusters(f(M), f(M), f(M), f(M), f(M * D), f(M * D * D), f(M * D * D),
             f(E * (M + NUM_CLUSTERS_PER_BLOCK_INT - M % NUM_CLUSTERS_PER_BLOCK_INT)))
end
const NUM_CLUSTERS_PER_BLOCK_INT = 6

############################ device kernels ############################

# Matrix inversion of gaussian_kernel.cu's invert() (also cpu_reference.h's
# invert_cpu_natural_log: same float code); data[off+1 .. off+n*n].
Base.@propagate_inbounds function invert_nat!(data, off, n, logfn)
    maxsize = n
    log_determinant = 0.0f0
    if n == 1
        log_determinant = logfn(data[off+1])
        data[off+1] = 1.0f0 / data[off+1]
    else
        for i in 1:n-1
            data[off+i+1] /= data[off+1]
        end
        for i in 1:n-1
            for j in i:n-1
                sum = 0.0f0
                for k in 0:i-1
                    sum += data[off+j*maxsize+k+1] * data[off+k*maxsize+i+1]
                end
                data[off+j*maxsize+i+1] -= sum
            end
            i == n - 1 && continue
            for j in i+1:n-1
                sum = 0.0f0
                for k in 0:i-1
                    sum += data[off+i*maxsize+k+1] * data[off+k*maxsize+j+1]
                end
                data[off+i*maxsize+j+1] = (data[off+i*maxsize+j+1] - sum) / data[off+i*maxsize+i+1]
            end
        end
        for i in 0:n-1
            log_determinant += logfn(abs(data[off+i*n+i+1]))
        end
        for i in 0:n-1, j in i:n-1   # invert L
            x = 1.0f0
            if i != j
                x = 0.0f0
                for k in i:j-1
                    x -= data[off+j*maxsize+k+1] * data[off+k*maxsize+i+1]
                end
            end
            data[off+j*maxsize+i+1] = x / data[off+j*maxsize+j+1]
        end
        for i in 0:n-1, j in i:n-1   # invert U
            i == j && continue
            sum = 0.0f0
            for k in i:j-1
                sum += data[off+k*maxsize+j+1] * ((i == k) ? 1.0f0 : data[off+i*maxsize+k+1])
            end
            data[off+i*maxsize+j+1] = -sum
        end
        for i in 0:n-1, j in 0:n-1   # final inversion
            sum = 0.0f0
            for k in max(i, j):n-1
                sum += ((j == k) ? 1.0f0 : data[off+j*maxsize+k+1]) * data[off+k*maxsize+i+1]
            end
            data[off+j*maxsize+i+1] = sum
        end
    end
    return log_determinant
end

# butterfly parallelSum over sh[base+1 .. base+256], as in CUDA (with its barriers)
@inline function parallel_sum(sh, base, tid)
    JACC.sync_workgroup()
    bit = NT >> 1
    while bit > 0
        @inbounds t = sh[base+tid+1] + sh[base+(tid ⊻ bit)+1]
        JACC.sync_workgroup()
        @inbounds sh[base+tid+1] = t
        JACC.sync_workgroup()
        bit >>= 1
    end
    return @inbounds sh[base+tid+1]
end

# seed_clusters_kernel<<<1, 256>>>
function seed_kernel(i, fcs, means, R, pi, N, avgvar, D::Int32, M::Int32, E::Int32)
    sh = shared_inline(SharedZeros{Float32,2 * NUM_DIMENSIONS + 2}())
    tid = (i - 1) % Int32
    # sh: smeans[0:23], variances[24:47], avgvar 48, total_variance 49
    @inbounds begin
        if tid < D
            sh[tid+1] = 0.0f0
            for k in Int32(0):E-Int32(1)
                sh[tid+1] += fcs[k*D+tid+1]
            end
            sh[tid+1] /= Float32(E)
        end
        JACC.sync_workgroup()
        if tid < D
            v = 0.0f0
            sh[24+tid+1] = 0.0f0
            for k in Int32(0):E-Int32(1)
                sh[24+tid+1] += fcs[k*D+tid+1] * fcs[k*D+tid+1]
            end
            sh[24+tid+1] /= Float32(E)
            sh[24+tid+1] -= sh[tid+1] * sh[tid+1]
        end
        JACC.sync_workgroup()
        if tid == 0
            sh[50] = 0.0f0
            for k in Int32(0):D-Int32(1)
                sh[50] += sh[24+k+1]
            end
            sh[49] = sh[50] / Float32(D)
        end
        JACC.sync_workgroup()
        seed = M > 1 ? (Float32(E) - 1.0f0) / (Float32(M) - 1.0f0) : 0.0f0
        nel = D * D
        for c in Int32(0):M-Int32(1)
            if tid < D
                means[c*D+tid+1] = fcs[unsafe_trunc(Int32, Float32(c) * seed)*D+tid+1]
            end
            k = tid
            while k < nel
                row = k ÷ D
                col = k % D
                R[c*nel+k+1] = row == col ? 1.0f0 : 0.0f0
                k += NT
            end
            if tid == 0
                pi[c+1] = 1.0f0 / Float32(M)
                N[c+1] = Float32(E) / Float32(M)
                avgvar[c+1] = Float32(Float64(sh[49]) / COVARIANCE_DYNAMIC_RANGE)
            end
        end
    end
    return nothing
end

# constants_kernel<<<M, 256>>>: one work item per cluster
function constants_kernel(i, R, Rinv, constant, N, pi, D::Int32, M::Int32)
    c = (i - 1) % Int32
    nel = D * D
    off = c * nel
    @inbounds begin
        for k in 1:nel
            Rinv[off+k] = R[off+k]
        end
        log_determinant = invert_nat!(Rinv, off, D, log)
        constant[c+1] = Float32(-D) * 0.5f0 * log(2.0f0 * PI) - 0.5f0 * log_determinant
        # block 0's pi update, done per cluster: same serial sum
        sum = 0.0f0
        for k in 1:M
            sum += N[k]
        end
        pi[c+1] = N[c+1] < 0.5f0 ? Float32(1e-10) : N[c+1] / sum
    end
    return nothing
end

# estep1<<<(M, 24), 256>>>: one work item per (cluster, event)
function estep1_kernel(i, data, means, Rinv, pi, constant, memberships, D::Int32, E::Int32)
    idx = (i - 1) % Int32
    c = idx ÷ E
    event = idx % E
    @inbounds begin
        like = 0.0f0
        for a in Int32(0):D-Int32(1)
            for b in Int32(0):D-Int32(1)
                like += (data[a*E+event+1] - means[c*D+a+1]) * (data[b*E+event+1] - means[c*D+b+1]) *
                        Rinv[c*D*D+a*D+b+1]
            end
        end
        memberships[c*E+event+1] = -0.5f0 * like + constant[c+1] + log(pi[c+1])
    end
    return nothing
end

# estep2<<<24, 256>>>
function estep2_kernel(i, memberships, likelihood, M::Int32, E::Int32)
    sh = shared_inline(SharedZeros{Float32,256}())
    idx = (i - 1) % Int32
    blk = idx ÷ NT
    tid = idx % NT
    ppb = E ÷ NUM_BLOCKS
    ppb = ppb - ppb % Int32(16)
    start_index = blk * ppb + tid
    end_index = blk == NUM_BLOCKS - Int32(1) ? E : (blk + Int32(1)) * ppb
    thread_likelihood = 0.0f0
    @inbounds begin
        sh[tid+1] = 0.0f0
        pixel = start_index
        while pixel < end_index
            max_likelihood = memberships[pixel+1]
            for c in Int32(1):M-Int32(1)
                max_likelihood = fmaxf(max_likelihood, memberships[c*E+pixel+1])
            end
            denominator_sum = 0.0f0
            for c in Int32(0):M-Int32(1)
                denominator_sum += exp(memberships[c*E+pixel+1] - max_likelihood)
            end
            denominator_sum = max_likelihood + log(denominator_sum)
            thread_likelihood += denominator_sum
            for c in Int32(0):M-Int32(1)
                memberships[c*E+pixel+1] = exp(memberships[c*E+pixel+1] - denominator_sum)
            end
            pixel += NT
        end
        sh[tid+1] = thread_likelihood
        JACC.sync_workgroup()
        t = parallel_sum(sh, Int32(0), tid)
        tid == 0 && (likelihood[blk+1] = t)
    end
    return nothing
end

# mstep_means<<<(M, D), 256>>>
function mstep_means_kernel(i, fcs, memberships, means, D::Int32, E::Int32)
    sh = shared_inline(SharedZeros{Float32,256}())
    idx = (i - 1) % Int32
    blk = idx ÷ NT
    tid = idx % NT
    c = blk ÷ D
    d = blk % D
    s = 0.0f0
    @inbounds begin
        event = tid
        while event < E
            s += fcs[d*E+event+1] * memberships[c*E+event+1]
            event += NT
        end
        sh[tid+1] = s
        JACC.sync_workgroup()
        s = parallel_sum(sh, Int32(0), tid)
        tid == 0 && (means[c*D+d+1] = s)
    end
    return nothing
end

# mstep_N<<<M, 256>>>
function mstep_N_kernel(i, memberships, N, pi, E::Int32)
    sh = shared_inline(SharedZeros{Float32,256}())
    idx = (i - 1) % Int32
    c = idx ÷ NT
    tid = idx % NT
    s = 0.0f0
    @inbounds begin
        event = tid
        while event < E
            s += memberships[c*E+event+1]
            event += NT
        end
        sh[tid+1] = s
        JACC.sync_workgroup()
        s = parallel_sum(sh, Int32(0), tid)
        if tid == 0
            N[c+1] = s
            pi[c+1] = s
        end
    end
    return nothing
end

@inline function compute_row_col(n, by)
    k = Int32(0)
    for r in Int32(0):n-Int32(1)
        for c in Int32(0):r
            k == by && return (r, c)
            k += Int32(1)
        end
    end
    return (Int32(0), Int32(0))
end

@inline function mean_or_zero(means, cc, M, D, j)
    return cc < M ? (@inbounds means[cc*D+j+1]) : 0.0f0
end

# mstep_covariance2<<<(ceil(M/6), D(D+1)/2), 256>>>
function mstep_cov2_kernel(i, fcs, memberships, means, R, avgvar, D::Int32, M::Int32, E::Int32, gx::Int32)
    sh = shared_inline(SharedZeros{Float32,256 * 6}())
    idx = (i - 1) % Int32
    blk = idx ÷ NT
    tid = idx % NT
    bx = blk % gx
    by = blk ÷ gx
    row, col = compute_row_col(D, by)
    c1 = bx * NCPB
    # means_row/means_col: CUDA leaves entries past num_clusters unset (unused sums)
    mr1 = mean_or_zero(means, c1, M, D, row); mc1 = mean_or_zero(means, c1, M, D, col)
    mr2 = mean_or_zero(means, c1 + Int32(1), M, D, row); mc2 = mean_or_zero(means, c1 + Int32(1), M, D, col)
    mr3 = mean_or_zero(means, c1 + Int32(2), M, D, row); mc3 = mean_or_zero(means, c1 + Int32(2), M, D, col)
    mr4 = mean_or_zero(means, c1 + Int32(3), M, D, row); mc4 = mean_or_zero(means, c1 + Int32(3), M, D, col)
    mr5 = mean_or_zero(means, c1 + Int32(4), M, D, row); mc5 = mean_or_zero(means, c1 + Int32(4), M, D, col)
    mr6 = mean_or_zero(means, c1 + Int32(5), M, D, row); mc6 = mean_or_zero(means, c1 + Int32(5), M, D, col)
    s1 = s2 = s3 = s4 = s5 = s6 = 0.0f0
    @inbounds begin
        event = tid
        while event < E
            val1 = fcs[row*E+event+1]
            val2 = fcs[col*E+event+1]
            s1 += (val1 - mr1) * (val2 - mc1) * memberships[c1*E+event+1]
            s2 += (val1 - mr2) * (val2 - mc2) * memberships[(c1+Int32(1))*E+event+1]
            s3 += (val1 - mr3) * (val2 - mc3) * memberships[(c1+Int32(2))*E+event+1]
            s4 += (val1 - mr4) * (val2 - mc4) * memberships[(c1+Int32(3))*E+event+1]
            s5 += (val1 - mr5) * (val2 - mc5) * memberships[(c1+Int32(4))*E+event+1]
            s6 += (val1 - mr6) * (val2 - mc6) * memberships[(c1+Int32(5))*E+event+1]
            event += NT
        end
        sh[0*NT+tid+1] = s1
        sh[1*NT+tid+1] = s2
        sh[2*NT+tid+1] = s3
        sh[3*NT+tid+1] = s4
        sh[4*NT+tid+1] = s5
        sh[5*NT+tid+1] = s6
        JACC.sync_workgroup()
        for c in Int32(0):NCPB-Int32(1)
            v = parallel_sum(sh, c * NT, tid)
            sh[c*NT+tid+1] = v
            JACC.sync_workgroup()
        end
        if tid == 0
            c = Int32(0)
            while c < NCPB && c + c1 < M
                offset = (c + c1) * D * D
                v = sh[c*NT+1]
                R[offset+row*D+col+1] = v
                R[offset+col*D+row+1] = v
                if row == col
                    R[offset+row*D+col+1] += avgvar[c+c1+1]
                end
                c += Int32(1)
            end
        end
    end
    return nothing
end

############################ host helpers (cluster.cu) ############################

# invert_cpu: log10 determinant; the U and final steps sum in double as in C
function invert_cpu!(data, off, n)
    maxsize = n
    log_determinant = 0.0f0
    if n == 1
        log_determinant = logf(data[off+1])
        data[off+1] = Float32(1.0 / data[off+1])
    elseif n >= 2
        for i in 1:n-1
            data[off+i+1] /= data[off+1]
        end
        for i in 1:n-1
            for j in i:n-1
                sum = 0.0f0
                for k in 0:i-1
                    sum += data[off+j*maxsize+k+1] * data[off+k*maxsize+i+1]
                end
                data[off+j*maxsize+i+1] -= sum
            end
            i == n - 1 && continue
            for j in i+1:n-1
                sum = 0.0f0
                for k in 0:i-1
                    sum += data[off+i*maxsize+k+1] * data[off+k*maxsize+j+1]
                end
                data[off+i*maxsize+j+1] = (data[off+i*maxsize+j+1] - sum) / data[off+i*maxsize+i+1]
            end
        end
        for i in 0:n-1
            log_determinant += log10f(abs(data[off+i*n+i+1]))
        end
        for i in 0:n-1, j in i:n-1
            x = 1.0f0
            if i != j
                x = 0.0f0
                for k in i:j-1
                    x -= data[off+j*maxsize+k+1] * data[off+k*maxsize+i+1]
                end
            end
            data[off+j*maxsize+i+1] = x / data[off+j*maxsize+j+1]
        end
        for i in 0:n-1, j in i:n-1
            i == j && continue
            sum = 0.0f0
            for k in i:j-1
                sum = Float32(Float64(sum) + Float64(data[off+k*maxsize+j+1]) * ((i == k) ? 1.0 : Float64(data[off+i*maxsize+k+1])))
            end
            data[off+i*maxsize+j+1] = -sum
        end
        for i in 0:n-1, j in 0:n-1
            sum = 0.0f0
            for k in max(i, j):n-1
                sum = Float32(Float64(sum) + ((j == k) ? 1.0 : Float64(data[off+j*maxsize+k+1])) * Float64(data[off+k*maxsize+i+1]))
            end
            data[off+j*maxsize+i+1] = sum
        end
    end
    return log_determinant
end

function write_cluster(f, cl, c, D)
    @printf(f, "Probability: %f\n", cl.pi[c+1])
    @printf(f, "N: %f\n", cl.N[c+1])
    print(f, "Means: ")
    for i in 0:D-1
        @printf(f, "%f ", cl.means[c*D+i+1])
    end
    print(f, "\n")
    print(f, "\nR Matrix:\n")
    for i in 0:D-1
        for j in 0:D-1
            @printf(f, "%f ", cl.R[c*D*D+i*D+j+1])
        end
        print(f, "\n")
    end
end

function add_clusters!(cl, c1, c2, tc, D)
    wt1 = cl.N[c1+1] / (cl.N[c1+1] + cl.N[c2+1])
    wt2 = 1.0f0 - wt1
    for i in 0:D-1
        tc.means[i+1] = wt1 * cl.means[c1*D+i+1] + wt2 * cl.means[c2*D+i+1]
    end
    for i in 0:D-1, j in i:D-1
        tc.R[i*D+j+1] = ((tc.means[i+1] - cl.means[c1*D+i+1]) * (tc.means[j+1] - cl.means[c1*D+j+1]) +
                         cl.R[c1*D*D+i*D+j+1]) * wt1
        tc.R[i*D+j+1] += ((tc.means[i+1] - cl.means[c2*D+i+1]) * (tc.means[j+1] - cl.means[c2*D+j+1]) +
                          cl.R[c2*D*D+i*D+j+1]) * wt2
        tc.R[j*D+i+1] = tc.R[i*D+j+1]
    end
    tc.pi[1] = cl.pi[c1+1] + cl.pi[c2+1]
    tc.N[1] = cl.N[c1+1] + cl.N[c2+1]
    copyto!(tc.Rinv, 1, tc.R, 1, D * D)
    log_determinant = invert_cpu!(tc.Rinv, 0, D)
    tc.constant[1] = Float32(-D) * 0.5f0 * logf(2.0f0 * PI) - 0.5f0 * log_determinant
    tc.avgvar[1] = cl.avgvar[1]
end

function copy_cluster!(dest, cd, src, cs, D)
    dest.N[cd+1] = src.N[cs+1]
    dest.pi[cd+1] = src.pi[cs+1]
    dest.constant[cd+1] = src.constant[cs+1]
    dest.avgvar[cd+1] = src.avgvar[cs+1]
    copyto!(dest.means, cd * D + 1, src.means, cs * D + 1, D)
    copyto!(dest.R, cd * D * D + 1, src.R, cs * D * D + 1, D * D)
    copyto!(dest.Rinv, cd * D * D + 1, src.Rinv, cs * D * D + 1, D * D)
end

function cluster_distance(cl, c1, c2, tc, D)
    add_clusters!(cl, c1, c2, tc, D)
    return cl.N[c1+1] * cl.constant[c1+1] + cl.N[c2+1] * cl.constant[c2+1] - tc.N[1] * tc.constant[1]
end

# eliminate empty clusters, then merge the closest pair (host GMM order reduction);
# returns num_clusters after the eliminations
function reduce_order!(io, cl, sc, num_clusters, D, verbose)
    for i in num_clusters-1:-1:0
        if cl.N[i+1] < 0.5
            for j in i:num_clusters-2
                copy_cluster!(cl, j, cl, j + 1, D)
            end
            num_clusters -= 1
        end
    end
    min_c1, min_c2 = 0, 1
    min_distance = 0.0f0
    for c1 in 0:num_clusters-1, c2 in c1+1:num_clusters-1
        distance = cluster_distance(cl, c1, c2, sc, D)
        if (c1 == 0 && c2 == 1) || distance < min_distance
            min_distance = distance
            min_c1, min_c2 = c1, c2
        end
    end
    verbose && @printf(io, "\nMinimum distance between (%d,%d). Combining clusters\n", min_c1, min_c2)
    add_clusters!(cl, min_c1, min_c2, sc, D)
    copy_cluster!(cl, min_c1, sc, 0, D)
    for i in min_c2:num_clusters-2
        copy_cluster!(cl, i, cl, i + 1, D)
    end
    return num_clusters
end

function save_clusters!(saved, cl, M, D, E)
    copyto!(saved.N, 1, cl.N, 1, M)
    copyto!(saved.pi, 1, cl.pi, 1, M)
    copyto!(saved.constant, 1, cl.constant, 1, M)
    copyto!(saved.avgvar, 1, cl.avgvar, 1, M)
    copyto!(saved.means, 1, cl.means, 1, M * D)
    copyto!(saved.R, 1, cl.R, 1, M * D * D)
    copyto!(saved.Rinv, 1, cl.Rinv, 1, M * D * D)
    copyto!(saved.memberships, 1, cl.memberships, 1, M * E)
end

rissanen_score(likelihood, M, D, E) =
    -likelihood + 0.5f0 * (Float32(M) * (1.0f0 + Float32(D) + 0.5f0 * (Float32(D) + 1.0f0) * Float32(D)) - 1.0f0) *
                  logf(Float32(E) * Float32(D))
epsilon_of(D, E) = (Float32(1 + D) + 0.5f0 * Float32(D + 1) * Float32(D)) * logf(Float32(E) * Float32(D)) * 0.001f0

############################ GPU driver (cluster.cu: cluster) ############################

function copy_from_device!(cl, dc, M, D)
    copyto!(cl.N, 1, dc.N, 1, M)
    copyto!(cl.pi, 1, dc.pi, 1, M)
    copyto!(cl.constant, 1, dc.constant, 1, M)
    copyto!(cl.avgvar, 1, dc.avgvar, 1, M)
    copyto!(cl.means, 1, dc.means, 1, M * D)
    copyto!(cl.R, 1, dc.R, 1, M * D * D)
    copyto!(cl.Rinv, 1, dc.Rinv, 1, M * D * D)
end

function copy_to_device!(dc, cl, M, D)
    copyto!(dc.N, 1, cl.N, 1, M)
    copyto!(dc.pi, 1, cl.pi, 1, M)
    copyto!(dc.constant, 1, cl.constant, 1, M)
    copyto!(dc.avgvar, 1, cl.avgvar, 1, M)
    copyto!(dc.means, 1, cl.means, 1, M * D)
    copyto!(dc.R, 1, cl.R, 1, M * D * D)
    copyto!(dc.Rinv, 1, cl.Rinv, 1, M * D * D)
end

function estep!(dc, d_dim, d_like, nc, D32, E32)
    JACC.parallel_for(range = nc * Int(E32), f = estep1_kernel,
                      args = (d_dim, dc.means, dc.Rinv, dc.pi, dc.constant, dc.memberships, D32, E32),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(NUM_BLOCKS) * 256, f = estep2_kernel,
                      args = (dc.memberships, d_like, Int32(nc), E32),
                      sync = false, threads = 256, shmem_size = 256 * 4)
end

function cluster(io, original_num_clusters, desired_num_clusters, D, E, fcs_by_event)
    stop_number = desired_num_clusters == 0 ? 1 : desired_num_clusters
    fcs_by_dim = Vector{Float32}(undef, E * D)
    for e in 0:E-1, d in 0:D-1
        if isnan(fcs_by_event[e*D+d+1])
            @printf(io, "Error: Found NaN value in input data. Exiting.\n")
            return nothing, 0
        end
        fcs_by_dim[d*E+e+1] = fcs_by_event[e*D+d+1]
    end
    @printf(io, "Number of events: %d\n", E)
    @printf(io, "Number of dimensions: %d\n\n", D)
    @printf(io, "Starting with %d cluster(s), will stop at %d cluster(s).\n", original_num_clusters, stop_number)

    M0 = original_num_clusters
    cl = setup_cluster(M0, E, D)
    saved = setup_cluster(M0, E, D)
    shared_likelihoods = zeros(Float32, NUM_BLOCKS)
    min_rissanen = floatmax(Float32)
    sc = setup_cluster(1, E, D)
    dc = setup_cluster_device(M0, E, D)
    d_event = JACC.array(fcs_by_event)
    d_dim = JACC.array(fcs_by_dim)
    D32, E32 = Int32(D), Int32(E)

    JACC.parallel_for(range = 256, f = seed_kernel,
                      args = (d_event, dc.means, dc.R, dc.pi, dc.N, dc.avgvar, D32, Int32(M0), E32),
                      sync = false, threads = 256, shmem_size = (2 * NUM_DIMENSIONS + 2) * 4)
    JACC.parallel_for(range = M0, f = constants_kernel,
                      args = (dc.R, dc.Rinv, dc.constant, dc.N, dc.pi, D32, Int32(M0)), sync = false, shmem_size = 0)
    copy_from_device!(cl, dc, M0, D)
    copy_to_device!(dc, cl, M0, D)

    epsilon = epsilon_of(D, E)
    @printf(io, "Gaussian.cu: epsilon = %f\n", epsilon)
    d_like = JACC.array(Float32, NUM_BLOCKS)
    ideal_num_clusters = M0
    likelihood = 0.0f0

    num_clusters = M0
    while num_clusters >= stop_number
        nc = num_clusters
        estep!(dc, d_dim, d_like, nc, D32, E32)
        copyto!(shared_likelihoods, d_like)
        likelihood = 0.0f0
        for k in 1:NUM_BLOCKS
            likelihood += shared_likelihoods[k]
        end
        change = epsilon * 2
        @printf(io, "Performing EM algorithm on %d clusters.\n", nc)
        iters = 0
        while iters < MIN_ITERS || (abs(change) > epsilon && iters < MAX_ITERS)
            old_likelihood = likelihood
            JACC.parallel_for(range = nc * 256, f = mstep_N_kernel, args = (dc.memberships, dc.N, dc.pi, E32),
                              sync = false, threads = 256, shmem_size = 256 * 4)
            copyto!(cl.N, 1, dc.N, 1, nc)
            JACC.parallel_for(range = nc * D * 256, f = mstep_means_kernel,
                              args = (d_dim, dc.memberships, dc.means, D32, E32),
                              sync = false, threads = 256, shmem_size = 256 * 4)
            copyto!(cl.means, 1, dc.means, 1, nc * D)
            for c in 0:nc-1, d in 0:D-1
                if cl.N[c+1] > 0.5f0
                    cl.means[c*D+d+1] /= cl.N[c+1]
                else
                    cl.means[c*D+d+1] = 0.0f0
                end
            end
            copyto!(dc.means, 1, cl.means, 1, nc * D)
            gx = cld(nc, NUM_CLUSTERS_PER_BLOCK_INT)
            JACC.parallel_for(range = gx * (D * (D + 1) ÷ 2) * 256, f = mstep_cov2_kernel,
                              args = (d_dim, dc.memberships, dc.means, dc.R, dc.avgvar, D32, Int32(nc), E32, Int32(gx)),
                              sync = false, threads = 256, shmem_size = 256 * 6 * 4)
            copyto!(cl.R, 1, dc.R, 1, nc * D * D)
            for c in 0:nc-1
                if cl.N[c+1] > 0.5f0
                    for d in 0:D*D-1
                        cl.R[c*D*D+d+1] /= cl.N[c+1]
                    end
                else
                    for i in 0:D-1, j in 0:D-1
                        cl.R[c*D*D+i*D+j+1] = i == j ? 1.0f0 : 0.0f0
                    end
                end
            end
            copyto!(dc.R, 1, cl.R, 1, nc * D * D)
            JACC.parallel_for(range = nc, f = constants_kernel,
                              args = (dc.R, dc.Rinv, dc.constant, dc.N, dc.pi, D32, Int32(nc)), sync = false, shmem_size = 0)
            copyto!(cl.constant, 1, dc.constant, 1, nc)
            estep!(dc, d_dim, d_like, nc, D32, E32)
            copyto!(shared_likelihoods, d_like)
            likelihood = 0.0f0
            for k in 1:NUM_BLOCKS
                likelihood += shared_likelihoods[k]
            end
            change = likelihood - old_likelihood
            iters += 1
        end
        copy_from_device!(cl, dc, nc, D)
        copyto!(cl.memberships, 1, dc.memberships, 1, E * nc)

        rissanen = rissanen_score(likelihood, nc, D, E)
        @printf(io, "\nLikelihood: %e\n", likelihood)
        @printf(io, "\nRissanen Score: %e\n", rissanen)
        if nc == M0 || (rissanen < min_rissanen && desired_num_clusters == 0) || nc == desired_num_clusters
            min_rissanen = rissanen
            ideal_num_clusters = nc
            save_clusters!(saved, cl, nc, D, E)
        end
        if num_clusters > stop_number
            num_clusters = reduce_order!(io, cl, sc, num_clusters, D, true)
            copy_to_device!(dc, cl, num_clusters, D)
        end
        num_clusters -= 1
    end
    @printf(io, "\nFinal rissanen Score was: %f, with %d clusters.\n", min_rissanen, ideal_num_clusters)
    return saved, ideal_num_clusters
end

############################ CPU reference (cpu_reference.h) ############################

function compute_constants_cpu!(cl, M, D)
    sum = 0.0f0
    for c in 1:M
        sum += cl.N[c]
    end
    for c in 0:M-1
        copyto!(cl.Rinv, c * D * D + 1, cl.R, c * D * D + 1, D * D)
        log_determinant = invert_nat!(cl.Rinv, c * D * D, D, logf)
        cl.constant[c+1] = Float32(-D) * 0.5f0 * logf(2.0f0 * PI) - 0.5f0 * log_determinant
        cl.pi[c+1] = cl.N[c+1] < 0.5f0 ? 1.0f-10 : cl.N[c+1] / sum
    end
end

function seed_clusters_cpu!(cl, fcs, D, M, E)
    means = zeros(Float32, D)
    variances = zeros(Float32, D)
    total_variance = 0.0f0
    for d in 0:D-1
        means[d+1] = 0.0f0
        for e in 0:E-1
            means[d+1] += fcs[e*D+d+1]
        end
        means[d+1] /= Float32(E)
    end
    for d in 0:D-1
        variances[d+1] = 0.0f0
        for e in 0:E-1
            value = fcs[e*D+d+1]
            variances[d+1] += value * value
        end
        variances[d+1] /= Float32(E)
        variances[d+1] -= means[d+1] * means[d+1]
        total_variance += variances[d+1]
    end
    avgvar = Float32(Float64(total_variance / Float32(D)) / COVARIANCE_DYNAMIC_RANGE)
    seed = M > 1 ? (Float32(E) - 1.0f0) / (Float32(M) - 1.0f0) : 0.0f0
    for c in 0:M-1
        for d in 0:D-1
            cl.means[c*D+d+1] = fcs[unsafe_trunc(Int32, Float32(c) * seed)*D+d+1]
        end
        for row in 0:D-1, col in 0:D-1
            cl.R[c*D*D+row*D+col+1] = row == col ? 1.0f0 : 0.0f0
        end
        cl.pi[c+1] = 1.0f0 / Float32(M)
        cl.N[c+1] = Float32(E) / Float32(M)
        cl.avgvar[c+1] = avgvar
    end
end

function estep_cpu!(fcs, cl, D, M, E)
    likelihood = 0.0f0
    mem = cl.memberships
    Threads.@threads for c in 0:M-1
        estep_cpu_cluster!(fcs, cl, D, E, c)
    end
    for event in 0:E-1
        max_likelihood = mem[event+1]
        for c in 1:M-1
            max_likelihood = fmaxf(max_likelihood, mem[c*E+event+1])
        end
        denominator_sum = 0.0f0
        for c in 0:M-1
            denominator_sum += expf(mem[c*E+event+1] - max_likelihood)
        end
        denominator_sum = max_likelihood + logf(denominator_sum)
        likelihood += denominator_sum
        for c in 0:M-1
            mem[c*E+event+1] = expf(mem[c*E+event+1] - denominator_sum)
        end
    end
    return likelihood
end

function estep_cpu_cluster!(fcs, cl, D, E, c)
    cluster_pi = cl.pi[c+1]
    constant = cl.constant[c+1]
    lp = logf(cluster_pi)
    for event in 0:E-1
        like = 0.0f0
        for i in 0:D-1
            diff_i = fcs[i*E+event+1] - cl.means[c*D+i+1]
            for j in 0:D-1
                diff_j = fcs[j*E+event+1] - cl.means[c*D+j+1]
                like += diff_i * diff_j * cl.Rinv[c*D*D+i*D+j+1]
            end
        end
        cl.memberships[c*E+event+1] = -0.5f0 * like + constant + lp
    end
end

function mstep_cpu_cluster!(fcs, cl, D, E, c)
    sum = 0.0f0
    for event in 0:E-1
        sum += cl.memberships[c*E+event+1]
    end
    cl.N[c+1] = sum
    cl.pi[c+1] = sum
    for d in 0:D-1
        s = 0.0f0
        for event in 0:E-1
            s += fcs[d*E+event+1] * cl.memberships[c*E+event+1]
        end
        cl.means[c*D+d+1] = cl.N[c+1] > 0.5f0 ? s / cl.N[c+1] : 0.0f0
    end
    if cl.N[c+1] > 0.5f0
        for row in 0:D-1, col in 0:row
            cov_sum = 0.0f0
            for event in 0:E-1
                cov_sum += (fcs[row*E+event+1] - cl.means[c*D+row+1]) *
                           (fcs[col*E+event+1] - cl.means[c*D+col+1]) * cl.memberships[c*E+event+1]
            end
            row == col && (cov_sum += cl.avgvar[c+1])
            cov_sum /= cl.N[c+1]
            cl.R[c*D*D+row*D+col+1] = cov_sum
            cl.R[c*D*D+col*D+row+1] = cov_sum
        end
    else
        for row in 0:D-1, col in 0:D-1
            cl.R[c*D*D+row*D+col+1] = row == col ? 1.0f0 : 0.0f0
        end
    end
end

# the original's three per-cluster loops are independent across clusters
function mstep_cpu!(fcs, cl, D, M, E)
    Threads.@threads for c in 0:M-1
        mstep_cpu_cluster!(fcs, cl, D, E, c)
    end
end

function cluster_cpu_reference(original_num_clusters, desired_num_clusters, D, E, fcs_by_event)
    stop_number = desired_num_clusters == 0 ? 1 : desired_num_clusters
    fcs = Vector{Float32}(undef, E * D)
    for e in 0:E-1, d in 0:D-1
        fcs[d*E+e+1] = fcs_by_event[e*D+d+1]
    end
    M0 = original_num_clusters
    cl = setup_cluster(M0, E, D)
    saved = setup_cluster(M0, E, D)
    sc = setup_cluster(1, E, D)
    seed_clusters_cpu!(cl, fcs_by_event, D, M0, E)
    compute_constants_cpu!(cl, M0, D)
    epsilon = epsilon_of(D, E)
    min_rissanen = floatmax(Float32)
    ideal_num_clusters = M0
    num_clusters = M0
    while num_clusters >= stop_number
        likelihood = estep_cpu!(fcs, cl, D, num_clusters, E)
        change = epsilon * 2.0f0
        iters = 0
        while iters < MIN_ITERS || (abs(change) > epsilon && iters < MAX_ITERS)
            old_likelihood = likelihood
            mstep_cpu!(fcs, cl, D, num_clusters, E)
            compute_constants_cpu!(cl, num_clusters, D)
            likelihood = estep_cpu!(fcs, cl, D, num_clusters, E)
            change = likelihood - old_likelihood
            iters += 1
        end
        rissanen = rissanen_score(likelihood, num_clusters, D, E)
        if num_clusters == M0 || (rissanen < min_rissanen && desired_num_clusters == 0) ||
           num_clusters == desired_num_clusters
            min_rissanen = rissanen
            ideal_num_clusters = num_clusters
            save_clusters!(saved, cl, num_clusters, D, E)
        end
        if num_clusters > stop_number
            num_clusters = reduce_order!(stdout, cl, sc, num_clusters, D, false)
        end
        num_clusters -= 1
    end
    return saved, ideal_num_clusters
end

############################ verification.h ############################

function match_clusters_by_means(g, c, M, D)
    mapping = fill(-1, M)
    used = falses(M)
    for gc in 0:M-1
        best_distance = floatmax(Float32)
        best = -1
        for cc in 0:M-1
            used[cc+1] && continue
            distance = 0.0f0
            for d in 0:D-1
                diff = g.means[gc*D+d+1] - c.means[cc*D+d+1]
                distance += diff * diff
            end
            if best < 0 || distance < best_distance
                best_distance = distance
                best = cc
            end
        end
        mapping[gc+1] = best
        best >= 0 && (used[best+1] = true)
    end
    return mapping
end

function compare_mapped(name, gpu, cpu, mapping, M, n, abs_tol, rel_tol)
    max_abs = 0.0f0
    max_rel = 0.0f0
    max_gc = 0
    max_value = 0
    for gc in 0:M-1
        cc = mapping[gc+1]
        for i in 0:n-1
            gv = gpu[gc*n+i+1]
            cv = cpu[cc*n+i+1]
            abs_err = abs(gv - cv)
            denom = fmaxf(abs(cv), 1.0f0)
            rel_err = abs_err / denom
            if abs_err > max_abs
                max_abs = abs_err
                max_rel = rel_err
                max_gc = gc
                max_value = i
            end
        end
    end
    ok = max_abs <= abs_tol || max_rel <= rel_tol
    @printf("VERIFY %s: max_abs=%e max_rel=%e gpu_cluster=%d cpu_cluster=%d value=%d %s\n",
            name, max_abs, max_rel, max_gc, mapping[max_gc+1], max_value, ok ? "PASS" : "FAIL")
    return ok
end

function verify_with_cpu_reference(g, gpu_num_clusters, M0, desired, D, E, fcs_by_event)
    c, cpu_num_clusters = cluster_cpu_reference(M0, desired, D, E, fcs_by_event)
    ok = true
    if cpu_num_clusters != gpu_num_clusters
        @printf("VERIFY final_num_clusters: GPU=%d CPU=%d FAIL\n", gpu_num_clusters, cpu_num_clusters)
        ok = false
    else
        @printf("VERIFY final_num_clusters: %d PASS\n", gpu_num_clusters)
    end
    M = min(gpu_num_clusters, cpu_num_clusters)
    mapping = match_clusters_by_means(g, c, M, D)
    ok &= compare_mapped("N", g.N, c.N, mapping, M, 1, 5.0f0, 5f-2)
    ok &= compare_mapped("pi", g.pi, c.pi, mapping, M, 1, 5f-3, 5f-2)
    ok &= compare_mapped("constant", g.constant, c.constant, mapping, M, 1, 2f-2, 5f-2)
    ok &= compare_mapped("avgvar", g.avgvar, c.avgvar, mapping, M, 1, 1f-6, 1f-5)
    ok &= compare_mapped("means", g.means, c.means, mapping, M, D, 5f-2, 5f-2)
    ok &= compare_mapped("R", g.R, c.R, mapping, M, D * D, 5f-2, 5f-2)
    ok &= compare_mapped("Rinv", g.Rinv, c.Rinv, mapping, M, D * D, 5f-2, 5f-2)
    ok &= compare_mapped("memberships", g.memberships, c.memberships, mapping, M, E, 5f-2, 5f-2)
    @printf("CPU reference verification: %s\n", ok ? "PASS" : "FAIL")
    return ok
end

############################ input (readData.cu) ############################

function read_csv(f)
    lines = String[]
    try
        for l in eachline(f)
            isempty(l) || push!(lines, l)
        end
    catch
        println("Unable to read the file ", f)
        return nothing, 0, 0
    end
    isempty(lines) && return nothing, 0, 0
    tok(l) = split(l, (',', ' ', '\t'); keepempty = false)
    num_dims = length(tok(lines[1]))
    popfirst!(lines)  # header
    num_events = length(lines)
    @printf("Number of events removed to ensure memory alignment %d\n", num_events % (16 * 2))
    num_events -= num_events % (16 * 2)
    data = Vector{Float32}(undef, num_dims * num_events)
    for i in 0:num_events-1
        t = tok(lines[i+1])
        length(t) < num_dims && return nothing, 0, 0
        for j in 0:num_dims-1
            data[i*num_dims+j+1] = Float32(parse(Float64, t[j+1]))
        end
    end
    return data, num_dims, num_events
end

function read_data(f)
    @printf("File Extension: %s\n", f[end-2:end])
    if f[end-2:end] == "bin"
        open(f, "r") do io
            nevents = read(io, Int32)
            ndims = read(io, Int32)
            @printf("Number of elements removed for memory alignment: %d\n", nevents % (16 * 2))
            nevents -= nevents % (16 * 2)
            @printf("Number of rows: %d\n", nevents)
            @printf("Number of cols: %d\n", ndims)
            data = zeros(Float32, ndims * nevents)
            readbytes!(io, reinterpret(UInt8, data))
            return data, Int(ndims), Int(nevents)
        end
    else
        return read_csv(f)
    end
end

function print_usage()
    println("Usage: main.jl num_clusters infile outfile [target_num_clusters]")
    println("\t num_clusters: The number of starting clusters")
    println("\t infile: ASCII space-delimited FCS data file")
    println("\t outfile: Clustering results output file")
    println("\t target_num_clusters: A desired number of clusters. Must be less than or equal to num_clusters")
end

function main(args)
    if !(4 <= length(args) + 1 <= 5)
        print_usage(); exit(1)
    end
    num_clusters = tryparse(Int, args[1])
    if num_clusters === nothing || num_clusters < 1
        print("Invalid number of starting clusters\n\n"); print_usage(); exit(1)
    end
    if !isfile(args[2])
        print("Invalid infile.\n\n"); print_usage(); exit(2)
    end
    desired = 0
    if length(args) == 4
        d = tryparse(Int, args[4])
        if d === nothing
            print("Invalid number of desired clusters.\n\n"); print_usage(); exit(4)
        end
        if d > num_clusters
            print("target_num_clusters must be less than equal to num_clusters\n\n"); print_usage(); exit(4)
        end
        desired = d
    end

    print("Parsing input file...")
    data, D, E = read_data(args[2])
    if data === nothing
        print("Error parsing input file. This could be due to an empty file ")
        print("or an inconsistent number of dimensions. Aborting.\n")
        exit(1)
    end

    # JIT warm-up before the clock: a small run of the same path, output discarded
    cluster(IOBuffer(), min(num_clusters, 8), 0, D, E, data)

    # the timed run prints into a buffer (as the warm-up did), shown right after
    buf = IOBuffer()
    t0 = time_ns()
    saved, ideal = cluster(buf, num_clusters, desired, D, E, data)
    t = time_ns() - t0
    print(String(take!(buf)))
    saved === nothing && exit(1)

    ok = verify_with_cpu_reference(saved, ideal, num_clusters, desired, D, E, data)

    summary_filename = args[3] * ".summary"
    result_filename = args[3] * ".results"
    @printf("Summary filename: %s\n", summary_filename)
    @printf("Results filename: %s\n", result_filename)
    open(summary_filename, "w") do outf
        for c in 0:ideal-1
            @printf("Cluster #%d\n", c)
            write_cluster(stdout, saved, c, D)
            print("\n\n")
            @printf(outf, "Cluster #%d\n", c)
            write_cluster(outf, saved, c, D)
            print(outf, "\n\n")
        end
    end
    open(result_filename, "w") do fr
        header = open(args[2], "r") do fi
            readline(fi; keep = true)
        end
        print(fr, header)
        for i in 0:E-1
            for d in 0:D-2
                @printf(fr, "%f,", data[i*D+d+1])
            end
            @printf(fr, "%f", data[i*D+D])
            print(fr, "\t")
            for c in 0:ideal-2
                @printf(fr, "%f,", saved.memberships[c*E+i+1])
            end
            @printf(fr, "%f", saved.memberships[(ideal-1)*E+i+1])
            print(fr, "\n")
        end
    end
    @printf("Execution time of the cluster function %f (s)\n", Float32(t) * 1.0f-9)
    exit(ok ? 0 : 1)
end

main(ARGS)
