# Port of tsne-cuda: FIt-SNE style t-SNE (precomputed FAISS kNN of MNIST, FFT-
# accelerated repulsive forces). This version of the benchmark does not call
# cuFFT (the cufftExec calls are commented out): the "FFTs" are its own O(n^2)
# DFT kernels (DFT2D1gpu, ...), ported as JACC kernels like every other kernel.
# Thrust: device_vector fill/copy -> fill!/copyto!; transform_reduce (max |x|,
# sum of squares), reduce (sum, min) and minmax_element -> mapreduce / sum /
# extrema on JACC arrays (generic GPUArrays kernels); thrust::complex ->
# ComplexF32. The CUDA build has -use_fast_math: every kernel is @fastmath
# (fast sin/cos/pow/exp/log/division, as nvcc's intrinsics).
# The float atomicAdds that scatter to and gather from the interpolation grid
# make runs nondeterministic (in CUDA too); there is no PASS/FAIL, as in the
# original. Fixed-name inputs are read from ../tsne-cuda/data.
# The whole-run clock starts after an untimed 1-step warm-up run (JIT), so
# CUDA's figure also includes context creation; the port's does not.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DATA = joinpath(@__DIR__, "..", "tsne-cuda", "data")
const PI32 = 3.14159265358979f0
const FLT_MAX = floatmax(Float32)
const CF = ComplexF32

pf(n, f, args...; threads = 256) =
    JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0, threads = threads)
@inline i0(i) = (i - 1) % Int32   # 0-based Int32 work item index

# ------------------------------------------------------------ perplexity search
@inline k_postprocess(i, pij_ind, knn) = (@inbounds pij_ind[i] = knn[i] % Int32; nothing)

@inline function k_compute_pij(i, pij, sqd, betas, K::Int32)
    @fastmath begin
        t = i0(i); r = t ÷ K; j = t % K
        beta = @inbounds betas[r+1]
        dist = @inbounds sqd[i]
        @inbounds pij[i] = (j == 0) & (dist == 0.0f0) ? 0.0f0 : exp(-beta * dist)
    end
    return nothing
end

@inline function k_row_sum(i, row_sum, pij, K::Int32)
    s = 0.0f0
    for j in Int32(0):K-Int32(1)
        s += @inbounds pij[i0(i)*K+j+1]
    end
    @inbounds row_sum[i] = s
    return nothing
end

@inline function k_neg_entropy(i, ne, pij, K::Int32)
    s = 0.0f0
    for j in Int32(0):K-Int32(1)
        x = @inbounds pij[i0(i)*K+j+1]
        s += x == 0.0f0 ? 0.0f0 : x * @fastmath(log(x))
    end
    @inbounds ne[i] = -1.0f0 * s
    return nothing
end

@inline function k_perplexity_search(i, betas, lower, upper, found, ne, row_sum, target::Float32, eps::Float32)
    @fastmath @inbounds begin
        neg_ent = ne[i]; sum_P = row_sum[i]; beta = betas[i]
        min_beta = lower[i]; max_beta = upper[i]
        perplexity = (neg_ent / sum_P) + log(sum_P)
        diff = perplexity - log(target)
        is_found = (diff < eps) & (-diff < eps)
        if !is_found
            if diff > 0
                min_beta = beta
                beta = (max_beta == FLT_MAX || max_beta == -FLT_MAX) ? beta * 2.0f0 : (beta + max_beta) / 2.0f0
            else
                max_beta = beta
                beta = (min_beta == -FLT_MAX || min_beta == FLT_MAX) ? beta / 2.0f0 : (beta + min_beta) / 2.0f0
            end
            betas[i] = beta; lower[i] = min_beta; upper[i] = max_beta
        end
        found[i] = Int32(is_found)
    end
    return nothing
end

# BroadcastColumnVector: matrix[j * N + i] = op(matrix[j * N + i], alpha * vector[i])
@inline function k_bcast_div(i, m, v, N::Int32)
    t = i0(i)
    @fastmath @inbounds m[i] = m[i] / (1.0f0 * v[t%N+1])
    return nothing
end
@inline function k_bcast_cmul(i, m, v, N::Int32)
    t = i0(i)
    @fastmath @inbounds m[i] = m[i] * (CF(1.0f0) * v[t%N+1])
    return nothing
end

function search_perplexity!(pij, sqd, target, eps, N, K)
    betas = JACC.array(fill(1.0f0, N))
    lower = JACC.array(fill(-FLT_MAX, N)); upper = JACC.array(fill(FLT_MAX, N))
    found = JACC.zeros(Int32, N)
    row_sum = JACC.array(Float32, N); ne = JACC.array(Float32, N)
    iters = 0
    while true
        pf(N * K, k_compute_pij, pij, sqd, betas, Int32(K))
        pf(N, k_row_sum, row_sum, pij, Int32(K))
        pf(N, k_neg_entropy, ne, pij, Int32(K))
        pf(N, k_perplexity_search, betas, lower, upper, found, ne, row_sum, target, eps)
        all_found = reduce(min, found; init = Int32(1))
        iters += 1
        (all_found == 0 && iters < 200) || break
    end
    # the original passes axis 1 but always broadcasts along columns (rows 0..K-1)
    pf(N * K, k_bcast_div, pij, row_sum, Int32(K))
end

@inline function k_syv2k(i, sym, pns, ind, N::Int32, K::Int32)
    t = i0(i); r = t ÷ K
    j = @inbounds ind[i]
    acc = @inbounds pns[i]
    for jidx in j*K:(j+Int32(1))*K-Int32(1)
        acc += @inbounds(ind[jidx+1]) == r ? @inbounds(pns[jidx+1]) : 0.0f0
    end
    @fastmath @inbounds sym[i] = acc / (2.0f0 * N)
    return nothing
end

# ------------------------------------------------------------ forces
@inline function k_charges(i, q, P, N::Int32)
    @inbounds begin
        x = P[i]; y = P[i+N]; b = i0(i) * Int32(4)
        q[b+1] = 1.0f0; q[b+2] = x; q[b+3] = y; q[b+4] = x * x + y * y
    end
    return nothing
end

@inline function k_repulsive(i, rep, nv, P, pot, N::Int32)
    @inbounds begin
        b = i0(i) * Int32(4)
        phi1 = pot[b+1]; phi2 = pot[b+2]; phi3 = pot[b+3]; phi4 = pot[b+4]
        x = P[i]; y = P[i+N]
        nv[i] = (1 + x * x + y * y) * phi1 - 2 * (x * phi2 + y * phi3) + phi4
        rep[i] = x * phi1 - phi2
        rep[i+N] = y * phi1 - phi3
    end
    return nothing
end

@inline function k_pijqij(i, wx, wy, pij, ind, P, N::Int32, K::Int32)
    @fastmath @inbounds begin
        r = i0(i) ÷ K + Int32(1)
        j = ind[i] + Int32(1)
        dx = P[r] - P[j]; dy = P[N+r] - P[N+j]
        pq = pij[i] / (1 + dx * dx + dy * dy)
        wx[i] = pq * dx; wy[i] = pq * dy
    end
    return nothing
end

@inline function k_reduce_sum(i, attr, wx, wy, N::Int32, K::Int32)
    ax = 0.0f0; ay = 0.0f0
    for j in i0(i)*K+Int32(1):(i0(i)+Int32(1))*K
        ax += @inbounds wx[j]; ay += @inbounds wy[j]
    end
    @inbounds attr[i] = ax
    @inbounds attr[i+N] = ay
    return nothing
end

@inline function k_integrate(i, P, attr, rep, gains, old, eta::Float32, nrm::Float32,
                             mom::Float32, exag::Float32, N::Int32)
    @fastmath @inbounds begin
        ux = old[i]; uy = old[i+N]; gx = gains[i]; gy = gains[i+N]
        dx = exag * attr[i] - (rep[i] / nrm)
        dy = exag * attr[i+N] - (rep[i+N] / nrm)
        gx = signbit(dx) != signbit(ux) ? gx + 0.2f0 : gx * 0.8f0
        gy = signbit(dy) != signbit(uy) ? gy + 0.2f0 : gy * 0.8f0
        gx = gx < 0.01f0 ? 0.01f0 : gx
        gy = gy < 0.01f0 ? 0.01f0 : gy
        ux = mom * ux - eta * gx * dx
        uy = mom * uy - eta * gy * dy
        P[i] += ux; P[i+N] += uy
        attr[i] = 0.0f0; attr[i+N] = 0.0f0; rep[i] = 0.0f0; rep[i+N] = 0.0f0
        old[i] = ux; old[i+N] = uy; gains[i] = gx; gains[i+N] = gy
    end
    return nothing
end

# ------------------------------------------------------------ nbody "FFT"
@inline function k_bounds(i, ub, lb, bw::Float32, xmin::Float32, ymin::Float32, nb::Int32, ntb::Int32)
    @fastmath @inbounds begin
        t = i0(i); r = t ÷ nb; c = t % nb
        lb[r*nb+c+1] = c * bw + xmin
        ub[r*nb+c+1] = (c + Int32(1)) * bw + xmin
        lb[ntb+r*nb+c+1] = r * bw + ymin
        ub[ntb+r*nb+c+1] = (r + Int32(1)) * bw + ymin
    end
    return nothing
end

@inline squared_cauchy_2d(x1, x2, y1, y2) =
    @fastmath (1.0f0 + (x1 - y1) * (x1 - y1) + (x2 - y2) * (x2 - y2))^(-2.0f0)

@inline function k_kernel_tilde(i, kt, xmin::Float32, ymin::Float32, h::Float32, n1::Int32, nf::Int32)
    @fastmath @inbounds begin
        t = i0(i); r = t ÷ n1; c = t % n1
        v = squared_cauchy_2d(ymin + h / 2, xmin + h / 2, ymin + h / 2 + r * h, xmin + h / 2 + c * h)
        kt[(n1+r)*nf+(n1+c)+1] = v
        kt[(n1-r)*nf+(n1+c)+1] = v
        kt[(n1+r)*nf+(n1-c)+1] = v
        kt[(n1-r)*nf+(n1-c)+1] = v
    end
    return nothing
end

@inline twiddle(ang, k) = (@fastmath (s = sin(ang * k); c = cos(ang * k)); CF(c, s))

# The 2D-grid DFT kernels: item (j = row < num_rows, i = col < num_cols), i fastest.
# DFT2D1gpu (real -> complex) and DFT2D2gpu (complex -> complex)
@inline function k_dft(i, din, dout, offi, offo, nrows::Int32, ncols::Int32)
    t = i0(i); j = t ÷ ncols; c = t % ncols
    ang = @fastmath -2.0f0 * PI32 * (Float32(c) / Float32(ncols))
    s = zero(CF)
    for k in Int32(0):ncols-Int32(1)
        s = @fastmath s + @inbounds(din[offi+j*ncols+k+1]) * twiddle(ang, k)
    end
    @inbounds dout[offo+c*nrows+j+1] = s
    return nothing
end

# iDFT2D1gpu (half spectrum, Hermitian extension -> complex)
@inline function k_idft1(i, din, dout, offi, offo, nrows::Int32, ncols::Int32)
    t = i0(i); j = t ÷ ncols; c = t % ncols
    ang = @fastmath 2.0f0 * PI32 * (Float32(c) / Float32(ncols))
    h = ncols ÷ Int32(2) + Int32(1)
    s = zero(CF)
    for k in Int32(0):h-Int32(1)
        s = @fastmath s + @inbounds(din[offi+j*h+k+1]) * twiddle(ang, k)
    end
    for k in h:ncols-Int32(1)
        s = @fastmath s + conj(@inbounds(din[offi+((nrows-j)%nrows)*h+((ncols-k)%ncols)+1])) * twiddle(ang, k)
    end
    @inbounds dout[offo+c*nrows+j+1] = s
    return nothing
end

# iDFT2D2gpu (complex -> real part)
@inline function k_idft2(i, din, dout, offi, offo, nrows::Int32, ncols::Int32)
    t = i0(i); j = t ÷ ncols; c = t % ncols
    ang = @fastmath 2.0f0 * PI32 * (Float32(c) / Float32(ncols))
    s = 0.0f0
    for k in Int32(0):ncols-Int32(1)
        s = @fastmath s + real(@inbounds(din[offi+j*ncols+k+1]) * twiddle(ang, k))
    end
    @inbounds dout[offo+c*nrows+j+1] = s
    return nothing
end

function dft!(kern, din, dout, offi, offo, nrows, ncols)
    pf(nrows * ncols, kern, din, dout, offi, offo, Int32(nrows), Int32(ncols))
end

@inline function k_point_box_idx(i, pbi, xib, yib, P, lb, minc::Float32, bw::Float32, nb::Int32, ntb::Int32, N::Int32)
    @fastmath @inbounds begin
        x = P[i]; y = P[i+N]
        xi = unsafe_trunc(Int32, (x - minc) / bw)
        yi = unsafe_trunc(Int32, (y - minc) / bw)
        xi = min(nb - Int32(1), max(Int32(0), xi))
        yi = min(nb - Int32(1), max(Int32(0), yi))
        b = yi * nb + xi
        pbi[i] = b
        xib[i] = (x - lb[b+1]) / bw
        yib[i] = (y - lb[ntb+b+1]) / bw
    end
    return nothing
end

@inline function k_interpolate(i, out, yib, sp, den, nip::Int32, N::Int32)
    @fastmath @inbounds begin
        t = i0(i); p = t % N; j = t ÷ N
        v = 1.0f0
        yb = yib[p+1]
        for k in Int32(0):nip-Int32(1)
            if j != k
                v *= yb - sp[k+1]
            end
        end
        out[j*N+p+1] = v / den[j+1]
    end
    return nothing
end

@inline function grid_index(t, pbi, N, nip, nb, nt)
    term = t % nt
    p = (t ÷ nt) % N
    ij = (t ÷ nt) ÷ N
    jj = ij % nip; ii = ij ÷ nip
    b = @inbounds pbi[p+1]
    bi = b % nb; bj = b ÷ nb
    idx = (bi * nip + ii) * (nb * nip) + (bj * nip) + jj
    return term, p, ii, jj, idx
end

@inline function k_interp_indices(i, w, pbi, charges, xv, yv, N::Int32, nip::Int32, nb::Int32, nt::Int32)
    term, p, ii, jj, idx = grid_index(i0(i), pbi, N, nip, nb, nt)
    v = @fastmath @inbounds xv[p+ii*N+1] * yv[p+jj*N+1] * charges[p*nt+term+1]
    JACC.@atomic :monotonic w[idx*nt+term+1] += v
    return nothing
end

@inline function k_potential_indices(i, pot, pbi, yt, xv, yv, N::Int32, nip::Int32, nb::Int32, nt::Int32)
    term, p, ii, jj, idx = grid_index(i0(i), pbi, N, nip, nb, nt)
    v = @fastmath @inbounds xv[p+ii*N+1] * yv[p+jj*N+1] * yt[idx*nt+term+1]
    JACC.@atomic :monotonic pot[p*nt+term+1] += v
    return nothing
end

@inline function k_copy_to_fft(i, fin, w, nf::Int32, nh::Int32, nt::Int32)
    t = i0(i); term = t ÷ (nh * nh); loc = t % (nh * nh)
    r = loc ÷ nh; c = loc % nh
    @inbounds fin[term*(nf*nf)+r*nf+c+1] = w[term+loc*nt+1]
    return nothing
end

@inline function k_copy_from_fft(i, yt, fout, nf::Int32, nh::Int32, nt::Int32)
    t = i0(i); term = t ÷ (nh * nh); loc = t % (nh * nh)
    r = loc ÷ nh + nh; c = loc % nh + nh
    @fastmath @inbounds yt[term+nt*loc+1] = fout[term*(nf*nf)+r*nf+c+1] / Float32(nf * nf)
    return nothing
end

# ------------------------------------------------------------ driver
read_bin(path, T, n) = (a = Vector{T}(undef, n); open(io -> read!(io, a), path); a)

function run_tsne(o, verbose)
    N = o.num_points; K = min(o.num_neighbors, N)
    nt = 4; nip = 3
    momentum = 0.5f0; exag = o.early_exaggeration
    t_sub = 0.0

    verbose && print("done.\nKNN Load...\n")
    t_sub += @elapsed begin
        if verbose
            println("num_points: ", N); println("num_dims: ", o.num_dims)
            println("num_near_neighbors: ", K)
        end
        dist = read_bin(joinpath(DATA, "mnist_faissed", "distances"), Float32, N * K)
        knn = read_bin(joinpath(DATA, "mnist_faissed", "indices"), Int64, N * K)
    end
    d_knn = JACC.array(knn)
    pij_ind = JACC.array(Int32, N * K)
    pf(N * K, k_postprocess, pij_ind, d_knn)
    d_dist = JACC.array(dist)
    mx = mapreduce(abs, max, d_dist; init = 0.0f0)
    d_dist ./= mx
    verbose && println("done.\nComputing Pij matrix... ")

    pij_ns = JACC.array(Float32, N * K)
    search_perplexity!(pij_ns, d_dist, o.perplexity, 1.0f-4, N, K)
    finalize(d_knn); finalize(d_dist)
    pij_sym = JACC.array(Float32, N * K)
    pf(N * K, k_syv2k, pij_sym, pij_ns, pij_ind, Int32(N), Int32(K))
    finalize(pij_ns)

    attr = JACC.zeros(Float32, 2N); rep = JACC.zeros(Float32, 2N)
    gains = JACC.array(fill(1.0f0, 2N)); old = JACC.zeros(Float32, 2N)
    nvec = JACC.zeros(Float32, N); work = JACC.zeros(Float32, 2N * K)
    wx = view(work, 1:N*K); wy = view(work, N*K+1:2N*K)

    verbose && print("done.\nInitializing low dim points... ")
    pts = Float32[]
    t_sub += @elapsed begin
        isfile(joinpath(DATA, "points.txt")) || (print(stderr, "Can't open points.txt!"); println("Can't read points file"); exit(1))
        pts = parse.(Float32, split(read(joinpath(DATA, "points.txt"), String)))
        if length(pts) != 2N
            println("Number of data points read: ", length(pts)); println("That is incorrect"); exit(1)
        end
    end
    P = JACC.array(pts)

    nb = 125
    allowed = (25, 36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130, 140, 150, 175, 200, 1125)
    if nb < allowed[21]
        nb = allowed[findfirst(>=(nb), allowed)]
    end
    ntb = nb * nb; tip = nip * nip * ntb
    nh = nip * nb; nf = nh * 2

    pbi = JACC.zeros(Int32, N); xib = JACC.zeros(Float32, N); yib = JACC.zeros(Float32, N)
    y_tilde = JACC.zeros(Float32, tip * nt)
    xv = JACC.zeros(Float32, N * nip); yv = JACC.zeros(Float32, N * nip)
    pot = JACC.zeros(Float32, N * nt); w = JACC.zeros(Float32, tip * nt)
    charges = JACC.zeros(Float32, N * nt)
    lb = JACC.zeros(Float32, 2ntb); ub = JACC.zeros(Float32, 2ntb)
    ktilde = JACC.zeros(Float32, nf * nf); fft_kt = JACC.zeros(CF, nf * nf)
    scratch = JACC.zeros(CF, nf * nf * nt)
    fft_in = JACC.zeros(Float32, nf * nf * nt)
    fft_w = JACC.zeros(CF, nf * (nf ÷ 2 + 1) * nt)
    fft_out = JACC.zeros(Float32, nf * nf * nt)

    h = 1 / Float32(nip)
    sp = zeros(Float32, nip); sp[1] = h / 2
    for k in 2:nip
        sp[k] = sp[k-1] + h
    end
    den = ones(Float32, nip)
    for a in 1:nip, b in 1:nip
        a != b && (den[a] *= sp[a] - sp[b])
    end
    d_sp = JACC.array(sp); d_den = JACC.array(den)
    verbose && println("done.")

    normalization = 0.0f0
    for step in 0:o.iterations-1
        fill!(w, 0.0f0); fill!(pot, 0.0f0)
        if step == 250   # force_magnify_iters
            momentum = 0.8f0; exag = 1.0f0
        end
        pf(N, k_charges, charges, P, Int32(N))
        minc, maxc = extrema(P)
        bw = (maxc - minc) / Float32(nb)
        if verbose && step < 30
            @printf("step: %d min_coord: %g max_coord: %g\n", step, minc, maxc)
            @printf(" box_width: %g\n", bw)
        end

        # PrecomputeFFT2D
        bwp = (maxc - minc) / Float32(nb)
        pf(nb * nb, k_bounds, ub, lb, bwp, minc, minc, Int32(nb), Int32(ntb))
        hh = bwp / Float32(nip)
        pf(nh * nh, k_kernel_tilde, ktilde, minc, minc, hh, Int32(nh), Int32(nf))
        dft!(k_dft, ktilde, scratch, 0, 0, nf, nf)
        dft!(k_dft, scratch, fft_kt, 0, 0, nf ÷ 2 + 1, nf)

        # NbodyFFT2D
        pf(N, k_point_box_idx, pbi, xib, yib, P, lb, minc, bw, Int32(nb), Int32(ntb), Int32(N); threads = 128)
        pf(N * nip, k_interpolate, xv, xib, d_sp, d_den, Int32(nip), Int32(N); threads = 128)
        pf(N * nip, k_interpolate, yv, yib, d_sp, d_den, Int32(nip), Int32(N); threads = 128)
        pf(nt * nip * nip * N, k_interp_indices, w, pbi, charges, xv, yv,
           Int32(N), Int32(nip), Int32(nb), Int32(nt); threads = 128)
        pf(nt * nh * nh, k_copy_to_fft, fft_in, w, Int32(nf), Int32(nh), Int32(nt); threads = 128)
        for f in 0:nt-1
            dft!(k_dft, fft_in, scratch, f * nf * nf, f * nf * nf, nf, nf)
            dft!(k_dft, scratch, fft_w, f * nf * nf, f * nf * (nf ÷ 2 + 1), nf ÷ 2 + 1, nf)
        end
        pf(nf * (nf ÷ 2 + 1) * nt, k_bcast_cmul, fft_w, fft_kt, Int32(nf * (nf ÷ 2 + 1)))
        for f in 0:nt-1
            dft!(k_idft1, fft_w, scratch, f * nf * (nf ÷ 2 + 1), f * nf * nf, nf, nf)
            dft!(k_idft2, scratch, fft_out, f * nf * nf, f * nf * nf, nf, nf)
        end
        pf(nt * nh * nh, k_copy_from_fft, y_tilde, fft_out, Int32(nf), Int32(nh), Int32(nt); threads = 128)
        pf(nt * nip * nip * N, k_potential_indices, pot, pbi, y_tilde, xv, yv,
           Int32(N), Int32(nip), Int32(nb), Int32(nt); threads = 128)

        # forces
        pf(N, k_repulsive, rep, nvec, P, pot, Int32(N))
        normalization = sum(nvec) - N
        pf(N * K, k_pijqij, wx, wy, pij_sym, pij_ind, P, Int32(N), Int32(K))
        pf(N, k_reduce_sum, attr, wx, wy, Int32(N), Int32(K))
        pf(N, k_integrate, P, attr, rep, gains, old, o.learning_rate, normalization,
           momentum, exag, Int32(N))
        grad_norm = sqrt(mapreduce(x -> x * x, +, old; init = 0.0f0))
        if grad_norm < 0.0f0   # min_gradient_norm
            verbose && println("Reached minimum gradient norm: ", grad_norm)
            break
        end
        if verbose && step % 10 == 0
            @printf("[Step %d] Avg. Gradient Norm: %g\n", step, grad_norm)
        end
    end

    if verbose   # dump_points is on by default: write output (subtracted from the time)
        ys = Array(P)
        t_sub += @elapsed open("tsne_mnist_output.txt", "w") do io
            @printf(io, "%d %d\n", N, 2)
            for i in 1:N
                @printf(io, "%g %g\n", ys[i], ys[i+N])
            end
        end
        @printf("time to subtract from total: %g s\n", t_sub)
    end
    GC.gc()
    return t_sub
end

function main(args)
    o = (learning_rate = 200.0f0, perplexity = 50.0f0, early_exaggeration = 12.0f0,
         num_points = 60000, num_neighbors = 32, iterations = 1000, num_dims = 50)
    names = Dict("l" => :learning_rate, "learning-rate" => :learning_rate, "p" => :perplexity,
                 "perplexity" => :perplexity, "e" => :early_exaggeration, "early-ex" => :early_exaggeration,
                 "k" => :num_points, "num-points" => :num_points, "u" => :num_neighbors,
                 "nearest-neighbors" => :num_neighbors, "n" => :iterations, "num-steps" => :iterations,
                 "q" => :num_dims, "dim" => :num_dims)
    other = Set(["s", "data", "m", "magnitude-factor", "t", "init", "f", "fname", "c", "connection", "j", "device"])
    flags = Set(["i", "viz", "d", "dump", "h", "help"])
    init = "gauss"
    k = 1
    while k <= length(args)
        a = args[k]; k += 1
        startswith(a, "-") || continue
        key = lstrip(a, '-'); val = nothing
        occursin('=', key) && ((key, val) = split(key, '=', limit = 2))
        if key in flags
            key in ("h", "help") && (println("TSNE-CUDA: Perform T-SNE in an optimized manner."); exit(0))
            key in ("i", "viz", "d", "dump") && (println(stderr, "tsne-jacc: -$key is not supported"); exit(1))
            continue
        end
        if val === nothing
            k <= length(args) || (println("Exception: Option '$key' is missing an argument"); return 1)
            val = args[k]; k += 1
        end
        if haskey(names, key)
            s = names[key]
            o = merge(o, NamedTuple{(s,)}((o[s] isa Int ? parse(Int, val) : parse(Float32, val),)))
        elseif key in ("t", "init")
            init = val
        elseif !(key in other)
            println("Exception: Option '$key' does not exist"); return 1
        end
    end
    @printf("Starting TSNE calculation with %u points.\n", o.num_points)
    (o.num_points == 0 || o.num_dims == 0) && (println("E: Invalid options file. Terminating."); return 0)
    # cxxopts' "unif" selects UNIFORM, which RunTsne rejects
    init == "unif" && (println(stderr, "E: Invalid initialization type specified."); exit(1))

    # untimed JIT warm-up: one step, no output
    run_tsne(merge(o, (iterations = 1,)), false)
    t0 = time_ns()
    t_sub = run_tsne(o, true)
    total = (time_ns() - t0) * 1e-9
    print("\nDone!\n")
    @printf("tsne - total time for whole calculation: %g s\n", total - t_sub)
    return 0
end

exit(main(ARGS))
