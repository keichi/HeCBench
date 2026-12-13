# hexciton: commutator [H, sigma] of many small complex matrices, 25 kernel
# variants (layouts, compile-time constants, loop permutations, final GPU kernel).
# Ported from hexciton-cuda (hexciton-omp has the same kernels inlined).
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VEC_LENGTH_AUTO = 4
const VEC_LENGTH = 4
const PACKAGES_PER_WG = 64
const NUM_SUB_GROUPS = 2
const CHUNK_SIZE = 16
const WARP_SIZE = 32
const NUM_ITERATIONS = 1001
const NUM_WARMUP = 1
const DIM = 7
const NUM = 2048
const DEFAULT_ALIGNMENT = 64

const HBAR = 1.0f0 / acos(-1.0f0)
const DT = 1.0f-3
const HDT = DT / HBAR

const NAMES = ["comm_empty", "comm_init", "comm_refactor", "comm_refactor_direct_store",
    "comm_aosoa_naive", "comm_aosoa_naive_constants", "comm_aosoa_naive_constants_perm",
    "comm_aosoa_naive_direct", "comm_aosoa_naive_constants_direct",
    "comm_aosoa_naive_constants_direct_perm", "comm_aosoa", "comm_aosoa_constants",
    "comm_aosoa_constants_perm", "comm_aosoa_direct", "comm_aosoa_constants_direct",
    "comm_aosoa_constants_direct_perm", "comm_manual_aosoa", "comm_manual_aosoa_constants",
    "comm_manual_aosoa_constants_perm", "comm_manual_aosoa_constants_prefetch",
    "comm_manual_aosoa_direct", "comm_manual_aosoa_constants_direct",
    "comm_manual_aosoa_constants_direct_prefetch", "comm_manual_aosoa_constants_direct_perm",
    "final_gpu_kernel"]
look_up(kid) = 0 <= kid <= 24 ? NAMES[kid + 1] : "unknown"

# dim is a run-time Int32 or Val(DIM) (the "_constants" kernels)
@inline dv(d::Int32) = d
@inline dv(::Val{D}) where {D} = Int32(D)

@inline comm_empty(g, sin, sout, ham) = nothing

# --- kernel 1: AoS complex, unscaled hamiltonian ---
@inline function comm_init(g, sin, sout, ham, dim::Int32)
    o = Int32(1)
    gid = (g - 1) % Int32
    sid = gid * dim * dim
    @inbounds for i in Int32(0):dim - o
        for j in Int32(0):dim - o
            tx = 0.0f0
            ty = 0.0f0
            for k in Int32(0):dim - o
                hik = 2 * (i * dim + k); skj = 2 * (sid + k * dim + j)
                sik = 2 * (sid + i * dim + k); hkj = 2 * (k * dim + j)
                tx += (ham[hik + 1] * sin[skj + 1] - sin[sik + 1] * ham[hkj + 1])
                tx -= (ham[hik + 2] * sin[skj + 2] - sin[sik + 2] * ham[hkj + 2])
                ty += (ham[hik + 1] * sin[skj + 2] - sin[sik + 1] * ham[hkj + 2])
                ty += (ham[hik + 2] * sin[skj + 1] - sin[sik + 2] * ham[hkj + 1])
            end
            ij = 2 * (sid + i * dim + j)
            sout[ij + 1] += HDT * ty
            sout[ij + 2] -= HDT * tx
        end
    end
    return nothing
end

# --- kernels 2, 3: real/imag interleaved (0-based offsets) ---
@inline function comm_refactor(g, sin, sout, ham, dim::Int32)
    o = Int32(1)
    sigma_id = ((g - 1) % Int32) * dim * dim * Int32(2)
    sr(i, j) = sigma_id + Int32(2) * (i * dim + j) + o
    si(i, j) = sigma_id + Int32(2) * (i * dim + j) + Int32(2)
    hr(i, j) = Int32(2) * (i * dim + j) + o
    hi(i, j) = Int32(2) * (i * dim + j) + Int32(2)
    @inbounds for i in Int32(0):dim - o
        for j in Int32(0):dim - o
            tmp_real = 0.0f0
            tmp_imag = 0.0f0
            for k in Int32(0):dim - o
                tmp_real += ham[hr(i, k)] * sin[sr(k, j)]
                tmp_real -= sin[sr(i, k)] * ham[hr(k, j)]
                tmp_real -= ham[hi(i, k)] * sin[si(k, j)]
                tmp_real += sin[si(i, k)] * ham[hi(k, j)]
                tmp_imag += ham[hr(i, k)] * sin[si(k, j)]
                tmp_imag -= sin[sr(i, k)] * ham[hi(k, j)]
                tmp_imag += ham[hi(i, k)] * sin[sr(k, j)]
                tmp_imag -= sin[si(i, k)] * ham[hr(k, j)]
            end
            sout[sr(i, j)] += HDT * tmp_imag
            sout[si(i, j)] -= HDT * tmp_real
        end
    end
    return nothing
end

@inline function comm_refactor_direct_store(g, sin, sout, ham, dim::Int32)
    o = Int32(1)
    sigma_id = ((g - 1) % Int32) * dim * dim * Int32(2)
    sr(i, j) = sigma_id + Int32(2) * (i * dim + j) + o
    si(i, j) = sigma_id + Int32(2) * (i * dim + j) + Int32(2)
    hr(i, j) = Int32(2) * (i * dim + j) + o
    hi(i, j) = Int32(2) * (i * dim + j) + Int32(2)
    # nvcc keeps sigma_out[(i, j)] in registers across k (__restrict__);
    # Julia cannot assume no aliasing, so do it explicitly (same arithmetic).
    @inbounds for i in Int32(0):dim - o
        for j in Int32(0):dim - o
            re = sout[sr(i, j)]
            im = sout[si(i, j)]
            for k in Int32(0):dim - o
                re += ham[hr(i, k)] * sin[si(k, j)]
                re -= sin[sr(i, k)] * ham[hi(k, j)]
                re += ham[hi(i, k)] * sin[sr(k, j)]
                re -= sin[si(i, k)] * ham[hr(k, j)]
                im -= ham[hr(i, k)] * sin[sr(k, j)]
                im += sin[sr(i, k)] * ham[hr(k, j)]
                im += ham[hi(i, k)] * sin[si(k, j)]
                im -= sin[si(i, k)] * ham[hi(k, j)]
            end
            sout[sr(i, j)] = re
            sout[si(i, j)] = im
        end
    end
    return nothing
end

# --- kernels 4-23: AoSoA packages of 4 matrices, SoA hamiltonian ---
# W = 1: one work item per matrix (lane of a package; kernels 4-15; the 2D
# launches 10-15 map threadIdx.x/y to the same package and lane as 1D gid).
# W = 4: one work item per package, float4 vectors as 4-tuples (16-23).
@inline ld(::Val{1}, a, off) = @inbounds a[off + Int32(1)]
const F4 = NTuple{4, VecElement{Float32}}  # float4: 16-byte loads/stores
@inline function ld(::Val{4}, a, off)
    v = @inbounds a[(off >> 2) + Int32(1)]
    return (v[1].value, v[2].value, v[3].value, v[4].value)
end
@inline st!(::Val{1}, a, off, v) = (@inbounds a[off + Int32(1)] = v; nothing)
@inline function st!(::Val{4}, a, off, v)
    @inbounds a[(off >> 2) + Int32(1)] = (VecElement(v[1]), VecElement(v[2]), VecElement(v[3]), VecElement(v[4]))
    return nothing
end
@inline zv(::Val{1}) = 0.0f0
@inline zv(::Val{4}) = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
@inline add(a, b) = a .+ b
@inline sub(a, b) = a .- b
@inline mul(a, b) = a .* b

@inline function pkg_base(::Val{1}, gid::Int32, d::Int32)
    (gid ÷ Int32(VEC_LENGTH_AUTO)) * Int32(VEC_LENGTH_AUTO * 2) * d * d + gid % Int32(VEC_LENGTH_AUTO)
end
@inline pkg_base(::Val{4}, gid::Int32, d::Int32) = gid * d * d * Int32(2 * VEC_LENGTH)

# MODE 0: tmp accumulators; 1: permuted loops with temporaries (read-modify-
# write of sigma_out per k); 2: direct store; 3: direct store, permuted.
@inline function comm_aosoa(g, sin, sout, ham, dim, w::Val{W}, ::Val{MODE}) where {W, MODE}
    o = Int32(1)
    d = dv(dim)
    base = pkg_base(w, (g - 1) % Int32, d)
    sr(i, j) = base + Int32(2 * 4) * (d * i + j)
    si(i, j) = base + Int32(2 * 4) * (d * i + j) + Int32(4)
    hr(i, j) = @inbounds ham[i * d + j + o]
    hi(i, j) = @inbounds ham[d * d + i * d + j + o]
    S(x) = ld(w, sin, x)
    if MODE == 0 || MODE == 2
        for i in Int32(0):d - o
            for j in Int32(0):d - o
                if MODE == 0
                    tmp_real = zv(w)
                    tmp_imag = zv(w)
                    for k in Int32(0):d - o
                        tmp_imag = sub(tmp_imag, mul(hr(i, k), S(sr(k, j))))
                        tmp_imag = add(tmp_imag, mul(S(sr(i, k)), hr(k, j)))
                        tmp_imag = add(tmp_imag, mul(hi(i, k), S(si(k, j))))
                        tmp_imag = sub(tmp_imag, mul(S(si(i, k)), hi(k, j)))
                        tmp_real = add(tmp_real, mul(hr(i, k), S(si(k, j))))
                        tmp_real = sub(tmp_real, mul(S(sr(i, k)), hi(k, j)))
                        tmp_real = add(tmp_real, mul(hi(i, k), S(sr(k, j))))
                        tmp_real = sub(tmp_real, mul(S(si(i, k)), hr(k, j)))
                    end
                    st!(w, sout, sr(i, j), add(ld(w, sout, sr(i, j)), tmp_real))
                    st!(w, sout, si(i, j), add(ld(w, sout, si(i, j)), tmp_imag))
                else  # direct store: sigma_out[(i, j)] kept in registers across k (see kernel 3)
                    re = ld(w, sout, sr(i, j))
                    im = ld(w, sout, si(i, j))
                    for k in Int32(0):d - o
                        im = sub(im, mul(hr(i, k), S(sr(k, j))))
                        im = add(im, mul(S(sr(i, k)), hr(k, j)))
                        im = add(im, mul(hi(i, k), S(si(k, j))))
                        im = sub(im, mul(S(si(i, k)), hi(k, j)))
                        re = add(re, mul(hr(i, k), S(si(k, j))))
                        re = sub(re, mul(S(sr(i, k)), hi(k, j)))
                        re = add(re, mul(hi(i, k), S(sr(k, j))))
                        re = sub(re, mul(S(si(i, k)), hr(k, j)))
                    end
                    st!(w, sout, sr(i, j), re)
                    st!(w, sout, si(i, j), im)
                end
            end
        end
    else
        for i in Int32(0):d - o
            for k in Int32(0):d - o
                ham_real_tmp = hr(i, k)
                ham_imag_tmp = hi(i, k)
                sigma_real_tmp = S(sr(i, k))
                sigma_imag_tmp = S(si(i, k))
                for j in Int32(0):d - o
                    oi = si(i, j); orr = sr(i, j)
                    # MODE 1 and 3 (direct store, permuted) do the same operations per
                    # element; with __restrict__ nvcc also keeps them in registers.
                    tmp_real = ld(w, sout, orr)
                    tmp_imag = ld(w, sout, oi)
                    tmp_imag = sub(tmp_imag, mul(ham_real_tmp, S(sr(k, j))))
                    tmp_imag = add(tmp_imag, mul(sigma_real_tmp, hr(k, j)))
                    tmp_imag = add(tmp_imag, mul(ham_imag_tmp, S(si(k, j))))
                    tmp_imag = sub(tmp_imag, mul(sigma_imag_tmp, hi(k, j)))
                    tmp_real = add(tmp_real, mul(ham_real_tmp, S(si(k, j))))
                    tmp_real = sub(tmp_real, mul(sigma_real_tmp, hi(k, j)))
                    tmp_real = add(tmp_real, mul(ham_imag_tmp, S(sr(k, j))))
                    tmp_real = sub(tmp_real, mul(sigma_imag_tmp, hr(k, j)))
                    st!(w, sout, orr, tmp_real)
                    st!(w, sout, oi, tmp_imag)
                end
            end
        end
    end
    return nothing
end

# --- kernel 24: final_gpu_kernel. Its shared memory only caches the
# hamiltonian and the block's sigma tiles: read them from global memory.
# One work item per (sub-group chunk, matrix element ij), ij < DIM*DIM.
@inline function final_gpu_kernel(g, sin, sout, ham, num::Int32)
    o = Int32(1)
    t = (g - 1) % Int32
    c, ij = divrem(t, Int32(DIM * DIM))
    i, j = divrem(ij, Int32(DIM))
    start = c * Int32(CHUNK_SIZE)
    stop = min(num, start + Int32(CHUNK_SIZE))
    sid(i, j, m) = Int32(2) * (m * Int32(DIM * DIM) + (i * Int32(DIM) + j))
    m = start
    @inbounds while m < stop
        a = sid(i, j, m); b = sid(i, j, m + o)
        # snew1 = (re m, re m+1), snew2 = (im m, im m+1)
        n1x = sout[a + 1]; n2x = sout[a + 2]
        n1y = sout[b + 1]; n2y = sout[b + 2]
        for k in Int32(0):Int32(DIM - 1)
            ik = Int32(2) * (i * Int32(DIM) + k)
            kj = Int32(2) * (k * Int32(DIM) + j)
            hrik = ham[ik + 1]; hiik = ham[ik + 2]
            hrkj = ham[kj + 1]; hikj = ham[kj + 2]
            p = sid(k, j, m); q = sid(k, j, m + o)
            s1x = sin[p + 1]; s1y = sin[q + 1]
            s2x = sin[p + 2]; s2y = sin[q + 2]
            n1x += hrik * s2x; n1y += hrik * s2y
            n1x += hiik * s1x; n1y += hiik * s1y
            n2x -= hrik * s1x; n2y -= hrik * s1y
            n2x += hiik * s2x; n2y += hiik * s2y
            p = sid(i, k, m); q = sid(i, k, m + o)
            s1x = sin[p + 1]; s1y = sin[q + 1]
            s2x = sin[p + 2]; s2y = sin[q + 2]
            n1x -= hrkj * s2x; n1y -= hrkj * s2y
            n1x += hikj * s1x; n1y += hikj * s1y
            n2x += hrkj * s1x; n2y += hrkj * s1y
            n2x -= hikj * s2x; n2y -= hikj * s2y
        end
        sout[a + 1] = n1x; sout[a + 2] = n2x
        sout[b + 1] = n1y; sout[b + 2] = n2y
        m += Int32(2)
    end
    return nothing
end

function launch(kid, d_in, d_out, d_ham, dim::Int32, num::Int32)
    nw = Int(num)  # one work item per matrix (num / (4 * 64) blocks of 256)
    np = Int(num) ÷ (VEC_LENGTH * VEC_LENGTH) * VEC_LENGTH  # packages (blocks of VEC_LENGTH)
    a = (d_in, d_out, d_ham)
    V = Val(DIM)
    if kid == 0
        JACC.parallel_for(range = nw, f = comm_empty, args = a, sync = false, shmem_size = 0, threads = 256)
    elseif kid == 1
        JACC.parallel_for(range = nw, f = comm_init, args = (a..., dim), sync = false, shmem_size = 0, threads = 256)
    elseif kid == 2
        JACC.parallel_for(range = nw, f = comm_refactor, args = (a..., dim), sync = false, shmem_size = 0, threads = 256)
    elseif kid == 3
        JACC.parallel_for(range = nw, f = comm_refactor_direct_store, args = (a..., dim), sync = false, shmem_size = 0, threads = 256)
    elseif 4 <= kid <= 15
        r = (kid - 4) % 6  # naive, constants, constants_perm, direct, constants_direct, constants_direct_perm
        d = r in (0, 3) ? dim : V
        mode = (0, 0, 1, 2, 2, 3)[r + 1]
        JACC.parallel_for(range = nw, f = comm_aosoa, args = (a..., d, Val(1), Val(mode)),
                          sync = false, shmem_size = 0, threads = 256)
    elseif 16 <= kid <= 23
        r = kid - 16  # manual, constants, constants_perm, constants_prefetch, direct, constants_direct, constants_direct_prefetch, constants_direct_perm
        d = r in (0, 4) ? dim : V
        mode = (0, 0, 1, 0, 2, 2, 2, 3)[r + 1]
        a4 = (reinterpret(F4, d_in), reinterpret(F4, d_out), d_ham)
        JACC.parallel_for(range = np, f = comm_aosoa, args = (a4..., d, Val(4), Val(mode)),
                          sync = false, shmem_size = 0, threads = VEC_LENGTH)
    elseif kid == 24
        nchunks = Int(num) ÷ (NUM_SUB_GROUPS * CHUNK_SIZE) * NUM_SUB_GROUPS
        JACC.parallel_for(range = nchunks * DIM * DIM, f = final_gpu_kernel, args = (a..., num),
                          sync = false, shmem_size = 0, threads = 64)
    else
        print(stderr, "ERROR: **** benchmark kernel unavailable **** \n")
    end
end

# ---- host side (utils.cu, reference.cu) ----
function initialise_sigma!(sigma_in, sigma_out, dim, num)
    size_sigma = dim * dim
    for sigma_id in 0:num - 1, i in 0:size_sigma - 1
        x = Float32(sigma_id) / Float32(num)
        y = Float32(i) / Float32(size_sigma)
        sigma_in[sigma_id * size_sigma + i + 1] = ComplexF32(x - y, y - x)
        sigma_out[sigma_id * size_sigma + i + 1] = ComplexF32(0, 0)
    end
end

function initialise_hamiltonian!(h, dim)
    size = dim * dim
    for i in 0:size - 1
        h[i + 1] = ComplexF32(Float32(1.0 - Float32(i) / Float32(size)), 0.0f0)
    end
end

transform_matrix_scale_aos!(m, dim) = (for i in 1:dim * dim; m[i] *= HDT; end)

function transform_matrix_aos_to_soa!(m, dim)
    size = dim * dim
    tmp = copy(m)
    r = reinterpret(Float32, m)
    for i in 0:dim - 1, j in 0:dim - 1
        r[i * dim + j + 1] = real(tmp[i * dim + j + 1])
        r[size + i * dim + j + 1] = imag(tmp[i * dim + j + 1])
    end
end

function transform_matrices_aos_to_aosoa!(m, dim, num, vl)
    tmp = copy(m)
    r = reinterpret(Float32, m)
    for n in 0:num - 1, i in 0:dim - 1, j in 0:dim - 1
        pkg = (n ÷ vl) * vl * 2 * dim * dim
        re = pkg + 2 * vl * (dim * i + j) + n % vl
        r[re + 1] = real(tmp[n * dim * dim + i * dim + j + 1])
        r[re + vl + 1] = imag(tmp[n * dim * dim + i * dim + j + 1])
    end
end

function commutator_reference!(sigma_in, sigma_out, h, dim, num)
    Threads.@threads for n in 0:num - 1
        sid = n * dim * dim
        for i in 0:dim - 1, j in 0:dim - 1
            tmp = ComplexF32(0)
            for k in 0:dim - 1
                tmp += h[i * dim + k + 1] * sigma_in[sid + k * dim + j + 1] -
                       sigma_in[sid + i * dim + k + 1] * h[k * dim + j + 1]
            end
            sigma_out[sid + i * dim + j + 1] -= ComplexF32(0, 1) * HDT * tmp
        end
    end
end

cabsf(z::ComplexF32) = ccall((:hypotf, "libm.so.6"), Float32, (Float32, Float32), real(z), imag(z))

function compare_matrices(a, b)
    deviation = 0.0f0
    for i in eachindex(a)
        deviation += cabsf(a[i] - b[i])
    end
    return deviation
end

const TRANSFORM_SIGMA = [false; false; false; false; fill(true, 20); false]

function benchmark(sigma_in, sigma_out, hamiltonian, sigma_reference, dim, num, kid)
    size_sigma = length(sigma_in)
    initialise_hamiltonian!(hamiltonian, dim)
    kid >= 3 && transform_matrix_scale_aos!(hamiltonian, dim)
    TRANSFORM_SIGMA[kid + 1] && transform_matrix_aos_to_soa!(hamiltonian, dim)
    initialise_sigma!(sigma_in, sigma_out, dim, num)
    ref_t = copy(sigma_reference)
    if TRANSFORM_SIGMA[kid + 1]
        vl = kid <= 15 ? VEC_LENGTH_AUTO : VEC_LENGTH
        transform_matrices_aos_to_aosoa!(ref_t, dim, num, vl)
        transform_matrices_aos_to_aosoa!(sigma_in, dim, num, vl)
    end
    ham = collect(reinterpret(Float32, hamiltonian))
    sin = collect(reinterpret(Float32, sigma_in))
    sout = collect(reinterpret(Float32, sigma_out))
    d_ham = JACC.array(ham)
    d_in = JACC.array(sin)
    d_out = JACC.array(sout)
    dim32, num32 = Int32(dim), Int32(num)

    # JIT warm-up (CUDA's first timed iteration loads the module instead)
    launch(kid, d_in, d_out, d_ham, dim32, num32)
    work = () -> launch(kid, d_in, d_out, d_ham, dim32, num32)
    elapsed_ns(work)

    total_time = 0
    for _ in 1:NUM_ITERATIONS
        copyto!(d_out, sout)  # clear output
        total_time += Int(elapsed_ns(work))
    end
    @printf("Total execution time of kernel %s : %g (s)\n", look_up(kid), total_time * 1e-9)

    if kid > 0
        copyto!(sout, d_out)
        sigma_out .= reinterpret(ComplexF32, sout)
        deviation = compare_matrices(sigma_out, ref_t)
        @printf("Deviation of kernel %s: %g", look_up(kid), deviation)
    else
        @printf("Deviation of kernel %sN/A", look_up(kid))
    end
    print("\n\n")
    return total_time
end

function main(args)
    println("VEC_LENGTH_AUTO:      ", VEC_LENGTH_AUTO)
    println("VEC_LENGTH:           ", VEC_LENGTH)
    println("PACKAGES_PER_WG:      ", PACKAGES_PER_WG)
    println("NUM_SUB_GROUPS:       ", NUM_SUB_GROUPS)
    println("CHUNK_SIZE:           ", CHUNK_SIZE)
    println("WARP_SIZE:            ", WARP_SIZE)
    println("NAIVE_WG_LIMIT:       undefined")
    println("DIM:                  ", DIM)
    println("NUM:                  ", NUM)
    println("NUM_ITERATIONS:       ", NUM_ITERATIONS)
    println("NUM_WARMUP:           ", NUM_WARMUP)
    println("DEFAULT_ALIGNMENT:    ", DEFAULT_ALIGNMENT)
    println("VEC_LIB:              NO_VEC_LIB")
    println("USE_VCL_ORIGINAL      undefined")
    println("USE_INITZERO:         undefined")

    dim, num = DIM, NUM
    size_sigma = dim * dim * num
    hamiltonian = Vector{ComplexF32}(undef, dim * dim)
    sigma_in = Vector{ComplexF32}(undef, size_sigma)
    sigma_out = Vector{ComplexF32}(undef, size_sigma)

    initialise_hamiltonian!(hamiltonian, dim)
    initialise_sigma!(sigma_in, sigma_out, dim, num)
    commutator_reference!(sigma_in, sigma_out, hamiltonian, dim, num)
    sigma_reference = copy(sigma_out)

    ktime = 0
    for kid in 0:24
        ktime += benchmark(sigma_in, sigma_out, hamiltonian, sigma_reference, dim, num, kid)
    end
    @printf("Total kernel time for all benchmarks %lf (s)\n", ktime * 1e-9)
end

main(ARGS)
