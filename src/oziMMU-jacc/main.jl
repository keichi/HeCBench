import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Ozaki-scheme emulated DGEMM (ozIMMU_H), from oziMMU-cuda.
# Library calls:
#   cublasGemmEx (Int8 x Int8 -> Int32, COMPUTE_32I, op T/N, beta 0/1)
#     -> mul!(C32, transpose(A8), B8, 1, beta) on reshaped views (CUDA.jl: cublasGemmEx 32I,
#        since m, n, k are multiples of 4: the padded leading dimension guarantees k)
#   cublasDgemm -> mul! on Float64 matrices
# split_nearest_kernel (one block per row: shuffle/shared amax reduction, then a strided
# split loop) -> maximum!(abs, ...) along the row dimension (GPUArrays reduction; max is
# exact) and one JACC item per (row, element).

# std::uniform_real_distribution<double> (two mt19937 draws), from lci-jacc
function uniform_double(g::MT19937, a::Float64, b::Float64)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return (b - a) * u + a
end

function get_bits_per_int8(k::UInt32)
    k == 0 && return UInt32(0)
    log2_k = UInt32(0)
    while (UInt32(1) << (log2_k + 1)) <= k
        log2_k += 1
    end
    (UInt32(1) << log2_k) != k && (log2_k += 1)
    v = (UInt32(31) - log2_k) ÷ UInt32(2)
    return v < 7 ? v : UInt32(7)
end

function ceil_log2(k::UInt32)
    l = UInt32(0)
    while (UInt32(1) << l) < k
        l += 1
    end
    return l
end

padded_ld(n) = ((n + UInt32(3)) ÷ UInt32(4)) * UInt32(4)

@inline function get_exp_npt(x::Float64)
    x *= 18014398509481984.0  # 2^54
    bits = reinterpret(UInt64, x)
    exponent = Int16((bits >> 52) & 0x7FF) - Int16(1077)
    return exponent + Int16((bits & 0xFFFFFFFFFFFFF) != 0)
end

# one item per (row, element i < ldo); element 0 also stores the row's base scale
@inline function split_kernel(idx, out, sft, amax, ldo, m, n, input, ld, num_split, bits, col_major)
    g = idx - 1
    row = g ÷ ldo
    i = g - row * ldo
    log2_npt = Int(get_exp_npt(amax[row+1]))
    t = ldexp(1.5, 53 - Int(bits) + log2_npt)
    s_inc = Float64(UInt32(1) << bits)
    s = ldexp(s_inc, -1 - log2_npt)
    t_inc = 1.0 / s_inc
    N = m * ldo
    o = row * ldo + i + 1
    if i < n
        a = input[col_major ? (i * ld + row + 1) : (i + row * ld + 1)]
        tt = t; ss = s
        for si in 0:num_split-1
            hi = a + tt
            a_i = hi - tt
            a -= a_i
            out[o+N*si] = unsafe_trunc(Int32, a_i * ss) % Int8
            tt *= t_inc
            ss *= s_inc
        end
    else
        for si in 0:num_split-1
            out[o+N*si] = Int8(0)
        end
    end
    i == 0 && (sft[row+1] = 1.0 / s)
    return nothing
end

@inline function accumulate_ef_kernel(tid, m, f64, i32, sft_a, sft_b, scale)
    t = Int32(tid - 1)
    ni = t ÷ m
    mi = t - ni * m
    f64[tid] += Float64(i32[tid]) * sft_a[mi+1] * sft_b[ni+1] * scale
    return nothing
end

@inline init_buffer_kernel(i, p) = (p[i] = 0.0; nothing)

function ozimmu_gemm(m, n, k, num_split, dA, dB, dC, a_slices, b_slices, sft_a, sft_b, c_i32, amax_a, amax_b)
    bits = get_bits_per_int8(UInt32(k))
    ldo = Int(padded_ld(UInt32(k)))
    slice_a = m * ldo
    slice_b = n * ldo
    mn = m * n

    # 1. round-to-nearest split of A (rows of column-major m x k) and B (columns of k x n)
    maximum!(abs, amax_a, reshape(dA, m, k))
    maximum!(abs, amax_b, reshape(dB, k, n))
    JACC.parallel_for(range = m * ldo, f = split_kernel,
                      args = (a_slices, sft_a, amax_a, ldo, m, k, dA, m, num_split, bits, true),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = n * ldo, f = split_kernel,
                      args = (b_slices, sft_b, amax_b, ldo, n, k, dB, k, num_split, bits, false),
                      sync = false, shmem_size = 0)

    JACC.parallel_for(range = mn, f = init_buffer_kernel, args = (dC,), sync = false, shmem_size = 0)

    lim_bits = 31 - 2 * Int(bits) - Int(ceil_log2(UInt32(k)))
    group_cap = lim_bits <= 0 ? 1 : (1 << lim_bits)

    for sum in 2:num_split+1
        scale = ldexp(1.0, -Int(bits) * (sum - 2))
        in_group = 0
        for j in 1:sum-1
            sa = j - 1
            sb = sum - 1 - j
            (sa >= num_split || sb >= num_split) && continue
            beta_i = in_group == 0 ? Int32(0) : Int32(1)
            Aop = transpose(reshape(view(a_slices, sa*slice_a+1:(sa+1)*slice_a), ldo, m))
            rem = n; offset = 0
            while rem > 0
                nn = rem <= 12288 ? rem : 8192
                Bv = reshape(view(b_slices, sb*slice_b+offset*ldo+1:sb*slice_b+(offset+nn)*ldo), ldo, nn)
                Cv = reshape(view(c_i32, offset*m+1:(offset+nn)*m), m, nn)
                mul!(Cv, Aop, Bv, Int32(1), beta_i)
                offset += nn
                rem -= nn
            end
            in_group += 1
            if in_group == group_cap || j == sum - 1
                JACC.parallel_for(range = mn, f = accumulate_ef_kernel,
                                  args = (Int32(m), dC, c_i32, sft_a, sft_b, scale), sync = false, shmem_size = 0)
                in_group = 0
            end
        end
    end
    return nothing
end

function reference!(C, m, n, k, A, B)
    Threads.@threads for j in 0:n-1
        for i in 0:m-1
            acc = 0.0
            for p in 0:k-1
                acc += A[p*m+i+1] * B[j*k+p+1]
            end
            C[j*m+i+1] = acc
        end
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <matrix size> <num split> <repeat>\n", PROGRAM_FILE)
        @printf("  emulated DGEMM C = A * B for square matrices of the given size\n")
        return 1
    end
    N = parse(Int, args[1])
    num_split = parse(Int, args[2])
    repeat = parse(Int, args[3])
    m = n = k = N
    mk = m * k; kn = k * n; mn = m * n

    @printf("Matrix size: %u x %u x %u, INT8 slices: %u, bits/int8: %u\n", m, n, k,
            num_split, get_bits_per_int8(UInt32(k)))

    gen = MT19937(123)
    A = [uniform_double(gen, -1.0, 1.0) for _ in 1:mk]
    B = [uniform_double(gen, -1.0, 1.0) for _ in 1:kn]
    C = Vector{Float64}(undef, mn)
    C_ref = Vector{Float64}(undef, mn)

    dA = JACC.array(A)
    dB = JACC.array(B)
    dC = JACC.array(Float64, mn)
    ld_int8 = Int(padded_ld(UInt32(k)))
    a_slices = JACC.array(Int8, num_split * m * ld_int8)
    b_slices = JACC.array(Int8, num_split * n * ld_int8)
    sft_a = JACC.array(Float64, m)
    sft_b = JACC.array(Float64, n)
    c_i32 = JACC.array(Int32, mn)
    amax_a = JACC.array(Float64, m, 1)
    amax_b = JACC.array(Float64, 1, n)

    Am = reshape(dA, m, k); Bm = reshape(dB, k, n); Cm = reshape(dC, m, n)
    mul!(Cm, Am, Bm)
    copyto!(C_ref, dC)

    if N <= 512
        C_host = Vector{Float64}(undef, mn)
        reference!(C_host, m, n, k, A, B)
        max_rel = 0.0
        for i in 1:mn
            d = abs(C_host[i] - C_ref[i])
            r = d / (abs(C_host[i]) + 1e-30)
            r > max_rel && (max_rel = r)
        end
        @printf("cuBLAS DGEMM max relative error vs host: %e\n", max_rel)
    end

    ozimmu_gemm(m, n, k, num_split, dA, dB, dC, a_slices, b_slices, sft_a, sft_b, c_i32, amax_a, amax_b)
    JACC.synchronize()
    copyto!(C, dC)

    max_rel = 0.0; max_abs = 0.0
    for i in 1:mn
        d = abs(C[i] - C_ref[i])
        d > max_abs && (max_abs = d)
        r = d / (abs(C_ref[i]) + 1e-30)
        r > max_rel && (max_rel = r)
    end
    @printf("Emulated DGEMM vs cuBLAS DGEMM: max abs error = %e, max rel error = %e\n", max_abs, max_rel)

    # the correctness call above is the warm-up
    JACC.synchronize()
    start = time_ns()
    for r in 1:repeat
        ozimmu_gemm(m, n, k, num_split, dA, dB, dC, a_slices, b_slices, sft_a, sft_b, c_i32, amax_a, amax_b)
    end
    JACC.synchronize()
    ms = (time_ns() - start) * 1e-6 / repeat
    gflops = 2.0 * m * n * k / (ms * 1e6)
    @printf("Average execution time of emulated DGEMM: %f (ms), %.2f GFLOPS\n", ms, gflops)

    mul!(Cm, Am, Bm)  # warmup
    JACC.synchronize()
    start = time_ns()
    for r in 1:repeat
        mul!(Cm, Am, Bm)
    end
    JACC.synchronize()
    blas_ms = (time_ns() - start) * 1e-6 / repeat
    blas_gflops = 2.0 * m * n * k / (blas_ms * 1e6)
    @printf("Average execution time of cuBLAS DGEMM: %f (ms), %.2f GFLOPS\n", blas_ms, blas_gflops)
    return 0
end

main(ARGS)
