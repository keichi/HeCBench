# Port of pcc-cuda (Pearson correlation matrix of N time series): the
# cublasSgemm(T, N) on column blocks of the normalised data is
# LinearAlgebra.mul!(C, transpose(A), B) on JACC arrays (cuBLAS on CUDA),
# cublasSetMatrix is a plain copy, and the upper-triangle extraction kernels
# are JACC kernels. Output: checksum only, as in the original.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const FREE_MEMORY = UInt64(1024) * 1024 * 1024 * 4  # device.h

remaining_B(N, available_memory) = available_memory ÷ (UInt64(N) * 2)

function preprocessing!(data, N, L)
    for i in 0:N-1
        o = i * L
        sum1 = 0.0; sum2 = 0.0
        for l in 1:L
            sum1 += data[o+l]
        end
        sum1 /= L
        for l in 1:L
            sum2 += (data[o+l] - sum1) * (data[o+l] - sum1)
        end
        sum2 = sqrt(sum2)
        for l in 1:L
            data[o+l] = sum2 != 0 ? Float32((data[o+l] - sum1) / sum2) : 0.0f0
        end
    end
end

# ker (n1 == n) and ker2: one item per element of the n1 x n block of
# correlations (column-major, leading dimension n1), upper triangle packed
@inline function ker2(idx, cormat, upper, n1, n)
    i, j = divrem((idx - 1) % Int32, n)
    if i < j && i < n1
        t = Int64(n) * i - Int64(i) * (i + 1) ÷ 2 + j - i - 1
        @inbounds upper[t+1] = cormat[Int64(j)*n1+i+1]
    end
    return nothing
end

# column-major r x c matrix on the elements of `a` starting at offset `off`
mat(a, off, r, c) = reshape(view(a, off+1:off+r*c), r, c)

function gemm_and_extract!(dev_data, so_far, L, block, N_prime, upper_host, host_off)
    M1 = UInt64(N_prime) * block - UInt64(block) * (block + 1) ÷ 2
    dev_cormat = JACC.array(Float32, block * N_prime)
    dev_upper = JACC.array(Float32, Int(M1))
    A = mat(dev_data, so_far * L, L, block)
    B = mat(dev_data, so_far * L, L, N_prime)
    C = mat(dev_cormat, 0, block, N_prime)
    gemm_time = elapsed_ns(() -> mul!(C, transpose(A), B))
    extract_time = elapsed_ns() do
        JACC.parallel_for(range = block * N_prime, f = ker2,
                          args = (dev_cormat, dev_upper, Int32(block), Int32(N_prime)),
                          sync = false, shmem_size = 0)
    end
    M1 > 0 && copyto!(upper_host, host_off + 1, dev_upper, 1, Int(M1))
    finalize(dev_cormat); finalize(dev_upper)
    return gemm_time, extract_time, M1
end

function CorMat_singlePass(upper_tri, data, N, L)
    preprocessing!(data, N, L)
    dev_data = JACC.array(data)
    gemm_time, extract_time, _ = gemm_and_extract!(dev_data, 0, L, N, N, upper_tri, 0)
    println("Kernel time (s)")
    @printf("GEMM: %g, Extract upper triangle: %g\n", gemm_time * 1e-9, extract_time * 1e-9)
end

function CorMat_multiPass(upper_tri, data, N, L)
    preprocessing!(data, N, L)
    dev_data = JACC.array(data)
    available_memory = FREE_MEMORY ÷ 4 - UInt64(N) * L
    block = Int(remaining_B(N, available_memory) % Int32)
    N_prime = N
    temp3 = UInt64(0)
    so_far = 0
    gemm_time = UInt64(0); extract_time = UInt64(0)
    flag = true
    while flag
        block == N_prime && (flag = false)  # last chunk
        g, e, M1 = gemm_and_extract!(dev_data, so_far, L, block, N_prime, upper_tri, temp3)
        gemm_time += g; extract_time += e
        temp3 += M1
        so_far += block
        if N_prime > block
            N_prime -= block
            block = Int(remaining_B(N_prime, available_memory) % Int32)
            N_prime < block && (block = N_prime)
        end
    end
    println("Total Kernel time (s)")
    @printf("GEMM: %g, Extract upper triangle: %g\n", gemm_time * 1e-9, extract_time * 1e-9)
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <Number of voxels> <Length of time series>")
        exit(1)
    end
    N = parse(Int, args[1])
    L = parse(Int, args[2])
    print("Number of voxels: $N  Length of time series: $L\n\n")

    g = MinStdRand0(123)
    data = Vector{Float32}(undef, L * N)
    for k in 0:N-1, l in 0:L-1
        data[k*L+l+1] = uniform_float(g, -6.0f0, 6.0f0)
    end

    M11 = UInt64(N - 1) * N ÷ 2
    upper_tri = zeros(Float32, Int(M11))

    # JIT warm-up (mul! wrappers and the extraction kernel), untimed
    let w = JACC.array(rand(Float32, 2 * 3)), u = zeros(Float32, 1)
        gemm_and_extract!(w, 0, 3, 2, 2, u, 0)
    end

    print("\nComputing correlations ...\n")
    app_memory = UInt64(4) * (UInt64(N) * L + UInt64(N) * N + M11)
    start = time_ns()
    if app_memory < FREE_MEMORY
        CorMat_singlePass(upper_tri, data, N, L)
    else
        CorMat_multiPass(upper_tri, data, N, L)
    end
    t = time_ns() - start
    @printf("\nRunning time for computing correlations: \n%g (s)\n", Float32(t) * 1.0f-9)

    checksum = 0.0
    for v in upper_tri
        checksum += v
    end
    @printf("Checksum: %g\n", checksum)

    if N < 100 && L < 100
        print("\nWriting correlation values into the text file ... \n")
        open("corrs.txt", "w") do f
            for v in upper_tri
                @printf(f, "%g\n", v)
            end
        end
        print("\nCorrelations are stored into the text file corrs.txt \n")
    end
end

main(ARGS)
