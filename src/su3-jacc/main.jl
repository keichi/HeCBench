# su3: SU(3) matrix-matrix multiply on a 4D lattice (MILC). Ported from su3-omp,
# with the CUDA build's settings (PRECISION=1, MILC_COMPLEX).
# Usage: julia --project=../jacc-common main.jl [-i iterations] [-l lattice dimension]
#        [-t threads per workgroup] [-d device] [-v verbosity level] [-w warmups]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Complx = ComplexF32
# C `site` (PRECISION 1): su3_matrix link[4] (36 complex), x, y, z, t, index,
# parity, int pad[2]: 320 bytes, kept as 40 complex slots per site.
const SITE = 40
const SITE_BYTES = 320
const MAT_BYTES = 72
const THREADS_PER_SITE = 36

# c(k,l) += a(k,m) * b(m,l) (CMULSUM); fma selects muladd as nvcc contracts
@inline function cmulsum(a::Complx, b::Complx, c::Complx, fma::Bool)
    if fma
        return Complx(real(c) + muladd(real(a), real(b), -(imag(a) * imag(b))),
                      imag(c) + muladd(real(a), imag(b), imag(a) * real(b)))
    else
        return Complx(real(c) + (real(a) * real(b) - imag(a) * imag(b)),
                      imag(c) + (real(a) * imag(b) + imag(a) * real(b)))
    end
end

@inline function k_mat_nn(id, a, b, c)
    t = (id - 1) % Int32
    i = Core.Intrinsics.sdiv_int(t, Int32(36))
    r = t - i * Int32(36)
    j = Core.Intrinsics.sdiv_int(r, Int32(9))
    kl = r - j * Int32(9)
    k = Core.Intrinsics.sdiv_int(kl, Int32(3))
    l = kl - k * Int32(3)
    cc = Complx(0, 0)
    abase = i * Int32(SITE) + j * Int32(9) + k * Int32(3) + Int32(1)
    bbase = j * Int32(9) + l + Int32(1)
    for m in Int32(0):Int32(2)
        @inbounds cc = cmulsum(a[abase+m], b[bbase+m*Int32(3)], cc, true)
    end
    @inbounds c[abase+l] = cc
    return nothing
end

function main(args)
    iterations = 100
    ldim = 32
    threads_per_group = 128
    verbose = 1
    warmups = 1

    k = 1
    while k <= length(args)  # getopt ":hi:l:t:v:d:w:n:"
        a = args[k]
        (startswith(a, "-") && length(a) >= 2) || break
        ch = a[2]
        if ch == 'h'
            println(stderr, "Usage: main.jl [-i iterations] [-l lattice dimension] [-t threads per workgroup] [-d device] [-v verbosity level [0,1,2,3]] [-w warmups]")
            exit(1)
        end
        ch in "iltvdwn" || (k += 1; continue)
        if length(a) > 2
            val = a[3:end]
        else
            k += 1
            k <= length(args) || break
            val = args[k]
        end
        v = parse(Int, val)
        ch == 'i' && (iterations = v)
        ch == 'l' && (ldim = v)
        ch == 't' && (threads_per_group = v)
        ch == 'v' && (verbose = v)
        ch == 'w' && (warmups = v)
        k += 1
    end

    total_sites = ldim^4
    # make_lattice / init_link: every link element is 1, B is 1/3 (the other site fields are unused)
    h_a = zeros(Complx, SITE * total_sites)
    for i in 0:total_sites-1, e in 1:36
        h_a[i*SITE+e] = Complx(1.0, 0.0)
    end
    h_b = fill(Complx(Float32(1.0 / 3.0), 0.0f0), 36)

    if verbose >= 1
        @printf("Number of sites = %d^4\n", ldim)
        @printf("Executing %d iterations with %d warmups\n", iterations, warmups)
        threads_per_group != 0 && @printf("Threads per group = %d\n", threads_per_group)
    end

    # su3_mat_nn (mat_nn_cuda.hpp)
    tpb = threads_per_group == 0 ? THREADS_PER_SITE : threads_per_group
    d_a = JACC.array(h_a)
    d_b = JACC.array(h_b)
    d_c = JACC.array(Vector{Complx}(undef, SITE * total_sites))
    if verbose >= 1
        @printf("Number of blocks set to %d\n", total_sites)
        @printf("Threads per block set to %d\n", tpb)
    end
    # Only the first total_sites*36 of the CUDA grid's threads do work; launch just those.
    launch() = JACC.parallel_for(range = total_sites * 36, f = k_mat_nn, args = (d_a, d_b, d_c),
                                 sync = false, threads = tpb, shmem_size = 0)
    for _ in 1:warmups
        launch()
    end
    warmups == 0 && launch()  # JIT warm-up (the result does not depend on the launch count)
    t = elapsed_ns() do
        for _ in 1:iterations
            launch()
        end
    end
    ttotal = Float64(t ÷ 1000) / 1.0e6
    c = Array(d_c)

    verbose >= 1 && @printf("Total kernel execution time = %f (s)\n", ttotal)
    tflop = Float64(iterations) * total_sites * 864.0
    @printf("Total GFLOP/s = %.3f\n", tflop / ttotal / 1.0e9)
    memory_usage = Float64(SITE_BYTES) * (2 * total_sites) + MAT_BYTES * 4
    @printf("Total GByte/s (GPU memory)  = %.3f\n", iterations * memory_usage / ttotal / 1.0e9)
    flush(stdout)

    # Verification (assert in the original)
    almost_equal(x, y, tol) = !(isnan(x) || isnan(y)) && abs(x - y) < tol
    for i in 0:total_sites-1, j in 0:3, k in 0:2, l in 0:2
        cc = Complx(0, 0)
        for m in 0:2
            cc = cmulsum(h_a[i*SITE+j*9+k*3+m+1], h_b[j*9+m*3+l+1], cc, false)
        end
        v = c[i*SITE+j*9+k*3+l+1]
        if !(almost_equal(real(v), real(cc), 1e-6) && almost_equal(imag(v), imag(cc), 1e-6))
            println(stderr, "Assertion failed: almost_equal at site $i link $j e[$k][$l]")
            exit(1)
        end
    end

    if verbose >= 2
        @printf("Total allocation for matrices = %.3f MiB\n", memory_usage / 1048576.0)
        @printf("Approximate memory usage = %.3f MiB\n", Sys.maxrss() / 1048576.0)
    end
end

main(ARGS)
