# hpl: HPL 2.3 (High-Performance Linpack) on one process (P = Q = 1) with the
# DGEMM/DTRSM offload of hpl-cuda's src/cuda/cuda_dgemm.cpp: every large
# dgemm/dtrsm copies its operands (whole ld-high columns) to the device, runs
# the library call and copies the result back; small ones run on the host.
# Ported from hpl-cuda. Usage: julia --project=../jacc-common main.jl [HPL.dat]
# (default ./HPL.dat, else ../hpl-cuda/datafiles/HPL_small_gpu.dat, the file
# the Makefile's run copies to HPL.dat).
#
# Not ported (P = Q = 1 makes it unnecessary or it only orders work): MPI,
# process grids, broadcast topologies, lookahead (DEPTH), the panel
# factorization variants (PFACT/RFACT: one recursive right-looking variant
# with HPL's NDIV/NBMIN split and an unblocked base case), equilibration,
# swap variants. Only the first value of each of these is read (for the
# T/V label). Matrix generator (HPL_pdmatgen's LCG), timing, Gflops formula
# and the scaled residual check are HPL's.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# --- HPL_pdmatgen for one process: one 64-bit LCG stream in column-major order
const MULT = UInt64(1481765933) << 32 | UInt64(1284865837)
const IADD = UInt64(1)
const ISEED = 100

function matgen!(A::Matrix{Float64}, n, ncol)
    x = UInt64(ISEED) * MULT + IADD        # HPL_xjumpm(1, ...) from jseed
    @inbounds for j in 1:ncol, i in 1:n
        lo = Float64(x % UInt32); hi = Float64(x >> 32)
        A[i, j] = 0.5 - (lo / 2147483648.0 * 0.5 + hi) / 2147483648.0 * 0.5
        x = x * MULT + IADD
    end
    A
end

# --- hpl-cuda's dpcpp_dgemm / dpcpp_dtrsm (column-major, NoTrans only) ---
# Operands are (row, column) positions in the host matrix H; the device
# copies span n whole columns of height ld from that position, as in C.
const TEMPLATE = JACC.array(Float64[])

function to_dev(H, i, j, ncols)
    ld = size(H, 1); off = (j - 1) * ld + i
    len = min(ncols * ld, length(H) - off + 1)
    d = similar(TEMPLATE, ncols * ld)
    copyto!(d, 1, vec(H), off, len)
    d, off, len
end

function hpl_dgemm!(H, m, n, k, alpha, ia, ja, ib, jb, beta, ic, jc)
    (m == 0 || n == 0 || k == 0) && return
    A = view(H, ia:ia+m-1, ja:ja+k-1); B = view(H, ib:ib+k-1, jb:jb+n-1)
    C = view(H, ic:ic+m-1, jc:jc+n-1)
    if n < 64 || m < 128 || k < 128
        mul!(C, A, B, alpha, beta)
        return
    end
    ld = size(H, 1)
    dA, = to_dev(H, ia, ja, k); dB, = to_dev(H, ib, jb, n)
    dC, offc, lenc = to_dev(H, ic, jc, n)
    mul!(view(reshape(dC, ld, n), 1:m, :), view(reshape(dA, ld, k), 1:m, :),
         view(reshape(dB, ld, n), 1:k, :), alpha, beta)
    copyto!(vec(H), offc, dC, 1, lenc)
    finalize(dA); finalize(dB); finalize(dC)
end

function hpl_dtrsm!(H, m, n, ia, ja, ib, jb)   # B = L^{-1} B, L unit lower m x m
    (m == 0 || n == 0) && return
    if m < 512 || n < 2m
        ldiv!(UnitLowerTriangular(view(H, ia:ia+m-1, ja:ja+m-1)), view(H, ib:ib+m-1, jb:jb+n-1))
        return
    end
    ld = size(H, 1)
    dA, = to_dev(H, ia, ja, m); dB, offb, lenb = to_dev(H, ib, jb, n)
    ldiv!(UnitLowerTriangular(view(reshape(dA, ld, m), 1:m, :)), view(reshape(dB, ld, n), 1:m, :))
    copyto!(vec(H), offb, dB, 1, lenb)
    finalize(dA); finalize(dB)
end

# --- LU with partial pivoting ---
function swaprows!(H, r1, r2, cols)
    r1 == r2 && return
    @inbounds for c in cols
        H[r1, c], H[r2, c] = H[r2, c], H[r1, c]
    end
end

# Factor H[r0:r0+m-1, c0:c0+n-1] in place; piv[k] = global pivot row of row r0+k-1.
# Row swaps are applied to the block's columns only.
function rpanel!(H, piv, r0, c0, m, n, nbmin, nbdiv)
    if n <= nbmin
        @inbounds for k in 0:n-1
            r = r0 + k; c = c0 + k
            p = r; amax = abs(H[r, c])
            for i in r+1:r0+m-1
                a = abs(H[i, c]); a > amax && (p = i; amax = a)
            end
            piv[r] = p
            swaprows!(H, r, p, c0:c0+n-1)
            d = H[r, c]
            if d != 0.0
                s = 1.0 / d
                for i in r+1:r0+m-1; H[i, c] *= s; end
            end
            for cc in c+1:c0+n-1
                u = H[r, cc]
                for i in r+1:r0+m-1; H[i, cc] -= H[i, c] * u; end
            end
        end
        return
    end
    n1 = ((cld(n, nbmin) + nbdiv - 1) ÷ nbdiv) * nbmin   # HPL_pdrpanllN's split
    n2 = n - n1
    rpanel!(H, piv, r0, c0, m, n1, nbmin, nbdiv)
    for r in r0:r0+n1-1; swaprows!(H, r, piv[r], c0+n1:c0+n-1); end
    hpl_dtrsm!(H, n1, n2, r0, c0, r0, c0 + n1)
    hpl_dgemm!(H, m - n1, n2, n1, -1.0, r0 + n1, c0, r0, c0 + n1, 1.0, r0 + n1, c0 + n1)
    rpanel!(H, piv, r0 + n1, c0 + n1, m - n1, n2, nbmin, nbdiv)
    for r in r0+n1:r0+n-1; swaprows!(H, r, piv[r], c0:c0+n1-1); end
end

# Solve A x = b with H = [A b] (n x n+1); returns x.
function pdgesv!(H, n, nb, nbmin, nbdiv)
    piv = Vector{Int}(undef, n)
    for j in 1:nb:n
        jb = min(nb, n - j + 1)
        rpanel!(H, piv, j, j, n - j + 1, jb, nbmin, nbdiv)
        nr = n + 1 - (j + jb) + 1                 # trailing columns, b included
        for r in j:j+jb-1; swaprows!(H, r, piv[r], j+jb:n+1); end
        hpl_dtrsm!(H, jb, nr, j, j, j, j + jb)
        hpl_dgemm!(H, n - j - jb + 1, nr, jb, -1.0, j + jb, j, j, j + jb, 1.0, j + jb, j + jb)
    end
    x = H[1:n, n+1]
    ldiv!(UpperTriangular(view(H, 1:n, 1:n)), x)   # HPL_pdtrsv
    x
end

# C's ctime() without its newline (locale-independent, unlike strftime)
function ctime(t)
    tm = Libc.TmStruct(t)
    @sprintf("%s %s%3d %02d:%02d:%02d %d", ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat")[tm.wday+1],
             ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[tm.month+1],
             tm.mday, tm.hour, tm.min, tm.sec, tm.year + 1900)
end

# --- HPL.dat ---
function readdat(path)
    L = readlines(path)
    ints(l, k) = parse.(Int, split(L[l])[1:k])
    first_int(l) = parse(Int, split(L[l])[1])
    nn = first_int(5); nnb = first_int(7)
    (Ns = ints(6, nn), NBs = ints(8, nnb), pmap = first_int(9),
     P = first_int(11), Q = first_int(12), thrsh = parse(Float64, split(L[13])[1]),
     pfact = first_int(15), nbmin = first_int(17), ndiv = first_int(19),
     rfact = first_int(21), bcast = first_int(23), depth = first_int(25))
end

function main()
    path = !isempty(ARGS) ? ARGS[1] :
           isfile("HPL.dat") ? "HPL.dat" :
           joinpath(@__DIR__, "..", "hpl-cuda", "datafiles", "HPL_small_gpu.dat")
    d = readdat(path)
    (d.P == 1 && d.Q == 1) || error("only a 1 x 1 process grid is ported")
    BLAS.set_num_threads(1)   # hpl-cuda links the serial OpenBLAS
    fact = ('L', 'C', 'R')
    epsil = eps(Float64) / 2  # HPL_pdlamch(HPL_MACH_EPS)
    bar = "="^80; dash = "-"^80
    println(bar)
    println("HPLinpack 2.3  --  High-Performance Linpack benchmark  --   December 2, 2018")
    println("Julia + JACC.jl port of hpl-cuda (one process, P = Q = 1)")
    println(bar)
    @printf("- The relative machine precision (eps) is taken to be           %12.6e\n", epsil)
    @printf("- Computational tests pass if scaled residuals are less than           %12.1f\n\n", d.thrsh)
    println(bar)
    println("T/V                N    NB     P     Q               Time                 Gflops")
    println(dash)
    kpass = kfail = 0
    # warm up the device paths (JIT) outside the timed region
    W = matgen!(Matrix{Float64}(undef, 2048, 2049), 2048, 2049)
    pdgesv!(W, 2048, 512, d.nbmin, d.ndiv); W = nothing
    for n in d.Ns, nb in d.NBs
        H = Matrix{Float64}(undef, n, n + 1)
        matgen!(H, n, n + 1)
        t0 = time()
        tstart = ctime(t0)
        x = pdgesv!(H, n, nb, d.nbmin, d.ndiv)
        t1 = time(); wtime = t1 - t0
        gflops = ((n / 1.0e9) * (n / wtime)) * ((2.0 / 3.0) * n + 1.5)
        @printf("W%c%1d%c%c%1d%c%1d%12d %5d %5d %5d %18.2f    %19.4e\n",
                d.pmap == 0 ? 'R' : 'C', d.depth, Char('0' + d.bcast), fact[d.rfact+1],
                d.ndiv, fact[d.pfact+1], d.nbmin, n, nb, 1, 1, wtime, gflops)
        println("HPL_pdgesv() start time ", tstart, "\n")
        println("HPL_pdgesv() end time   ", ctime(t1), "\n")
        # scaled residual, HPL_pdtest
        matgen!(H, n, n + 1)
        A = view(H, :, 1:n); b = H[:, n+1]
        AnormI = opnorm(A, Inf); Anorm1 = opnorm(A, 1)
        XnormI = maximum(abs, x); Xnorm1 = sum(abs, x); BnormI = maximum(abs, b)
        r = copy(b); mul!(r, A, x, -1.0, 1.0)      # dgemv(-1, A, x, 1, b)
        resid0 = maximum(abs, r)
        resid1 = n <= 0 ? 0.0 : resid0 / (epsil * (AnormI * XnormI + BnormI) * n)
        ok = resid1 < d.thrsh
        ok ? (kpass += 1) : (kfail += 1)
        println(dash)
        @printf("||Ax-b||_oo/(eps*(||A||_oo*||x||_oo+||b||_oo)*N)= %16.8e ...... %s\n",
                resid1, ok ? "PASSED" : "FAILED")
        if !ok
            @printf("||Ax-b||_oo  . . . . . . . . . . . . . . . . . = %18.6f\n", resid0)
            @printf("||A||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n", AnormI)
            @printf("||A||_1  . . . . . . . . . . . . . . . . . . . = %18.6f\n", Anorm1)
            @printf("||x||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n", XnormI)
            @printf("||x||_1  . . . . . . . . . . . . . . . . . . . = %18.6f\n", Xnorm1)
            @printf("||b||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n", BnormI)
        end
        println(bar)
        H = nothing; GC.gc()
    end
    println("\nFinished ", lpad(kpass + kfail, 6), " tests with the following results:")
    println("         ", lpad(kpass, 6), " tests completed and passed residual checks,")
    println("         ", lpad(kfail, 6), " tests completed and failed residual checks,")
    println("         ", lpad(0, 6), " tests skipped because of illegal input values.")
    println(dash, "\n\nEnd of Tests.\n", bar)
end

main()
