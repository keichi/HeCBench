# ludb: batched LU factorisation with partial pivoting of 10000 48x48 single
# precision matrices (cublasSgetrfBatched; DOUBLE_PRECISION is not defined),
# checked on the host by P*A = L*U. There is no batched generic call
# (per-matrix lu! would be 10000 cuSOLVER calls), so getrfBatched becomes
# JACC kernels: the matrices are transposed into an interleaved layout
# (element (r, c) of all matrices contiguous, so neighbouring items load
# neighbouring addresses), one item per matrix factorises in place
# (Crout order, four columns per pass, pivot = first max |a| as isamax, row swaps over the full row,
# column scaled by 1/pivot as getf2), and the result is transposed back.
# The port measures these kernels, not cuBLAS.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N = 48
const BATCH_SIZE = 10000
const MAX_ERROR = 1e-6

# column-major per matrix <-> interleaved ((c*N + r)*B + b). One item moves 8
# consecutive elements of one matrix (one 32-byte sector, as two 16-byte
# vector accesses through src4/dst4), neighbouring items neighbouring
# matrices, so the interleaved side is coalesced.
@inline function to_interleaved(i, src4, dst, B)
    e8, b = divrem(Int32(i - 1), B)
    s0 = (b * Int32(N * N) + e8 * Int32(8)) >> 2
    w1 = src4[s0 + Int32(1)]; w2 = src4[s0 + Int32(2)]
    Base.Cartesian.@nexprs 4 d -> dst[(e8 * Int32(8) + Int32(d - 1)) * B + b + Int32(1)] = w1[d].value
    Base.Cartesian.@nexprs 4 d -> dst[(e8 * Int32(8) + Int32(d + 3)) * B + b + Int32(1)] = w2[d].value
end

@inline function from_interleaved(i, src, dst4, B)
    e8, b = divrem(Int32(i - 1), B)
    s0 = (b * Int32(N * N) + e8 * Int32(8)) >> 2
    Base.Cartesian.@nexprs 8 d -> v_d = VecElement(src[(e8 * Int32(8) + Int32(d - 1)) * B + b + Int32(1)])
    dst4[s0 + Int32(1)] = (v_1, v_2, v_3, v_4)
    dst4[s0 + Int32(2)] = (v_5, v_6, v_7, v_8)
end

# 1-based index of element (r, c) (0-based) of matrix b in the interleaved layout
@inline ia(r, c, b, B) = (c * Int32(N) + r) * B + Int32(b)

# Pivot (first max |a| in rows j..N-1, as isamax), full-row swap and scaling
# of column j; returns the updated info
@inline function pivot_column!(A, P, b, B, j, inf)
    p = j
    amax = abs(A[ia(j, j, b, B)])
    for i in j+Int32(1):Int32(N - 1)
        v = abs(A[ia(i, j, b, B)])
        if v > amax
            amax = v
            p = i
        end
    end
    P[Int32(b - 1) * Int32(N) + j + Int32(1)] = p + Int32(1)
    if amax != 0.0f0
        if p != j
            for c in Int32(0):Int32(N - 1)
                t = A[ia(j, c, b, B)]
                A[ia(j, c, b, B)] = A[ia(p, c, b, B)]
                A[ia(p, c, b, B)] = t
            end
        end
        r = 1.0f0 / A[ia(j, j, b, B)]
        for i in j+Int32(1):Int32(N - 1)
            A[ia(i, j, b, B)] *= r
        end
    elseif inf == Int32(0)
        inf = j + Int32(1)
    end
    return inf
end

# Crout order, NB = 4 columns (j..j+3) per pass so each L[i,k] is loaded once
# for all four: rows i get a[i,c] - sum_{k < min(i,j)} L[i,k] U[k,c]; then
# each column in turn gets its remaining terms k = j..c-1 (in k order) from
# the finished panel columns, and is pivoted.
@inline function getrf_kernel(b, A, P, info, B)
    inf = Int32(0)
    for j in Int32(0):Int32(4):Int32(N - 1)
        for i in Int32(1):Int32(N - 1)
            kmax = min(i, j)
            kmax == Int32(0) && continue
            Base.Cartesian.@nexprs 4 t -> s_t = A[ia(i, j + Int32(t - 1), b, B)]
            k = Int32(0)
            while k + Int32(2) <= kmax
                Base.Cartesian.@nexprs 2 d -> (l_d = A[ia(i, k + Int32(d - 1), b, B)])
                Base.Cartesian.@nexprs 2 d -> Base.Cartesian.@nexprs 4 t -> (u_d_t = A[ia(k + Int32(d - 1), j + Int32(t - 1), b, B)])
                Base.Cartesian.@nexprs 2 d -> Base.Cartesian.@nexprs 4 t -> (s_t -= l_d * u_d_t)
                k += Int32(2)
            end
            while k < kmax
                l = A[ia(i, k, b, B)]
                Base.Cartesian.@nexprs 4 t -> (s_t -= l * A[ia(k, j + Int32(t - 1), b, B)])
                k += Int32(1)
            end
            Base.Cartesian.@nexprs 4 t -> (A[ia(i, j + Int32(t - 1), b, B)] = s_t)
        end
        for c in j:j+Int32(3)
            for k in j:c-Int32(1)
                u = A[ia(k, c, b, B)]
                for i in k+Int32(1):Int32(N - 1)
                    A[ia(i, c, b, B)] -= A[ia(i, k, b, B)] * u
                end
            end
            inf = pivot_column!(A, P, b, B, c, inf)
        end
    end
    info[b] = inf
end

function init_random_matrix!(mat, off, g)
    for i in 0:N-1, j in 0:N-1
        mat[off + j * N + i + 1] = 1.0f0 + (Float32(crand(g)) / Float32(typemax(Int32)))
    end
    for i in 0:N-1
        mat[off + i * N + i + 1] += Float32(N)
    end
end

function matrix_multiply!(res, mat1, mat2)
    fill!(res, 0.0f0)
    for i in 0:N-1, j in 0:N-1, k in 0:N-1
        res[j * N + i + 1] += mat1[k * N + i + 1] * mat2[j * N + k + 1]
    end
end

function check_relative_error(mat1, mat2, max_error)
    rel_max = 0.0f0
    for i in 1:N*N
        ref = abs(mat1[i])
        err = abs(mat1[i] - mat2[i])
        if ref != 0.0f0 && err > 0.0f0
            rel = err / ref
            rel_max = rel_max > rel ? rel_max : rel
        end
        rel_max > max_error && return false
    end
    return true
end

function verify(A, LU, P)
    L = zeros(Float32, N * N); U = zeros(Float32, N * N)
    for i in 0:N-1
        L[i * N + i + 1] = 1.0f0
    end
    for i in 0:N-1, j in 0:i-1
        L[j * N + i + 1] = LU[j * N + i + 1]
    end
    for i in 0:N-1, j in i:N-1
        U[j * N + i + 1] = LU[j * N + i + 1]
    end
    pivot = collect(0:N-1)
    for k in 0:N-1
        q = P[k+1] - 1
        pivot[k+1], pivot[q+1] = pivot[q+1], pivot[k+1]
    end
    Pmat = zeros(Float32, N * N)
    for i in 0:N-1
        Pmat[pivot[i+1] * N + i + 1] = 1.0f0
    end
    PxA = similar(Pmat); LxU = similar(Pmat)
    matrix_multiply!(PxA, Pmat, A)
    matrix_multiply!(LxU, L, U)
    return check_relative_error(PxA, LxU, Float32(MAX_ERROR))
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    g = CRand(12345)
    println("> initializing..")
    println("> using SINGLE precision..")
    println("> pivot ENABLED..")

    msize = N * N
    h_in = zeros(Float32, BATCH_SIZE * msize)
    d_A = JACC.array(Float32, BATCH_SIZE * msize)
    d_work = JACC.array(Float32, BATCH_SIZE * msize)
    d_P = JACC.array(Int32, N * BATCH_SIZE)
    d_info = JACC.array(Int32, BATCH_SIZE)

    println("> generating random matrices..")
    for i in 0:BATCH_SIZE-1
        init_random_matrix!(h_in, i * msize, g)
    end

    B = Int32(BATCH_SIZE)
    d_A4 = reinterpret(NTuple{4, VecElement{Float32}}, d_A)
    function getrf_batched()
        JACC.parallel_for(range = BATCH_SIZE * (msize ÷ 8), f = to_interleaved, args = (d_A4, d_work, B), sync = false, shmem_size = 0)
        JACC.parallel_for(range = BATCH_SIZE, f = getrf_kernel, args = (d_work, d_P, d_info, B),
                          sync = false, shmem_size = 0, threads = 128)
        JACC.parallel_for(range = BATCH_SIZE * (msize ÷ 8), f = from_interleaved, args = (d_work, d_A4, B), sync = false, shmem_size = 0)
    end

    time = 0
    println("> performing batched LU decomposition..")
    for i in 0:repeat
        copyto!(d_A, h_in)
        t = elapsed_ns(getrf_batched)   # i = 0 is the untimed warm-up, as in the original
        i != 0 && (time += t)
    end
    @printf("Average kernel execution time : %f (us)\n", Float32(time * 1.0f-3) / repeat)

    h_out = Array(d_A)
    h_info = Array(d_info)
    h_P = Array(d_P)

    println("> verifying the result..")
    ok = Vector{Bool}(undef, BATCH_SIZE)
    Threads.@threads for i in 0:BATCH_SIZE-1
        r = 0:msize-1
        ok[i+1] = h_info[i+1] != 0 || verify(view(h_in, i * msize .+ r .+ 1), view(h_out, i * msize .+ r .+ 1),
                                              view(h_P, i * N .+ (1:N)))
    end
    err_count = 0
    for i in 0:BATCH_SIZE-1
        if h_info[i+1] == 0
            if !ok[i+1]
                @printf("> ERROR: accuracy check failed for matrix number %05d..\n", i + 1)
                err_count += 1
            end
        elseif h_info[i+1] > 0
            @printf("> execution for matrix %05d is successful, but U is singular and U(%d,%d) = 0..\n",
                    i + 1, h_info[i+1] - 1, h_info[i+1] - 1)
        end
    end

    if err_count > 0
        @printf("> TEST FAILED for %d matrices, with precision: %g\n", err_count, MAX_ERROR)
        exit(1)
    end
    @printf("> TEST SUCCESSFUL, with precision: %g\n", MAX_ERROR)
end

main(ARGS)
