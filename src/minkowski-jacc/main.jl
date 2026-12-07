# minkowski: Minkowski distance c(M,K) between the rows of a(M,N) and the columns of b(N,K), p = 1..4.
# Ported from minkowski-omp (built with VERIFY, as the Makefiles default to).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Matrix size constants.
const m_size = Int32(512 * 8)  # Must be a multiple of 8.
const M = m_size ÷ Int32(8)
const N = m_size ÷ Int32(4)
const K = m_size ÷ Int32(2)

# One work item per c element. Each run of 256 consecutive work items covers
# a 16x16 tile of c, as one 16x16 block of the CUDA version does, so the tile's
# a and b values are reused from cache (row-wise items were 1.7x slower).
# The CUDA build uses -use_fast_math, hence @fastmath on powf (__powf).
const BLOCK_SIZE = Int32(16)

@inline function minkowski_kernel(i, a, b, c, p::Float32, one_over_p::Float32)
    tile, t = divrem((i - 1) % Int32, BLOCK_SIZE * BLOCK_SIZE)
    ty, tx = divrem(t, BLOCK_SIZE)
    by, bx = divrem(tile, K ÷ BLOCK_SIZE)
    row = by * BLOCK_SIZE + ty
    col = bx * BLOCK_SIZE + tx
    s = 0.0f0
    for k in Int32(0):(N - Int32(1))
        @inbounds d = abs(a[row * N + k + Int32(1)] - b[k * K + col + Int32(1)])
        s += @fastmath d^p
    end
    @inbounds c[row * K + col + Int32(1)] = @fastmath s^one_over_p
    return nothing
end

value_same(a, b) = abs(a - b) <= 1.0f-5

function verify_result(a, b, c_back, p, one_over_p)
    c_host = zeros(Float32, Int(K), Int(M))  # column-major: c_host[j, i] is c[i][j]
    Threads.@threads for i in 0:(M - 1)
        for k in 0:(N - 1)
            for j in 0:(K - 1)
                c_host[j + 1, i + 1] += abs(a[i * N + k + 1] - b[k * K + j + 1])^p
            end
        end
    end
    for i in 1:M, j in 1:K
        c_host[j, i] = c_host[j, i]^one_over_p
    end

    mismatch_found = false
    print_count = 0
    for i in 0:(M - 1)
        for j in 0:(K - 1)
            if !value_same(c_back[i * K + j + 1], c_host[j + 1, i + 1])
                println("Fail - The result is incorrect for element: [", i, ", ", j,
                        "], expected: ", @sprintf("%g", c_host[j + 1, i + 1]),
                        ", but found: ", @sprintf("%g", c_back[i * K + j + 1]))
                mismatch_found = true
                print_count += 1
                print_count == 5 && break
            end
        end
        print_count == 5 && break
    end
    println(mismatch_found ? "FAIL" : "PASS")
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    a_host = fill(1.0f0 / N, Int(M) * Int(N))  # row-major a[M][N]
    g = CRand(123)
    b_host = Vector{Float32}(undef, Int(N) * Int(K))  # row-major b[N][K]
    for k in eachindex(b_host)
        b_host[k] = Float32(crand(g) % 256)
    end
    for j in 0:(K - 1)
        s = 0.0f0
        for i in 0:(N - 1)
            s += b_host[i * K + j + 1]
        end
        for i in 0:(N - 1)
            b_host[i * K + j + 1] /= s
        end
    end

    println("Problem size: c(", M, ",", K, ") = a(", M, ",", N, ") * b(", N, ",", K, ")")

    a_device = JACC.array(a_host)
    b_device = JACC.array(b_host)
    c_device = JACC.zeros(Float32, Int(M) * Int(K))
    launch(p, one_over_p) = JACC.parallel_for(range = Int(M) * Int(K), f = minkowski_kernel,
                                              args = (a_device, b_device, c_device, p, one_over_p), sync = false, shmem_size = 0)
    launch(1.0f0, 1.0f0)  # JIT warm-up

    for m in 1:4
        @printf("Minkowski distance with p = %d\n", m)
        p = Float32(m)
        one_over_p = 1.0f0 / p

        t = elapsed_ns() do
            for _ in 1:repeat
                launch(p, one_over_p)
            end
        end
        @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

        c_back = Array(c_device)
        verify_result(a_host, b_host, c_back, p, one_over_p)
    end
end

main(ARGS)
