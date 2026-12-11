# hellinger: Hellinger distance between the rows of a and the columns of b
# (a matrix-multiply-shaped loop with sqrt). Ported from hellinger-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = Int32(16)

# FP is float (DOUBLE_PRECISION is not defined in the default build)
const FP = Float32

# Matrix size constants.
const m_size = 768 * 8  # Must be a multiple of 8.
const M = m_size ÷ 8
const N = m_size ÷ 4
const P = m_size ÷ 2

# Each run of 256 consecutive work items covers one 16x16 block of the original's
# 2D grid, so the reuse of a and b through the cache matches CUDA.
@inline function hellinger(idx, a, b, c, m::Int32, n::Int32, k::Int32, grid_cols::Int32)
    blk, t = divrem((idx - 1) % Int32, BLOCK_SIZE * BLOCK_SIZE)
    by, bx = divrem(blk, grid_cols)
    ty, tx = divrem(t, BLOCK_SIZE)
    col = bx * BLOCK_SIZE + tx
    row = by * BLOCK_SIZE + ty
    if col < k && row < m
        sum = zero(FP)
        for i in Int32(0):n-Int32(1)
            @inbounds sum += sqrt(a[row*n+i+1] * b[i*k+col+1])
        end
        value = one(FP) - sum
        gate = FP(!signbit(value))
        @inbounds c[row*k+col+1] = sqrt(gate * value)
    end
    return nothing
end

# Perform the computation on host to verify results from device.
function VerifyResult(a_host, b_host, c_host, c_back)
    # matrices are row-major: x[i, j] is at x[(i-1)*cols + j]
    fill!(c_host, zero(FP))
    Threads.@threads for i in 0:M-1
        for kk in 0:N-1
            for j in 1:P
                c_host[i*P+j] += sqrt(a_host[i*N+kk+1] * b_host[kk*P+j])
            end
        end
    end
    for i in eachindex(c_host)
        value = one(FP) - c_host[i]
        gate = FP(!signbit(value))
        c_host[i] = sqrt(gate * value)
    end

    mismatch_found = false
    # print mismatched data 5 times only.
    print_count = 0
    for i in 0:M-1
        for j in 0:P-1
            if !(abs(c_back[i*P+j+1] - c_host[i*P+j+1]) < 1e-5)
                @printf("Fail - The result is incorrect for element: [%d, %d], expected: %g, but found: %g\n",
                        i, j, c_host[i*P+j+1], c_back[i*P+j+1])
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
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    # row-major 2D arrays on host side
    a_host = fill(one(FP) / N, M * N)
    b_host = Vector{FP}(undef, N * P)
    c_host = Vector{FP}(undef, M * P)
    c_back = Vector{FP}(undef, M * P)

    g = CRand(123)
    for i in 1:N*P
        b_host[i] = FP(crand(g) % 256)
    end

    for j in 1:P
        sum = zero(FP)
        for i in 0:N-1
            sum += b_host[i*P+j]
        end
        for i in 0:N-1
            b_host[i*P+j] /= sum
        end
    end

    a_device = JACC.array(a_host)
    b_device = JACC.array(b_host)
    c_device = JACC.array(FP, M * P)

    grid_cols = Int32((P + BLOCK_SIZE - 1) ÷ BLOCK_SIZE)
    grid_rows = Int32((M + BLOCK_SIZE - 1) ÷ BLOCK_SIZE)
    nitems = Int(grid_cols) * Int(grid_rows) * Int(BLOCK_SIZE)^2
    kargs = (a_device, b_device, c_device, Int32(M), Int32(N), Int32(P), grid_cols)

    JACC.parallel_for(range = nitems, f = hellinger, args = kargs, sync = true,
                      threads = 256, shmem_size = 0)  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = nitems, f = hellinger, args = kargs, sync = false,
                              threads = 256, shmem_size = 0)
        end
    end
    # std::cout prints a float like %g
    @printf("Average kernel execution time %g (s)\n", (Float32(time) * 1.0f-9) / Float32(repeat))

    copyto!(c_back, 1, c_device, 1, M * P)

    @printf("Problem size: c(%d,%d) = a(%d,%d) * b(%d,%d)\n", M, P, M, N, N, P)

    VerifyResult(a_host, b_host, c_host, c_back)
end

main(ARGS)
