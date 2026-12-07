# crs: Cauchy Reed-Solomon erasure encoding with bit matrices (GCRS).
# Ported from crs-cuda. Usage: julia --project=../jacc-common main.jl workSizePerDataParityBlockInMB numberOfTasks
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# utils.h
const MIN_K = 1
const MAX_K = 4
const MAX_M = 4
const MIN_W = 4
const MAX_W = 8
const MAX_THREAD_NUM = 128

# GF(2^w) arithmetic of galois.cu (jerasure's primitive polynomials)
const PRIM_POLY = Dict(4 => 0o23, 5 => 0o45, 6 => 0o103, 7 => 0o211, 8 => 0o435)

function gf_multiply(x, y, w)
    p = 0
    while y != 0
        (y & 1) != 0 && (p ⊻= x)
        y >>= 1
        x <<= 1
        (x & (1 << w)) != 0 && (x ⊻= PRIM_POLY[w])
    end
    return p
end

function galois_single_divide(a, b, w)
    b == 0 && return -1
    a == 0 && return 0
    return findfirst(x -> gf_multiply(x, b, w) == a, 1:((1 << w) - 1))  # a / b
end

# GCRSMatrix.cu
function gcrs_check_k_m_w(k, m, w)
    (k < MIN_K || k > MAX_K) && return -1
    k < m && return -1
    w = max(w, MIN_W)
    while 2^w < k + m
        w += 1
    end
    return w
end

# jerasure_matrix_to_bitmatrix of the Cauchy matrix 1 / (i ^ (m + j))
function gcrs_create_bitmatrix(k, m, w)
    matrix = [galois_single_divide(1, i ⊻ (m + j), w) for i in 0:(m - 1) for j in 0:(k - 1)]
    rowelts = k * w
    bitmatrix = zeros(Int32, k * m * w * w)
    rowindex = 0
    for i in 0:(m - 1)
        colindex = rowindex
        for j in 0:(k - 1)
            elt = matrix[i * k + j + 1]
            for x in 0:(w - 1)
                for l in 0:(w - 1)
                    bitmatrix[colindex + x + l * rowelts + 1] = (elt & (1 << l)) != 0 ? 1 : 0
                end
                elt = gf_multiply(elt, 2, w)
            end
            colindex += w
        end
        rowindex += rowelts * w
    end
    return bitmatrix
end

# Bit r of column c's word is bitmatrix row r (m * w <= 32 here, so one word per column).
function gcrs_create_column_coding_bitmatrix(k, m, w, bitmatrix)
    @assert m * w <= 32
    col = zeros(UInt32, k * w)
    for c in 0:(k * w - 1), r in 0:(m * w - 1)
        bitmatrix[r * k * w + c + 1] == 1 && (col[c + 1] += UInt32(1) << r)
    end
    return col
end

align_value(v, a) = v % a != 0 ? v + (a - v % a) : v

# The CUDA kernels (gcrs_m_<m>_w_<w>_coding_dotprod) stage one long per
# thread in __shared__ memory with __syncthreads, and each thread of a group
# of w threads combines the w longs of its group. Without block-shared
# memory each work item loads its group's w longs from global memory
# (cached). One kernel takes m (<= 4) and w as arguments instead of the 20
# specialized kernels; the bits are tested the same way.
@inline function coding_dotprod(t, in, out, bm, k::Int32, m::Int32, w::Int32, size::Int32,
                                in_off::Int32, out_off::Int32)
    idx = (t - 1) % Int32
    g, gi = divrem(idx, w)
    gbase = g * w
    r1 = r2 = r3 = r4 = Int64(0)
    index = Int32(1)
    for i in Int32(0):(k - Int32(1))
        for j in Int32(0):(w - Int32(1))
            @inbounds matrixInt = bm[index]
            @inbounds d = in[in_off + i * size + gbase + j + Int32(1)]
            # ((matrixInt & (1 << s)) >> s) * fullOneBit & d
            r1 ⊻= -Int64((matrixInt >> gi) & UInt32(1)) & d
            r2 ⊻= -Int64((matrixInt >> (gi + w)) & UInt32(1)) & d
            r3 ⊻= -Int64((matrixInt >> (gi + Int32(2) * w)) & UInt32(1)) & d
            r4 ⊻= -Int64((matrixInt >> (gi + Int32(3) * w)) & UInt32(1)) & d
            index += Int32(1)
        end
    end
    o = out_off + idx + Int32(1)
    @inbounds out[o] = r1
    m > Int32(1) && (@inbounds out[o + size] = r2)
    m > Int32(2) && (@inbounds out[o + Int32(2) * size] = r3)
    m > Int32(3) && (@inbounds out[o + Int32(3) * size] = r4)
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: ./%s workSizePerDataParityBlockInMB numberOfTasks\n", PROGRAM_FILE)
        exit(0)
    end
    workSize = something(tryparse(Int, args[1]), 0)
    bufSize = workSize * 1024 * 1024
    taskNum = something(tryparse(Int, args[2]), 0)
    if taskNum <= 0
        @printf("Error: Number of tasks must be a positive number\n")
        exit(1)
    end

    # generateRandomValue reseeds with srand(123) each time, so every
    # configuration's data is a prefix of one rand() % 256 stream.
    g = CRand(123)
    rnd = UInt8[]
    function random_data(n)
        while length(rnd) < n
            push!(rnd, (crand(g) % 256) % UInt8)
        end
        return rnd[1:n]
    end

    # JIT warm-up
    let bm = JACC.array(UInt32[1, 2, 3, 4]), d = JACC.zeros(Int64, 64), c = JACC.zeros(Int64, 64)
        JACC.parallel_for(range = 8, f = coding_dotprod,
                          args = (d, c, bm, Int32(1), Int32(1), Int32(4), Int32(8), Int32(0), Int32(0)),
                          threads = MAX_THREAD_NUM, shmem_size = 0)
    end

    encode_time = 0.0
    for m in 1:4, n in 4:8, k in m:MAX_K
        w = gcrs_check_k_m_w(k, m, n)
        w < 0 && continue
        bitmatrix = gcrs_create_bitmatrix(k, m, w)

        bufSizePerTask = align_value(bufSize ÷ taskNum, 8 * w)
        bufSize = bufSizePerTask * taskNum
        bufSizeForLastTask = bufSize - (bufSizePerTask * (taskNum - 1))

        data = collect(reinterpret(Int64, random_data(bufSize * k)))
        code = zeros(Int64, bufSize * m ÷ 8)
        d_data = JACC.zeros(Int64, bufSize * k ÷ 8)
        d_code = JACC.zeros(Int64, bufSize * m ÷ 8)

        # m <= MAX_M, so one coding kernel per task (taskSize = 1, index = 0)
        d_bitmatrix = JACC.array(gcrs_create_column_coding_bitmatrix(k, m, w, bitmatrix))

        start = time_ns()
        for i in 0:(taskNum - 1)
            count = i == taskNum - 1 ? bufSizeForLastTask : bufSizePerTask
            off = i * k * bufSizePerTask ÷ 8
            copyto!(d_data, off + 1, data, off + 1, k * count ÷ 8)
            workSizePerGrid = count ÷ 8
            JACC.parallel_for(range = workSizePerGrid, f = coding_dotprod,
                              args = (d_data, d_code, d_bitmatrix, Int32(k), Int32(m), Int32(w),
                                      Int32(workSizePerGrid), Int32(off), Int32(i * m * bufSizePerTask ÷ 8)),
                              sync = false, threads = MAX_THREAD_NUM, shmem_size = 0)
            coff = i * m * bufSizePerTask ÷ 8
            copyto!(code, coff + 1, d_code, coff + 1, m * count ÷ 8)
        end
        JACC.synchronize()
        encode_time += (time_ns() - start) * 1e-6

        finalize(d_data)
        finalize(d_code)
        finalize(d_bitmatrix)
    end
    @printf("Total encoding time %lf (s)\n", encode_time * 1e-3)
end

main(ARGS)
