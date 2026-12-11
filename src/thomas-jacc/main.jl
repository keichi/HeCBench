# thomas: batched tridiagonal solves (Thomas algorithm), one work item per system,
# interleaved layout. Ported from thomas-cuda.
# Usage: julia --project=../jacc-common main.jl [system size] [#systems] [thread block size] [repeat]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# CPU kernel
function solve_seq(l, d, u, rhs, n, N)
    @inbounds for j in 0:N-1
        first = j * n + 1
        last = first + n - 1

        u[first] /= d[first]
        rhs[first] /= d[first]

        for i in first+1:last-1
            u[i] /= d[i] - l[i] * u[i-1]
            rhs[i] = (rhs[i] - l[i] * rhs[i-1]) / (d[i] - l[i] * u[i-1])
        end

        rhs[last] = (rhs[last] - l[last] * rhs[last-1]) / (d[last] - l[last] * u[last-1])

        for i in last-1:-1:first
            rhs[i] -= u[i] * rhs[i+1]
        end
    end
end

# nvcc keeps U[i-B] and RHS[i-B] in registers (__restrict__) and contracts to FMA
@inline function cuThomasBatch(tid, L, D, U, RHS, M::Int32, BATCHCOUNT::Int32)
    @inbounds begin
        first = tid % Int32
        last = BATCHCOUNT * (M - Int32(1)) + first

        d = D[first]
        u = U[first] / d
        r = RHS[first] / d
        U[first] = u
        RHS[first] = r

        i = first + BATCHCOUNT
        while i < last
            l = L[i]
            den = muladd(-l, u, D[i])
            u = U[i] / den
            r = muladd(-l, r, RHS[i]) / den
            U[i] = u
            RHS[i] = r
            i += BATCHCOUNT
        end

        l = L[last]
        r = muladd(-l, r, RHS[last]) / muladd(-l, u, D[last])
        RHS[last] = r

        i = last - BATCHCOUNT
        while i >= first
            r = muladd(-U[i], r, RHS[i])
            RHS[i] = r
            i -= BATCHCOUNT
        end
    end
    return nothing
end

function calcError(src, dst, size)
    error = 0.0
    for i in 1:size
        if error < abs(abs(src[i]) - abs(dst[i]))
            error = abs(abs(src[i]) - abs(dst[i]))
        end
    end
    @printf("Maximum error: %e\n", error)
end

function main(args)
    if length(args) != 4
        println("Usage: %s [system size] [#systems] [thread block size] [repeat]")
        exit(255)
    end
    M = parse(Int, args[1])
    N = parse(Int, args[2])
    BlockSize = parse(Int, args[3])  # GPU thread block size
    repeat = parse(Int, args[4])

    matrix_size = M * N

    # loadThomasMatrixSyn(M): rand() without srand (seed 1)
    g = CRand(1)
    fRand(fMin, fMax) = fMin + (Float64(crand(g)) / 2147483647) * (fMax - fMin)
    pa = Float64[]; pb = Float64[]; pd = Float64[]; prhs = Float64[]
    for _ in 1:M
        push!(pa, fRand(-2.0, 2.0))
        push!(pb, fRand(-2.0, 2.0))
        push!(pd, fRand(5.0, 10.0))
        push!(prhs, fRand(-2.0, 2.0))
    end

    u_seq = Base.repeat(pa, N); d_seq = Base.repeat(pd, N)
    l_seq = Base.repeat(pb, N); rhs_seq = Base.repeat(prhs, N)

    t = time_ns()
    # Sequential CPU Execution for correct error check
    for _ in 1:repeat
        solve_seq(l_seq, d_seq, u_seq, rhs_seq, M, N)
    end
    t = time_ns() - t
    @printf("Average serial execution time: %f (ms)\n", (t * 1.0f-6) / repeat)

    # transpose the inputs for sequential accesses on a GPU
    tr(a) = vec(permutedims(reshape(a, M, N)))
    u_Thomas_host = tr(Base.repeat(pa, N))
    l_Thomas_host = tr(Base.repeat(pb, N))
    d_Thomas_host = tr(Base.repeat(pd, N))
    rhs_Thomas_host = tr(Base.repeat(prhs, N))
    rhs_seq_interleave = tr(rhs_seq)

    u_device = JACC.array(u_Thomas_host)
    l_device = JACC.array(l_Thomas_host)
    d_device = JACC.array(d_Thomas_host)
    rhs_device = JACC.array(rhs_Thomas_host)

    launch(u, r) = JACC.parallel_for(range = N, f = cuThomasBatch,
        args = (l_device, d_device, u, r, Int32(M), Int32(N)),
        threads = BlockSize, sync = false, shmem_size = 0)
    # JIT warm-up on scratch copies (the solve updates U and RHS in place)
    su = JACC.array(u_Thomas_host); sr = JACC.array(rhs_Thomas_host)
    launch(su, sr)
    JACC.synchronize()
    finalize(su); finalize(sr)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch(u_device, rhs_device)
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (t * 1.0f-6) / repeat)

    copyto!(rhs_Thomas_host, rhs_device)

    # verify
    calcError(rhs_seq_interleave, rhs_Thomas_host, matrix_size)
end

main(ARGS)
