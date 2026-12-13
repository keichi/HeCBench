# qem: minimum of N quartic functions f(x) = Ax^4 + Bx^3 + Cx^2 + Dx + E
# through the roots of the cubic f'(x). Ported from qem-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const sqrt_c = Base.Math.sqrt_llvm  # C's sqrtf: NaN for negative inputs

# std::mt19937_64 (as in logic-rewrite-jacc/verify.jl)
mutable struct MT19937_64
    mt::Vector{UInt64}
    idx::Int
end
function MT19937_64(seed::UInt64)
    mt = Vector{UInt64}(undef, 312)
    mt[1] = seed
    for i in 2:312
        mt[i] = 0x5851f42d4c957f2d * (mt[i - 1] ⊻ (mt[i - 1] >> 62)) + UInt64(i - 1)
    end
    return MT19937_64(mt, 313)
end
function (g::MT19937_64)()
    mt = g.mt
    if g.idx > 312
        for i in 1:312
            x = (mt[i] & 0xffffffff80000000) | (mt[mod1(i + 1, 312)] & 0x000000007fffffff)
            xa = x >> 1
            isodd(x) && (xa ⊻= 0xb5026f5aa96619e9)
            mt[i] = mt[mod1(i + 156, 312)] ⊻ xa
        end
        g.idx = 1
    end
    y = mt[g.idx]; g.idx += 1
    y ⊻= (y >> 29) & 0x5555555555555555
    y ⊻= (y << 17) & 0x71d67fffeda60000
    y ⊻= (y << 37) & 0xfff7eee000000000
    y ⊻= y >> 43
    return y
end
# uniform_int_distribution<int>(a, b) with a 64-bit engine (libstdc++ >= 11: Lemire, 128-bit product)
function uniform_int64(g::MT19937_64, a::Integer, b::Integer)
    range = UInt64(b - a + 1)
    product = UInt128(g()) * range
    low = product % UInt64
    if low < range
        threshold = (-range) % range
        while low < threshold
            product = UInt128(g()) * range
            low = product % UInt64
        end
    end
    return Int32(a + Int64(product >> 64))
end

function generate_data(N, lo, hi)
    g = MT19937_64(UInt64(1993764))
    return Float32[uniform_int64(g, lo, hi) for _ in 1:N]
end

# ---------------------------------------------------------------- device

@inline function qrdel_kernel(i, off, A, B, C, D, b, c, d, Q, R, Qint, Rint, del)
    j = i + off
    @inbounds begin
        bi = 0.75f0 * (B[j] / A[j])
        ci = 0.50f0 * (C[j] / A[j])
        di = 0.25f0 * (D[j] / A[j])
        b[j] = bi; c[j] = ci; d[j] = di
        q = (ci / 3.0f0) - ((bi * bi) / 9.0f0)
        r = (bi * ci) / 6.0f0 - (bi * bi * bi) / 27.0f0 - 0.5f0 * di
        q = round(q * 1.0f5, RoundNearestTiesAway) / 1.0f5
        r = round(r * 1.0f5, RoundNearestTiesAway) / 1.0f5
        Q[j] = q; R[j] = r
        qi = q * q * q
        ri = r * r
        Qint[j] = qi; Rint[j] = ri
        del[j] = ri + qi
    end
    return nothing
end

@inline function quartic_kernel(i, off, A, B, C, D, b, Q, R, del, theta, sqrtQ, x1, x2, x3, temp, mn)
    j = i + off
    @inbounds begin
        dl = del[j]; q = Q[j]; r = R[j]; bj = b[j]
        if dl <= 1.0f-5
            th = acos(r / sqrt_c(-(q * q * q)))
            sq = 2.0f0 * sqrt_c(-q)
            theta[j] = th; sqrtQ[j] = sq
            y1 = (sq * cos(th / 3.0f0)) - (bj / 3.0f0)
            y2 = (sq * cos((th + 2.0f0 * 3.1415927f0) / 3.0f0)) - (bj / 3.0f0)
            y3 = (sq * cos((th + 4.0f0 * 3.1415927f0) / 3.0f0)) - (bj / 3.0f0)
            if y1 < y2
                temp[j] = y1; y1, y2 = y2, y1
            end
            if y2 < y3
                temp[j] = y2; y2, y3 = y3, y2
            end
            if y1 < y2
                temp[j] = y1; y1, y2 = y2, y1
            end
            x1[j] = y1; x2[j] = y2; x3[j] = y3
            mn[j] = A[j] * ((y1 * y1 * y1 * y1) - (y3 * y3 * y3 * y3)) / 4.0f0 +
                    B[j] * ((y1 * y1 * y1) - (y3 * y3 * y3)) / 3.0f0 +
                    C[j] * ((y1 * y1) - (y3 * y3)) / 2.0f0 +
                    D[j] * (y1 - y3) <= 0.0f0 ? y1 : y3
        else
            y1 = cbrt(r + sqrt_c(dl)) + cbrt(r - sqrt_c(dl)) - (bj / 3.0f0)
            x1[j] = y1; x2[j] = 0.0f0; x3[j] = 0.0f0
            mn[j] = y1
        end
    end
    return nothing
end

alloc20(N) = [JACC.array(Float32, N) for _ in 1:20]

function launch_chunk!(arrs, off, n, stream)
    d_A, d_B, d_C, d_D, d_E, d_bi, d_ci, d_di, d_theta, d_sqrtQ,
        d_Q, d_R, d_Qint, d_Rint, d_del, d_x1, d_x2, d_x3, d_min, d_temp = arrs
    JACC.parallel_for(range = n, f = qrdel_kernel,
                      args = (Int32(off), d_A, d_B, d_C, d_D, d_bi, d_ci, d_di, d_Q, d_R, d_Qint, d_Rint, d_del),
                      stream = stream, threads = 64, sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = quartic_kernel,
                      args = (Int32(off), d_A, d_B, d_C, d_D, d_bi, d_Q, d_R, d_del, d_theta, d_sqrtQ,
                              d_x1, d_x2, d_x3, d_temp, d_min),
                      stream = stream, threads = 64, sync = false, shmem_size = 0)
end

function QuarticMinimumGPU(N, A, B, C, D, E, mn)
    arrs = alloc20(N)
    copyto!(arrs[1], A); copyto!(arrs[2], B); copyto!(arrs[3], C); copyto!(arrs[4], D)
    d_A, d_B, d_C, d_D = arrs
    JACC.parallel_for(range = N, f = qrdel_kernel,
                      args = (Int32(0), d_A, d_B, d_C, d_D, arrs[6], arrs[7], arrs[8], arrs[11], arrs[12],
                              arrs[13], arrs[14], arrs[15]),
                      threads = 64, sync = false, shmem_size = 0)
    JACC.parallel_for(range = N, f = quartic_kernel,
                      args = (Int32(0), d_A, d_B, d_C, d_D, arrs[6], arrs[11], arrs[12], arrs[15], arrs[9],
                              arrs[10], arrs[16], arrs[17], arrs[18], arrs[20], arrs[19]),
                      threads = 64, sync = false, shmem_size = 0)
    copyto!(mn, arrs[19])
    foreach(finalize, arrs)
end

# CUDA: pinned host buffers and cudaMemcpyAsync per stream, so copies overlap
# kernels. JACC's copyto! is synchronous on the default stream: only the
# kernels run on the 4 (+1 remainder) streams.
function QuarticMinimumGPUStreams(N, A, B, C, D, E, mn)
    nStreams = 4
    streamSize = N ÷ nStreams
    streams = [JACC.create_stream() for _ in 0:nStreams]
    arrs = alloc20(N)
    chunks = [(k * streamSize, streamSize) for k in 0:(nStreams - 1)]
    N % nStreams != 0 && push!(chunks, (nStreams * streamSize, N % nStreams))
    for (k, (off, n)) in enumerate(chunks)
        for (dev, host) in zip(arrs[1:4], (A, B, C, D))
            copyto!(dev, off + 1, host, off + 1, n)
        end
        launch_chunk!(arrs, off, n, streams[k])
    end
    for (k, (off, n)) in enumerate(chunks)
        JACC.synchronize(stream = streams[k])
        copyto!(mn, off + 1, arrs[19], off + 1, n)
    end
    foreach(finalize, arrs)
    foreach(finalize, streams)
end

# ---------------------------------------------------------------- host reference

const libm = "libm.so.6"
acosf(x::Float32) = ccall((:acosf, libm), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, libm), Float32, (Float32,), x)
cbrtf(x::Float32) = ccall((:cbrtf, libm), Float32, (Float32,), x)
roundf(x::Float32) = ccall((:roundf, libm), Float32, (Float32,), x)

# quarticSolver_cpu: C's mix of float and double literals kept
function reference_point(A, B, C, D)
    b = Float32(0.75 * (B / A))
    c = Float32(0.50 * (C / A))
    d = Float32(0.25 * (D / A))
    Q = (c / 3.0f0) - ((b * b) / 9.0f0)
    R = Float32(Float64((b * c) / 6.0f0 - (b * b * b) / 27.0f0) - 0.5 * d)
    Q = Float32(roundf(Float32(Q * 1e5)) / 1e5)
    R = Float32(roundf(Float32(R * 1e5)) / 1e5)
    Qint = Q * Q * Q
    Rint = R * R
    del = Rint + Qint
    if del <= 1e-5
        theta = acosf(R / sqrt_c(-(Q * Q * Q)))
        sqrtQ = 2.0f0 * sqrt_c(-Q)
        x1 = (sqrtQ * cosf(theta / 3.0f0)) - (b / 3.0f0)
        x2 = (sqrtQ * cosf(Float32(theta + 2 * 3.1415927) / 3.0f0)) - (b / 3.0f0)
        x3 = (sqrtQ * cosf(Float32(theta + 4 * 3.1415927) / 3.0f0)) - (b / 3.0f0)
        x1 < x2 && ((x1, x2) = (x2, x1))
        x2 < x3 && ((x2, x3) = (x3, x2))
        x1 < x2 && ((x1, x2) = (x2, x1))
        return A * ((x1 * x1 * x1 * x1) - (x3 * x3 * x3 * x3)) / 4.0f0 +
               B * ((x1 * x1 * x1) - (x3 * x3 * x3)) / 3.0f0 +
               C * ((x1 * x1) - (x3 * x3)) / 2.0f0 +
               D * (x1 - x3) <= 0.0f0 ? x1 : x3
    else
        return cbrtf(R + sqrt_c(del)) + cbrtf(R - sqrt_c(del)) - (b / 3.0f0)
    end
end

function QuarticMinimumCPU(N, A, B, C, D, E, mn)
    Threads.@threads for i in 1:N
        @inbounds mn[i] = reference_point(A[i], B[i], C[i], D[i])
    end
end

check(mn, ref) = all(i -> !(abs(mn[i] - ref[i]) > 1.0f-3), eachindex(mn))

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    N = 1999999
    @printf("N = %d\n", N)
    println("generating data...")
    A = generate_data(N, -100, 100)
    B = generate_data(N, -100, 100)
    C = generate_data(N, -100, 100)
    D = generate_data(N, -100, 100)
    E = generate_data(N, -100, 100)
    for i in 1:N
        A[i] == 0 && (A[i] = 1.0f0)
    end
    minimum_ref = zeros(Float32, N)
    mn = zeros(Float32, N)

    println("####################### Reference #############")
    avg = 0.0
    for _ in 1:repeat
        t = time_ns()
        QuarticMinimumCPU(N, A, B, C, D, E, minimum_ref)
        avg += (time_ns() - t) * 1e-6
    end
    @printf("Execution time (ms): %f\n", avg / repeat)

    QuarticMinimumGPU(N, A, B, C, D, E, mn)          # JIT warm-up, untimed
    QuarticMinimumGPUStreams(N, A, B, C, D, E, mn)

    println("####################### GPU (no streams) #############")
    avg = 0.0
    for _ in 1:repeat
        avg += elapsed_ns(() -> QuarticMinimumGPU(N, A, B, C, D, E, mn)) * 1e-6
    end
    @printf("Execution time (ms): %f\n", avg / repeat)
    println(check(mn, minimum_ref) ? "PASS" : "FAIL")

    println("####################### GPU (streams) #############")
    fill!(mn, 0.0f0)
    avg = 0.0
    for _ in 1:repeat
        avg += elapsed_ns(() -> QuarticMinimumGPUStreams(N, A, B, C, D, E, mn)) * 1e-6
    end
    @printf("Execution time (ms): %f\n", avg / repeat)
    println(check(mn, minimum_ref) ? "PASS" : "FAIL")
end

main(ARGS)
