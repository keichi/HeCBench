# convolution3D: direct convolution (NCHW input, MCKK filter) with three grid
# organizations. Ported from convolution3D-omp; the three kernels (s1, s2, s3)
# and the output text follow convolution3D-cuda (cuDNN s4 is off by default).
# Usage: julia --project=../jacc-common main.jl N C M Win Hin K repeat
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TILE_WIDTH = Int32(16)

# One work item per CUDA thread: each run of 256 items is one 16x16 block, and
# the block index is split in the order of the variant's grid: s1 (N, M, Z),
# s2 (M, Z, N), s3 (Z, N, M), first dimension fastest.
@inline function conv3d_kernel(i, ::Val{S}, X, W, Y, C::Int32, M::Int32, K::Int32,
                               Hin::Int32, Win::Int32, Hout::Int32, Wout::Int32,
                               W_grid::Int32, g1::Int32, g2::Int32) where {S}
    blk, l = divrem((i - 1) % Int32, TILE_WIDTH * TILE_WIDTH)
    ty, tx = divrem(l, TILE_WIDTH)
    r, b1 = divrem(blk, g1)
    b3, b2 = divrem(r, g2)
    if S == 1
        n, m, z = b1, b2, b3
    elseif S == 2
        m, z, n = b1, b2, b3
    else
        z, n, m = b1, b2, b3
    end
    h = z ÷ W_grid * TILE_WIDTH + ty
    w = z % W_grid * TILE_WIDTH + tx
    if h < Hout && w < Wout
        s = 0.0f0
        for c in Int32(0):(C - Int32(1))
            xb = ((n * C + c) * Hin + h) * Win + w
            wb = ((m * C + c) * K) * K
            for p in Int32(0):(K - Int32(1))
                for q in Int32(0):(K - Int32(1))
                    @inbounds s = muladd(X[xb + p * Win + q + Int32(1)], W[wb + p * K + q + Int32(1)], s)
                end
            end
        end
        @inbounds Y[((n * M + m) * Hout + h) * Wout + w + Int32(1)] = s
    end
    return nothing
end

# Hin = Hout-1+K; max(h+p) is Hin - 1 as max(h) = Hout-1 and max(p) = K-1
function reference!(X, W, Y, N, M, C, K, Hin, Win, Hout, Wout)
    II(n, c, h, w) = n * C * Hin * Win + c * Hin * Win + h * Win + w + 1
    WI(n, c, h, w) = n * C * K * K + c * K * K + h * K + w + 1
    OI(n, c, h, w) = n * M * Hout * Wout + c * Hout * Wout + h * Wout + w + 1
    for n in 0:(N - 1), m in 0:(M - 1), h in 0:(Hout - 1), w in 0:(Wout - 1)
        Y[OI(n, m, h, w)] = 0
        for c in 0:(C - 1), p in 0:(K - 1), q in 0:(K - 1)
            Y[OI(n, m, h, w)] += X[II(n, c, h + p, w + q)] * W[WI(m, c, p, q)]
        end
    end
end

function verify(Y, Y_ref)
    ok = true
    for i in eachindex(Y)
        if abs(Y[i] - Y_ref[i]) > 1.0f-3
            @printf("%f (device) != %f (reference)\n", Y[i], Y_ref[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function conv3D(N, C, M, Win, Hin, K, repeat)
    Hout = Hin - K + 1
    Wout = Win - K + 1
    X_size = N * C * Hin * Win
    W_size = M * C * K * K
    Y_size = N * M * Hout * Wout

    g = CRand(123)
    Wt = Float32[crand(g) % 31 for _ in 1:W_size]
    X = Float32[crand(g) % 13 for _ in 1:X_size]
    Y = fill(-1.0f0, Y_size)
    Y_ref = fill(-1.0f0, Y_size)

    reference!(X, Wt, Y_ref, N, M, C, K, Hin, Win, Hout, Wout)

    dX = JACC.array(X)
    dW = JACC.array(Wt)
    dY = JACC.array(Y)

    W_grid = cld(Wout, Int(TILE_WIDTH))
    H_grid = cld(Hout, Int(TILE_WIDTH))
    Z = H_grid * W_grid

    @printf("input dimensions: C=%d Win=%d Hin=%d\n", C, Win, Hin)
    @printf("output dimensions: M=%d Wout=%d Hout=%d\n", M, Wout, Hout)
    @printf("3D grid dimensions: N=%d M=%d Z=%d\n", N, M, Z)

    grids = ((N, M), (M, Z), (Z, N))  # first two grid dimensions of s1, s2, s3
    nitems = N * M * Z * Int(TILE_WIDTH)^2
    for S in 1:3
        args = (Val(S), dX, dW, dY, Int32.((C, M, K, Hin, Win, Hout, Wout, W_grid))...,
                Int32(grids[S][1]), Int32(grids[S][2]))
        launch() = JACC.parallel_for(range = nitems, f = conv3d_kernel, args = args,
                                     sync = false, threads = 256, shmem_size = 0)
        launch()  # JIT warm-up (the result is the same)
        t = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        @printf("Average kernel execution time of conv3d_s%d kernel: %f (us)\n", S,
                Float32(t * 1.0f-3) / repeat)
        copyto!(Y, dY)
        verify(Y, Y_ref)
    end
end

function main(args)
    if length(args) != 7
        @printf("Usage: %s <batch size:N> <input channels:C> <output feature maps:M>", PROGRAM_FILE)
        @printf(" <input width:Win> <input height:Hin> <kernel size:K> <repeat>\n")
        exit(1)
    end
    N, C, M, W, H, K, repeat = parse.(Int, args)

    println("3D convolution (FP32)")
    println("\n========== Warmup start ==========")
    conv3D(N, C, M, W, H, K, 1000)
    println("\n========== Warmup done ==========")
    conv3D(N, C, M, W, H, K, repeat)
end

main(ARGS)
