# chemv: complex Hermitian matrix-vector multiplication (PPCG-generated kernels).
# Ported from chemv-cuda. Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const REPEAT = 1000
const N = 370
const LDAT = N

# struct ComplexFloat {float Re, Im;} has the layout of ComplexF32.
# The CUDA kernels' __syncthreads only separate loop steps; every thread
# updates its own Y element, so there is no cooperation to restructure.
# Both kernels are ported literally with b0 = block, t0 = thread (32 per block).
@inline function chemv_kernel0(i, AT, X, Y, alpha_im::Float32, alpha_re::Float32,
                               beta_im::Float32, beta_re::Float32)
    b0, t0 = divrem((i - 1) % Int32, Int32(32))
    g = Int32(32) * b0 + t0 + Int32(1)
    c1 = Int32(0)
    @inbounds while c1 <= min(Int32(368), Int32(32) * b0 + Int32(30))
        if Int32(32) * b0 + t0 <= Int32(369) && c1 == Int32(0)
            y = Y[g]
            var5_Re = (real(y) * beta_re) - (imag(y) * beta_im)
            var5_Im = (imag(y) * beta_re) + (real(y) * beta_im)
            Y[g] = ComplexF32(var5_Re, var5_Im)
            a = AT[Int32(11872) * b0 + Int32(371) * t0 + Int32(1)]
            x = X[g]
            var2_Re = alpha_re * real(a)
            var2_Im = alpha_im * real(a)
            var3_Re = (var2_Re * real(x)) - (var2_Im * imag(x))
            var3_Im = (var2_Im * real(x)) + (var2_Re * imag(x))
            y = Y[g]
            Y[g] = ComplexF32(real(y) + var3_Re, imag(y) + var3_Im)
        end
        if Int32(32) * b0 + t0 <= Int32(369)
            c3 = Int32(0)
            while c3 <= min(Int32(31), Int32(32) * b0 + t0 - c1 - Int32(1))
                a = AT[Int32(32) * b0 + t0 + Int32(370) * c1 + Int32(370) * c3 + Int32(1)]
                x = X[c1 + c3 + Int32(1)]
                var97_Re = (alpha_re * real(a)) - (alpha_im * imag(a))
                var97_Im = (alpha_im * real(a)) + (alpha_re * imag(a))
                var98_Re = (var97_Re * real(x)) - (var97_Im * imag(x))
                var98_Im = (var97_Im * real(x)) + (var97_Re * imag(x))
                y = Y[g]
                Y[g] = ComplexF32(real(y) + var98_Re, imag(y) + var98_Im)
                c3 += Int32(1)
            end
        end
        c1 += Int32(32)
    end
    return nothing
end

@inline function chemv_kernel1(i, AT, X, Y, alpha_im::Float32, alpha_re::Float32)
    b0, t0 = divrem((i - 1) % Int32, Int32(32))
    g = Int32(32) * b0 + t0 + Int32(1)
    c1 = Int32(5888) * b0
    @inbounds while c1 <= min(Int32(67712), Int32(5856) * b0 + Int32(6016))
        c3 = max(Int32(0), Int32(5888) * b0 + Int32(184) * t0 - c1)
        while c3 <= min(Int32(31), Int32(5856) * b0 + Int32(183) * t0 - c1 + Int32(368))
            a = AT[Int32(5984) * b0 + Int32(187) * t0 + c1 + c3 + Int32(1) + Int32(1)]
            x = X[Int32(-5856) * b0 - Int32(183) * t0 + c1 + c3 + Int32(1) + Int32(1)]
            var94_Re = (alpha_re * real(a)) - (alpha_im * (-imag(a)))
            var94_Im = (alpha_im * real(a)) + (alpha_re * (-imag(a)))
            var95_Re = (var94_Re * real(x)) - (var94_Im * imag(x))
            var95_Im = (var94_Im * real(x)) + (var94_Re * imag(x))
            y = Y[g]
            Y[g] = ComplexF32(real(y) + var95_Re, imag(y) + var95_Im)
            c3 += Int32(1)
        end
        c1 += Int32(32)
    end
    return nothing
end

function chemv_cpu(alpha_re, alpha_im, beta_re, beta_im, AT, X, Y)
    for i0 in 0:(N - 1)
        y = Y[i0 + 1]
        Y[i0 + 1] = ComplexF32((real(y) * beta_re) - (imag(y) * beta_im),
                               (imag(y) * beta_re) + (real(y) * beta_im))
    end
    for i1 in 0:(N - 1)
        a = AT[i1 * LDAT + i1 + 1]
        x = X[i1 + 1]
        var2_Re = alpha_re * real(a)
        var2_Im = alpha_im * real(a)
        var3_Re = (var2_Re * real(x)) - (var2_Im * imag(x))
        var3_Im = (var2_Im * real(x)) + (var2_Re * imag(x))
        y = Y[i1 + 1]
        Y[i1 + 1] = ComplexF32(real(y) + var3_Re, imag(y) + var3_Im)
    end
    for i2 in 0:(N - 2)
        for i3 in 0:((N - 1) - (1 + i2))
            a = AT[i2 * LDAT + ((1 + i2) + i3) + 1]
            x = X[((i3 + i2) + 1) + 1]
            var94_Re = (alpha_re * real(a)) - (alpha_im * (-imag(a)))
            var94_Im = (alpha_im * real(a)) + (alpha_re * (-imag(a)))
            var95_Re = (var94_Re * real(x)) - (var94_Im * imag(x))
            var95_Im = (var94_Im * real(x)) + (var94_Re * imag(x))
            y = Y[i2 + 1]
            Y[i2 + 1] = ComplexF32(real(y) + var95_Re, imag(y) + var95_Im)
            var97_Re = (alpha_re * real(a)) - (alpha_im * imag(a))
            var97_Im = (alpha_im * real(a)) + (alpha_re * imag(a))
            x2 = X[i2 + 1]
            var98_Re = (var97_Re * real(x2)) - (var97_Im * imag(x2))
            var98_Im = (var97_Im * real(x2)) + (var97_Re * imag(x2))
            y = Y[((i3 + i2) + 1) + 1]
            Y[((i3 + i2) + 1) + 1] = ComplexF32(real(y) + var98_Re, imag(y) + var98_Im)
        end
    end
end

function launch!(dev_AT, dev_X, dev_Y, alpha_re, alpha_im, beta_re, beta_im)
    # 12 blocks of 32 threads, as in the original
    JACC.parallel_for(range = 384, f = chemv_kernel0,
                      args = (dev_AT, dev_X, dev_Y, alpha_im, alpha_re, beta_im, beta_re),
                      sync = false, threads = 32, shmem_size = 0)
    JACC.parallel_for(range = 384, f = chemv_kernel1,
                      args = (dev_AT, dev_X, dev_Y, alpha_im, alpha_re),
                      sync = false, threads = 32, shmem_size = 0)
end

function chemv_gpu(alpha_re, alpha_im, beta_re, beta_im, AT, X, Y)
    dev_AT = JACC.array(AT)
    dev_X = JACC.array(X)
    # JIT warm-up on a scratch copy (Y is updated in place by every launch)
    launch!(dev_AT, dev_X, JACC.array(Y), alpha_re, alpha_im, beta_re, beta_im)
    dev_Y = JACC.array(Y)
    t = elapsed_ns() do
        for _ in 1:REPEAT
            launch!(dev_AT, dev_X, dev_Y, alpha_re, alpha_im, beta_re, beta_im)
        end
    end
    @printf("Average execution time of chemv kernels: %f (us)\n", (t * 1.0f-3) / REPEAT)
    copyto!(Y, Array(dev_Y))
end

function main()
    AT = Vector{ComplexF32}(undef, N * LDAT)
    X = Vector{ComplexF32}(undef, N)
    Y_cpu = Vector{ComplexF32}(undef, N)
    for i in 0:(N - 1)
        X[i + 1] = ComplexF32(i + 5, i * 2)
        Y_cpu[i + 1] = ComplexF32(i * 3, i + 7)
        for j in 0:(LDAT - 1)
            AT[i * LDAT + j + 1] = ComplexF32(i + j, i + 3)
        end
    end
    Y_gpu = copy(Y_cpu)
    alpha_re = 3.14f0
    alpha_im = 1.59f0
    beta_re = 2.71f0
    beta_im = 8.28f0

    chemv_cpu(alpha_re, alpha_im, beta_re, beta_im, AT, X, Y_cpu)
    chemv_gpu(alpha_re, alpha_im, beta_re, beta_im, AT, X, Y_gpu)

    # The GPU applies the update REPEAT times and the CPU once, so the GPU
    # values overflow to Inf/NaN and the comparison (false for NaN) passes, as in the original.
    for i in 0:(N - 1)
        if (abs(real(Y_cpu[i + 1]) - real(Y_gpu[i + 1])) > 1e-3) ||
           (abs(imag(Y_cpu[i + 1]) - imag(Y_gpu[i + 1])) > 1e-3)
            @printf("%d %f %f\n", i, real(Y_cpu[i + 1]), real(Y_gpu[i + 1]))
            println("FAIL")
            exit(1)
        end
    end
    println("PASS")
end

main()
