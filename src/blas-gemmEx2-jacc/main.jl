# Port of blas-gemmEx2-cuda: cublasLtMatmul (heuristic algorithm) per data
# type, here LinearAlgebra.mul! on JACC arrays (cuBLAS gemm/gemmEx, not
# cublasLt, on CUDA; other backends untested). CUDA's timed call also creates
# the Lt descriptors and runs the algorithm heuristic; the port times mul! only.
# The CUDA switch over compute32F_mode has no `break`, so
# every FP32 row runs CUBLAS_COMPUTE_32F (TF32/BF16/FP16 compute never used):
# all four FP32 rows are a plain Float32 mul!. FP16 with FP32 compute: mul!
# into a Float32 buffer + a JACC convert kernel (in the timed region). BF16:
# UInt16 storage reinterpreted as Core.BFloat16 so mul! reaches gemmEx with
# FP32 compute. Int8 reaches gemmEx only when m, n, k are multiples of 4
# (else a generic kernel). No PASS/FAIL, as in the original: prints the
# first ten values.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
function f32_to_bf16(f::Float32)  # __float2bfloat16_rn (no NaN inputs here)
    u = reinterpret(UInt32, f)
    return UInt16((u + 0x00007fff + ((u >> 16) & 1)) >> 16)
end

function float2int8(f::Float32, scale::Float32)
    i = unsafe_trunc(Int32, f * scale) % Int8
    i < -127 && (i = Int8(-127))
    i > 127 && (i = Int8(127))
    return i
end

function performance(m, n, k, is_integer, avg_time)
    total_ops = Float64(m) * Float64(n) * Float64(k) * 2
    perf = (total_ops / avg_time) * 1e-9
    scale_string = "G"
    unit_string = is_integer ? "OP/s" : "FLOP/s"
    if perf >= 1000
        perf /= 1000
        scale_string = "T"
    end
    @printf("%f %s%s\n", perf, scale_string, unit_string)
end

@inline function f32_to_f16(i, c, c32)
    @inbounds c[i] = Float16(c32[i])
    return nothing
end

# C (n x m) = B (n x k) * A (k x m), column-major, as cublasLtMatmul(N, N, n, m, k, B, A, C)
function test_gemm(m, n, k, dA, dB, dC, iteration, is_integer; c32 = nothing)
    Bm = reshape(dB, n, k); Am = reshape(dA, k, m); Cm = reshape(dC, n, m)
    C32 = c32 === nothing ? nothing : reshape(c32, n, m)
    gemm = c32 === nothing ? () -> mul!(Cm, Bm, Am) : () -> begin
        mul!(C32, Bm, Am)  # FP32 compute, then round to the half output
        JACC.parallel_for(range = m * n, f = f32_to_f16, args = (dC, c32),
                          sync = false, shmem_size = 0)
    end
    total_time = 0.0
    for i in 0:iteration-1
        t = elapsed_ns(gemm)
        # std::chrono milliseconds truncate each iteration; the first is skipped
        i > 0 && (total_time += Float64(t ÷ 1_000_000))
    end
    if total_time > 0.0
        avg_time = total_time / (iteration - 1)
        performance(m, n, k, is_integer, avg_time * 1e-3)
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <M> <N> <K> <iterations>\n", PROGRAM_FILE)
        @printf("C = A X B (A: M * K, B: K * N, C: M * N)\n")
        exit(1)
    end
    m, n, k, iteration = parse.(Int, args)
    @printf("shape: (%d, %d) x (%d, %d)\n", m, k, k, n)

    fill_d(len) = [Float64(i % 255 - 127) / 127 for i in 0:len-1]
    fill_f(len) = [Float32(i % 255 - 127) / 127.0f0 for i in 0:len-1]
    fA = fill_f(m * k); fB = fill_f(k * n)
    dA = JACC.array(fill_d(m * k)); dB = JACC.array(fill_d(k * n)); dC = JACC.array(Float64, m * n)
    sA = JACC.array(fA); sB = JACC.array(fB); sC = JACC.array(Float32, m * n)
    hA = JACC.array(Float16.(fA)); hB = JACC.array(Float16.(fB)); hC = JACC.array(Float16, m * n)
    h32 = JACC.array(Float32, m * n)
    bfA = JACC.array(reinterpret(Core.BFloat16, f32_to_bf16.(fA)))
    bfB = JACC.array(reinterpret(Core.BFloat16, f32_to_bf16.(fB)))
    bfC = JACC.array(Core.BFloat16, m * n)
    iA = JACC.array(float2int8.(fA, 127.0f0)); iB = JACC.array(float2int8.(fB, 127.0f0))
    iC = JACC.array(Int32, m * n)

    println(">>>>>>>>>>>>>>>>> test fp64 >>>>>>>>>>>>>>>>>")
    test_gemm(m, n, k, dA, dB, dC, iteration, false)
    for mode in ("tf32", "bf16", "fp16", "fp32")
        println(">>>>>>>>>>>>>>>>> test fp32 (compute type $mode) >>>>>>>>>>>>>>>>>")
        test_gemm(m, n, k, sA, sB, sC, iteration, false)
    end
    println(">>>>>>>>>>>>>>>>> test fp16 (compute type fp16) >>>>>>>>>>>>>>>>>")
    test_gemm(m, n, k, hA, hB, hC, iteration, false)
    println(">>>>>>>>>>>>>>>>> test fp16 (compute type fp32) >>>>>>>>>>>>>>>>>")
    test_gemm(m, n, k, hA, hB, hC, iteration, false; c32 = h32)
    println(">>>>>>>>>>>>>>>>> test bfloat16 (compute type fp32) >>>>>>>>>>>>>>>>>")
    test_gemm(m, n, k, bfA, bfB, bfC, iteration, false)
    println(">>>>>>>>>>>>>>>>> test int8 >>>>>>>>>>>>>>>>>")
    test_gemm(m, n, k, iA, iB, iC, iteration, true)

    println(">>>>>>>>>>>>>>>>> compare first ten values >>>>>>>>>>>>>>>>>")
    pr(label, v) = (print(label); for i in 1:10; @printf("%.5f%c", v[i], i == 10 ? '\n' : ' '); end)
    pr("fp64: ", Array(dC)[1:10])
    pr("fp32: ", Array(sC)[1:10])
    pr("fp16: ", Float32.(Array(hC)[1:10]))
    pr("bf16: ", bf16_to_f32.(reinterpret(UInt16, Array(bfC)[1:10])))
    pr("int8: ", Float32.(Array(iC)[1:10]) ./ 127.0f0 ./ 127.0f0)
end

main(ARGS)
