# Port of blas-dot-cuda: cublasDotEx for FP64/FP32/FP16/BF16. FP64/FP32/FP16
# use LinearAlgebra.dot on JACC arrays (cublasDdot/Sdot, and cublasDotEx with
# FP32 compute for Float16, on CUDA). BF16 has no stdlib type: UInt16 storage
# and a JACC reduction with FP32 accumulation, rounded to BF16 like DotEx.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: dot
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# bf16 stored as UInt16
struct BF16 end
bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
function f32_to_bf16(f::Float32)  # round to nearest even (no NaN inputs here)
    u = reinterpret(UInt32, f)
    return UInt16((u + 0x00007fff + ((u >> 16) & 1)) >> 16)
end
# double -> bf16 in one rounding (__double2bfloat16): pick the nearer neighbour, ties to even
function f64_to_bf16(x::Float64)
    lo = (reinterpret(UInt32, Float32(x, RoundToZero)) >> 16) % UInt16
    hi = lo + UInt16(1)
    dl = abs(x - Float64(bf16_to_f32(lo))); dh = abs(x - Float64(bf16_to_f32(hi)))
    return (dl < dh || (dl == dh && iseven(lo))) ? lo : hi
end

storage(::Type{T}) where {T} = T
storage(::Type{BF16}) = UInt16
from_f64(::Type{T}, x) where {T} = T(x)
from_f64(::Type{BF16}, x) = f64_to_bf16(x)
to_f32(x::UInt16) = bf16_to_f32(x)
to_f32(x) = Float32(x)
to_f64(x::UInt16) = Float64(bf16_to_f32(x))
to_f64(x) = Float64(x)

@inline bf16_mul(x, y) = bf16_to_f32(x) * bf16_to_f32(y)

device_dot(::Type{T}, a, b, n) where {T} = dot(a, b)
device_dot(::Type{BF16}, a, b, n) = f32_to_bf16(mapreduce(bf16_mul, +, a, b; init = 0.0f0))

function run_dot(::Type{T}, n, iters) where {T}
    S = storage(T)
    target = 32752.0
    srcA = Vector{S}(undef, n)
    srcB = Vector{S}(undef, n)
    s = 0.0
    for i in 1:n
        srcA[i] = from_f64(T, sqrt(target / n))
        srcB[i] = from_f64(T, sqrt(target / n))
        s += to_f32(srcA[i]) * to_f32(srcB[i])
    end

    if T === Float16
        ref = Float64(Float32(Float16(Float32(s))))
        tol = abs(ref) * 0x1p-10
    elseif T === BF16
        ref = Float64(bf16_to_f32(f32_to_bf16(Float32(s))))
        tol = abs(ref) * 0x1p-7
    else
        ref = s
        tol = 1e-1
    end

    d_srcA = JACC.array(srcA)
    d_srcB = JACC.array(srcB)

    dst = device_dot(T, d_srcA, d_srcB, n)  # warm-up (JIT); CUDA has no warm-up
    t = elapsed_ns() do
        for _ in 1:iters
            dst = device_dot(T, d_srcA, d_srcB, n)
        end
    end
    @printf("Average cublasDotEx execution time %f (ms)\n", (t * 1.0f-6) / iters)

    d = to_f64(dst)
    @printf("Host: %f  Device: %f\n", ref, d)
    @printf("%s\n\n", abs(d - ref) <= tol ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int, args[1]); iters = parse(Int, args[2])
    @printf("\nFP64 Dot\n"); run_dot(Float64, n, iters)
    @printf("\nFP32 Dot\n"); run_dot(Float32, n, iters)
    @printf("\nFP16 Dot\n"); run_dot(Float16, n, iters)
    @printf("\nBF16 Dot\n"); run_dot(BF16, n, iters)
end

main(ARGS)
