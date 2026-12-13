# fma: implicit gather-scatter FMA c[out_idx[i], :] += a[in_idx[i], :] * b
# in FP16, BF16, FP32 and FP64, "basic" and "rowwise" kernels.
# Ported from fma-cuda. Usage: julia --project=../jacc-common main.jl NA NC C num_ops repeat
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels stage b in shared memory only as a cache: read it from
# global memory. The vector width (4 floats, 8 halves/bf16, 1 double per
# work item in "basic") is kept as the work split; the aligned vector path
# and the scalar fallback compute the same values, so loads are scalar.

# bf16 stored as UInt16
struct BF16 end
bf16_to_f32(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
function f32_to_bf16(f::Float32)  # round to nearest even (no NaN inputs here)
    u = reinterpret(UInt32, f)
    return UInt16((u + 0x00007fff + ((u >> 16) & 1)) >> 16)
end

storage(::Type{BF16}) = UInt16
storage(::Type{T}) where {T} = T
from_int(::Type{BF16}, x) = f32_to_bf16(Float32(x))
from_int(::Type{T}, x) where {T} = T(x)
to_f64(x::UInt16) = Float64(bf16_to_f32(x))
to_f64(x) = Float64(x)
vecw(::Type{Float32}) = Int32(4)
vecw(::Type{Float16}) = Int32(8)
vecw(::Type{BF16}) = Int32(8)
vecw(::Type{Float64}) = Int32(1)

# c + a * b with the original's roundings (bf16: product rounded, then sum)
@inline madd(c::UInt16, a::UInt16, b::UInt16) =
    f32_to_bf16(bf16_to_f32(c) + bf16_to_f32(f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b))))
@inline madd(c::T, a::T, b::T) where {T<:AbstractFloat} = c + a * b

@inline function fma_basic_kernel(i, a, b, c, in_idx, out_idx, num_ops::Int32, C::Int32,
                                  NA::Int32, NC::Int32, W::Int32)
    idx = (i - 1) % Int32
    Cv = C ÷ W
    Cr = C % W
    tv = num_ops * Cv
    @inbounds if idx < tv
        op = idx ÷ Cv
        v = idx % Cv
        ii = in_idx[op + Int32(1)]
        oi = out_idx[op + Int32(1)]
        (ii < 0 || ii >= NA || oi < 0 || oi >= NC) && return nothing
        for k in Int32(0):(W - Int32(1))
            ch = v * W + k
            c[oi * C + ch + Int32(1)] = madd(c[oi * C + ch + Int32(1)], a[ii * C + ch + Int32(1)], b[ch + Int32(1)])
        end
    elseif Cr > 0
        op = idx - tv
        ii = in_idx[op + Int32(1)]
        oi = out_idx[op + Int32(1)]
        (ii < 0 || ii >= NA || oi < 0 || oi >= NC) && return nothing
        for ch in (Cv * W):(C - Int32(1))
            c[oi * C + ch + Int32(1)] = madd(c[oi * C + ch + Int32(1)], a[ii * C + ch + Int32(1)], b[ch + Int32(1)])
        end
    end
    return nothing
end

@inline function fma_rowwise_kernel(i, a, b, c, in_idx, out_idx, C::Int32, NA::Int32, NC::Int32)
    op = (i - 1) % Int32
    @inbounds begin
        ii = in_idx[op + Int32(1)]
        oi = out_idx[op + Int32(1)]
        (ii < 0 || ii >= NA || oi < 0 || oi >= NC) && return nothing
        for ch in Int32(0):(C - Int32(1))
            c[oi * C + ch + Int32(1)] = madd(c[oi * C + ch + Int32(1)], a[ii * C + ch + Int32(1)], b[ch + Int32(1)])
        end
    end
    return nothing
end

function run_fma(::Type{T}, a, b, c, in_idx, out_idx, num_ops, C, NA, NC, kind) where {T}
    if kind === :rowwise
        JACC.parallel_for(range = Int(num_ops), f = fma_rowwise_kernel,
                          args = (a, b, c, in_idx, out_idx, C, NA, NC), sync = false, shmem_size = 0)
    else
        W = vecw(T)
        total = Int(num_ops) * Int(C ÷ W) + (C % W > 0 ? Int(num_ops) : 0)
        JACC.parallel_for(range = total, f = fma_basic_kernel,
                          args = (a, b, c, in_idx, out_idx, num_ops, C, NA, NC, W), sync = false, shmem_size = 0)
    end
end

function reference!(r, a, b, in_idx, out_idx, num_ops, C, NA, NC)
    for op in 1:num_ops
        ii = Int(in_idx[op]); oi = Int(out_idx[op])
        (ii < 0 || ii >= NA || oi < 0 || oi >= NC) && continue
        for ch in 0:(C - 1)
            r[oi * C + ch + 1] = madd(r[oi * C + ch + 1], a[ii * C + ch + 1], b[ch + 1])
        end
    end
end

function check(h_c, h_r)
    for k in eachindex(h_c)
        to_f64(h_c[k]) - to_f64(h_r[k]) > 1e-3 && return false
    end
    return true
end

function fma_bench(::Type{T}, NA, NC, C, num_ops, repeat) where {T}
    S = storage(T)
    a_size = NA * C; b_size = C; c_size = NC * C
    h_a = Vector{S}(undef, a_size)
    h_b = Vector{S}(undef, b_size)
    h_i_idx = Vector{Int32}(undef, num_ops)
    h_o_idx = Int32.(0:(num_ops - 1))  # unique values (num_ops <= NC)

    g = CRand(123)
    for k in 1:a_size; h_a[k] = from_int(T, crand(g) % 5); end
    for k in 1:b_size; h_b[k] = from_int(T, crand(g) % 3 - 1); end
    for k in 1:num_ops; h_i_idx[k] = Int32(crand(g) % NA); end

    d_a = JACC.array(h_a); d_b = JACC.array(h_b)
    d_c = JACC.array(S, c_size)
    d_i_idx = JACC.array(h_i_idx); d_o_idx = JACC.array(h_o_idx)
    n32, C32, NA32, NC32 = Int32(num_ops), Int32(C), Int32(NA), Int32(NC)
    h_c = Vector{S}(undef, c_size)

    # warmup and verify
    fill!(d_c, zero(S))
    run_fma(T, d_a, d_b, d_c, d_i_idx, d_o_idx, n32, C32, NA32, NC32, :basic)
    copyto!(h_c, d_c)
    h_r = zeros(S, c_size)
    reference!(h_r, h_a, h_b, h_i_idx, h_o_idx, num_ops, C, NA, NC)
    ok = check(h_c, h_r)

    fill!(d_c, zero(S))
    run_fma(T, d_a, d_b, d_c, d_i_idx, d_o_idx, n32, C32, NA32, NC32, :rowwise)
    copyto!(h_c, d_c)
    ok = check(h_c, h_r) && ok
    println(ok ? "PASS" : "FAIL")

    for (kind, label) in ((:basic, "basic"), (:rowwise, "rowwise"))
        work = () -> run_fma(T, d_a, d_b, d_c, d_i_idx, d_o_idx, n32, C32, NA32, NC32, kind)
        elapsed_ns(work)  # compile the timed closure
        time = 0.0
        for _ in 1:repeat
            fill!(d_c, zero(S))
            time += elapsed_ns(work)
        end
        @printf("Average execution time of %s kernel: %f (us)\n", label, (time * 1.0f-3) / repeat)
    end
end

function main(args)
    if length(args) != 5
        println("Usage: main.jl <NA> <NC> <C> <num_ops> <repeat>")
        println("<Number of rows in A> <Number of rows in C> <Number of channels/columns> <Number of operations>")
        exit(1)
    end
    NA, NC, C, num_ops, repeat = parse.(Int, args)
    if num_ops > NC
        println("Error: Number of operations is larger than number of rows in C")
        exit(1)
    end
    for _ in 1:2  # Two trials
        println("FP16 FMA"); fma_bench(Float16, NA, NC, C, num_ops, repeat)
        println("BF16 FMA"); fma_bench(BF16, NA, NC, C, num_ops, repeat)
        println("FP32 FMA"); fma_bench(Float32, NA, NC, C, num_ops, repeat)
        println("FP64 FMA"); fma_bench(Float64, NA, NC, C, num_ops, repeat)
    end
end

main(ARGS)
