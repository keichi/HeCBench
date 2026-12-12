# quantVLLM: vLLM's static/dynamic (azp) int8 quantization per token, for
# FP16, BF16 and FP32 inputs. Ported from quantVLLM-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <number of tokens> <hidden size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# __nv_bfloat16 stored as UInt16
struct BF16
    x::UInt16
end
@inline tofloat(v::BF16) = reinterpret(Float32, UInt32(v.x) << 16)
@inline tofloat(v::Float16) = Float32(v)
@inline tofloat(v::Float32) = v
function bf16_rn(f::Float32)  # float -> bf16, round to nearest even (host only)
    u = reinterpret(UInt32, f)
    return BF16(((u + 0x00007fff + ((u >> 16) & 0x1)) >> 16) % UInt16)
end
from_int(::Type{BF16}, v) = bf16_rn(Float32(v))
from_int(::Type{T}, v) where {T} = T(v)

# utils.h; Julia's round is nearbyint (ties to even)
@inline function float_to_int8_rn(x::Float32)
    dst = clamp(round(x), -128.0f0, 127.0f0)
    return unsafe_trunc(Int32, dst) % Int8
end
@inline function float_to_int32_rn(x::Float32)
    dst = round(x)
    dst >= Float32(typemax(Int32)) && return typemax(Int32)
    dst <= Float32(typemin(Int32)) && return typemin(Int32)
    return unsafe_trunc(Int32, dst)
end
@inline int32_to_int8(x::Int32) = clamp(x, Int32(-128), Int32(127)) % Int8

const FLT_MIN = floatmin(Float32)
const FLT_MAX = floatmax(Float32)

# ---- static kernels: one work item per element ----
@inline function static_kernel(i, input, out, scale::Float32)
    @inbounds out[i] = float_to_int8_rn(tofloat(input[i]) / scale)
    return nothing
end

@inline function static_azp_kernel(i, input, out, scale::Float32, azp::Int32)
    @inbounds val = tofloat(input[i])
    @inbounds out[i] = int32_to_int8(float_to_int32_rn(val / scale) + azp)
    return nothing
end

# ---- dynamic kernels ----
# cub::BlockReduce over a token's row becomes LANES work items per token that
# write strided partial max/min values, one item per token that folds them
# (max/min are exact in any order), then one item per element.
const LANES = Int32(128)

@inline function partial_absmax_kernel(i, input, pmax, hidden::Int32)
    t, l = divrem((i - 1) % Int32, LANES)
    base = t * hidden
    absmax_val = 0.0f0
    for j in l:LANES:(hidden - Int32(1))
        @inbounds val = tofloat(input[base + j + Int32(1)])
        val = val > 0.0f0 ? val : -val
        absmax_val = val > absmax_val ? val : absmax_val
    end
    @inbounds pmax[i] = absmax_val
    return nothing
end

@inline function absmax_scale_kernel(t, pmax, scale)
    base = (t - 1) * LANES
    m = @inbounds pmax[base + 1]
    for l in 2:LANES
        @inbounds v = pmax[base + l]
        m = v > m ? v : m
    end
    @inbounds scale[t] = m / 127.0f0
    @inbounds pmax[base + 1] = m  # the block's absmax, kept for the quantize pass
    return nothing
end

@inline function dynamic_quant_kernel(i, input, out, pmax, hidden::Int32)
    t = ((i - 1) % Int32) ÷ hidden
    tmp_scale = 127.0f0 / @inbounds(pmax[t * LANES + Int32(1)])
    @inbounds out[i] = float_to_int8_rn(tofloat(input[i]) * tmp_scale)
    return nothing
end

@inline function partial_minmax_kernel(i, input, pmax, pmin, hidden::Int32)
    t, l = divrem((i - 1) % Int32, LANES)
    base = t * hidden
    max_val = FLT_MIN
    min_val = FLT_MAX
    for j in l:LANES:(hidden - Int32(1))
        @inbounds val = tofloat(input[base + j + Int32(1)])
        max_val = max_val < val ? val : max_val  # std::max(a, b): a < b ? b : a
        min_val = val < min_val ? val : min_val  # std::min(a, b): b < a ? b : a
    end
    @inbounds pmax[i] = max_val
    @inbounds pmin[i] = min_val
    return nothing
end

@inline function azp_scale_kernel(t, pmax, pmin, scale, azp)
    base = (t - 1) * LANES
    max_val = @inbounds pmax[base + 1]
    min_val = @inbounds pmin[base + 1]
    for l in 2:LANES
        @inbounds v = pmax[base + l]
        max_val = v > max_val ? v : max_val
        @inbounds v = pmin[base + l]
        min_val = v < min_val ? v : min_val
    end
    scale_val = (max_val - min_val) / 255.0f0
    azp_float = round(-128.0f0 - min_val / scale_val)
    @inbounds scale[t] = scale_val
    @inbounds azp[t] = unsafe_trunc(Int32, azp_float)
    return nothing
end

@inline function dynamic_azp_quant_kernel(i, input, out, scale, azp, hidden::Int32)
    t = ((i - 1) % Int32) ÷ hidden + Int32(1)
    @inbounds scale_val = scale[t]
    @inbounds azp_val = azp[t]
    @inbounds val = tofloat(input[i])
    @inbounds out[i] = int32_to_int8(float_to_int32_rn(val / scale_val) + azp_val)
    return nothing
end

function static_scaled_int8_quant(out, input, hidden, num_tokens, scale, azp)
    n = hidden * num_tokens
    if azp == 0
        JACC.parallel_for(range = n, f = static_kernel, args = (input, out, scale), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = n, f = static_azp_kernel, args = (input, out, scale, azp), sync = false, shmem_size = 0)
    end
end

function dynamic_scaled_int8_quant(out, input, hidden, num_tokens, scales, azp, pmax, pmin)
    n = Int(hidden) * num_tokens
    np = num_tokens * Int(LANES)
    if azp === nothing
        JACC.parallel_for(range = np, f = partial_absmax_kernel, args = (input, pmax, hidden), sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_tokens, f = absmax_scale_kernel, args = (pmax, scales), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = n, f = dynamic_quant_kernel, args = (input, out, pmax, hidden), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = np, f = partial_minmax_kernel, args = (input, pmax, pmin, hidden), sync = false, shmem_size = 0)
        JACC.parallel_for(range = num_tokens, f = azp_scale_kernel, args = (pmax, pmin, scales, azp), sync = false, shmem_size = 0, threads = 256)
        JACC.parallel_for(range = n, f = dynamic_azp_quant_kernel, args = (input, out, scales, azp, hidden), sync = false, shmem_size = 0)
    end
end

# ---- reference.h ----
function static_ref!(out, input, scale, num_tokens, hidden)
    for t in 0:(num_tokens - 1), i in 1:hidden
        out[t * hidden + i] = float_to_int8_rn(tofloat(input[t * hidden + i]) / scale)
    end
end

function static_azp_ref!(out, input, scale, azp, num_tokens, hidden)
    for t in 0:(num_tokens - 1), i in 1:hidden
        val = tofloat(input[t * hidden + i])
        out[t * hidden + i] = int32_to_int8(float_to_int32_rn(val / scale) + azp)
    end
end

function dynamic_ref!(out, input, scale, num_tokens, hidden)
    for t in 0:(num_tokens - 1)
        absmax_val = 0.0f0
        for i in 1:hidden
            val = tofloat(input[t * hidden + i])
            val = val > 0.0f0 ? val : -val
            absmax_val = val > absmax_val ? val : absmax_val
        end
        scale[t + 1] = absmax_val / 127.0f0
        tmp_scale = 127.0f0 / absmax_val
        for i in 1:hidden
            out[t * hidden + i] = float_to_int8_rn(tofloat(input[t * hidden + i]) * tmp_scale)
        end
    end
end

function dynamic_azp_ref!(out, input, scale, azp, num_tokens, hidden)
    for t in 0:(num_tokens - 1)
        max_val = FLT_MIN
        min_val = FLT_MAX
        for i in 1:hidden
            val = tofloat(input[t * hidden + i])
            max_val = max_val < val ? val : max_val
            min_val = val < min_val ? val : min_val
        end
        scale_val = (max_val - min_val) / 255.0f0
        azp_val = unsafe_trunc(Int32, round(-128.0f0 - min_val / scale_val))
        scale[t + 1] = scale_val
        azp[t + 1] = azp_val
        for i in 1:hidden
            val = tofloat(input[t * hidden + i])
            out[t * hidden + i] = int32_to_int8(float_to_int32_rn(val / scale_val) + azp_val)
        end
    end
end

function compare_int8_tol(a, b, atol)
    for i in eachindex(a)
        abs(Int(a[i]) - Int(b[i])) > atol && return 1
    end
    return 0
end

function timed(name, repeat, work)
    work()  # JIT warm-up (not timed)
    t = elapsed_ns() do
        for i in 1:repeat
            work()
        end
    end
    @printf("Average execution time of %s kernel: %f (us)\n", name, (t * 1.0f-3) / repeat)
end

function quant(::Type{T}, num_tokens, hidden_size, repeat) where {T}
    n = hidden_size * num_tokens
    g = CRand(123)
    h_input = Vector{T}(undef, n)
    for i in 1:n
        h_input[i] = from_int(T, crand(g) % 1000 - 300)
    end
    h_scale = Vector{Float32}(undef, num_tokens)
    h_azp = Vector{Int32}(undef, num_tokens)
    h_output = Vector{Int8}(undef, n)
    h_output_r = Vector{Int8}(undef, n)

    d_input = JACC.array(h_input)
    d_output = JACC.array(Int8, n)
    d_scale = JACC.array(Float32, num_tokens)
    d_azp = JACC.array(Int32, num_tokens)
    pmax = JACC.array(Float32, num_tokens * Int(LANES))
    pmin = JACC.array(Float32, num_tokens * Int(LANES))
    hidden = Int32(hidden_size)

    scale = 0.1f0
    error = 0

    azp = Int32(0)
    timed("static_scaled_int8_quant", repeat,
          () -> static_scaled_int8_quant(d_output, d_input, hidden, num_tokens, scale, azp))
    copyto!(h_output, d_output)
    static_ref!(h_output_r, h_input, scale, num_tokens, hidden_size)
    error = compare_int8_tol(h_output, h_output_r, 1)

    azp2 = Int32(54)
    timed("static_scaled_int8_quant_azp", repeat,
          () -> static_scaled_int8_quant(d_output, d_input, hidden, num_tokens, scale, azp2))
    copyto!(h_output, d_output)
    static_azp_ref!(h_output_r, h_input, scale, azp2, num_tokens, hidden_size)
    error += compare_int8_tol(h_output, h_output_r, 1)

    timed("dynamic_scaled_int8_quant", repeat,
          () -> dynamic_scaled_int8_quant(d_output, d_input, hidden, num_tokens, d_scale, nothing, pmax, pmin))
    copyto!(h_output, d_output)
    dynamic_ref!(h_output_r, h_input, h_scale, num_tokens, hidden_size)
    error += compare_int8_tol(h_output, h_output_r, 1)

    timed("dynamic_scaled_int8_quant_azp", repeat,
          () -> dynamic_scaled_int8_quant(d_output, d_input, hidden, num_tokens, d_scale, d_azp, pmax, pmin))
    copyto!(h_output, d_output)
    dynamic_azp_ref!(h_output_r, h_input, h_scale, h_azp, num_tokens, hidden_size)
    # atol=2: if AZP is off by 1, rounding-to-even can make the output differ by 2
    error += compare_int8_tol(h_output, h_output_r, 2)

    println(error != 0 ? "FAIL" : "PASS")
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of tokens> <hidden size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_tokens, hidden_size, repeat = parse.(Int, args)

    println("Input type is FP16")
    quant(Float16, num_tokens, hidden_size, repeat)

    println("Input type is BF16")
    quant(BF16, num_tokens, hidden_size, repeat)

    println("Input type is FP32")
    quant(Float32, num_tokens, hidden_size, repeat)
end

main(ARGS)
