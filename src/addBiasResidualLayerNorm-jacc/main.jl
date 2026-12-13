# addBiasResidualLayerNorm: out = LayerNorm(out + input + bias) * gamma + beta
# per row, in float32, float16 and bfloat16, with FasterTransformer's two
# kernel versions. Ported from addBiasResidualLayerNorm-cuda (-omp has no
# float16/bfloat16 kernel variants).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- element types: Float32, Float16 (native) and bfloat16 as BF16 ----
# Every T op rounds to T, as __hadd/__hsub/__hmul do; double rounding through
# Float32 is exact for bf16 (8-bit significand) and Float16.
struct BF16
    b::UInt16
end
@inline bf16_to_f32(x::BF16) = reinterpret(Float32, UInt32(x.b) << 16)
@inline function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even)
    u = reinterpret(UInt32, f)
    isnan(f) && return BF16(0x7fff)
    return BF16(((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16)
end
Base.:+(a::BF16, b::BF16) = f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b))
Base.:-(a::BF16, b::BF16) = f32_to_bf16(bf16_to_f32(a) - bf16_to_f32(b))
Base.:*(a::BF16, b::BF16) = f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b))

@inline tof(x::Float32) = x
@inline tof(x::Float16) = Float32(x)
@inline tof(x::BF16) = bf16_to_f32(x)
@inline toT(::Type{Float32}, f::Float32) = f
@inline toT(::Type{Float16}, f::Float32) = Float16(f)
@inline toT(::Type{BF16}, f::Float32) = f32_to_bf16(f)

@inline rsqrtf(x::Float32) = @fastmath 1.0f0 / sqrt(x)

# ---- block reduction ----
# blockReduceSum (warp xor-shuffle tree, then warp 0 over the warp totals)
# with the shuffles replaced by JACC.shared exchanges: every work item stores
# its value, a shared tree with strides 16..1 inside each warp gives lane 0
# the butterfly's sum, then work item 0 folds the warp totals in the
# butterfly's order. Only work item 0's
# result is used, as in CUDA.
const W = Int32(1024)          # offset of the warp totals
const SHN = 1024 + 32 + 2      # values, warp totals, s_mean, s_variance
const SMEAN = W + Int32(33)
const SVAR = W + Int32(34)

# lane 0 of a butterfly with masks 16..1: r_k(j) = r_2k(j) + r_2k(j + k)
@inline bstep(v::NTuple{32,Float32}, ::Val{K}) where {K} =
    ntuple(j -> j <= K ? v[j] + v[j+K] : 0.0f0, Val(32))
@inline function bfly(sh, base, nvalid)
    v = ntuple(j -> j - 1 < nvalid ? (@inbounds sh[base+j]) : 0.0f0, Val(32))
    return bstep(bstep(bstep(bstep(bstep(v, Val(16)), Val(8)), Val(4)), Val(2)), Val(1))[1]
end

@inline function block_sum(sh, tid::Int32, B::Int32, val::Float32)
    @inbounds sh[tid+1] = val
    JACC.sync_workgroup()
    lane = tid & Int32(31)
    mask = Int32(16)
    while mask > Int32(0)   # in-warp tree, lane 0 gets the butterfly's sum
        if lane < mask
            @inbounds sh[tid+1] = sh[tid+1] + sh[tid+mask+1]
        end
        JACC.sync_workgroup()
        mask >>= 1
    end
    if lane == 0
        @inbounds sh[W+(tid>>5)+1] = sh[tid+1]
    end
    JACC.sync_workgroup()
    return tid == 0 ? bfly(sh, W, B >> 5) : 0.0f0
end

# ---- kernels (one block of B work items per row) ----
# addBiasResidualPostLayerNormV2: B = n / 8, 4 pairs per work item
function v2_kernel(i, out::AbstractVector{T}, input, bias, gamma, beta,
                   eps::Float32, n::Int32, B::Int32) where {T}
    sh = shared_inline(SharedZeros{Float32,SHN}())
    bid, tid = divrem((i - 1) % Int32, B)
    half = bid * n ÷ Int32(2)
    @inline function ld(k)
        col = (k - Int32(1)) * B + tid
        e = Int32(2) * (half + col)
        c = Int32(2) * col
        @inbounds ((out[e+1] + input[e+1]) + bias[c+1], (out[e+2] + input[e+2]) + bias[c+2])
    end
    loc = (ld(Int32(1)), ld(Int32(2)), ld(Int32(3)), ld(Int32(4)))
    z = toT(T, 0.0f0)
    sx, sy = z, z
    for k in 1:4
        sx = sx + loc[k][1]
        sy = sy + loc[k][2]
    end
    mean = block_sum(sh, tid, B, tof(sx + sy))
    if tid == 0
        @inbounds sh[SMEAN] = mean / Float32(n)
    end
    JACC.sync_workgroup()
    sm = toT(T, @inbounds sh[SMEAN])
    loc2 = ntuple(k -> (loc[k][1] - sm, loc[k][2] - sm), Val(4))
    var = 0.0f0
    for k in 1:4
        v1 = tof(loc2[k][1])
        v2 = tof(loc2[k][2])
        var += v1 * v1 + v2 * v2
    end
    variance = block_sum(sh, tid, B, var)
    if tid == 0
        @inbounds sh[SVAR] = rsqrtf(variance / Float32(n) + eps)
    end
    JACC.sync_workgroup()
    sv = toT(T, @inbounds sh[SVAR])
    for k in 1:4
        col = (Int32(k) - Int32(1)) * B + tid
        e = Int32(2) * (half + col)
        c = Int32(2) * col
        @inbounds out[e+1] = loc2[k][1] * sv * gamma[c+1] + beta[c+1]
        @inbounds out[e+2] = loc2[k][2] * sv * gamma[c+2] + beta[c+2]
    end
    return nothing
end

# addBiasResidualPostLayerNorm<T, N>: B = min(n, 256), N trips per work item
function n_kernel(i, ::Val{N}, out::AbstractVector{T}, input, bias, gamma, beta,
                  eps::Float32, n::Int32, B::Int32) where {N,T}
    sh = shared_inline(SharedZeros{Float32,SHN}())
    bid, tid = divrem((i - 1) % Int32, B)
    row = bid * n
    cache = ntuple(Val(N)) do k
        idx = tid + (Int32(k) - Int32(1)) * B
        idx < n ? tof(@inbounds (out[row+idx+1] + input[row+idx+1]) + bias[idx+1]) : 0.0f0
    end
    mean = 0.0f0
    for k in 1:N
        tid + (Int32(k) - Int32(1)) * B < n && (mean += cache[k])
    end
    mean = block_sum(sh, tid, B, mean)
    if tid == 0
        @inbounds sh[SMEAN] = mean / Float32(n)
    end
    JACC.sync_workgroup()
    sm = @inbounds sh[SMEAN]
    variance = 0.0f0
    for k in 1:N
        tid + (Int32(k) - Int32(1)) * B < n && (variance += (cache[k] - sm) * (cache[k] - sm))
    end
    variance = block_sum(sh, tid, B, variance)
    if tid == 0
        @inbounds sh[SVAR] = variance / Float32(n) + eps
    end
    JACC.sync_workgroup()
    sv = @inbounds sh[SVAR]
    for k in 1:N
        idx = tid + (Int32(k) - Int32(1)) * B
        if idx < n
            @inbounds out[row+idx+1] =
                toT(T, ((cache[k] - sm) * rsqrtf(sv)) * tof(gamma[idx+1]) + tof(beta[idx+1]))
        end
    end
    return nothing
end

# generalAddBiasResidualPostLayerNorm: B = 256, pairs strided by B; the
# biased sum is stored in out between the passes
function general_kernel(i, out::AbstractVector{T}, input, bias, gamma, beta,
                        eps::Float32, n::Int32, B::Int32) where {T}
    sh = shared_inline(SharedZeros{Float32,SHN}())
    bid, tid = divrem((i - 1) % Int32, B)
    hn = n ÷ Int32(2)
    base = bid * n ÷ Int32(2)
    local_out = 0.0f0
    idx = tid
    while idx < hn
        e = Int32(2) * (base + idx)
        c = Int32(2) * idx
        @inbounds tx = (out[e+1] + input[e+1]) + bias[c+1]
        @inbounds ty = (out[e+2] + input[e+2]) + bias[c+2]
        local_out += tof(tx)
        local_out += tof(ty)
        @inbounds out[e+1] = tx
        @inbounds out[e+2] = ty
        idx += B
    end
    mean = block_sum(sh, tid, B, local_out)
    if tid == 0
        @inbounds sh[SMEAN] = mean / Float32(n)
    end
    JACC.sync_workgroup()
    sm = @inbounds sh[SMEAN]
    variance = 0.0f0
    idx = tid
    while idx < hn
        e = Int32(2) * (base + idx)
        fx = tof(@inbounds out[e+1])
        fy = tof(@inbounds out[e+2])
        variance += (fx - sm) * (fx - sm)
        variance += (fy - sm) * (fy - sm)
        idx += B
    end
    variance = block_sum(sh, tid, B, variance)
    if tid == 0
        @inbounds sh[SVAR] = rsqrtf(variance / Float32(n) + eps)
    end
    JACC.sync_workgroup()
    sv = @inbounds sh[SVAR]
    idx = tid
    while idx < hn
        e = Int32(2) * (base + idx)
        c = Int32(2) * idx
        fx = tof(@inbounds out[e+1])
        fy = tof(@inbounds out[e+2])
        @inbounds out[e+1] = toT(T, (fx - sm) * sv * tof(gamma[c+1]) + tof(beta[c+1]))
        @inbounds out[e+2] = toT(T, (fy - sm) * sv * tof(gamma[c+2]) + tof(beta[c+2]))
        idx += B
    end
    return nothing
end

function invoke!(::Val{V}, out, input, bias, gamma, beta, eps, m, n) where {V}
    args = (out, input, bias, gamma, beta, eps, Int32(n))
    if V == 2 && n % 8 == 0
        B = n ÷ 8
        JACC.parallel_for(range = m * B, f = v2_kernel, args = (args..., Int32(B)),
                          sync = false, threads = B, shmem_size = SHN * 4)
    else
        B = min(n, 256)
        num_trips = (n + B - 1) ÷ B
        if num_trips == 1
            JACC.parallel_for(range = m * B, f = n_kernel, args = (Val(1), args..., Int32(B)),
                              sync = false, threads = B, shmem_size = SHN * 4)
        elseif num_trips == 2
            JACC.parallel_for(range = m * B, f = n_kernel, args = (Val(2), args..., Int32(B)),
                              sync = false, threads = B, shmem_size = SHN * 4)
        else
            JACC.parallel_for(range = m * B, f = general_kernel, args = (args..., Int32(B)),
                              sync = false, threads = B, shmem_size = SHN * 4)
        end
    end
end

# ---- host reference (reference.h) ----
function reference_row!(out::Vector{T}, input, bias, gamma, beta, eps, row, n) where {T}
    base = row * n
    mean = 0.0f0
    @inbounds for i in 1:n
        out[base+i] = out[base+i] + (input[base+i] + bias[i])
        mean += tof(out[base+i])
    end
    mean /= Float32(n)
    variance = 0.0f0
    @inbounds for i in 1:n
        diff = tof(out[base+i]) - mean
        variance += diff * diff
    end
    inv_std = 1.0f0 / sqrt(variance / Float32(n) + eps)
    @inbounds for i in 1:n
        out[base+i] = toT(T, (tof(out[base+i]) - mean) * inv_std * tof(gamma[i]) + tof(beta[i]))
    end
end

function reference!(out, input, bias, gamma, beta, eps, m, n)
    Threads.@threads for row in 0:m-1   # rows are independent (outer omp loop)
        reference_row!(out, input, bias, gamma, beta, eps, row, n)
    end
end

function layer(::Type{T}, ::Val{V}, m, n, repeat) where {T,V}
    gen = MT19937(19937)
    input_size = m * n
    h_input = Vector{T}(undef, input_size)
    h_bias = Vector{T}(undef, n)
    h_gamma = Vector{T}(undef, n)
    h_beta = Vector{T}(undef, n)
    for i in 1:input_size
        h_input[i] = toT(T, uniform_float(gen, 0.0f0, 1.0f0))
    end
    for i in 1:n
        h_bias[i] = toT(T, uniform_float(gen, 0.0f0, 1.0f0))
        h_gamma[i] = toT(T, uniform_float(gen, 0.0f0, 1.0f0))
        h_beta[i] = toT(T, uniform_float(gen, 0.0f0, 1.0f0))
    end

    layernorm_eps = Float32(1e-6)
    zT = toT(T, 0.0f0)

    d_input = JACC.array(h_input)
    d_output = JACC.array(fill(zT, input_size))   # need to reset output
    d_bias = JACC.array(h_bias)
    d_gamma = JACC.array(h_gamma)
    d_beta = JACC.array(h_beta)

    # warmup and verify
    r_output = fill(zT, input_size)
    for i in 1:100
        invoke!(Val(V), d_output, d_input, d_bias, d_gamma, d_beta, layernorm_eps, m, n)
        reference!(r_output, h_input, h_bias, h_gamma, h_beta, layernorm_eps, m, n)
    end
    h_output = Array(d_output)

    ok = true
    error_bound = sizeof(T) >= 4 ? 1.0f-4 : 0.5f0
    for i in 1:input_size
        if abs(tof(h_output[i]) - tof(r_output[i])) > error_bound
            @printf("i=%d %f != %f (ref)\n", i - 1, tof(h_output[i]), tof(r_output[i]))
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
    if get(ENV, "MAXERR", "") == "yes"   # scratch accuracy report
        @printf(stderr, "max abs error %g\n", maximum(abs.(tof.(h_output) .- tof.(r_output))))
    end

    reps = Ref(0)
    work = () -> for r in 1:reps[]
        invoke!(Val(V), d_output, d_input, d_bias, d_gamma, d_beta, layernorm_eps, m, n)
    end
    elapsed_ns(work)   # compile the timed closure
    reps[] = repeat
    time = elapsed_ns(work)
    @printf("Average execution time of AddBiasResidualLayerNorm (%d x %d): %f (us)\n",
            m, n, (Float32(time) * 1.0f-3) / repeat)

    foreach(finalize, (d_input, d_output, d_bias, d_gamma, d_beta))
end

function main(args)
    if length(args) != 2 - 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    m = 4096   # batch size

    n = 256
    while n <= 8192
        @printf("---------------- float32 (version 1) -------------\n")
        layer(Float32, Val(1), m, n, repeat)
        @printf("---------------- float32 (version 2) -------------\n")
        layer(Float32, Val(2), m, n, repeat)

        @printf("---------------- float16 (version 1) -------------\n")
        layer(Float16, Val(1), m, n, repeat)
        @printf("---------------- float16 (version 2) -------------\n")
        layer(Float16, Val(2), m, n, repeat)

        @printf("---------------- bfloat16 (version 1) -------------\n")
        layer(BF16, Val(1), m, n, repeat)
        @printf("---------------- bfloat16 (version 2) -------------\n")
        layer(BF16, Val(2), m, n, repeat)
        @printf("\n")
        n *= 2
    end
end

main(ARGS)
