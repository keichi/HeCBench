# rmsnorm-quant: fused RMSNorm + static per-tensor FP8 E4M3 (OCP) quantization.
# Ported from rmsnorm-quant-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <rows> <cols> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels reduce each row's sum of squares with a block reduction
# (warp shuffles + shared memory) over a persistent grid. Here: L lanes per row
# write strided partial sums, one work item per row folds them, then one work
# item per 4 elements writes the quantized outputs. The block size and the
# single-read/two-pass choice only change the CUDA launch; the port computes the
# same result for every block size and prints the original's labels.

const kVec = 4
const kMaxVpt = 16
const L = Int32(128)   # lanes per row

# ---- FP8 E4M3 (fp8_e4m3.h), shared by kernel and reference ----
fp8_max(fnuz::Bool) = fnuz ? 240.0f0 : 448.0f0

function fp8_e4m3_to_f32(v::UInt8, fnuz::Bool)
    bias = fnuz ? 8 : 7
    sign = (v >> 7) & 0x1
    ex = Int((v >> 3) & 0xf)
    mant = v & 0x7
    if fnuz
        v == 0x80 && return NaN32
    elseif ex == 0xf && mant == 0x7
        return NaN32
    end
    sgn = sign != 0 ? -1.0f0 : 1.0f0
    ex == 0 && return sgn * ldexp(Float32(mant), 1 - bias - 3)
    return sgn * ldexp(Float32(8 + mant), ex - bias - 3)
end

@inline function round_to_even(x::Float32)
    fl = floor(x)
    diff = x - fl
    i = unsafe_trunc(UInt32, fl)
    diff < 0.5f0 && return i
    diff > 0.5f0 && return i + UInt32(1)
    return (i & UInt32(1)) != 0 ? i + UInt32(1) : i
end

@inline function f32_to_fp8_e4m3(f::Float32, fnuz::Bool)
    bias = fnuz ? Int32(8) : Int32(7)
    sign = (reinterpret(UInt32, f) >> 31) & UInt32(1)
    af = abs(f)
    if isnan(f) || isinf(f)
        fnuz && return 0x80
        return ((sign << 7) | UInt32(0x7f)) % UInt8
    end
    af == 0.0f0 && return fnuz ? 0x00 : (sign << 7) % UInt8
    max_normal = fp8_max(fnuz)
    m, e = frexp(af)
    biased = (e % Int32 - Int32(1)) + bias
    frac = m * 2.0f0
    if biased <= 0
        step = fnuz ? Float32(2.0^-10) : Float32(2.0^-9)   # ldexpf(1, 1 - bias - 3)
        q = round_to_even(af / step)
        q == 0 && return fnuz ? 0x00 : (sign << 7) % UInt8
        q >= 8 && return ((sign << 7) | (UInt32(1) << 3) | ((q - UInt32(8)) & UInt32(7))) % UInt8
        return ((sign << 7) | q) % UInt8
    end
    q = round_to_even((frac - 1.0f0) * 8.0f0)
    if q == 8
        q = UInt32(0)
        biased += Int32(1)
    end
    if fnuz
        (biased > 15 || af > max_normal) && return ((sign << 7) | UInt32(0x7f)) % UInt8
    else
        (biased > 15 || (biased == 15 && q >= 7) || af > max_normal) &&
            return ((sign << 7) | UInt32(0x7e)) % UInt8
    end
    return ((sign << 7) | (reinterpret(UInt32, biased) << 3) | (q & UInt32(7))) % UInt8
end

# fmaxf/fminf: return the non-NaN operand
@inline cfmax(a::Float32, b::Float32) = isnan(a) ? b : isnan(b) ? a : max(a, b)
@inline cfmin(a::Float32, b::Float32) = isnan(a) ? b : isnan(b) ? a : min(a, b)

@inline function scaled_fp8(val::Float32, scale::Float32, invert::Bool, fnuz::Bool)
    x = invert ? val * scale : val / scale
    qmax = fp8_max(fnuz)
    x = cfmax(-qmax, cfmin(x, qmax))
    return f32_to_fp8_e4m3(x, fnuz)
end

# ---- kernels ----
# lane partials of the row's sum of squares, vec4 chunks strided by L
@inline function partial_kernel(i, inp, part, H::Int32)
    row, lane = divrem((i - 1) % Int32, L)
    base = row * H
    s = 0.0f0
    off = lane * Int32(kVec)
    while off < H
        @inbounds for j in Int32(1):Int32(kVec)
            v = inp[base + off + j]
            s += v * v
        end
        off += L * Int32(kVec)
    end
    @inbounds part[i] = s
    return nothing
end

@inline function fold_kernel(row, part, norm, H::Int32, eps::Float32)
    b = (row - 1) * L
    s = 0.0f0
    for t in Int32(1):L
        s += @inbounds part[b + t]
    end
    ms = s / Float32(H)
    @inbounds norm[row] = @fastmath 1.0f0 / sqrt(ms + eps)   # rsqrtf
    return nothing
end

@inline function quant_kernel(i, inp, gamma, out, norm, scale_inv::Float32, Hv::Int32)
    v = (i - 1) % Int32
    row = v ÷ Hv
    nf = @inbounds norm[row + Int32(1)]
    e0 = v * Int32(kVec)
    g0 = (v - row * Hv) * Int32(kVec)
    w = UInt32(0)
    @inbounds for j in Int32(0):Int32(kVec - 1)
        val = inp[e0 + j + Int32(1)] * nf * gamma[g0 + j + Int32(1)]
        w |= UInt32(scaled_fp8(val, scale_inv, true, false)) << (8 * j)
    end
    @inbounds out[i] = w
    return nothing
end

function rmsnorm_quant_forward(inp, gamma, out32, part, norm, scale_inv, H, N, eps)
    JACC.parallel_for(range = N * L, f = partial_kernel, args = (inp, part, H),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = N, f = fold_kernel, args = (part, norm, H, eps),
                      sync = false, shmem_size = 0)
    Hv = H ÷ Int32(kVec)
    JACC.parallel_for(range = N * Hv, f = quant_kernel,
                      args = (inp, gamma, out32, norm, scale_inv, Hv),
                      sync = false, shmem_size = 0)
end

# ---- host (reference.h) ----
function rmsnorm_quant_cpu!(out, inp, gamma, scale, invert, fnuz, N, H, eps = 1.0f-5)
    for t in 0:N-1
        m = 0.0f0
        for i in 1:H
            x = inp[t * H + i]
            m += x * x
        end
        m = m / Float32(H)
        s = 1.0f0 / sqrt(m + eps)
        for i in 1:H
            o = inp[t * H + i] * s * gamma[i]
            out[t * H + i] = scaled_fp8(o, scale, invert, fnuz)
        end
    end
end

function check_fp8_vs_cpu(got, ref, n, fnuz, max_diff)
    nfaults = 0
    for j in 1:n
        d = abs(Int(got[j]) - Int(ref[j]))
        if d > max_diff
            @printf("Mismatch at %d: CPU %02x GPU %02x (dequant CPU %.6f GPU %.6f)\n",
                    j - 1, ref[j], got[j], fp8_e4m3_to_f32(ref[j], fnuz),
                    fp8_e4m3_to_f32(got[j], fnuz))
            nfaults += 1
            nfaults >= 10 && return false
        end
    end
    return nfaults == 0
end

function make_random_float!(g, n)
    arr = Vector{Float32}(undef, n)
    for i in 1:n
        arr[i] = Float32(crand(g)) / Float32(2147483647) * 2.0f0 - 1.0f0
    end
    return arr
end

function kernel_single(H, block_size)
    vec_ok = H % kVec == 0
    vpt = vec_ok ? H ÷ (block_size * kVec) : 0
    return vec_ok && 1 <= vpt <= kMaxVpt && H == block_size * kVec * vpt
end

traffic_bytes(size, H, single) =
    (single ? 1.0 : 2.0) * size * 4.0 + H * 4.0 + Float64(size)

function main(args)
    if length(args) != 3
        @printf("Usage: %s <rows> <cols> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    N = parse(Int, args[1])
    H = parse(Int, args[2])
    repeat = parse(Int, args[3])
    if N <= 0 || H <= 0 || repeat <= 0
        println(stderr, "rows, cols and repeat must be positive")
        exit(1)
    end
    if H % kVec != 0
        println(stderr, "cols must be a multiple of $kVec")
        exit(1)
    end

    g = CRand(0)
    size = N * H
    inp = make_random_float!(g, size)
    gamma = make_random_float!(g, H)

    amax = 0.0f0
    for x in inp
        amax = cfmax(amax, abs(x))
    end
    qmax = fp8_max(false)
    scale = amax > 0.0f0 ? 2.0f0 * amax / qmax : 1.0f0
    scale_inv = 1.0f0 / scale

    out_ref = Vector{UInt8}(undef, size)
    rmsnorm_quant_cpu!(out_ref, inp, gamma, scale_inv, true, false, N, H)

    d_inp = JACC.array(inp)
    d_gamma = JACC.array(gamma)
    d_out = JACC.array(UInt32, size ÷ kVec)
    part = JACC.array(Float32, N * Int(L))
    norm = JACC.array(Float32, N)
    Ni, Hi = Int32(N), Int32(H)

    @printf("FP8 E4M3 format: OCP  scale=%.6g (inverted)\n", scale)

    block_sizes = (32, 64, 128, 256, 512, 1024)
    h_out32 = Vector{UInt32}(undef, size ÷ kVec)

    for block_size in block_sizes
        @printf("Checking block size %d.\n", block_size)
        fill!(d_out, typemax(UInt32))
        rmsnorm_quant_forward(d_inp, d_gamma, d_out, part, norm, scale_inv, Hi, Ni, 1.0f-5)
        copyto!(h_out32, d_out)
        check_fp8_vs_cpu(reinterpret(UInt8, h_out32), out_ref, size, false, 1) || exit(1)
    end

    @printf("All results match. Starting benchmarks.\n\n")

    reps = Ref(0)
    work = () -> for r in 1:reps[]
        rmsnorm_quant_forward(d_inp, d_gamma, d_out, part, norm, scale_inv, Hi, Ni, 1.0f-5)
    end
    elapsed_ns(work)   # compile the timed closure
    reps[] = repeat
    for block_size in block_sizes
        single = kernel_single(H, block_size)
        t = elapsed_ns(work)
        elapsed_time = Float32(t * 1e-6) / repeat
        bw = traffic_bytes(size, H, single) / elapsed_time / 1e6
        @printf("block_size %4d | %s | time %.4f ms | bandwidth %.2f GB/s\n",
                block_size, single ? "single-read" : "two-pass", elapsed_time, bw)
    end
end

main(ARGS)
