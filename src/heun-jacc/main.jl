# heun: StormCast's EDM Heun sampling loop with a residual conv denoiser
#   x0(x, sigma) = Conv3x3(SiLU(Conv3x3(x))) / (1 + sigma^2)
# Ported from heun-cuda. cudnnConvolutionForward (3x3, pad 1, FP32 FMA math)
# becomes a JACC im2col kernel plus LinearAlgebra.mul! (cuBLAS sgemm on CUDA,
# default FP32 math, no TF32): Y (HW x C) = Col (HW x 9C) * W (9C x C) in
# column-major views of the NCHW buffers.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kSigmaMin = 0.002f0
const kSigmaMax = 800.0f0
const kRho = 7.0f0

const libm = "libm.so.6"
powf(x::Float32, y::Float32) = ccall((:powf, libm), Float32, (Float32, Float32), x, y)
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)

function edm_timesteps(steps)
    t = Vector{Float32}(undef, steps + 1)
    smax = powf(kSigmaMax, 1.0f0 / kRho)
    smin = powf(kSigmaMin, 1.0f0 / kRho)
    for i in 0:steps-1
        f = Float32(i) / Float32(steps - 1)
        t[i+1] = powf(smax + f * (smin - smax), kRho)
    end
    t[steps+1] = 0.0f0
    return t
end

function edm_fill_weights!(x, seed::UInt32)
    for i in 0:length(x)-1
        v = UInt32(i) * UInt32(747796405) + seed
        v ⊻= v >> 16
        x[i+1] = (Float32(v & 0xffff) * (1.0f0 / 32768.0f0) - 1.0f0) * 0.02f0
    end
end

# ---------------------------------------------------------------------------
# Device kernels

@inline function silu_scale(i, x, sigma)
    @inbounds v = x[i]
    @inbounds x[i] = (v / (1.0f0 + exp(-v))) / (1.0f0 + sigma * sigma)
end

@inline function heun_predict(i, x, x0, x_prime, t_cur, h)
    @inbounds d_cur = (x[i] - x0[i]) / t_cur
    @inbounds x_prime[i] = x[i] + h * d_cur
end

@inline function heun_correct(i, x, x0_cur, x0_prime, x_next, t_cur, t_next, h, correct)
    @inbounds d_cur = (x[i] - x0_cur[i]) / t_cur
    if !correct
        @inbounds x_next[i] = x[i] + h * d_cur
    else
        @inbounds d_prime = (x[i] + h * d_cur - x0_prime[i]) / t_next
        @inbounds x_next[i] = x[i] + 0.5f0 * h * (d_cur + d_prime)
    end
end

# col[k * HW + p] = x[ic, h + kh - 1, w + kw - 1] (0 outside), k = ic*9 + kh*3 + kw;
# one item per (ic, p) writes its 9 taps.
@inline function im2col(idx, col, x, xoff::Int, H::Int32, W::Int32, HW::Int32)
    t = (idx - 1) % Int32
    ic, p = divrem(t, HW)
    h, w = divrem(p, W)
    xo = xoff + Int(ic) * Int(HW) + 1
    co = Int(ic) * 9 * Int(HW) + Int(p) + 1
    Base.Cartesian.@nexprs 3 a -> Base.Cartesian.@nexprs 3 b -> begin
        ih = h + Int32(a - 2); iw = w + Int32(b - 2)
        v = 0.0f0
        if ih >= Int32(0) && ih < H && iw >= Int32(0) && iw < W
            @inbounds v = x[xo+ih*W+iw]
        end
        @inbounds col[co+((a-1)*3+(b-1))*Int(HW)] = v
    end
end

struct Denoiser{A}
    hidden::A
    x0::A
    w1::A
    w2::A
    col::A
    batch::Int
    channels::Int
    height::Int
    width::Int
end

function conv3x3!(d::Denoiser, y, x, w)
    C = d.channels; HW = d.height * d.width; K = 9 * C
    plane = C * HW
    Wm = reshape(view(w, 1:K*C), K, C)
    Col = reshape(view(d.col, 1:HW*K), HW, K)
    for n in 0:d.batch-1
        JACC.parallel_for(range = HW * C, f = im2col,
                          args = (d.col, x, n * plane, Int32(d.height), Int32(d.width), Int32(HW)),
                          sync = false, shmem_size = 0)
        mul!(reshape(view(y, n*plane+1:(n+1)*plane), HW, C), Col, Wm)
    end
end

function denoise!(d::Denoiser, x, sigma::Float32)
    conv3x3!(d, d.hidden, x, d.w1)
    JACC.parallel_for(range = length(d.hidden), f = silu_scale, args = (d.hidden, sigma),
                      sync = false, shmem_size = 0)
    conv3x3!(d, d.x0, d.hidden, d.w2)
end

# ---------------------------------------------------------------------------
# Host reference (reference.h)

function conv3x3_nchw!(out, inp, weight, batch, channels, height, width)
    spatial = height * width
    tasks = batch * channels * height
    Threads.@threads for task in 0:tasks-1
        plane = channels * height
        n = task ÷ plane
        rem = task - n * plane
        oc = rem ÷ height
        oh = rem - oc * height
        yo = (n * channels + oc) * spatial + oh * width   # 0-based offset
        @inbounds begin
            for ow in 1:width
                out[yo+ow] = 0.0f0
            end
            for ic in 0:channels-1
                xo = (n * channels + ic) * spatial
                ko = (oc * channels + ic) * 9
                interior = height >= 3 && width >= 2 && oh > 0 && oh + 1 < height
                if interior
                    r0 = xo + (oh - 1) * width + 1; r1 = xo + oh * width + 1; r2 = xo + (oh + 1) * width + 1
                    k00 = weight[ko+1]; k01 = weight[ko+2]; k02 = weight[ko+3]
                    k10 = weight[ko+4]; k11 = weight[ko+5]; k12 = weight[ko+6]
                    k20 = weight[ko+7]; k21 = weight[ko+8]; k22 = weight[ko+9]
                    out[yo+1] += inp[r0] * k01 + inp[r0+1] * k02 + inp[r1] * k11 + inp[r1+1] * k12 +
                                 inp[r2] * k21 + inp[r2+1] * k22
                    @simd for ow in 1:width-2
                        out[yo+ow+1] += inp[r0+ow-1] * k00 + inp[r0+ow] * k01 + inp[r0+ow+1] * k02 +
                                        inp[r1+ow-1] * k10 + inp[r1+ow] * k11 + inp[r1+ow+1] * k12 +
                                        inp[r2+ow-1] * k20 + inp[r2+ow] * k21 + inp[r2+ow+1] * k22
                    end
                    ow = width - 1
                    out[yo+ow+1] += inp[r0+ow-1] * k00 + inp[r0+ow] * k01 + inp[r1+ow-1] * k10 +
                                    inp[r1+ow] * k11 + inp[r2+ow-1] * k20 + inp[r2+ow] * k21
                else
                    for ow in 0:width-1
                        acc = out[yo+ow+1]
                        for kh in 0:2
                            ih = oh + kh - 1
                            (ih < 0 || ih >= height) && continue
                            for kw in 0:2
                                iw = ow + kw - 1
                                (iw < 0 || iw >= width) && continue
                                acc += inp[xo+ih*width+iw+1] * weight[ko+kh*3+kw+1]
                            end
                        end
                        out[yo+ow+1] = acc
                    end
                end
            end
        end
    end
end

function silu_ref!(x, sigma)
    denom = 1.0f0 + sigma * sigma
    Threads.@threads for i in eachindex(x)
        v = x[i]
        x[i] = (v / (1.0f0 + expf(-v))) / denom
    end
end

function edm_heun_reference(x, w1, w2, times, steps, batch, channels, height, width)
    current = copy(x)
    next = similar(x); hidden = similar(x); x0 = similar(x); x0_cur = similar(x); prime = similar(x)
    for step in 1:steps
        t_cur = times[step]; t_next = times[step+1]
        h = t_next - t_cur
        correct = t_next != 0.0f0
        conv3x3_nchw!(hidden, current, w1, batch, channels, height, width)
        silu_ref!(hidden, t_cur)
        conv3x3_nchw!(x0, hidden, w2, batch, channels, height, width)
        if correct
            Threads.@threads for i in eachindex(current)
                d_cur = (current[i] - x0[i]) / t_cur
                prime[i] = current[i] + h * d_cur
            end
            x0_cur, x0 = x0, x0_cur
            conv3x3_nchw!(hidden, prime, w1, batch, channels, height, width)
            silu_ref!(hidden, t_next)
            conv3x3_nchw!(x0, hidden, w2, batch, channels, height, width)
            Threads.@threads for i in eachindex(current)
                d_cur = (current[i] - x0_cur[i]) / t_cur
                d_prime = (current[i] + h * d_cur - x0[i]) / t_next
                next[i] = current[i] + 0.5f0 * h * (d_cur + d_prime)
            end
        else
            Threads.@threads for i in eachindex(current)
                d_cur = (current[i] - x0[i]) / t_cur
                next[i] = current[i] + h * d_cur
            end
        end
        current, next = next, current
    end
    return current
end

# ---------------------------------------------------------------------------

function main(args)
    usage = "Usage: $(PROGRAM_FILE) <repeat> <batch> <channels> <height> <width> <steps>"
    if length(args) != 6
        println(stderr, usage)
        return 1
    end
    repeat, batch, channels, height, width, steps =
        (Int(ccall((:atoi, "libc.so.6"), Cint, (Cstring,), a)) for a in args)
    if repeat <= 0 || batch <= 0 || channels <= 0 || height <= 0 || width <= 0 || steps < 2
        println(stderr, usage)
        println(stderr, "All arguments must be positive and steps must be at least 2")
        return 1
    end
    elements = batch * channels * height * width
    @printf("EDM Heun with cuDNN residual denoiser: [%d, %d, %d, %d], %d steps\n",
            batch, channels, height, width, steps)

    host_x = Vector{Float32}(undef, elements)
    for i in 0:elements-1
        host_x[i+1] = kSigmaMax * (Float32(i % 8192) / 4096.0f0 - 1.0f0)
    end
    d_a = JACC.array(Float32, elements); d_b = JACC.array(Float32, elements)
    d_prime = JACC.array(Float32, elements); d_x0_cur = JACC.array(Float32, elements)

    weight_n = channels * channels * 9
    w1 = Vector{Float32}(undef, weight_n); w2 = Vector{Float32}(undef, weight_n)
    edm_fill_weights!(w1, UInt32(1)); edm_fill_weights!(w2, UInt32(2))

    HW = height * width
    den = Denoiser(JACC.array(Float32, elements), JACC.array(Float32, elements),
                   JACC.array(w1), JACC.array(w2), JACC.array(Float32, HW * 9 * channels),
                   batch, channels, height, width)
    @printf("cuDNN forward solution algo im2col+gemm (JACC kernel + mul!), workspace %d MiB\n",
            (HW * 9 * channels * 4) ÷ (1024 * 1024))

    times = edm_timesteps(steps)

    println("Computing host reference...")
    flush(stdout)
    ref0 = time_ns()
    reference = edm_heun_reference(host_x, w1, w2, times, steps, batch, channels, height, width)
    @printf("Host reference time: %.3f s\n", (time_ns() - ref0) * 1e-9)

    copyto!(d_a, host_x)
    denoise!(den, d_a, 1.0f0)   # JIT warm-up
    kDenoiserRepeats = 10
    ns = elapsed_ns() do
        for _ in 1:kDenoiserRepeats
            denoise!(den, d_a, 1.0f0)
        end
    end
    denoiser_ms = ns * 1e-6 / kDenoiserRepeats
    conv_flops = 2.0 * batch * channels * channels * height * width * 9.0
    @printf("cuDNN denoiser time: %.6f ms  estimated Conv3x3 time: %.6f ms  %.2f TFLOP/s\n",
            denoiser_ms, denoiser_ms / 2.0, conv_flops / ((denoiser_ms / 2.0) * 1e9))

    function sample()
        current = d_a; next = d_b
        for i in 1:steps
            t_cur = times[i]; t_next = times[i+1]
            h = t_next - t_cur
            correct = t_next != 0.0f0
            denoise!(den, current, t_cur)
            JACC.parallel_for(range = elements, f = heun_predict,
                              args = (current, den.x0, d_prime, t_cur, h), sync = false, shmem_size = 0)
            if correct
                copyto!(d_x0_cur, den.x0)
                denoise!(den, d_prime, t_next)
                JACC.parallel_for(range = elements, f = heun_correct,
                                  args = (current, d_x0_cur, den.x0, next, t_cur, t_next, h, correct),
                                  sync = false, shmem_size = 0)
            else
                JACC.parallel_for(range = elements, f = heun_correct,
                                  args = (current, den.x0, den.x0, next, t_cur, t_next, h, correct),
                                  sync = false, shmem_size = 0)
            end
            current, next = next, current
        end
    end

    # Warm-up (as the original: 100 samples)
    copyto!(d_a, host_x)
    for _ in 1:100
        sample()
    end
    JACC.synchronize()

    seconds = 0.0
    for _ in 1:repeat
        copyto!(d_a, host_x)
        seconds += elapsed_ns(sample) * 1e-9
    end

    gpu_final = steps % 2 == 0 ? d_a : d_b
    output = Array(gpu_final)
    finite = true; sum = 0.0; sum_sq = 0.0
    for x in output
        finite &= isfinite(x)
        sum += x
        sum_sq += Float64(x) * x
    end
    @printf("Average sampling time: %.6f s (%d denoiser calls: 2x cuDNN 3x3 conv)\n",
            seconds / repeat, 2 * steps - 1)
    n = Float64(elements)
    ref_sq = 0.0
    for r in reference
        ref_sq += Float64(r) * r
    end
    ref_rms = sqrt(ref_sq / n)
    rtol = 1e-3
    atol = rtol * ref_rms
    max_abs = 0.0; err_sq = 0.0; pass = finite
    for i in 1:elements
        ref = Float64(reference[i])
        diff = Float64(output[i]) - ref
        abs_diff = abs(diff)
        tol = atol + rtol * abs(ref)
        max_abs = max(max_abs, abs_diff)
        err_sq += diff * diff
        (!(abs_diff <= tol) || !isfinite(output[i])) && (pass = false)
    end
    rms = sqrt(err_sq / n)
    rel_rms = rms / max(ref_rms, 1e-12)
    rel_rms > 1e-2 && (pass = false)
    @printf("output sum %.12e  l2 %.12e\n", sum, sqrt(sum_sq))
    @printf("max abs error %.3e  rms %.3e  rel rms %.3e\n", max_abs, rms, rel_rms)
    println(pass ? "PASS" : "FAIL")
    return pass ? 0 : 1
end

exit(main(ARGS))
