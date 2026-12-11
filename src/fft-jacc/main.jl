# fft: batched 512-point FFT and inverse FFT (double precision).
# Ported from fft-cuda. Usage: julia --project=../jacc-common main.jl <problem size> <number of passes>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const T = Float64
const T2 = Complex{T}
const EPISON = 1e-6
const M_SQRT1_2 = 0.70710678118654752440  # math.h defines it as a double
const reversed = (0, 4, 2, 6, 1, 5, 3, 7)

# Complex products as nvcc compiles them (contracted to FMA) on the device;
# the host reference (gcc, no FMA) uses the plain form.
@inline cmul_fma(a::T2, b::T2) = T2(muladd(real(a), real(b), -imag(a) * imag(b)),
                                     muladd(real(a), imag(b), imag(a) * real(b)))
@inline cmul_plain(a::T2, b::T2) = T2(real(a) * real(b) - imag(a) * imag(b),
                                       real(a) * imag(b) + imag(a) * real(b))
@inline cm_fl_mul(a::T2, b::T) = T2(b * real(a), b * imag(a))
@inline exp_i(phi::T) = (sc = sincos(phi); T2(sc[2], sc[1]))

@inline fft2(a0, a1) = (a0 + a1, a0 - a1)

# s = -1: FFT (exp_1_8 = (1, -1) ...); s = 1: iFFT (iexp_1_8 = (1, 1) ...)
@inline function fft4(mul, s, a0, a1, a2, a3)
    a0, a2 = fft2(a0, a2)
    a1, a3 = fft2(a1, a3)
    a3 = mul(a3, T2(0, s))
    a0, a1 = fft2(a0, a1)
    a2, a3 = fft2(a2, a3)
    return a0, a1, a2, a3
end

@inline function fft8(mul, s, a)
    a0, a4 = fft2(a[1], a[5])
    a1, a5 = fft2(a[2], a[6])
    a2, a6 = fft2(a[3], a[7])
    a3, a7 = fft2(a[4], a[8])
    a5 = cm_fl_mul(mul(a5, T2(1, s)), M_SQRT1_2)
    a6 = mul(a6, T2(0, s))
    a7 = cm_fl_mul(mul(a7, T2(-1, s)), M_SQRT1_2)
    a0, a1, a2, a3 = fft4(mul, s, a0, a1, a2, a3)
    a4, a5, a6, a7 = fft4(mul, s, a4, a5, a6, a7)
    return (a0, a1, a2, a3, a4, a5, a6, a7)
end

# data[j] *= exp_i(((T)(2s) * (T)M_PI * reversed[j] / (T)n) * k), j = 1 .. 7
@inline twiddle8(mul, s, a, k, n) =
    ntuple(j -> j == 1 ? a[1] : mul(a[j], exp_i(((2s * T(pi)) * reversed[j] / T(n)) * k)), Val(8))

@inline scale512(a) = ntuple(i -> T2(real(a[i]) / T(512), imag(a[i]) / T(512)), Val(8))
@inline permute(a) = ntuple(i -> a[reversed[i] + 1], Val(8))

# The CUDA kernels run one 64-thread block per 512-point transform, each
# thread holding 8 points, with two transposes through shared memory. Without
# block cooperation each transform is three launches (one per radix-8 pass),
# with the transposes going through a global buffer (same index patterns as
# the shared memory, without the padding):
#   pass 1 reads work[tid + 64 i], writes dst[tid + 64 i]
#   pass 2 reads src[lo * 64 + hi + 8 i], writes dst[tid + 64 i]
#   pass 3 reads src[hi * 64 + lo + 8 i], writes work order (dst[tid + 64 i])
# so each pass goes from one buffer to the other.
@inline function fft_pass(t, src, dst, ::Val{P}, ::Val{S}) where {P, S}
    e = (t - 1) % Int32
    base = (e >> 6) * Int32(512) + Int32(1)
    tid = e & Int32(63)
    hi = tid >> 3
    lo = tid & Int32(7)
    if P == 1
        a0 = ntuple(i -> (@inbounds src[base + tid + Int32(64 * (i - 1))]), Val(8))
    elseif P == 2
        a0 = ntuple(i -> (@inbounds src[base + lo * Int32(64) + hi + Int32(8 * (i - 1))]), Val(8))
    else
        a0 = ntuple(i -> (@inbounds src[base + hi * Int32(64) + lo + Int32(8 * (i - 1))]), Val(8))
    end
    a1 = fft8(cmul_fma, S, a0)
    if P == 1
        a2 = twiddle8(cmul_fma, S, a1, tid, 512)
    elseif P == 2
        a2 = twiddle8(cmul_fma, S, a1, hi, 64)
    elseif S == 1
        a2 = scale512(a1)
    else
        a2 = a1
    end
    a = permute(a2)
    Base.Cartesian.@nexprs 8 i -> (@inbounds dst[base + tid + Int32(64 * (i - 1))] = a[i])
    return nothing
end

# fft1D_512 (s = -1) or ifft1D_512 (s = 1) of a into b; the result is in b.
function transform!(a, b, n_ffts, s)
    n = n_ffts * 64
    for (P, src, dst) in ((1, a, b), (2, b, a), (3, a, b))
        JACC.parallel_for(range = n, f = fft_pass, args = (src, dst, Val(P), Val(s)),
                          sync = false, threads = 64, shmem_size = 0)
    end
end

# reference.h: fft1D_512_reference, the kernel emulated thread by thread
function fft1D_512_reference(work, n_ffts, SIZE = 64)
    mul = cmul_plain
    smem = zeros(T, 9 * 64)
    buffer = Vector{NTuple{8, T2}}(undef, SIZE)
    setx(d, i, v) = Base.setindex(d, T2(v, imag(d[i])), i)
    sety(d, i, v) = Base.setindex(d, T2(real(d[i]), v), i)
    for n in 0:(n_ffts - 1)
        for tid in 0:(SIZE - 1)
            gid = n * 512 + tid
            data = ntuple(i -> work[gid + (i - 1) * 64 + 1], 8)
            data = fft8(mul, -1, data)
            buffer[tid + 1] = twiddle8(mul, -1, data, tid, 512)
        end
        for (stride, rd) in ((66, (hi, lo, i) -> lo * 66 + hi + i * 8), (72, (hi, lo, i) -> hi * 72 + lo + i * 8))
            for (get, set) in ((real, setx), (imag, sety))
                for tid in 0:(SIZE - 1)
                    hi, lo = tid >> 3, tid & 7
                    for i in 0:7
                        smem[hi * 8 + lo + i * stride + 1] = get(buffer[tid + 1][reversed[i + 1] + 1])
                    end
                end
                for tid in 0:(SIZE - 1)
                    hi, lo = tid >> 3, tid & 7
                    data = buffer[tid + 1]
                    for i in 0:7
                        data = set(data, i + 1, smem[rd(hi, lo, i) + 1])
                    end
                    buffer[tid + 1] = data
                end
            end
            for tid in 0:(SIZE - 1)
                data = fft8(mul, -1, buffer[tid + 1])
                stride == 66 && (data = twiddle8(mul, -1, data, tid >> 3, 64))
                buffer[tid + 1] = data
            end
        end
        for tid in 0:(SIZE - 1)
            gid = n * 512 + tid
            data = buffer[tid + 1]
            for i in 0:7
                work[gid + i * 64 + 1] = data[reversed[i + 1] + 1]
            end
        end
    end
end

sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall(:powf, Float32, (Float32, Float32), x, y)
# sinf(i / powf(10000, i % 768 / 384)) and the cosf counterpart
init_x(i) = T(sinf(Float32(i) / powf(10000.0f0, Float32(i % 768 ÷ 384))))
init_y(i) = T(cosf(Float32(i) / powf(10000.0f0, Float32(i % 768 ÷ 384))))

function main(args)
    if length(args) != 2
        @printf("Usage: %s <problem size> <number of passes>\n", PROGRAM_FILE)
        @printf("Problem size [0-3]: 0=1M, 1=8M, 2=96M, 3=256M\n")
        exit(1)
    end
    select = parse(Int, args[1])
    passes = parse(Int, args[2])

    probSizes = (1, 8, 96, 256)
    bytes = probSizes[select + 1] * 1024 * 1024
    half_n_ffts = Int32(bytes ÷ (512 * sizeof(T2) * 2))
    n_ffts = half_n_ffts * 2
    half_n_cmplx = half_n_ffts * 512
    used_bytes = half_n_cmplx * 2 * sizeof(T2)
    n_cmplx = half_n_cmplx * 2

    @printf("used_bytes=%lu, n_cmplx=%d\n", used_bytes, n_cmplx)

    source = Vector{T2}(undef, n_cmplx)
    for i in 0:(half_n_cmplx - 1)
        source[i + 1] = T2(init_x(i), init_y(i))
        source[i + half_n_cmplx + 1] = source[i + 1]
    end
    reference = copy(source)

    d_a = JACC.array(source)
    d_b = JACC.zeros(T2, n_cmplx)

    transform!(d_a, d_b, n_ffts, -1)
    d_a, d_b = d_b, d_a

    # verify FFT
    fft1D_512_reference(reference, n_ffts)
    source = Array(d_a)
    error = false
    for i in 1:n_cmplx
        if abs(real(source[i]) - real(reference[i])) > EPISON || abs(imag(source[i]) - imag(reference[i])) > EPISON
            error = true
            break
        end
    end
    println("FFT ", error ? "FAIL" : "PASS")

    # execute iFFT
    transform!(d_a, d_b, n_ffts, 1)
    d_a, d_b = d_b, d_a

    # verify iFFT
    source = Array(d_a)
    error = false
    for i in 0:(n_cmplx - 1)
        j = i % half_n_cmplx
        if abs(real(source[i + 1]) - init_x(j)) > EPISON || abs(imag(source[i + 1]) - init_y(j)) > EPISON
            error = true
            break
        end
    end
    println("iFFT ", error ? "FAIL" : "PASS")

    # the passes above compiled every kernel
    time = elapsed_ns() do
        for _ in 1:passes
            transform!(d_a, d_b, n_ffts, -1)
            transform!(d_b, d_a, n_ffts, 1)
        end
    end
    @printf("Average kernel execution time %g (s)\n", (time * 1.0f-9) / passes)
end

main(ARGS)
