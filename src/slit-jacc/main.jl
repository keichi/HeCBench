# Port of slit-cuda: 2D double-slit diffraction pattern via a 2D complex FFT.
# cufftPlan2d + cufftExecZ2Z (in place, forward) -> AbstractFFTs.plan_fft! on a
# ComplexF64 JACC array (cuFFT on CUDA; other backends untested). The timed
# region is the FFT execution only, as in the original, so the port measures
# cuFFT through CUDA.jl's wrapper. The row-major N x N input is the same memory
# as a column-major (N, N) array; a 2D FFT over both dimensions is unchanged.
import JACC
JACC.@init_backend
using Printf
using AbstractFFTs: plan_fft!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function fft2(inData::Matrix{ComplexF64}, N, repeat)
    d = JACC.array(ComplexF64, N, N)
    plan = plan_fft!(d)
    copyto!(d, inData); plan * d   # JIT warm-up (untimed)
    exec = () -> plan * d
    elapsed_ns(exec)
    time = 0.0
    for i in 1:repeat
        copyto!(d, inData)
        time += elapsed_ns(exec)
    end
    out = Array(d)
    return time * 1e-6 / repeat, out
end

bitreversed(input::UInt32, nbits::UInt32) = begin
    rev = UInt32(0)
    for _ in 1:nbits
        rev <<= 1
        (input & 1) == 1 && (rev ⊻= UInt32(1))
        input >>= 1
    end
    rev
end

# reference.h's fft: real input only (imaginary input ignored), as in the original
function ref_fft!(reIn, reOut, imOut, N, reBuf, imBuf)
    for i in 1:N
        reBuf[i] = reIn[i]; imBuf[i] = 0.0
        reBuf[N+i] = 0.0; imBuf[N+i] = 0.0
    end
    nst = unsafe_trunc(UInt32, log(N) / log(2))
    for stage in UInt32(1):nst
        nparts = UInt32(2)^stage
        nelems = UInt32(N) ÷ nparts
        src = ((stage + 1) % 2) * N
        dst = (stage % 2) * N
        for part in UInt32(0):nparts-1
            sgn = iseven(part) ? 1.0 : -1.0   # pow(-1, (part + 2) % 2)
            other = iseven(part) ? part + 1 : part - 1
            sel1 = Float64((part + 2) % 2); sel0 = Float64((part + 1) % 2)
            for elem in UInt32(0):nelems-1
                reS = sgn * reBuf[src + part*nelems + elem + 1] + reBuf[src + other*nelems + elem + 1]
                imS = sgn * imBuf[src + part*nelems + elem + 1] + imBuf[src + other*nelems + elem + 1]
                a = 2.0 * pi * elem * 2.0^(stage - 1) / N
                c = cos(a); s = sin(a)
                reM = c * reS + s * imS
                imM = c * imS - s * reS
                reBuf[dst + part*nelems + elem + 1] = sel1 * reM + sel0 * reS
                imBuf[dst + part*nelems + elem + 1] = sel1 * imM + sel0 * imS
            end
        end
    end
    o = (nst % 2) * N
    for i in 0:N-1
        reOut[i+1] = reBuf[o + bitreversed(UInt32(i), nst) + 1]
        imOut[i+1] = imBuf[o + bitreversed(UInt32(i), nst) + 1]
    end
end

function reference(input::Vector{Float64}, N)
    reIn = copy(input); imIn = zeros(N * N)
    reInter = zeros(N * N); imInter = zeros(N * N)
    Threads.@threads for j in 0:N-1   # rows are independent
        reBuf = zeros(2N); imBuf = zeros(2N); r = j*N+1:j*N+N
        ref_fft!(view(reIn, r), view(reInter, r), view(imInter, r), N, reBuf, imBuf)
    end
    tr(a) = vec(permutedims(reshape(a, N, N)))
    reIn = tr(reInter); imIn = tr(imInter)
    Threads.@threads for j in 0:N-1
        reBuf = zeros(2N); imBuf = zeros(2N); r = j*N+1:j*N+N
        ref_fft!(view(reIn, r), view(reInter, r), view(imInter, r), N, reBuf, imBuf)
    end
    reIn = tr(reInter); imIn = tr(imInter)
    return reIn .* reIn .+ imIn .* imIn
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <the transform size in the x and y dimensions> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    N = parse(Int32, args[1]); repeat = parse(Int, args[2])
    @printf("Running FFT for %d x %d = %d = 2 ^ %d data points...\n",
            N, N, N * N, unsafe_trunc(Int32, log(Float64(N * N)) / log(2)))
    slit_height = 4; slit_width = 2; slit_dist = 8
    inputData = zeros(ComplexF64, N, N)
    inputData_ref = zeros(Float64, N * N)
    for j in 0:N-1, i in 0:N-1
        if abs(i - N ÷ 2) <= slit_dist + slit_width && abs(i - N ÷ 2) >= slit_dist &&
           abs(j - N ÷ 2) <= slit_height
            inputData[j*N+i+1] = 1.0
            inputData_ref[j*N+i+1] = 1.0
        end
    end
    avg_time, fftData = fft2(inputData, Int(N), repeat)
    @printf("Average execution time of FFT: %f ms\n", avg_time)
    outputData = vec(abs2.(fftData))
    outputData_ref = reference(inputData_ref, Int(N))
    ok = true
    for i in 1:N*N
        if abs(outputData[i] - outputData_ref[i]) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
