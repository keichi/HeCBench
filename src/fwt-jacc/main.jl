# fwt: dyadic convolution through the Fast Walsh(-Hadamard) Transform.
# Ported from fwt-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ELEMENTARY_LOG2SIZE = 11
const log2Data = 23
const dataN = 1 << log2Data
const log2Kernel = 7
const kernelN = 1 << log2Kernel

# The original's radix-4 butterfly, operation for operation.
@inline function butterfly4(D0, D1, D2, D3)
    T = D0; D0 = D0 + D2; D2 = T - D2
    T = D1; D1 = D1 + D3; D3 = T - D3
    return (D0 + D1, D0 - D1, D2 + D3, D2 - D3)
end

# fwtBatch2Kernel: one radix-4 step of the given stride, in place.
@inline function fwt_radix4(q, d, stride::Int32)
    pos = (q - 1) % Int32
    lo = pos & (stride - Int32(1))
    i0 = ((pos - lo) << 2) + lo + Int32(1)
    i1 = i0 + stride; i2 = i1 + stride; i3 = i2 + stride
    @inbounds r = butterfly4(d[i0], d[i1], d[i2], d[i3])
    @inbounds d[i0], d[i1], d[i2], d[i3] = r
    return nothing
end

# Two consecutive radix-4 steps (strides s and s / 4) on the 16 elements
# they combine, kept in registers: the same butterflies in the same order.
@inline function fwt_radix16(q, d, s::Int32, log2t::Int32)
    t = s >> 2
    blk = ((q - 1) % Int32) >> log2t
    lo = ((q - 1) % Int32) & (t - Int32(1))
    base = blk * Int32(4) * s + lo + Int32(1)
    @inbounds Base.Cartesian.@nexprs 4 a -> Base.Cartesian.@nexprs 4 b ->
        (v_a_b = d[base + Int32(a - 1) * s + Int32(b - 1) * t])
    Base.Cartesian.@nexprs 4 b -> ((w_1_b, w_2_b, w_3_b, w_4_b) = butterfly4(v_1_b, v_2_b, v_3_b, v_4_b))
    Base.Cartesian.@nexprs 4 a -> ((x_a_1, x_a_2, x_a_3, x_a_4) = butterfly4(w_a_1, w_a_2, w_a_3, w_a_4))
    @inbounds Base.Cartesian.@nexprs 4 a -> Base.Cartesian.@nexprs 4 b ->
        (d[base + Int32(a - 1) * s + Int32(b - 1) * t] = x_a_b)
    return nothing
end

# The final radix-2 step of fwtBatch1Kernel when log2N is odd.
@inline function fwt_radix2(q, d)
    i0 = Int32(2) * ((q - 1) % Int32) + Int32(1)
    @inbounds D0 = d[i0]
    @inbounds D1 = d[i0 + Int32(1)]
    @inbounds d[i0] = D0 + D1
    @inbounds d[i0 + Int32(1)] = D0 - D1
    return nothing
end

# fwtBatchGPU(d_Data, 1, log2N). fwtBatch1Kernel transforms each 2^11-element
# chunk in shared memory with a __syncthreads per radix-4 step; JACC has no
# block-shared memory, so its steps run from global memory like
# fwtBatch2Kernel's (the butterfly index math is the same over the whole
# array). Consecutive radix-4 steps are fused in pairs (fwt_radix16), so a
# 2^23 transform takes 7 passes over the data, as the original's 7 kernels.
function fwtBatchGPU(d_Data, log2N)
    N = 1 << log2N
    strides = Int[]
    while log2N > ELEMENTARY_LOG2SIZE
        push!(strides, N ÷ 4)  # fwtBatch2Kernel
        log2N -= 2
        N >>= 2
    end
    stride = N >> 2
    while stride > 0  # fwtBatch1Kernel's radix-4 steps
        push!(strides, stride)
        stride >>= 2
    end
    n = length(d_Data)
    k = 1
    while k <= length(strides)
        s = strides[k]
        if k < length(strides)
            JACC.parallel_for(range = n ÷ 16, f = fwt_radix16,
                              args = (d_Data, Int32(s), Int32(trailing_zeros(s ÷ 4))),
                              sync = false, threads = 256, shmem_size = 0)
            k += 2
        else
            JACC.parallel_for(range = n ÷ 4, f = fwt_radix4, args = (d_Data, Int32(s)),
                              sync = false, threads = 256, shmem_size = 0)
            k += 1
        end
    end
    if log2N & 1 != 0
        JACC.parallel_for(range = n ÷ 2, f = fwt_radix2, args = (d_Data,),
                          sync = false, threads = 256, shmem_size = 0)
    end
end

@inline function modulateKernel(pos, d_A, d_B, rcpN::Float32)
    @inbounds d_A[pos] *= d_B[pos] * rcpN
    return nothing
end

function modulateGPU(d_A, d_B, N)
    rcpN = 1.0f0 / Float32(N)
    JACC.parallel_for(range = N, f = modulateKernel, args = (d_A, d_B, rcpN),
                      sync = false, threads = 256, shmem_size = 0)
end

function dyadicConvolutionCPU(h_Result, h_Data, h_Kernel, log2dataN, log2kernelN)
    dataN = 1 << log2dataN
    kernelN = 1 << log2kernelN
    Threads.@threads for i in 0:(dataN - 1)
        sum = 0.0
        for j in 0:(kernelN - 1)
            sum += h_Data[(i ⊻ j) + 1] * h_Kernel[j + 1]
        end
        h_Result[i + 1] = Float32(sum)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    @printf("Data length: %i; kernel length: %i\n", dataN, kernelN)
    println("Initializing data...")
    g = CRand(123)
    h_Kernel = [Float32(crand(g)) / Float32(typemax(Int32)) for _ in 1:kernelN]
    h_Data = [Float32(crand(g)) / Float32(typemax(Int32)) for _ in 1:dataN]
    h_ResultCPU = Vector{Float32}(undef, dataN)

    println("Running GPU dyadic convolution using Fast Walsh Transform...")
    d_Kernel = JACC.zeros(Float32, dataN)
    d_Data = JACC.zeros(Float32, dataN)
    h_KernelPadded = zeros(Float32, dataN)
    h_KernelPadded[1:kernelN] .= h_Kernel

    run = () -> begin
        fwtBatchGPU(d_Data, log2Data)
        fwtBatchGPU(d_Kernel, log2Data)
        modulateGPU(d_Data, d_Kernel, dataN)
        fwtBatchGPU(d_Data, log2Data)
    end
    run()  # JIT warm-up (the inputs are copied again before each timed run)

    total_time = 0.0f0
    for i in 1:repeat
        copyto!(d_Kernel, h_KernelPadded)  # cudaMemset + the kernel's first kernelN values
        copyto!(d_Data, h_Data)
        total_time += Float32(elapsed_ns(run))
    end
    @printf("Average device execution time %f (s)\n", (total_time * 1.0f-9) / repeat)

    println("Reading back GPU results...")
    h_ResultGPU = Array(d_Data)

    println("Running straightforward CPU dyadic convolution...")
    dyadicConvolutionCPU(h_ResultCPU, h_Data, h_Kernel, log2Data, log2Kernel)

    println("Comparing the results...")
    sum_delta2 = 0.0
    sum_ref2 = 0.0
    for i in 1:dataN
        delta = Float64(h_ResultCPU[i] - h_ResultGPU[i])  # float difference, as in C
        ref = Float64(h_ResultCPU[i])
        sum_delta2 += delta * delta
        sum_ref2 += ref * ref
    end
    L2norm = sqrt(sum_delta2 / sum_ref2)
    println("Shutting down...")
    @printf("L2 norm: %E\n", L2norm)
    println(L2norm < 1e-6 ? "PASS" : "FAIL")
end

main(ARGS)
