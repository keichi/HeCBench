# bincount: histogram of normally distributed floats with global atomics, and with
# per-block shared-memory histograms flushed to global memory atomically.
# Ported from bincount-cuda (-omp is a different, auto-tuned design).
# Usage: main.jl <number of elements> <repeat>
# The shared variant keeps the block cooperation: JACC.shared on a memory-free zero template,
# workgroups of 256, JACC.sync_workgroup. The shared-memory limit is printed as the
# RTX 3060's 49152 bytes (JACC exposes no device attributes).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const threadsPerBlock = 256
const maxSharedMemory = 49152

# Template for JACC.shared that reads no memory: the block just zeroes its bins, as CUDA does
# (a global zero template cost ~2-7x on the shared variant).
struct ZeroVec <: AbstractVector{Int32}
    n::Int32
end
Base.size(z::ZeroVec) = (Int(z.n),)
Base.@propagate_inbounds Base.getindex(::ZeroVec, i::Int) = Int32(0)

Base.@propagate_inbounds function getBin(v::Float32, minvalue::Float32, maxvalue::Float32, nbins::Int32)
    bin = unsafe_trunc(Int32, (v - minvalue) * Float32(nbins) / (maxvalue - minvalue))
    bin == nbins && (bin -= Int32(1))
    return bin
end

@inline function bincount_global(i, output, input, nbins::Int32, minvalue, maxvalue)
    @inbounds v = input[i]
    if v >= minvalue && v <= maxvalue
        bin = getBin(v, minvalue, maxvalue, nbins)
        @inbounds JACC.@atomic :monotonic output[bin + Int32(1)] += Int32(1)
    end
    return nothing
end

@inline function bincount_shared(i, output, input, nbins::Int32, minvalue, maxvalue,
                                 input_size::Int32, ztmpl)
    smem = shared_inline(ztmpl)  # zeroed per block, synchronised
    if i <= input_size
        @inbounds v = input[i]
        if v >= minvalue && v <= maxvalue
            bin = getBin(v, minvalue, maxvalue, nbins)
            @inbounds JACC.@atomic :monotonic smem[bin + Int32(1)] += Int32(1)
        end
    end
    JACC.sync_workgroup()
    b = (i - Int32(1)) % Int32(threadsPerBlock)
    while b < nbins
        @inbounds c = smem[b + Int32(1)]
        @inbounds JACC.@atomic :monotonic output[b + Int32(1)] += c
        b += Int32(threadsPerBlock)
    end
    return nothing
end

function reference!(output, input, nbins::Int32, minvalue, maxvalue, repeat)
    for n in 1:repeat
        for v in input
            if v >= minvalue && v <= maxvalue
                bin = getBin(v, minvalue, maxvalue, nbins)
                output[bin + 1] += Int32(1)
            end
        end
    end
end

function run_case(shared::Bool, d_output, d_input, nbins::Int32, minvalue, maxvalue,
                  input_size::Int32, ztmpl, repeat)
    grid = (Int(input_size) + threadsPerBlock - 1) ÷ threadsPerBlock
    launch = if shared
        out -> JACC.parallel_for(range = grid * threadsPerBlock, f = bincount_shared,
                                 args = (out, d_input, nbins, minvalue, maxvalue, input_size, ztmpl),
                                 sync = false, threads = threadsPerBlock, shmem_size = Int(nbins) * 4)
    else
        out -> JACC.parallel_for(range = Int(input_size), f = bincount_global,
                                 args = (out, d_input, nbins, minvalue, maxvalue),
                                 sync = false, shmem_size = 0)
    end
    scratch = JACC.zeros(Int32, Int(nbins))
    launch(scratch)  # untimed JIT warm-up on a scratch output
    t = elapsed_ns(() -> for _ in 1:repeat
                       launch(d_output)
                   end)
    @printf("Average execution time of bincount kernel: %f (us)\n", (t * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    input_size = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    g = MinStdRand0(123)
    d = NormalFloat()
    input = Vector{Float32}(undef, input_size)
    for i in 1:input_size
        input[i] = d(g, 5.0f0, 2.0f0)
    end
    minvalue = minimum(input)
    maxvalue = maximum(input)
    @printf("Input min, max values: (%f %f)\n", minvalue, maxvalue)

    d_input = JACC.array(input)
    @printf("Maximum shared local memory size per block in bytes: %d\n", maxSharedMemory)

    nbins = Int32(768)
    while nbins <= 768 * 32
        @printf("\nNumber of bins: %d\n", nbins)
        sharedMem = nbins * 4
        output_r = zeros(Int32, nbins)
        reference!(output_r, input, nbins, minvalue, maxvalue, repeat)
        ztmpl = ZeroVec(nbins)
        d_output = JACC.zeros(Int32, Int(nbins))

        println("bincount using global atomics")
        run_case(false, d_output, d_input, nbins, minvalue, maxvalue, input_size, ztmpl, repeat)
        output = Array(d_output)
        println(output == output_r ? "PASS" : "FAIL")

        if sharedMem <= maxSharedMemory
            println()
            println("bincount using global and local atomics")
            fill!(d_output, Int32(0))
            run_case(true, d_output, d_input, nbins, minvalue, maxvalue, input_size, ztmpl, repeat)
            output = Array(d_output)
            println(output == output_r ? "PASS" : "FAIL")
        end
        nbins *= Int32(2)
    end
end

main(ARGS)
