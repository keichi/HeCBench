# zerocopy: vector add whose kernel reads and writes mapped (zero-copy) pinned
# host memory, allocated with cudaHostAlloc or malloc + cudaHostRegister.
# Ported from zerocopy-cuda. Usage: julia main.jl <repeat>
#
# Not expressible in JACC: JACC creates device arrays only (JACC.array copies a
# host array to device memory; its CUDA backend has no host-mapped or pinned
# storage option, only Metal has `storage = :shared`), and a kernel cannot be
# given a plain host Array. So this port keeps the original's structure, inputs,
# kernel and check, but the vectors live in device memory: JACC.array copies
# a and b in where the original gets device pointers to the mapped host
# buffers, and c is copied back for the check. Both allocation modes therefore
# run the same code, and the kernel time measures device memory, not PCIe.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function vectorAddGPU(i, a, b, c)
    @inbounds c[i] = a[i] + b[i]
    return nothing
end

function eval_(warmup, bPinGenericMemory, repeat, g)
    if bPinGenericMemory
        println("> Using Generic System Paged Memory (malloc)")
    else
        println("> Using Host Allocated (cudaHostAlloc)")
    end
    warmup && println("Warmup...")
    alloc = bPinGenericMemory ? "malloc + JACC.array in place of cudaHostRegister" :
                                "JACC.array in place of cudaHostAlloc"
    nelem = 1024 * 1024
    while nelem <= 1024 * 1024 * 64
        warmup || @printf("\nvector length = %d\n", nelem)
        local a, b, d_a, d_b, d_c
        t = elapsed_ns() do
            a = Vector{Float32}(undef, nelem)
            b = Vector{Float32}(undef, nelem)
            d_c = JACC.array(Float32, nelem)
        end
        warmup || @printf("Memory allocation (%s): %f ms\n", alloc, t * 1e-6)

        for n in 1:nelem
            a[n] = crand(g) / Float32(2147483647)
            b[n] = crand(g) / Float32(2147483647)
        end

        t = elapsed_ns() do
            d_a = JACC.array(a)
            d_b = JACC.array(b)
        end
        warmup || @printf("JACC.array (copy to device, in place of cudaHostGetDevicePointer): %f ms\n", t * 1e-6)

        t = elapsed_ns() do
            for _ in 1:repeat
                JACC.parallel_for(range = nelem, f = vectorAddGPU, args = (d_a, d_b, d_c),
                                  sync = false, threads = 256, shmem_size = 0)
            end
        end
        warmup || @printf("Average kernel execution time: %f ms\n", t * 1e-6 / repeat)

        if warmup
            c = Array(d_c)
            errorNorm = 0.0f0
            refNorm = 0.0f0
            for n in 1:nelem
                ref = a[n] + b[n]
                diff = c[n] - ref
                errorNorm += diff * diff
                refNorm += ref * ref
            end
            errorNorm = Float32(sqrt(Float64(errorNorm)))
            refNorm = Float32(sqrt(Float64(refNorm)))
            println(errorNorm / refNorm < 1.0f-6 ? "SUCCESS" : "FAILURE")
        end

        t = elapsed_ns() do
            finalize(d_a); finalize(d_b); finalize(d_c)
        end
        warmup || @printf("Memory deallocation (JACC arrays): %f ms\n", t * 1e-6)
        nelem *= 2
    end
    warmup && println("Done.")
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    g = CRand(1)  # rand() without srand()
    for pin in (false, true)
        eval_(true, pin, repeat, g)
        eval_(false, pin, repeat, g)
    end
end

main(ARGS)
