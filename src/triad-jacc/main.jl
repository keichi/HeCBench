# triad: SHOC Stream Triad, C = A + s*B, streamed through the GPU in blocks
# of 64 KB to 16 MB, with transfers and kernels pipelined on two streams.
# Ported from triad-cuda (-omp has no streams).
# Usage: julia --project=../jacc-common main.jl [-v|--verbose] [-n|--passes N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Not expressible: the original copies from pinned host memory
# (cudaMallocHost) with cudaMemcpyAsync on two streams, so the copies of one
# block overlap the kernel of the other. JACC has neither pinned memory nor
# asynchronous copies (copyto! is synchronous on the default stream), so the
# same sequence of copies and kernels runs one after another from pageable
# memory; the bandwidth printed measures that.

@inline function triad_kernel(i, A, B, C, s::Float32)
    @inbounds C[i] = A[i] + s * B[i]
    return nothing
end

triad!(A, B, C, s, n) = JACC.parallel_for(range = n, f = triad_kernel, args = (A, B, C, s),
                                          sync = false, shmem_size = 0)

srand48(seed) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), seed)
drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

function usage()
    println("Usage: main.jl [options]")
    println("    -h, --help      print this usage")
    println("    -n, --passes    specify number of passes (10)")
    println("    -v, --verbose   enable verbose output")
end

# SHOC OptionParser subset: --long, -s (bool letters may be combined)
function parse_options(args)
    verbose = false
    passes = 10
    i = 1
    fail(msg) = (println(msg); println("Ignoring remaining options"); usage(); exit(1))
    while i <= length(args)
        a = args[i]
        startswith(a, "-") || fail("failure, no leading - in option: $a")
        names = startswith(a, "--") ? [a[3:end]] :
                [Dict('v' => "verbose", 'n' => "passes", 'h' => "help")[c] for c in a[2:end] if c in "vnh"]
        startswith(a, "--") || length(names) == length(a) - 1 || fail("Option: $a not recognized.")
        for name in names
            if name == "verbose"
                verbose = true
            elseif name == "help"
                usage()
                exit(0)
            elseif name == "passes"
                i + 1 <= length(args) || fail("failure, option: $a with no value")
                passes = something(tryparse(Int, args[i += 1]), 0)
            else
                fail("Option not recognized: $a")
            end
        end
        i += 1
    end
    return verbose, passes
end

function run_passes!(n_passes, elemsInBlock, numMaxFloats, h_mem, d_memA0, d_memB0, d_memC0,
                     d_memA1, d_memB1, d_memC1, scalar)
    # crtIdx is set once per size, outside the pass loop, as in the original:
    # passes after the first find it at the end and only copy and run the
    # first two blocks.
    crtIdx = 0
    n = elemsInBlock
    for pass in 1:n_passes
        copyto!(d_memA0, 1, h_mem, 1, n)
        copyto!(d_memB0, 1, h_mem, 1, n)
        triad!(d_memA0, d_memB0, d_memC0, scalar, n)
        if n < numMaxFloats
            copyto!(d_memA1, 1, h_mem, n + 1, n)
            copyto!(d_memB1, 1, h_mem, n + 1, n)
        end
        blockIdx = 1
        while crtIdx < numMaxFloats
            currStream = blockIdx & 1
            # start copying back the answer from the last kernel
            copyto!(h_mem, crtIdx + 1, currStream == 1 ? d_memC0 : d_memC1, 1, n)
            crtIdx += n
            if crtIdx < numMaxFloats
                if currStream == 1
                    triad!(d_memA1, d_memB1, d_memC1, scalar, n)
                else
                    triad!(d_memA0, d_memB0, d_memC0, scalar, n)
                end
            end
            if crtIdx + n < numMaxFloats
                # download data for the next block
                src = crtIdx + n + 1
                if currStream == 1
                    copyto!(d_memA0, 1, h_mem, src, n)
                    copyto!(d_memB0, 1, h_mem, src, n)
                else
                    copyto!(d_memA1, 1, h_mem, src, n)
                    copyto!(d_memB1, 1, h_mem, src, n)
                end
            end
            blockIdx += 1
        end
        JACC.synchronize()
    end
end

function run_benchmark(verbose, n_passes)
    nSizes = 9
    blockSizes = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
    memSize = 16384
    numMaxFloats = 1024 * memSize ÷ 4
    halfNumFloats = numMaxFloats ÷ 2

    srand48(8650341)
    h_mem = Vector{Float32}(undef, numMaxFloats)

    maxFloats = blockSizes[nSizes] * 1024 ÷ 4
    d_memA0 = JACC.array(Float32, maxFloats); d_memB0 = JACC.array(Float32, maxFloats)
    d_memC0 = JACC.array(Float32, maxFloats)
    d_memA1 = JACC.array(Float32, maxFloats); d_memB1 = JACC.array(Float32, maxFloats)
    d_memC1 = JACC.array(Float32, maxFloats)

    scalar = 1.75f0

    # JIT warm-up of the kernel and the copies on scratch data
    copyto!(d_memA0, 1, h_mem, 1, 16); copyto!(h_mem, 1, d_memC0, 1, 16)
    triad!(d_memA0, d_memB0, d_memC0, scalar, 16)
    JACC.synchronize()

    for i in 1:nSizes
        elemsInBlock = blockSizes[i] * 1024 ÷ 4
        for j in 1:halfNumFloats
            h_mem[j] = h_mem[halfNumFloats + j] = Float32(drand48() * 10.0)
        end

        if verbose
            print(">> Executing Triad with vectors of length ", numMaxFloats,
                  " and block size of ", elemsInBlock, " elements.", "\n")
            print("Block: ", blockSizes[i], "KB", "\n")
        end

        run_passes!(0, elemsInBlock, numMaxFloats, h_mem, d_memA0, d_memB0, d_memC0,
                    d_memA1, d_memB1, d_memC1, scalar)  # compile
        t = elapsed_ns(() -> run_passes!(n_passes, elemsInBlock, numMaxFloats, h_mem, d_memA0, d_memB0,
                                         d_memC0, d_memA1, d_memB1, d_memC1, scalar))
        time = t * 1.0e-9

        triad = (Float64(numMaxFloats) * 2.0 * n_passes) / (time * 1e9)
        verbose && print("Average TriadFlops ", fmt_g(triad), " GFLOPS/s\n")
        bdwth = (Float64(numMaxFloats) * 4 * 3.0 * n_passes) / (time * 1000.0 * 1000.0 * 1000.0)
        verbose && print("Average TriadBdwth ", fmt_g(bdwth), " GB/s\n")

        ok = true
        for j in 1:halfNumFloats
            if h_mem[j] != h_mem[j + halfNumFloats]
                print("Error; hostMem[", j - 1, "]=", fmt_g(h_mem[j]),
                      " is different from its twin element hostMem[", j - 1 + halfNumFloats, "]: ",
                      fmt_g(h_mem[j + halfNumFloats]), "stopping check\n")
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")

        fill!(h_mem, 0.0f0)
    end
end

# std::cout of a double: %g
fmt_g(x) = @sprintf("%g", x)

function main(args)
    verbose, passes = parse_options(args)
    run_benchmark(verbose, passes)
end

main(ARGS)
