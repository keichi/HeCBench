# p2p: peer-to-peer copy bandwidth between two GPUs and kernels that read the
# peer GPU's buffer (UVA). Ported from p2p-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
#
# Not expressible in JACC: peer access (cudaDeviceCanAccessPeer,
# cudaDeviceEnablePeerAccess) and a kernel on one GPU reading another GPU's
# memory, which is what the benchmark measures. JACC.Async.ndev() gives the
# device count, so with fewer than two GPUs the port waives the test exactly
# as the original does; with two or more it exits 1 with a message.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function main(args)
    @printf("[%s] - Starting...\n", PROGRAM_FILE)
    repeat = parse(Int, args[1])

    println("Checking for multiple GPUs...")
    gpu_n = JACC.Async.ndev()
    @printf("There are %d GPUs\n", gpu_n)

    if gpu_n < 2
        @printf("Two or more GPUs with Peer-to-Peer access capability are required for %s.\n", PROGRAM_FILE)
        println("Waiving test.")
        exit(0)
    end

    println(stderr, "peer access between GPUs (cudaDeviceCanAccessPeer, cudaDeviceEnablePeerAccess, ",
            "kernels reading a peer GPU's memory) is not expressible in JACC")
    exit(1)
end

main(ARGS)
