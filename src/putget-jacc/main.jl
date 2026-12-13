# putget: one-sided put and get through a peer GPU pointer (strided copy,
# system fence and a cross-block barrier per iteration). Ported from
# putget-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
#
# Not expressible in JACC: peer access (cudaDeviceCanAccessPeer,
# cudaDeviceEnablePeerAccess) and a kernel on one GPU storing to / loading
# from another GPU's memory, which is what the benchmark measures. With fewer
# than two GPUs the port waives the test exactly as the original does; with
# two or more it exits 1 with a message.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function main(args)
    if length(args) != 1
        println(stderr, "Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    if repeat <= 0
        println(stderr, "repeat must be positive")
        exit(1)
    end

    if JACC.Async.ndev() < 2
        println("Two GPUs with peer access are required. Waiving test.")
        exit(0)
    end

    println(stderr, "peer access between GPUs (cudaDeviceCanAccessPeer, cudaDeviceEnablePeerAccess, ",
            "kernels storing to or loading from a peer GPU's memory) is not expressible in JACC")
    exit(1)
end

main(ARGS)
