# streamCreateCopyDestroy: time of creating streams, copying host buffers to
# the device and synchronizing/destroying the streams, against a baseline on
# the default stream. Ported from streamCreateCopyDestroy-cuda.
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BufSize = 0x1000
const Iterations = 0x100
const TotalStreams = 4
const TotalBufs = 4
const totalStreams = (1, 2, 4, 8)
const totalBuffers = (1, 100, 1000, 5000)

# std::cout << float prints like %g
fmt(x::Float32) = @sprintf("%g", x)

function setup(testNumber)
    numStreams = totalStreams[testNumber % TotalStreams + 1]
    iter = Iterations ÷ (numStreams * (1 << (testNumber ÷ TotalBufs + 1)))
    numBuffers = totalBuffers[testNumber ÷ TotalBufs + 1]
    dSrc = [JACC.array(Float32, BufSize) for _ in 1:numBuffers]
    hSrc = [1.618f0 + Float32(i) for i in 0:BufSize-1]
    return numStreams, iter, numBuffers, dSrc, hSrc
end

function run_stream(testNumber)
    numStreams, iter, numBuffers, dSrc, hSrc = setup(testNumber)
    streams = Vector{Any}(undef, numStreams)

    start = time_ns()
    for i in 1:iter
        for s in 1:numStreams
            streams[s] = JACC.create_stream()
        end
        # copyto! ignores JACC streams: the original's cudaMemcpyAsync from
        # pageable memory is staged and serialised, copyto! is the synchronous
        # equivalent on the default stream.
        for s in 1:numStreams, b in 1:numBuffers
            copyto!(dSrc[b], hSrc)
        end
        for s in 1:numStreams
            JACC.synchronize(stream = streams[s])
            finalize(streams[s])  # cuStreamDestroy
        end
    end
    t = Float32((time_ns() - start) * 1e-6 / (iter * numStreams))

    println("[Stream] Create+Copy+Synchronize+Destroy time for ", numStreams, " streams and ",
            lpad(numBuffers, 4), " buffers  and ", lpad(iter, 4), " iterations ", fmt(t), " (ms) ")
    foreach(finalize, dSrc)
end

# no streams will be created
function run_baseline(testNumber)
    numStreams, iter, numBuffers, dSrc, hSrc = setup(testNumber)

    start = time_ns()
    for i in 1:iter
        for s in 1:numStreams, b in 1:numBuffers
            copyto!(dSrc[b], hSrc)
        end
        JACC.synchronize()
    end
    t = Float32((time_ns() - start) * 1e-6 / (iter * numStreams))

    println("[Baseline] Copy+Synchronize time for the default stream and ",
            lpad(numBuffers, 4), " buffers  and ", lpad(iter, 4), " iterations ", fmt(t), " (ms) ")
    foreach(finalize, dSrc)
end

function main(args)
    run_baseline(0)  # warmup
    for testCase in 0:TotalStreams*TotalBufs-1
        run_baseline(testCase)
    end

    run_stream(0)  # warmup
    for testCase in 0:TotalStreams*TotalBufs-1
        run_stream(testCase)
    end
end

main(ARGS)
