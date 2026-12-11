import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function verify(got::Vector{UInt8})
    for i in 0:length(got)-1
        expected = i % UInt8
        if got[i+1] != expected
            println(stderr, "Verification failed at offset ", i, ": got ",
                    Int(got[i+1]), " expected ", Int(expected))
            return false
        end
    end
    return true
end

# std::cout of a double prints like %g.
fmtg(x) = @sprintf("%g", x)

function report(kind, bytes, ns, repeat)
    avg_us = (Float64(ns) * 1e-3) / repeat
    seconds = Float64(ns) * 1e-9 / repeat
    gbps = seconds > 0.0 ? Float64(bytes) / seconds / 1e9 : 0.0
    println("Copy ", bytes, " bytes with ", kind, " takes ", fmtg(avg_us),
            " us (", fmtg(gbps), " GB/s)")
end

# Host time for `repeat` ordered copies, after one untimed warmup copy.
function time_copy(dst, src, repeat)
    copyto!(dst, src)
    JACC.synchronize()
    t = time_ns()
    for _ in 1:repeat
        copyto!(dst, src)
    end
    JACC.synchronize()
    return time_ns() - t
end

function main(args)
    if length(args) != 1
        println(stderr, "Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = something(tryparse(Int32, args[1]), Int32(0))
    if repeat <= 0
        println(stderr, "repeat must be positive")
        exit(1)
    end

    # JACC exposes no device name or asyncEngineCount.
    println("Device: ", JACC.backend, ", asyncEngineCount=-")
    println("CUDA has no SDMA copy kind. Timing std::chrono around ",
            "cudaMemcpyDeviceToDevice.")

    kMinShift = 8
    kMaxShift = 30
    println("Sweep is powers of two from ", 1 << kMinShift, " bytes to ",
            1 << kMaxShift, " bytes.")

    ok = true
    for shift in kMinShift:kMaxShift
        bytes = 1 << shift
        h_src = [i % UInt8 for i in 0:bytes-1]
        h_dst = Vector{UInt8}(undef, bytes)
        d_src = JACC.array(UInt8, bytes)
        d_dst = JACC.zeros(UInt8, bytes)
        copyto!(d_src, h_src)

        # copyto! between device arrays is a cudaMemcpyAsync device-to-device.
        ns = time_copy(d_dst, d_src, repeat)
        report("cudaMemcpyDeviceToDevice", bytes, ns, repeat)
        copyto!(h_dst, d_dst)
        ok = verify(h_dst) && ok

        finalize(d_src)
        finalize(d_dst)
    end

    println(ok ? "PASS" : "FAIL")
    exit(ok ? 0 : 1)
end

main(ARGS)
