# ring: send data around all GPU devices in a circle with device-to-device copies.
# Ported from ring-cuda. Usage: julia --project=../jacc-common main.jl MIN_LEN MAX_LEN REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function main(args)
    if length(args) != 3
        @printf("Usage: %s <minimum copy length> <maximum copy length> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    min_len = parse(Int, args[1])
    max_len = parse(Int, args[2])
    repeat = parse(Int, args[3])

    # JACC exposes one device and no device name: the ring has one member,
    # which copies onto itself as the CUDA binary does on a single GPU.
    num_devices = 1
    println("Device name: ", JACC.backend)
    if num_devices <= 1
        print("Warning, only one device is detected." *
              "This program is supposed to execute with multiple devices.\n")
    end

    len = min_len
    while len <= max_len
        device_ptr = [JACC.array(Int32, len) for _ in 1:num_devices]

        host_ptr = Int32.(0:(len - 1))
        copyto!(device_ptr[1], host_ptr)
        fill!(host_ptr, 0)

        copyto!(device_ptr[1], device_ptr[1])  # JIT warm-up, data unchanged
        # Like the original's host clock around cudaMemcpy, which returns
        # before a device-to-device copy completes: no synchronize at the end.
        JACC.synchronize()
        start = time_ns()
        for _ in 1:repeat
            for i in 0:(num_devices - 1)
                copyto!(device_ptr[(i + 1) % num_devices + 1], device_ptr[i + 1])
            end
        end
        time = time_ns() - start
        time_us = Float32(time) * 1.0f-3 / repeat
        println("----------------------------------------------------------------")
        @printf("Copy length = %d\n", len)
        @printf("Average total exchange time: %f (us)\n", time_us)
        @printf("Average exchange time per device: %f (us)\n", time_us / num_devices)

        copyto!(host_ptr, device_ptr[1])
        ok = all(i -> host_ptr[i + 1] == i, 0:(len - 1))
        println(ok ? "PASS" : "FAIL")

        foreach(finalize, device_ptr)
        len *= 4
    end
end

main(ARGS)
