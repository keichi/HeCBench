# rtm8: 8th-order 3D stencil of reverse time migration (two wavefields + image).
# Ported from rtm8-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const nx = Int32(680)
const ny = Int32(134)
const nz = Int32(450)

@inline indexTo1D(x, y, z) = x + y * nx + z * nx * ny + Int32(1)

# Stencil at one point, shared by the kernel and the CPU reference.
@inline function rtm8_point(x, y, z, vsq, current_s, current_r, next_s, next_r, image, a)
    @inbounds begin
        c = indexTo1D(x, y, z)
        div = a[1] * current_s[c] +
            a[2] * (current_s[indexTo1D(x+1,y,z)] + current_s[indexTo1D(x-1,y,z)] +
                    current_s[indexTo1D(x,y+1,z)] + current_s[indexTo1D(x,y-1,z)] +
                    current_s[indexTo1D(x,y,z+1)] + current_s[indexTo1D(x,y,z-1)]) +
            a[3] * (current_s[indexTo1D(x+2,y,z)] + current_s[indexTo1D(x-2,y,z)] +
                    current_s[indexTo1D(x,y+2,z)] + current_s[indexTo1D(x,y-2,z)] +
                    current_s[indexTo1D(x,y,z+2)] + current_s[indexTo1D(x,y,z-2)]) +
            a[4] * (current_s[indexTo1D(x+3,y,z)] + current_s[indexTo1D(x-3,y,z)] +
                    current_s[indexTo1D(x,y+3,z)] + current_s[indexTo1D(x,y-3,z)] +
                    current_s[indexTo1D(x,y,z+3)] + current_s[indexTo1D(x,y,z-3)]) +
            a[5] * (current_s[indexTo1D(x+4,y,z)] + current_s[indexTo1D(x-4,y,z)] +
                    current_s[indexTo1D(x,y+4,z)] + current_s[indexTo1D(x,y-4,z)] +
                    current_s[indexTo1D(x,y,z+4)] + current_s[indexTo1D(x,y,z-4)])
        ns = 2.0f0 * current_s[c] - next_s[c] + vsq[c] * div
        next_s[c] = ns
        div = a[1] * current_r[c] +
            a[2] * (current_r[indexTo1D(x+1,y,z)] + current_r[indexTo1D(x-1,y,z)] +
                    current_r[indexTo1D(x,y+1,z)] + current_r[indexTo1D(x,y-1,z)] +
                    current_r[indexTo1D(x,y,z+1)] + current_r[indexTo1D(x,y,z-1)]) +
            a[3] * (current_r[indexTo1D(x+2,y,z)] + current_r[indexTo1D(x-2,y,z)] +
                    current_r[indexTo1D(x,y+2,z)] + current_r[indexTo1D(x,y-2,z)] +
                    current_r[indexTo1D(x,y,z+2)] + current_r[indexTo1D(x,y,z-2)]) +
            a[4] * (current_r[indexTo1D(x+3,y,z)] + current_r[indexTo1D(x-3,y,z)] +
                    current_r[indexTo1D(x,y+3,z)] + current_r[indexTo1D(x,y-3,z)] +
                    current_r[indexTo1D(x,y,z+3)] + current_r[indexTo1D(x,y,z-3)]) +
            a[5] * (current_r[indexTo1D(x+4,y,z)] + current_r[indexTo1D(x-4,y,z)] +
                    current_r[indexTo1D(x,y+4,z)] + current_r[indexTo1D(x,y-4,z)] +
                    current_r[indexTo1D(x,y,z+4)] + current_r[indexTo1D(x,y,z-4)])
        nr = 2.0f0 * current_r[c] - next_r[c] + vsq[c] * div
        next_r[c] = nr
        image[c] = ns * nr
    end
    return nothing
end

# One work item per interior point, x fastest.
@inline function rtm8_kernel(i, vsq, current_s, current_r, next_s, next_r, image, a)
    q, x = divrem((i - 1) % Int32, nx - Int32(8))
    z, y = divrem(q, ny - Int32(8))
    rtm8_point(x + Int32(4), y + Int32(4), z + Int32(4),
               vsq, current_s, current_r, next_s, next_r, image, a)
    return nothing
end

function rtm8_cpu(vsq, current_s, current_r, next_s, next_r, image, a)
    # points are independent (writes go to arrays the stencils do not read)
    Threads.@threads for z in Int32(4):nz-Int32(5)
        for y in Int32(4):ny-Int32(5), x in Int32(4):nx-Int32(5)
            rtm8_point(x, y, z, vsq, current_s, current_r, next_s, next_r, image, a)
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    ArraySize = Int(nx) * ny * nz
    memory = ArraySize * sizeof(Float32) * 6.0
    pts = Float64(repeat) * (nx - 8) * (ny - 8) * (nz - 8)
    flops = 67 * pts
    @printf("memory (MB) = %f\n", memory / 1e6)
    @printf("pts (billions) = %f\n", pts / 1e9)
    @printf("Tflops = %f\n", flops / 1e12)

    a = Float32[-1.0 / 560.0, 8.0 / 315, -0.2, 1.6, -1435.0 / 504.0]
    vsq = ones(Float32, ArraySize)
    next_s = zeros(Float32, ArraySize)
    current_s = ones(Float32, ArraySize)
    next_r = zeros(Float32, ArraySize)
    current_r = ones(Float32, ArraySize)
    image_gpu = fill(0.5f0, ArraySize)
    image_cpu = fill(0.5f0, ArraySize)

    vsq_d = JACC.array(vsq)
    next_s_d = JACC.array(next_s)
    current_s_d = JACC.array(current_s)
    next_r_d = JACC.array(next_r)
    current_r_d = JACC.array(current_r)
    image_d = JACC.array(image_gpu)
    a_d = JACC.array(a)

    n = Int(nx - 8) * (ny - 8) * (nz - 8)
    # The original passes (current_s, next_s, current_r, next_r) into the
    # parameters (current_s, current_r, next_s, next_r); kept as is (also on the CPU).
    launch() = JACC.parallel_for(range = n, f = rtm8_kernel,
        args = (vsq_d, current_s_d, next_s_d, current_r_d, next_r_d, image_d, a_d),
        sync = false, shmem_size = 0)

    # JIT warm-up on scratch copies (the update depends on the number of launches)
    let cr = copy(current_r_d), nr = copy(next_r_d), im = copy(image_d)
        JACC.parallel_for(range = n, f = rtm8_kernel,
            args = (vsq_d, current_s_d, next_s_d, cr, nr, im, a_d), shmem_size = 0)
    end

    dt = elapsed_ns() do
        for t in 1:repeat
            launch()
        end
    end * 1e-9

    copyto!(image_gpu, image_d)

    ht = @elapsed for t in 1:repeat
        rtm8_cpu(vsq, current_s, next_s, current_r, next_r, image_cpu, a)
    end

    ok = true
    for i in 1:ArraySize
        if abs(image_cpu[i] - image_gpu[i]) > 0.1
            @printf("@index %d host: %f device %f\n", i - 1, image_cpu[i], image_gpu[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    @printf("dt = %f (sec)\n", dt)
    @printf("pt_rate (millions/sec) = %f\n", pts / dt / 1e6)
    @printf("flop_rate (Gflops) = %f\n", flops / dt / 1e9)
    @printf("speedup over cpu = %f\n", ht / dt)
    @printf("average kernel execution time = %f (s)\n", dt / repeat)
end

main(ARGS)
