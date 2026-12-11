# pitch: sigmoid in place on pitched (row-padded) vs plain 2D and 3D allocations.
# Ported from pitch-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# JACC has no cudaMallocPitch/cudaMalloc3D: a pitched allocation is a plain one
# with rows padded to the pitch those calls return on the RTX 3060 (512 bytes).
# shortcut: pitch alignment is fixed, query the device if another GPU differs.
const PITCH_ALIGN = 512
pitch_of(width) = cld(width * sizeof(Float32), PITCH_ALIGN) * PITCH_ALIGN ÷ sizeof(Float32)  # in elements

@inline sigmoid(x::Float32) = 1.0f0 / (1.0f0 + exp(-x))

# Each run of BX*BY items covers one CUDA block's x-y tile at one z (x
# fastest), so the access pattern matches the original's grid. The original's
# z-padding items (BZ = 4 planes per block, depth 1 or 3) are not launched:
# their index math made d = 1 runs 1.7x slower. `rowlen` is the pitch (in
# elements) or the width.
@inline function access_kernel(i, a, rowlen::Int32, width::Int32, height::Int32,
                               gx::Int32, gy::Int32, ::Val{BX}, ::Val{BY}) where {BX, BY}
    b, t = divrem((i - 1) % Int32, Int32(BX * BY))
    ty, tx = divrem(t, Int32(BX))
    z, b = divrem(b, gx * gy)
    by, bx = divrem(b, gx)
    x = bx * Int32(BX) + tx
    y = by * Int32(BY) + ty
    if y < height && x < width
        k = (z * height + y) * rowlen + x + Int32(1)
        @inbounds a[k] = sigmoid(a[k])
    end
    return nothing
end

function launch(a, rowlen, width, height, depth, ::Val{BX}, ::Val{BY}) where {BX, BY}
    gx, gy = cld(width, BX), cld(height, BY)
    JACC.parallel_for(range = gx * gy * depth * BX * BY, f = access_kernel,
                      args = (a, Int32(rowlen), Int32(width), Int32(height),
                              Int32(gx), Int32(gy), Val(BX), Val(BY)),
                      threads = 256, sync = false, shmem_size = 0)
end

# cudaMalloc leaves memory uninitialised; the port starts from zeros.
function time_access(repeat, rowlen, width, height, depth, bs...)
    a = JACC.zeros(Float32, rowlen * height * depth)
    launch(a, rowlen, width, height, depth, bs...)
    t = elapsed_ns() do
        for _ in 1:repeat
            launch(a, rowlen, width, height, depth, bs...)
        end
    end
    finalize(a)
    return t
end

function malloc2D(repeat, width, height)
    @printf("Dimension: (%d %d)\n", width, height)
    bs = (Val(16), Val(16))
    time = time_access(repeat, pitch_of(width), width, height, 1, bs...)
    time2 = time_access(repeat, width, width, height, 1, bs...)
    @printf("Average execution time (pitched vs simple): %f %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat, (Float32(time2) * 1.0f-3) / repeat)
end

function malloc3D(repeat, width, height, depth)
    @printf("Dimension: (%d %d %d)\n", width, height, depth)
    bs = (Val(16), Val(8))  # CUDA block 16x8x4
    time = time_access(repeat, pitch_of(width), width, height, depth, bs...)
    time2 = time_access(repeat, width, width, height, depth, bs...)
    @printf("Average execution time (pitched vs simple): %f %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat, (Float32(time2) * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    w = (227, 256, 720, 768, 854, 1280, 1440, 1920, 2048, 3840, 4096)
    h = (227, 256, 480, 576, 480, 720, 1080, 1080, 1080, 2160, 2160)
    d = (1, 3)

    for i in 1:11
        malloc2D(repeat, w[i], h[i])
    end
    for i in 1:11, j in 1:2
        malloc3D(repeat, w[i], h[i], d[j])
    end
end

main(ARGS)
