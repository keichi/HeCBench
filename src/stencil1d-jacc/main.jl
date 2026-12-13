# stencil1d: 1D stencil summing all neighbours within RADIUS.
# Ported from stencil1d-cuda (the shared-memory tile is read from global memory
# directly). Usage: julia --project=../jacc-common main.jl <length> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RADIUS = Int32(7)
const BLOCK_SIZE = 256

@inline function stencil_1d(i, inp, out)
    gindex = (i - 1) % Int32  # 0-based
    result = Int32(0)
    for offset in -RADIUS:RADIUS
        j = gindex + offset
        # the left halo of the first block is zero; the right halo reads the padding
        result += j < 0 ? Int32(0) : @inbounds inp[j + 1]
    end
    @inbounds out[gindex + 1] = result
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <length> <repeat>\n", PROGRAM_FILE)
        @printf("length is a multiple of %d\n", BLOCK_SIZE)
        exit(1)
    end
    len = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    warmup = 100

    a = Int32.(0:(len + RADIUS - 1))
    b = Vector{Int32}(undef, len)

    d_a = JACC.array(a)
    d_b = JACC.zeros(Int32, len)  # CUDA leaves the tail past the last block unwritten
    n = (len ÷ BLOCK_SIZE) * BLOCK_SIZE  # grid of length/BLOCK_SIZE blocks

    launch() = n > 0 && JACC.parallel_for(range = n, f = stencil_1d, args = (d_a, d_b),
                                          sync = false, shmem_size = 0)
    for _ in 1:warmup
        launch()
    end
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (Float32(t) * 1.0f-9) / repeat)

    copyto!(b, 1, d_b, 1, len)

    ok = true
    for i in 0:(2 * RADIUS - 1)
        s = Int32(0)
        for j in i:(i + 2 * RADIUS)
            s += j < RADIUS ? Int32(0) : (a[j + 1] - RADIUS)
        end
        if s != b[i + 1]
            @printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i + 1])
            ok = false
            break
        end
    end
    for i in (2 * RADIUS):(len - 1)
        s = Int32(0)
        for j in (i - RADIUS):(i + RADIUS)
            s += a[j + 1]
        end
        if s != b[i + 1]
            @printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i + 1])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
