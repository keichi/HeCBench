# entropy: local entropy of each pixel over a 5x5 window of 4-bit values.
# Ported from entropy-cuda. Usage: julia --project=../jacc-common main.jl <width> <height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Both CUDA kernels keep a 16-bin histogram per thread: `char count[16]` in
# the baseline, a per-thread column of a `__shared__ int [16][256]` array in
# the optimized kernel (the shared memory is only private scratch, there is
# no cooperation between threads). A run-time indexed array would go to
# local memory in Julia, so the histogram lives in registers instead, packed
# into a UInt128 with one byte per bin (counts are at most 25).
@inline function window_histogram(d_val, x::Int32, y::Int32, height::Int32, width::Int32)
    h = UInt128(0)
    total = Int32(0)
    for dy in Int32(-2):Int32(2)
        for dx in Int32(-2):Int32(2)
            xx = x + dx
            yy = y + dy
            if xx >= Int32(0) && yy >= Int32(0) && yy < height && xx < width
                @inbounds v = d_val[yy * width + xx + Int32(1)] % UInt32
                h += UInt128(1) << (v << 3)
                total += Int32(1)
            end
        end
    end
    return h, total
end

@inline bin(h::UInt128, k) = (h >> (8 * k)) % UInt8

@inline function entropy_kernel(i, d_entropy, d_val, height::Int32, width::Int32)
    y, x = divrem((i - 1) % Int32, width)
    h, total = window_histogram(d_val, x, y, height, width)
    entropy = 0.0f0
    if total < Int32(1)
        total = Int32(1)
    else
        Base.Cartesian.@nexprs 16 k -> begin
            p = @fastmath Float32(bin(h, k - 1)) / Float32(total)
            entropy -= p * @fastmath log2(p)
        end
    end
    @inbounds d_entropy[i] = entropy
    return nothing
end

@inline function entropy_opt_kernel(i, d_entropy, d_val, d_logTable, height::Int32, width::Int32)
    y, x = divrem((i - 1) % Int32, width)
    h, total = window_histogram(d_val, x, y, height, width)
    entropy = 0.0f0
    Base.Cartesian.@nexprs 16 k -> (entropy -= @inbounds d_logTable[bin(h, k - 1) + 1])
    entropy = entropy / Float32(total) + @fastmath log2(Float32(total))
    @inbounds d_entropy[i] = entropy
    return nothing
end

function reference(val, height, width)
    entropy = Vector{Float32}(undef, height * width)
    Threads.@threads for y in 0:(height - 1)
        count = zeros(Int8, 16)
        for x in 0:(width - 1)
            fill!(count, Int8(0))
            total = 0
            for dx in -2:2, dy in -2:2
                xx = x + dx
                yy = y + dy
                if xx >= 0 && yy >= 0 && yy < height && xx < width
                    count[val[yy * width + xx + 1] + 1] += Int8(1)
                    total += 1
                end
            end
            total < 1 && (total = 1)
            s = 0.0f0
            for k in 1:16
                p = Float32(count[k]) / Float32(total)
                s -= p * log2(p)  # log2(0) = -Inf, so an empty bin gives NaN, as in C
            end
            entropy[y * width + x + 1] = s
        end
    end
    return entropy
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <width> <height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    width, height, repeat = parse.(Int, args)
    n = width * height

    g = CRand(123)
    input = Vector{Int8}(undef, n)
    for k in 1:n  # row-major, as the original's i/j loops
        input[k] = Int8(crand(g) % 16)
    end

    d_input = JACC.array(input)
    d_output = JACC.zeros(Float32, n)
    H, W = Int32(height), Int32(width)

    JACC.parallel_for(range = n, f = entropy_kernel, args = (d_output, d_input, H, W), shmem_size = 0)  # warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = entropy_kernel, args = (d_output, d_input, H, W),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average kernel (baseline) execution time %f (s)\n", (t * 1.0f-9) / repeat)

    logTable = Float32[i <= 1 ? 0.0f0 : i * log2(Float32(i)) for i in 0:25]
    d_logTable = JACC.array(logTable)

    JACC.parallel_for(range = n, f = entropy_opt_kernel, args = (d_output, d_input, d_logTable, H, W), shmem_size = 0)
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = entropy_opt_kernel, args = (d_output, d_input, d_logTable, H, W),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average kernel (optimized) execution time %f (s)\n", (t * 1.0f-9) / repeat)

    output = Array(d_output)
    output_ref = reference(input, height, width)
    # As in the original, a NaN in the reference never counts as a mismatch.
    ok = !any(k -> abs(output[k] - output_ref[k]) > 1.0f-3, 1:n)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
