# asta: in-place transposition of an array of structures of tiled arrays (PTTWAC).
# Ported from asta-cuda. Usage: julia --project=../jacc-common main.jl [-i threads] [-g blocks] [-w warmup] [-r reps] [-m M] [-n N] [-s S]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const T = Float32

# In the CUDA kernel, each block follows cycles of the super-element
# permutation: thread 0 fetches the next cycle start (atomic on head) and
# claims each super-element (atomicExch on finished), broadcasting both
# through shared memory to the block's threads, which move the b elements of
# the super-element. JACC has no block cooperation, so here every lane
# (element offset 0..b-1 of a super-element) runs PTTWAC on its own: work
# item (w, lane) fetches cycle starts from its lane's own counter
# head[lane] and claims positions with its lane's own flags
# finished[pos * b + lane]. Each lane is then an independent in-place
# permutation (the same one for every lane), so the result is the same; it
# costs b times more atomics and flags than the original.
@inline function PTTWAC_soa_asta(q, A::Int32, B::Int32, b::Int32, input, finished, head)
    w, lane = divrem((q - 1) % Int32, b)
    m = A * B - Int32(1)
    start = (JACC.@atomic :monotonic head[lane + Int32(1)] += Int32(1)) - Int32(1)  # fetch-add
    while start < m
        next_in_cycle = (start * A) - m * (start ÷ B)
        if next_in_cycle == start
            start = (JACC.@atomic :monotonic head[lane + Int32(1)] += Int32(1)) - Int32(1)
            continue
        end
        @inbounds data = input[start * b + lane + Int32(1)]
        done = JACC.@atomic(:monotonic, finished[start * b + lane + Int32(1)] += Int32(0))
        while done == 0
            @inbounds backup = input[next_in_cycle * b + lane + Int32(1)]
            done = (JACC.@atomic :monotonic finished[next_in_cycle * b + lane + Int32(1)] | Int32(1)).first
            if done == 0
                @inbounds input[next_in_cycle * b + lane + Int32(1)] = data
            end
            data = backup
            next_in_cycle = (next_in_cycle * A) - m * (next_in_cycle ÷ B)
        end
        start = (JACC.@atomic :monotonic head[lane + Int32(1)] += Int32(1)) - Int32(1)
    end
    return nothing
end

divceil(n, m) = (n - 1) ÷ m + 1

function compare_output(output, ref, dim)
    for i in 1:dim
        diff = abs(ref[i] - output[i])
        if (diff - 0.0f0) > 0.00001f0 && diff > 0.01 * abs(ref[i])
            @printf("Failed at line: %d ref: %f actual: %f diff: %f\n", i - 1, ref[i], output[i], diff)
            return 1
        end
    end
    return 0
end

# [w][h/t][t] to [h/t][w][t]
function cpu_soa_asta(src, dst, height, width, tile_size)
    if (height ÷ tile_size) * tile_size == height
        for k in 0:(width - 1), i in 0:(height ÷ tile_size - 1), j in 0:(tile_size - 1)
            dst[i * width * tile_size + k * tile_size + j + 1] = src[k * height + i * tile_size + j + 1]
        end
    end
end

function verify(input2, input, height, width, tile_size)
    output = Vector{T}(undef, width * height)
    cpu_soa_asta(input, output, height, width, tile_size)
    return compare_output(input2, output, height * width)
end

function usage()
    print(stderr, "\nUsage:  ./main [options]\n\nGeneral options:\n    -h        help\n",
          "    -i <I>    # of device threads per block (default=64)\n",
          "    -g <G>    # of device blocks (default=16)\n",
          "    -w <W>    # of untimed warmup iterations (default=10)\n",
          "    -r <R>    # of timed repetition iterations (default=100)\n\n",
          "Benchmark-specific options:\n    -m <M>    matrix height (default=197)\n",
          "    -n <N>    matrix width (default=35588)\n    -s <M>    super-element size (default=32)\n")
end

function main(args)
    p = Dict('i' => 64, 'g' => 16, 'w' => 10, 'r' => 100, 'm' => 197, 'n' => 35588, 's' => 32)
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-h"
            usage(); exit(0)
        elseif length(a) >= 2 && a[1] == '-' && haskey(p, a[2])
            v = length(a) > 2 ? a[3:end] : (k += 1; args[k])
            p[a[2]] = something(tryparse(Int, v), 0)
        else
            print(stderr, "\nUnrecognized option!\n"); usage(); exit(0)
        end
        k += 1
    end
    blocks, threads = p['g'], p['i']
    @assert threads <= 256 "The thread block size is at most 256"
    M, N, S = p['m'], p['n'], p['s']

    tiled_n = divceil(N, S)
    in_size = M * tiled_n * S
    finished_size = M * tiled_n

    g = CRand(5432)
    h_in_backup = Vector{T}(undef, in_size)
    for i in 1:in_size
        h_in_backup[i] = T(crand(g) % 100) / 100
    end

    d_in_out = JACC.zeros(T, in_size)
    d_finished = JACC.zeros(Int32, finished_size * S)  # one flag per lane
    d_head = JACC.zeros(Int32, S)                      # one counter per lane
    h_in_out = similar(h_in_backup)

    time = 0
    for rep in 1:(p['w'] + p['r'])
        copyto!(d_in_out, h_in_backup)
        fill!(d_finished, 0)
        fill!(d_head, 0)
        t = elapsed_ns() do
            JACC.parallel_for(range = blocks * S, f = PTTWAC_soa_asta,
                              args = (Int32(M), Int32(tiled_n), Int32(S), d_in_out, d_finished, d_head),
                              sync = false, threads = S, shmem_size = 0)
        end
        rep > p['w'] && (time += t)
        copyto!(h_in_out, d_in_out)
    end
    @printf("Average kernel execution time %f (s)\n", (time * 1e-9) / p['r'])

    status = verify(h_in_out, h_in_backup, tiled_n * S, M, S)
    println(status == 0 ? "PASS" : "FAIL")
end

main(ARGS)
