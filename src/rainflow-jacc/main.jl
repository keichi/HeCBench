# rainflow: rainflow cycle counting (ASTM E1049-85), one history per work item.
# Ported from rainflow-cuda. Usage: julia --project=../jacc-common main.jl <num_history> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Double3 = NTuple{3, Float64}

# Extrema + Execute of one history. `off` is the 0-based offset of the history
# in the flat arrays; all other indices are 0-based as in the original.
# Used by both the kernel and the CPU reference (reference.h is the same code).
@inline function execute(off, history_length, history, extrema, points, results)
    @inbounds begin
        # Extrema
        extrema[off+1] = history[off+1]
        eidx = Int32(0)
        # result[eidx] and history[i + 1] kept in registers (nvcc does so
        # through __restrict__)
        r = history[off+1]
        hn = history_length > 1 ? history[off+2] : r
        for i in Int32(1):history_length-Int32(2)
            h = hn
            hn = history[off+i+2]
            if (h > r && h > hn) || (h < r && h < hn)
                eidx += Int32(1)
                extrema[off+eidx+1] = h
                r = h
            end
        end
        eidx += Int32(1)
        extrema[off+eidx+1] = history[off+history_length]
        extrema_length = eidx + Int32(1)

        ext(p) = extrema[off+points[off+p+1]+1]
        pidx = Int32(-1); eidx = Int32(-1); ridx = Int32(-1)
        for _ in Int32(0):extrema_length-Int32(1)
            pidx += Int32(1); eidx += Int32(1)
            points[off+pidx+1] = eidx
            while pidx >= 2
                xRange = abs(ext(pidx - Int32(1)) - ext(pidx))
                yRange = abs(ext(pidx - Int32(2)) - ext(pidx - Int32(1)))
                xRange >= yRange || break
                yMean = 0.5 * (ext(pidx - Int32(2)) + ext(pidx - Int32(1)))
                ridx += Int32(1)
                if pidx == 2
                    results[off+ridx+1] = (0.5, yRange, yMean)
                    points[off+1] = points[off+2]
                    points[off+2] = points[off+3]
                    pidx = Int32(1)
                else
                    results[off+ridx+1] = (1.0, yRange, yMean)
                    points[off+pidx-1] = points[off+pidx+1]
                    pidx -= Int32(2)
                end
            end
        end

        for i in Int32(0):pidx-Int32(1)
            range = abs(ext(i) - ext(i + Int32(1)))
            mean = 0.5 * (ext(i) + ext(i + Int32(1)))
            ridx += Int32(1)
            results[off+ridx+1] = (0.5, range, mean)
        end
    end
    return ridx + Int32(1)
end

@inline function rainflow_count(i, history, history_lengths, extrema, points, results, result_length)
    @inbounds off = history_lengths[i]
    @inbounds history_length = history_lengths[i+1] - off
    @inbounds result_length[i] = execute(off, history_length, history, extrema, points, results)
    return nothing
end

function main(args)
    num_history = parse(Int, args[1])
    repeat = parse(Int, args[2])

    history_lengths = Vector{Int32}(undef, num_history + 1)
    result_lengths = Vector{Int32}(undef, num_history)
    ref_result_lengths = Vector{Int32}(undef, num_history)

    g = CRand(123)
    scale = 100
    total_length = 0
    for n in 1:num_history
        history_lengths[n] = total_length
        total_length += (crand(g) % 10 + 1) * scale
    end
    history_lengths[num_history+1] = total_length
    @printf("Total history length = %d\n", total_length)

    history = Vector{Float64}(undef, total_length)
    for i in 1:total_length
        history[i] = crand(g) / Float64(HeCBenchJACC.RAND_MAX)
    end

    extrema = Vector{Float64}(undef, total_length)
    results = Vector{Double3}(undef, total_length)
    points = Vector{Int32}(undef, total_length)

    d_history_lengths = JACC.array(history_lengths)
    d_result_lengths = JACC.array(Int32, num_history)
    d_history = JACC.array(history)
    d_extrema = JACC.array(Float64, total_length)
    d_results = JACC.array(Double3, total_length)
    d_points = JACC.array(Int32, total_length)

    launch() = JACC.parallel_for(range = num_history, f = rainflow_count,
        args = (d_history, d_history_lengths, d_extrema, d_points, d_results, d_result_lengths),
        threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original times its first launch)
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(time) * 1.0f-3 / repeat)

    copyto!(result_lengths, d_result_lengths)

    for i in 1:num_history
        off = history_lengths[i]
        ref_result_lengths[i] = execute(off, history_lengths[i+1] - off, history, extrema, points, results)
    end

    println(ref_result_lengths == result_lengths ? "PASS" : "FAIL")
end

main(ARGS)
