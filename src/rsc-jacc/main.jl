# rsc: RANSAC egomotion estimation; the CPU generates models, the GPU counts
# each model's outliers.
# Ported from rsc-cuda. Usage: julia --project=../jacc-common main.jl [-i threads] [-g blocks] [-t host threads]
#   [-w warmup] [-r reps] [-f file] [-m max_iter] [-e error_threshold] [-c convergence_threshold]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct flowvector
    x::Int32
    y::Int32
    vx::Int32
    vy::Int32
end

mutable struct Params
    n_gpu_threads::Int
    n_gpu_blocks::Int
    n_threads::Int
    n_warmup::Int
    n_reps::Int
    file_name::String
    max_iter::Int
    error_threshold::Int32
    convergence_threshold::Float32
end

function usage()
    print(stderr,
          "\nUsage:  ./rsct [options]" *
          "\n" *
          "\nGeneral options:" *
          "\n    -h        help" *
          "\n    -i <I>    # of device threads per block (default=256)" *
          "\n    -g <G>    # of device blocks (default=64)" *
          "\n    -t <T>    # of host threads (default=1)" *
          "\n    -w <W>    # of untimed warmup iterations (default=5)" *
          "\n    -r <R>    # of timed repetition iterations (default=1000)" *
          "\n" *
          "\nBenchmark-specific options:" *
          "\n    -f <F>    input file name (default=input/vectors.csv)" *
          "\n    -m <M>    maximum # of iterations (default=2000)" *
          "\n    -e <E>    error threshold (default=3)" *
          "\n    -c <C>    convergence threshold (default=0.75)" *
          "\n")
end

function Params(args)
    p = Params(256, 64, 1, 5, 1000, "input/vectors.csv", 2000, Int32(3), 0.75f0)
    k = 1
    while k <= length(args)
        opt = args[k]
        if opt == "-h"
            usage()
            exit(0)
        elseif opt in ("-i", "-g", "-t", "-w", "-r", "-f", "-m", "-e", "-c") && k < length(args)
            v = args[k + 1]
            k += 1
            opt == "-i" && (p.n_gpu_threads = parse(Int, v))
            opt == "-g" && (p.n_gpu_blocks = parse(Int, v))
            opt == "-t" && (p.n_threads = parse(Int, v))
            opt == "-w" && (p.n_warmup = parse(Int, v))
            opt == "-r" && (p.n_reps = parse(Int, v))
            opt == "-f" && (p.file_name = v)
            opt == "-m" && (p.max_iter = parse(Int, v))
            opt == "-e" && (p.error_threshold = parse(Int32, v))
            opt == "-c" && (p.convergence_threshold = parse(Float32, v))
        else
            print(stderr, "\nUnrecognized option!\n")
            usage()
            exit(0)
        end
        k += 1
    end
    @assert p.n_gpu_threads > 0 "Invalid # of device threads!"
    @assert p.n_gpu_blocks > 0 "Invalid # of device blocks!"
    @assert p.n_threads > 0 "Invalid # of host threads!"
    return p
end

function read_input(p)
    isfile(p.file_name) || (println("Error opening file!"); exit(-1))
    lines = readlines(p.file_name)
    n = parse(Int, strip(lines[1]))
    v = flowvector[]
    for l in lines[2:end]
        f = split(strip(l), ',')
        length(f) == 4 || break
        push!(v, flowvector(parse.(Int32, f)...))
        length(v) > n && (println("Error: inconsistent file data!"); exit(-1))
    end
    length(v) < n && (println("Error: inconsistent file data!"); exit(-1))
    g = CRand(123)
    r = Int32[crand(g) % Int32(n) for _ in 1:(2 * p.max_iter)]
    return n, v, r
end

# Function to generate model parameters for first order flow (xc, yc, D and R)
function gen_model_param(x1, y1, vx1, vy1, x2, y2, vx2, vy2, model_param, o)
    temp = Float32((vx1 * (vx1 - (2 * vx2))) + (vx2 * vx2) + (vy1 * vy1) - (vy2 * ((2 * vy1) - vy2)))
    temp == 0 && return 0
    model_param[o + 1] = Float32((vx1 * ((-vx2 * x1) + (vx1 * x2) - (vx2 * x2) + (vy2 * y1) - (vy2 * y2))) +
                                 (vy1 * ((-vy2 * x1) + (vy1 * x2) - (vy2 * x2) - (vx2 * y1) + (vx2 * y2))) +
                                 (x1 * ((vy2 * vy2) + (vx2 * vx2)))) / temp
    model_param[o + 2] = Float32((vx2 * ((vy1 * x1) - (vy1 * x2) - (vx1 * y1) + (vx2 * y1) - (vx1 * y2))) +
                                 (vy2 * ((-vx1 * x1) + (vx1 * x2) - (vy1 * y1) + (vy2 * y1) - (vy1 * y2))) +
                                 (y2 * ((vx1 * vx1) + (vy1 * vy1)))) / temp
    temp = Float32((x1 * (x1 - (2 * x2))) + (x2 * x2) + (y1 * (y1 - (2 * y2))) + (y2 * y2))
    temp == 0 && return 0
    model_param[o + 3] = Float32(((x1 - x2) * (vx1 - vx2)) + ((y1 - y2) * (vy1 - vy2))) / temp
    model_param[o + 4] = Float32(((x1 - x2) * (vy1 - vy2)) + ((y2 - y1) * (vx1 - vx2))) / temp
    return 1
end

# Model of iteration `it` (0-based) into model_param[o+1 : o+4]; Int32 arithmetic as in C.
function gen_firstOrderFlow_model(fv, random_numbers, it, model_param, o)
    a = fv[random_numbers[it * 2 + 1] + 1]
    b = fv[random_numbers[it * 2 + 2] + 1]
    return gen_model_param(a.x, a.y, a.vx - a.x, a.vy - a.y, b.x, b.y, b.vx - b.x, b.vy - b.y, model_param, o)
end

# run_cpu_threads (the -t host threads only split the iterations; serial here)
function run_cpu_threads(model_param_local, fv, random_numbers, max_iter)
    for loop_count in 0:(max_iter - 1)
        ret = gen_firstOrderFlow_model(fv, random_numbers, loop_count, model_param_local, 4 * loop_count)
        ret == 0 && (model_param_local[4 * loop_count + 1] = -2011)
    end
end

@inline function is_outlier(f::flowvector, mp0, mp1, mp2, mp3, error_threshold)
    vx_error = Float32(f.x + (unsafe_trunc(Int32, (f.x - mp0) * mp2) - unsafe_trunc(Int32, (f.y - mp1) * mp3)) - f.vx)
    vy_error = Float32(f.y + (unsafe_trunc(Int32, (f.y - mp1) * mp2) + unsafe_trunc(Int32, (f.x - mp0) * mp3)) - f.vy)
    return abs(vx_error) >= error_threshold || abs(vy_error) >= error_threshold
end

# The CUDA kernel gives each model to a block: its threads count outliers
# over strided flow vectors, sum into a shared counter, and thread 0 appends
# the model to the candidates. Here the counting is one launch over
# (model, lane) work items adding into a global counter per model, and the
# comparison a second launch over models.
@inline function count_outliers(t, model_param_local, flowvectors, flowvector_count::Int32,
                                lanes::Int32, error_threshold::Int32, outlier_count)
    loop_count, tx = divrem((t - 1) % Int32, lanes)
    o = Int32(4) * loop_count
    @inbounds mp0 = model_param_local[o + Int32(1)]
    mp0 == -2011.0f0 && return nothing
    @inbounds mp1, mp2, mp3 = model_param_local[o + Int32(2)], model_param_local[o + Int32(3)], model_param_local[o + Int32(4)]
    outlier_local_count = Int32(0)
    i = tx
    while i < flowvector_count
        @inbounds f = flowvectors[i + Int32(1)]
        is_outlier(f, mp0, mp1, mp2, mp3, Float32(error_threshold)) && (outlier_local_count += Int32(1))
        i += lanes
    end
    if outlier_local_count != Int32(0)
        JACC.@atomic :monotonic outlier_count[loop_count + Int32(1)] += outlier_local_count
    end
    return nothing
end

@inline function select_candidates(t, model_param_local, flowvector_count::Int32, convergence_threshold::Float32,
                                   outlier_count, g_out_id, model_candidate, outliers_candidate)
    @inbounds model_param_local[Int32(4) * ((t - 1) % Int32) + Int32(1)] == -2011.0f0 && return nothing
    @inbounds c = outlier_count[t]
    if Float32(c) < Float32(flowvector_count) * convergence_threshold
        index = JACC.@atomic :monotonic g_out_id[1] += Int32(1)  # returns the new value
        @inbounds model_candidate[index] = (t - 1) % Int32
        @inbounds outliers_candidate[index] = c
    end
    return nothing
end

# One repetition of the original's loop body; returns the candidates.
function rep!(p, n, fv, random_numbers, h, d)
    fill!(h.model_candidate, 0)
    fill!(h.outliers_candidate, 0)
    fill!(h.model_param_local, 0)
    copyto!(d.model_candidate, h.model_candidate)
    copyto!(d.outliers_candidate, h.outliers_candidate)
    copyto!(d.model_param_local, h.model_param_local)
    fill!(d.g_out_id, Int32(0))
    fill!(d.outlier_count, Int32(0))

    run_cpu_threads(h.model_param_local, fv, random_numbers, p.max_iter)
    copyto!(d.model_param_local, h.model_param_local)

    lanes = p.n_gpu_threads
    JACC.parallel_for(range = p.max_iter * lanes, f = count_outliers,
                      args = (d.model_param_local, d.flowvectors, Int32(n), Int32(lanes), p.error_threshold, d.outlier_count),
                      sync = false, threads = lanes, shmem_size = 0)
    JACC.parallel_for(range = p.max_iter, f = select_candidates,
                      args = (d.model_param_local, Int32(n), p.convergence_threshold, d.outlier_count,
                              d.g_out_id, d.model_candidate, d.outliers_candidate),
                      sync = false, threads = 256, shmem_size = 0)

    candidates = Int(Array(d.g_out_id)[1])
    copyto!(h.model_candidate, 1, d.model_candidate, 1, candidates)
    copyto!(h.outliers_candidate, 1, d.outliers_candidate, 1, candidates)
    return candidates
end

# support/verify.h (the ego vectors it also computes do not affect the result)
function verify(fv, n, random_numbers, max_iter, error_threshold, convergence_threshold, candidates, b_outliers)
    model_candidate = Int32[]
    outliers_candidate = Int32[]
    model_param = zeros(Float32, 4)
    for it in 0:(max_iter - 1)
        gen_firstOrderFlow_model(fv, random_numbers, it, model_param, 0) == 0 && continue
        outlier_count = 0
        for f in fv
            is_outlier(f, model_param[1], model_param[2], model_param[3], model_param[4], Float32(error_threshold)) &&
                (outlier_count += 1)
        end
        if outlier_count < n * convergence_threshold
            push!(model_candidate, it)
            push!(outliers_candidate, outlier_count)
        end
    end
    best_model = -1
    best_outliers = n
    for i in eachindex(model_candidate)
        if outliers_candidate[i] < best_outliers
            best_outliers = outliers_candidate[i]
            best_model = model_candidate[i]
        end
    end
    @printf("Best model (reference) %d\n", best_model)
    count_candidates = length(model_candidate)
    if candidates != count_candidates
        @printf("Test failed (counts mismatch)\n")
    elseif best_outliers != b_outliers
        @printf("Test failed (outliers mismatch)\n")
    else
        @printf("Test Passed\n")
    end
end

function main(args)
    p = Params(args)
    max_gpu_threads = 256
    @assert p.n_gpu_threads <= max_gpu_threads "The thread block size is greater than the maximum thread block size that can be used on this device"

    n, fv, random_numbers = read_input(p)
    best_model = -1
    best_outliers = n
    h = (model_candidate = zeros(Int32, p.max_iter), outliers_candidate = zeros(Int32, p.max_iter),
         model_param_local = zeros(Float32, 4 * p.max_iter))
    d = (flowvectors = JACC.array(fv), model_candidate = JACC.zeros(Int32, p.max_iter),
         outliers_candidate = JACC.zeros(Int32, p.max_iter), model_param_local = JACC.zeros(Float32, 4 * p.max_iter),
         g_out_id = JACC.zeros(Int32, 1), outlier_count = JACC.zeros(Int32, p.max_iter))

    rep!(p, n, fv, random_numbers, h, d)  # JIT warm-up (untimed; the original's warm-up reps are timed)

    candidates = 0
    time = elapsed_ns() do
        for _ in 1:(p.n_warmup + p.n_reps)
            candidates = rep!(p, n, fv, random_numbers, h, d)
            # Post-processing (chooses the best model among the candidates)
            for i in 1:candidates
                if h.outliers_candidate[i] < best_outliers
                    best_outliers = h.outliers_candidate[i]
                    best_model = h.model_candidate[i]
                end
            end
        end
    end
    @printf("Total task execution time for %d iterations: %f (ms)\n", p.n_reps + p.n_warmup, time * 1.0f-6)
    @printf("Best model (test) %d\n", best_model)

    verify(fv, n, random_numbers, p.max_iter, p.error_threshold, p.convergence_threshold, candidates, best_outliers)
end

main(ARGS)
