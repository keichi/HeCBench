# zeropoint: per-channel quantization scale and zero point from min/max values.
# Ported from zeropoint-omp. Usage: julia --project=../jacc-common main.jl <number of min/max values> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One element; shared by the device kernel and the CPU reference (reference.h
# has the same arithmetic). Returns (scale, zero_point).
@inline function zero_point_one(min_val::Float32, max_val::Float32, qmin::Int32, qmax::Int32,
                                preserve_sparsity::Bool)
    if min_val < 0 && max_val > 0 && preserve_sparsity
        symmetric_qmin = -((qmax - qmin) ÷ Int32(2) + Int32(1))
        symmetric_qmax = (qmax - qmin) ÷ Int32(2)
        # float / int is a float division; the max is widened to double
        max_scale = Float64(max(abs(min_val / Float32(symmetric_qmin)), abs(max_val / Float32(symmetric_qmax))))
        min_val = Float32(max_scale * symmetric_qmin)
        max_val = Float32(max_scale * symmetric_qmax)
    end

    # We extend the [min, max] interval to ensure that it contains 0.
    min_val = min(min_val, 0.0f0)
    max_val = max(max_val, 0.0f0)
    scale = Float32((Float64(max_val) - min_val) / (qmax - qmin))

    if scale == 0.0f0 || isinf(1.0f0 / scale)
        scale = Float32(0.1)
    end

    zero_point_from_min = qmin - min_val / Float64(scale)
    zero_point_from_max = qmax - max_val / Float64(scale)
    zero_point_from_min_error = abs(qmin) + abs(min_val / Float64(scale))
    zero_point_from_max_error = abs(qmax) + abs(max_val / Float64(scale))
    initial_zero_point = zero_point_from_min_error < zero_point_from_max_error ?
                         zero_point_from_min : zero_point_from_max

    # preserve_sparsity means symmetric quantization: the zero point is the middle of [qmin, qmax].
    if min_val < 0 && max_val > 0 && preserve_sparsity
        initial_zero_point = Float64(qmin + qmax) / 2
    end
    # Nudge the zero point to an integer (nearbyint: round half to even).
    nudged_zero_point = Int32(0)
    if initial_zero_point < qmin
        nudged_zero_point = qmin
    elseif initial_zero_point > qmax
        nudged_zero_point = qmax
    else
        nudged_zero_point = unsafe_trunc(Int32, round(initial_zero_point))
    end
    return scale, nudged_zero_point
end

@inline function zero_point_kernel(i, x_min, x_max, qmin, qmax, preserve_sparsity, scale, zero_point)
    @inbounds s, z = zero_point_one(x_min[i], x_max[i], qmin, qmax, preserve_sparsity)
    @inbounds scale[i] = s
    @inbounds zero_point[i] = z
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of min/max values> <repeat>")
        exit(1)
    end
    size = parse(Int, args[1])
    repeat = parse(Int, args[2])

    qmin = Int32(-127)
    qmax = Int32(127)
    preserve_sparsity = true

    g = MinStdRand0(123)
    xmin = Vector{Float32}(undef, size)
    xmax = Vector{Float32}(undef, size)
    for i in 1:size
        xmin[i] = uniform_float(g, -1.0f0, 1.0f0)
        xmax[i] = uniform_float(g, -1.0f0, 1.0f0)
    end

    scale_ref = Vector{Float32}(undef, size)
    zp_ref = Vector{Int32}(undef, size)
    for i in 1:size
        scale_ref[i], zp_ref[i] = zero_point_one(xmin[i], xmax[i], qmin, qmax, preserve_sparsity)
    end

    d_min = JACC.array(xmin)
    d_max = JACC.array(xmax)
    d_scale = JACC.zeros(Float32, size)
    d_zp = JACC.zeros(Int32, size)
    kargs = (d_min, d_max, qmin, qmax, preserve_sparsity, d_scale, d_zp)

    # JIT warm-up (each launch overwrites the outputs)
    JACC.parallel_for(range = size, f = zero_point_kernel, args = kargs, shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = size, f = zero_point_kernel, args = kargs, sync = false, shmem_size = 0)
        end
    end
    @printf("Average execution time of zero-point kernel: %f (us)\n", (t * 1e-3) / repeat)

    zp = Array(d_zp)
    scale = Array(d_scale)
    ok = true
    for i in 1:size
        if zp[i] != zp_ref[i] || scale[i] - scale_ref[i] > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
