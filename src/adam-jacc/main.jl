# adam: Adam optimizer update applied for a number of time steps to each element.
# Ported from adam-omp (constants as in adam-cuda, whose eps is 1e-8 instead of 1e-10).
# Usage: julia --project=../jacc-common main.jl <vector size> <number of time steps> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ADAM_MODE_0 = Int32(0)  # eps under square root
const ADAM_MODE_1 = Int32(1)  # eps outside square root

@inline function adam_kernel(j, p, m, v, g, b1::Float32, b2::Float32, eps::Float32,
                             grad_scale::Float32, step_size::Float32, time_step::Int32,
                             mode::Int32, decay::Float32)
    # m, v and p stay in registers across time steps, as nvcc does with __restrict__.
    @inbounds gj, mj, vj, pj = g[j], m[j], v[j], p[j]
    for t in Int32(1):time_step
        scaled_grad = gj / grad_scale
        mj = muladd(b1, mj, (1.0f0 - b1) * scaled_grad)
        vj = muladd(b2, vj, (1.0f0 - b2) * scaled_grad * scaled_grad)
        m_corrected = mj / (1.0f0 - b1^Float32(t))
        v_corrected = vj / (1.0f0 - b2^Float32(t))
        if mode == ADAM_MODE_0
            denom = sqrt(v_corrected + eps)
        else # Mode 1
            denom = sqrt(v_corrected) + eps
        end
        update = muladd(decay, pj, m_corrected / denom)
        pj -= step_size * update
    end
    @inbounds m[j], v[j], p[j] = mj, vj, pj
    return nothing
end

function reference!(repeat, p, m, v, g, b1, b2, eps, grad_scale, step_size, time_step,
                    vector_size, mode, decay)
    # Elements are independent, so the repeat loop runs inside the element loop.
    Threads.@threads for j in 1:vector_size
        for i in 1:repeat
            for t in 1:time_step
                scaled_grad = g[j] / grad_scale
                m[j] = b1 * m[j] + (1.0f0 - b1) * scaled_grad
                v[j] = b2 * v[j] + (1.0f0 - b2) * scaled_grad * scaled_grad
                m_corrected = m[j] / (1.0f0 - b1^Float32(t))
                v_corrected = v[j] / (1.0f0 - b2^Float32(t))
                if mode == ADAM_MODE_0
                    denom = sqrt(v_corrected + eps)
                else
                    denom = sqrt(v_corrected) + eps
                end
                update = (m_corrected / denom) + (decay * p[j])
                p[j] -= (step_size * update)
            end
        end
    end
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <vector size> <number of time steps> <repeat>")
        exit(1)
    end
    vector_size, time_step, repeat = parse.(Int, args)

    m = Vector{Float32}(undef, vector_size)
    v = Vector{Float32}(undef, vector_size)
    g = Vector{Float32}(undef, vector_size)
    p = Vector{Float32}(undef, vector_size)
    gen = MT19937(19937)
    for i in 1:vector_size
        m[i] = uniform_float(gen, 0.0f0, 1.0f0)
        v[i] = uniform_float(gen, 0.0f0, 1.0f0)
        g[i] = uniform_float(gen, 0.0f0, 1.0f0)
        p[i] = uniform_float(gen, 0.0f0, 1.0f0)
    end
    r = copy(p)

    # Arbitrary constants
    step_size = 1.0f-3
    decay = 0.5f0
    beta1 = 0.9f0
    beta2 = 0.999f0
    eps = 1.0f-8
    grad_scale = 256.0f0
    mode = ADAM_MODE_0

    d_m = JACC.array(m)
    d_v = JACC.array(v)
    d_g = JACC.array(g)
    d_p = JACC.array(p)

    launch(dp, dm, dv) = JACC.parallel_for(range = vector_size, f = adam_kernel,
        args = (dp, dm, dv, d_g, beta1, beta2, eps, grad_scale, step_size,
                Int32(time_step), mode, decay),
        threads = 256, shmem_size = 0, sync = false)

    # JIT warm-up on scratch copies (the kernel updates p, m and v in place)
    launch(JACC.array(p), JACC.array(m), JACC.array(v))

    t = elapsed_ns() do
        for _ in 1:repeat
            launch(d_p, d_m, d_v)
        end
    end
    @printf("Average kernel execution time %f (ms)\n", t * 1.0f-6 / repeat)

    p = Array(d_p)

    # verify
    reference!(repeat, r, m, v, g, beta1, beta2, eps, grad_scale, step_size, time_step,
               vector_size, mode, decay)

    ok = true
    cr = 0.0
    cp = 0.0
    for i in 1:vector_size
        if abs(r[i] - p[i]) > 1.0f-3
            ok = false
            break
        end
        cr += r[i]
        cp += p[i]
    end

    println(ok ? "PASS" : "FAIL")
    @printf("Checksum: %f %f\n", cr / vector_size, cp / vector_size)
end

main(ARGS)
