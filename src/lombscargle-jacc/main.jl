# lombscargle: Lomb-Scargle periodogram of a sine wave (one work item per frequency).
# Ported from lombscargle-omp. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One frequency; `fused` selects muladd in the device kernel (nvcc contracts
# these into FMA), plain arithmetic in the CPU reference.
@inline function lomb_point(freq::Float32, x_shape::Int32, x, y, y_dot::Float32, ::Val{fused}) where {fused}
    fma_(a, b, c) = fused ? muladd(a, b, c) : a * b + c
    xc = 0.0f0
    xs = 0.0f0
    cc = 0.0f0
    ss = 0.0f0
    cs = 0.0f0

    for j in Int32(1):x_shape
        s, c = sincos(freq * @inbounds(x[j]))
        yj = @inbounds y[j]
        xc = fma_(yj, c, xc)
        xs = fma_(yj, s, xs)
        cc = fma_(c, c, cc)
        ss = fma_(s, s, ss)
        cs = fma_(c, s, cs)
    end

    tau = atan(2.0f0 * cs, cc - ss) / (2.0f0 * freq)
    s_tau, c_tau = sincos(freq * tau)
    c_tau2 = c_tau * c_tau
    s_tau2 = s_tau * s_tau
    cs_tau = 2.0f0 * c_tau * s_tau

    return (0.5f0 * (((c_tau * xc + s_tau * xs) * (c_tau * xc + s_tau * xs) /
                      (c_tau2 * cc + cs_tau * cs + s_tau2 * ss)) +
                     ((c_tau * xs - s_tau * xc) * (c_tau * xs - s_tau * xc) /
                      (c_tau2 * ss - cs_tau * cs + s_tau2 * cc)))) * y_dot
end

@inline function lombscargle_kernel(tid, x_shape, x, y, freqs, pgram, y_dot)
    @inbounds pgram[tid] = lomb_point(freqs[tid], x_shape, x, y, y_dot, Val(true))
    return nothing
end

# The CUDA version launches a grid-stride loop over (freqs_shape + 255) / 256 * 256
# blocks, most of them idle; here there is one work item per frequency.
lombscargle!(x_shape, freqs_shape, x, y, freqs, pgram, y_dot; sync = false) =
    JACC.parallel_for(range = Int(freqs_shape), f = lombscargle_kernel,
                      args = (x_shape, x, y, freqs, pgram, y_dot), threads = 256, shmem_size = 0, sync = sync)

function lombscargle_cpu(x_shape, freqs_shape, x, y, freqs, pgram, y_dot)
    for tid in 1:freqs_shape
        pgram[tid] = lomb_point(freqs[tid], x_shape, x, y, y_dot, Val(false))
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    x_shape = Int32(1000)
    freqs_shape = Int32(100000)
    A = 2.0f0
    w = 1.0f0
    phi = 1.57f0

    x = Vector{Float32}(undef, x_shape)
    y = Vector{Float32}(undef, x_shape)
    f = Vector{Float32}(undef, freqs_shape)
    p2 = Vector{Float32}(undef, freqs_shape)

    for i in 0:(x_shape - 1)
        x[i + 1] = 0.01f0 + Float32(i) * (31.4f0 - 0.01f0) / Float32(x_shape)
    end
    for i in 1:x_shape
        y[i] = A * sin(w * x[i] + phi)
    end
    for i in 0:(freqs_shape - 1)
        f[i + 1] = 0.01f0 + Float32(i) * (10.0f0 - 0.01f0) / Float32(freqs_shape)
    end

    y_dot = 2.0f0 / 1.5f0
    d_x = JACC.array(x)
    d_y = JACC.array(y)
    d_f = JACC.array(f)
    d_p = JACC.zeros(Float32, Int(freqs_shape))

    # JIT warm-up (the original has none)
    lombscargle!(x_shape, freqs_shape, d_x, d_y, d_f, d_p, y_dot; sync = true)

    t = elapsed_ns() do
        for _ in 1:repeat
            lombscargle!(x_shape, freqs_shape, d_x, d_y, d_f, d_p, y_dot)
        end
    end
    @printf("Average kernel execution time %f (us)\n", (t * 1e-3) / repeat)

    p = Array(d_p)

    # verification
    lombscargle_cpu(x_shape, freqs_shape, x, y, f, p2, y_dot)

    error = false
    for i in 1:freqs_shape
        if abs(p[i] - p2[i]) > 1.0f-1
            @printf("%.3f %.3f\n", p[i], p2[i])
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
