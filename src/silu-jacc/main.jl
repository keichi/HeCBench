# silu: SiLU forward and backward passes (scalar and float4 variants).
# Ported from silu-cuda. Usage: julia --project=../jacc-common main.jl B C H W REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F4 = NTuple{4, VecElement{Float32}}

@inline silu(x) = x / (1.0f0 + exp(-x))
@inline function grad2(dout, x)
    sig = 1.0f0 / (1.0f0 + exp(-x))
    return dout * (sig * (1.0f0 + x * (1.0f0 - sig)))
end

@inline function forward_kernel(i, x, out)
    @inbounds out[i] = silu(x[i])
    return nothing
end

# One item per float4; items i <= N % 4 also do the tail element 4 * vec_count + i.
@inline function forward2_kernel(i, x4, out4, x, out, vec_count, N)
    @inbounds begin
        if i <= vec_count
            v = x4[i]
            out4[i] = (VecElement(silu(v[1].value)), VecElement(silu(v[2].value)),
                   VecElement(silu(v[3].value)), VecElement(silu(v[4].value)))
        end
        j = 4 * vec_count + i
        if j <= N
            out[j] = silu(x[j])
        end
    end
    return nothing
end

@inline function backward_kernel(i, dout, x, dx)
    @inbounds begin
        out_val = dout[i]
        x_val = x[i]
        expx = exp(-x_val)
        grad_silu = (1.0f0 + x_val * expx / (1.0f0 + expx)) / (1.0f0 + expx)
        dx[i] = out_val * grad_silu
    end
    return nothing
end

@inline function backward2_kernel(i, dout, x, dx)
    @inbounds dx[i] = grad2(dout[i], x[i])
    return nothing
end

@inline function backward3_kernel(i, dout4, x4, dx4, dout, x, dx, vec_count, N)
    @inbounds begin
        if i <= vec_count
            v = x4[i]
            d = dout4[i]
            dx4[i] = (VecElement(grad2(d[1].value, v[1].value)), VecElement(grad2(d[2].value, v[2].value)),
                  VecElement(grad2(d[3].value, v[3].value)), VecElement(grad2(d[4].value, v[4].value)))
        end
        j = 4 * vec_count + i
        if j <= N
            dx[j] = grad2(dout[j], x[j])
        end
    end
    return nothing
end

vec4(a, vc) = reinterpret(F4, view(a, 1:4 * vc))

silu_forward(x, out, N, bs) =
    JACC.parallel_for(range = N, f = forward_kernel, args = (x, out), sync = false, threads = bs, shmem_size = 0)

function silu_forward2(x, out, N, bs)
    vc = N ÷ 4  # CUDA launches an empty grid when N < 4; JACC would throw on range 0
    JACC.parallel_for(range = max(vc, N - 4 * vc), f = forward2_kernel, args = (vec4(x, vc), vec4(out, vc), x, out, vc, N),
                      sync = false, threads = bs, shmem_size = 0)
end

silu_backward(dout, x, dx, N, bs) =
    JACC.parallel_for(range = N, f = backward_kernel, args = (dout, x, dx), sync = false, threads = bs, shmem_size = 0)

silu_backward2(dout, x, dx, N, bs) =
    JACC.parallel_for(range = N, f = backward2_kernel, args = (dout, x, dx), sync = false, threads = bs, shmem_size = 0)

function silu_backward3(dout, x, dx, N, bs)
    vc = N ÷ 4
    JACC.parallel_for(range = max(vc, N - 4 * vc), f = backward3_kernel,
                      args = (vec4(dout, vc), vec4(x, vc), vec4(dx, vc), dout, x, dx, vc, N),
                      sync = false, threads = bs, shmem_size = 0)
end

function validate_result(d_result, ref, name, tolerance = 1.0f-4, n_print = 5)
    out_gpu = Array(d_result)
    nfaults = 0
    for i in eachindex(ref)
        if abs(ref[i] - out_gpu[i]) > tolerance && isfinite(ref[i])
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, ref[i], out_gpu[i])
            nfaults += 1
            nfaults >= max(10, n_print) && break
        end
    end
    println(nfaults == 0 ? "PASS" : "FAIL")
end

function benchmark_kernel(repeat, kernel, args...)
    t = elapsed_ns() do
        for _ in 1:repeat
            kernel(args...)
        end
    end
    return Float32(t * 1e-6) / repeat
end

function main(args)
    if length(args) != 5
        println("Usage: main.jl <batch size> <number of channels> <height> <width> <repeat>")
        exit(1)
    end
    B, C, H, W = (parse(Int, a) for a in args[1:4])
    repeat = parse(Int, args[5])
    N = B * C * H * W

    g = CRand(0)
    make_random_float(n) = [Float32(crand(g)) / Float32(2147483647) * 2.0f0 - 1.0f0 for _ in 1:n]
    x = make_random_float(N)
    dout = make_random_float(N)

    out = similar(x)
    dx = similar(x)
    for i in 1:N  # silu_forward_reference / silu_backward_reference
        x_val = x[i]
        out[i] = x_val / (1.0f0 + exp(-x_val))
        expx = exp(-x_val)
        dx[i] = dout[i] * ((1.0f0 + x_val * expx / (1.0f0 + expx)) / (1.0f0 + expx))
    end

    d_x = JACC.array(x)
    d_out = JACC.array(Float32, N)
    d_dout = JACC.array(dout)
    d_dx = JACC.array(Float32, N)

    block_sizes = (64, 128, 256, 512, 1024)
    passes = (("forward", silu_forward, (d_x, d_out), d_out, out, "out"),
              ("forward2", silu_forward2, (d_x, d_out), d_out, out, "out"),
              ("backward", silu_backward, (d_dout, d_x, d_dx), d_dx, dx, "dx"),
              ("backward2", silu_backward2, (d_dout, d_x, d_dx), d_dx, dx, "dx"),
              ("backward3", silu_backward3, (d_dout, d_x, d_dx), d_dx, dx, "dx"))

    for (label, f, a, d_res, ref, name) in passes
        println("Checking $label pass")
        for bs in block_sizes
            println("Checking block size $bs")
            f(a..., N, bs)
            validate_result(d_res, ref, name)
        end
    end

    for (label, f, a, _, _, _) in passes
        @printf("\n%s pass benchmarks:\n", uppercasefirst(label))
        for bs in block_sizes
            elapsed_time = benchmark_kernel(repeat, f, a..., N, bs)
            @printf("block_size %4d | time %.4f ms\n", bs, elapsed_time)
        end
    end
end

main(ARGS)
