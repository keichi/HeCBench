# geglu: GeGLU activation (x * gelu(gate)) over the last dimension. Ported from geglu-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Float32 erf for the device (Julia Base has none; SpecialFunctions is not a stdlib).
# Minimax approximation after N. Juffa, max error about 2.4 ulp.
@inline function erf_f32(a::Float32)
    t = abs(a)
    s = a * a
    if t >= 0.927734375f0
        r = fma(-1.72853470f-5, t, 3.83197126f-4)
        u = fma(-3.88396438f-3, t, 2.42546219f-2)
        r = fma(r, s, u)
        r = fma(r, t, -1.06777877f-1)
        r = fma(r, t, -6.34846687f-1)
        r = fma(r, t, -1.28717512f-1)
        r = fma(r, t, -t)
        r = 1.0f0 - exp(r)
        r = copysign(r, a)
    else
        r = -5.96761703f-4
        r = fma(r, s, 4.99119423f-3)
        r = fma(r, s, -2.67681349f-2)
        r = fma(r, s, 1.12819925f-1)
        r = fma(r, s, -3.76125336f-1)
        r = fma(r, s, 1.28379166f-1)
        r = fma(r, a, a)
    end
    return r
end

const kAlpha = Float32(sqrt(0.5))  # M_SQRT1_2

@inline gelu(x::Float32) = x * 0.5f0 * (1.0f0 + erf_f32(x * kAlpha))

# One work item per output element (the original's vectorized chunks of 8 are contiguous)
@inline function geglu_kernel(i, out, x_and_gate, dim_last::Int32)
    idxN, idxR = divrem((i - 1) % Int32, dim_last)
    @inbounds begin
        ux = x_and_gate[(idxN * Int32(2) + Int32(0)) * Int64(dim_last) + idxR + 1]
        ug = x_and_gate[(idxN * Int32(2) + Int32(1)) * Int64(dim_last) + idxR + 1]
        out[i] = ux * gelu(ug)
    end
    return nothing
end

function geglu_gpu(out, x_and_gate, n::Int64, dim_last::Int)
    VEC_ELEMS = 8
    BLOCK_DIM_X = 160
    for_loop = 2
    while for_loop > 0 && n * dim_last % (BLOCK_DIM_X * VEC_ELEMS * for_loop) != 0
        for_loop ÷= 2
    end
    for_loop == 0 && throw(ArgumentError("cannot determine grid_dim"))
    dim_last in (1280, 2560, 5120) || throw(ArgumentError("DISPATCH_DIM_LAST $dim_last"))
    JACC.parallel_for(range = Int(n * dim_last), f = geglu_kernel,
                      args = (out, x_and_gate, Int32(dim_last)), sync = false, shmem_size = 0)
end

# CPU reference: glibc erff, as std::erf(float) in the original
gelu_reference(x::Float32) = x * 0.5f0 * (1.0f0 + ccall(:erff, Float32, (Float32,), x * kAlpha))

function geglu_reference(out, x_and_gate, n, dim_last)
    for i in 0:n - 1, d in 0:dim_last - 1
        ux = x_and_gate[(i * 2 + 0) * dim_last + d + 1]
        ug = x_and_gate[(i * 2 + 1) * dim_last + d + 1]
        out[i * dim_last + d + 1] = ux * gelu_reference(ug)
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])
    generator = MinStdRand0(123)

    # verify and warmup
    batch = 1
    while batch <= 4
        shape = 128
        while shape <= 512
            dim_last = 1280
            nelems = batch * shape * dim_last * 2
            x_and_gate = [uniform_float(generator, -6.0f0, 6.0f0) for _ in 1:nelems]
            output_ref = Vector{Float32}(undef, nelems ÷ 2)
            output = Vector{Float32}(undef, nelems ÷ 2)
            geglu_reference(output_ref, x_and_gate, batch * shape, dim_last)
            d_x_and_gate = JACC.array(x_and_gate)
            d_output = JACC.array(Float32, nelems ÷ 2)
            geglu_gpu(d_output, d_x_and_gate, Int64(batch * shape), dim_last)
            copyto!(output, d_output)
            ok = true
            for i in 1:nelems ÷ 2
                if abs(output[i] - output_ref[i]) > 1.0f-3
                    ok = false
                    break
                end
            end
            print(ok ? "PASS\n" : "FAIL\n")
            shape *= 2
        end
        batch *= 4
    end

    batch = 1
    while batch <= 16
        shape = 4096
        while shape <= 8192
            dim_last = 1280
            while dim_last <= 5120
                nelems = batch * shape * dim_last * 2
                x_and_gate = Vector{Float32}(undef, nelems)
                for i in 1:nelems
                    x_and_gate[i] = uniform_float(generator, -6.0f0, 6.0f0)
                end
                d_x_and_gate = JACC.array(x_and_gate)
                x_and_gate = nothing
                d_output = JACC.array(Float32, nelems ÷ 2)
                time = elapsed_ns() do
                    for _ in 1:repeat
                        geglu_gpu(d_output, d_x_and_gate, Int64(batch * shape), dim_last)
                    end
                end
                @printf("Batch size: %d, sequence length: %d, hidden dimension: %d\n", batch, shape, dim_last)
                @printf("Average execution time of GeGLU kernel: %f (us)\n", (time * 1.0f-3) / repeat)
                d_x_and_gate = nothing
                d_output = nothing
                GC.gc()
                dim_last *= 2
            end
            shape *= 2
        end
        batch *= 4
    end
    return 0
end

exit(main(ARGS))
