# unfold: backward pass of PyTorch's Tensor.unfold (one dimension).
# Ported from unfold-cuda. Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One work item per element (the CUDA launch gives each thread 4 elements, 64 apart).
@inline function unfold_kernel(i, grad_out, grad_in, idx_dim_ptr, size::Int64, step::Int64,
                               grad_in_dim_stride::Int64, grad_in_last_dim_stride::Int64,
                               grad_in_dim_size::Int64)
    @inbounds begin
        idx_dim = idx_dim_ptr[1]
        # left_fold potentially intersecting with idx_dim is either (idx_dim - size) / step or the next integer
        left_fold_idx = idx_dim > size ? Core.Intrinsics.sdiv_int(idx_dim - size, step) : Int64(0)
        if !(left_fold_idx * step <= idx_dim && idx_dim < left_fold_idx * step + size)
            left_fold_idx += 1
        end
        right_fold_idx = Core.Intrinsics.sdiv_int(idx_dim, step)
        right_fold_idx = right_fold_idx >= grad_in_dim_size ? grad_in_dim_size - 1 : right_fold_idx

        acc = grad_out[i]
        fold_idx = left_fold_idx
        while fold_idx <= right_fold_idx
            idx_last_dim = idx_dim - fold_idx * step
            # grad_in_data = grad_in_ptr + i (0-based), so element i - 1 + offset in 1-based terms
            acc += grad_in[i + fold_idx * grad_in_dim_stride + idx_last_dim * grad_in_last_dim_stride]
            fold_idx += 1
        end
        grad_out[i] = acc
    end
    return nothing
end

launch_unfold(d_out, d_in, d_idx, size, step, s1, s2, n) =
    JACC.parallel_for(range = Int(n), f = unfold_kernel,
                      args = (d_out, d_in, d_idx, size, step, s1, s2, n), sync = false, shmem_size = 0)

function main(args)
    if length(args) != 2
        @printf("Usage: main.jl <number of elements> <repeat>\n")
        exit(1)
    end
    nelem = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    size = Int64(2)
    step = Int64(1)
    grad_in_dim_stride = Int64(1)
    grad_in_last_dim_stride = Int64(1)
    grad_in_dim_size = Int64(nelem)

    g = CRand(123)
    h_grad_in = Int32[crand(g) % Int32(256) for _ in 1:grad_in_dim_size]
    h_idx_dim = Int64[0]  # one dimension

    d_grad_in = JACC.array(h_grad_in)
    d_idx_dim = JACC.array(h_idx_dim)
    d_grad_out = JACC.zeros(Int32, grad_in_dim_size)

    # JIT warm-up on a scratch output (the result depends on the number of launches)
    scratch = JACC.zeros(Int32, grad_in_dim_size)
    launch_unfold(scratch, d_grad_in, d_idx_dim, size, step, grad_in_dim_stride,
                  grad_in_last_dim_stride, grad_in_dim_size)
    JACC.synchronize()
    scratch = nothing

    t = elapsed_ns() do
        for _ in 1:repeat
            launch_unfold(d_grad_out, d_grad_in, d_idx_dim, size, step, grad_in_dim_stride,
                          grad_in_last_dim_stride, grad_in_dim_size)
        end
    end
    @printf("Average execution time of unfold backward kernel: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    h_grad_out = Array(d_grad_out)
    ok = true
    for i in 1:grad_in_dim_size
        if repeat * h_grad_in[i] != h_grad_out[i]
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
