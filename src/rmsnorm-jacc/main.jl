# rmsnorm: RMSNorm forward of N rows of H floats, timed at six block sizes.
# Ported from rmsnorm-cuda (-omp is a different two-kernel design).
# Usage: julia --project=../jacc-common main.jl <rows> <columns> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel reduces each row's sum of squares with a block reduction
# (warp shuffles + shared memory). Here: L lanes per row write strided partial
# sums (chunks of U = 4 elements when H % 4 == 0, else 1, as CUDA's UNROLL),
# one work item per row folds them and computes rsqrt, then one work item per
# element writes the output. The block size only changes CUDA's launch shape.

const L = Int32(128)   # lanes per row

@inline function partial_kernel(i, inp, part, H::Int32, ::Val{U}) where {U}
    row, lane = divrem((i - 1) % Int32, L)
    base = row * H
    s = 0.0f0
    off = lane * Int32(U)
    while off < H
        @inbounds for j in Int32(1):Int32(U)
            v = inp[base + off + j]
            s += v * v
        end
        off += L * Int32(U)
    end
    @inbounds part[i] = s
    return nothing
end

@inline function fold_kernel(row, part, norm, H::Int32, eps::Float32)
    b = (row - 1) * L
    s = 0.0f0
    for t in Int32(1):L
        s += @inbounds part[b + t]
    end
    ms = s / Float32(H)
    @inbounds norm[row] = @fastmath 1.0f0 / sqrt(ms + eps)   # rsqrtf
    return nothing
end

@inline function norm_kernel(i, inp, gamma, out, norm, H::Int32)
    row, col = divrem((i - 1) % Int32, H)
    @inbounds out[i] = inp[i] * norm[row + Int32(1)] * gamma[col + Int32(1)]
    return nothing
end

function rmsnorm_forward(inp, gamma, out, part, norm, H::Int32, N::Int32, eps::Float32)
    if H % Int32(4) == 0
        JACC.parallel_for(range = N * L, f = partial_kernel, args = (inp, part, H, Val(4)),
                          sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = N * L, f = partial_kernel, args = (inp, part, H, Val(1)),
                          sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = N, f = fold_kernel, args = (part, norm, H, eps),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = N * H, f = norm_kernel, args = (inp, gamma, out, norm, H),
                      sync = false, shmem_size = 0)
end

# ---- host (common.h, reference.h) ----
function make_random_float(g, n)
    arr = Vector{Float32}(undef, n)
    for i in 1:n
        arr[i] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * 2.0f0 - 1.0f0
    end
    return arr
end

function rmsnorm_forward_cpu!(out, inp, gamma, N, H)
    eps = 1.0f-5
    for t in 0:N-1
        m = 0.0f0
        for i in 1:H
            x = inp[t * H + i]
            m += x * x
        end
        m = m / Float32(H)
        s = 1.0f0 / sqrt(m + eps)
        for i in 1:H
            out[t * H + i] = inp[t * H + i] * s * gamma[i]
        end
    end
end

function validate_result(d_res, ref, name, n, tolerance::Float32)
    out_gpu = Array(d_res)
    nfaults = 0
    epsilon = eps(Float32)   # FLT_EPSILON
    for i in 1:n
        isfinite(ref[i]) || continue
        t_eff = tolerance + abs(ref[i]) * epsilon
        if abs(ref[i] - out_gpu[i]) > t_eff
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, ref[i], out_gpu[i])
            nfaults += 1
            nfaults >= 10 && exit(1)
        end
    end
    nfaults > 0 && exit(1)
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    N = parse(Int, args[1])
    H = parse(Int, args[2])
    repeat = parse(Int, args[3])

    g = CRand(0)
    size = N * H
    inp = make_random_float(g, size)
    gamma = make_random_float(g, H)
    out = Vector{Float32}(undef, size)

    d_out = JACC.array(Float32, size)
    d_inp = JACC.array(inp)
    d_gamma = JACC.array(gamma)
    part = JACC.array(Float32, N * Int(L))
    norm = JACC.array(Float32, N)
    Ni, Hi = Int32(N), Int32(H)

    block_sizes = (32, 64, 128, 256, 512, 1024)

    rmsnorm_forward_cpu!(out, inp, gamma, N, H)

    for block_size in block_sizes
        @printf("Checking block size %d.\n", block_size)
        rmsnorm_forward(d_inp, d_gamma, d_out, part, norm, Hi, Ni, 1.0f-5)
        validate_result(d_out, out, "out", size, 1.0f-5)
    end

    @printf("All results match. Starting benchmarks.\n\n")

    reps = Ref(0)
    work = () -> for r in 1:reps[]
        rmsnorm_forward(d_inp, d_gamma, d_out, part, norm, Hi, Ni, 1.0f-5)
    end
    elapsed_ns(work)   # compile the timed closure
    reps[] = repeat
    for block_size in block_sizes
        elapsed_time = Float32(elapsed_ns(work) * 1e-6) / repeat
        memory_ops = (2 * size + H) * 4
        memory_bandwidth = Float32(memory_ops / elapsed_time / 1e6)
        @printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth)
    end
end

main(ARGS)
