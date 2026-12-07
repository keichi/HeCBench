# attention: single-query attention (softmax(K q)^T V). Ported from attention-omp,
# with the CUDA version's implementation argument.
# Usage: julia --project=../jacc-common main.jl <rows> <columns> <implementation> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function kernel1(i, key, query, dot_product, exp_sum, d::Int32)
    i0 = (i - 1) % Int32
    s = 0.0f0
    for j in Int32(0):(d - Int32(1))
        @inbounds s += key[i0 * d + j + Int32(1)] * query[j + Int32(1)]
    end
    @inbounds dot_product[i] = s
    JACC.@atomic :monotonic exp_sum[1] += @fastmath exp(s)  # __expf
    return nothing
end

@inline kernel2(i, exp_sum, dot_product, score) =
    (@inbounds score[i] = @fastmath(exp(dot_product[i])) / exp_sum[1]; nothing)

@inline function kernel3(j, score, value, output, n::Int32, d::Int32)
    j0 = (j - 1) % Int32
    s = 0.0f0
    for i in Int32(0):(n - Int32(1))
        @inbounds s += score[i + Int32(1)] * value[i * d + j0 + Int32(1)]
    end
    @inbounds output[j] = s
    return nothing
end

# Fused kernel 2 of implementations 1-3 (score computed in the reduction loop).
# The original reduces over i within a block (cub) or warp; here SPLIT work
# items share an output column, each sums a contiguous range of i and adds it
# atomically (output is zeroed first). With one item per column it was 2x slower.
const SPLIT = Int32(8)

@inline function kernel2_fused(w, exp_sum, dot_product, value, output, n::Int32, d::Int32)
    s_idx, j0 = divrem((w - 1) % Int32, d)
    chunk = cld(n, SPLIT)
    lo = s_idx * chunk
    hi = min(lo + chunk, n) - Int32(1)
    @inbounds es = exp_sum[1]
    s = 0.0f0
    for i in lo:hi
        @inbounds score = @fastmath(exp(dot_product[i + Int32(1)])) / es
        @inbounds s += score * value[i * d + j0 + Int32(1)]
    end
    JACC.@atomic :monotonic output[j0 + Int32(1)] += s
    return nothing
end

@inline zero_kernel(i, a) = (@inbounds a[i] = 0.0f0; nothing)

function step!(impl, key, value, query, dot_product, score, exp_sum, output, n, d)
    JACC.parallel_for(range = 1, f = zero_kernel, args = (exp_sum,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(n), f = kernel1, args = (key, query, dot_product, exp_sum, d),
                      sync = false, threads = 256, shmem_size = 0)
    if impl == 0
        JACC.parallel_for(range = Int(n), f = kernel2, args = (exp_sum, dot_product, score),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = Int(d), f = kernel3, args = (score, value, output, n, d),
                          sync = false, threads = 256, shmem_size = 0)
    else
        JACC.parallel_for(range = Int(d), f = zero_kernel, args = (output,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(d) * Int(SPLIT), f = kernel2_fused, args = (exp_sum, dot_product, value, output, n, d),
                          sync = false, threads = 256, shmem_size = 0)
    end
end

function attention_host(key, value, query, n, d)
    dot_product = zeros(Float32, n)
    score = zeros(Float32, n)
    output = zeros(Float32, d)
    for i in 0:n-1
        s = 0.0f0
        for j in 0:d-1
            s += key[i * d + j + 1] * query[j + 1]
        end
        dot_product[i + 1] = s
    end
    s = 0.0f0
    for i in 1:n
        s += exp(dot_product[i])
    end
    for i in 1:n
        score[i] = exp(dot_product[i]) / s
    end
    for j in 0:d-1
        t = 0.0f0
        for i in 0:n-1
            t += score[i + 1] * value[i * d + j + 1]
        end
        output[j + 1] = t
    end
    return output
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <rows> <columns> <implementation> <repeat>")
        println("implementation 0: naive")
        println("implementation 1: fused kernels with block reduce")
        println("implementation 2: fused kernels with warp reduce")
        println("implementation 3: fused kernels with mixed reduce")
        exit(1)
    end
    n, d, impl, r = parse.(Int, args)
    kv_size = d * n

    key = Vector{Float32}(undef, kv_size)
    value = Vector{Float32}(undef, kv_size)
    query = Vector{Float32}(undef, d)
    gen = MT19937(19937)
    for i in 0:kv_size-1
        key[i + 1] = uniform_float(gen, -0.01f0, 0.01f0)
        value[i + 1] = uniform_float(gen, -0.01f0, 0.01f0)
        query[i % d + 1] = uniform_float(gen, -0.01f0, 0.01f0)
    end

    hout = attention_host(key, value, query, n, d)

    d_key, d_value, d_query = JACC.array(key), JACC.array(value), JACC.array(query)
    d_dot = JACC.zeros(Float32, n)
    d_score = JACC.zeros(Float32, n)
    d_exp_sum = JACC.zeros(Float32, 1)
    d_out = JACC.zeros(Float32, d)
    n32, d32 = Int32(n), Int32(d)

    step!(impl, d_key, d_value, d_query, d_dot, d_score, d_exp_sum, d_out, n32, d32)  # warmup (JIT)
    t = elapsed_ns() do
        for _ in 1:r
            step!(impl, d_key, d_value, d_query, d_dot, d_score, d_exp_sum, d_out, n32, d32)
        end
    end
    @printf("Average execution time of kernels %f (ms)\n", Float32(t) * 1.0f-6 / r)

    dout = Array(d_out)
    ok = true
    for i in 1:d
        if abs(hout[i] - dout[i]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
