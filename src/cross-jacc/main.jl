# cross: row-wise cross product of two (nrows, 3) tensors, three kernel variants, FP32 and FP64.
# Ported from cross-omp (same as cross-cuda; CPU reference in cross-cuda/reference.h).
# Usage: julia --project=../jacc-common main.jl <number of rows in a 2D tensor> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# libstdc++ std::uniform_real_distribution<double>(a, b) driven by
# std::minstd_rand0: generate_canonical<double, 53> takes two draws.
function uniform_double(g::MinStdRand0, a::Float64, b::Float64)
    r = 2147483646.0
    s = Float64(g() - UInt32(1))
    s += Float64(g() - UInt32(1)) * r
    u = s / (r * r)
    u >= 1.0 && (u = prevfloat(1.0))
    return (b - a) * u + a
end
uniform_real(g, ::Type{Float32}) = uniform_float(g, -2.0f0, 2.0f0)
uniform_real(g, ::Type{Float64}) = uniform_double(g, -2.0, 2.0)

# One work item per row (the original's grid covers all rows, so its
# grid-stride loop runs once per thread). 0-based offsets as in the original.
@inline function cross_kernel(i, out, x1, x2, ostride::Int32, x1stride::Int32, x2stride::Int32)
    r = Int32(3) * ((i - 1) % Int32) + Int32(1)  # out_row / x1_row / x2_row
    @inbounds begin
        val0 = muladd(x1[r + Int32(1) * x1stride], x2[r + Int32(2) * x2stride],
                      -(x1[r + Int32(2) * x1stride] * x2[r + Int32(1) * x2stride]))
        val1 = muladd(x1[r + Int32(2) * x1stride], x2[r + Int32(0) * x2stride],
                      -(x1[r + Int32(0) * x1stride] * x2[r + Int32(2) * x2stride]))
        val2 = muladd(x1[r + Int32(0) * x1stride], x2[r + Int32(1) * x2stride],
                      -(x1[r + Int32(1) * x1stride] * x2[r + Int32(0) * x2stride]))
        out[r + Int32(0) * ostride] = val0
        out[r + Int32(1) * ostride] = val1
        out[r + Int32(2) * ostride] = val2
    end
    return nothing
end

@inline function cross2_kernel(i, out, x1, x2, ostride::Int32, x1stride::Int32, x2stride::Int32)
    r = Int32(3) * ((i - 1) % Int32) + Int32(1)
    @inbounds begin
        x1_c0 = x1[r + Int32(0) * x1stride]
        x1_c1 = x1[r + Int32(1) * x1stride]
        x1_c2 = x1[r + Int32(2) * x1stride]
        x2_c0 = x2[r + Int32(0) * x2stride]
        x2_c1 = x2[r + Int32(1) * x2stride]
        x2_c2 = x2[r + Int32(2) * x2stride]
        val0 = muladd(x1_c1, x2_c2, -(x1_c2 * x2_c1))
        val1 = muladd(x1_c2, x2_c0, -(x1_c0 * x2_c2))
        val2 = muladd(x1_c0, x2_c1, -(x1_c1 * x2_c0))
        out[r + Int32(0) * ostride] = val0
        out[r + Int32(1) * ostride] = val1
        out[r + Int32(2) * ostride] = val2
    end
    return nothing
end

@inline function cross3_kernel(i, out, x1, x2)
    r = Int32(3) * ((i - 1) % Int32) + Int32(1)
    @inbounds begin
        x1_c0 = x1[r]
        x1_c1 = x1[r + Int32(1)]
        x1_c2 = x1[r + Int32(2)]
        x2_c0 = x2[r]
        x2_c1 = x2[r + Int32(1)]
        x2_c2 = x2[r + Int32(2)]
        val0 = muladd(x1_c1, x2_c2, -(x1_c2 * x2_c1))
        val1 = muladd(x1_c2, x2_c0, -(x1_c0 * x2_c2))
        val2 = muladd(x1_c0, x2_c1, -(x1_c1 * x2_c0))
        out[r] = val0
        out[r + Int32(1)] = val1
        out[r + Int32(2)] = val2
    end
    return nothing
end

# Host cross product of contiguous 3-vectors, in double (reference.h).
function cross_reference(nrows, out::Vector{T}, x1, x2) where {T}
    for i in 0:(nrows - 1)
        a0 = Float64(x1[3i + 1]); a1 = Float64(x1[3i + 2]); a2 = Float64(x1[3i + 3])
        b0 = Float64(x2[3i + 1]); b1 = Float64(x2[3i + 2]); b2 = Float64(x2[3i + 3])
        out[3i + 1] = T(a1 * b2 - a2 * b1)
        out[3i + 2] = T(a2 * b0 - a0 * b2)
        out[3i + 3] = T(a0 * b1 - a1 * b0)
    end
end

function cross_matches_reference(got::Vector{T}, ref, n) where {T}
    tol = T === Float32 ? 1e-4 : 1e-10
    for i in 1:n
        abs(Float64(got[i]) - Float64(ref[i])) > tol && return false
    end
    return true
end

function eval_cross(::Type{T}, nrows::Int, repeat::Int) where {T}
    num_elems = nrows * 3
    a = Vector{T}(undef, num_elems)
    b = Vector{T}(undef, num_elems)

    g = MinStdRand0(123)
    for i in 1:num_elems
        a[i] = uniform_real(g, T)
        b[i] = uniform_real(g, T)
    end

    d_o = JACC.zeros(T, num_elems)
    d_a = JACC.array(a)
    d_b = JACC.array(b)
    one32 = Int32(1)

    k1() = JACC.parallel_for(range = nrows, f = cross_kernel, args = (d_o, d_a, d_b, one32, one32, one32),
                             threads = 256, shmem_size = 0, sync = false)
    k2() = JACC.parallel_for(range = nrows, f = cross2_kernel, args = (d_o, d_a, d_b, one32, one32, one32),
                             threads = 256, shmem_size = 0, sync = false)
    k3() = JACC.parallel_for(range = nrows, f = cross3_kernel, args = (d_o, d_a, d_b),
                             threads = 256, shmem_size = 0, sync = false)
    # JIT warm-up (the kernels overwrite d_o with the same values)
    k1(); k2(); k3()
    fill!(d_o, floatmax(T))  # so the checked cross1 run cannot pass on the warm-up's results

    t = elapsed_ns() do
        for _ in 1:repeat
            k1()
        end
    end
    @printf("Average execution time of cross1 kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    o = Array(d_o)

    t = elapsed_ns() do
        for _ in 1:repeat
            k2()
        end
    end
    @printf("Average execution time of cross2 kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    o2 = Array(d_o)

    t = elapsed_ns() do
        for _ in 1:repeat
            k3()
        end
    end
    @printf("Average execution time of cross3 kernel: %f (us)\n", (t * 1.0f-3) / repeat)
    o3 = Array(d_o)

    ref = Vector{T}(undef, num_elems)
    cross_reference(nrows, ref, a, b)
    ok = cross_matches_reference(o, ref, num_elems) &&
         cross_matches_reference(o2, ref, num_elems) &&
         cross_matches_reference(o3, ref, num_elems)
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of rows in a 2D tensor> <repeat>")
        exit(1)
    end
    nrows = parse(Int, args[1])
    repeat = parse(Int, args[2])

    println("=========== Data type is FP32 ==========")
    eval_cross(Float32, nrows, repeat)

    println("=========== Data type is FP64 ==========")
    eval_cross(Float64, nrows, repeat)
end

main(ARGS)
