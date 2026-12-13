# scatter: scatter-reduce (mul, div, sum, min, max) of N elements into N/2
# outputs with atomics, for Int32, Int64, Float32 and Float64.
# Ported from scatter-cuda. Usage: julia --project=../jacc-common main.jl N REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct SUM end
struct MUL end
struct DIV end
struct MIN end
struct MAX end

# CAS-loop ops for the 3-argument @atomic: (old, val) -> new, as the
# original's OP(val, old).
struct MulOp end
(::MulOp)(old, val) = old * val
struct DivOp end
(::DivOp)(old::T, val::T) where {T<:Integer} = old ÷ val  # C truncation
(::DivOp)(old::T, val::T) where {T<:AbstractFloat} = old / val

init(::Type{T}, ::Union{MUL,DIV}) where {T} = one(T)
init(::Type{T}, ::MIN) where {T<:Integer} = typemax(T)
init(::Type{T}, ::MIN) where {T<:AbstractFloat} = floatmax(T)
init(::Type{T}, ::MAX) where {T<:Integer} = typemin(T)
init(::Type{T}, ::MAX) where {T<:AbstractFloat} = -floatmax(T)
init(::Type{T}, ::SUM) where {T} = zero(T)

update(v, n, ::SUM) = v + n
update(v, n, ::MUL) = MulOp()(v, n)
update(v, n, ::DIV) = DivOp()(v, n)
update(v, n, ::MIN) = n < v ? n : v
update(v, n, ::MAX) = n > v ? n : v

@inline atomic_write!(a, j, v, ::SUM) = (@inbounds JACC.@atomic :monotonic a[j] += v; nothing)
@inline atomic_write!(a, j, v, ::MUL) = (@inbounds JACC.@atomic :monotonic a[j] MulOp() v; nothing)
@inline atomic_write!(a, j, v, ::DIV) = (@inbounds JACC.@atomic :monotonic a[j] DivOp() v; nothing)
@inline atomic_write!(a, j, v, ::MIN) = (@inbounds JACC.@atomic :monotonic a[j] min v; nothing)
@inline atomic_write!(a, j, v, ::MAX) = (@inbounds JACC.@atomic :monotonic a[j] max v; nothing)

@inline function scatter_kernel(i, src, idxs, out, E::Int32, K::Int32, N::Int32, op)
    thread_idx = (i - 1) % Int32
    b = thread_idx ÷ (E * K)
    k = thread_idx % K
    # 1-D index tensor with stride 1: IndexToOffset is the identity
    @inbounds idx = idxs[thread_idx + 1]
    atomic_write!(out, Int64(b * N * K) + idx * K + k + 1, src[thread_idx + 1], op)
    return nothing
end

function scatter(::Type{T}, op, num_elems::Int64, repeat::Int) where {T}
    out_size = num_elems ÷ 2
    h_idx = Vector{Int64}(undef, num_elems)
    h_src = Vector{T}(undef, num_elems)
    g = CRand(123)
    for i in 1:num_elems
        h_idx[i] = crand(g) % out_size
        h_src[i] = crand(g) % 2 != 0 ? T(1) : T(-1)
    end

    d_src = JACC.array(h_src)
    d_idx = JACC.array(h_idx)
    d_out = JACC.array(T, out_size)

    B = Int32(1)
    E = Int32(num_elems)
    K = Int32(num_elems ÷ (B * E))
    N = Int32(num_elems ÷ 2)

    h_out = fill(init(T, op), out_size)
    h_ref = copy(h_out)

    launch() = JACC.parallel_for(range = num_elems, f = scatter_kernel,
        args = (d_src, d_idx, d_out, E, K, N, op), sync = false, shmem_size = 0)

    copyto!(d_out, h_out)
    launch()  # untimed JIT warm-up
    JACC.synchronize()

    time = 0
    for _ in 1:repeat
        copyto!(d_out, h_out)
        time += Int(elapsed_ns(launch))
    end
    @printf("Average execution time of kernel: %f (us)\n", Float32(time * 1.0f-3) / repeat)

    copyto!(h_out, d_out)

    for i in 1:num_elems
        h_ref[h_idx[i] + 1] = update(h_ref[h_idx[i] + 1], h_src[i], op)
    end

    ok = true
    for i in 1:out_size
        if Float64(h_out[i]) - Float64(h_ref[i]) > 1e-3
            ok = false
            break
        end
    end
    @printf("%s\n\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num_elements = parse(Int64, args[1])
    repeat = parse(Int, args[2])
    for (T, name) in ((Int32, "INT32"), (Int64, "INT64"), (Float32, "FP32"), (Float64, "FP64"))
        @printf("%s scatter (mul, div, sum, min, max)\n", name)
        for op in (MUL(), DIV(), SUM(), MIN(), MAX())
            scatter(T, op, num_elements, repeat)
        end
    end
end

main(ARGS)
