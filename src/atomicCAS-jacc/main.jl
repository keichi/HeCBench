# atomicCAS: 64-bit atomic min, max and add built from compare-and-swap loops,
# for U64, S64 and F64. Ported from atomicCAS-cuda. Usage: julia main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_BLOCKS = 1024
const BLOCK_SIZE = 256

# As in the CUDA code, every result is kept as its 64-bit pattern in a
# UInt64 array and updated with a 64-bit atomicCAS. JACC exports no CAS:
# `JACC.@atomic a[i] op x` with this op stores `new` only when the element
# holds `cmp` and returns old => new, which is a compare-and-swap.
struct CompareSwap
    cmp::UInt64
end
@inline (c::CompareSwap)(old::UInt64, new::UInt64) = old == c.cmp ? new : old

@inline atomic_cas!(a, cmp::UInt64, new::UInt64) =
    (JACC.@atomic :monotonic a[1] CompareSwap(cmp) new).first

@inline bits(x) = reinterpret(UInt64, x)

@inline function atomic_min!(a, val::T) where {T}
    ret = JACC.@atomic :monotonic a[1]
    while val < reinterpret(T, ret)
        old = ret
        (ret = atomic_cas!(a, old, bits(val))) == old && break
    end
    return reinterpret(T, ret)
end

@inline function atomic_max!(a, val::T) where {T}
    ret = JACC.@atomic :monotonic a[1]
    while val > reinterpret(T, ret)
        old = ret
        (ret = atomic_cas!(a, old, bits(val))) == old && break
    end
    return reinterpret(T, ret)
end

# The CUDA atomic_add is a load, add, CAS, retry loop. A custom op in
# JACC.@atomic runs exactly that loop (Atomix's CAS loop); spelling it out
# with atomic_cas! nests two CAS loops and was 2x slower.
struct AddAs{T} end
@inline (::AddAs{T})(old::UInt64, v::UInt64) where {T} = bits(reinterpret(T, old) + reinterpret(T, v))  # wraps for integers, as in C

@inline atomic_add!(a, val::T) where {T} =
    reinterpret(T, (JACC.@atomic :monotonic a[1] AddAs{T}() bits(val)).first)

# `z` is zero(T): it only carries the element type
@inline atomicMinDerived(i, res, z) = (atomic_min!(res, oftype(z, i)); nothing)
@inline atomicMaxDerived(i, res, z) = (atomic_max!(res, oftype(z, i)); nothing)
@inline atomicAddDerived(i, res, z) = (atomic_add!(res, oftype(z, i)); nothing)

launch(kernel, d, z) = JACC.parallel_for(range = NUM_BLOCKS * BLOCK_SIZE, f = kernel, args = (d, z),
                                         sync = false, threads = BLOCK_SIZE, shmem_size = 0)

function test(kernel, op, res, k, d, repeat, ::Type{T}, name) where {T}
    launch(kernel, JACC.array([bits(res[k])]), zero(T))  # JIT warm-up on a scratch copy
    copyto!(d, [bits(res[k])])
    ns = elapsed_ns() do
        for _ in 1:repeat
            launch(kernel, d, zero(T))
        end
    end
    @printf("Atomic %s for data type %s | ", op, name)
    @printf("Average execution time: %f (s)\n", (Float32(ns) * 1.0f-9) / repeat)
    res[k] = reinterpret(T, Array(d)[1])
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    res_u64 = UInt64[typemax(UInt64), 0, 0]
    res_s64 = Int64[typemax(Int64), typemin(Int64), 0]
    res_f64 = Float64[floatmax(Float64), floatmin(Float64), 0]
    d = JACC.zeros(UInt64, 1)

    for (kernel, op, k, rep) in ((atomicMinDerived, "min", 1, repeat),
                                 (atomicMaxDerived, "max", 2, repeat),
                                 (atomicAddDerived, "add", 3, 1))  # the add kernels are slow
        test(kernel, op, res_u64, k, d, rep, UInt64, "U64")
        test(kernel, op, res_s64, k, d, rep, Int64, "S64")
        test(kernel, op, res_f64, k, d, rep, Float64, "F64")
    end

    bound = UInt64(NUM_BLOCKS * BLOCK_SIZE)
    sum = UInt64(0)
    for i in UInt32(1):UInt32(bound)
        sum += i
    end

    error = false
    if res_u64[1] != 1 || res_s64[1] != 1 || res_f64[1] != 1.0
        error = true
        @printf("atomic min results: %u %d %f\n", res_u64[1], res_s64[1], res_f64[1])
    end
    if res_u64[2] != bound || res_s64[2] != Int64(bound) || res_f64[2] != Float64(bound)
        error = true
        @printf("atomic max results: %u %d %f\n", res_u64[2], res_s64[2], res_f64[2])
    end
    if res_u64[3] != sum || res_s64[3] != Int64(sum) || res_f64[3] != Float64(sum)
        error = true
        @printf("atomic add results: %u %d %f\n", res_u64[3], res_s64[3], res_f64[3])
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
