# maxFlops: peak add/mul/madd/mul-madd throughput with 1, 2, 4 and 8 independent chains.
# Ported from maxFlops-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256

# initial chain values (float literals, as the original; promoted for double)
@inline function init_add(d)
    s = d; s2 = 10.0f0 - s
    return (s, s2, 9.0f0 - s, 9.0f0 - s2, 8.0f0 - s, 8.0f0 - s2, 7.0f0 - s, 7.0f0 - s2)
end
@inline function init_mul(d)
    s = d - d + 0.999f0
    return (s, s - 0.0001f0, s - 0.0002f0, s - 0.0003f0, s - 0.0004f0, s - 0.0005f0, s - 0.0006f0, s - 0.0007f0)
end

@inline op_add(s, v1, v2) = v1 - s
@inline op_mul(s, v1, v2) = s * s * v1
@inline op_madd(s, v1, v2) = muladd(-s, v2, v1)            # v1 - s*v2, contracted by nvcc
@inline op_mulmadd(s, v1, v2) = muladd(-v2, s, v1) * s      # (v1 - v2*s)*s

const COMBINE = Dict(1 => :(s_1), 2 => :(s_1 + s_2), 4 => :((s_1 + s_2) + (s_3 + s_4)),
                     8 => :(((s_1 + s_2) + (s_3 + s_4)) + ((s_5 + s_6) + (s_7 + s_8))))

# (name, init, op, ops per loop iteration for 1, 2, 4, 8 chains)
const KINDS = (("Add", :init_add, :op_add, (240, 120, 60, 30)),
               ("Mul", :init_mul, :op_mul, (200, 100, 50, 25)),
               ("MAdd", :init_add, :op_madd, (240, 120, 60, 30)),
               ("MulMAdd", :init_add, :op_mulmadd, (160, 80, 40, 20)))

for (kind, init, op, reps) in KINDS, (K, R) in zip((1, 2, 4, 8), reps)
    @eval @inline function $(Symbol(kind, K))(i, data, nIters, v1, v2)
        @inbounds t = $init(data[i])
        @nexprs $K k -> s_k = t[k]
        for _ in Int32(1):nIters
            @nexprs $R _ -> begin
                @nexprs $K k -> s_k = $op(s_k, v1, v2)
            end
        end
        @inbounds data[i] = $(COMBINE[K])
        return nothing
    end
end

launch(k, d, repeat, v1, v2) =
    JACC.parallel_for(range = length(d), f = k, args = (d, repeat, v1, v2),
                      threads = BLOCK_SIZE, sync = false, shmem_size = 0)

function test(::Type{T}, repeat, numFloats) where {T}
    hostMem = Vector{T}(undef, numFloats)
    ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), 123)
    for j in 0:(numFloats ÷ 2 - 1)
        hostMem[j + 1] = hostMem[numFloats - j] = T(ccall((:drand48, "libc.so.6"), Cdouble, ()) * 10.0)
    end

    deviceMem = JACC.zeros(T, numFloats)

    for (kind, args) in (("Add", (T(10.0), zero(T))), ("Mul", (T(1.01), zero(T))),
                         ("MAdd", (T(10.0), T(0.9899))), ("MulMAdd", (T(3.75), T(0.355))))
        kernels = [getfield(@__MODULE__, Symbol(kind, K)) for K in (1, 2, 4, 8)]
        # warmup (the first round also compiles)
        for _ in 1:4
            for k in kernels
                launch(k, deviceMem, repeat, args...)
            end
            JACC.synchronize()
        end
        for (K, k) in zip((1, 2, 4, 8), kernels)
            copyto!(deviceMem, hostMem)
            t = elapsed_ns(() -> launch(k, deviceMem, repeat, args...))
            @printf("kernel execution time (%s%d): %f (s)\n", kind, K, t * 1.0f-9)
        end
    end
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int32, args[1])
    numFloats = 2 * 1024 * 1024

    println("=== Single-precision floating-point kernels ===")
    test(Float32, repeat, numFloats)
    println("=== Double-precision floating-point kernels ===")
    test(Float64, repeat, numFloats)
end

main(ARGS)
