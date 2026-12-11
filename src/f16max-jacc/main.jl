# f16max: element-wise maximum of two half / half2 arrays (sign of a - b selects).
# Ported from f16max-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_OF_BLOCKS = 1048576
const NUM_OF_THREADS = 256

const H2 = NTuple{2, VecElement{Float16}}  # half2: 32-bit loads/stores

# CUDA's __hsub + __byte_perm picks b's bits where the sign bit of a - b is set.
@inline half_max(a::Float16, b::Float16) = signbit(a - b) ? b : a
@inline half_max(a::H2, b::H2) =
    (VecElement(half_max(a[1].value, b[1].value)), VecElement(half_max(a[2].value, b[2].value)))

# grid-stride loop of the CUDA kernel: one work item per element
@inline function hmax_kernel(i, a, b, r)
    @inbounds r[i] = half_max(a[i], b[i])
    return nothing
end

function generate_input!(a::Vector{Float16}, g)
    for i in 1:2:length(a)
        a[i] = Float16(Float32(crand(g) % Int32(922021)))
        a[i + 1] = Float16(Float32(crand(g) % Int32(922021)))
    end
end

function verify(a, b, r, size, tol)
    for i in 1:2 * size
        x = max(Float32(a[i]), Float32(b[i]))  # fmaxf (inputs are never NaN)
        # NaN (inf - inf) compares false, as in the original
        if abs(Float32(r[i]) - x) > tol
            return false
        end
    end
    return true
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    size = NUM_OF_BLOCKS * NUM_OF_THREADS  # half2 elements

    a = Vector{Float16}(undef, 2 * size)
    b = Vector{Float16}(undef, 2 * size)
    r = Vector{Float16}(undef, 2 * size)

    g = CRand(123)
    generate_input!(a, g)
    d_a = JACC.array(a)
    generate_input!(b, g)
    d_b = JACC.array(b)
    d_r = JACC.array(Float16, 2 * size)

    d_a2, d_b2, d_r2 = reinterpret(H2, d_a), reinterpret(H2, d_b), reinterpret(H2, d_r)

    run2() = JACC.parallel_for(range = size, f = hmax_kernel, args = (d_a2, d_b2, d_r2),
                               threads = NUM_OF_THREADS, sync = false, shmem_size = 0)
    run1() = JACC.parallel_for(range = 2 * size, f = hmax_kernel, args = (d_a, d_b, d_r),
                               threads = NUM_OF_THREADS, sync = false, shmem_size = 0)

    for _ in 1:repeat
        run2()
    end
    JACC.synchronize()

    t = elapsed_ns() do
        for _ in 1:repeat
            run2()
        end
    end
    @printf("Average kernel execution time %f (us)\n", (Float32(t) * 1.0f-3) / repeat)

    copyto!(r, d_r)
    ok = verify(a, b, r, size, 1e-2)
    @printf("fp16_hmax2 %s\n", ok ? "PASS" : "FAIL")

    for _ in 1:repeat
        run1()
    end
    JACC.synchronize()

    t = elapsed_ns() do
        for _ in 1:repeat
            run1()
        end
    end
    @printf("Average kernel execution time %f (us)\n", (Float32(t) * 1.0f-3) / repeat)

    copyto!(r, d_r)
    ok = verify(a, b, r, size, 1e-3)
    @printf("fp16_hmax %s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
