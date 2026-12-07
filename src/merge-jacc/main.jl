# merge: GPU merge path, merging two sorted arrays of several element types.
# Ported from merge-cuda. Usage: julia --project=../jacc-common main.jl <length of the arrays> <runs>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const PADDING = 1024

positive_infinity(::Type{T}) where {T <: AbstractFloat} = floatmax(T)
positive_infinity(::Type{T}) where {T <: Unsigned} = typemax(T)
negative_infinity(::Type{T}) where {T <: AbstractFloat} = floatmin(T)  # FLT_MIN / DBL_MIN, as the original
negative_infinity(::Type{T}) where {T <: Unsigned} = zero(T)

# 64 bits of pseudo-randomness from rand(), low word first
function rand64(::Type{T}, g) where {T}
    while true
        lo = reinterpret(UInt32, crand(g))
        rtn = sizeof(T) > 4 ? reinterpret(T, UInt64(reinterpret(UInt32, crand(g))) << 32 | lo) : reinterpret(T, lo)
        rtn < positive_infinity(T) && rtn > negative_infinity(T) && return rtn
    end
end

# The original runs two kernels: workloadDiagonals (one 32-thread block per
# global diagonal, cooperating through __shared__ flags) splits the merge
# path among 112 blocks, then mergeSinglePath stages 512-element windows of
# A and B in __shared__ memory, and each of its 128 threads binary-searches
# its diagonal in the window and merges 4 elements. Without block-shared
# memory, each work item here binary-searches its own diagonal (4 outputs
# per item) on the global merge path, in global memory, and merges 4
# elements from there: one launch, no diagonal partitioning. Ties take A
# first, as the original.
@inline function merge_path(t, A, A_length::Int32, B, B_length::Int32, C, C_length::Int32)
    d = ((t - 1) % Int32) << 2
    lo = max(Int32(0), d - B_length)
    hi = min(d, A_length)
    while lo < hi
        mid = (lo + hi) >> 1
        if @inbounds A[mid + 1] <= B[d - mid]  # A[mid] <= B[d - mid - 1], 0-based
            lo = mid + Int32(1)
        else
            hi = mid
        end
    end
    ai = lo
    bi = d - lo
    for k in Int32(0):Int32(3)
        d + k < C_length || break
        if bi >= B_length || (ai < A_length && @inbounds A[ai + 1] <= B[bi + 1])
            @inbounds C[d + k + 1] = A[ai + 1]
            ai += Int32(1)
        else
            @inbounds C[d + k + 1] = B[bi + 1]
            bi += Int32(1)
        end
    end
    return nothing
end

function merge_type(::Type{T}, g, size, runs, timing) where {T}
    hA = Vector{T}(undef, size + PADDING)
    hB = Vector{T}(undef, size + PADDING)
    dA = JACC.zeros(T, size + PADDING)
    dB = JACC.zeros(T, size + PADDING)
    dC = JACC.zeros(T, 2 * size + PADDING)
    errors = UInt32(0)
    total_time = 0.0
    n = Int32(size)
    for r in 1:runs
        for k in 1:size
            hA[k] = rand64(T, g)
            hB[k] = rand64(T, g)
        end
        hA[(size + 1):end] .= positive_infinity(T)
        hB[(size + 1):end] .= positive_infinity(T)
        sort!(hA)
        sort!(hB)
        copyto!(dA, hA)
        copyto!(dB, hB)
        total_time += elapsed_ns() do
            JACC.parallel_for(range = cld(2 * size, 4), f = merge_path, args = (dA, n, dB, n, dC, Int32(2 * size)),
                              sync = false, threads = 128, shmem_size = 0)
        end
        hC = Array(view(dC, 1:size))  # the original checks the first half only
        for i in 2:size
            errors += hC[i] < hC[i - 1]
        end
    end
    print("\terrors \t: ", errors, "\n")
    @printf("%s. ", errors != 0 ? "FAIL" : "PASS")
    if timing
        @printf("Average kernel execution time: %f (us).\n", Float32(total_time * 1.0f-3) / runs)
    else
        @printf("Warmup run\n")
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <length of the arrays> <runs>\n", PROGRAM_FILE)
        exit(1)
    end
    len = parse(Int, args[1])
    runs = parse(Int, args[2])
    g = CRand(1)  # the original never calls srand
    for (name, T) in (("uint32_t", UInt32), ("float", Float32), ("uint64_t", UInt64), ("double", Float64))
        for timing in (false, true)
            print(name, " ", len, " :\n")
            merge_type(T, g, len, runs, timing)
            @printf("\n")
        end
    end
end

main(ARGS)
