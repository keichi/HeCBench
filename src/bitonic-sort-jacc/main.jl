# bitonic-sort: bitonic sort of 2^n random ints.
# Ported from bitonic-sort-cuda. Usage: julia --project=../jacc-common main.jl <n> <seed>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA version runs one launch per stage while the partner distance j is
# at least the block size (256), then fuses the remaining stages of each k in
# one shared-memory kernel with __syncthreads between stages. JACC has no
# block-shared memory, so this port fuses stages in registers instead: one
# launch runs R consecutive stages (j, j/2, ..., j/2^(R-1), R <= 4) of the
# same k, each work item holding the 2^R elements those stages exchange among
# themselves. This works for any j, so a sort of 2^n elements takes
# sum(ceil(m/4), m = 1..n) launches instead of the original's mix.
@inline function cmpx(v::NTuple{L,Int32}, st, inc) where {L}
    # partner of l is l xor st; the lower index gets min when increasing
    ntuple(Val(L)) do l
        a = v[l]
        b = v[((l - 1) ⊻ st) + 1]
        lower = ((l - 1) & st) == 0
        lower == inc ? min(a, b) : max(a, b)
    end
end

@inline function bitonic_merge(i, a, lo::Int64, k::Int64, ::Val{R}) where {R}
    p = Int64(i - 1)
    # insert R zero bits at bit lo of p: the item's elements are base | (l << lo)
    base = ((p >> lo) << (lo + R)) | (p & ((Int64(1) << lo) - 1))
    inc = (base & k) == 0
    v = ntuple(l -> (@inbounds a[base | (Int64(l - 1) << lo) + 1]), Val(1 << R))
    Base.Cartesian.@nexprs 4 s -> (s <= R && (v = cmpx(v, 1 << (R - s), inc)))
    Base.Cartesian.@nexprs 16 l -> (l <= (1 << R) && (@inbounds a[base | (Int64(l - 1) << lo) + 1] = v[l]))
    return nothing
end

function sort_stages!(d, n)
    size = Int64(1) << n
    for m in 1:n
        k = Int64(1) << m
        jlog = m - 1  # log2 of the first partner distance k/2
        while jlog >= 0
            R = min(4, jlog + 1)
            lo = jlog - R + 1
            JACC.parallel_for(range = Int(size >> R), f = bitonic_merge,
                              args = (d, Int64(lo), k, Val(R)), sync = false,
                              threads = 256, shmem_size = 0)
            jlog -= R
        end
    end
end

function parallel_bitonic_sort!(input, n)
    d_input = JACC.array(input)
    t = elapsed_ns(() -> sort_stages!(d_input, n))
    @printf("Total kernel execution time: %f (ms)\n", t * 1.0f-6)
    copyto!(input, Array(d_input))
end

function usage(prog, exponent)
    print(" Incorrect parameters\n")
    print(" Usage: ", prog, " n k \n\n")
    print(" n: Integer exponent presenting the size of the input array. ",
          "The number of element in\n")
    print("    the array must be power of 2 (e.g., 1, 2, 4, ...). Please ",
          "enter the corresponding\n")
    print("    exponent between 0 and ", exponent - 1, ".\n")
    print(" k: Seed used to generate a random sequence.\n")
end

function main(args)
    exp_max = 62
    local n, seed
    try
        n = parse(Int, args[1])
        if n < 0 || n >= exp_max
            usage(PROGRAM_FILE, exp_max)
            exit(255)
        end
        seed = parse(Int, args[2])
    catch
        usage(PROGRAM_FILE, exp_max)
        exit(255)
    end
    size = Int64(1) << n
    print("\nArray size: ", size, ", seed: ", seed, "\n")

    g = CRand(seed)
    data_gpu = Vector{Int32}(undef, size)
    for i in 1:size
        data_gpu[i] = crand(g) % Int32(1000)
    end
    data_cpu = copy(data_gpu)

    # JIT warm-up of every fused-stage variant on a small scratch array
    w = JACC.array(Int32.(collect(16:-1:1)))
    sort_stages!(w, 4)
    @assert issorted(Array(w))

    print("Bitonic sort (parallel)..\n")
    parallel_bitonic_sort!(data_gpu, n)

    print("Reference sort (std::sort)..\n")
    sort!(data_cpu)

    println(data_gpu == data_cpu ? "PASS" : "FAIL")
end

main(ARGS)
