# bwt: Burrows-Wheeler transform by bitonic sort of all rotations.
# Ported from bwt-omp (bwt-cuda for main.cpp). Usage: julia --project=../jacc-common main.jl [N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline function generate_table_kernel(i, table, n::Int32)
    i0 = (i - 1) % Int32
    @inbounds table[i] = i0 < n ? i0 : Int32(-1)
    return nothing
end

@inline function compare_rotations(a::Int32, b::Int32, genome, n::Int32)
    a < 0 && return false
    b < 0 && return true
    for i in Int32(0):(n - Int32(1))
        @inbounds ga = genome[(a + i) % n + Int32(1)]
        @inbounds gb = genome[(b + i) % n + Int32(1)]
        if ga != gb
            return ga < gb
        end
    end
    return false
end

@inline function bitonic_sort_step_kernel(i, table, j::Int32, k::Int32, genome, n::Int32)
    i0 = (i - 1) % Int32
    ixj = i0 ⊻ j
    if ixj > i0
        f = (i0 & k) == 0
        @inbounds t1 = table[i0 + Int32(1)]
        @inbounds t2 = table[ixj + Int32(1)]
        if compare_rotations(f ? t2 : t1, f ? t1 : t2, genome, n)
            @inbounds table[i0 + Int32(1)] = t2
            @inbounds table[ixj + Int32(1)] = t1
        end
    end
    return nothing
end

@inline function reconstruct_sequence_kernel(i, table, sequence, transformed, n::Int32)
    @inbounds transformed[i] = sequence[(n + table[i] - Int32(1)) % n + Int32(1)]
    return nothing
end

# Returns the transform and the suffix array (table), as bwt_with_suffix_array.
function bwt_with_suffix_array(sequence::Vector{UInt8})
    n = Int32(length(sequence))
    # round the table size up to a power of 2 for bitonic sort
    table_size = n - Int32(1)
    table_size |= table_size >> 1
    table_size |= table_size >> 2
    table_size |= table_size >> 4
    table_size |= table_size >> 8
    table_size |= table_size >> 16
    table_size += Int32(1)

    d_table = JACC.zeros(Int32, Int(table_size))
    JACC.parallel_for(range = Int(table_size), f = generate_table_kernel, args = (d_table, n), sync = false, shmem_size = 0)
    d_sequence = JACC.array(sequence)
    k = Int32(2)
    while k <= table_size
        j = k >> 1
        while j > 0
            JACC.parallel_for(range = Int(table_size), f = bitonic_sort_step_kernel,
                              args = (d_table, j, k, d_sequence, n), sync = false, shmem_size = 0)
            j >>= 1
        end
        k <<= 1
    end
    d_transformed = JACC.zeros(UInt8, Int(n))
    JACC.parallel_for(range = Int(n), f = reconstruct_sequence_kernel,
                      args = (d_table, d_sequence, d_transformed, n), sync = false, shmem_size = 0)
    transformed = Array(d_transformed)
    table = Array(d_table)
    return transformed, table
end

bwt(sequence) = bwt_with_suffix_array(sequence)[1]

function bwt_cpu(sequence::Vector{UInt8})
    n = length(sequence)
    table = collect(0:(n - 1))
    # std::list::sort is a stable merge sort
    sort!(table; alg = MergeSort, lt = (a, b) -> begin
        for i in 0:(n - 1)
            ca = sequence[(a + i) % n + 1]
            cb = sequence[(b + i) % n + 1]
            if ca != cb
                return ca < cb
            end
        end
        return false
    end)
    return UInt8[sequence[(n + r - 1) % n + 1] for r in table]
end

function main(args)
    N = length(args) > 0 ? parse(Int, args[1]) : 1000000
    println("running a sample sequence of length ", N)

    # initialize the alphabet used in bioinformatics
    alphabet = b"ATCG"
    g = CRand(123)
    # The original appends ETX ('\0') and passes the char* as a std::string,
    # which stops at the '\0': both runs see the N letters only.
    sequence = UInt8[alphabet[crand(g) % 4 + 1] for _ in 1:N]

    # host run may take a while
    start = time_ns()
    cpu_seq = bwt_cpu(sequence)
    cpu_time = (time_ns() - start) ÷ 1_000_000

    bwt(sequence[1:min(N, 1024)])  # JIT warm-up on a short prefix

    # device run (allocation, transfers and sort, as in the original)
    start = time_ns()
    gpu_seq = bwt(sequence)
    gpu_time = (time_ns() - start) ÷ 1_000_000

    println("Host time: ", cpu_time, " ms")
    println("Device time: ", gpu_time, " ms")

    println(cpu_seq == gpu_seq ? "PASS" : "FAIL")
end

main(ARGS)
