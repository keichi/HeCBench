# bsearch: four variants of a binary search of many keys in a sorted array.
# Ported from bsearch-cuda. Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Real_t = Float32

# Results are size_t (UInt64) as in the original; indices are 0-based.
@inline function kernel_bs(i, acc_a, acc_z, acc_r, n::UInt64)
    @inbounds z = acc_z[i]
    low = UInt64(0)
    high = n
    while high - low > 1
        mid = low + (high - low) >> 1
        if z < @inbounds acc_a[mid + 1]
            high = mid
        else
            low = mid
        end
    end
    @inbounds acc_r[i] = low
    return nothing
end

@inline function top_bit(n::UInt64)
    nbits = UInt32(0)
    while n >> nbits != 0
        nbits += UInt32(1)
    end
    return UInt64(1) << (nbits - UInt32(1))
end

@inline function kernel_bs2(i, acc_a, acc_z, acc_r, n::UInt64)
    k = top_bit(n)
    @inbounds z = acc_z[i]
    idx = (@inbounds acc_a[k + 1]) <= z ? k : UInt64(0)
    while (k >>= 1) != 0
        r = idx | k
        if r < n && z >= @inbounds acc_a[r + 1]
            idx = r
        end
    end
    @inbounds acc_r[i] = idx
    return nothing
end

# bs4 differs from bs3 only in that thread 0 of each block computes k into
# __shared__ memory and the block synchronizes; without block-shared memory
# every work item computes k itself, so both run the same code here.
@inline function kernel_bs3(i, acc_a, acc_z, acc_r, n::UInt64)
    k = top_bit(n)
    @inbounds z = acc_z[i]
    idx = (@inbounds acc_a[k + 1]) <= z ? k : UInt64(0)
    while (k >>= 1) != 0
        r = idx | k
        w = r < n ? r : n
        if z >= @inbounds acc_a[w + 1]
            idx = r
        end
    end
    @inbounds acc_r[i] = idx
    return nothing
end

function bs(label, kernel, d_a, d_z, d_r, zSize, n, repeat)
    # JIT warm-up (the CUDA loop's first launch is cold, but has no JIT)
    JACC.parallel_for(range = zSize, f = kernel, args = (d_a, d_z, d_r, n), threads = 256, shmem_size = 0)
    time = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = zSize, f = kernel, args = (d_a, d_z, d_r, n),
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time (%s) %g (s)\n", label, Float32(time * 1.0f-9) / repeat)
end

# The original's verify() is behind -DDEBUG, which its Makefile leaves off:
# here it runs when the environment has VERIFY=yes.
function verify(a, z, r, aSize, msg)
    for i in eachindex(z)
        if !(r[i] + 1 < aSize && a[r[i] + 1] <= z[i] && z[i] < a[r[i] + 2])
            println(msg, ": incorrect result:")
            println("index = ", i - 1, " r[index] = ", r[i])
            # the original reads past the array here when r[i] + 1 >= aSize
            k = Int(r[i]) + 1
            @printf("%g <= %g < %g\n", get(a, k, NaN), z[i], get(a, k + 1, NaN))
            break
        end
    end
end

function main(args)
    if length(args) != 2
        println("Usage ./main <number of elements> <repeat>")
        exit(1)
    end
    numElem = parse(Int, args[1])
    repeat = parse(Int, args[2])

    g = CRand(2)
    aSize = numElem
    zSize = 2 * aSize
    N = aSize - 1
    a = Real_t[i for i in 0:(aSize - 1)]  # strictly ascending
    z = Real_t[crand(g) % N for _ in 1:zSize]  # lower = 0, upper = n-1

    d_a = JACC.array(a)
    d_z = JACC.array(z)
    d_r = JACC.zeros(UInt64, zSize)
    check = get(ENV, "VERIFY", "no") == "yes"
    for (label, kernel) in (("bs1", kernel_bs), ("bs2", kernel_bs2), ("bs3", kernel_bs3), ("bs4", kernel_bs3))
        bs(label, kernel, d_a, d_z, d_r, zSize, UInt64(N), repeat)
        check && verify(a, z, Array(d_r), aSize, label == "bs1" ? "bs" : label)
        check && fill!(d_r, 0xFFFFFFFF)
    end
end

main(ARGS)
