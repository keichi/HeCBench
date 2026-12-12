import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# DC3 suffix array (from sa-cuda). Library calls:
#   thrust::sort_by_key(keys, values) -> stable sortperm(keys) + gather of the values
#     (the sorted keys are never read afterwards, so they are not permuted)
#   thrust::exclusive_scan -> accumulate!(+) into a shifted view of a second buffer

const MAX_ALPHA = 26
const BLOCK_SIZE = 256

# 0-based values as in the original, +1 at the array accesses
@inline leq(a1, a2, b1, b2) = a1 < b1 || (a1 == b1 && a2 <= b2)
@inline leq2(a1, a2, a3, b1, b2, b3) = a1 < b1 || (a1 == b1 && leq(a2, a3, b2, b3))

@inline init_s12(i, s12) = (index = Int32(i - 1); s12[i] = index + index ÷ Int32(2) + Int32(1); nothing)

@inline keybits(i, SA12, s12, s, k) = (SA12[i] = s[s12[i] + k + 1]; nothing)

@inline function init_scan(i, s, SA12, scan)
    a = SA12[i]; b = SA12[i+1]
    scan[i] = (s[a+1] == s[b+1] && s[a+2] == s[b+2] && s[a+3] == s[b+3]) ? Int32(0) : Int32(1)
    return nothing
end

@inline function set_suffix_rank(i, s12, SA12, scan, n0)
    v = SA12[i]
    s12[v ÷ Int32(3) + ((v % Int32(3)) - Int32(1)) * n0 + 1] = scan[i] + Int32(1)
    return nothing
end

@inline store_unique_ranks(i, s12, SA12) = (s12[SA12[i]+1] = Int32(i); nothing)

@inline compute_sa_from_unique_rank(i, s12, SA12) = (SA12[s12[i]] = Int32(i - 1); nothing)

@inline init_scan2(i, SA12, scan, n0) = (scan[i] = SA12[i] < n0 ? Int32(1) : Int32(0); nothing)

@inline function set_s0(i, s0, SA12, scan, n0)
    if SA12[i] < n0
        s0[scan[i]+1] = Int32(3) * SA12[i]
    end
    return nothing
end

@inline function merge_suffixes(ii, SA0, SA12, SA, s, s12, n0, n02, n)
    index = Int32(ii - 1)
    flag = Int32(0)
    if n != n0 + n02
        flag = Int32(1)
        index == n0 && return nothing
    end
    if index < n0
        i = SA0[index+1]
        left = n0
        right = n0 + n02
        while left < right
            mid = (left + right) ÷ Int32(2)
            if SA12[mid-n0+1] < n0
                j = SA12[mid-n0+1] * Int32(3) + Int32(1)
                if leq(s[j+1], s12[(j + Int32(1)) ÷ Int32(3) + ((j + Int32(1)) % Int32(3) - Int32(1)) * n0 + 1],
                       s[i+1], s12[i÷Int32(3)+1])
                    left = mid + Int32(1)
                else
                    right = mid
                end
            else
                j = (SA12[mid-n0+1] - n0) * Int32(3) + Int32(2)
                if leq2(s[j+1], s[j+2], s12[(j + Int32(2)) ÷ Int32(3) + ((j + Int32(2)) % Int32(3) - Int32(1)) * n0 + 1],
                        s[i+1], s[i+2], s12[i÷Int32(3)+n0+1])
                    left = mid + Int32(1)
                else
                    right = mid
                end
            end
        end
        SA[index+left-n0-flag+1] = i
    else
        if SA12[index-n0+1] < n0
            i = SA12[index-n0+1] * Int32(3) + Int32(1)
            left = Int32(0)
            right = n0
            while left < right
                mid = (left + right) ÷ Int32(2)
                m = SA0[mid+1]
                if leq(s[m+1], s12[m÷Int32(3)+1], s[i+1],
                       s12[(i + Int32(1)) ÷ Int32(3) + ((i + Int32(1)) % Int32(3) - Int32(1)) * n0 + 1])
                    left = mid + Int32(1)
                else
                    right = mid
                end
            end
            SA[index-n0+left-flag+1] = i
        else
            i = (SA12[index-n0+1] - n0) * Int32(3) + Int32(2)
            left = Int32(0)
            right = n0
            while left < right
                mid = (left + right) ÷ Int32(2)
                m = SA0[mid+1]
                if leq2(s[m+1], s[m+2], s12[m÷Int32(3)+n0+1],
                        s[i+1], s[i+2], s12[(i + Int32(2)) ÷ Int32(3) + ((i + Int32(2)) % Int32(3) - Int32(1)) * n0 + 1])
                    left = mid + Int32(1)
                else
                    right = mid
                end
            end
            SA[index-n0+left-flag+1] = i
        end
    end
    return nothing
end

# thrust::sort_by_key(keys[1:len], vals[1:len]): only the permuted values are used
function sort_values_by_key!(keys, vals, len)
    p = sortperm(view(keys, 1:len))
    sorted = view(vals, 1:len)[p]
    copyto!(vals, 1, sorted, 1, len)
    return nothing
end

# thrust::exclusive_scan of src[1:len] into dst[1:len]
function exclusive_scan!(dst, src, len)
    fill!(view(dst, 1:1), Int32(0))
    len > 1 && accumulate!(+, view(dst, 2:len), view(src, 1:len-1))
    return nothing
end

function suffix_array(s, SA, n::Int32, K::Int32)
    n0 = (n + Int32(2)) ÷ Int32(3)
    n2 = n ÷ Int32(3)
    n02 = n0 + n2

    d_s12 = JACC.zeros(Int32, n02 + 3)
    d_SA12 = JACC.zeros(Int32, n02 + 3)
    d_s0 = JACC.zeros(Int32, n0)
    d_SA0 = JACC.zeros(Int32, n0)
    d_scan = JACC.zeros(Int32, n02 + 3)
    d_scan2 = JACC.zeros(Int32, n02 + 3)

    JACC.parallel_for(range = n02, f = init_s12, args = (d_s12,), sync = false, shmem_size = 0)

    # radix sort - using SA12 to store keys
    for i in 2:-1:0
        JACC.parallel_for(range = n02, f = keybits, args = (d_SA12, d_s12, s, Int32(i)), sync = false, shmem_size = 0)
        sort_values_by_key!(d_SA12, d_s12, n02)
    end

    copyto!(d_SA12, d_s12)

    JACC.parallel_for(range = n02, f = init_scan, args = (s, d_SA12, d_scan), sync = false, shmem_size = 0)
    exclusive_scan!(d_scan2, d_scan, n02 + 1)
    JACC.parallel_for(range = n02, f = set_suffix_rank, args = (d_s12, d_SA12, d_scan2, n0), sync = false, shmem_size = 0)

    h = Vector{Int32}(undef, 1)
    copyto!(h, 1, d_scan2, n02 + 1, 1)
    max_rank = h[1]

    if max_rank < n02
        suffix_array(d_s12, d_SA12, n02, max_rank)
        JACC.parallel_for(range = n02, f = store_unique_ranks, args = (d_s12, d_SA12), sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = n02, f = compute_sa_from_unique_rank, args = (d_s12, d_SA12), sync = false, shmem_size = 0)
    end

    JACC.parallel_for(range = n02, f = init_scan2, args = (d_SA12, d_scan, n0), sync = false, shmem_size = 0)
    exclusive_scan!(d_scan2, d_scan, n02)
    JACC.parallel_for(range = n02, f = set_s0, args = (d_s0, d_SA12, d_scan2, n0), sync = false, shmem_size = 0)

    JACC.parallel_for(range = n0, f = keybits, args = (d_SA0, d_s0, s, Int32(0)), sync = false, shmem_size = 0)
    sort_values_by_key!(d_SA0, d_s0, n0)
    copyto!(d_SA0, d_s0)

    JACC.parallel_for(range = n0 + n02, f = merge_suffixes, args = (d_SA0, d_SA12, SA, s, d_s12, n0, n02, n),
                      sync = false, threads = BLOCK_SIZE, shmem_size = 0)
    return nothing
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <dataset> <dataset size> <repeat>\n", PROGRAM_FILE)
        @printf("size of dataset to evaluate (10 - 1000000)\n")
        return 1
    end
    filename = args[1]
    n = parse(Int32, args[2])
    repeat = parse(Int, args[3])

    if !isfile(filename)
        @printf("Failed to open file %s\n", filename)
        return 1
    end
    # fread of n bytes: a shorter file leaves the rest of the buffer unset (zero here)
    data = zeros(UInt8, n)
    open(filename) do f
        readbytes!(f, data, n)
    end

    h_inp = zeros(Int32, n + 3)
    h_SA = zeros(Int32, n + 3)
    for i in 1:n
        h_inp[i] = reinterpret(Int8, data[i])  # (int)char, char is signed
    end

    d_inp = JACC.array(Int32, n + 3)
    d_SA = JACC.array(Int32, n + 3)

    # JIT warm-up (untimed) on a scratch output
    copyto!(d_inp, h_inp)
    copyto!(d_SA, h_SA)
    suffix_array(d_inp, d_SA, n, Int32(MAX_ALPHA))
    JACC.synchronize()
    GC.gc()

    start = time_ns()
    for i in 1:repeat
        copyto!(d_inp, h_inp)
        copyto!(d_SA, h_SA)
        suffix_array(d_inp, d_SA, n, Int32(MAX_ALPHA))
        copyto!(h_SA, d_SA)
    end
    t = Float32((time_ns() - start) * 1e-9)
    @printf("Average suffix array construct time (input size = %d): %f (s)\n", n, t / repeat)

    sum = Int64(0)
    for i in 0:(n÷2-1)
        sum += (h_SA[2*i+1] + h_SA[2*i+2]) ÷ abs(h_SA[2*i+1] - h_SA[2*i+2])  # int arithmetic, then long
    end
    n % 2 == 1 && (sum -= h_SA[n])
    @printf("checksum = 0x%lx\n", sum)
    return 0
end

main(ARGS)
