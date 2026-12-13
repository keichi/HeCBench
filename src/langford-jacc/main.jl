# langford: count planar Langford sequences PL(2, n) by depth-first search, the search
# tree split over 16384 work items by a hash at depth k_limit; solutions are appended
# through an atomic counter and deduplicated by a host sort.
# Ported from langford-cuda (same as -omp). No arguments.
# The per-thread __shared__ scratch (availability, open, stack, positions) becomes global
# arrays interleaved by work item; a stack push (k, m, d, num_open) is packed in one Int32.
# Launched in workgroups of 4 as the original. The verdict is "MATCHES"/"MISMATCHES
# previously published result" (the checker shows "-").
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kMaxN = 31
const kLimit = Int64(100000000)
const kThreadsPerBlock = 4
const kNumLogicalThreads = 16383
const NT = Int32(cld(kNumLogicalThreads, kThreadsPerBlock) * kThreadsPerBlock)

@inline pack(k, m, d, no) = (Int32(k) & Int32(0xff)) | ((Int32(m) & Int32(0xff)) << 8) |
                            ((Int32(d) & Int32(0xff)) << 16) | (Int32(no) << 24)
@inline unpack(x::Int32) = (x % Int8, (x >> 8) % Int8, (x >> 16) % Int8, (x >> 24) % Int8)

@inline function dfs_gpu(gi, p_result, availability, open, stack, pos, ::Val{n}) where {n}
    two_n = Int32(2n)
    msb = Int64(1) << (n - 1)
    nn1 = Int64(1) << (2n - 1)
    kAlignedCnt = (n + 7) ÷ 8
    k_limit = Int32(n > 19 ? (8 + n ÷ 3) : (n - 5))
    t = (gi - 1) % Int32
    logical_thread_index = t
    o = Int32(1)
    # element j (0-based) of this work item's array a
    A(j) = j * NT + t + o
    @inbounds begin
        availability[A(Int32(0))] = (msb | (msb - 1)) % Int32
        open[A(Int32(0))] = 0
        open[A(Int32(1))] = 0
        top = Int32(0)
        stack[A(top)] = pack(0, -1, 0, 0); top += o
        while top != 0
            top -= o
            k8, m, d, num_open = unpack(stack[A(top)])
            k = Int32(k8)
            ob = 2k + Int32(2)
            o0 = open[A(ob - Int32(2))]
            o1 = open[A(ob - Int32(1))]
            avail = availability[A(k)]
            if m >= 0
                pos[A(Int32(m))] = k
                avail ⊻= Int32(1) << (m & 31)
                if d != 0
                    o1 &= o1 - 1
                else
                    o0 &= o0 - 1
                end
            else
                if d != 0
                    o1 |= nn1 >> k
                else
                    o0 |= nn1 >> k
                end
                num_open += Int8(1)
            end
            open[A(ob)] = o0
            open[A(ob + o)] = o1
            k += o
            availability[A(k)] = avail
            if k == two_n
                cnt = (JACC.@atomic :monotonic p_result[1] += Int64(1)) - Int64(1)
                if cnt < kLimit
                    for w in 0:kAlignedCnt - 1
                        word = UInt64(0)
                        for b in 0:7
                            j = 8w + b
                            if j < n
                                word |= UInt64(pos[A(Int32(j))] % UInt8) << (8b)
                            end
                        end
                        p_result[2 + kAlignedCnt * cnt + w] = reinterpret(Int64, word)
                    end
                end
            else
                if kNumLogicalThreads > 1 && k == k_limit &&
                   reinterpret(UInt64, Int64(131071) * (o1 - o0) + Int64(avail)) % UInt64(kNumLogicalThreads) !=
                   logical_thread_index % UInt64
                    continue
                end
                offset = k - two_n - Int32(2)
                for dd in Int32(0):Int32(1)
                    od = dd == 0 ? o0 : o1
                    if od != 0
                        mm = (offset + Int32(trailing_zeros(od) + 1)) % Int8
                        if (mm % UInt32) < UInt32(n) && ((avail >> (mm & 31)) & 1) != 0
                            if mm != 0 || k <= n
                                stack[A(top)] = pack(k, mm, dd, num_open); top += o
                            end
                        end
                    end
                end
                if num_open < n
                    stack[A(top)] = pack(k, -1, 1, num_open); top += o
                    stack[A(top)] = pack(k, -1, 0, num_open); top += o
                end
            end
        end
    end
    return nothing
end

function run_gpu_d(::Val{n}, results_device, scratch) where {n}
    kAlignedCnt = (n + 7) ÷ 8
    availability, open, stack, pos = scratch
    launch() = JACC.parallel_for(range = Int(NT), f = dfs_gpu,
                                 args = (results_device, availability, open, stack, pos, Val(n)),
                                 sync = false, threads = kThreadsPerBlock, shmem_size = 0)
    # untimed JIT warm-up (a full search; the counter is reset after it)
    fill!(view(results_device, 1:1), 0)
    launch()
    fill!(view(results_device, 1:1), 0)
    t = elapsed_ns(launch)
    @printf("Kernel execution time:  %g (s)\n", t * 1.0f-9)

    count = Array(view(results_device, 1:1))[1]
    if count >= kLimit
        println("Result for n = $n will be bogus because GPU  exceeded $kLimit solutions.")
    end
    count = min(count, kLimit)
    host = Array(view(results_device, 1:1 + count * kAlignedCnt))
    bytes = reinterpret(Int8, host[2:end])
    return [ntuple(j -> bytes[8kAlignedCnt * i + j], n) for i in 0:count - 1]
end

function unique_count(results)
    total = length(results)
    sort!(results)
    unique = total
    for i in 2:total
        results[i] == results[i - 1] && (unique -= 1)
    end
    return unique
end

unixtime() = round(Int64, time() * 1000, RoundDown)

function run_gpu(::Val{n}, known_results, results_device, scratch) where {n}
    print("\n------\n")
    println(unixtime(), " Computing PL(2, ", n, ")")
    if n > kMaxN
        println(unixtime(), " Sorry, n = ", n, " exceeds the max allowed ", kMaxN)
        return
    end
    final_results = run_gpu_d(Val(n), results_device, scratch)
    total = unique_count(final_results)
    print(unixtime(), " Result ", total, " for n = ", n)
    if n < 0 || n >= 64 || known_results[n + 1] == -1
        print(" is NEW")
    elseif known_results[n + 1] == total
        print(" MATCHES previously published result")
    else
        print(" MISMATCHES previously published result ", known_results[n + 1])
    end
    print("\n------\n\n")
end

function main()
    known_results = zeros(Int64, 64)
    for i in 29:63
        (i % 4 == 3 || i % 4 == 0) && (known_results[i + 1] = -1)
    end
    for (i, v) in ((3, 1), (4, 0), (7, 0), (8, 4), (11, 16), (12, 40), (15, 194), (16, 274),
                   (19, 2384), (20, 4719), (23, 31856), (24, 62124), (27, 426502), (28, 817717))
        known_results[i + 1] = v
    end
    nmax = 15
    # like cudaMalloc((1 + kLimit * kAlignedCnt) * 8) per n; allocated once for the largest n
    results_device = JACC.array(Int64, 1 + Int(kLimit) * ((nmax + 7) ÷ 8))
    scratch = (JACC.array(Int32, (2nmax + 1) * Int(NT)), JACC.array(Int64, (4nmax + 2) * Int(NT)),
               JACC.array(Int32, 6nmax * Int(NT)), JACC.array(Int32, nmax * Int(NT)))
    for n in (7, 8, 11, 12, 15)
        run_gpu(Val(n), known_results, results_device, scratch)
    end
end

main()
