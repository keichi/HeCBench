# vote: warp vote any/all microbenchmark. Ported from vote-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
# JACC has no warp votes: each item evaluates its warp's vote over the 32 lanes'
# inputs (lanes = consecutive items, warp w = items 32w+1..32w+32).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const VOTE_DATA_GROUP = 4
const WARP = Int32(32)

# __any_sync / __all_sync over the warp of item tx (0-based) on input[lane] != 0
@inline function warp_any(input, tx)
    base = (tx & ~(WARP - Int32(1)))
    r = false
    for l in Int32(1):WARP
        @inbounds r |= input[base + l] != 0
    end
    return r
end

@inline function warp_all(input, tx)
    base = (tx & ~(WARP - Int32(1)))
    r = true
    for l in Int32(1):WARP
        @inbounds r &= input[base + l] != 0
    end
    return r
end

@inline function vote_any_kernel1(i, input, result, repeat::Int32)
    tx = (i - 1) % Int32
    for _ in Int32(1):repeat
        @inbounds result[tx + 1] = UInt32(warp_any(input, tx))
    end
    return nothing
end

@inline function vote_all_kernel2(i, input, result, repeat::Int32)
    tx = (i - 1) % Int32
    for _ in Int32(1):repeat
        @inbounds result[tx + 1] = UInt32(warp_all(input, tx))
    end
    return nothing
end

# The predicate is tx >= warp_size*3/2, a function of the lane: the vote is
# evaluated in closed form over the warp's lanes (first and last lane).
@inline function vote_any_kernel3(i, info, warp_size::Int32, repeat::Int32)
    tx = (i - 1) % Int32
    th = (warp_size * Int32(3)) ÷ Int32(2)
    first = tx & ~(WARP - Int32(1))
    last = first + WARP - Int32(1)
    for _ in Int32(1):repeat
        o = tx * Int32(3)
        @inbounds info[o + 1] = last >= th   # any lane of the warp
        @inbounds info[o + 2] = tx >= th
        if first >= th                       # all lanes of the warp
            @inbounds info[o + 3] = true
        end
    end
    return nothing
end

function gen_vote_test_pattern!(p, size)
    for i in 0:size ÷ 4 - 1
        p[i + 1] = 0x00000000
    end
    for i in 2 * size ÷ 8:4 * size ÷ 8 - 1
        p[i + 1] = (i & 0x01) != 0 ? UInt32(i) : UInt32(0)
    end
    for i in 2 * size ÷ 4:3 * size ÷ 4 - 1
        p[i + 1] = (i & 0x01) != 0 ? UInt32(0) : UInt32(i)
    end
    for i in 3 * size ÷ 4:4 * size ÷ 4 - 1
        p[i + 1] = 0xffffffff
    end
end

function check_errors1(h, s, e, warp_size, vote_type)
    sum = Int32(0)
    for i in s:e - 1
        sum += h[i + 1] % Int32
    end
    if sum > 0
        @printf("\t<%s>[%d - %d] = ", vote_type, s, e - 1)
        for i in s:e - 1
            @printf("%d", h[i + 1] % Int32)
        end
        @printf("%d values FAILED\n", sum)
    end
    return Int(sum > 0)
end

function check_errors2(h, s, e, warp_size, vote_type)
    sum = Int32(0)
    for i in s:e - 1
        sum += h[i + 1] % Int32
    end
    if sum != warp_size
        @printf("\t<%s>[%d - %d] = ", vote_type, s, e - 1)
        for i in s:e - 1
            @printf("%d", h[i + 1] % Int32)
        end
        @printf(" - FAILED\n")
    end
    return Int(sum != warp_size)
end

function check_any1(h, ws)
    G = VOTE_DATA_GROUP
    ec = check_errors1(h, 0, G * ws ÷ 4, ws, "Vote.Any")
    ec += check_errors2(h, G * ws ÷ 4, 2 * G * ws ÷ 4, ws, "Vote.Any")
    ec += check_errors2(h, 2 * G * ws ÷ 4, 3 * G * ws ÷ 4, ws, "Vote.Any")
    ec += check_errors2(h, 3 * G * ws ÷ 4, 4 * G * ws ÷ 4, ws, "Vote.Any")
    print(ec == 0 ? "\tOK\n" : "\tERROR\n")
    return ec
end

function check_all2(h, ws)
    G = VOTE_DATA_GROUP
    ec = check_errors1(h, 0, G * ws ÷ 4, ws, "Vote.All")
    ec += check_errors1(h, G * ws ÷ 4, 2 * G * ws ÷ 4, ws, "Vote.All")
    ec += check_errors1(h, 2 * G * ws ÷ 4, 3 * G * ws ÷ 4, ws, "Vote.All")
    ec += check_errors2(h, 3 * G * ws ÷ 4, 4 * G * ws ÷ 4, ws, "Vote.All")
    print(ec == 0 ? "\tOK\n" : "\tERROR\n")
    return ec
end

function check_any3(hinfo, size)
    ec = 0
    for i in 0:size * 3 - 1
        r = i % 3
        expect = r == 0 ? i >= size : r == 1 ? i >= size * 3 ÷ 2 : i >= size * 2
        hinfo[i + 1] != expect && (ec += 1)
    end
    print(ec == 0 ? "\tOK\n" : "\tERROR\n")
    return ec
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int32, args[1])
    println(stderr, "vote-jacc: JACC has no warp vote instructions; this measures a 32-lane loop per item (kernels 1, 2) and a closed form that LLVM hoists out of the repeat loop (kernel 3) instead of __any_sync/__all_sync")
    warp_size = 32
    n = VOTE_DATA_GROUP * warp_size

    h_input = Vector{UInt32}(undef, n)
    h_result = Vector{UInt32}(undef, n)
    gen_vote_test_pattern!(h_input, n)
    d_input = JACC.array(h_input)
    d_result = JACC.array(UInt32, n)
    ec = zeros(Int, 3)

    launch(f, r, args) = JACC.parallel_for(range = r, f = f, args = args, threads = r, sync = false, shmem_size = 0)

    println("\tRunning <<Vote.Any>> kernel1 ...")
    launch(vote_any_kernel1, n, (d_input, d_result, repeat)); JACC.synchronize()
    t = elapsed_ns(() -> launch(vote_any_kernel1, n, (d_input, d_result, repeat)))
    @printf("\tkernel execution time: %f (s)\n", Float32(t * 1e-9))
    copyto!(h_result, d_result)
    ec[1] += check_any1(h_result, warp_size)

    println("\tRunning <<Vote.All>> kernel2 ...")
    launch(vote_all_kernel2, n, (d_input, d_result, repeat)); JACC.synchronize()
    t = elapsed_ns(() -> launch(vote_all_kernel2, n, (d_input, d_result, repeat)))
    @printf("\tkernel execution time: %f (s)\n", Float32(t * 1e-9))
    copyto!(h_result, d_result)
    ec[2] += check_all2(h_result, warp_size)

    m = warp_size * 3
    dinfo = JACC.zeros(Bool, m * 3)
    launch(vote_any_kernel3, m, (dinfo, Int32(warp_size), repeat)); JACC.synchronize()
    fill!(dinfo, false)
    println("\tRunning <<Vote.Any>> kernel3 ...")
    t = elapsed_ns(() -> launch(vote_any_kernel3, m, (dinfo, Int32(warp_size), repeat)))
    @printf("\tkernel execution time: %f (s)\n", Float32(t * 1e-9))
    hinfo = Array(dinfo)
    ec[3] = check_any3(hinfo, m)

    return all(==(0), ec) ? 0 : 1
end

exit(main(ARGS))
