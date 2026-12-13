# split: per-block radix sort (split by one bit at a time) of 512-key blocks.
# Ported from split-cuda. Usage: julia --project=../jacc-common main.jl <number of keys> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Same structure as CUDA: one THREADS-work-item group per block of
# 4*THREADS keys, nbits stable 1-bit splits in JACC.shared memory with
# JACC.sync_workgroup. Each split ranks the keys by an exclusive block scan of
# the per-item count of zero bits. CUDA's warp-synchronous warp scan
# (volatile shared memory, no __syncwarp) becomes a two-level scan with two
# barriers: each item sums its group of GRP totals, the last item of a group
# stores the group total, each item adds the totals of earlier groups.
# Shared layout (UInt32): [keys: 4*THREADS | item totals: THREADS | group totals].
const THREADS = Int32(128)
const GRP = Int32(8)
const NGRP = THREADS ÷ GRP
const TOT = Int32(4) * THREADS      # offsets (0-based) into the shared array
const GTOT = TOT + THREADS
const SHLEN = Int(GTOT + NGRP)

# Stands in for the template JACC.shared copies into shared memory: every
# entry is written before it is read, so a constant zero needs no global load.
struct ZeroTemplate <: AbstractVector{UInt32} end
Base.size(::ZeroTemplate) = (SHLEN,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = UInt32(0)

@inline function sort_kernel(i, keysIn, keysOut, tmpl, nbits::UInt32, startbit::UInt32)
    sh = shared_inline(tmpl)
    T = THREADS
    g = (i - 1) % Int32
    l = g % T                           # threadIdx.x
    base = (g - l) * Int32(4)           # first key of the block
    grp, lane = divrem(l, GRP)
    @inbounds begin
        k1 = keysIn[base + Int32(4) * l + Int32(1)]
        k2 = keysIn[base + Int32(4) * l + Int32(2)]
        k3 = keysIn[base + Int32(4) * l + Int32(3)]
        k4 = keysIn[base + Int32(4) * l + Int32(4)]
        for b in Int32(0):(nbits % Int32 - Int32(1))
            sft = (startbit + b % UInt32) & 0x1f
            p1 = ((k1 >> sft) & 0x1) ⊻ 0x1
            p2 = ((k2 >> sft) & 0x1) ⊻ 0x1
            p3 = ((k3 >> sft) & 0x1) ⊻ 0x1
            p4 = ((k4 >> sft) & 0x1) ⊻ 0x1
            s1 = p1 + p2
            s2 = s1 + p3
            tot = s2 + p4
            # exclusive block scan of tot
            sh[TOT + l + Int32(1)] = tot
            JACC.sync_workgroup()
            a1 = UInt32(0)
            for j in Int32(0):(GRP - Int32(2))
                v = sh[TOT + grp * GRP + j + Int32(1)]
                a1 += ifelse(j < lane, v, UInt32(0))
            end
            if lane == GRP - Int32(1)
                sh[GTOT + grp + Int32(1)] = a1 + tot
            end
            JACC.sync_workgroup()
            numtrue = UInt32(0)
            for j in Int32(0):(NGRP - Int32(1))
                v = sh[GTOT + j + Int32(1)]
                a1 += ifelse(j < grp, v, UInt32(0))
                numtrue += v
            end
            a2 = a1 + p1
            a3 = a1 + s1
            a4 = a1 + s2
            idx = UInt32(4) * (l % UInt32)
            r1 = p1 != 0 ? a1 : numtrue + idx - a1
            r2 = p2 != 0 ? a2 : numtrue + idx + UInt32(1) - a2
            r3 = p3 != 0 ? a3 : numtrue + idx + UInt32(2) - a3
            r4 = p4 != 0 ? a4 : numtrue + idx + UInt32(3) - a4
            # strided across 4 T-regions as in CUDA: rank r at (r & 3)*T + (r >> 2)
            sh[(r1 & 0x3) % Int32 * T + (r1 >> 2) % Int32 + Int32(1)] = k1
            sh[(r2 & 0x3) % Int32 * T + (r2 >> 2) % Int32 + Int32(1)] = k2
            sh[(r3 & 0x3) % Int32 * T + (r3 >> 2) % Int32 + Int32(1)] = k3
            sh[(r4 & 0x3) % Int32 * T + (r4 >> 2) % Int32 + Int32(1)] = k4
            JACC.sync_workgroup()
            # rank 4l+k is at l + k*T; the next split rewrites the keys and
            # totals only after its first barrier
            k1 = sh[l + Int32(1)]
            k2 = sh[l + T + Int32(1)]
            k3 = sh[l + Int32(2) * T + Int32(1)]
            k4 = sh[l + Int32(3) * T + Int32(1)]
        end
        keysOut[base + Int32(4) * l + Int32(1)] = k1
        keysOut[base + Int32(4) * l + Int32(2)] = k2
        keysOut[base + Int32(4) * l + Int32(3)] = k3
        keysOut[base + Int32(4) * l + Int32(4)] = k4
    end
    return nothing
end

function verify(sorted_keys, keys, threads, N)
    n = threads * 4  # n elements are expected to be sorted
    for i in 0:n:(N - 1), j in 0:(n - 2)
        sorted_keys[i + j + 1] > sorted_keys[i + j + 2] && return false
    end
    for i in 1:N
        sorted_keys[i] >= 16 && return false
    end
    m1 = zeros(UInt32, 16)
    m2 = zeros(UInt32, 16)
    for i in 0:n:(N - 1)
        fill!(m1, 0)
        fill!(m2, 0)
        for j in 1:n
            m1[keys[i + j] + 1] += 1
            m2[sorted_keys[i + j] + 1] += 1
        end
        m1 != m2 && return false
    end
    return true
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of keys> <repeat>")
        exit(1)
    end
    N = parse(Int, args[1])  # assume a multiple of 512
    repeat = parse(Int, args[2])

    g = CRand(512)
    keys = Vector{UInt32}(undef, N)
    for i in 1:N
        keys[i] = UInt32(crand(g) % 16)
    end

    startbit = UInt32(0)
    nbits = UInt32(4)
    threads = 128
    teams = N ÷ 4 ÷ threads

    d_keys = JACC.array(keys)
    d_tempKeys = JACC.array(UInt32, N)
    @assert threads == THREADS
    launch() = JACC.parallel_for(range = N ÷ 4, f = sort_kernel, threads = threads,
        args = (d_keys, d_tempKeys, ZeroTemplate(), nbits, startbit),
        sync = false, shmem_size = 4 * SHLEN)

    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1e-3) / repeat)

    out = Array(d_tempKeys)
    println(verify(out, keys, threads, N) ? "PASS" : "FAIL")
end

main(ARGS)
