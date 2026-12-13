# bitpermute: in-place bit-reversal permutation of an Int64 array.
# Ported from bitpermute-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
#
# CUDA's bit_rev_permutation_z transposes 32x32 tiles through shared memory
# so both sides of each swap are coalesced (and uses a one-block kernel for
# 1024 elements). Here one kernel serves every size without block
# cooperation: the index bits are [i:5][group:lg-10][j:5], so each tile pair
# (group, rev(group)) is a 32x32 transpose with reversed row/column indices.
# A work item owns a 2x2 block (rows i0, i0+16; columns 2k, 2k+1), whose
# image is again a 2x2 block (rows rev(2k), +16; columns rev(i0), +1): it
# loads both blocks as 16-byte vectors and stores them transposed. Lanes
# pair i0 with i0 xor 8 so both sides write whole 32-byte sectors. Each block
# pair is handled by one work item, so in place is race-free.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_LG_DOMAIN_SIZE = 28

# __brev(i) >> (32 - nbits); the mask keeps nbits = 0 (only for i = 0) defined
@inline brev(x::UInt32, nbits::UInt32) = bitreverse(x) >> ((UInt32(32) - nbits) & UInt32(31))

const V2 = NTuple{2, VecElement{Int64}}  # 16-byte vector loads/stores

# work item w-1 = ((g * 8 + i0 % 8) * 2 + i0 ÷ 8) * 16 + k
@inline function bit_rev_kernel(w, d, step::UInt32, gbits::UInt32)
    t = (w - 1) % UInt32
    k = t & UInt32(15)
    i0 = ((t >> UInt32(4)) & UInt32(1)) << UInt32(3) | ((t >> UInt32(5)) & UInt32(7))
    g = t >> UInt32(8)
    grev = brev(g, gbits)
    i1 = brev(k << UInt32(1), UInt32(5))   # partner rows i1, i1 + 16
    k1 = brev(i0, UInt32(5)) >> UInt32(1)  # partner columns 2k1, 2k1 + 1
    (g, i0 * UInt32(16) + k) > (grev, i1 * UInt32(16) + k1) && return nothing
    h = step >> UInt32(1)                  # row stride in vectors
    s0 = i0 * h + g * UInt32(16) + k + UInt32(1)
    s1 = i1 * h + grev * UInt32(16) + k1 + UInt32(1)
    o = UInt32(16) * h                     # 16 rows down
    @inbounds begin
        v0 = d[s0]; v1 = d[s0 + o]
        w0 = d[s1]; w1 = d[s1 + o]
        d[s1] = (v0[1], v1[1]); d[s1 + o] = (v0[2], v1[2])
        d[s0] = (w0[1], w1[1]); d[s0 + o] = (w0[2], w1[2])
    end
    return nothing
end

function bit_rev(d, lg::Int)
    JACC.parallel_for(range = 1 << (lg - 2), f = bit_rev_kernel,
                      args = (d, UInt32(1) << (lg - 5), UInt32(lg - 10)),
                      sync = false, shmem_size = 0)
end

# reverseBits + rev from reference.h
function bit_rev_cpu!(out, inp, lg::Int)
    n = 1 << lg
    Threads.@threads for i in UInt32(0):UInt32(n - 1)
        r = bitreverse(i) >> (32 - lg)
        if i < r
            out[r + 1] = inp[i + 1]
            out[i + 1] = inp[r + 1]
        end
    end
end

function bit_permute(lg::Int, repeat::Int)
    @assert lg <= MAX_LG_DOMAIN_SIZE
    @assert lg >= 10  # shortcut: the kernel's tile split needs >= 1024 elements; the original only uses 10..28
    domain_size = 1 << lg
    @printf("Domain size is %d\n", domain_size)

    inout = collect(Int64(0):Int64(domain_size - 1))
    out = copy(inout)
    hv = collect(reinterpret(V2, inout))
    d = JACC.array(hv)

    # warmup and verify
    bit_rev(d, lg)
    bit_rev_cpu!(out, inout, lg)
    copyto!(hv, d)
    println(out == reinterpret(Int64, hv) ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for _ in 1:repeat
            bit_rev(d, lg)
        end
    end
    @printf("Average execution time of the kernel: %f (us)\n\n", (t * 1.0f-3) / repeat)
    finalize(d)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    for lg in (10, 11, 15, 27, 28)
        bit_permute(lg, repeat)
    end
end

main(ARGS)
