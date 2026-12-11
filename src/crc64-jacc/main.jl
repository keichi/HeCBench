# crc64: CRC-64 (ECMA-182, bit-reversed) of random buffers, computed in
# 24576 chunks on the device and combined on the host.
# Ported from crc64-cuda. Usage: julia --project=../jacc-common main.jl [ntests] [seed] [max_test_length]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The polynomial here is the bit-reversed encoding of 0x42f0e1eba9ea3693.
const crc64_poly = 0xc96c5795d7870f42

# The original's constant tables, generated from the polynomial (checked equal
# to the tables in crc64-cuda/CRC64.cu). Flattened [4][256] like the device copy.
# crc64_table[3] is the byte table, [b] adds 3-b zero bytes (slicing by 4);
# the interleaved table adds 16 more (the other 4 words of a 20-byte stride).
const crc64_table, crc64_interleaved_table = let
    t3 = map(0:255) do i
        c = UInt64(i)
        for _ in 1:8
            c = (c >> 1) ⊻ ((c & 1) != 0 ? crc64_poly : zero(UInt64))
        end
        c
    end
    shift(c) = (c >> 8) ⊻ t3[(c & 0xff) + 1]
    t = [t3]
    for _ in 1:3
        pushfirst!(t, shift.(t[1]))
    end
    it = [foldl((c, _) -> shift.(c), 1:16; init = tb) for tb in t]
    reduce(vcat, t), reduce(vcat, it)
end

# x^(2^i) mod P (crc64_x_pow_2n)
@inline function crc64_multiply_(a::UInt64, b::UInt64)
    if (a ⊻ (a - 1)) < (b ⊻ (b - 1))
        a, b = b, a
    end
    a == 0 && return zero(UInt64)
    r = zero(UInt64)
    h = UInt64(1) << 63
    while a != 0
        if (a & h) != 0
            r ⊻= b
            a ⊻= h
        end
        b = (b >> 1) ⊻ ((b & 1) != 0 ? crc64_poly : zero(UInt64))
        a <<= 1
    end
    return r
end

const crc64_x_pow_2n = let
    v = Vector{UInt64}(undef, 64)
    v[1] = 0x4000000000000000
    for i in 2:64
        v[i] = crc64_multiply_(v[i-1], v[i-1])
    end
    v
end

function crc64_x_pow_n_(n::UInt64)
    r = UInt64(1) << 63
    i = 1
    while n != 0
        if (n & 1) != 0
            r = crc64_multiply_(r, crc64_x_pow_2n[i])
        end
        n >>= 1
        i += 1
    end
    return r
end

crc64_combine(cs1::UInt64, cs2::UInt64, nbytes2::UInt64) =
    cs2 ⊻ crc64_multiply_(cs1, crc64_x_pow_n_(8 * nbytes2))

# The buffer is held as little-endian 32-bit words `w`; `p` is a 0-based byte
# offset into it (word loads only at p % 4 == 0, as the original's alignment
# loop ensures). Device and host (crc64) share this code.
@inline ldb(w, p::Int) = @inbounds (w[(p >> 2) + 1] >> ((p & 3) << 3)) % UInt8
@inline ldw(w, p::Int) = @inbounds w[(p >> 2) + 1]
@inline tb(T, k, x) = @inbounds T[k * 256 + Int(x & 0xff) + 1]
# the four table lookups of one 32-bit word (XOR is order-independent)
@inline word(T, x::UInt32) = tb(T, 0, x) ⊻ tb(T, 1, x >> 8) ⊻ tb(T, 2, x >> 16) ⊻ tb(T, 3, x >> 24)

# A parallel multiword interleaved algorithm with a word size of 4 bytes
# and a stride factor of 5 (little-endian path of the original).
@inline function crc64_words(w, p::Int, nbytes::Int, T, IT)
    e = p + nbytes
    cs0 = 0xffffffffffffffff
    # Process byte-by-byte until proper alignment is attained, or if fewer
    # than 20 bytes remain.
    while p < e && ((p & 3) != 0 || e - p < 20)
        cs0 = tb(T, 3, (cs0 ⊻ ldb(w, p)) % UInt32) ⊻ (cs0 >> 8)
        p += 1
    end
    p == e && return cs0 ⊻ 0xffffffffffffffff

    cs1 = cs2 = cs3 = cs4 = zero(UInt64)
    cry = zero(UInt64)
    in0 = ldw(w, p); in1 = ldw(w, p + 4); in2 = ldw(w, p + 8); in3 = ldw(w, p + 12); in4 = ldw(w, p + 16)
    p += 20
    while e - p >= 20
        cs0 ⊻= cry
        in0 ⊻= cs0 % UInt32; cs1 ⊻= cs0 >> 32; cs0 = word(IT, in0)
        in1 ⊻= cs1 % UInt32; cs2 ⊻= cs1 >> 32; cs1 = word(IT, in1)
        in2 ⊻= cs2 % UInt32; cs3 ⊻= cs2 >> 32; cs2 = word(IT, in2)
        in3 ⊻= cs3 % UInt32; cs4 ⊻= cs3 >> 32; cs3 = word(IT, in3)
        in4 ⊻= cs4 % UInt32; cry = cs4 >> 32;  cs4 = word(IT, in4)
        in0 = ldw(w, p); in1 = ldw(w, p + 4); in2 = ldw(w, p + 8); in3 = ldw(w, p + 12); in4 = ldw(w, p + 16)
        p += 20
    end

    cs0 ⊻= cry
    cs0 = (cs0 >> 32) ⊻ word(T, in0 ⊻ cs0 % UInt32)
    cs0 ⊻= cs1; cs0 = (cs0 >> 32) ⊻ word(T, in1 ⊻ cs0 % UInt32)
    cs0 ⊻= cs2; cs0 = (cs0 >> 32) ⊻ word(T, in2 ⊻ cs0 % UInt32)
    cs0 ⊻= cs3; cs0 = (cs0 >> 32) ⊻ word(T, in3 ⊻ cs0 % UInt32)
    cs0 ⊻= cs4; cs0 = (cs0 >> 32) ⊻ word(T, in4 ⊻ cs0 % UInt32)

    while p < e
        cs0 = tb(T, 3, (cs0 ⊻ ldb(w, p)) % UInt32) ⊻ (cs0 >> 8)
        p += 1
    end
    return cs0 ⊻ 0xffffffffffffffff
end

const crc64_min_thread_bytes = 1024

@inline function crc64_kernel(i, d_thread_sz, d_thread_cs, d_data, d_crc64_table,
                              d_crc64_interleaved_table, nbytes::Int, nthreads::Int)
    tid = i - 1
    bpt = nbytes ÷ nthreads
    start = bpt * tid
    stop = tid != nthreads - 1 ? start + bpt : nbytes
    sz = stop - start
    @inbounds d_thread_sz[i] = sz % UInt64
    @inbounds d_thread_cs[i] = crc64_words(d_data, start, sz, d_crc64_table, d_crc64_interleaved_table)
    return nothing
end

# `words` holds the buffer (zero-padded to whole words)
function crc64_parallel(words::Vector{UInt32}, nbytes::Int)
    if nbytes > 2 * crc64_min_thread_bytes
        nthreads = 96 * 8 * 32
        if nbytes < nthreads * crc64_min_thread_bytes
            nthreads = nbytes ÷ crc64_min_thread_bytes
        end
        thread_cs = Vector{UInt64}(undef, nthreads)
        thread_sz = Vector{UInt64}(undef, nthreads)

        d_thread_sz = JACC.array(UInt64, nthreads)
        d_thread_cs = JACC.array(UInt64, nthreads)
        d_data = JACC.array(words)
        d_crc64_table = JACC.array(crc64_table)
        d_crc64_interleaved_table = JACC.array(crc64_interleaved_table)

        # The original launches nthreads/64 blocks of 64, which leaves the last
        # nthreads % 64 chunks unset when nthreads is not a multiple of 64
        # (only for nbytes < 24576 KiB); all nthreads chunks run here.
        JACC.parallel_for(range = nthreads, f = crc64_kernel,
                          args = (d_thread_sz, d_thread_cs, d_data, d_crc64_table,
                                  d_crc64_interleaved_table, nbytes, nthreads),
                          threads = 64, sync = false, shmem_size = 0)

        copyto!(thread_sz, d_thread_sz)
        copyto!(thread_cs, d_thread_cs)

        cs = thread_cs[1]
        for i in 2:nthreads
            cs = crc64_combine(cs, thread_cs[i], thread_sz[i])
        end
        finalize(d_thread_sz); finalize(d_thread_cs); finalize(d_data)
        finalize(d_crc64_table); finalize(d_crc64_interleaved_table)
        return cs
    end
    return crc64_words(words, 0, nbytes, crc64_table, crc64_interleaved_table)
end

function crc64_invert!(buf::Vector{UInt8}, off::Int, cs::UInt64)
    cs ⊻= 0xffffffffffffffff
    for k in 0:7
        buf[off + k + 1] = ((cs >> (8 * k)) & 0xff) % UInt8
    end
end

drand48() = ccall((:drand48, "libc.so.6"), Cdouble, ())

function main(args)
    ntests = length(args) > 0 ? parse(Int, args[1]) : 10
    seed = length(args) > 1 ? parse(Int, args[2]) : 5
    max_test_length = length(args) > 2 ? parse(Int, args[3]) : 2097152

    println("Running $ntests tests with seed $seed")
    ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), seed)

    tot_time = 0.0
    tot_bytes = 0.0
    for ntest in 1:ntests
        print(ntest, " ")
        test_length = unsafe_trunc(Int, max_test_length * (drand48() + 1))
        print(test_length, " ")

        # the 8 check bytes appended later are already there (zero), as
        # after the original's resize
        nwords = cld(test_length + 8, 4)
        buf = zeros(UInt8, 4 * nwords)
        for i in 1:test_length
            buf[i] = unsafe_trunc(UInt8, 255 * drand48())
        end
        GC.@preserve buf begin
            words = unsafe_wrap(Array, Ptr{UInt32}(pointer(buf)), nwords)

            # The original measures CLOCK_THREAD_CPUTIME_ID (its cudaMemcpy
            # spin-waits, so that is about wall time); wall time here. The
            # first test (JIT compilation here) is not counted, as in the original.
            t0 = time_ns()
            cs = crc64_parallel(words, test_length)
            b_time = (time_ns() - t0) * 1e-9

            if ntest > 1
                tot_time += b_time
                tot_bytes += test_length
            end

            crc64_invert!(buf, test_length, cs)
            csc = crc64_words(words, 0, test_length + 8, crc64_table, crc64_interleaved_table)
            print(csc == typemax(UInt64) ? "pass" : "fail", " ")

            div_pt = unsafe_trunc(Int, test_length * drand48())
            cs1 = crc64_words(words, 0, div_pt, crc64_table, crc64_interleaved_table)
            cs2 = crc64_words(words, div_pt, test_length - div_pt, crc64_table, crc64_interleaved_table)
            csc = crc64_combine(cs1, cs2, UInt64(test_length - div_pt))
            println(csc == cs ? "pass" : "fail")
        end
    end
    @printf("%g MB/s\n", (tot_bytes / (1024 * 1024)) / tot_time)
end

main(ARGS)
