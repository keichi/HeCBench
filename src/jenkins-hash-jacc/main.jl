# jenkins-hash: Bob Jenkins' lookup3 hashlittle() over many short keys.
# Ported from jenkins-hash-omp (checked against jenkins-hash-cuda).
# Usage: julia --project=../jacc-common main.jl <block size> <number of strings> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline rot(x::UInt32, k) = (x << k) | (x >> (32 - k))

@inline function mix(a::UInt32, b::UInt32, c::UInt32)
    a -= c; a ⊻= rot(c, 4);  c += b
    b -= a; b ⊻= rot(a, 6);  a += c
    c -= b; c ⊻= rot(b, 8);  b += a
    a -= c; a ⊻= rot(c, 16); c += b
    b -= a; b ⊻= rot(a, 19); a += c
    c -= b; c ⊻= rot(b, 4);  b += a
    return a, b, c
end

@inline function final(a::UInt32, b::UInt32, c::UInt32)
    c ⊻= b; c -= rot(b, 14)
    a ⊻= c; a -= rot(c, 11)
    b ⊻= a; b -= rot(a, 25)
    c ⊻= b; c -= rot(b, 16)
    a ⊻= c; a -= rot(c, 4)
    b ⊻= a; b -= rot(a, 14)
    c ⊻= b; c -= rot(b, 24)
    return a, b, c
end

@inline function mixRemainder(a::UInt32, b::UInt32, c::UInt32, k0::UInt32, k1::UInt32, k2::UInt32, length::UInt32)
    if length == 12
        c += k2; b += k1; a += k0
    elseif length == 11
        c += k2 & 0xffffff; b += k1; a += k0
    elseif length == 10
        c += k2 & 0xffff; b += k1; a += k0
    elseif length == 9
        c += k2 & 0xff; b += k1; a += k0
    elseif length == 8
        b += k1; a += k0
    elseif length == 7
        b += k1 & 0xffffff; a += k0
    elseif length == 6
        b += k1 & 0xffff; a += k0
    elseif length == 5
        b += k1 & 0xff; a += k0
    elseif length == 4
        a += k0
    elseif length == 3
        a += k0 & 0xffffff
    elseif length == 2
        a += k0 & 0xffff
    elseif length == 1
        a += k0 & 0xff
    else  # length == 0: zero length strings require no mixing
        return c
    end
    a, b, c = final(a, b, c)
    return c
end

# hashlittle of the key starting at word `k` (1-based) of `keys`; shared by the kernel
# and the host check (the CUDA kernel's uint3 reads are the same three words).
@inline function hashlittle(keys, k::Int, length::UInt32, initval::UInt32)
    # Set up the internal state
    a = b = c = 0xdeadbeef + length + initval
    # all but last block: aligned reads and affect 32 bits of (a,b,c)
    while length > 12
        @inbounds a += keys[k]
        @inbounds b += keys[k + 1]
        @inbounds c += keys[k + 2]
        a, b, c = mix(a, b, c)
        length -= UInt32(12)
        k += 3
    end
    # handle the last (probably partial) block
    @inbounds return mixRemainder(a, b, c, keys[k], keys[k + 1], keys[k + 2], length)
end

@inline function jk3_hash_kernel(id, lengths, initvals, keys, out)
    @inbounds out[id] = hashlittle(keys, (id - 1) * 16 + 1, lengths[id], initvals[id])
    return nothing
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <block size> <number of strings> <repeat>")
        exit(1)
    end
    block_size = parse(Int, args[1])  # work group size
    N = parse(Int, args[2])           # total number of strings
    repeat = parse(Int, args[3])

    # sample gold result
    str = "Four score and seven years ago"
    # The original copies 64 bytes from the 31-byte literal (the bytes past its NUL are
    # whatever follows it in memory); here they are zeros.
    src = zeros(UInt8, 64)
    copyto!(src, codeunits(str))
    srcw = reinterpret(UInt32, src)
    c = hashlittle(srcw, 1, UInt32(30), UInt32(1))
    @printf("input string: %s hash is %.8x\n", str, c)  # cd628161

    # padded to 64 bytes (16 words)
    keys = Vector{UInt32}(undef, N * 16)
    lens = Vector{UInt32}(undef, N)
    initvals = Vector{UInt32}(undef, N)

    # the kernel supports up to 60 bytes
    g = CRand(2)
    for i in 0:(N - 1)
        copyto!(keys, i * 16 + 1, srcw, 1, 16)
        lens[i + 1] = crand(g) % 61
        initvals[i + 1] = i % 2
    end

    d_keys = JACC.array(keys)
    d_lens = JACC.array(lens)
    d_initvals = JACC.array(initvals)
    d_out = JACC.zeros(UInt32, N)

    launch(sync) = JACC.parallel_for(range = N, f = jk3_hash_kernel,
                                     args = (d_lens, d_initvals, d_keys, d_out),
                                     threads = block_size, shmem_size = 0, sync = sync)
    launch(true)  # JIT warm-up; the output does not depend on the number of launches

    t = elapsed_ns() do
        for _ in 1:repeat
            launch(false)
        end
    end
    @printf("Average kernel execution time : %f (s)\n", (t * 1.0f-9) / repeat)

    out = Array(d_out)

    println("Verify the results computed on the device..")
    error = false
    for i in 0:(N - 1)
        c = hashlittle(keys, i * 16 + 1, lens[i + 1], initvals[i + 1])
        if out[i + 1] != c
            @printf("Error: at %u gpu hash is %.8x  cpu hash is %.8x\n", i, out[i + 1], c)
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
