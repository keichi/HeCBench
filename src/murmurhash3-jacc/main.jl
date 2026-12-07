# murmurhash3: MurmurHash3_x64_128 of many variable-length keys, one key per work item.
# Ported from murmurhash3-omp (same as murmurhash3-cuda). Usage: julia --project=../jacc-common main.jl <number of keys> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline rotl64(x::UInt64, r) = (x << r) | (x >> (64 - r))

# p: 0-based byte offset of the key in `data`
@inline function getblock64(data, p::UInt32, i::UInt32)
    s = UInt64(0)
    for n in UInt32(0):UInt32(7)
        @inbounds s |= UInt64(data[p + UInt32(8) * i + n + UInt32(1)]) << (n * UInt32(8))
    end
    return s
end

@inline function fmix64(k::UInt64)
    k ⊻= k >> 33
    k *= 0xff51afd7ed558ccd
    k ⊻= k >> 33
    k *= 0xc4ceb9fe1a85ec53
    k ⊻= k >> 33
    return k
end

# Hash of the key at byte offset p (0-based) of length len; shared by the kernel and the host.
@inline function MurmurHash3_x64_128(data, p::UInt32, len::UInt32, seed::UInt32)
    nblocks = len ÷ UInt32(16)
    h1 = UInt64(seed)
    h2 = UInt64(seed)
    c1 = 0x87c37b91114253d5
    c2 = 0x4cf5ad432745937f

    i = UInt32(0)
    while i < nblocks
        k1 = getblock64(data, p, i * UInt32(2) + UInt32(0))
        k2 = getblock64(data, p, i * UInt32(2) + UInt32(1))

        k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ⊻= k1
        h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729
        k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ⊻= k2
        h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5
        i += UInt32(1)
    end

    tail = p + nblocks * UInt32(16) + UInt32(1)  # 1-based index of tail[0]
    k1 = UInt64(0)
    k2 = UInt64(0)
    r = len & UInt32(15)
    # switch with fall-through
    @inbounds begin
        r >= 15 && (k2 ⊻= UInt64(data[tail + 14]) << 48)
        r >= 14 && (k2 ⊻= UInt64(data[tail + 13]) << 40)
        r >= 13 && (k2 ⊻= UInt64(data[tail + 12]) << 32)
        r >= 12 && (k2 ⊻= UInt64(data[tail + 11]) << 24)
        r >= 11 && (k2 ⊻= UInt64(data[tail + 10]) << 16)
        r >= 10 && (k2 ⊻= UInt64(data[tail + 9]) << 8)
        if r >= 9
            k2 ⊻= UInt64(data[tail + 8]) << 0
            k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ⊻= k2
        end
        r >= 8 && (k1 ⊻= UInt64(data[tail + 7]) << 56)
        r >= 7 && (k1 ⊻= UInt64(data[tail + 6]) << 48)
        r >= 6 && (k1 ⊻= UInt64(data[tail + 5]) << 40)
        r >= 5 && (k1 ⊻= UInt64(data[tail + 4]) << 32)
        r >= 4 && (k1 ⊻= UInt64(data[tail + 3]) << 24)
        r >= 3 && (k1 ⊻= UInt64(data[tail + 2]) << 16)
        r >= 2 && (k1 ⊻= UInt64(data[tail + 1]) << 8)
        if r >= 1
            k1 ⊻= UInt64(data[tail + 0]) << 0
            k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ⊻= k1
        end
    end

    h1 ⊻= len; h2 ⊻= len
    h1 += h2
    h2 += h1
    h1 = fmix64(h1)
    h2 = fmix64(h2)
    h1 += h2
    h2 += h1
    return h1, h2
end

@inline function murmur_kernel(i, d_keys, d_length, length, d_out)
    i0 = (i - 1) % UInt32
    @inbounds h1, h2 = MurmurHash3_x64_128(d_keys, d_length[i], length[i], i0)
    @inbounds d_out[UInt32(2) * i0 + UInt32(1)] = h1
    @inbounds d_out[UInt32(2) * i0 + UInt32(2)] = h2
    return nothing
end

function main(args)
    if Base.length(args) != 2
        @printf("Usage: main.jl <number of keys> <repeat>\n")
        exit(1)
    end
    numKeys = parse(UInt32, args[1])
    repeat = parse(Int, args[2])

    g = CRand(3)
    length = Vector{UInt32}(undef, numKeys)
    for i in 1:numKeys
        length[i] = UInt32(crand(g) % 10000)
    end

    # 1D key array with offsets (the original also keeps each key separately; the contents are c % 256)
    d_length = Vector{UInt32}(undef, numKeys + 1)
    total_length = UInt32(0)
    d_length[1] = 0
    for i in 1:numKeys
        total_length += length[i]
        d_length[i + 1] = total_length
    end
    d_keys = Vector{UInt8}(undef, total_length)
    for i in 1:numKeys, c in 0:(length[i] - 1)
        d_keys[d_length[i] + c + 1] = UInt8(c % 256)
    end

    # host hashes (keys are independent)
    out = Vector{NTuple{2, UInt64}}(undef, numKeys)
    Threads.@threads for i in 1:Int(numKeys)
        out[i] = MurmurHash3_x64_128(d_keys, d_length[i], length[i], UInt32(i - 1))
    end

    dev_keys = JACC.array(d_keys)
    dev_length = JACC.array(d_length)
    key_length = JACC.array(length)
    dev_out = JACC.zeros(UInt64, 2 * Int(numKeys))

    launch() = JACC.parallel_for(range = Int(numKeys), f = murmur_kernel, threads = 256, shmem_size = 0,
                                 args = (dev_keys, dev_length, key_length, dev_out), sync = false)
    launch()  # JIT warm-up (same output every launch)

    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time %f (s)\n", Float32(time * 1.0f-9) / repeat)

    h_out = Array(dev_out)
    error = false
    for i in 1:numKeys
        if h_out[2i - 1] != out[i][1] || h_out[2i] != out[i][2]
            error = true
            break
        end
    end
    println(error ? "FAIL" : "SUCCESS")
end

main(ARGS)
