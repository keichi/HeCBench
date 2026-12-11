# md5hash: brute-force search of a key space for a key with a given MD5 digest.
# Ported from md5hash-cuda. Usage: julia --project=../jacc-common main.jl <offload> <passes>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline md5F(x, y, z) = (x & y) | ((~x) & z)
@inline md5G(x, y, z) = (x & z) | ((~z) & y)
@inline md5H(x, y, z) = x ⊻ y ⊻ z
@inline md5I(x, y, z) = y ⊻ (x | (~z))

# ROUND_USING_TEMP_VARS
@inline function md5_round(a::UInt32, b::UInt32, c::UInt32, d::UInt32, w::UInt32, r, k::UInt32, func)
    a = a + func(b, c, d) + k + w
    temp = d
    d = c
    c = b
    b = b + bitrotate(a, r)
    a = temp
    return a, b, c, d
end

# md5_2words of the original (shared by the host and the device code): the key
# is in the two little-endian words W0, W1 (at most 7 bytes); returns the digest.
@inline function md5_2words(W0::UInt32, W1::UInt32, len::UInt32)
    h0 = 0x67452301
    h1 = 0xefcdab89
    h2 = 0x98badcfe
    h3 = 0x10325476

    a = h0
    b = h1
    c = h2
    d = h3

    WL = len * UInt32(8)

    if len < UInt32(4)
        W0 |= UInt32(0x80) << ((len * UInt32(8)) & UInt32(31))
    elseif len < UInt32(8)
        W1 |= UInt32(0x80) << (((len - UInt32(4)) * UInt32(8)) & UInt32(31))
    end

    a, b, c, d = md5_round(a, b, c, d, W0, 7, 0xd76aa478, md5F)
    a, b, c, d = md5_round(a, b, c, d, W1, 12, 0xe8c7b756, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 17, 0x242070db, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 22, 0xc1bdceee, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 7, 0xf57c0faf, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 12, 0x4787c62a, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 17, 0xa8304613, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 22, 0xfd469501, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 7, 0x698098d8, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 12, 0x8b44f7af, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 17, 0xffff5bb1, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 22, 0x895cd7be, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 7, 0x6b901122, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 12, 0xfd987193, md5F)
    a, b, c, d = md5_round(a, b, c, d, WL, 17, 0xa679438e, md5F)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 22, 0x49b40821, md5F)
    a, b, c, d = md5_round(a, b, c, d, W1, 5, 0xf61e2562, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 9, 0xc040b340, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 14, 0x265e5a51, md5G)
    a, b, c, d = md5_round(a, b, c, d, W0, 20, 0xe9b6c7aa, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 5, 0xd62f105d, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 9, 0x02441453, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 14, 0xd8a1e681, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 20, 0xe7d3fbc8, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 5, 0x21e1cde6, md5G)
    a, b, c, d = md5_round(a, b, c, d, WL, 9, 0xc33707d6, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 14, 0xf4d50d87, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 20, 0x455a14ed, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 5, 0xa9e3e905, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 9, 0xfcefa3f8, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 14, 0x676f02d9, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 20, 0x8d2a4c8a, md5G)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 4, 0xfffa3942, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 11, 0x8771f681, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 16, 0x6d9d6122, md5H)
    a, b, c, d = md5_round(a, b, c, d, WL, 23, 0xfde5380c, md5H)
    a, b, c, d = md5_round(a, b, c, d, W1, 4, 0xa4beea44, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 11, 0x4bdecfa9, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 16, 0xf6bb4b60, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 23, 0xbebfbc70, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 4, 0x289b7ec6, md5H)
    a, b, c, d = md5_round(a, b, c, d, W0, 11, 0xeaa127fa, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 16, 0xd4ef3085, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 23, 0x04881d05, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 4, 0xd9d4d039, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 11, 0xe6db99e5, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 16, 0x1fa27cf8, md5H)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 23, 0xc4ac5665, md5H)
    a, b, c, d = md5_round(a, b, c, d, W0, 6, 0xf4292244, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 10, 0x432aff97, md5I)
    a, b, c, d = md5_round(a, b, c, d, WL, 15, 0xab9423a7, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 21, 0xfc93a039, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 6, 0x655b59c3, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 10, 0x8f0ccc92, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 15, 0xffeff47d, md5I)
    a, b, c, d = md5_round(a, b, c, d, W1, 21, 0x85845dd1, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 6, 0x6fa87e4f, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 10, 0xfe2ce6e0, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 15, 0xa3014314, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 21, 0x4e0811a1, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 6, 0xf7537e82, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 10, 0xbd3af235, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 15, 0x2ad7d2bb, md5I)
    a, b, c, d = md5_round(a, b, c, d, 0x00000000, 21, 0xeb86d391, md5I)

    h0 += a
    h1 += b
    h2 += c
    h3 += d
    return h0, h1, h2, h3
end

function FindKeyspaceSize(byteLength, valsPerByte)
    keyspace = Int32(1)
    for i in 1:byteLength
        if keyspace >= Int32(0x7fffffff) ÷ valsPerByte
            # error, we're about to overflow a signed int
            return Int32(-1)
        end
        keyspace *= Int32(valsPerByte)
    end
    return keyspace
end

# IndexToKey: the 8 key bytes (digits of index in base valsPerByte) as two little-endian words
@inline function IndexToKey(index::UInt32, valsPerByte::UInt32)
    W0 = UInt32(0)
    W1 = UInt32(0)
    Base.Cartesian.@nexprs 4 k -> begin
        W0 |= (index % valsPerByte) << (8 * (k - 1))
        index ÷= valsPerByte
    end
    Base.Cartesian.@nexprs 4 k -> begin
        W1 |= (index % valsPerByte) << (8 * (k - 1))
        index ÷= valsPerByte
    end
    return W0, W1
end

key_bytes(W0, W1) = UInt8[(W0 >> 0) % UInt8, (W0 >> 8) % UInt8, (W0 >> 16) % UInt8, (W0 >> 24) % UInt8,
                          (W1 >> 0) % UInt8, (W1 >> 8) % UInt8, (W1 >> 16) % UInt8, (W1 >> 24) % UInt8]
digest_bytes(d) = reinterpret(UInt8, collect(d))

AsHex(vals) = join(@sprintf("%2.2X", v) for v in vals)

# std::ostream << double (default precision 6, like %g; inf/nan in lower case)
cppg(x) = isinf(x) ? (x > 0 ? "inf" : "-inf") : isnan(x) ? "nan" : @sprintf("%g", x)

function FindKeyWithDigest_CPU(searchDigest, byteLength, valsPerByte)
    foundIndex = Int32(-1)
    foundKey = zeros(UInt8, 8)
    foundDigest = zeros(UInt32, 4)
    keyspace = FindKeyspaceSize(byteLength, valsPerByte)
    for i in Int32(0):Int32(valsPerByte):keyspace-Int32(1)
        W0, W1 = IndexToKey(i % UInt32, valsPerByte % UInt32)
        for j in Int32(0):Int32(valsPerByte)-Int32(1)
            digest = md5_2words(W0, W1, byteLength % UInt32)
            if digest == searchDigest
                foundIndex = i + j
                foundKey = key_bytes(W0, W1)
                foundDigest = collect(digest)
            end
            W0 = (W0 & ~UInt32(0xff)) | ((W0 + UInt32(1)) & UInt32(0xff))  # ++key[0]
        end
    end
    return foundIndex, foundKey, foundDigest
end

@inline function md5hash_kernel(i, foundIndex, foundKey, foundDigest, keyspace::Int32,
                                byteLength::Int32, valsPerByte::Int32,
                                searchDigest0::UInt32, searchDigest1::UInt32,
                                searchDigest2::UInt32, searchDigest3::UInt32)
    threadid = (i - 1) % Int32
    startindex = threadid * valsPerByte
    W0, W1 = IndexToKey(startindex % UInt32, valsPerByte % UInt32)

    j = Int32(0)
    while j < valsPerByte && startindex + j < keyspace
        d0, d1, d2, d3 = md5_2words(W0, W1, byteLength % UInt32)
        if d0 == searchDigest0 && d1 == searchDigest1 && d2 == searchDigest2 && d3 == searchDigest3
            @inbounds begin
                foundIndex[1] = startindex + j
                Base.Cartesian.@nexprs 4 k -> foundKey[k] = (W0 >> (8 * (k - 1))) % UInt8
                Base.Cartesian.@nexprs 4 k -> foundKey[k + 4] = (W1 >> (8 * (k - 1))) % UInt8
                foundDigest[1] = d0
                foundDigest[2] = d1
                foundDigest[3] = d2
                foundDigest[4] = d3
            end
        end
        W0 = (W0 & ~UInt32(0xff)) | ((W0 + UInt32(1)) & UInt32(0xff))  # ++key[0]
        j += Int32(1)
    end
    return nothing
end

function FindKeyWithDigest_GPU(searchDigest, byteLength, valsPerByte)
    foundIndex = Int32[-1]
    foundKey = zeros(UInt8, 8)
    foundDigest = zeros(UInt32, 4)
    d_foundIndex = JACC.array(foundIndex)
    d_foundKey = JACC.array(foundKey)
    d_foundDigest = JACC.array(foundDigest)

    # calculate work thread shape
    keyspace = FindKeyspaceSize(byteLength, valsPerByte)
    nthreads = 256
    nblocks = ceil(Int, (Float64(keyspace) / Float64(valsPerByte)) / Float64(nthreads))

    JACC.parallel_for(range = nblocks * nthreads, f = md5hash_kernel,
        args = (d_foundIndex, d_foundKey, d_foundDigest, keyspace, Int32(byteLength), Int32(valsPerByte),
                searchDigest[1], searchDigest[2], searchDigest[3], searchDigest[4]),
        threads = nthreads, sync = false, shmem_size = 0)

    copyto!(foundKey, d_foundKey)
    copyto!(foundIndex, d_foundIndex)
    copyto!(foundDigest, d_foundDigest)
    finalize(d_foundDigest)
    finalize(d_foundIndex)
    finalize(d_foundKey)
    return foundIndex[1], foundKey, foundDigest
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <offload>  <passes>\noffload: 1 for target device offload\npasses: Number of run iterations\n", PROGRAM_FILE)
        return 1
    end

    # cpu when offload = 0 ; gpu when offload != 0
    offload = parse(Int, args[1])
    # number of iterations
    passes = parse(Int, args[2])
    verbose = true

    # JIT warm-up (the original's first timed pass includes CUDA context creation)
    if offload != 0
        FindKeyWithDigest_GPU(md5_2words(UInt32(0), UInt32(0), UInt32(1)), 1, 10)
    end

    for size in 1:4
        # Determine the shape/size of key space
        sizes_byteLength = (7, 5, 6, 5)
        sizes_valsPerByte = (10, 35, 25, 70)

        byteLength = sizes_byteLength[size]
        valsPerByte = sizes_valsPerByte[size]

        verbose && println("Searching keys of length $byteLength bytes and $valsPerByte values per byte")

        keyspace = FindKeyspaceSize(byteLength, valsPerByte)
        if keyspace < 0
            print(stderr, "Error: more than 2^31 bits of entropy is unsupported.\n")
            return 255
        end
        if byteLength > 7
            print(stderr, "Error: more than 7 byte key length is unsupported.\n")
            return 255
        end

        verbose && println("|keyspace| = $keyspace (", trunc(Int32, keyspace / 1e6), "M)")

        # Choose a random key from the keyspace, and calculate its hash.
        g = CRand(12345)  # srandom/random are glibc's srand/rand

        for pass in 0:passes-1
            randomIndex = crand(g) % keyspace
            rW0, rW1 = IndexToKey(randomIndex % UInt32, valsPerByte % UInt32)
            randomKey = key_bytes(rW0, rW1)
            randomDigest = md5_2words(rW0, rW1, byteLength % UInt32)

            if verbose
                println()
                println("--- iteration $pass ---")
                println("Looking for random key:")
                println(" randomIndex = $randomIndex")
                println(" randomKey   = 0x", AsHex(randomKey))
                println(" randomDigest= ", AsHex(digest_bytes(randomDigest)))
            end

            # Use the GPU to brute force search the keyspace for this key.
            local found
            tns = elapsed_ns() do
                found = offload == 0 ? FindKeyWithDigest_CPU(randomDigest, byteLength, valsPerByte) :
                                       FindKeyWithDigest_GPU(randomDigest, byteLength, valsPerByte)
            end
            foundIndex, foundKey, foundDigest = found
            t = tns ÷ 1_000_000  # milliseconds, truncated

            # Calculate the rate and add it to the results
            rate = Float64(keyspace) / (Float64(t) / 1000) / 1.e9

            verbose && println("time = $t ms, rate = ", cppg(rate), " GHash/sec")

            # Double check everything matches (index, key, hash).
            if foundIndex < 0
                print(stderr, "\nERROR: could not find a match.\n")
                rate = Float64(floatmax(Float32))
            elseif foundIndex != randomIndex
                print(stderr, "\nERROR: mismatch in key index found.\n")
                rate = Float64(floatmax(Float32))
            elseif foundKey != randomKey
                print(stderr, "\nERROR: mismatch in key value found.\n")
                rate = Float64(floatmax(Float32))
            elseif foundDigest != collect(randomDigest)
                print(stderr, "\nERROR: mismatch in digest of key.\n")
                rate = Float64(floatmax(Float32))
            else
                if verbose
                    println()
                    println("Successfully found match (index, key, hash):")
                end
            end

            if verbose
                println(" foundIndex  = $foundIndex")
                println(" foundKey    = 0x", AsHex(foundKey))
                println(" foundDigest = ", AsHex(digest_bytes(foundDigest)))
                println()
            end
            println(rate == Float64(floatmax(Float32)) ? "FAIL" : "PASS")
        end
    end
    return 0
end

exit(main(ARGS))
