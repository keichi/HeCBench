# chacha20: decode a ChaCha20 test vector from hex and regenerate its keystream.
# Ported from chacha20-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NTHREADS = 256  # the original's single block

@inline function hex_to_raw(tid, src, n, dst, char_to_uint)
    i = tid
    while i < n ÷ Int32(2)
        @inbounds hi = char_to_uint[src[i * Int32(2) + Int32(1)] + 1]
        @inbounds lo = char_to_uint[src[i * Int32(2) + Int32(2)] + 1]
        @inbounds dst[i + Int32(1)] = (hi << 4) | lo
        i += Int32(NTHREADS)
    end
end

@inline rotl32(x::UInt32, n) = (x << n) | (x >> (32 - n))

@inline function quarterround(a, b, c, d)
    a += b; d = rotl32(d ⊻ a, 16)
    c += d; b = rotl32(b ⊻ c, 12)
    a += b; d = rotl32(d ⊻ a, 8)
    c += d; b = rotl32(b ⊻ c, 7)
    return a, b, c, d
end

# pack4 of the decoded hex byte pairs starting at byte k (0-based) of text
@inline function pack4_hex(text, k, char_to_uint)
    w = UInt32(0)
    Base.Cartesian.@nexprs 4 j -> begin
        @inbounds hi = char_to_uint[text[2 * (k + j - 1) + 1] + 1]
        @inbounds lo = char_to_uint[text[2 * (k + j - 1) + 2] + 1]
        w |= UInt32((hi << 4) | lo) << (8 * (j - 1))
    end
    return w
end

# Chacha20(key, nonce).crypt(result, n_bytes), counter starting at 0.
@inline function chacha_crypt(bytes, n_bytes, text_key, text_nonce, char_to_uint)
    # "expand 32-byte k"
    s_0 = 0x61707865; s_1 = 0x3320646e; s_2 = 0x79622d32; s_3 = 0x6b206574
    Base.Cartesian.@nexprs 8 j -> s_{j + 3} = pack4_hex(text_key, 4 * (j - 1), char_to_uint)
    s_12 = UInt32(0); s_13 = UInt32(0)
    s_14 = pack4_hex(text_nonce, 0, char_to_uint)
    s_15 = pack4_hex(text_nonce, 4, char_to_uint)
    i = Int32(0)
    while i < n_bytes
        Base.Cartesian.@nexprs 16 j -> x_{j - 1} = s_{j - 1}
        for _ in 1:10
            x_0, x_4, x_8, x_12 = quarterround(x_0, x_4, x_8, x_12)
            x_1, x_5, x_9, x_13 = quarterround(x_1, x_5, x_9, x_13)
            x_2, x_6, x_10, x_14 = quarterround(x_2, x_6, x_10, x_14)
            x_3, x_7, x_11, x_15 = quarterround(x_3, x_7, x_11, x_15)
            x_0, x_5, x_10, x_15 = quarterround(x_0, x_5, x_10, x_15)
            x_1, x_6, x_11, x_12 = quarterround(x_1, x_6, x_11, x_12)
            x_2, x_7, x_8, x_13 = quarterround(x_2, x_7, x_8, x_13)
            x_3, x_4, x_9, x_14 = quarterround(x_3, x_4, x_9, x_14)
        end
        Base.Cartesian.@nexprs 16 j -> x_{j - 1} += s_{j - 1}
        s_12 += UInt32(1)
        s_12 == 0 && (s_13 += UInt32(1))
        # XOR the 64-byte keystream block (little-endian words) into bytes
        Base.Cartesian.@nexprs 16 j -> begin
            for b in 0:3
                if i < n_bytes
                    @inbounds bytes[i + Int32(1)] ⊻= (x_{j - 1} >> (8 * b)) % UInt8
                    i += Int32(1)
                end
            end
        end
    end
end

@inline function test_keystreams(t, text_key, text_nonce, text_keystream, char_to_uint,
                                 raw_key, raw_nonce, raw_keystream, result,
                                 text_key_size, text_nonce_size, text_keystream_size)
    tid = (t - 1) % Int32
    hex_to_raw(tid, text_key, text_key_size, raw_key, char_to_uint)
    hex_to_raw(tid, text_nonce, text_nonce_size, raw_nonce, char_to_uint)
    hex_to_raw(tid, text_keystream, text_keystream_size, raw_keystream, char_to_uint)
    if tid == Int32(0)
        # The original's thread 0 reads raw_key/raw_nonce written by other threads
        # without a barrier; here it decodes key and nonce from the text itself.
        chacha_crypt(result, text_keystream_size ÷ Int32(2), text_key, text_nonce, char_to_uint)
    end
    return nothing
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    char_to_uint = zeros(UInt8, 256)
    for i in 0:9; char_to_uint[i + Int('0') + 1] = i; end
    for i in 0:25; char_to_uint[i + Int('a') + 1] = i + 10; end
    for i in 0:25; char_to_uint[i + Int('A') + 1] = i + 10; end

    h_key = Vector{UInt8}("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
    h_nonce = Vector{UInt8}("0001020304050607")
    h_keystream = Vector{UInt8}("f798a189f195e66982105ffb640bb7757f579da31602fc93ec01ac56f85ac3c134a4547b733b46413042c9440049176905d3be59ea1c53f15916155c2be8241a38008b9a26bc35941e2444177c8ade6689de95264986d95889fb60e84629c9bd9a5acb1cc118be563eb9b3a4a472f82e09a7e778492b562ef7130e88dfe031c79db9d4f7c7a899151b9a475032b63fc385245fe054e3dd5a97a5f576fe064025d3ce042c566ab2c507b138db853e3d6959660996546cc9c4a6eafdc777c040d70eaf46f76dad3979e5c5360c3317166a1c894c94a371876a94df7628fe4eaaf2ccb27d5aaae0ad7ad0f9d4b6ad3b54098746d4524d38407a6deb3ab78fab78c9")

    key_len = Int32(length(h_key))
    nonce_len = Int32(length(h_nonce))
    keystream_len = Int32(length(h_keystream))
    result_len = keystream_len ÷ 2

    result = Vector{UInt8}(undef, result_len)
    raw_keystream = Vector{UInt8}(undef, result_len)

    d_char_to_uint = JACC.array(char_to_uint)
    d_key = JACC.array(h_key)
    d_raw_key = JACC.array(UInt8, key_len ÷ 2)
    d_nonce = JACC.array(h_nonce)
    d_raw_nonce = JACC.array(UInt8, nonce_len ÷ 2)
    d_keystream = JACC.array(h_keystream)
    d_raw_keystream = JACC.array(UInt8, Int(result_len))
    d_result = JACC.array(UInt8, Int(result_len))

    run!() = begin
        fill!(d_result, 0x00)  # cudaMemset
        JACC.parallel_for(range = NTHREADS, f = test_keystreams,
                          args = (d_key, d_nonce, d_keystream, d_char_to_uint,
                                  d_raw_key, d_raw_nonce, d_raw_keystream, d_result,
                                  key_len, nonce_len, keystream_len),
                          sync = false, threads = NTHREADS, shmem_size = 0)
    end

    run!()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            run!()
        end
    end
    @printf("Average execution time of kernels: %f (us)\n", (Float32(t) * 1.0f-3) / repeat)

    copyto!(result, d_result)
    copyto!(raw_keystream, d_raw_keystream)

    error = result != raw_keystream
    println(error ? "FAIL" : "PASS")
    return 0
end

main(ARGS)
