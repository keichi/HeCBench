# aes: AES-128 encryption/decryption of a grayscale BMP image, one 16-byte
# block per work item. Ported from aes-omp (output and launch shape follow
# aes-cuda).
# Usage: julia --project=../jacc-common main.jl <iterations> <0 or 1> <path to bitmap image file>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const sbox = UInt8[
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16]

const rsbox = UInt8[
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d]

const Rcon = UInt8[
    0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a,
    0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39,
    0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a]
# (only the first entries of the original's 255-entry table are reachable for AES-128)

# ---------------------------------------------------------------- kernels
# A uchar4 is kept packed in a UInt32 (x in the low byte, as in memory).
# The original's 4-thread block (one uchar4 row of the state per thread,
# exchanged through __shared__ block0/block1) becomes one work item holding
# the 4 rows in registers.

# galoisMultiplication applied to the 4 bytes of a packed uchar4 at once
# (the coefficient b is the same for all four components).
@inline function gmul4(a::UInt32, b8::UInt8)
    b = UInt32(b8)
    p = UInt32(0)
    for _ in 1:8
        if (b & 0x1) == 0x1
            p ⊻= a
        end
        hi = a & 0x80808080
        a = ((a & 0x7f7f7f7f) << 1) ⊻ ((hi >> 7) * 0x1b)
        b >>= 1
    end
    return p
end

@inline function sbox_read(SBox, v::UInt32)
    @inbounds begin
        x = UInt32(SBox[(v & 0xff) + 1])
        y = UInt32(SBox[((v >> 8) & 0xff) + 1])
        z = UInt32(SBox[((v >> 16) & 0xff) + 1])
        w = UInt32(SBox[(v >> 24) + 1])
    end
    return x | (y << 8) | (z << 16) | (w << 24)
end

# shiftRows(row, j): j times r = r.yzwx; shiftRowsInv: j times r = r.wxyz
@inline shift_rows(v::UInt32, j) = bitrotate(v, -8 * j)
@inline shift_rows_inv(v::UInt32, j) = bitrotate(v, 8 * j)

# mixColumns(block, galiosCoeff, j): XOR over k of gm(block[k], coeff[(k + 4 - j) % 4])
@inline function mix_columns(b0, b1, b2, b3, c0, c1, c2, c3, j)
    c = (c0, c1, c2, c3)
    @inbounds return gmul4(b0, c[(4 - j) % 4 + 1]) ⊻ gmul4(b1, c[(5 - j) % 4 + 1]) ⊻
                     gmul4(b2, c[(6 - j) % 4 + 1]) ⊻ gmul4(b3, c[(7 - j) % 4 + 1])
end

function aes_encrypt(i, output, input, roundKey, SBox, rounds::UInt32)
    base = (i - 1) * 4
    @inbounds begin
        s0 = input[base + 1] ⊻ roundKey[1]
        s1 = input[base + 2] ⊻ roundKey[2]
        s2 = input[base + 3] ⊻ roundKey[3]
        s3 = input[base + 4] ⊻ roundKey[4]
    end
    for r in UInt32(1):rounds-UInt32(1)
        s0 = shift_rows(sbox_read(SBox, s0), 0)
        s1 = shift_rows(sbox_read(SBox, s1), 1)
        s2 = shift_rows(sbox_read(SBox, s2), 2)
        s3 = shift_rows(sbox_read(SBox, s3), 3)
        t0 = mix_columns(s0, s1, s2, s3, 0x2, 0x3, 0x1, 0x1, 0)
        t1 = mix_columns(s0, s1, s2, s3, 0x2, 0x3, 0x1, 0x1, 1)
        t2 = mix_columns(s0, s1, s2, s3, 0x2, 0x3, 0x1, 0x1, 2)
        t3 = mix_columns(s0, s1, s2, s3, 0x2, 0x3, 0x1, 0x1, 3)
        k = r * 4
        @inbounds begin
            s0 = t0 ⊻ roundKey[k + 1]
            s1 = t1 ⊻ roundKey[k + 2]
            s2 = t2 ⊻ roundKey[k + 3]
            s3 = t3 ⊻ roundKey[k + 4]
        end
    end
    k = rounds * 4
    @inbounds begin
        output[base + 1] = shift_rows(sbox_read(SBox, s0), 0) ⊻ roundKey[k + 1]
        output[base + 2] = shift_rows(sbox_read(SBox, s1), 1) ⊻ roundKey[k + 2]
        output[base + 3] = shift_rows(sbox_read(SBox, s2), 2) ⊻ roundKey[k + 3]
        output[base + 4] = shift_rows(sbox_read(SBox, s3), 3) ⊻ roundKey[k + 4]
    end
    return nothing
end

function aes_decrypt(i, output, input, roundKey, SBox, rounds::UInt32)
    base = (i - 1) * 4
    k = rounds * 4
    @inbounds begin
        s0 = input[base + 1] ⊻ roundKey[k + 1]
        s1 = input[base + 2] ⊻ roundKey[k + 2]
        s2 = input[base + 3] ⊻ roundKey[k + 3]
        s3 = input[base + 4] ⊻ roundKey[k + 4]
    end
    r = rounds - UInt32(1)
    while r > UInt32(0)
        k = r * 4
        @inbounds begin
            t0 = sbox_read(SBox, shift_rows_inv(s0, 0)) ⊻ roundKey[k + 1]
            t1 = sbox_read(SBox, shift_rows_inv(s1, 1)) ⊻ roundKey[k + 2]
            t2 = sbox_read(SBox, shift_rows_inv(s2, 2)) ⊻ roundKey[k + 3]
            t3 = sbox_read(SBox, shift_rows_inv(s3, 3)) ⊻ roundKey[k + 4]
        end
        s0 = mix_columns(t0, t1, t2, t3, 0xe, 0xb, 0xd, 0x9, 0)
        s1 = mix_columns(t0, t1, t2, t3, 0xe, 0xb, 0xd, 0x9, 1)
        s2 = mix_columns(t0, t1, t2, t3, 0xe, 0xb, 0xd, 0x9, 2)
        s3 = mix_columns(t0, t1, t2, t3, 0xe, 0xb, 0xd, 0x9, 3)
        r -= UInt32(1)
    end
    @inbounds begin
        output[base + 1] = sbox_read(SBox, shift_rows_inv(s0, 0)) ⊻ roundKey[1]
        output[base + 2] = sbox_read(SBox, shift_rows_inv(s1, 1)) ⊻ roundKey[2]
        output[base + 3] = sbox_read(SBox, shift_rows_inv(s2, 2)) ⊻ roundKey[3]
        output[base + 4] = sbox_read(SBox, shift_rows_inv(s3, 3)) ⊻ roundKey[4]
    end
    return nothing
end

# ---------------------------------------------------------------- host reference (reference.cpp)

function galoisMultiplication(a::UInt8, b::UInt8)
    p = 0x00
    for _ in 1:8
        if (b & 0x01) == 0x01
            p ⊻= a
        end
        hiBitSet = a & 0x80
        a <<= 1
        if hiBitSet == 0x80
            a ⊻= 0x1b
        end
        b >>= 1
    end
    return p
end

function mixColumn!(column, c0, c3, c2, c1)
    cpy = copy(column)
    for n in 0:3
        column[n+1] = galoisMultiplication(cpy[n+1], c0) ⊻
                      galoisMultiplication(cpy[(n+3)%4+1], c3) ⊻
                      galoisMultiplication(cpy[(n+2)%4+1], c2) ⊻
                      galoisMultiplication(cpy[(n+1)%4+1], c1)
    end
end

function mixColumns!(state, inverse)
    column = zeros(UInt8, 4)
    for i in 0:3
        for j in 0:3
            column[j+1] = state[j*4+i+1]
        end
        if inverse
            mixColumn!(column, 0x0e, 0x09, 0x0d, 0x0b)  # mixColumnInv
        else
            mixColumn!(column, 0x02, 0x01, 0x01, 0x03)
        end
        for j in 0:3
            state[j*4+i+1] = column[j+1]
        end
    end
end

function subBytes!(state, inverse, keySize)
    for i in 1:keySize
        state[i] = inverse ? rsbox[state[i]+1] : sbox[state[i]+1]
    end
end

function shiftRows!(state, inverse)
    for i in 0:3
        row = @view state[i*4+1:i*4+4]
        for _ in 1:i
            if inverse  # shiftRowInv
                tmp = row[4]; row[4] = row[3]; row[3] = row[2]; row[2] = row[1]; row[1] = tmp
            else        # shiftRow
                tmp = row[1]; row[1] = row[2]; row[2] = row[3]; row[3] = row[4]; row[4] = tmp
            end
        end
    end
end

function addRoundKey!(state, rKey, off, keySize)
    for i in 1:keySize
        state[i] = state[i] ⊻ rKey[off+i]
    end
end

function aesMain!(state, rKey, rounds, decrypt, keySize)
    addRoundKey!(state, rKey, 0, keySize)
    for i in 1:rounds-1
        subBytes!(state, decrypt, keySize)
        shiftRows!(state, decrypt)
        mixColumns!(state, decrypt)
        addRoundKey!(state, rKey, keySize * i, keySize)
    end
    subBytes!(state, decrypt, keySize)
    shiftRows!(state, decrypt)
    addRoundKey!(state, rKey, keySize * rounds, keySize)
end

function aesMainInv!(state, rKey, rounds, decrypt, keySize)
    addRoundKey!(state, rKey, keySize * rounds, keySize)
    for i in rounds-1:-1:1
        shiftRows!(state, decrypt)
        subBytes!(state, decrypt, keySize)
        addRoundKey!(state, rKey, keySize * i, keySize)
        mixColumns!(state, decrypt)
    end
    shiftRows!(state, decrypt)
    subBytes!(state, decrypt, keySize)
    addRoundKey!(state, rKey, 0, keySize)
end

function reference!(output, input, rKey, width, height, inverse, rounds, keySize)
    block = zeros(UInt8, 16)
    for blocky in 0:height÷4-1, blockx in 0:width÷4-1
        base = ((blocky * width ÷ 4) + blockx) * keySize
        for n in 1:16
            block[n] = input[base+n]
        end
        if inverse
            aesMainInv!(block, rKey, rounds, inverse, keySize)
        else
            aesMain!(block, rKey, rounds, inverse, keySize)
        end
        for n in 1:16
            output[base+n] = block[n]
        end
    end
end

# ---------------------------------------------------------------- utils.cpp

# SDKBitMap::load (copy of urng-jacc's load_bmp): 8- or 24-bit uncompressed
# BMP as packed uchar4 pixels; nothing on failure (width stays 0).
function load_bmp(path)
    isfile(path) || return nothing
    io = IOBuffer(read(path))
    length(io.data) < 54 && return nothing
    id = read(io, Int16); size = read(io, Int32); read(io, Int16); read(io, Int16); offset = read(io, Int32)
    id != 19778 && return nothing
    read(io, Int32); width = read(io, Int32); height = read(io, Int32)
    read(io, Int16); bitsPerPixel = read(io, Int16); compression = read(io, UInt32)
    for _ in 1:5; read(io, Int32); end
    compression != 0 && return nothing
    (bitsPerPixel != 8 && bitsPerPixel != 24) && return nothing
    if width > 16384 || height > 16384
        println("Image size exceeds the maximum allowed.")
        return nothing
    end
    sizeBuffer = size - offset
    if width * height * (bitsPerPixel ÷ 8) != sizeBuffer
        println("This is not a valid bitmap file.")
        return nothing
    end
    colors = bitsPerPixel == 8 ? [read(io, UInt32) for _ in 1:256] : UInt32[]
    bytesavailable(io) < sizeBuffer && return nothing
    tmp = read(io, sizeBuffer)
    pixels = fill(0xffffffff, Int(width) * Int(height))
    index = 1
    for y in 0:height-1
        for x in 0:width-1
            if bitsPerPixel == 8
                pixels[y * width + x + 1] = colors[tmp[index] + 1]
                index += 1
            else  # BGR -> z, y, x
                b, g, r = tmp[index], tmp[index+1], tmp[index+2]
                index += 3
                pixels[y * width + x + 1] = 0xff000000 | UInt32(b) << 16 | UInt32(g) << 8 | UInt32(r)
            end
        end
        index += (4 - (3 * width) % 4) % 4
    end
    return pixels, Int(width), Int(height)
end

function convertColorToGray(pixels)
    # gray = (0.3*R + 0.59*G + 0.11*B), in float
    return [unsafe_trunc(Int32, Float32(p & 0xff) * 0.3f0 + Float32((p >> 8) & 0xff) * 0.59f0 +
                                Float32((p >> 16) & 0xff) * 0.11f0) % UInt8 for p in pixels]
end

convertGrayToGray(pixels) = [(p & 0xff) % UInt8 for p in pixels]

function keyExpansion(key, keySize, explandedKeySize)
    expandedKey = zeros(UInt8, explandedKeySize)
    expandedKey[1:keySize] .= key
    currentSize = keySize
    rConIteration = 1
    temp = zeros(UInt8, 4)
    while currentSize < explandedKeySize
        for i in 1:4
            temp[i] = expandedKey[currentSize-4+i]
        end
        if currentSize % keySize == 0  # core(temp, rConIteration++)
            c = temp[1]; temp[1] = temp[2]; temp[2] = temp[3]; temp[3] = temp[4]; temp[4] = c
            for i in 1:4
                temp[i] = sbox[temp[i]+1]
            end
            temp[1] ⊻= Rcon[rConIteration+1]
            rConIteration += 1
        end
        for i in 1:4
            expandedKey[currentSize+1] = expandedKey[currentSize-keySize+1] ⊻ temp[i]
            currentSize += 1
        end
    end
    return expandedKey
end

# ---------------------------------------------------------------- main

function main(args)
    if length(args) != 3
        @printf("Usage: %s <iterations> <0 or 1> <path to bitmap image file>\n", PROGRAM_FILE)
        println("0=encrypt, 1=decrypt")
        exit(1)
    end
    keySizeBits = 128
    rounds = 10
    seed = 123

    iterations = parse(Int, args[1])
    decrypt = parse(Int, args[2]) != 0
    filePath = args[3]

    bmp = load_bmp(filePath)
    bmp === nothing && exit(1)
    pixels, width, height = bmp
    (width <= 0 || height <= 0) && exit(1)
    println("Image width and height: ", width, " ", height)

    sizeBytes = width * height
    input = decrypt ? convertGrayToGray(pixels) : convertColorToGray(pixels)

    keySize = keySizeBits ÷ 8
    # fillRandom<uchar>(key, keySize, 1, 0, 255, seed)
    g = CRand(seed)
    range = 256.0
    key = [unsafe_trunc(Int32, range * crand(g) / (Float64(HeCBenchJACC.RAND_MAX) + 1.0)) % UInt8 for _ in 1:keySize]

    explandedKeySize = (rounds + 1) * keySize
    expandedKey = keyExpansion(key, keySize, explandedKeySize)
    roundKey = zeros(UInt8, explandedKeySize)
    for n in 0:rounds  # createRoundKey
        for i in 0:3, j in 0:3
            roundKey[keySize*n+i+j*4+1] = expandedKey[keySize*n+i*4+j+1]
        end
    end

    output = zeros(UInt8, sizeBytes)

    println("Executing kernel for ", iterations, " iterations")
    println("-------------------------------------------")

    inputBuffer = JACC.array(collect(reinterpret(UInt32, input)))
    outputBuffer = JACC.array(UInt32, sizeBytes ÷ 4)
    rKeyBuffer = JACC.array(collect(reinterpret(UInt32, roundKey)))
    boxBuffer = JACC.array(decrypt ? rsbox : sbox)
    nblocks = (width ÷ 4) * (height ÷ 4)  # grid (width/4, height/4) of 4-thread blocks
    kernel = decrypt ? aes_decrypt : aes_encrypt
    launch() = JACC.parallel_for(range = nblocks, f = kernel,
        args = (outputBuffer, inputBuffer, rKeyBuffer, boxBuffer, UInt32(rounds)), sync = false, shmem_size = 0)

    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:iterations
            launch()
        end
    end
    @printf("Average kernel execution time %g (s)\n", (Float32(time) * 1.0f-9) / Float32(iterations))

    copyto!(output, reinterpret(UInt8, Array(outputBuffer)))

    verificationOutput = zeros(UInt8, sizeBytes)
    reference!(verificationOutput, input, roundKey, width, height, decrypt, rounds, keySize)

    println(output == verificationOutput ? "Pass" : "Fail")
end

main(ARGS)
