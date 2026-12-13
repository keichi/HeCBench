# BitCracker (BitLocker user-password hashing benchmark): a chain of SHA-256
# compressions per candidate password, then AES-256 (lookup-table) and a MAC
# comparison. Ported from src/bitcracker-cuda (attack.cu, w_blocks.cu, sha256.h,
# aes.h). The CUDA LOP3LUT_XOR/XORAND/ANDOR are the standard SHA-256
# Ch/Maj/xor truth tables, so they map to plain bit ops; __byte_perm(x,0,0x0123)
# is bswap. No shared memory, atomics or warp features -> tier A (one work item
# per 0x100000 hash block in w_block, one per password in the attack kernel).

const NUM_HASH_BLOCKS = 0x100000
const PSWD_NUM_UINT32 = 32
const PSWD_NUM_CHAR = 64
const HASH_BLOCK_NUM_UINT32 = 64

# ---- SHA-256 primitives (UInt32) ----
@inline bigsig0(x::UInt32) = bitrotate(x, -2)  ⊻ bitrotate(x, -13) ⊻ bitrotate(x, -22)
@inline bigsig1(x::UInt32) = bitrotate(x, -6)  ⊻ bitrotate(x, -11) ⊻ bitrotate(x, -25)
@inline smallsig0(x::UInt32) = bitrotate(x, -7)  ⊻ bitrotate(x, -18) ⊻ (x >> 3)
@inline smallsig1(x::UInt32) = bitrotate(x, -17) ⊻ bitrotate(x, -19) ⊻ (x >> 10)
@inline chf(e::UInt32, f::UInt32, g::UInt32) = g ⊻ (e & (f ⊻ g))
@inline majf(a::UInt32, b::UInt32, c::UInt32) = (a & (b | c)) | (b & c)
@inline xor3(a::UInt32, b::UInt32, c::UInt32) = a ⊻ b ⊻ c

const KSHA = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2
)

# Codegen: 64 SHA-256 rounds over state locals a..h, pulling W[i] from wexpr(i) (0-based i).
function round_block(wexpr)
    blk = Expr(:block)
    for i in 0:63
        W = wexpr(i)
        K = KSHA[i + 1]
        sy = (n) -> Symbol("x", i, "_", n)
        push!(blk.args, quote
            $(sy(1)) = h + bigsig1(e) + chf(e, f, g) + $(K) + $(W)
            $(sy(2)) = d + $(sy(1))
            $(sy(3)) = $(sy(1)) + bigsig0(a) + majf(a, b, c)
            h = g; g = f; f = e; e = $(sy(2)); d = c; c = b; b = a; a = $(sy(3))
        end)
    end
    blk
end

# Message schedule: w_1..w_64 from the 16-word block m.
function sched_block()
    blk = Expr(:block)
    for i in 1:16
        push!(blk.args, :( $(Symbol("w_", i)) = m[$i] ))
    end
    for t in 17:64
        push!(blk.args, :( $(Symbol("w_", t)) =
            $(Symbol("w_", t - 16)) + smallsig0($(Symbol("w_", t - 15))) +
            $(Symbol("w_", t - 7)) + smallsig1($(Symbol("w_", t - 2))) ))
    end
    blk
end

# Full compression computing its own schedule; returns st .+ digest.
@eval @inline function compress_sched(st::NTuple{8,UInt32}, m::NTuple{16,UInt32})
    a, b, c, d, e, f, g, h = st
    $(sched_block())
    $(round_block(i -> Symbol("w_", i + 1)))
    return (st[1] + a, st[2] + b, st[3] + c, st[4] + d,
            st[5] + e, st[6] + f, st[7] + g, st[8] + h)
end

# Compression with a precomputed W block: W[0..3] = v0..v3, W[4..63] from warr[base+i].
@eval @inline function compress_pre(st::NTuple{8,UInt32}, v0::UInt32, v1::UInt32,
                                    v2::UInt32, v3::UInt32, warr, base::Int32)
    a, b, c, d, e, f, g, h = st
    @inbounds begin
        $(round_block(i -> i == 0 ? :v0 : i == 1 ? :v1 : i == 2 ? :v2 : i == 3 ? :v3 :
                           :(warr[base + $(i) + 1])))
    end
    return (st[1] + a, st[2] + b, st[3] + c, st[4] + d,
            st[5] + e, st[6] + f, st[7] + g, st[8] + h)
end

const IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
            0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)

# ---- AES-256 encryption (table-based), straight port of attack.cu encrypt() ----
@inline function encrypt(k0::UInt32, k1::UInt32, k2::UInt32, k3::UInt32,
                         k4::UInt32, k5::UInt32, k6::UInt32, k7::UInt32,
                         m0::UInt32, m1::UInt32, m2::UInt32, m3::UInt32,
                         TS0, TS1, TS2, TS3)
    local local_key0, local_key1, local_key2, local_key3
    local local_key4, local_key5, local_key6, local_key7
    local enc_schedule0, enc_schedule1, enc_schedule2, enc_schedule3
    local enc_schedule4, enc_schedule5, enc_schedule6, enc_schedule7
    @inbounds begin
    local_key0 = k0;
    local_key1 = k1;
    local_key2 = k2;
    local_key3 = k3;
    local_key4 = k4;
    local_key5 = k5;
    local_key6 = k6;
    local_key7 = k7;
    enc_schedule0 = bswap(m0) ⊻ local_key0;
    enc_schedule1 = bswap(m1) ⊻ local_key1;
    enc_schedule2 = bswap(m2) ⊻ local_key2;
    enc_schedule3 = bswap(m3) ⊻ local_key3;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x01000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x02000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x04000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x08000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x10000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x20000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = xor3(xor3(TS0[(enc_schedule4 >> 24)+1], TS1[((enc_schedule5 >> 16) & 0xFF)+1], TS2[((enc_schedule6 >> 8) & 0xFF)+1]) , TS3[(enc_schedule7 & 0xFF)+1] , local_key0);
    enc_schedule1 = xor3(xor3(TS0[(enc_schedule5 >> 24)+1], TS1[((enc_schedule6 >> 16) & 0xFF)+1], TS2[((enc_schedule7 >> 8) & 0xFF)+1]) , TS3[(enc_schedule4 & 0xFF)+1] , local_key1);
    enc_schedule2 = xor3(xor3(TS0[(enc_schedule6 >> 24)+1], TS1[((enc_schedule7 >> 16) & 0xFF)+1], TS2[((enc_schedule4 >> 8) & 0xFF)+1]) , TS3[(enc_schedule5 & 0xFF)+1] , local_key2);
    enc_schedule3 = xor3(xor3(TS0[(enc_schedule7 >> 24)+1], TS1[((enc_schedule4 >> 16) & 0xFF)+1], TS2[((enc_schedule5 >> 8) & 0xFF)+1]) , TS3[(enc_schedule6 & 0xFF)+1] , local_key3);
    local_key4 ⊻= (TS3[((local_key3 >> 24)       )+1] & 0xFF000000) ⊻
    (TS0[((local_key3 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key3 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS2[((local_key3      ) & 0xFF)+1] & 0x000000FF);
    local_key5 ⊻= local_key4;
    local_key6 ⊻= local_key5;
    local_key7 ⊻= local_key6;
    enc_schedule4 = xor3(xor3(TS0[(enc_schedule0 >> 24)+1], TS1[((enc_schedule1 >> 16) & 0xFF)+1], TS2[((enc_schedule2 >> 8) & 0xFF)+1]) , TS3[(enc_schedule3 & 0xFF)+1] , local_key4);
    enc_schedule5 = xor3(xor3(TS0[(enc_schedule1 >> 24)+1], TS1[((enc_schedule2 >> 16) & 0xFF)+1], TS2[((enc_schedule3 >> 8) & 0xFF)+1]) , TS3[(enc_schedule0 & 0xFF)+1] , local_key5);
    enc_schedule6 = xor3(xor3(TS0[(enc_schedule2 >> 24)+1], TS1[((enc_schedule3 >> 16) & 0xFF)+1], TS2[((enc_schedule0 >> 8) & 0xFF)+1]) , TS3[(enc_schedule1 & 0xFF)+1] , local_key6);
    enc_schedule7 = xor3(xor3(TS0[(enc_schedule3 >> 24)+1], TS1[((enc_schedule0 >> 16) & 0xFF)+1], TS2[((enc_schedule1 >> 8) & 0xFF)+1]) , TS3[(enc_schedule2 & 0xFF)+1] , local_key7);
    local_key0 ⊻= (TS2[((local_key7 >> 24)       )+1] & 0x000000FF) ⊻
    (TS3[((local_key7 >> 16) & 0xFF)+1] & 0xFF000000) ⊻
    (TS0[((local_key7 >>  8) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS1[((local_key7      ) & 0xFF)+1] & 0x0000FF00) ⊻ 0x40000000;
    local_key1 ⊻= local_key0;
    local_key2 ⊻= local_key1;
    local_key3 ⊻= local_key2;
    enc_schedule0 = (TS2[((enc_schedule4 >> 24)       )+1] & 0xFF000000) ⊻
    (TS3[((enc_schedule5 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS0[((enc_schedule6 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS1[((enc_schedule7      ) & 0xFF)+1] & 0x000000FF) ⊻ local_key0;
    enc_schedule1 = (TS2[((enc_schedule5 >> 24)       )+1] & 0xFF000000) ⊻
    (TS3[((enc_schedule6 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS0[((enc_schedule7 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS1[((enc_schedule4      ) & 0xFF)+1] & 0x000000FF) ⊻ local_key1;
    enc_schedule2 = (TS2[((enc_schedule6 >> 24)       )+1] & 0xFF000000) ⊻
    (TS3[((enc_schedule7 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS0[((enc_schedule4 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS1[((enc_schedule5      ) & 0xFF)+1] & 0x000000FF) ⊻ local_key2;
    enc_schedule3 = (TS2[((enc_schedule7 >> 24)       )+1] & 0xFF000000) ⊻
    (TS3[((enc_schedule4 >> 16) & 0xFF)+1] & 0x00FF0000) ⊻
    (TS0[((enc_schedule5 >>  8) & 0xFF)+1] & 0x0000FF00) ⊻
    (TS1[((enc_schedule6      ) & 0xFF)+1] & 0x000000FF) ⊻ local_key3;
    end
    return (bswap(enc_schedule0), bswap(enc_schedule1), bswap(enc_schedule2), bswap(enc_schedule3))
end

# ---- w_block kernel: SHA-256 message schedule of salt||counter||padding ----
@eval @inline function w_block_kernel(i, warr, s0::UInt32, s1::UInt32, s2::UInt32, s3::UInt32, n::Int32)
    tid = Int32(i - 1)
    if tid < n
        cword = bswap(reinterpret(UInt32, tid))
        m = (s0, s1, s2, s3, cword, 0x00000000, 0x80000000, 0x00000000,
             0x00000000, 0x00000000, 0x00000000, 0x00000000,
             0x00000000, 0x00000000, 0x00000000, 0x000002C0)
        $(sched_block())
        base = tid * Int32(HASH_BLOCK_NUM_UINT32)
        @inbounds begin
            $(let blk = Expr(:block)
                for t in 1:64
                    push!(blk.args, :( warr[base + $(t)] = $(Symbol("w_", t)) ))
                end
                blk
            end)
        end
    end
    return nothing
end

@inline keyb(kb::UInt8, x::UInt32, sh) = UInt32(kb ⊻ ((x >> sh) % UInt8))

# ---- the attack kernel: one work item per candidate password ----
function decrypt_kernel(i, found, npswd::Int32, nblocks::Int32,
                        vmkKey, mac, vmkIVw, macIVw, cmacIVw,
                        v0::UInt32, v1::UInt32, v2::UInt32, v3::UInt32,
                        pswd, warr, TS0, TS1, TS2, TS3)
    tid = Int32(i - 1)
    tid >= npswd && return nothing
    indexW = tid * Int32(PSWD_NUM_UINT32)

    # FIRST HASH (1 or 2 blocks depending on password length)
    @inbounds begin
        p14 = pswd[indexW + 15]           # schedule14 (0-based 14)
        redo = p14 != 0xFFFFFFFF
        m1 = (pswd[indexW + 1], pswd[indexW + 2], pswd[indexW + 3], pswd[indexW + 4],
              pswd[indexW + 5], pswd[indexW + 6], pswd[indexW + 7], pswd[indexW + 8],
              pswd[indexW + 9], pswd[indexW + 10], pswd[indexW + 11], pswd[indexW + 12],
              pswd[indexW + 13], pswd[indexW + 14], redo ? p14 : 0x00000000, pswd[indexW + 16])
        fh = compress_sched(IV, m1)
        if redo
            m2 = (pswd[indexW + 17], pswd[indexW + 18], pswd[indexW + 19], pswd[indexW + 20],
                  pswd[indexW + 21], pswd[indexW + 22], pswd[indexW + 23], pswd[indexW + 24],
                  pswd[indexW + 25], pswd[indexW + 26], pswd[indexW + 27], pswd[indexW + 28],
                  pswd[indexW + 29], pswd[indexW + 30], pswd[indexW + 31], pswd[indexW + 32])
            fh = compress_sched(fh, m2)
        end
    end

    # SECOND HASH: SHA-256 of the 32-byte first hash
    m2nd = (fh[1], fh[2], fh[3], fh[4], fh[5], fh[6], fh[7], fh[8],
            0x80000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000100)
    fh = compress_sched(IV, m2nd)

    # LOOP HASH
    hash = (0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000)
    j = Int32(0)
    while j < nblocks
        blk = (hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7], hash[8],
               fh[1], fh[2], fh[3], fh[4], fh[5], fh[6], fh[7], fh[8])
        mid = compress_sched(IV, blk)
        hash = compress_pre(mid, v0, v1, v2, v3, warr, j * Int32(HASH_BLOCK_NUM_UINT32))
        j += Int32(1)
    end

    h0, h1, h2, h3, h4, h5, h6, h7 = hash

    # MAC COMPARISON
    @inbounds begin
        a = vmkIVw[1]; b = vmkIVw[2]; c = vmkIVw[3]; d = vmkIVw[4]
        s00, s01, s02, s03 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, a, b, c, d, TS0, TS1, TS2, TS3)
        s00 = (keyb(vmkKey[4], s00, 24) << 24) | (keyb(vmkKey[3], s00, 16) << 16) | (keyb(vmkKey[2], s00, 8) << 8) | keyb(vmkKey[1], s00, 0)
        s01 = (keyb(vmkKey[8], s01, 24) << 24) | (keyb(vmkKey[7], s01, 16) << 16) | (keyb(vmkKey[6], s01, 8) << 8) | keyb(vmkKey[5], s01, 0)
        s02 = (keyb(vmkKey[12], s02, 24) << 24) | (keyb(vmkKey[11], s02, 16) << 16) | (keyb(vmkKey[10], s02, 8) << 8) | keyb(vmkKey[9], s02, 0)
        s03 = (keyb(vmkKey[16], s03, 24) << 24) | (keyb(vmkKey[15], s03, 16) << 16) | (keyb(vmkKey[14], s03, 8) << 8) | keyb(vmkKey[13], s03, 0)
        d += 0x01000000
        s04, s05, s06, s07 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, a, b, c, d, TS0, TS1, TS2, TS3)
        s04 = (keyb(vmkKey[20], s04, 24) << 24) | (keyb(vmkKey[19], s04, 16) << 16) | (keyb(vmkKey[18], s04, 8) << 8) | keyb(vmkKey[17], s04, 0)
        s05 = (keyb(vmkKey[24], s05, 24) << 24) | (keyb(vmkKey[23], s05, 16) << 16) | (keyb(vmkKey[22], s05, 8) << 8) | keyb(vmkKey[21], s05, 0)
        s06 = (keyb(vmkKey[28], s06, 24) << 24) | (keyb(vmkKey[27], s06, 16) << 16) | (keyb(vmkKey[26], s06, 8) << 8) | keyb(vmkKey[25], s06, 0)
        s07 = (keyb(vmkKey[32], s07, 24) << 24) | (keyb(vmkKey[31], s07, 16) << 16) | (keyb(vmkKey[30], s07, 8) << 8) | keyb(vmkKey[29], s07, 0)
        d += 0x01000000
        s08, s09, s10, s11 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, a, b, c, d, TS0, TS1, TS2, TS3)
        s08 = (keyb(vmkKey[36], s08, 24) << 24) | (keyb(vmkKey[35], s08, 16) << 16) | (keyb(vmkKey[34], s08, 8) << 8) | keyb(vmkKey[33], s08, 0)
        s09 = (keyb(vmkKey[40], s09, 24) << 24) | (keyb(vmkKey[39], s09, 16) << 16) | (keyb(vmkKey[38], s09, 8) << 8) | keyb(vmkKey[37], s09, 0)
        s10 = (keyb(vmkKey[44], s10, 24) << 24) | (keyb(vmkKey[43], s10, 16) << 16) | (keyb(vmkKey[42], s10, 8) << 8) | keyb(vmkKey[41], s10, 0)

        s16, s17, s18, s19 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, macIVw[1], macIVw[2], macIVw[3], macIVw[4], TS0, TS1, TS2, TS3)
        s12, s13, s14, s15 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, cmacIVw[1], cmacIVw[2], cmacIVw[3], cmacIVw[4], TS0, TS1, TS2, TS3)

        s12, s13, s14, s15 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, s00 ⊻ s12, s01 ⊻ s13, s02 ⊻ s14, s03 ⊻ s15, TS0, TS1, TS2, TS3)
        s12, s13, s14, s15 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, s04 ⊻ s12, s05 ⊻ s13, s06 ⊻ s14, s07 ⊻ s15, TS0, TS1, TS2, TS3)
        s12, s13, s14, s15 = encrypt(h0, h1, h2, h3, h4, h5, h6, h7, s08 ⊻ s12, s09 ⊻ s13, s10 ⊻ s14, s15, TS0, TS1, TS2, TS3)

        c12 = (keyb(mac[4], s16, 24) << 24) | (keyb(mac[3], s16, 16) << 16) | (keyb(mac[2], s16, 8) << 8) | keyb(mac[1], s16, 0)
        c13 = (keyb(mac[8], s17, 24) << 24) | (keyb(mac[7], s17, 16) << 16) | (keyb(mac[6], s17, 8) << 8) | keyb(mac[5], s17, 0)
        c14 = (keyb(mac[12], s18, 24) << 24) | (keyb(mac[11], s18, 16) << 16) | (keyb(mac[10], s18, 8) << 8) | keyb(mac[9], s18, 0)
        c15 = (keyb(mac[16], s19, 24) << 24) | (keyb(mac[15], s19, 16) << 16) | (keyb(mac[14], s19, 8) << 8) | keyb(mac[13], s19, 0)

        if s12 == c12 && s13 == c13 && s14 == c14 && s15 == c15
            JACC.@atomic :monotonic found[1] += Int32(1)
        end
    end
    return nothing
end
