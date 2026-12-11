# secp256k1: sum of 512 precomputed secp256k1 curve points (affine + Jacobian
# addition, 10x26-bit field limbs) and a field inversion, in a single work item
# (<<<1, 1>>> in CUDA). Ported from secp256k1-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# secp256k1_fe: 10 limbs (C `uint n[10]`, n[0] first)
const FE = NTuple{10, UInt32}
const M = 0x03ffffff  # 0x3FFFFFFUL
const R0 = 0x00003d10
const R1 = 0x00000400

# fe_sqr_inner / fe_mul_inner: translated line by line from secp256k1-cuda/main.cu
@inline function fe_sqr(a::FE)
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = a
    d = UInt64(a1 * 0x00000002) * a10 + UInt64(a2 * 0x00000002) * a9 + UInt64(a3 * 0x00000002) * a8 + UInt64(a4 * 0x00000002) * a7 + UInt64(a5 * 0x00000002) * a6
    t9 = (d & M) % UInt32
    d >>= 26
    c = UInt64(a1) * a1
    d += UInt64(a2 * 0x00000002) * a10 + UInt64(a3 * 0x00000002) * a9 + UInt64(a4 * 0x00000002) * a8 + UInt64(a5 * 0x00000002) * a7 + UInt64(a6) * a6
    u0 = d & M
    d >>= 26
    c += u0 * R0
    t0 = (c & M) % UInt32
    c >>= 26
    c += u0 * R1
    c += UInt64(a1 * 0x00000002) * a2
    d += UInt64(a3 * 0x00000002) * a10 + UInt64(a4 * 0x00000002) * a9 + UInt64(a5 * 0x00000002) * a8 + UInt64(a6 * 0x00000002) * a7
    u1 = d & M
    d >>= 26
    c += u1 * R0
    t1 = (c & M) % UInt32
    c >>= 26
    c += u1 * R1
    c += UInt64(a1 * 0x00000002) * a3 + UInt64(a2) * a2
    d += UInt64(a4 * 0x00000002) * a10 + UInt64(a5 * 0x00000002) * a9 + UInt64(a6 * 0x00000002) * a8 + UInt64(a7) * a7
    u2 = d & M
    d >>= 26
    c += u2 * R0
    t2 = (c & M) % UInt32
    c >>= 26
    c += u2 * R1
    c += UInt64(a1 * 0x00000002) * a4 + UInt64(a2 * 0x00000002) * a3
    d += UInt64(a5 * 0x00000002) * a10 + UInt64(a6 * 0x00000002) * a9 + UInt64(a7 * 0x00000002) * a8
    u3 = d & M
    d >>= 26
    c += u3 * R0
    t3 = (c & M) % UInt32
    c >>= 26
    c += u3 * R1
    c += UInt64(a1 * 0x00000002) * a5 + UInt64(a2 * 0x00000002) * a4 + UInt64(a3) * a3
    d += UInt64(a6 * 0x00000002) * a10 + UInt64(a7 * 0x00000002) * a9 + UInt64(a8) * a8
    u4 = d & M
    d >>= 26
    c += u4 * R0
    t4 = (c & M) % UInt32
    c >>= 26
    c += u4 * R1
    c += UInt64(a1 * 0x00000002) * a6 + UInt64(a2 * 0x00000002) * a5 + UInt64(a3 * 0x00000002) * a4
    d += UInt64(a7 * 0x00000002) * a10 + UInt64(a8 * 0x00000002) * a9
    u5 = d & M
    d >>= 26
    c += u5 * R0
    t5 = (c & M) % UInt32
    c >>= 26
    c += u5 * R1
    c += UInt64(a1 * 0x00000002) * a7 + UInt64(a2 * 0x00000002) * a6 + UInt64(a3 * 0x00000002) * a5 + UInt64(a4) * a4
    d += UInt64(a8 * 0x00000002) * a10 + UInt64(a9) * a9
    u6 = d & M
    d >>= 26
    c += u6 * R0
    t6 = (c & M) % UInt32
    c >>= 26
    c += u6 * R1
    c += UInt64(a1 * 0x00000002) * a8 + UInt64(a2 * 0x00000002) * a7 + UInt64(a3 * 0x00000002) * a6 + UInt64(a4 * 0x00000002) * a5
    d += UInt64(a9 * 0x00000002) * a10
    u7 = d & M
    d >>= 26
    c += u7 * R0
    t7 = (c & M) % UInt32
    c >>= 26
    c += u7 * R1
    c += UInt64(a1 * 0x00000002) * a9 + UInt64(a2 * 0x00000002) * a8 + UInt64(a3 * 0x00000002) * a7 + UInt64(a4 * 0x00000002) * a6 + UInt64(a5) * a5
    d += UInt64(a10) * a10
    u8 = d & M
    d >>= 26
    c += u8 * R0
    r4 = (t3) % UInt32
    r5 = (t4) % UInt32
    r6 = (t5) % UInt32
    r7 = (t6) % UInt32
    r8 = (t7) % UInt32
    r9 = (c & M) % UInt32
    c >>= 26
    c += u8 * R1
    c += d * R0 + t9
    r10 = (c & (M >> 4)) % UInt32
    c >>= 22
    c += d * (R1 << 4)
    d = c * (R0 >> 4) + t0
    r1 = (d & M) % UInt32
    d >>= 26
    d += c * (R1 >> 4) + t1
    r2 = (d & M) % UInt32
    d >>= 26
    d += t2
    r3 = (d) % UInt32
    return (r1, r2, r3, r4, r5, r6, r7, r8, r9, r10)
end

@inline function fe_mul(a::FE, b::FE)
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = a
    b1, b2, b3, b4, b5, b6, b7, b8, b9, b10 = b
    d = UInt64(a1) * b10 + UInt64(a2) * b9 + UInt64(a3) * b8 + UInt64(a4) * b7 + UInt64(a5) * b6 + UInt64(a6) * b5 + UInt64(a7) * b4 + UInt64(a8) * b3 + UInt64(a9) * b2 + UInt64(a10) * b1
    t9 = (d & M) % UInt32
    d >>= 26
    c = UInt64(a1) * b1
    d += UInt64(a2) * b10 + UInt64(a3) * b9 + UInt64(a4) * b8 + UInt64(a5) * b7 + UInt64(a6) * b6 + UInt64(a7) * b5 + UInt64(a8) * b4 + UInt64(a9) * b3 + UInt64(a10) * b2
    u0 = d & M
    d >>= 26
    c += u0 * R0
    t0 = (c & M) % UInt32
    c >>= 26
    c += u0 * R1
    c += UInt64(a1) * b2 + UInt64(a2) * b1
    d += UInt64(a3) * b10 + UInt64(a4) * b9 + UInt64(a5) * b8 + UInt64(a6) * b7 + UInt64(a7) * b6 + UInt64(a8) * b5 + UInt64(a9) * b4 + UInt64(a10) * b3
    u1 = d & M
    d >>= 26
    c += u1 * R0
    t1 = (c & M) % UInt32
    c >>= 26
    c += u1 * R1
    c += UInt64(a1) * b3 + UInt64(a2) * b2 + UInt64(a3) * b1
    d += UInt64(a4) * b10 + UInt64(a5) * b9 + UInt64(a6) * b8 + UInt64(a7) * b7 + UInt64(a8) * b6 + UInt64(a9) * b5 + UInt64(a10) * b4
    u2 = d & M
    d >>= 26
    c += u2 * R0
    t2 = (c & M) % UInt32
    c >>= 26
    c += u2 * R1
    c += UInt64(a1) * b4 + UInt64(a2) * b3 + UInt64(a3) * b2 + UInt64(a4) * b1
    d += UInt64(a5) * b10 + UInt64(a6) * b9 + UInt64(a7) * b8 + UInt64(a8) * b7 + UInt64(a9) * b6 + UInt64(a10) * b5
    u3 = d & M
    d >>= 26
    c += u3 * R0
    t3 = (c & M) % UInt32
    c >>= 26
    c += u3 * R1
    c += UInt64(a1) * b5 + UInt64(a2) * b4 + UInt64(a3) * b3 + UInt64(a4) * b2 + UInt64(a5) * b1
    d += UInt64(a6) * b10 + UInt64(a7) * b9 + UInt64(a8) * b8 + UInt64(a9) * b7 + UInt64(a10) * b6
    u4 = d & M
    d >>= 26
    c += u4 * R0
    t4 = (c & M) % UInt32
    c >>= 26
    c += u4 * R1
    c += UInt64(a1) * b6 + UInt64(a2) * b5 + UInt64(a3) * b4 + UInt64(a4) * b3 + UInt64(a5) * b2 + UInt64(a6) * b1
    d += UInt64(a7) * b10 + UInt64(a8) * b9 + UInt64(a9) * b8 + UInt64(a10) * b7
    u5 = d & M
    d >>= 26
    c += u5 * R0
    t5 = (c & M) % UInt32
    c >>= 26
    c += u5 * R1
    c += UInt64(a1) * b7 + UInt64(a2) * b6 + UInt64(a3) * b5 + UInt64(a4) * b4 + UInt64(a5) * b3 + UInt64(a6) * b2 + UInt64(a7) * b1
    d += UInt64(a8) * b10 + UInt64(a9) * b9 + UInt64(a10) * b8
    u6 = d & M
    d >>= 26
    c += u6 * R0
    t6 = (c & M) % UInt32
    c >>= 26
    c += u6 * R1
    c += UInt64(a1) * b8 + UInt64(a2) * b7 + UInt64(a3) * b6 + UInt64(a4) * b5 + UInt64(a5) * b4 + UInt64(a6) * b3 + UInt64(a7) * b2 + UInt64(a8) * b1
    d += UInt64(a9) * b10 + UInt64(a10) * b9
    u7 = d & M
    d >>= 26
    c += u7 * R0
    t7 = (c & M) % UInt32
    c >>= 26
    c += u7 * R1
    c += UInt64(a1) * b9 + UInt64(a2) * b8 + UInt64(a3) * b7 + UInt64(a4) * b6 + UInt64(a5) * b5 + UInt64(a6) * b4 + UInt64(a7) * b3 + UInt64(a8) * b2 + UInt64(a9) * b1
    d += UInt64(a10) * b10
    u8 = d & M
    d >>= 26
    c += u8 * R0
    r4 = (t3) % UInt32
    r5 = (t4) % UInt32
    r6 = (t5) % UInt32
    r7 = (t6) % UInt32
    r8 = (t7) % UInt32
    r9 = (c & M) % UInt32
    c >>= 26
    c += u8 * R1
    c += d * R0 + t9
    r10 = (c & (M >> 4)) % UInt32
    c >>= 22
    c += d * (R1 << 4)
    d = c * (R0 >> 4) + t0
    r1 = (d & M) % UInt32
    d >>= 26
    d += c * (R1 >> 4) + t1
    r2 = (d & M) % UInt32
    d >>= 26
    d += t2
    r3 = (d) % UInt32
    return (r1, r2, r3, r4, r5, r6, r7, r8, r9, r10)
end

@inline function fe_from_storage(a::NTuple{8, UInt32})
    (a[1] & 0x03ffffff,
     a[1] >> 26 | ((a[2] << 6) & 0x03ffffff),
     a[2] >> 20 | ((a[3] << 12) & 0x03ffffff),
     a[3] >> 14 | ((a[4] << 18) & 0x03ffffff),
     a[4] >> 8 | ((a[5] << 24) & 0x03ffffff),
     (a[5] >> 2) & 0x03ffffff,
     a[5] >> 28 | ((a[6] << 4) & 0x03ffffff),
     a[6] >> 22 | ((a[7] << 10) & 0x03ffffff),
     a[7] >> 16 | ((a[8] << 16) & 0x03ffffff),
     a[8] >> 10)
end

@inline function fe_normalize_weak(r::FE)
    t0, t1, t2, t3, t4, t5, t6, t7, t8, t9 = r
    x = t9 >> 22; t9 &= 0x003fffff
    t0 += x * 0x000003d1; t1 += (x << 6)
    t1 += (t0 >> 26); t0 &= 0x03ffffff
    t2 += (t1 >> 26); t1 &= 0x03ffffff
    t3 += (t2 >> 26); t2 &= 0x03ffffff
    t4 += (t3 >> 26); t3 &= 0x03ffffff
    t5 += (t4 >> 26); t4 &= 0x03ffffff
    t6 += (t5 >> 26); t5 &= 0x03ffffff
    t7 += (t6 >> 26); t6 &= 0x03ffffff
    t8 += (t7 >> 26); t7 &= 0x03ffffff
    t9 += (t8 >> 26); t8 &= 0x03ffffff
    return (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9)
end

@inline fe_add(r::FE, a::FE) = r .+ a

# 0x3FFFC2FUL * 2 * (m + 1) - a->n[i], stored into a uint (wraps mod 2^32)
@inline function fe_negate(a::FE, m::UInt32)
    k = 0x00000002 * (m + 0x00000001)
    (0x03fffc2f * k - a[1], 0x03ffffbf * k - a[2], 0x03ffffff * k - a[3],
     0x03ffffff * k - a[4], 0x03ffffff * k - a[5], 0x03ffffff * k - a[6],
     0x03ffffff * k - a[7], 0x03ffffff * k - a[8], 0x03ffffff * k - a[9],
     0x003fffff * k - a[10])
end

@inline fe_mul_int(r::FE, a::UInt32) = r .* a

@inline fe_set_int(a::UInt32) = (a, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
                                 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000)

@inline function fe_sqr_n(a::FE, n)
    for j in 1:n
        a = fe_sqr(a)
    end
    return a
end

@inline function fe_inv(a::FE)
    x2 = fe_mul(fe_sqr(a), a)
    x3 = fe_mul(fe_sqr(x2), a)
    x6 = fe_mul(fe_sqr_n(x3, 3), x3)
    x9 = fe_mul(fe_sqr_n(x6, 3), x3)
    x11 = fe_mul(fe_sqr_n(x9, 2), x2)
    x22 = fe_mul(fe_sqr_n(x11, 11), x11)
    x44 = fe_mul(fe_sqr_n(x22, 22), x22)
    x88 = fe_mul(fe_sqr_n(x44, 44), x44)
    x176 = fe_mul(fe_sqr_n(x88, 88), x88)
    x220 = fe_mul(fe_sqr_n(x176, 44), x44)
    x223 = fe_mul(fe_sqr_n(x220, 3), x3)
    t1 = fe_mul(fe_sqr_n(x223, 23), x22)
    t1 = fe_mul(fe_sqr_n(t1, 5), a)
    t1 = fe_mul(fe_sqr_n(t1, 3), x2)
    t1 = fe_sqr_n(t1, 2)
    return fe_mul(a, t1)
end

@inline function fe_get_b32!(r, a::FE)
    @inbounds begin
        r[1] = (a[10] >> 14) % UInt8
        r[2] = (a[10] >> 6) % UInt8
        r[3] = (((a[10] & 0x3f) << 2) | ((a[9] >> 24) & 0x3)) % UInt8
        r[4] = (a[9] >> 16) % UInt8
        r[5] = (a[9] >> 8) % UInt8
        r[6] = a[9] % UInt8
        r[7] = (a[8] >> 18) % UInt8
        r[8] = (a[8] >> 10) % UInt8
        r[9] = (a[8] >> 2) % UInt8
        r[10] = (((a[8] & 0x3) << 6) | ((a[7] >> 20) & 0x3f)) % UInt8
        r[11] = (a[7] >> 12) % UInt8
        r[12] = (a[7] >> 4) % UInt8
        r[13] = (((a[7] & 0xf) << 4) | ((a[6] >> 22) & 0xf)) % UInt8
        r[14] = (a[6] >> 14) % UInt8
        r[15] = (a[6] >> 6) % UInt8
        r[16] = (((a[6] & 0x3f) << 2) | ((a[5] >> 24) & 0x3)) % UInt8
        r[17] = (a[5] >> 16) % UInt8
        r[18] = (a[5] >> 8) % UInt8
        r[19] = a[5] % UInt8
        r[20] = (a[4] >> 18) % UInt8
        r[21] = (a[4] >> 10) % UInt8
        r[22] = (a[4] >> 2) % UInt8
        r[23] = (((a[4] & 0x3) << 6) | ((a[3] >> 20) & 0x3f)) % UInt8
        r[24] = (a[3] >> 12) % UInt8
        r[25] = (a[3] >> 4) % UInt8
        r[26] = (((a[3] & 0xf) << 4) | ((a[2] >> 22) & 0xf)) % UInt8
        r[27] = (a[2] >> 14) % UInt8
        r[28] = (a[2] >> 6) % UInt8
        r[29] = (((a[2] & 0x3f) << 2) | ((a[1] >> 24) & 0x3)) % UInt8
        r[30] = (a[1] >> 16) % UInt8
        r[31] = (a[1] >> 8) % UInt8
        r[32] = a[1] % UInt8
    end
    return nothing
end

# secp256k1_gej_add_ge_var with rzr == NULL; returns (x, y, z)
@inline function gej_add_ge_var(ax::FE, ay::FE, az::FE, bx::FE, by::FE)
    z12 = fe_sqr(az)
    u1 = fe_normalize_weak(ax)
    u2 = fe_mul(bx, z12)
    s1 = fe_normalize_weak(ay)
    s2 = fe_mul(fe_mul(by, z12), az)
    h = fe_add(fe_negate(u1, 0x00000001), u2)
    i = fe_add(fe_negate(s1, 0x00000001), s2)
    i2 = fe_sqr(i)
    h2 = fe_sqr(h)
    h3 = fe_mul(h, h2)
    rz = fe_mul(az, h)
    t = fe_mul(u1, h2)
    rx = fe_add(fe_negate(fe_add(fe_mul_int(t, 0x00000002), h3), 0x00000003), i2)
    ry = fe_mul(fe_add(fe_negate(rx, 0x00000005), t), i)
    h3 = fe_negate(fe_mul(h3, s1), 0x00000001)
    ry = fe_add(ry, h3)
    return rx, ry, rz
end

# prec: 16 uint per point (x.n[0..7], y.n[0..7])
@inline ge_from_storage(prec, i) =
    @inbounds (fe_from_storage(ntuple(k -> prec[16 * (i - 1) + k], Val(8))),
               fe_from_storage(ntuple(k -> prec[16 * (i - 1) + 8 + k], Val(8))))

# The per-point array ge[512] of the original is only read at its own index:
# each point is loaded straight from storage.
@inline function secp256k1_kernel(tid, prec, result)
    gx, gy = ge_from_storage(prec, 1)
    sx, sy, sz = gx, gy, fe_set_int(0x00000001)
    z_all = sz
    for i in 2:512
        gx, gy = ge_from_storage(prec, i)
        sx, sy, sz = gej_add_ge_var(sx, sy, sz, gx, gy)
        z_all = fe_mul(z_all, sz)
    end
    z_all = fe_inv(z_all)
    fe_get_b32!(result, z_all)
    return nothing
end

# SECP256K1_GE_STORAGE_CONST(a..p): x.n = (h, g, ..., a), y.n = (p, o, ..., i).
# The 512 points are read from the SC(...) table in secp256k1-cuda/main.cu.
function read_prec()
    src = read(joinpath(@__DIR__, "..", "secp256k1-cuda", "main.cu"), String)
    prec = UInt32[]
    for m in eachmatch(r"SC\(([0-9u,\s]+)\)", src)
        v = [parse(UInt32, strip(s, [' ', 'u'])) for s in split(m.captures[1], ',')]
        @assert length(v) == 16
        append!(prec, reverse(v[1:8]), reverse(v[9:16]))
    end
    @assert length(prec) == 512 * 16
    return prec
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])
    prec = read_prec()
    d_prec = JACC.array(prec)
    d_output = JACC.array(UInt8, 32)
    launch() = JACC.parallel_for(range = 1, f = secp256k1_kernel, args = (d_prec, d_output),
                                 threads = 1, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (CUDA's timed loop includes its first launch)
    t = elapsed_ns() do
        for n in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (Float32(t) * 1.0f-9) / repeat)
    output = Array(d_output)
    result = join(string(b, base = 16, pad = 2) for b in output)
    println("result = ", result)
    println(result == "bbde464b6355ee6de6deba5ae860f8a66524937eee81dde224a0214efd795d09" ?
            "PASS" : "FAIL")
    return 0
end

main(ARGS)
