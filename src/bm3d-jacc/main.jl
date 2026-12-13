# bm3d: first (hard-thresholding) step of BM3D image denoising, on a color
# image in YCbCr: block matching on Y, then per channel gather 3D groups,
# 2D DCT, 1D Walsh-Hadamard + hard threshold, inverse DCT, aggregation with
# a Kaiser window, and the final division. Prints the PSNR against a
# reference image.
# Ported from bm3d-cuda (no -omp version), kernel by kernel with the same
# launch geometry; block matching keeps CUDA's 16-warp blocks, per-warp
# shared stacks and merge order, so its result is exact. Image I/O and the
# color conversions use the benchmark's own CImg.h (with libpng), built into
# build/data/bm3d/libcimgshim.so on first run. As in the CUDA reference build,
# the reference image's alpha channel is dropped before the PSNR (CImg's
# ImageMagick path, which the original relies on, gives 3 channels).
# Usage: julia --project=../jacc-common main.jl NoisyImage DenoisedImage sigma [color] [ReferenceImage]
import JACC
JACC.@init_backend
using Printf
using Libdl
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const REPEAT = 100
const WARP = Int32(32)
const NUM_WARPS = Int32(16)       # min(48 KB budget / per-warp size, MAX_NUM_WARPS) for k=8, N=15, p=3
const NT_BM = WARP * NUM_WARPS
const BX = Int32(256)             # batch size (reference patches per row, rows)
const BY = Int32(128)

# Params(19, 8, 16, 2500, 3, 2.7f): n, k, N (stored as N-1), T, Tn = T*k*k, p, L3D
const PN = Int32(19)
const K = Int32(8)
const NN = Int32(15)
const TN = UInt32(2500 * 64)
const PP = Int32(3)
const L3D = 2.7f0
const PW = (WARP - Int32(1)) * PP + K     # p_rectangle_width
const SHIFT = UInt32(leading_zeros(TN) < 16 ? 16 - leading_zeros(TN) : 0)

# ---------------------------------------------------------------- CImg shim
const SHIM = raw"""
#define cimg_display 0
#define cimg_use_png
#include "CImg.h"
#include <cstring>
using namespace cimg_library;
extern "C" int shim_load(const char* path, int color, unsigned char** out, int* w, int* h) {
  CImg<unsigned char> image(path);
  int channels = color ? 3 : 1;
  if (channels == 3) image = image.get_channels(0, 2).RGBtoYCbCr();
  *w = image.width(); *h = image.height();
  size_t n = (size_t)image.width() * image.height() * channels;
  *out = (unsigned char*)malloc(n);
  std::memcpy(*out, image.data(), n);
  return channels;
}
extern "C" void shim_free(unsigned char* p) { free(p); }
extern "C" double shim_save(const char* path, const unsigned char* data, int w, int h, int channels,
                            const char* ref) {
  CImg<unsigned char> dst(w, h, 1, channels, 0);
  std::memcpy(dst.data(), data, (size_t)w * h * channels);
  if (channels == 3) dst = dst.get_channels(0, 2).YCbCrtoRGB();
  else dst = dst.get_channel(0);
  dst.save(path);
  if (!ref[0]) return 0;
  CImg<unsigned char> reference_image(ref);
  reference_image.channels(0, std::min(2, reference_image.spectrum() - 1));
  return reference_image.PSNR(dst);
}
"""

function shim_lib()
    dir = normpath(joinpath(@__DIR__, "..", "..", "build", "data", "bm3d"))
    lib = joinpath(dir, "libcimgshim.so")
    isfile(lib) && return lib
    mkpath(dir)
    inc = normpath(joinpath(@__DIR__, "..", "bm3d-cuda"))
    tmp = lib * ".tmp$(getpid())"
    run(pipeline(IOBuffer(SHIM), `c++ -w -O2 -fPIC -shared -x c++ -I$inc -o $tmp - -lpng`))
    mv(tmp, lib; force = true)
    return lib
end
const LIB = Ref{Ptr{Cvoid}}(C_NULL)
sym(name) = Libdl.dlsym(LIB[], name)

# ---------------------------------------------------------------- block matching
@inline flp2(x::UInt32) = 0x80000000 >> leading_zeros(x)

# add_to_matched_image: s_stacks[sb + 1 .. sb + N] sorted descending, count in s_cnt[ci]
@inline function add_to_matched!(stk, sb::Int32, cnt, ci::Int32, value::UInt32)
    @inbounds begin
        num = Int32(cnt[ci])
        if num < NN
            k = num
            num += Int32(1)
            while k > Int32(0) && value > stk[sb+k]
                stk[sb+k+1] = stk[sb+k]
                k -= Int32(1)
            end
            stk[sb+k+1] = value
            cnt[ci] = num % UInt8
        elseif value >= stk[sb+1]
            return
        else
            k = Int32(1)
            while k < NN && value < stk[sb+k+1]
                stk[sb+k] = stk[sb+k+1]
                k += Int32(1)
            end
            stk[sb+k] = value
        end
    end
    return
end

# shared layout in UInt32 words: s_diff [NUM_WARPS][PW], s_stacks [NUM_WARPS][WARP][NN],
# then bytes: s_patches_in_stack [NUM_WARPS][WARP], s_image_p [K][PW]
const SD_OFF = Int32(0)
const SS_OFF = NUM_WARPS * PW
const SB_OFF = (SS_OFF + NN * NUM_WARPS * WARP) * Int32(4)   # byte offset
const SI_OFF = SB_OFF + NUM_WARPS * WARP
const BM_WORDS = cld(SI_OFF + PW * K, 4)

function block_matching(i, image, g_stacks, g_num, W::Int32, sdx::Int32, sdy::Int32,
                        spx::Int32, spy::Int32)
    t = (i - 1) % Int32 % NT_BM
    blk = (i - 1) % Int32 ÷ NT_BM
    bxi = blk % (BX ÷ WARP)
    byi = blk ÷ (BX ÷ WARP)
    tid = t % WARP
    wid = t ÷ WARP
    sh = shared_inline(SharedZeros{UInt32,Int(BM_WORDS)}())
    sb8 = reinterpret(UInt8, sh)   # byte areas, indexed with SB_OFF / SI_OFF (a view loses the shared address space)
    @inbounds begin
        prs = spx + bxi * WARP * PP
        sb8[SB_OFF+wid*WARP+tid+1] = 0x00
        px = prs + tid * PP
        py = spy + byi * PP
        if py >= sdy && py < sdy + PP - Int32(1)
            py = sdy - Int32(1)
        elseif py >= sdy
            return nothing
        end
        inner = tid * PP
        if px >= sdx && px < sdx + PP - Int32(1)
            inner -= px - (sdx - Int32(1))
            px = sdx - Int32(1)
        end
        e = t
        while e < PW * K
            sx = e % PW
            sy = e ÷ PW
            if prs + sx < W
                sb8[SI_OFF+e+1] = image[(py+sy)*W+prs+sx+1]
            end
            e += NT_BM
        end
        JACC.sync_workgroup()

        fromy = py - PN < Int32(0) ? -py : -PN
        fromx = prs - PN < Int32(0) ? -prs : -PN
        dbase = SD_OFF + wid * PW
        y = fromy
        while y <= PN
            qy = py + y
            qy >= sdy && break
            x0 = fromx
            while x0 <= PN
                x = x0 + wid
                displaced = x <= PN && !(x == Int32(0) && y == Int32(0))
                qrs = prs + x
                qx = qrs + inner
                if displaced
                    c = tid
                    while c < PW && prs + c < W && qrs + c < W
                        dist = Int32(0)
                        for iy in Int32(0):K-Int32(1)
                            d = Int32(sb8[SI_OFF+iy*PW+c+1]) - Int32(image[(qy+iy)*W+qrs+c+1])
                            dist += d * d
                        end
                        sh[dbase+c+1] = dist % UInt32
                        c += WARP
                    end
                end
                JACC.sync_workgroup()
                diff = UInt32(0)
                if displaced && px < sdx && qx < sdx
                    for c in Int32(0):K-Int32(1)
                        diff += sh[dbase+inner+c+1]
                    end
                end
                JACC.sync_workgroup()
                if displaced && px < sdx && qx < sdx && diff < TN
                    loc_y = ((qy - py) & Int32(0xff)) % UInt32
                    loc_x = ((qx - px) & Int32(0xff)) % UInt32
                    diff = ((diff >> SHIFT) << 16) | (loc_y << 8) | loc_x
                    add_to_matched!(sh, SS_OFF + NN * (wid * WARP + tid), sb8,
                                    SB_OFF + wid * WARP + tid + Int32(1), diff)
                end
                x0 += NUM_WARPS
            end
            y += Int32(1)
        end
        JACC.sync_workgroup()

        wid > Int32(0) && return nothing
        px >= sdx && return nothing
        bax = bxi * WARP + tid
        j = Int32(0)
        while j < NN
            minidx = Int32(0)
            minval = 0xffffffff
            for w in Int32(0):NUM_WARPS-Int32(1)
                count = Int32(sb8[SB_OFF+w*WARP+tid+1])
                count == Int32(0) && continue
                nv = sh[SS_OFF+NN*(w*WARP+tid)+count]   # index count-1
                if nv < minval
                    minval = nv
                    minidx = w
                end
            end
            minval == 0xffffffff && break
            sb8[SB_OFF+minidx*WARP+tid+1] -= 0x01
            g_stacks[j+NN*(bax+BX*byi)+1] = (minval & 0xffff) % UInt16
            j += Int32(1)
        end
        g_num[bax+BX*byi+1] = flp2(j % UInt32 + UInt32(1)) - UInt32(1)
    end
    return nothing
end

# ---------------------------------------------------------------- filtering
# outer address of the reference patch of stack (bx, by), clamped as get_block_addresses
@inline function outer_address(bx::Int32, by::Int32, spx::Int32, spy::Int32, sdx::Int32, sdy::Int32)
    ox = spx + bx * PP
    oy = spy + by * PP
    if oy >= sdy && oy < sdy + PP - Int32(1)
        oy = sdy - Int32(1)
    end
    if ox >= sdx && ox < sdx + PP - Int32(1)
        ox = sdx - Int32(1)
    end
    return ox, oy
end

@inline sx8(z::UInt16) = Int32(reinterpret(Int8, (z & 0x00ff) % UInt8))
@inline sy8(z::UInt16) = Int32(reinterpret(Int8, (z >> 8) % UInt8))

function get_block(i, image, stacks, g_num, ps, W::Int32, sdx::Int32, sdy::Int32,
                   spx::Int32, spy::Int32)
    t = (i - 1) % Int32 % (K * K)
    blk = (i - 1) % Int32 ÷ (K * K)
    tx = t % K
    ty = t ÷ K
    bx = blk % BX
    by = blk ÷ BX
    ox, oy = outer_address(bx, by, spx, spy, sdx, sdy)
    (ox >= sdx || oy >= sdy) && return nothing
    @inbounds begin
        base = Int64(blk) * (K * K * (NN + Int32(1)))
        np = g_num[blk+1]
        ps[base+t+1] = Float32(image[(oy+ty)*W+ox+tx+1])
        p = UInt32(0)
        while p < np
            z = stacks[NN*blk+p+1]
            ps[base+(p+1)*K*K+t+1] = Float32(image[(oy+sy8(z)+ty)*W+ox+sx8(z)+tx+1])
            p += UInt32(1)
        end
    end
    return nothing
end

# 8-point DCT / IDCT (dct8x8.cu), with nvcc's FMA contraction of the sums
const C_a = 1.387039845322148f0
const C_b = 1.306562964876377f0
const C_c = 1.175875602419359f0
const C_d = 0.785694958387102f0
const C_e = 0.541196100146197f0
const C_f = 0.275899379282943f0
const C_norm = 0.3535533905932737f0

@inline function dct8(v::NTuple{8,Float32})
    X07P = v[1] + v[8]; X16P = v[2] + v[7]; X25P = v[3] + v[6]; X34P = v[4] + v[5]
    X07M = v[1] - v[8]; X61M = v[7] - v[2]; X25M = v[3] - v[6]; X43M = v[5] - v[4]
    X07P34PP = X07P + X34P; X07P34PM = X07P - X34P
    X16P25PP = X16P + X25P; X16P25PM = X16P - X25P
    o0 = C_norm * (X07P34PP + X16P25PP)
    o2 = C_norm * fma(C_b, X07P34PM, C_e * X16P25PM)
    o4 = C_norm * (X07P34PP - X16P25PP)
    o6 = C_norm * fma(C_e, X07P34PM, -(C_b * X16P25PM))
    o1 = C_norm * fma(-C_f, X43M, fma(C_d, X25M, fma(C_a, X07M, -(C_c * X61M))))
    o3 = C_norm * fma(C_d, X43M, fma(-C_a, X25M, fma(C_c, X07M, C_f * X61M)))
    o5 = C_norm * fma(-C_c, X43M, fma(C_f, X25M, fma(C_d, X07M, C_a * X61M)))
    o7 = C_norm * fma(C_a, X43M, fma(C_c, X25M, fma(C_f, X07M, C_d * X61M)))
    return (o0, o1, o2, o3, o4, o5, o6, o7)
end

@inline function idct8(v::NTuple{8,Float32})
    Y04P = v[1] + v[5]
    Y2b6eP = fma(C_b, v[3], C_e * v[7])
    Y04P2b6ePP = Y04P + Y2b6eP
    Y04P2b6ePM = Y04P - Y2b6eP
    Y7f1aP3c5dPP = fma(C_d, v[6], fma(C_c, v[4], fma(C_f, v[8], C_a * v[2])))
    Y7a1fM3d5cMP = fma(-C_c, v[6], fma(C_d, v[4], fma(C_a, v[8], -(C_f * v[2]))))
    Y04M = v[1] - v[5]
    Y2e6bM = fma(C_e, v[3], -(C_b * v[7]))
    Y04M2e6bMP = Y04M + Y2e6bM
    Y04M2e6bMM = Y04M - Y2e6bM
    Y1c7dM3f5aPM = fma(-C_a, v[6], fma(-C_f, v[4], fma(C_c, v[2], -(C_d * v[8]))))
    Y1d7cP3a5fMM = fma(C_f, v[6], fma(-C_a, v[4], fma(C_d, v[2], C_c * v[8])))
    o0 = C_norm * (Y04P2b6ePP + Y7f1aP3c5dPP)
    o7 = C_norm * (Y04P2b6ePP - Y7f1aP3c5dPP)
    o4 = C_norm * (Y04P2b6ePM + Y7a1fM3d5cMP)
    o3 = C_norm * (Y04P2b6ePM - Y7a1fM3d5cMP)
    o1 = C_norm * (Y04M2e6bMP + Y1c7dM3f5aPM)
    o5 = C_norm * (Y04M2e6bMM - Y1d7cP3a5fMM)
    o2 = C_norm * (Y04M2e6bMM + Y1d7cP3a5fMM)
    o6 = C_norm * (Y04M2e6bMP - Y1c7dM3f5aPM)
    return (o0, o1, o2, o3, o4, o5, o6, o7)
end

# CUDA's layout: blocks of 128 work items = 16 tiles of 8x8; work item
# (x, y) = (t % 8, t ÷ 8) loads column x of tile y into shared memory,
# transforms row x, then column x, and stores column x (in place)
function dct_kernel(i, ps, size::Int32, ::Val{INV}) where {INV}
    t = (i - 1) % Int32 % Int32(128)
    blk = (i - 1) % Int32 ÷ Int32(128)
    x = t % Int32(8)
    y = t ÷ Int32(8)
    sh = shared_inline(SharedZeros{Float32,1024}())
    active = blk * Int32(1024) + (y + Int32(1)) * Int32(64) - Int32(1) < size
    off = y * Int32(64) + x
    g = Int64(blk) * 1024 + off + 1
    @inbounds begin
        if active
            Base.Cartesian.@nexprs 8 m -> (sh[off+(m-1)*8+1] = ps[g+(m-1)*8])
        end
        JACC.sync_workgroup()
        if active
            rb = y * Int32(64) + Int32(8) * x
            row = ntuple(m -> sh[rb+m], Val(8))
            r = INV ? idct8(row) : dct8(row)
            Base.Cartesian.@nexprs 8 m -> (sh[rb+m] = r[m])
        end
        JACC.sync_workgroup()
        active || return nothing
        col = ntuple(m -> sh[off+(m-1)*8+1], Val(8))
        c = INV ? idct8(col) : dct8(col)
        Base.Cartesian.@nexprs 8 m -> (ps[g+(m-1)*8] = c[m])
    end
    return nothing
end

# one butterfly stage of the Walsh-Hadamard transform (rotate on pairs h apart)
@inline wh_stage(v::NTuple{16,Float32}, ::Val{H}) where {H} =
    ntuple(Val(16)) do m
        @inline
        ((m - 1) & H) == 0 ? v[m] + v[m+H] : v[m-H] - v[m]
    end

# fwht of the first n entries (n a power of two, entries past n are zero)
@inline function fwht16(v::NTuple{16,Float32}, l2::Int32)
    l2 > Int32(0) && (v = wh_stage(v, Val(1)))
    l2 > Int32(1) && (v = wh_stage(v, Val(2)))
    l2 > Int32(2) && (v = wh_stage(v, Val(4)))
    l2 > Int32(3) && (v = wh_stage(v, Val(8)))
    return v
end

@inline hard_zero(v::NTuple{16,Float32}, np::UInt32, threshold::Float32) =
    ntuple(Val(16)) do m
        @inline
        m <= np && abs(v[m]) >= threshold ? v[m] : 0.0f0
    end

function hard_threshold(i, ps, w_P, g_num, sdx::Int32, sdy::Int32, spx::Int32, spy::Int32,
                        sigma::UInt32)
    tid = (i - 1) % Int32 % (K * K)
    blk = (i - 1) % Int32 ÷ (K * K)
    sh = shared_inline(SharedZeros{UInt32,64}())
    ox, oy = outer_address(blk % BX, blk ÷ BX, spx, spy, sdx, sdy)
    (ox >= sdx || oy >= sdy) && return nothing
    @inbounds begin
        np = g_num[blk+1] + UInt32(1)
        base = Int64(blk) * (K * K * (NN + Int32(1))) + tid + 1
        v = ntuple(m -> m <= np ? ps[base+(m-1)*K*K] : 0.0f0, Val(16))
        l2 = (Int32(32) - leading_zeros(np) % Int32) - Int32(1)   # ilog2(n) - 1
        v = fwht16(v, l2)
        threshold = L3D * sqrt(Float32(np * sigma))
        nonzero = UInt32(0)
        v = hard_zero(v, np, threshold)
        Base.Cartesian.@nexprs 16 m -> (nonzero += (m <= np && v[m] != 0.0f0) % UInt32)
        v = fwht16(v, l2)
        Base.Cartesian.@nexprs 16 m -> (m <= np && (ps[base+(m-1)*K*K] = v[m] / Float32(np)))
        sh[tid+1] = nonzero
        JACC.sync_workgroup()
        s = Int32(32)
        while s > Int32(0)
            tid < s && (sh[tid+1] += sh[tid+s+1])
            JACC.sync_workgroup()
            s >>= 1
        end
        tid == Int32(0) && (w_P[blk+1] = 1.0f0 / Float32(max(sh[1], UInt32(1))))
    end
    return nothing
end

function aggregate_block(i, ps, w_P, stacks, kaiser, num, den, g_num, W::Int32, sdx::Int32,
                         sdy::Int32, spx::Int32, spy::Int32)
    t = (i - 1) % Int32 % (K * K)
    blk = (i - 1) % Int32 ÷ (K * K)
    tx = t % K
    ty = t ÷ K
    ox, oy = outer_address(blk % BX, blk ÷ BX, spx, spy, sdx, sdy)
    (ox >= sdx || oy >= sdy) && return nothing
    @inbounds begin
        base = Int64(blk) * (K * K * (NN + Int32(1)))
        np = g_num[blk+1] + UInt32(1)
        wp = w_P[blk+1]
        kv = kaiser[t+1]
        for z in UInt32(0):np-UInt32(1)
            x = Int32(0)
            y = Int32(0)
            if z > UInt32(0)
                zz = stacks[NN*blk+z]
                x = sx8(zz)
                y = sy8(zz)
            end
            value = ps[base+z*K*K+t+1]
            idx = (oy + y + ty) * W + ox + x + tx + 1
            JACC.@atomic :monotonic num[idx] += value * kv * wp
            JACC.@atomic :monotonic den[idx] += kv * wp
        end
    end
    return nothing
end

function aggregate_final(i, num, den, out)
    @inbounds begin
        v = unsafe_trunc(Int32, round(num[i] / den[i]))   # lrintf (ties to even)
        out[i] = clamp(v, Int32(0), Int32(255)) % UInt8
    end
    return nothing
end

function zero2(i, a, b)
    @inbounds a[i] = 0.0f0
    @inbounds b[i] = 0.0f0
    return nothing
end

function kaiser_window(k)
    kw = Vector{Float32}(undef, k * k)
    if k == 8
        q = Float32[0.1924 0.2989 0.3846 0.4325; 0.2989 0.4642 0.5974 0.6717;
                    0.3846 0.5974 0.7688 0.8644; 0.4325 0.6717 0.8644 0.9718]
        for i in 0:3, j in 0:3
            kw[i+k*j+1] = q[i+1, j+1]
        end
        for i in 0:k÷2-1, j in k÷2:k-1
            kw[i+k*j+1] = kw[i+k*(k-j-1)+1]
        end
        for i in k÷2:k-1, j in 0:k-1
            kw[i+k*j+1] = kw[k-i-1+k*j+1]
        end
    else
        fill!(kw, 1.0f0)
    end
    return kw
end

function main(args)
    if length(args) < 3
        println(stderr, "Usage: ", PROGRAM_FILE, " NosiyImage DenoisedImage sigma [color] [ReferenceImage]")
        println(stderr, "   color - color image denoising (experimental only)")
        println(stderr, "   ReferenceImage - if provided, computes and prints PSNR ",
                "between the reference image and denoised image")
        exit(1)
    end
    LIB[] = Libdl.dlopen(shim_lib())
    color = length(args) >= 4 && args[4] == "color"
    pdata = Ref{Ptr{UInt8}}(C_NULL)
    wr = Ref{Cint}(0)
    hr = Ref{Cint}(0)
    channels = ccall(sym(:shim_load), Cint, (Cstring, Cint, Ref{Ptr{UInt8}}, Ref{Cint}, Ref{Cint}),
                     args[1], color, pdata, wr, hr)
    width = Int(wr[])
    height = Int(hr[])
    image_size = width * height
    image = copy(unsafe_wrap(Array, pdata[], image_size * channels))
    ccall(sym(:shim_free), Cvoid, (Ptr{UInt8},), pdata[])

    sigma = parse(Float32, args[3])
    println("Sigma = ", @sprintf("%g", sigma))
    println(channels > 1 ? "Color denoising: yes" : "Color denoising: no")
    sigma2 = zeros(UInt32, channels)
    sigma2[1] = 25 * 25
    if channels == 3
        s = trunc(Int64, sigma * sigma)
        sigma2[1] = (66 * 66 * s + 129 * 129 * s + 25 * 25 * s) ÷ (256 * 256)
        sigma2[2] = (38 * 38 * s + 74 * 74 * s + 112 * 112 * s) ÷ (256 * 256)
        sigma2[3] = (112 * 112 * s + 94 * 94 * s + 18 * 18 * s) ÷ (256 * 256)
    end
    print("Noise variance for individual channels (YCrCb if color): ")
    for v in sigma2
        print(v, " ")
    end
    println()
    println("Image width: ", width, " height: ", height)

    W = Int32(width)
    sdx = Int32(width - (K - 1))
    sdy = Int32(height - (K - 1))
    d_noisy = [JACC.array(image[c*image_size+1:(c+1)*image_size]) for c in 0:channels-1]
    d_denoised = [JACC.array(zeros(UInt8, image_size)) for _ in 1:channels]
    d_num = [JACC.array(zeros(Float32, image_size)) for _ in 1:channels]
    d_den = [JACC.array(zeros(Float32, image_size)) for _ in 1:channels]
    d_stacks = JACC.array(zeros(UInt16, BX * BY * NN))
    d_np = JACC.array(zeros(UInt32, BX * BY))
    trans_size = Int(K * K * (NN + 1) * BX * BY)
    d_ps = JACC.array(zeros(Float32, trans_size))
    ntr = cld(trans_size, 1024)   # DCT blocks (KER2_BLOCK_WIDTH * k floats each)
    d_wP = JACC.array(zeros(Float32, BX * BY))
    d_kaiser = JACC.array(kaiser_window(Int(K)))

    nstacks = Int(BX * BY)
    run_all = reps -> for _ in 1:reps
        for c in 1:channels
            JACC.parallel_for(range = image_size, f = zero2, args = (d_num[c], d_den[c]),
                              sync = false, shmem_size = 0)
        end
        spy = Int32(0)
        while spy < sdy + PP - 1
            spx = Int32(0)
            while spx < sdx + PP - 1
                JACC.parallel_for(range = nstacks * NUM_WARPS, f = block_matching,
                                  args = (d_noisy[1], d_stacks, d_np, W, sdx, sdy, spx, spy),
                                  sync = false, threads = Int(NT_BM), shmem_size = Int(BM_WORDS) * 4)
                for c in 1:channels
                    JACC.parallel_for(range = nstacks * 64, f = get_block,
                                      args = (d_noisy[c], d_stacks, d_np, d_ps, W, sdx, sdy, spx, spy),
                                      sync = false, threads = 64, shmem_size = 0)
                    JACC.parallel_for(range = ntr * 128, f = dct_kernel,
                                      args = (d_ps, Int32(trans_size), Val(false)),
                                      sync = false, threads = 128, shmem_size = 1024 * 4)
                    JACC.parallel_for(range = nstacks * 64, f = hard_threshold,
                                      args = (d_ps, d_wP, d_np, sdx, sdy, spx, spy, sigma2[c]),
                                      sync = false, threads = 64, shmem_size = 64 * 4)
                    JACC.parallel_for(range = ntr * 128, f = dct_kernel,
                                      args = (d_ps, Int32(trans_size), Val(true)),
                                      sync = false, threads = 128, shmem_size = 1024 * 4)
                    JACC.parallel_for(range = nstacks * 64, f = aggregate_block,
                                      args = (d_ps, d_wP, d_stacks, d_kaiser, d_num[c], d_den[c],
                                              d_np, W, sdx, sdy, spx, spy),
                                      sync = false, threads = 64, shmem_size = 0)
                end
                spx += BX * PP
            end
            spy += BY * PP
        end
        for c in 1:channels
            JACC.parallel_for(range = image_size, f = aggregate_final,
                              args = (d_num[c], d_den[c], d_denoised[c]), sync = false, shmem_size = 0)
        end
    end
    run_all(1)   # untimed JIT warm-up (the original has none)
    t = elapsed_ns(() -> run_all(REPEAT))
    println("Average device execution time (s): ", @sprintf("%g", t * 1e-9 / REPEAT))

    dst = vcat((Array(d) for d in d_denoised)...)
    ref = length(args) >= 5 ? args[5] : ""
    psnr = ccall(sym(:shim_save), Cdouble, (Cstring, Ptr{UInt8}, Cint, Cint, Cint, Cstring),
                 args[2], dst, width, height, channels, ref)
    length(args) >= 5 && println("PSNR:", @sprintf("%g", psnr))
    return 0
end

main(ARGS)
