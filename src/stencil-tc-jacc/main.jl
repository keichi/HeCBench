# Port of stencil-tc-cuda: 2D/3D box/star stencils of radius 1/3/7, fp16 input,
# fp32 accumulation. The CUDA benchmark times three paths:
#  - "tensor-core": WMMA 16x16x16 fp16 MMAs on banded (Toeplitz) weight
#    matrices. Tensor cores are not expressible in JACC: the port runs the same
#    banded-matrix decomposition (same bmat/active operands, 16 products per
#    band column) with scalar FMAs on CUDA cores, so this line does not measure
#    tensor cores.
#  - "baseline": plain stencil (zero taps skipped), ported as a JACC kernel.
#  - "cuDNN" (built with -DUSE_CUDNN, which CMake enables when cudnn.h is found):
#    a single-channel cross-correlation with the dense weight cube, fp16 in/out,
#    fp32 compute. With N = C = K = 1 there is no GEMM to hand to mul! (im2col
#    would only feed a GEMV), so the port runs a direct dense-tap JACC kernel
#    with fp16 output: it does not measure cuDNN (CUDA picks Winograd/FFT/
#    implicit GEMM by cudnnFind).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const SHAPE_BOX, SHAPE_STAR = 0, 1
const TC_TILE = 16
const TC_BLOCK = 64
const MAX_R = 7

function stencil_weight(shape, dz, dy, dx)
    if shape == SHAPE_STAR
        nonzero = (dz != 0) + (dy != 0) + (dx != 0)
        nonzero > 1 && return 0.0f0
    end
    v = (((7 * dz + 5 * dy + 3 * dx + 11) % 5) + 5) % 5
    return Float32(v - 2)
end

input_value(z, y, x) = Float32(((x * 17 + y * 31 + z * 7) % 13) - 6)

function dense_weights(shape, r, rz)
    nz, ny = 2rz + 1, 2r + 1
    w = Vector{Float32}(undef, nz * ny * ny)
    for a in 0:nz-1, b in 0:ny-1, c in 0:ny-1
        w[(a * ny + b) * ny + c + 1] = stencil_weight(shape, a - rz, b - r, c - r)
    end
    return w
end

function build_band_matrices(shape, r, rz)
    nz, ny = 2rz + 1, 2r + 1
    ntaps = nz * ny * 3
    bmat = zeros(Float16, ntaps * TC_TILE * TC_TILE)
    active = zeros(Int32, ntaps)
    for dzi in 0:nz-1, dyi in 0:ny-1, bi in 0:2
        t = (dzi * ny + dyi) * 3 + bi
        dz, dy, b = dzi - rz, dyi - r, bi - 1
        for k in 0:TC_TILE-1, n in 0:TC_TILE-1
            dx = TC_TILE * b + k - n
            (dx < -r || dx > r) && continue
            w = stencil_weight(shape, dz, dy, dx)
            bmat[t * TC_TILE * TC_TILE + k * TC_TILE + n + 1] = Float16(w)
            w != 0.0f0 && (active[t + 1] = 1)
        end
    end
    return bmat, active
end

function stencil_reference(shape, r, rz, D, H, W)
    w = dense_weights(shape, r, rz)
    ny = 2r + 1
    out = zeros(Float32, D * H * W)
    Threads.@threads for z in 0:D-1
        for y in 0:H-1, x in 0:W-1
            acc = 0.0f0
            for a in 0:2rz
                zz = z + a - rz
                (zz < 0 || zz >= D) && continue
                for b in 0:ny-1
                    yy = y + b - r
                    (yy < 0 || yy >= H) && continue
                    for c in 0:ny-1
                        xx = x + c - r
                        (xx < 0 || xx >= W) && continue
                        acc += w[(a * ny + b) * ny + c + 1] * input_value(zz, yy, xx)
                    end
                end
            end
            out[(z * H + y) * W + x + 1] = acc
        end
    end
    return out
end

function compare_exact(got, ref)
    mismatches = 0
    max_abs_err = 0.0
    for i in eachindex(ref)
        got[i] != ref[i] && (mismatches += 1)
        err = abs(Float64(got[i]) - ref[i])
        if isnan(err)
            max_abs_err = err
            continue
        end
        err > max_abs_err && (max_abs_err = err)
    end
    @printf("Max abs error: %g, mismatches: %d\n", max_abs_err, mismatches)
    return mismatches == 0
end

# Map a 1D item to (z, y, x) so that each run of 256 items covers a 32x8 tile.
@inline function tile_coords(i, H::Int32, W::Int32)
    t, l = divrem((i - 1) % Int32, Int32(256))
    ty, tx = divrem(l, Int32(32))
    tilesx = W ÷ Int32(32)
    tilesy = H ÷ Int32(8)
    zt, xt = divrem(t, tilesx)
    z, yt = divrem(zt, tilesy)
    return z, yt * Int32(8) + ty, xt * Int32(32) + tx
end

@inline function load_in(inp, zz, yy, xx, D, H, W)
    (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) && return 0.0f0
    @inbounds return Float32(inp[(zz * H + yy) * W + xx + 1])
end

# Banded-matrix decomposition of the tensor-core kernel, on scalar FMAs:
# out[y, 16*xb + n] = sum_t sum_k in[y+dy, 16*(xb+b) + k] * B_t[k, n].
@inline function tc_emul_kernel(i, inp, out, bmat, active, D, H, W, r, rz)
    z, y, x = tile_coords(i, H, W)
    ny = Int32(2) * r + Int32(1)
    xb, n = divrem(x, Int32(TC_TILE))
    acc = 0.0f0
    for dzi in Int32(0):Int32(2)*rz
        zz = z + dzi - rz
        for dyi in Int32(0):ny-Int32(1)
            yy = y + dyi - r
            for bi in Int32(0):Int32(2)
                t = (dzi * ny + dyi) * Int32(3) + bi
                @inbounds active[t + 1] == 0 && continue
                col = TC_TILE * (xb + bi - Int32(1))
                for k in Int32(0):Int32(TC_TILE - 1)
                    @inbounds bv = Float32(bmat[t * Int32(TC_TILE * TC_TILE) + k * Int32(TC_TILE) + n + 1])
                    acc += load_in(inp, zz, yy, col + k, D, H, W) * bv
                end
            end
        end
    end
    @inbounds out[(z * H + y) * W + x + 1] = acc
    return nothing
end

# As in CUDA: a 32x8 item block covers a 32x32 tile, each item rows ty + 8q.
@inline function base_kernel(i, inp, out, toff, tw, nt, D, H, W)
    t, l = divrem((i - 1) % Int32, Int32(256))
    ty, tx = divrem(l, Int32(32))
    tilesx = W ÷ Int32(32)
    zt, xt = divrem(t, tilesx)
    z, yt = divrem(zt, H ÷ Int32(32))
    x = xt * Int32(32) + tx
    y = yt * Int32(32) + ty
    a1 = a2 = a3 = a4 = 0.0f0
    # Non-zero taps only, in CUDA's (dz, dy, dx) order (CUDA skips w == 0).
    for k in Int32(1):nt
        @inbounds dz, dy, dx = toff[k]
        @inbounds w = tw[k]
        zz = z + dz
        yy = y + dy
        xx = x + dx
        (zz < 0 || zz >= D || xx < 0 || xx >= W) && continue
        o = (zz * H + yy) * W + xx + 1
        @inbounds (yy >= 0 && yy < H) && (a1 += w * Float32(inp[o]))
        @inbounds (yy + Int32(8) >= 0 && yy + Int32(8) < H) && (a2 += w * Float32(inp[o + Int32(8) * W]))
        @inbounds (yy + Int32(16) >= 0 && yy + Int32(16) < H) && (a3 += w * Float32(inp[o + Int32(16) * W]))
        @inbounds (yy + Int32(24) >= 0 && yy + Int32(24) < H) && (a4 += w * Float32(inp[o + Int32(24) * W]))
    end
    o = (z * H + y) * W + x + 1
    @inbounds out[o] = a1
    @inbounds out[o + Int32(8) * W] = a2
    @inbounds out[o + Int32(16) * W] = a3
    @inbounds out[o + Int32(24) * W] = a4
    return nothing
end

# cuDNN replacement: dense filter (zero taps not skipped), fp16 weights, fp16 out.
@inline function conv_kernel(i, inp, out, w16, D, H, W, r, rz)
    z, y, x = tile_coords(i, H, W)
    ny = Int32(2) * r + Int32(1)
    acc = 0.0f0
    for dzi in Int32(0):Int32(2)*rz
        zz = z + dzi - rz
        for dyi in Int32(0):ny-Int32(1), dxi in Int32(0):ny-Int32(1)
            @inbounds w = Float32(w16[(dzi * ny + dyi) * ny + dxi + 1])
            acc += w * load_in(inp, zz, y + dyi - r, x + dxi - r, D, H, W)
        end
    end
    @inbounds out[(z * H + y) * W + x + 1] = Float16(acc)
    return nothing
end

function time_ms_per_iter(launch, repeat)
    for _ in 1:100
        launch()
    end
    t = elapsed_ns(() -> for _ in 1:repeat; launch(); end)
    return t * 1e-6 / repeat
end

function main(args)
    if length(args) != 6
        @printf("Usage: %s <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> <repeat> <verify 0|1>\n",
                PROGRAM_FILE)
        exit(1)
    end
    shape, r, dims, N, repeat, v = parse.(Int, args)
    verify = v != 0
    if shape != SHAPE_BOX && shape != SHAPE_STAR
        println("shape must be 0 (box) or 1 (star)"); exit(1)
    end
    if r != 1 && r != 3 && r != 7
        println("radius must be 1, 3 or 7"); exit(1)
    end
    if dims != 2 && dims != 3
        println("dims must be 2 or 3"); exit(1)
    end
    if repeat <= 0
        println("repeat must be positive"); exit(1)
    end
    if N <= 0 || N % TC_BLOCK != 0
        @printf("size must be a positive multiple of %d\n", TC_BLOCK); exit(1)
    end
    println(stderr, "stencil-tc-jacc: tensor cores are not expressible; the \"tensor-core\" line runs ",
            "the banded-matrix decomposition on CUDA cores, the \"cuDNN\" line a direct JACC convolution")

    H, W = N, N
    D = dims == 3 ? N : 1
    rz = dims == 3 ? r : 0
    npts = D * H * W

    hin = Vector{Float16}(undef, npts)
    for z in 0:D-1, y in 0:H-1, x in 0:W-1
        hin[(z * H + y) * W + x + 1] = Float16(input_value(z, y, x))
    end
    hbmat, hactive = build_band_matrices(shape, r, rz)
    hw = dense_weights(shape, r, rz)
    hw16 = Float16.(hw)

    din = JACC.array(hin)
    dout_tc = JACC.array(Float32, npts)
    dout_base = JACC.array(Float32, npts)
    dbmat = JACC.array(hbmat)
    dactive = JACC.array(hactive)
    ny = 2r + 1
    nzt = [(a, b, c) for a in 0:2rz for b in 0:ny-1 for c in 0:ny-1 if hw[(a * ny + b) * ny + c + 1] != 0.0f0]
    dtoff = JACC.array([Int32.((a - rz, b - r, c - r)) for (a, b, c) in nzt])
    htw = [hw[(a * ny + b) * ny + c + 1] for (a, b, c) in nzt]
    dtw = JACC.array(htw)
    dw16 = JACC.array(hw16)
    dout_dnn = JACC.array(Float16, npts)

    D32, H32, W32, r32, rz32 = Int32.((D, H, W, r, rz))
    run_tc() = JACC.parallel_for(range = npts, f = tc_emul_kernel,
        args = (din, dout_tc, dbmat, dactive, D32, H32, W32, r32, rz32), sync = false, shmem_size = 0)
    run_base() = JACC.parallel_for(range = npts ÷ 4, f = base_kernel,
        args = (din, dout_base, dtoff, dtw, Int32(length(htw)), D32, H32, W32), sync = false, shmem_size = 0)
    run_dnn() = JACC.parallel_for(range = npts, f = conv_kernel,
        args = (din, dout_dnn, dw16, D32, H32, W32, r32, rz32), sync = false, shmem_size = 0)

    t_tc_ms = time_ms_per_iter(run_tc, repeat)
    t_base_ms = time_ms_per_iter(run_base, repeat)
    t_dnn_ms = time_ms_per_iter(run_dnn, repeat)

    points = Float64(npts)
    @printf("shape, radius, dims, size, nonzero taps: %s, %d, %d, %d, %d\n",
            shape == SHAPE_BOX ? "box" : "star", r, dims, N, count(!=(0.0f0), hw))
    @printf("tensor-core  time(ms/iter): %g  GStencil/s: %g\n", t_tc_ms, points / t_tc_ms * 1e-6)
    @printf("baseline     time(ms/iter): %g  GStencil/s: %g\n", t_base_ms, points / t_base_ms * 1e-6)
    @printf("speedup (baseline time / tensor-core time): %gx\n", t_base_ms / t_tc_ms)
    @printf("cuDNN        time(ms/iter): %g  GStencil/s: %g\n", t_dnn_ms, points / t_dnn_ms * 1e-6)
    @printf("speedup (cuDNN time / tensor-core time): %gx\n", t_dnn_ms / t_tc_ms)

    verified = true
    if verify
        ref = stencil_reference(shape, r, rz, D, H, W)
        println("Tensor-core result:")
        ok_tc = compare_exact(Array(dout_tc), ref)
        println("Baseline result:")
        ok_base = compare_exact(Array(dout_base), ref)
        # fp16 output: the reference rounded once to fp16
        hdnn = Float32.(Array(dout_dnn))
        ref16 = Float32.(Float16.(ref))
        println("cuDNN result:")
        ok_dnn = compare_exact(hdnn, ref16)
        verified = ok_tc && ok_base && ok_dnn
        println(verified ? "PASSED" : "FAILED")
    else
        println("Skip validating result with reference")
    end
    exit(verified ? 0 : 1)
end

main(ARGS)
