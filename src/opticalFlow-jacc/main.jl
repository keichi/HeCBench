# opticalFlow: Horn-Schunck optical flow on an image pyramid (bilinear
# texture fetches with mirror addressing, Jacobi solver), checked against a CPU
# implementation by the mean L1 difference of the flow fields.
# Ported from opticalFlow-omp (kernels as opticalFlow-cuda, whose textures are
# already the software tex2D_sw; its Jacobi shared-memory tile is only a cache,
# read from global memory here).
# Usage: julia --project=../jacc-common main.jl <frame0.ppm> <frame1.ppm>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THRESHOLD = 0.05f0
const StrideAlignment = 256

iAlignUp(n, m = StrideAlignment) = (r = n % m; r != 0 ? n + m - r : n)

# ---------------- device kernels ----------------
@inline mirror_clamp(i::Int32, size::Int32) =
    (mi = ((i % (Int32(2) * size)) + Int32(2) * size) % (Int32(2) * size); mi >= size ? Int32(2) * size - Int32(1) - mi : mi)

# tex2D_sw: normalized coordinates, mirror addressing, bilinear filtering
@inline function tex2d(ptr, w::Int32, h::Int32, p::Int32, u::Float32, v::Float32)
    fx = u * Float32(w) - 0.5f0
    fy = v * Float32(h) - 0.5f0
    x0 = unsafe_trunc(Int32, floor(fx))
    y0 = unsafe_trunc(Int32, floor(fy))
    tx = fx - Float32(x0)
    ty = fy - Float32(y0)
    cx0 = mirror_clamp(x0, w)
    cx1 = mirror_clamp(x0 + Int32(1), w)
    cy0 = mirror_clamp(y0, h)
    cy1 = mirror_clamp(y0 + Int32(1), h)
    @inbounds v00 = ptr[cy0*p+cx0+1]
    @inbounds v10 = ptr[cy0*p+cx1+1]
    @inbounds v01 = ptr[cy1*p+cx0+1]
    @inbounds v11 = ptr[cy1*p+cx1+1]
    return (1.0f0 - tx) * (1.0f0 - ty) * v00 + tx * (1.0f0 - ty) * v10 +
           (1.0f0 - tx) * ty * v01 + tx * ty * v11
end

@inline xy(i, w::Int32) = divrem((i - 1) % Int32, w)  # (iy, ix)

function downscale_kernel(i, src, sw::Int32, sh::Int32, ss::Int32, nw::Int32, nh::Int32, ns::Int32, out)
    iy, ix = xy(i, nw)
    dx = 1.0f0 / Float32(nw)
    dy = 1.0f0 / Float32(nh)
    x = (Float32(ix) + 0.5f0) * dx
    y = (Float32(iy) + 0.5f0) * dy
    @inbounds out[ix+iy*ns+1] = 0.25f0 * (tex2d(src, sw, sh, ss, x - dx * 0.25f0, y) +
                                          tex2d(src, sw, sh, ss, x + dx * 0.25f0, y) +
                                          tex2d(src, sw, sh, ss, x, y - dy * 0.25f0) +
                                          tex2d(src, sw, sh, ss, x, y + dy * 0.25f0))
    return nothing
end

function upscale_kernel(i, src, w::Int32, h::Int32, s::Int32, nw::Int32, nh::Int32, ns::Int32, scale::Float32, out)
    iy, ix = xy(i, nw)
    x = (Float32(ix) + 0.5f0) / Float32(nw)
    y = (Float32(iy) + 0.5f0) / Float32(nh)
    @inbounds out[ix+iy*ns+1] = tex2d(src, w, h, s, x, y) * scale
    return nothing
end

function warping_kernel(i, src, w::Int32, h::Int32, s::Int32, u, v, out)
    iy, ix = xy(i, w)
    pos = ix + iy * s + Int32(1)
    @inbounds x = (Float32(ix) + u[pos] + 0.5f0) / Float32(w)
    @inbounds y = (Float32(iy) + v[pos] + 0.5f0) / Float32(h)
    @inbounds out[pos] = tex2d(src, w, h, s, x, y)
    return nothing
end

function derivatives_kernel(i, I0, I1, w::Int32, h::Int32, s::Int32, Ix, Iy, Iz)
    iy, ix = xy(i, w)
    pos = ix + iy * s + Int32(1)
    dx = 1.0f0 / Float32(w)
    dy = 1.0f0 / Float32(h)
    x = (Float32(ix) + 0.5f0) * dx
    y = (Float32(iy) + 0.5f0) * dy
    t0 = tex2d(I0, w, h, s, x - 2.0f0 * dx, y)
    t0 -= tex2d(I0, w, h, s, x - 1.0f0 * dx, y) * 8.0f0
    t0 += tex2d(I0, w, h, s, x + 1.0f0 * dx, y) * 8.0f0
    t0 -= tex2d(I0, w, h, s, x + 2.0f0 * dx, y)
    t0 /= 12.0f0
    t1 = tex2d(I1, w, h, s, x - 2.0f0 * dx, y)
    t1 -= tex2d(I1, w, h, s, x - 1.0f0 * dx, y) * 8.0f0
    t1 += tex2d(I1, w, h, s, x + 1.0f0 * dx, y) * 8.0f0
    t1 -= tex2d(I1, w, h, s, x + 2.0f0 * dx, y)
    t1 /= 12.0f0
    @inbounds Ix[pos] = (t0 + t1) * 0.5f0
    @inbounds Iz[pos] = tex2d(I1, w, h, s, x, y) - tex2d(I0, w, h, s, x, y)
    t0 = tex2d(I0, w, h, s, x, y - 2.0f0 * dy)
    t0 -= tex2d(I0, w, h, s, x, y - 1.0f0 * dy) * 8.0f0
    t0 += tex2d(I0, w, h, s, x, y + 1.0f0 * dy) * 8.0f0
    t0 -= tex2d(I0, w, h, s, x, y + 2.0f0 * dy)
    t0 /= 12.0f0
    t1 = tex2d(I1, w, h, s, x, y - 2.0f0 * dy)
    t1 -= tex2d(I1, w, h, s, x, y - 1.0f0 * dy) * 8.0f0
    t1 += tex2d(I1, w, h, s, x, y + 1.0f0 * dy) * 8.0f0
    t1 -= tex2d(I1, w, h, s, x, y + 2.0f0 * dy)
    t1 /= 12.0f0
    @inbounds Iy[pos] = (t0 + t1) * 0.5f0
    return nothing
end

function jacobi_kernel(i, du0, dv0, Ix, Iy, Iz, w::Int32, h::Int32, s::Int32, alpha::Float32, du1, dv1)
    iy, ix = xy(i, w)
    pos = iy * s + ix + Int32(1)
    left = iy * s + max(ix - Int32(1), Int32(0)) + Int32(1)
    right = iy * s + min(ix + Int32(1), w - Int32(1)) + Int32(1)
    up = min(iy + Int32(1), h - Int32(1)) * s + ix + Int32(1)
    down = max(iy - Int32(1), Int32(0)) * s + ix + Int32(1)
    @inbounds sumU = (du0[left] + du0[right] + du0[up] + du0[down]) * 0.25f0
    @inbounds sumV = (dv0[left] + dv0[right] + dv0[up] + dv0[down]) * 0.25f0
    @inbounds ixp, iyp, izp = Ix[pos], Iy[pos], Iz[pos]
    frac = (ixp * sumU + iyp * sumV + izp) / (ixp * ixp + iyp * iyp + alpha)
    @inbounds du1[pos] = sumU - ixp * frac
    @inbounds dv1[pos] = sumV - iyp * frac
    return nothing
end

@inline add_kernel(i, a, b, out) = (@inbounds out[i] = a[i] + b[i]; nothing)
@inline zero_kernel(i, a, b, c, d) = (@inbounds a[i] = 0.0f0; @inbounds b[i] = 0.0f0;
                                      @inbounds c[i] = 0.0f0; @inbounds d[i] = 0.0f0; nothing)

launch(n, f, args...) = JACC.parallel_for(range = Int(n), f = f, args = args, sync = false, shmem_size = 0)

function compute_flow_jacc(I0, I1, width, height, stride, alpha, nLevels, nWarpIters, nSolverIters, u, v)
    println("Computing optical flow on GPU...")
    pixelCount = stride * height
    buf() = JACC.array(Float32, pixelCount)
    d_tmp, d_du0, d_dv0, d_du1, d_dv1 = buf(), buf(), buf(), buf(), buf()
    d_Ix, d_Iy, d_Iz, d_u, d_v, d_nu, d_nv = buf(), buf(), buf(), buf(), buf(), buf(), buf()

    pI0 = Vector{typeof(d_tmp)}(undef, nLevels)
    pI1 = Vector{typeof(d_tmp)}(undef, nLevels)
    pW = zeros(Int32, nLevels)
    pH = zeros(Int32, nLevels)
    pS = zeros(Int32, nLevels)

    cl = nLevels  # 1-based currentLevel + 1
    pI0[cl] = JACC.array(I0)
    pI1[cl] = JACC.array(I1)
    pW[cl], pH[cl], pS[cl] = width, height, stride
    while cl > 1
        nw = pW[cl] ÷ Int32(2)
        nh = pH[cl] ÷ Int32(2)
        ns = Int32(iAlignUp(nw))
        pI0[cl-1] = JACC.array(Float32, Int(ns) * nh)
        pI1[cl-1] = JACC.array(Float32, Int(ns) * nh)
        launch(nw * nh, downscale_kernel, pI0[cl], pW[cl], pH[cl], pS[cl], nw, nh, ns, pI0[cl-1])
        launch(nw * nh, downscale_kernel, pI1[cl], pW[cl], pH[cl], pS[cl], nw, nh, ns, pI1[cl-1])
        pW[cl-1], pH[cl-1], pS[cl-1] = nw, nh, ns
        cl -= 1
    end

    fill!(d_u, 0.0f0)
    fill!(d_v, 0.0f0)
    while cl <= nLevels
        w, h, s = pW[cl], pH[cl], pS[cl]
        for _ in 1:nWarpIters
            launch(pixelCount, zero_kernel, d_du0, d_dv0, d_du1, d_dv1)
            launch(w * h, warping_kernel, pI1[cl], w, h, s, d_u, d_v, d_tmp)
            launch(w * h, derivatives_kernel, pI0[cl], d_tmp, w, h, s, d_Ix, d_Iy, d_Iz)
            for _ in 1:nSolverIters
                launch(w * h, jacobi_kernel, d_du0, d_dv0, d_Ix, d_Iy, d_Iz, w, h, s, alpha, d_du1, d_dv1)
                d_du0, d_du1 = d_du1, d_du0
                d_dv0, d_dv1 = d_dv1, d_dv0
            end
            launch(h * s, add_kernel, d_u, d_du0, d_u)
            launch(h * s, add_kernel, d_v, d_dv0, d_v)
        end
        if cl != nLevels
            scaleX = Float32(pW[cl+1]) / Float32(w)
            launch(pW[cl+1] * pH[cl+1], upscale_kernel, d_u, w, h, s, pW[cl+1], pH[cl+1], pS[cl+1], scaleX, d_nu)
            scaleY = Float32(pH[cl+1]) / Float32(h)
            launch(pW[cl+1] * pH[cl+1], upscale_kernel, d_v, w, h, s, pW[cl+1], pH[cl+1], pS[cl+1], scaleY, d_nv)
            d_u, d_nu = d_nu, d_u
            d_v, d_nv = d_nv, d_v
        end
        cl += 1
    end
    copyto!(u, d_u)
    copyto!(v, d_v)
    for a in (pI0..., pI1..., d_tmp, d_du0, d_dv0, d_du1, d_dv1, d_Ix, d_Iy, d_Iz, d_u, d_v, d_nu, d_nv)
        finalize(a)
    end
end

# ---------------- CPU reference (flowGold) ----------------
@inline function tex2d_gold(t, w, h, s, x::Float32, y::Float32)
    ipx = trunc(x)
    ipy = trunc(y)
    dx = abs(x - ipx)  # modff
    dy = abs(y - ipy)
    ix0 = unsafe_trunc(Int, ipx)
    iy0 = unsafe_trunc(Int, ipy)
    ix0 < 0 && (ix0 = abs(ix0 + 1))
    iy0 < 0 && (iy0 = abs(iy0 + 1))
    ix0 >= w && (ix0 = w * 2 - ix0 - 1)
    iy0 >= h && (iy0 = h * 2 - iy0 - 1)
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    ix1 >= w && (ix1 = w * 2 - ix1 - 1)
    iy1 >= h && (iy1 = h * 2 - iy1 - 1)
    @inbounds begin
        res = t[ix0+iy0*s+1] * (1.0f0 - dx) * (1.0f0 - dy)
        res += t[ix1+iy0*s+1] * dx * (1.0f0 - dy)
        res += t[ix0+iy1*s+1] * (1.0f0 - dx) * dy
        res += t[ix1+iy1*s+1] * dx * dy
    end
    return res
end

@inline function tex2di_gold(src, w, h, s, x, y)
    x < 0 && (x = abs(x + 1))
    y < 0 && (y = abs(y + 1))
    x >= w && (x = w * 2 - x - 1)
    y >= h && (y = h * 2 - y - 1)
    @inbounds return src[x+y*s+1]
end

function downscale_gold(src, width, height, stride, nw, nh, ns, out)
    for i in 0:(nh-1), j in 0:(nw-1)
        sx = j * 2
        sy = i * 2
        sum = tex2di_gold(src, width, height, stride, sx, sy)
        sum += tex2di_gold(src, width, height, stride, sx, sy + 1)
        sum += tex2di_gold(src, width, height, stride, sx + 1, sy)
        sum += tex2di_gold(src, width, height, stride, sx + 1, sy + 1)
        sum *= 0.25f0
        out[j+i*ns+1] = sum
    end
end

function upscale_gold(src, width, height, stride, nw, nh, ns, scale, out)
    for i in 0:(nh-1), j in 0:(nw-1)
        x = (Float32(j) - 0.5f0) * 0.5f0
        y = (Float32(i) - 0.5f0) * 0.5f0
        out[j+i*ns+1] = tex2d_gold(src, width, height, stride, x, y) * scale
    end
end

function warp_gold(src, w, h, s, u, v, out)
    for i in 0:(h-1), j in 0:(w-1)
        pos = j + i * s + 1
        x = Float32(j) + u[pos]
        y = Float32(i) + v[pos]
        out[pos] = tex2d_gold(src, w, h, s, x, y)
    end
end

function derivatives_gold(I0, I1, w, h, s, Ix, Iy, Iz)
    for i in 0:(h-1), j in 0:(w-1)
        pos = j + i * s + 1
        t0 = tex2di_gold(I0, w, h, s, j - 2, i)
        t0 -= tex2di_gold(I0, w, h, s, j - 1, i) * 8.0f0
        t0 += tex2di_gold(I0, w, h, s, j + 1, i) * 8.0f0
        t0 -= tex2di_gold(I0, w, h, s, j + 2, i)
        t0 /= 12.0f0
        t1 = tex2di_gold(I1, w, h, s, j - 2, i)
        t1 -= tex2di_gold(I1, w, h, s, j - 1, i) * 8.0f0
        t1 += tex2di_gold(I1, w, h, s, j + 1, i) * 8.0f0
        t1 -= tex2di_gold(I1, w, h, s, j + 2, i)
        t1 /= 12.0f0
        Ix[pos] = (t0 + t1) * 0.5f0
        Iz[pos] = I1[pos] - I0[pos]
        t0 = tex2di_gold(I0, w, h, s, j, i - 2)
        t0 -= tex2di_gold(I0, w, h, s, j, i - 1) * 8.0f0
        t0 += tex2di_gold(I0, w, h, s, j, i + 1) * 8.0f0
        t0 -= tex2di_gold(I0, w, h, s, j, i + 2)
        t0 /= 12.0f0
        t1 = tex2di_gold(I1, w, h, s, j, i - 2)
        t1 -= tex2di_gold(I1, w, h, s, j, i - 1) * 8.0f0
        t1 += tex2di_gold(I1, w, h, s, j, i + 1) * 8.0f0
        t1 -= tex2di_gold(I1, w, h, s, j, i + 2)
        t1 /= 12.0f0
        Iy[pos] = (t0 + t1) * 0.5f0
    end
end

function solve_gold(du0, dv0, Ix, Iy, Iz, w, h, s, alpha, du1, dv1)
    @inbounds for i in 0:(h-1), j in 0:(w-1)
        pos = j + i * s + 1
        left = j != 0 ? pos - 1 : pos
        right = j != w - 1 ? pos + 1 : pos
        down = i != 0 ? pos - s : pos
        up = i != h - 1 ? pos + s : pos
        sumU = (du0[left] + du0[right] + du0[up] + du0[down]) * 0.25f0
        sumV = (dv0[left] + dv0[right] + dv0[up] + dv0[down]) * 0.25f0
        frac = (Ix[pos] * sumU + Iy[pos] * sumV + Iz[pos]) / (Ix[pos] * Ix[pos] + Iy[pos] * Iy[pos] + alpha)
        du1[pos] = sumU - Ix[pos] * frac
        dv1[pos] = sumV - Iy[pos] * frac
    end
end

function compute_flow_gold(I0, I1, width, height, stride, alpha, nLevels, nWarpIters, nSolverIters, u0, v0)
    println("Computing optical flow on CPU...")
    n = height * stride
    tmp, du0, dv0, du1, dv1 = zeros(Float32, n), zeros(Float32, n), zeros(Float32, n), zeros(Float32, n), zeros(Float32, n)
    Ix, Iy, Iz, nu, nv = zeros(Float32, n), zeros(Float32, n), zeros(Float32, n), zeros(Float32, n), zeros(Float32, n)
    u, v = u0, v0
    pI0 = Vector{Vector{Float32}}(undef, nLevels)
    pI1 = Vector{Vector{Float32}}(undef, nLevels)
    pW = zeros(Int, nLevels)
    pH = zeros(Int, nLevels)
    pS = zeros(Int, nLevels)
    cl = nLevels
    pI0[cl], pI1[cl] = I0, I1
    pW[cl], pH[cl], pS[cl] = width, height, stride
    while cl > 1
        nw = pW[cl] ÷ 2
        nh = pH[cl] ÷ 2
        ns = iAlignUp(nw)
        pI0[cl-1] = zeros(Float32, ns * nh)
        pI1[cl-1] = zeros(Float32, ns * nh)
        downscale_gold(pI0[cl], pW[cl], pH[cl], pS[cl], nw, nh, ns, pI0[cl-1])
        downscale_gold(pI1[cl], pW[cl], pH[cl], pS[cl], nw, nh, ns, pI1[cl-1])
        pW[cl-1], pH[cl-1], pS[cl-1] = nw, nh, ns
        cl -= 1
    end
    fill!(u, 0.0f0)
    fill!(v, 0.0f0)
    while cl <= nLevels
        for _ in 1:nWarpIters
            fill!(du0, 0.0f0); fill!(dv0, 0.0f0); fill!(du1, 0.0f0); fill!(dv1, 0.0f0)
            warp_gold(pI1[cl], pW[cl], pH[cl], pS[cl], u, v, tmp)
            derivatives_gold(pI0[cl], tmp, pW[cl], pH[cl], pS[cl], Ix, Iy, Iz)
            for _ in 1:nSolverIters
                solve_gold(du0, dv0, Ix, Iy, Iz, pW[cl], pH[cl], pS[cl], alpha, du1, dv1)
                du0, du1 = du1, du0
                dv0, dv1 = dv1, dv0
            end
            for k in 1:(pH[cl]*pS[cl])
                u[k] += du0[k]
                v[k] += dv0[k]
            end
        end
        if cl != nLevels
            scaleX = Float32(pW[cl+1]) / Float32(pW[cl])
            upscale_gold(u, pW[cl], pH[cl], pS[cl], pW[cl+1], pH[cl+1], pS[cl+1], scaleX, nu)
            scaleY = Float32(pH[cl+1]) / Float32(pH[cl])
            upscale_gold(v, pW[cl], pH[cl], pS[cl], pW[cl+1], pH[cl+1], pS[cl+1], scaleY, nv)
            u, nu = nu, u
            v, nv = nv, v
        end
        cl += 1
    end
    if u !== u0
        copyto!(u0, u)
        copyto!(v0, v)
    end
end

# ---------------- I/O ----------------
function load_image(name)
    @printf("Loading \"%s\" ...\n", name)
    if !isfile(name)
        println("File not found")
        return nothing
    end
    io = open(name)
    magic = readline(io)
    if !startswith(magic, "P6")
        println("Invalid file format")
        return nothing
    end
    vals = Int[]
    while length(vals) < 3
        line = readline(io)
        startswith(line, "#") && continue
        append!(vals, parse.(Int, split(line)))
    end
    w, h = vals[1], vals[2]
    data = read(io, 3 * w * h)
    close(io)
    s = iAlignUp(w)
    img = zeros(Float32, s * h)
    for i in 0:(h-1), j in 0:(w-1)
        img[j+i*s+1] = Float32(data[3*(j+i*w)+1]) / 255.0f0
    end
    return img, w, h, s
end

function write_flo(name, w, h, s, u, v)
    open(name, "w") do io
        write(io, 202021.25f0, Int32(w), Int32(h))
        for i in 0:(h-1), j in 0:(w-1)
            write(io, u[j+i*s+1], v[j+i*s+1])
        end
    end
end

function compare_with_gold(width, height, stride, uGold, vGold, u, v)
    err = 0.0f0
    for i in 0:(height-1), j in 0:(width-1)
        pos = j + i * stride + 1
        err += abs(u[pos] - uGold[pos]) + abs(v[pos] - vGold[pos])
    end
    err /= Float32(width * height)
    @printf("L1 error : %.6f\n", err)
    return err < THRESHOLD
end

function main(args)
    println("HSOpticalFlow Starting...\n")
    src = load_image(args[1])
    src === nothing && exit(1)
    tgt = load_image(args[2])
    tgt === nothing && exit(1)
    h_source, width, height, stride = src
    h_target = tgt[1]

    uGold = zeros(Float32, stride * height)
    vGold = zeros(Float32, stride * height)
    u = zeros(Float32, stride * height)
    v = zeros(Float32, stride * height)

    alpha = 0.2f0
    nLevels = 5
    nSolverIters = 500
    nWarpIters = 3

    t = time_ns()
    compute_flow_gold(h_source, h_target, width, height, stride, alpha, nLevels, nWarpIters, nSolverIters, uGold, vGold)
    @printf("Processing time on CPU: %f (ms)\n", Float32((time_ns() - t) / 1e6))

    W, H, S = Int32(width), Int32(height), Int32(stride)
    redirect_stdout(devnull) do  # JIT warm-up of every kernel
        compute_flow_jacc(h_source, h_target, W, H, S, alpha, nLevels, 1, 1, u, v)
    end
    GC.gc()
    t = time_ns()
    compute_flow_jacc(h_source, h_target, W, H, S, alpha, nLevels, nWarpIters, nSolverIters, u, v)
    @printf("Processing time on Device: %f (ms)\n", Float32((time_ns() - t) / 1e6))

    status = compare_with_gold(width, height, stride, uGold, vGold, u, v)
    write_flo("FlowGPU.flo", width, height, stride, u, v)
    write_flo("FlowCPU.flo", width, height, stride, uGold, vGold)
    exit(status ? 0 : 1)
end

main(ARGS)
