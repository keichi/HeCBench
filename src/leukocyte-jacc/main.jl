# leukocyte (Rodinia): detect leukocytes in the first video frame (GICOV and
# dilation kernels, spline snakes on the host) and track them across frames
# (IMGVF kernel, one block per cell, ellipse snakes on the host).
# Ported from leukocyte-cuda. Usage: julia --project=../jacc-common main.jl <input.avi> <frames>
# Only what the run uses is ported: avilib is a minimal AVI reader (from
# heartwall-jacc), meschach's MAT is a flat row-major Float64 matrix (its
# unchecked me[i][j] indexing included) plus the LU inverse TMatrix needs.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NCIRCLES = 7
const NPOINTS = 150
const RADIUS = 10
const MIN_RAD = RADIUS - 2
const MAX_RAD = RADIUS * 2
const MaxR = MAX_RAD + 2
const TOP = 110
const BOTTOM = 328
const PI_D = 3.14159                  # misc_math.h's PI

# glibc libm, as the C host code calls it (sincosf/sincos)
csin(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)
ccos(x::Float64) = ccall((:cos, "libm.so.6"), Float64, (Float64,), x)
csinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
ccosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
cfmax(a, b) = isnan(a) ? b : isnan(b) ? a : max(a, b)
cfmin(a, b) = isnan(a) ? b : isnan(b) ? a : min(a, b)
ctrunc(x) = unsafe_trunc(Int, x)      # C (int) conversion

# ---------------------------------------------------------------- AVI input
# Minimal reader for what avilib's AVI_open_input_file(.., 1) / AVI_read_frame
# do on this file: video chunks listed in idx1 (copied from heartwall-jacc).
struct AVI
    io::IOStream
    width::Int
    height::Int
    pos::Vector{Int}
    len::Vector{Int}
end

function avi_open(path)
    io = open(path, "r")
    rd32(p) = (seek(io, p); Int(read(io, UInt32)))
    tag(p) = (seek(io, p); String(read(io, 4)))
    tag(0) == "RIFF" && tag(8) == "AVI " || error("Error with AVI_open_input_file: not an AVI")
    fsize = filesize(path)
    width = height = 0
    movi_start = 0
    idx = 0
    nidx = 0
    vtag = ""
    function walk(p, stop)
        while p + 8 <= stop
            t = tag(p)
            n = rd32(p + 4)
            if t == "LIST"
                lt = tag(p + 8)
                if lt == "movi"
                    movi_start = p + 12
                else
                    walk(p + 12, p + 8 + n)
                end
            elseif t == "strh" && tag(p + 8) == "vids" && vtag == ""
                vtag = "00d"  # first video stream: "00db"/"00dc"
            elseif t == "strf" && vtag == "00d" && width == 0
                width = rd32(p + 12)
                height = rd32(p + 16)
            elseif t == "idx1"
                idx = p + 8
                nidx = n ÷ 16
            end
            p += 8 + n + (n & 1)
        end
    end
    walk(12, fsize)
    (movi_start > 0 && idx > 0 && width > 0) || error("Error with AVI_open_input_file")
    ents = [(tag(idx + 16k), rd32(idx + 16k + 8), rd32(idx + 16k + 12)) for k in 0:nidx-1]
    vids = [(t, p, l) for (t, p, l) in ents if lowercase(t[1:3]) == vtag]
    t0, p0, l0 = vids[1]
    ioff = if tag(p0) == t0 && rd32(p0 + 4) == l0
        8                       # index from start of file
    elseif tag(p0 + movi_start - 4) == t0 && rd32(p0 + movi_start) == l0
        movi_start + 4          # index from start of movi list
    else
        error("shortcut: AVI without a usable idx1 is not supported")
    end
    AVI(io, width, height, [p + ioff for (_, p, _) in vids], [l for (_, _, l) in vids])
end

# ---------------------------------------------------------------- meschach MAT
# Row-major like meschach's base array; me[i][j] = d[i*n + j + 1] (0-based i, j),
# so the original's out-of-row accesses (row 0 of a 9x1 matrix) read the same.
struct Mat
    m::Int
    n::Int
    d::Vector{Float64}
end
Mat(m, n) = Mat(m, n, zeros(m * n))
Base.@propagate_inbounds mget(A::Mat, i, j) = A.d[i*A.n+j+1]
Base.@propagate_inbounds mset!(A::Mat, i, j, v) = (A.d[i*A.n+j+1] = v)

# get_frame + chop_flip_image
function get_frame(a::AVI, frame_num, cropped, scaled)
    if frame_num < 0 || frame_num >= length(a.pos)
        println(stderr, "Error with AVI_read_frame")
        exit(255)
    end
    width, height = a.width, a.height
    buf = zeros(UInt8, width * height)
    seek(a.io, a.pos[frame_num+1])
    read!(a.io, view(buf, 1:min(a.len[frame_num+1], width * height)))
    top, bottom = cropped != 0 ? (TOP, BOTTOM) : (0, height - 1)
    left, right = 0, width - 1
    res = Mat(bottom - top + 1, right - left + 1)
    scale = 1.0 / 255.0
    for i in 0:bottom-top, j in 0:right-left
        v = Float64(buf[(height-1-(i+top))*width+(j+left)+1])
        mset!(res, i, j, scaled != 0 ? v * scale : v)
    end
    return res
end

function gradient_x(input::Mat)
    r = Mat(input.m, input.n)
    for i in 0:r.m-1, j in 0:r.n-1
        if j == 0
            mset!(r, i, j, mget(input, i, j + 1) - mget(input, i, j))
        elseif j == input.n - 1
            mset!(r, i, j, mget(input, i, j) - mget(input, i, j - 1))
        else
            mset!(r, i, j, (mget(input, i, j + 1) - mget(input, i, j - 1)) / 2.0)
        end
    end
    return r
end

function gradient_y(input::Mat)
    r = Mat(input.m, input.n)
    for i in 0:r.n-1, j in 0:r.m-1
        if j == 0
            mset!(r, j, i, mget(input, j + 1, i) - mget(input, j, i))
        elseif j == input.m - 1
            mset!(r, j, i, mget(input, j, i) - mget(input, j - 1, i))
        else
            mset!(r, j, i, (mget(input, j + 1, i) - mget(input, j - 1, i)) / 2.0)
        end
    end
    return r
end

function vmean(v::Vector{Float64})
    s = 0.0
    for x in v
        s += x
    end
    return s / length(v)
end

double_eq(a, b) = abs(a - b) < 0.000001

function structuring_element(radius)
    m = n = radius * 2 + 1
    res = Vector{Float32}(undef, m * n)
    for i in 0:m-1, j in 0:n-1
        res[i*m+j+1] = sqrt(Float32((i - radius) * (i - radius) + (j - radius) * (j - radius))) <= radius ? 1.0f0 : 0.0f0
    end
    return res
end

# mmtr_mlt: A.B^T (__ip__ without VUNROLL)
function mmtr_mlt(A::Mat, B::Mat)
    out = Mat(A.m, B.m)
    for i in 0:A.m-1, j in 0:B.m-1
        s = 0.0
        for k in 0:A.n-1
            s += mget(A, i, k) * mget(B, j, k)
        end
        mset!(out, i, j, s)
    end
    return out
end

# mtrm_mlt: A^T.B
function mtrm_mlt(A::Mat, B::Mat)
    out = Mat(A.n, B.n)
    for k in 0:A.m-1, i in 0:A.n-1
        a = mget(A, k, i)
        a != 0.0 || continue
        for j in 0:B.n-1
            mset!(out, i, j, mget(out, i, j) + a * mget(B, k, j))
        end
    end
    return out
end

# meschach m_inverse: LUfactor (scaled partial pivoting) + LUsolve per column
function m_inverse(A::Mat)
    n = A.m
    LU = Mat(n, n, copy(A.d))
    pivot = collect(0:n-1)
    tiny = 10.0 / Inf
    scale = [maximum(abs(mget(LU, i, j)) for j in 0:n-1; init = 0.0) for i in 0:n-1]
    for k in 0:n-2
        max1 = 0.0
        i_max = -1
        for i in k:n-1
            if abs(scale[i+1]) >= tiny * abs(mget(LU, i, k))
                temp = abs(mget(LU, i, k)) / scale[i+1]
                if temp > max1
                    max1 = temp
                    i_max = i
                end
            end
        end
        if i_max == -1
            mset!(LU, k, k, 0.0)
            continue
        end
        if i_max != k
            pivot[i_max+1], pivot[k+1] = pivot[k+1], pivot[i_max+1]
            for j in 0:n-1
                t = mget(LU, i_max, j)
                mset!(LU, i_max, j, mget(LU, k, j))
                mset!(LU, k, j, t)
            end
        end
        for i in k+1:n-1
            temp = mget(LU, i, k) / mget(LU, k, k)
            mset!(LU, i, k, temp)
            for j in k+1:n-1
                mset!(LU, i, j, mget(LU, i, j) + (-temp) * mget(LU, k, j))
            end
        end
    end
    out = Mat(n, n)
    x = zeros(n)
    for c in 0:n-1
        b = zeros(n)
        b[c+1] = 1.0
        for i in 0:n-1                         # px_vec
            x[i+1] = b[pivot[i+1]+1]
        end
        i = 0                                  # Lsolve, diag 1
        while i < n && x[i+1] == 0.0
            i += 1
        end
        i_lim = i
        while i < n
            s = x[i+1]
            ip = 0.0
            for j in i_lim:i-1
                ip += mget(LU, i, j) * x[j+1]
            end
            x[i+1] = (s - ip) / 1.0
            i += 1
        end
        i = n - 1                              # Usolve, explicit diagonal
        while i >= 0 && x[i+1] == 0.0
            i -= 1
        end
        i_lim = i
        while i >= 0
            s = x[i+1]
            ip = 0.0
            for j in i+1:i_lim
                ip += mget(LU, i, j) * x[j+1]
            end
            s -= ip
            abs(mget(LU, i, i)) <= tiny * abs(s) && error("Usolve: singular matrix")
            x[i+1] = s / mget(LU, i, i)
            i -= 1
        end
        for r in 0:n-1
            mset!(out, r, c, x[r+1])
        end
    end
    return out
end

function spline_index(N)
    a = [i == 0 ? N - 1 : i - 1 for i in 0:N-1]
    b = collect(0:N-1)
    c = [i == N - 1 ? 0 : i + 1 for i in 0:N-1]
    d = [i < N - 2 ? i + 2 : i - (N - 2) for i in 0:N-1]
    return a, b, c, d
end

function TMatrix(N, M)
    aindex, bindex, cindex, dindex = spline_index(N)
    B = Mat(N * M, N)
    LB = Mat(M, N)
    for i in 0:N-1
        fill!(LB.d, 0.0)
        for j in 0:M-1
            s = Float64(j) / Float64(M)
            a = (-1.0 * s * s * s + 3.0 * s * s - 3.0 * s + 1.0) / 6.0
            b = (3.0 * s * s * s - 6.0 * s * s + 4.0) / 6.0
            c = (-3.0 * s * s * s + 3.0 * s * s + 3.0 * s + 1.0) / 6.0
            d = s * s * s / 6.0
            mset!(LB, j, aindex[i+1], a)
            mset!(LB, j, bindex[i+1], b)
            mset!(LB, j, cindex[i+1], c)
            mset!(LB, j, dindex[i+1], d)
        end
        for m in i*M:(i+1)*M-1, n in 0:N-1
            mset!(B, m, n, mget(LB, m % M, n))
        end
    end
    B_TEMP = mtrm_mlt(B, B)
    B_TEMP_INV = m_inverse(B_TEMP)
    return mmtr_mlt(B_TEMP_INV, B)
end

function uniformseg(cx::Vector{Float64}, cy::Vector{Float64}, x::Mat, y::Mat)
    dx = zeros(36); dy = zeros(36); dist = zeros(36); dsum = zeros(36)
    index = zeros(Int, 36)
    perm = 0.0
    for i in 1:36
        k = i % 36
        dx[k+1] = cx[k+1] - cx[(i-1)%36+1]
        dy[k+1] = cy[k+1] - cy[(i-1)%36+1]
        dist[k+1] = sqrt(dx[k+1] * dx[k+1] + dy[k+1] * dy[k+1])
        perm += dist[k+1]
    end
    uperm = perm / 36.0
    dsum[1] = dist[1]
    for i in 1:35
        dsum[i+1] = dsum[i] + dist[i+1]
    end
    for i in 0:35
        minimum = floatmax(Float64)
        min_index = 0
        for j in 0:35
            temp = abs(dsum[j+1] - Float64(i) * uperm)
            if temp < minimum
                minimum = temp
                min_index = j
            end
        end
        index[i+1] = min_index
    end
    for i in 0:35
        mset!(x, 0, i, cx[index[i+1]+1])
        mset!(y, 0, i, cy[index[i+1]+1])
    end
end

function m_min(A::Mat)
    mn = floatmax(Float64)
    for i in 0:A.m-1, j in 0:A.n-1
        t = mget(A, i, j)
        t < mn && (mn = t)
    end
    return mn
end

function m_max(A::Mat)
    mx = floatmin(Float64)                      # DBL_MIN
    for i in 0:A.m-1, j in 0:A.n-1
        t = mget(A, i, j)
        t > mx && (mx = t)
    end
    return mx
end

function getsampling(m::Mat, ns)
    N = max(m.n, m.m)
    M = ns
    aindex, bindex, cindex, dindex = spline_index(N)
    retval = zeros(N * M)
    for i in 0:N-1, j in 0:M-1
        s = Float64(j) / Float64(M)
        a = mget(m, 0, aindex[i+1]) * (-1.0 * s * s * s + 3.0 * s * s - 3.0 * s + 1.0)
        b = mget(m, 0, bindex[i+1]) * (3.0 * s * s * s - 6.0 * s * s + 4.0)
        c = mget(m, 0, cindex[i+1]) * (-3.0 * s * s * s + 3.0 * s * s + 3.0 * s + 1.0)
        d = mget(m, 0, dindex[i+1]) * s * s * s
        retval[i*M+j+1] = (a + b + c + d) / 6.0
    end
    return retval
end

function getfdriv(m::Mat, ns)
    N = max(m.n, m.m)
    M = ns
    aindex, bindex, cindex, dindex = spline_index(N)
    retval = zeros(N * M)
    for i in 0:N-1, j in 0:M-1
        s = Float64(j) / Float64(M)
        a = mget(m, 0, aindex[i+1]) * (-3.0 * s * s + 6.0 * s - 3.0)
        b = mget(m, 0, bindex[i+1]) * (9.0 * s * s - 12.0 * s)
        c = mget(m, 0, cindex[i+1]) * (-9.0 * s * s + 6.0 * s + 3.0)
        d = mget(m, 0, dindex[i+1]) * (3.0 * s * s)
        retval[i*M+j+1] = (a + b + c + d) / 6.0
    end
    return retval
end

# Bilinear interpolation; returns the 1 x dim row as a vector
function linear_interp2(m::Mat, X::Vector{Float64}, Y::Vector{Float64})
    r = zeros(length(X))
    for i in eachindex(X)
        x_coord = X[i]
        y_coord = Y[i]
        l = ctrunc(x_coord)
        k = ctrunc(y_coord)
        a = x_coord - Float64(l)
        b = y_coord - Float64(k)
        r[i] = (1.0 - a) * (1.0 - b) * mget(m, k, l) +
               a * (1.0 - b) * mget(m, k, l + 1) +
               (1.0 - a) * b * mget(m, k + 1, l) +
               a * b * mget(m, k + 1, l + 1)
    end
    return r
end

@inline function ctrl_update!(dCx, dCy, ix, A, B, delta, XYk, XXk, YYk, D, D_3, ix1, iy1, ix2, iy2)
    Tx1 = A - delta * XYk * B / D_3
    Tx2 = -1.0 * delta * (B / D - XXk * B / D_3)
    Tx3 = A + delta * XYk * B / D_3
    Tx4 = delta * (B / D - XXk * B / D_3)
    Ty1 = delta * (B / D - YYk * B / D_3)
    Ty2 = A + delta * XYk * B / D_3
    Ty3 = -1.0 * delta * (B / D - YYk * B / D_3)
    Ty4 = A - delta * XYk * B / D_3
    dCx[ix+1] = dCx[ix+1] + Tx1 * ix1 + Tx2 * iy1 - Tx3 * ix2 - Tx4 * iy2
    dCy[ix+1] = dCy[ix+1] + Ty1 * ix1 + Ty2 * iy1 - Ty3 * ix2 - Ty4 * iy2
end

function splineenergyform01(Cx::Mat, Cy::Mat, Ix::Mat, Iy::Mat, ns, delta, dt, typeofcell)
    X = getsampling(Cx, ns)
    Y = getsampling(Cy, ns)
    Xs = getfdriv(Cx, ns)
    Ys = getfdriv(Cy, ns)
    nd = length(Ys)
    Nx = [Ys[i] / sqrt(Xs[i] * Xs[i] + Ys[i] * Ys[i]) for i in 1:nd]
    Ny = [-1.0 * Xs[i] / sqrt(Xs[i] * Xs[i] + Ys[i] * Ys[i]) for i in 1:nd]
    X1 = [X[i] + delta * Nx[i] for i in 1:nd]
    Y1 = [Y[i] + delta * Ny[i] for i in 1:nd]
    X2 = [X[i] - delta * Nx[i] for i in 1:nd]
    Y2 = [Y[i] + delta * Ny[i] for i in 1:nd]   # sic: + in the original
    Ix1 = linear_interp2(Ix, X1, Y1)
    Iy1 = linear_interp2(Iy, X1, Y1)
    Ix2 = linear_interp2(Ix, X2, Y2)
    Iy2 = linear_interp2(Iy, X2, Y2)
    N = Cx.m
    aindex, bindex, cindex, dindex = spline_index(N)
    XY = [Xs[i] * Ys[i] for i in 1:nd]
    XX = [Xs[i] * Xs[i] for i in 1:nd]
    YY = [Ys[i] * Ys[i] for i in 1:nd]
    dCx = zeros(Cx.m)
    dCy = zeros(Cy.m)
    for i in 0:Cx.m-1, j in 0:ns-1
        s = Float64(j) / Float64(ns)
        A1 = (-1.0 * (s - 1.0) * (s - 1.0) * (s - 1.0)) / 6.0
        A2 = (3.0 * s * s * s - 6.0 * s * s + 4.0) / 6.0
        A3 = (-3.0 * s * s * s + 3.0 * s * s + 3.0 * s + 1.0) / 6.0
        A4 = s * s * s / 6.0
        B1 = (-3.0 * s * s + 6.0 * s - 3.0) / 6.0
        B2 = (9.0 * s * s - 12.0 * s) / 6.0
        B3 = (-9.0 * s * s + 6.0 * s + 3.0) / 6.0
        B4 = 3.0 * s * s / 6.0
        k = i * ns + j + 1
        D = sqrt(Xs[k] * Xs[k] + Ys[k] * Ys[k])
        D_3 = D * D * D
        args = (delta, XY[k], XX[k], YY[k], D, D_3, Ix1[k], Iy1[k], Ix2[k], Iy2[k])
        ctrl_update!(dCx, dCy, aindex[i+1], A1, B1, args...)
        ctrl_update!(dCx, dCy, bindex[i+1], A2, B2, args...)
        ctrl_update!(dCx, dCy, cindex[i+1], A3, B3, args...)
        ctrl_update!(dCx, dCy, dindex[i+1], A4, B4, args...)
    end
    # sic: only Cx(0, 0..n-1) = Cx(1, ..) +- dt*dCx (n = 1 here)
    sgn = typeofcell == 1 ? -1 : 1
    for i in 0:Cx.n-1
        mset!(Cx, 0, i, sgn < 0 ? mget(Cx, 1, i) - dt * dCx[i+1] : mget(Cx, 1, i) + dt * dCx[i+1])
    end
    for i in 0:Cy.n-1
        mset!(Cy, 0, i, sgn < 0 ? mget(Cy, 1, i) - dt * dCy[i+1] : mget(Cy, 1, i) + dt * dCy[i+1])
    end
end

# ---------------------------------------------------------------- kernels
@inline function gicov_kernel(gid1, grad_x, grad_y, sin_angle, cos_angle, tX, tY, gicov,
                              local_work_size::Int32, grad_m::Int32)
    gid = (gid1 - 1) % Int32
    i = gid ÷ local_work_size + Int32(MAX_RAD + 2)
    j = gid % local_work_size + Int32(MAX_RAD + 2)
    max_GICOV = 0.0f0
    @inbounds for k in Int32(0):Int32(NCIRCLES - 1)
        sum = 0.0f0
        M2 = 0.0f0
        mean = 0.0f0
        for n in Int32(0):Int32(NPOINTS - 1)
            y = j + tY[k*Int32(NPOINTS)+n+1]
            x = i + tX[k*Int32(NPOINTS)+n+1]
            addr = x * grad_m + y + 1
            p = grad_x[addr] * cos_angle[n+1] + grad_y[addr] * sin_angle[n+1]
            sum += p
            delta = p - mean
            mean = mean + (delta / Float32(n + Int32(1)))
            M2 = M2 + (delta * (p - mean))
        end
        mean = sum / Float32(NPOINTS)
        var = M2 / Float32(NPOINTS - 1)
        if ((mean * mean) / var) > max_GICOV
            max_GICOV = (mean * mean) / var
        end
    end
    @inbounds gicov[(i*grad_m)+j+1] = max_GICOV
    return nothing
end

@inline function dilated_kernel(tid1, c_strel, img, dilated, strel_m::Int32, strel_n::Int32,
                                max_gicov_m::Int32, max_gicov_n::Int32)
    el_center_i = strel_m ÷ Int32(2)
    el_center_j = strel_n ÷ Int32(2)
    thread_id = (tid1 - 1) % Int32
    i = thread_id % max_gicov_m
    j = thread_id ÷ max_gicov_m
    mx = 0.0f0
    @inbounds for el_i in Int32(0):strel_m-Int32(1)
        y = i - el_center_i + el_i
        if y >= 0 && y < max_gicov_m
            for el_j in Int32(0):strel_n-Int32(1)
                x = j - el_center_j + el_j
                if x >= 0 && x < max_gicov_n && c_strel[(el_i*strel_n)+el_j+1] != 0
                    temp = img[(x*max_gicov_m)+y+1]
                    if temp > mx
                        mx = temp
                    end
                end
            end
        end
    end
    @inbounds dilated[(i*max_gicov_n)+j+1] = mx
    return nothing
end

const LOCAL_WORK_SIZE = Int32(256)
const NEXT_LOWEST_POWER_OF_TWO = Int32(256)
const IMGVF_MAX = 41 * 81
const SH_BUF = IMGVF_MAX            # IMGVF_buffer at SH_BUF + tid
const SH_FLAG = IMGVF_MAX + 256     # cell_converged
const SH_LEN = IMGVF_MAX + 256 + 1
const ONE_OVER_PI = 1.0f0 / 3.14159f0
const MU = 0.5f0
const LAMBDA = 8.0f0 * MU + 1.0f0

@inline heaviside(x::Float32) = fma(atan(x), ONE_OVER_PI, 0.5f0)

# One block per cell, the matrix in shared memory as in CUDA. The original lets
# a virtual block's reads race with the write-back of the previous one (and
# the last one's direct writes): CUDA's own result varies between runs in a
# few cells. Made deterministic with the ordering CUDA shows (bit-identical
# results otherwise): reads happen before those writes, except that a warp
# with no element in this virtual block (all 32 lanes i >= m) skips the
# computation and writes back first. Two extra barriers order the phases.
function imgvf_kernel(gi, IMGVF_array, I_array, I_offsets, m_array, n_array,
                      vx::Float32, vy::Float32, e::Float32, cutoff::Float32, max_iterations::Int32)
    sh = shared_inline(SharedZeros{Float32,SH_LEN}())
    g = (gi - 1) % Int32
    cell_num = g ÷ LOCAL_WORK_SIZE
    thread_id = g % LOCAL_WORK_SIZE
    @inbounds begin
        I_offset = I_offsets[cell_num+1]
        m = m_array[cell_num+1]
        n = n_array[cell_num+1]
        IMGVF_Size = m * n
        tb_count = (m * n + LOCAL_WORK_SIZE - Int32(1)) ÷ LOCAL_WORK_SIZE
        i = Int32(0)
        j = Int32(0)
        for thread_block in Int32(0):tb_count-Int32(1)
            offset = thread_block * LOCAL_WORK_SIZE
            i = (thread_id + offset) ÷ n
            j = (thread_id + offset) % n
            if i < m
                sh[(i*n)+j+1] = IMGVF_array[I_offset+(i*n)+j+1]
            end
        end
        JACC.sync_workgroup()
        if thread_id == 0
            sh[SH_FLAG+1] = 0.0f0
        end
        JACC.sync_workgroup()

        one_nth = 1.0f0 / Float32(n)
        tid_mod = thread_id % n
        tbsize_mod = LOCAL_WORK_SIZE % n
        one_over_e = 1.0f0 / e

        iterations = Int32(0)
        while sh[SH_FLAG+1] == 0.0f0 && iterations < max_iterations
            total_diff = 0.0f0
            old_i = Int32(0)
            old_j = Int32(0)
            j = tid_mod - tbsize_mod
            for thread_block in Int32(0):tb_count-Int32(1)
                old_i = i
                old_j = j
                offset = thread_block * LOCAL_WORK_SIZE
                i = unsafe_trunc(Int32, Float32(thread_id + offset) * one_nth)
                j += tbsize_mod
                if j >= n
                    j -= n
                end
                # i grows with thread_id: the warp is idle iff its lane 0 is
                warp_idle = unsafe_trunc(Int32, Float32((thread_id & ~Int32(31)) + offset) * one_nth) >= m
                if warp_idle && thread_block > 0 && old_i < m
                    sh[(old_i*n)+old_j+1] = sh[SH_BUF+thread_id+1]
                end
                JACC.sync_workgroup()   # added: idle warps' write-back first
                new_val = 0.0f0
                old_val = 0.0f0
                if i < m
                    rowU = i == 0 ? Int32(0) : i - Int32(1)
                    rowD = i == m - Int32(1) ? m - Int32(1) : i + Int32(1)
                    colL = j == 0 ? Int32(0) : j - Int32(1)
                    colR = j == n - Int32(1) ? n - Int32(1) : j + Int32(1)
                    old_val = sh[(i*n)+j+1]
                    U = sh[(rowU*n)+j+1] - old_val
                    D = sh[(rowD*n)+j+1] - old_val
                    L = sh[(i*n)+colL+1] - old_val
                    R = sh[(i*n)+colR+1] - old_val
                    UR = sh[(rowU*n)+colR+1] - old_val
                    DR = sh[(rowD*n)+colR+1] - old_val
                    UL = sh[(rowU*n)+colL+1] - old_val
                    DL = sh[(rowD*n)+colL+1] - old_val
                    UHe = heaviside((U * -vy) * one_over_e)
                    DHe = heaviside((D * vy) * one_over_e)
                    LHe = heaviside((L * -vx) * one_over_e)
                    RHe = heaviside((R * vx) * one_over_e)
                    URHe = heaviside((UR * (vx - vy)) * one_over_e)
                    DRHe = heaviside((DR * (vx + vy)) * one_over_e)
                    ULHe = heaviside((UL * (-vx - vy)) * one_over_e)
                    DLHe = heaviside((DL * (-vx + vy)) * one_over_e)
                    # nvcc's contraction order (from its PTX), pinned with fma
                    s = fma(U, UHe, D * DHe)
                    s = fma(L, LHe, s)
                    s = fma(R, RHe, s)
                    s = fma(UR, URHe, s)
                    s = fma(DR, DRHe, s)
                    s = fma(UL, ULHe, s)
                    s = fma(DL, DLHe, s)
                    new_val = fma(s, MU / LAMBDA, old_val)
                    vI = I_array[I_offset+(i*n)+j+1]
                    # 1.0 / LAMBDA is a double, (new_val - vI) a float difference
                    new_val = Float32(fma(-(1.0 / Float64(LAMBDA)) * Float64(vI), Float64(new_val - vI), Float64(new_val)))
                end
                JACC.sync_workgroup()   # added: then all reads before the other writes
                if thread_block > 0 && !warp_idle
                    if old_i < m
                        sh[(old_i*n)+old_j+1] = sh[SH_BUF+thread_id+1]
                    end
                end
                if thread_block < tb_count - Int32(1)
                    sh[SH_BUF+thread_id+1] = new_val
                else
                    if i < m
                        sh[(i*n)+j+1] = new_val
                    end
                end
                total_diff += abs(new_val - old_val)
                JACC.sync_workgroup()
            end

            sh[SH_BUF+thread_id+1] = total_diff
            JACC.sync_workgroup()
            if thread_id >= NEXT_LOWEST_POWER_OF_TWO
                sh[SH_BUF+thread_id-NEXT_LOWEST_POWER_OF_TWO+1] += sh[SH_BUF+thread_id+1]
            end
            JACC.sync_workgroup()
            th = NEXT_LOWEST_POWER_OF_TWO ÷ Int32(2)
            while th > 0
                if thread_id < th
                    sh[SH_BUF+thread_id+1] += sh[SH_BUF+thread_id+th+1]
                end
                JACC.sync_workgroup()
                th ÷= Int32(2)
            end
            if thread_id == 0
                mean = sh[SH_BUF+1] / Float32(m * n)
                if mean < cutoff
                    sh[SH_FLAG+1] = 1.0f0
                end
            end
            JACC.sync_workgroup()
            iterations += Int32(1)
        end

        for thread_block in Int32(0):tb_count-Int32(1)
            offset = thread_block * LOCAL_WORK_SIZE + thread_id
            if offset < IMGVF_Size
                IMGVF_array[I_offset+offset+1] = sh[offset+1]
            end
        end
    end
    return nothing
end

const imgvf_warm = Ref(false)

function IMGVF_GPU(IE::Vector{Mat}, IMGVF::Vector{Mat}, vx, vy, e, max_iterations, cutoff, num_cells)
    host_I_offsets = zeros(Int32, num_cells)
    host_m = zeros(Int32, num_cells)
    host_n = zeros(Int32, num_cells)
    total_size = sum(I.m * I.n for I in IE)
    host_I_all = Vector{Float32}(undef, total_size)
    offset = 0
    for c in 1:num_cells
        I = IE[c]
        m, n = I.m, I.n
        @assert m * n <= IMGVF_MAX
        host_m[c] = m
        host_n[c] = n
        host_I_offsets[c] = offset
        for i in 0:m-1, j in 0:n-1
            host_I_all[offset+(i*n)+j+1] = Float32(mget(I, i, j))
        end
        offset += m * n
    end
    d_I_offsets = JACC.array(host_I_offsets)
    d_m = JACC.array(host_m)
    d_n = JACC.array(host_n)
    d_I_all = JACC.array(host_I_all)
    d_IMGVF_all = JACC.array(host_I_all)
    args = (d_IMGVF_all, d_I_all, d_I_offsets, d_m, d_n, Float32(vx), Float32(vy), Float32(e),
            Float32(cutoff), Int32(max_iterations))
    launch(a) = JACC.parallel_for(range = num_cells * Int(LOCAL_WORK_SIZE), f = imgvf_kernel, args = a,
                                  threads = Int(LOCAL_WORK_SIZE), shmem_size = SH_LEN * sizeof(Float32),
                                  sync = false)
    if !imgvf_warm[]   # JIT warm-up on a scratch copy (the kernel updates in place)
        scratch = JACC.array(host_I_all)
        launch((scratch, Base.tail(args)...))
        elapsed_ns(() -> nothing)
        imgvf_warm[] = true
    end
    time = elapsed_ns(() -> launch(args))
    @printf("Kernel execution time (IMGVF): %f (s)\n", Float32(Int(time)) * 1.0f-9)
    copyto!(host_I_all, d_IMGVF_all)
    offset = 0
    for c in 1:num_cells
        out = IMGVF[c]
        m, n = out.m, out.n
        for i in 0:m-1, j in 0:n-1
            mset!(out, i, j, Float64(host_I_all[offset+(i*n)+j+1]))
        end
        offset += m * n
    end
end

function MGVF(IE::Vector{Mat}, vx, vy, Nc)
    converge = 0.00001
    epsilon = 0.0000000001
    eps = 2.0^-52.0
    iterations = 500
    IMGVF = Vector{Mat}(undef, Nc)
    for c in 1:Nc
        I = IE[c]
        Imax = mget(I, 0, 0)
        Imin = mget(I, 0, 0)
        for i in 0:I.m-1, j in 0:I.n-1
            temp = mget(I, i, j)
            if temp > Imax
                Imax = temp
            elseif temp < Imin
                Imin = temp
            end
        end
        scale = 1.0 / (Imax - Imin + eps)
        for i in 0:I.m-1, j in 0:I.n-1
            mset!(I, i, j, (mget(I, i, j) - Imin) * scale)
        end
        IMGVF[c] = Mat(I.m, I.n)
    end
    IMGVF_GPU(IE, IMGVF, vx, vy, epsilon, iterations, converge, Nc)
    return IMGVF
end

sum_m(A::Vector{Float64}) = (s = 0.0; for x in A; s += x; end; s)

function ellipseevolve(f::Mat, xc0, yc0, r0::AbstractVector{Float64}, t, Np, Er, Ey)
    deltax = 0.2; deltay = 0.2; deltar = 0.2
    converge = 0.1
    lambdaedge = 1.0; lambdasize = 0.2; lambdapath = 0.05
    iterations = 1000
    xc = xc0
    yc = yc0
    r = copy(r0)
    fx = gradient_x(f)
    fy = gradient_y(f)
    fh, fw = f.m, f.n
    for i in 0:fh-1, j in 0:fw-1
        temp_x = mget(fx, i, j)
        temp_y = mget(fy, i, j)
        fmag = sqrt((temp_x * temp_x) + (temp_y * temp_y))
        if fmag > 1E-15
            mset!(fx, i, j, temp_x / fmag)
            mset!(fy, i, j, temp_y / fmag)
        else
            mset!(fx, i, j, 0.0)
            mset!(fy, i, j, 0.0)
        end
    end
    r_old = zeros(Np)
    x = zeros(Np)
    y = zeros(Np)
    cost = [ccos(t[i]) for i in 1:Np]
    sint = [csin(t[i]) for i in 1:Np]
    iter = 0
    snakediff = 1.0
    while iter < iterations && snakediff > converge
        xc_old, yc_old = xc, yc
        r_old .= r
        for i in 1:Np
            x[i] = xc + r[i] * cost[i]
            y[i] = yc + r[i] * sint[i]
        end
        min_x = max_x = x[1]
        min_y = max_y = y[1]
        for i in 2:Np
            if x[i] < min_x
                min_x = x[i]
            elseif x[i] > max_x
                max_x = x[i]
            end
            if y[i] < min_y
                min_y = y[i]
            elseif y[i] > max_y
                max_y = y[i]
            end
        end
        if min_x < 0.0 || max_x > Float64(fw) - 1.0 || min_y < 0 || max_y > Float64(fh) - 1.0
            break
        end
        L = 0.0
        for i in 1:Np-1
            dx = x[i+1] - x[i]
            dy = y[i+1] - y[i]
            L += sqrt((dx * dx) + (dy * dy))
        end
        dx = x[1] - x[Np]
        dy = y[1] - y[Np]
        L += sqrt((dx * dx) + (dy * dy))
        vf = linear_interp2(f, x, y)
        vfx = linear_interp2(fx, x, y)
        vfy = linear_interp2(fy, x, y)
        vfmean = sum_m(vf) / L
        vfxmean = sum_m(vfx) / L
        vfymean = sum_m(vfy) / L
        vfr = [(vf[i] + vfx[i] * (x[i] - xc) + vfy[i] * (y[i] - yc) - vfmean) / L for i in 1:Np]
        xc = xc + (deltax * lambdaedge * vfxmean)
        yc = (yc + (deltay * lambdaedge * vfymean) + (deltay * lambdapath * Ey)) / (1.0 + deltay * lambdapath)
        r_diff = 0.0
        for i in 1:Np
            r[i] = (r[i] + (deltar * lambdaedge * vfr[i]) + (deltar * lambdasize * Er)) / (1.0 + deltar * lambdasize)
            r_diff += abs(r[i] - r_old[i])
        end
        snakediff = abs(xc - xc_old) + abs(yc - yc_old) + r_diff
        iter += 1
    end
    r0 .= r
    return xc, yc
end

function ellipsetrack(video::AVI, xc0, yc0, Nc, R::Int, Np, Nf)
    increment = (2.0 * PI_D) / Float64(Np)
    t = [increment * Float64(i) for i in 0:Np-1]
    xc = zeros(Nc, Nf + 1)
    yc = zeros(Nc, Nf + 1)
    r = zeros(Nc, Np, Nf + 1)
    for i in 1:Nc
        xc[i, 1] = xc0[i]
        yc[i, 1] = yc0[i]
        r[i, :, 1] .= Float64(R)
    end
    # x/y snaxel arrays of the original are never read: not kept
    xci = zeros(Nc); yci = zeros(Nc); ycavg = zeros(Nc)
    ri = zeros(Nc, Np)
    u1 = zeros(Int, Nc); u2 = zeros(Int, Nc); v1 = zeros(Int, Nc); v2 = zeros(Int, Nc)
    IE = Vector{Mat}(undef, Nc)
    MGVF_time = 0
    snake_time = 0
    for frame_num in 1:Nf
        @printf("\rProcessing frame %d / %d\n", frame_num, Nf)
        flush(stdout)
        I = get_frame(video, frame_num, 0, 1)
        Ih, Iw = I.m, I.n
        for i in 1:Nc
            xc[i, frame_num+1] = xc[i, frame_num]
            yc[i, frame_num+1] = yc[i, frame_num]
            for j in 1:Np
                r[i, j, frame_num+1] = r[i, j, frame_num]
            end
        end
        for c in 1:Nc
            xci[c] = xc[c, frame_num+1]
            yci[c] = yc[c, frame_num+1]
            for j in 1:Np
                ri[c, j] = r[c, j, frame_num+1]
            end
            ycavg[c] = 0.0
            for i in (frame_num > 10 ? frame_num - 10 : 0):frame_num-1
                ycavg[c] += yc[c, i+1]
            end
            ycavg[c] = ycavg[c] / Float64(frame_num > 10 ? 10 : frame_num)
            u1[c] = ctrunc(cfmax(xci[c] - 4.0 * R + 0.5, 0.0))
            u2[c] = ctrunc(cfmin(xci[c] + 4.0 * R + 0.5, Float64(Iw - 1)))
            v1[c] = ctrunc(cfmax(yci[c] - 2.0 * R + 1.5, 0.0))
            v2[c] = ctrunc(cfmin(yci[c] + 2.0 * R + 1.5, Float64(Ih - 1)))
            Isub = Mat(v2[c] - v1[c] + 1, u2[c] - u1[c] + 1)
            for i in v1[c]:v2[c], j in u1[c]:u2[c]
                mset!(Isub, i - v1[c], j - u1[c], mget(I, i, j))
            end
            Ix = gradient_x(Isub)
            Iy = gradient_y(Isub)
            E = Mat(Isub.m, Isub.n)
            for k in eachindex(E.d)
                E.d[k] = sqrt((Ix.d[k] * Ix.d[k]) + (Iy.d[k] * Iy.d[k]))
            end
            IE[c] = E
        end
        start = time_ns()
        IMGVF = MGVF(IE, 1.0, 1.0, Nc)
        MGVF_time += Int(time_ns() - start)
        for c in 1:Nc
            xci[c] = xci[c] - Float64(u1[c])
            yci[c] = yci[c] - Float64(v1[c] - 1)
            ycavg[c] = ycavg[c] - Float64(v1[c] - 1)
            start = time_ns()
            xci[c], yci[c] = ellipseevolve(IMGVF[c], xci[c], yci[c], view(ri, c, :), t, Np, Float64(R), ycavg[c])
            snake_time += Int(time_ns() - start)
            xci[c] = xci[c] + u1[c]
            yci[c] = yci[c] + (v1[c] - 1)
            xc[c, frame_num+1] = xci[c]
            yc[c, frame_num+1] = yci[c]
            for j in 1:Np
                r[c, j, frame_num+1] = ri[c, j]
            end
        end
        # #ifdef OUTPUT in the original
        if frame_num == Nf && get(ENV, "OUTPUT", "") == "yes"
            open("result.txt", "w") do io
                for c in 1:Nc
                    @printf(io, "\n%d,%f,%f", c - 1, xci[c], yci[c])
                end
            end
        end
    end
    @printf("\n\nTracking runtime (average per frame):\n")
    @printf("------------------------------------\n")
    @printf("MGVF computation: %.5f seconds\n", MGVF_time * 1e-9 / Nf)
    @printf(" Snake evolution: %.5f seconds\n", snake_time * 1e-9 / Nf)
end

function main(args)
    if length(args) != 2
        print(stderr, "Usage: main.jl <input file> <number of frames to process>")
        exit(1)
    end
    program_start_time = time_ns()
    num_frames = something(tryparse(Int, args[2]), 0)
    cell_file = try
        avi_open(args[1])
    catch err
        println(stderr, "Error with AVI_open_input_file: ", sprint(showerror, err))
        exit(1)
    end

    theta = Vector{Float32}(undef, NPOINTS)
    host_sin_angle = Vector{Float32}(undef, NPOINTS)
    host_cos_angle = Vector{Float32}(undef, NPOINTS)
    for n in 0:NPOINTS-1
        theta[n+1] = Float32((Float64(n) * 2.0 * PI_D) / Float64(NPOINTS))
        host_sin_angle[n+1] = csinf(theta[n+1])
        host_cos_angle[n+1] = ccosf(theta[n+1])
    end
    host_tX = Vector{Int32}(undef, NCIRCLES * NPOINTS)
    host_tY = Vector{Int32}(undef, NCIRCLES * NPOINTS)
    for k in 0:NCIRCLES-1
        rad = Float64(MIN_RAD + (2 * k))
        for n in 0:NPOINTS-1
            host_tX[(k*NPOINTS)+n+1] = ctrunc(Float64(ccosf(theta[n+1])) * rad)
            host_tY[(k*NPOINTS)+n+1] = ctrunc(Float64(csinf(theta[n+1])) * rad)
        end
    end
    host_strel = structuring_element(12)

    Iter = 20; ns = 4
    threshold = 1.8; radius = 10.0; delta = 3.0; dt = 0.01; b = 5.0

    image_chopped = get_frame(cell_file, 0, 1, 0)
    @printf("Detecting cells in frame 0\n")
    grad_x = gradient_x(image_chopped)
    grad_y = gradient_y(image_chopped)
    grad_m = grad_x.m
    grad_n = grad_y.n
    host_grad_x = Vector{Float32}(undef, grad_m * grad_n)
    host_grad_y = Vector{Float32}(undef, grad_m * grad_n)
    for m in 0:grad_m-1, n in 0:grad_n-1
        host_grad_x[(n*grad_m)+m+1] = Float32(mget(grad_x, m, n))
        host_grad_y[(n*grad_m)+m+1] = Float32(mget(grad_y, m, n))
    end
    host_gicov = Vector{Float32}(undef, grad_m * grad_n)

    GICOV_start_time = time_ns()
    local_work_size = grad_m - (2 * MaxR)
    num_work_groups = grad_n - (2 * MaxR)
    d_sin_angle = JACC.array(host_sin_angle)
    d_cos_angle = JACC.array(host_cos_angle)
    d_tX = JACC.array(host_tX)
    d_tY = JACC.array(host_tY)
    d_grad_x = JACC.array(host_grad_x)
    d_grad_y = JACC.array(host_grad_y)
    d_gicov = JACC.zeros(Float32, grad_m * grad_n)   # cudaMalloc'd, border never written
    gicov_launch() = JACC.parallel_for(range = num_work_groups * local_work_size, f = gicov_kernel,
                                       args = (d_grad_x, d_grad_y, d_sin_angle, d_cos_angle, d_tX, d_tY,
                                               d_gicov, Int32(local_work_size), Int32(grad_m)),
                                       sync = false, shmem_size = 0)
    gicov_launch()  # JIT warm-up (idempotent)
    time = elapsed_ns(gicov_launch)
    @printf("Kernel execution time (GICOV): %f (s)\n", Float32(Int(time)) * 1.0f-9)
    copyto!(host_gicov, d_gicov)
    GICOV_end_time = time_ns()

    gicov = Mat(grad_m, grad_n)
    for m in 0:grad_m-1, n in 0:grad_n-1
        mset!(gicov, m, n, Float64(host_gicov[(n*grad_m)+m+1]))
    end

    dilate_start_time = time_ns()
    max_gicov_m = gicov.m
    max_gicov_n = gicov.n
    strel_m = strel_n = 12 * 2 + 1
    d_strel = JACC.array(host_strel)
    host_dilated = Vector{Float32}(undef, max_gicov_m * max_gicov_n)
    d_img_dilated = JACC.array(Float32, max_gicov_m * max_gicov_n)
    dilate_launch() = JACC.parallel_for(range = max_gicov_m * max_gicov_n, f = dilated_kernel,
                                        args = (d_strel, d_gicov, d_img_dilated, Int32(strel_m), Int32(strel_n),
                                                Int32(max_gicov_m), Int32(max_gicov_n)),
                                        sync = false, shmem_size = 0)
    dilate_launch()  # JIT warm-up (idempotent)
    time = elapsed_ns(dilate_launch)
    @printf("Kernel execution time (dilated): %f (s)\n", Float32(Int(time)) * 1.0f-9)
    copyto!(host_dilated, d_img_dilated)
    dilate_end_time = time_ns()

    img_dilated = Mat(max_gicov_m, max_gicov_n)
    for m in 0:max_gicov_m-1, n in 0:max_gicov_n-1
        mset!(img_dilated, m, n, Float64(host_dilated[(m*max_gicov_n)+n+1]))
    end

    crow = Int[]
    ccol = Int[]
    for i in 0:gicov.m-1, j in 0:gicov.n-1
        if !double_eq(mget(gicov, i, j), 0.0) && double_eq(mget(img_dilated, i, j), mget(gicov, i, j))
            push!(crow, i)
            push!(ccol, j)
        end
    end
    GICOV_spots = [sqrt(mget(gicov, crow[i], ccol[i])) for i in eachindex(crow)]
    x_result = Float64[]; y_result = Float64[]; G = Float64[]
    for i in eachindex(crow)
        if crow[i] > 29 && crow[i] < BOTTOM - TOP + 39
            push!(x_result, ccol[i])
            push!(y_result, crow[i] - 40)
            push!(G, GICOV_spots[i])
        end
    end
    t = [Float64(i) * 2.0 * PI_D / 36.0 for i in 0:35]
    x_result_len = length(x_result)
    cellx = Mat(x_result_len, 36)
    celly = Mat(x_result_len, 36)
    for i in 0:x_result_len-1, j in 0:35
        mset!(cellx, i, j, x_result[i+1] + radius * ccos(t[j+1]))
        mset!(celly, i, j, y_result[i+1] + radius * csin(t[j+1]))
    end

    A = TMatrix(9, 4)
    QAX_CENTERS = Float64[]
    QAY_CENTERS = Float64[]
    for n in 0:x_result_len-1
        if G[n+1] < -1 * threshold || G[n+1] > threshold
            x = Mat(1, 36)
            y = Mat(1, 36)
            uniformseg(cellx.d[n*36+1:n*36+36], celly.d[n*36+1:n*36+36], x, y)
            if m_min(x) > b && m_min(y) > b && m_max(x) < cell_file.width - b && m_max(y) < cell_file.height - b
                Cx = mmtr_mlt(A, x)
                Cy = mmtr_mlt(A, y)
                Cy_temp = Mat(Cy.m, Cy.n)
                for i in 0:8
                    mset!(Cy, i, 0, mget(Cy, i, 0) + 40.0)
                end
                typeofcell = G[n+1] > 0.0 ? 0 : 1
                for _ in 1:Iter
                    splineenergyform01(Cx, Cy, grad_x, grad_y, ns, delta, 2.0 * dt, typeofcell)
                end
                X = getsampling(Cx, ns)
                for i in 0:Cy.m-1
                    mset!(Cy_temp, i, 0, mget(Cy, i, 0) - 40.0)
                end
                Y = getsampling(Cy_temp, ns)
                # The original also computes V[n] (mean/std of the normal
                # gradient along the snake) here; nothing reads it.
                push!(QAX_CENTERS, vmean(X))
                push!(QAY_CENTERS, vmean(Y) + TOP)
            end
        end
    end
    k_count = length(QAX_CENTERS)

    @printf("Cells detected: %d\n\n", k_count)
    @printf("Detection runtime\n")
    @printf("-----------------\n")
    @printf("GICOV computation: %.5f seconds\n", Int(GICOV_end_time - GICOV_start_time) * 1e-9)
    @printf("   GICOV dilation: %.5f seconds\n", Int(dilate_end_time - dilate_start_time) * 1e-9)
    @printf("            Total: %.5f seconds\n", Int(time_ns() - program_start_time) * 1e-9)

    if num_frames > 1
        @printf("\nTracking cells across %d frames\n", num_frames)
    else
        @printf("\nTracking cells across 1 frame\n")
    end
    tracking_start_time = time_ns()
    num_snaxels = 20
    ellipsetrack(cell_file, QAX_CENTERS, QAY_CENTERS, k_count, Int(radius), num_snaxels, num_frames)
    track_time = Int(time_ns() - tracking_start_time)
    @printf("           Total: %.5f seconds\n", track_time * 1e-9 / num_frames)
    @printf("\nTotal application run time: %.5f seconds\n", Int(time_ns() - program_start_time) * 1e-9)
end

main(ARGS)
