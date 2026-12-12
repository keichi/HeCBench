# gsplat3d: 3D Gaussian splatting rasterization, forward alpha pass and two
# backward (gradient) kernels, checked against a host reference.
# Ported from gsplat3d-cuda. Usage: julia --project=../jacc-common main.jl <gaussians> <height> <width> <repeat>
#
# The CUDA kernels stage each tile's Gaussians in shared memory and sum the
# nine per-Gaussian gradient channels across a warp (baseline: cub::WarpReduce
# + global atomicAdd; optimized: __shfl_xor transpose reduction, shared-memory
# atomicAdd_block accumulators, rcp.approx). Here one work item owns 1-16
# pixels of a tile row (by image size), sums their contributions in registers
# and adds them with global atomics; the optimized variant keeps only the
# approximate reciprocal and the skipped zero atomics.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kTileSize = 16
const kCdim = 3
const kAlphaThreshold = 1.0f0 / 255.0f0

const LIBM = "libm.so.6"
logf(x::Float32) = ccall((:logf, LIBM), Float32, (Float32,), x)
cosf(x::Float32) = ccall((:cosf, LIBM), Float32, (Float32,), x)

# ---------------- raster_math.h: unfused float arithmetic ----------------
# `| z` with a run-time zero keeps every product from fusing into an FMA (the
# original uses __fmul_rn / __fadd_rn); host and device give identical bits.
@inline gmul(a::Float32, b::Float32, z::UInt32) = reinterpret(Float32, reinterpret(UInt32, a * b) | z)
@inline gadd(a::Float32, b::Float32) = a + b
@inline gsub(a::Float32, b::Float32) = gadd(a, -b)

@inline function grint(y::Float32)
    two23 = 8388608.0f0
    y >= 0.0f0 && return gsub(gadd(y, two23), two23)
    return gadd(gsub(y, two23), two23)
end

@inline function gexp(x::Float32, z::UInt32)
    !(x > -103.0f0) && return 0.0f0
    x > 88.0f0 && return 1.0f30
    inv_ln2 = Float32(0x1.715476p+0)
    ln2_hi = Float32(0x1.62e000p-1)
    ln2_lo = Float32(0x1.0bfbe8p-15)
    n = grint(gmul(x, inv_ln2, z))
    r = gsub(x, gmul(n, ln2_hi, z))
    r = gsub(r, gmul(n, ln2_lo, z))
    y = Float32(0x1.71de3ap-19)
    y = gadd(Float32(0x1.a01a02p-16), gmul(r, y, z))
    y = gadd(Float32(0x1.a01a02p-13), gmul(r, y, z))
    y = gadd(Float32(0x1.6c16c2p-10), gmul(r, y, z))
    y = gadd(Float32(0x1.111112p-7), gmul(r, y, z))
    y = gadd(Float32(0x1.555556p-5), gmul(r, y, z))
    y = gadd(Float32(0x1.555556p-3), gmul(r, y, z))
    y = gadd(0.5f0, gmul(r, y, z))
    y = gadd(1.0f0, gmul(r, y, z))
    y = gadd(1.0f0, gmul(r, y, z))
    k = unsafe_trunc(Int32, n)
    bits = reinterpret(UInt32, y)
    exponent = ((bits >> 23) & 0xff) % Int32 + k
    exponent >= 255 && return 1.0f30
    exponent <= 0 && return 0.0f0
    return reinterpret(Float32, (bits & 0x807fffff) | (exponent % UInt32) << 23)
end

# (sigma, vis, opac_vis, alpha)
@inline function gsplat_eval(cxx, cxy, cyy, dx, dy, opac, z)
    dx2 = gmul(dx, dx, z)
    dy2 = gmul(dy, dy, z)
    quad = gmul(0.5f0, gadd(gmul(cxx, dx2, z), gmul(cyy, dy2, z)), z)
    sigma = gadd(quad, gmul(cxy, gmul(dx, dy, z), z))
    vis = gexp(-sigma, z)
    opac_vis = gmul(opac, vis, z)
    alpha = opac_vis > 0.999f0 ? 0.999f0 : opac_vis
    return sigma, vis, opac_vis, alpha
end

@inline gsplat_next_T(T, alpha, z) = gmul(T, gsub(1.0f0, alpha), z)

# ---------------- scene (xorshift32, std::sort by tile then depth) ----------------
mutable struct Rng
    state::UInt32
end
function next!(r::Rng)
    s = r.state
    s ⊻= s << 13
    s ⊻= s >> 17
    s ⊻= s << 5
    r.state = s
    return s
end
uniform!(r::Rng) = Float32(next!(r) >> 8) * (1.0f0 / 16777216.0f0)
function normal!(r::Rng)
    u1 = max(uniform!(r), 1.0f-7)
    u2 = uniform!(r)
    return sqrt(-2.0f0 * logf(u1)) * cosf(6.28318530718f0 * u2)
end

function make_scene(n, height, width, seed)
    tile_w = (width + kTileSize - 1) ÷ kTileSize
    tile_h = (height + kTileSize - 1) ÷ kTileSize
    tiles = tile_w * tile_h
    means2d = zeros(Float32, 2n)
    conics = zeros(Float32, 3n)
    colors = zeros(Float32, 3n)
    opacities = zeros(Float32, n)
    rng = Rng(UInt32(seed))
    saw_clamp = false
    saw_cross = false
    it = Int32[]; idep = Float32[]; iid = Int32[]
    sizehint!(it, 4n); sizehint!(idep, 4n); sizehint!(iid, 4n)
    for g in 0:n-1
        depth = uniform!(rng)
        if uniform!(rng) < 0.75f0
            x = 0.5f0 * width + 0.08f0 * width * normal!(rng)
            y = 0.5f0 * height + 0.08f0 * height * normal!(rng)
        else
            x = uniform!(rng) * width
            y = uniform!(rng) * height
        end
        sx = 1.5f0 + 4.5f0 * uniform!(rng)
        sy = 1.5f0 + 4.5f0 * uniform!(rng)
        cxx = 1.0f0 / (sx * sx)
        cyy = 1.0f0 / (sy * sy)
        cxy = 0.5f0 * sqrt(cxx * cyy) * (2.0f0 * uniform!(rng) - 1.0f0)
        clamped = depth < 0.05f0
        if clamped
            x = min(max(floor(x) + 0.5f0, 0.5f0), width - 0.5f0)
            y = min(max(floor(y) + 0.5f0, 0.5f0), height - 0.5f0)
        end
        means2d[2g+1] = x; means2d[2g+2] = y
        conics[3g+1] = cxx; conics[3g+2] = cxy; conics[3g+3] = cyy
        colors[3g+1] = uniform!(rng)
        colors[3g+2] = uniform!(rng)
        colors[3g+3] = uniform!(rng)
        opacities[g+1] = clamped ? 1.0f0 : (0.05f0 + 0.20f0 * uniform!(rng))
        saw_clamp |= clamped
        saw_cross |= cxy != 0.0f0

        det = cxx * cyy - cxy * cxy
        radx = 3.0f0 * sqrt(cyy / det)
        rady = 3.0f0 * sqrt(cxx / det)
        tx0 = max(unsafe_trunc(Int32, floor((x - radx) / kTileSize)), Int32(0))
        tx1 = min(unsafe_trunc(Int32, floor((x + radx) / kTileSize)), Int32(tile_w - 1))
        ty0 = max(unsafe_trunc(Int32, floor((y - rady) / kTileSize)), Int32(0))
        ty1 = min(unsafe_trunc(Int32, floor((y + rady) / kTileSize)), Int32(tile_h - 1))
        for ty in ty0:ty1, tx in tx0:tx1
            push!(it, ty * tile_w + tx); push!(idep, depth); push!(iid, g)
        end
    end
    # std::sort is not stable and (tile, depth) keys tie: replay libstdc++'s introsort
    isects = collect(zip(it, idep, iid))
    cpp_sort!(isects, (a, b) -> a[1] != b[1] ? a[1] < b[1] : a[2] < b[2])
    counts = zeros(Int32, tiles)
    for t in it
        counts[t+1] += 1
    end
    tile_offsets = zeros(Int32, tiles)
    busiest = 0
    for t in 1:tiles
        busiest = max(busiest, counts[t])
        t > 1 && (tile_offsets[t] = tile_offsets[t-1] + counts[t-1])
    end
    flatten_ids = Int32[t[3] for t in isects]
    pixels = width * height
    grad = Rng(UInt32(seed + 1000))
    v_render_colors = [uniform!(grad) * 2.0f0 - 1.0f0 for _ in 1:pixels*kCdim]
    v_render_alphas = [uniform!(grad) * 2.0f0 - 1.0f0 for _ in 1:pixels]
    if !saw_clamp || !saw_cross
        println("Error: the scene never hits the alpha clamp or the conic cross term")
        exit(1)
    end
    return (; n, width, height, tile_w, tile_h, busiest, means2d, conics, colors, opacities,
            tile_offsets, flatten_ids, v_render_colors, v_render_alphas)
end

# libstdc++ std::sort (introsort, median-of-3, final insertion sort), 1-based
function cpp_sort!(v, lt)
    n = length(v)
    n > 1 || return v
    ok = introsort_loop!(v, 1, n + 1, 2 * (64 - leading_zeros(n) - 1), lt)
    # shortcut: no heap-sort fallback when the depth limit runs out (not hit here); Base sort instead
    ok || return sort!(v, lt = lt)
    if n > 16
        insertion_sort!(v, 1, 17, lt)
        for i in 17:n
            unguarded_linear_insert!(v, i, lt)
        end
    else
        insertion_sort!(v, 1, n + 1, lt)
    end
    return v
end

function introsort_loop!(v, first, last, depth_limit, lt)
    while last - first > 16
        depth_limit == 0 && return false
        depth_limit -= 1
        mid = first + (last - first) ÷ 2
        a, b, c = first + 1, mid, last - 1
        if lt(v[a], v[b])
            m = lt(v[b], v[c]) ? b : lt(v[a], v[c]) ? c : a
        else
            m = lt(v[a], v[c]) ? a : lt(v[b], v[c]) ? c : b
        end
        v[first], v[m] = v[m], v[first]
        lo, hi = first + 1, last
        while true
            while lt(v[lo], v[first]); lo += 1; end
            hi -= 1
            while lt(v[first], v[hi]); hi -= 1; end
            lo < hi || break
            v[lo], v[hi] = v[hi], v[lo]
            lo += 1
        end
        introsort_loop!(v, lo, last, depth_limit, lt) || return false
        last = lo
    end
    return true
end

function unguarded_linear_insert!(v, last, lt)
    val = v[last]
    nxt = last - 1
    while lt(val, v[nxt])
        v[last] = v[nxt]
        last = nxt
        nxt -= 1
    end
    v[last] = val
end

function insertion_sort!(v, first, last, lt)
    for i in first+1:last-1
        if lt(v[i], v[first])
            val = v[i]
            copyto!(v, first + 1, v, first, i - first)
            v[first] = val
        else
            unguarded_linear_insert!(v, i, lt)
        end
    end
end

# ---------------- forward: one item per pixel, tiles of 256 consecutive items ----------------
@inline function fwd_kernel(i, W::Int32, H::Int32, tile_w::Int32, tile_h::Int32, n_isects::Int32,
                            means2d, conics, opacities, tile_offsets, flatten_ids,
                            render_alphas, last_ids, z::UInt32)
    tile_id, tr = divrem((i - 1) % Int32, Int32(256))
    ty, tx = divrem(tile_id, tile_w)
    row = ty * Int32(kTileSize) + tr ÷ Int32(kTileSize)
    col = tx * Int32(kTileSize) + tr % Int32(kTileSize)
    (row < H && col < W) || return nothing
    px = Float32(col) + 0.5f0
    py = Float32(row) + 0.5f0
    pix = row * W + col
    range_start = tile_offsets[tile_id + 1]
    range_end = tile_id == tile_w * tile_h - Int32(1) ? n_isects : tile_offsets[tile_id + 2]
    T = 1.0f0
    cur_idx = Int32(0)
    idx = range_start
    while idx < range_end
        g = flatten_ids[idx + 1]
        dx = means2d[2g + 1] - px
        dy = means2d[2g + 2] - py
        sigma, vis, opac_vis, alpha = gsplat_eval(conics[3g + 1], conics[3g + 2], conics[3g + 3], dx, dy, opacities[g + 1], z)
        if !(sigma < 0.0f0 || alpha < kAlphaThreshold)
            next_T = gsplat_next_T(T, alpha, z)
            next_T <= 1.0f-4 && break
            cur_idx = idx
            T = next_T
        end
        idx += Int32(1)
    end
    render_alphas[pix + 1] = gsub(1.0f0, T)
    last_ids[pix + 1] = cur_idx
    return nothing
end

# ---------------- backward ----------------
@inline add_grad(a, k, v, ::Val{OPT}) where {OPT} =
    (OPT && v == 0.0f0) || (JACC.@atomic :monotonic a[k] += v)

# One item owns GPIX pixels of a tile row and walks the tile's Gaussians far
# to near for all of them, summing their gradients in registers.
for GPIX in (1, 2, 4, 8, 16)
GPT = Int32(kTileSize * kTileSize ÷ GPIX)  # work items per tile
@eval @inline function bwd_kernel(i, n_isects::Int32, means2d, conics, colors, opacities,
                            W::Int32, H::Int32, tile_w::Int32, tile_h::Int32,
                            tile_offsets, flatten_ids, render_alphas, last_ids,
                            v_render_colors, v_render_alphas,
                            v_means2d, v_conics, v_colors, v_opacities, z::UInt32, opt::Val{OPT}, ::Val{$GPIX}) where {OPT}
    tile_id, grp = divrem((i - 1) % Int32, $GPT)
    ty, tx = divrem(tile_id, tile_w)
    row = ty * Int32(kTileSize) + grp ÷ Int32(kTileSize ÷ $GPIX)
    col0 = tx * Int32(kTileSize) + (grp % Int32(kTileSize ÷ $GPIX)) * Int32($GPIX)
    py = Float32(row) + 0.5f0
    range_start = tile_offsets[tile_id + 1]
    range_end = tile_id == tile_w * tile_h - Int32(1) ? n_isects : tile_offsets[tile_id + 2]

    Base.Cartesian.@nexprs $GPIX p -> begin
        j_p = col0 + Int32(p - 1)
        in_p = row < H && j_p < W
        pix_p = min(row * W + j_p, W * H - Int32(1))
        px_p = Float32(j_p) + 0.5f0
        Tf_p = 1.0f0 - render_alphas[pix_p + 1]
        T_p = Tf_p
        b1_p = 0.0f0; b2_p = 0.0f0; b3_p = 0.0f0
        vc1_p = v_render_colors[pix_p * 3 + 1]
        vc2_p = v_render_colors[pix_p * 3 + 2]
        vc3_p = v_render_colors[pix_p * 3 + 3]
        va_p = v_render_alphas[pix_p + 1]
        bin_p = in_p ? last_ids[pix_p + 1] : Int32(0)
    end
    bmax = Int32(0)
    Base.Cartesian.@nexprs $GPIX p -> (bmax = max(bmax, bin_p))
    first = min(range_end - Int32(1), bmax)
    idx = first
    while idx >= range_start
        g = flatten_ids[idx + 1]
        mx = means2d[2g + 1]; my = means2d[2g + 2]
        cx = conics[3g + 1]; cy = conics[3g + 2]; cz = conics[3g + 3]
        opac = opacities[g + 1]
        r1 = colors[3g + 1]; r2 = colors[3g + 2]; r3 = colors[3g + 3]
        a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0      # v_rgb
        c1 = 0.0f0; c2 = 0.0f0; c3 = 0.0f0      # v_conic
        x1 = 0.0f0; x2 = 0.0f0                  # v_xy
        o1 = 0.0f0                              # v_opacity
        anyv = false
        Base.Cartesian.@nexprs $GPIX p -> begin
            if in_p && idx <= bin_p
                dx = mx - px_p
                dy = my - py
                sigma, vis, opac_vis, alpha = gsplat_eval(cx, cy, cz, dx, dy, opac, z)
                if !(sigma < 0.0f0 || alpha < kAlphaThreshold)
                    anyv = true
                    ra = OPT ? Base.FastMath.inv_fast(1.0f0 - alpha) : 1.0f0 / (1.0f0 - alpha)
                    T_p *= ra
                    fac = alpha * T_p
                    a1 += fac * vc1_p; a2 += fac * vc2_p; a3 += fac * vc3_p
                    v_alpha = 0.0f0
                    v_alpha += (r1 * T_p - b1_p * ra) * vc1_p
                    v_alpha += (r2 * T_p - b2_p * ra) * vc2_p
                    v_alpha += (r3 * T_p - b3_p * ra) * vc3_p
                    v_alpha += Tf_p * ra * va_p
                    if opac_vis <= 0.999f0
                        v_sigma = -opac_vis * v_alpha
                        c1 += 0.5f0 * v_sigma * dx * dx
                        c2 += v_sigma * dx * dy
                        c3 += 0.5f0 * v_sigma * dy * dy
                        x1 += v_sigma * (cx * dx + cy * dy)
                        x2 += v_sigma * (cy * dx + cz * dy)
                        o1 += vis * v_alpha
                    end
                    b1_p += r1 * fac; b2_p += r2 * fac; b3_p += r3 * fac
                end
            end
        end
        if anyv
            add_grad(v_colors, 3g + 1, a1, opt); add_grad(v_colors, 3g + 2, a2, opt); add_grad(v_colors, 3g + 3, a3, opt)
            add_grad(v_conics, 3g + 1, c1, opt); add_grad(v_conics, 3g + 2, c2, opt); add_grad(v_conics, 3g + 3, c3, opt)
            add_grad(v_means2d, 2g + 1, x1, opt); add_grad(v_means2d, 2g + 2, x2, opt)
            add_grad(v_opacities, g + 1, o1, opt)
        end
        idx -= Int32(1)
    end
    return nothing
end
end

# ---------------- host reference ----------------
function reference_rasterize(sc)
    n, width, height, tile_w, tile_h = sc.n, sc.width, sc.height, sc.tile_w, sc.tile_h
    tiles = tile_w * tile_h
    n_isects = length(sc.flatten_ids)
    z = UInt32(0)
    acc_means = zeros(Float64, 2n); acc_conics = zeros(Float64, 3n)
    acc_colors = zeros(Float64, 3n); acc_opac = zeros(Float64, n)
    render_alphas = zeros(Float32, width * height)
    last_ids = zeros(Int32, width * height)
    # samples: id, T, alpha, vis, opac, dx, dy, cxx, cxy, cyy
    sid = Int32[]; sT = Float32[]; sal = Float32[]; svis = Float32[]; sop = Float32[]
    sdx = Float32[]; sdy = Float32[]; scx = Float32[]; scy = Float32[]; scz = Float32[]
    samples = (sid, sT, sal, svis, sop, sdx, sdy, scx, scy, scz)
    means2d, conics, colors, opacities = sc.means2d, sc.conics, sc.colors, sc.opacities
    for y in 0:height-1, x in 0:width-1
        tile = (y ÷ kTileSize) * tile_w + (x ÷ kTileSize)
        range_start = sc.tile_offsets[tile + 1]
        range_end = tile + 1 == tiles ? n_isects : sc.tile_offsets[tile + 2]
        pix = y * width + x
        px = Float32(x) + 0.5f0
        py = Float32(y) + 0.5f0
        foreach(empty!, samples)
        T = 1.0f0
        last = Int32(0)
        for idx in range_start:range_end-1
            g = sc.flatten_ids[idx + 1]
            dx = means2d[2g + 1] - px
            dy = means2d[2g + 2] - py
            opac = opacities[g + 1]
            sigma, vis, opac_vis, alpha = gsplat_eval(conics[3g + 1], conics[3g + 2], conics[3g + 3], dx, dy, opac, z)
            (sigma < 0.0f0 || alpha < kAlphaThreshold) && continue
            next_T = gsplat_next_T(T, alpha, z)
            next_T <= 1.0f-4 && break
            push!(sid, g); push!(sT, T); push!(sal, alpha); push!(svis, vis); push!(sop, opac)
            push!(sdx, dx); push!(sdy, dy); push!(scx, conics[3g + 1]); push!(scy, conics[3g + 2]); push!(scz, conics[3g + 3])
            last = idx
            T = next_T
        end
        render_alphas[pix + 1] = gsub(1.0f0, T)
        last_ids[pix + 1] = last
        T_final = T
        v_alpha_pix = sc.v_render_alphas[pix + 1]
        behind = (0.0f0, 0.0f0, 0.0f0)
        for s in length(sid):-1:1
            g = sid[s]
            ra = 1.0f0 / (1.0f0 - sal[s])
            weight = sal[s] * sT[s]
            v_alpha = T_final * ra * v_alpha_pix
            bh = behind
            for k in 1:kCdim
                vc = sc.v_render_colors[pix * kCdim + k]
                col = colors[g * kCdim + k]
                acc_colors[g * kCdim + k] += Float64(weight * vc)
                v_alpha += (col * sT[s] - bh[k] * ra) * vc
            end
            behind = ntuple(k -> bh[k] + colors[g * kCdim + k] * weight, 3)
            opac_vis = gmul(sop[s], svis[s], z)
            opac_vis > 0.999f0 && continue
            v_sigma = -opac_vis * v_alpha
            dx = sdx[s]; dy = sdy[s]
            vx = v_sigma * (scx[s] * dx + scy[s] * dy)
            vy = v_sigma * (scy[s] * dx + scz[s] * dy)
            acc_means[2g + 1] += vx
            acc_means[2g + 2] += vy
            acc_conics[3g + 1] += 0.5f0 * v_sigma * dx * dx
            acc_conics[3g + 2] += v_sigma * dx * dy
            acc_conics[3g + 3] += 0.5f0 * v_sigma * dy * dy
            acc_opac[g + 1] += svis[s] * v_alpha
        end
    end
    return (; render_alphas, last_ids, means2d = Float32.(acc_means), conics = Float32.(acc_conics),
            colors = Float32.(acc_colors), opacities = Float32.(acc_opac))
end

# ---------------- checks ----------------
close_enough(got, ref, tol) =
    isfinite(got) && isfinite(ref) && abs(got - ref) <= tol + tol * abs(ref)

function compare_buffer(tag, name, got, ref, tol)
    errors = 0
    local_max = 0.0f0
    for i in eachindex(ref)
        diff = abs(got[i] - ref[i])
        local_max = diff > local_max ? diff : local_max   # std::max: a NaN diff is ignored
        if !close_enough(got[i], ref[i], tol)
            errors < 4 && @printf("  %s %s[%d] device %.8g reference %.8g\n", tag, name, i - 1, got[i], ref[i])
            errors += 1
        end
    end
    return errors, local_max
end

function compare_grads(tag, got, ref)
    e1, m1 = compare_buffer(tag, "v_means2d", got.means2d, ref.means2d, 5.0f-4)
    e2, m2 = compare_buffer(tag, "v_conics", got.conics, ref.conics, 2.0f-2)
    e3, m3 = compare_buffer(tag, "v_colors", got.colors, ref.colors, 2.5f-3)
    e4, m4 = compare_buffer(tag, "v_opacities", got.opacities, ref.opacities, 2.0f-3)
    return e1 + e2 + e3 + e4, (m1, m2, m3, m4)
end

function checksum(r)
    s = 0.0
    for a in (r.means2d, r.conics, r.colors, r.opacities), v in a
        s += v
    end
    return s
end

function parse_count(text, mx)
    v = tryparse(Int, text)
    (v === nothing || v < 1 || v > mx) && return 0
    return v
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <gaussians> <height> <width> <repeat>")
        return 1
    end
    n = parse_count(args[1], 1 << 26)
    height = parse_count(args[2], 1 << 14)
    width = parse_count(args[3], 1 << 14)
    repeat = parse_count(args[4], 1 << 20)
    if n == 0 || height == 0 || width == 0 || repeat == 0
        @printf("Error: gaussians must be in [1, %d], height and width in [1, %d], repeat in [1, %d]\n",
                1 << 26, 1 << 14, 1 << 20)
        return 1
    end
    sc = make_scene(n, height, width, 42)
    if isempty(sc.flatten_ids)
        println("Error: the scene produced no tile intersections")
        return 1
    end
    if length(sc.flatten_ids) > typemax(Int32) - kTileSize * kTileSize
        @printf("Error: %d tile intersections do not fit 32-bit ids\n", length(sc.flatten_ids))
        return 1
    end
    @printf("Gaussians: %d, image: %d x %d (%d tiles), intersections: %d (busiest tile %d)\n", n, height,
            width, sc.tile_w * sc.tile_h, length(sc.flatten_ids), sc.busiest)

    pixels = width * height
    n_isects = Int32(length(sc.flatten_ids))
    W = Int32(width); H = Int32(height); tw = Int32(sc.tile_w); th = Int32(sc.tile_h)
    tiles = sc.tile_w * sc.tile_h
    z = UInt32(0)
    d_means2d = JACC.array(sc.means2d); d_conics = JACC.array(sc.conics)
    d_colors = JACC.array(sc.colors); d_opacities = JACC.array(sc.opacities)
    d_tile_offsets = JACC.array(sc.tile_offsets); d_flatten_ids = JACC.array(sc.flatten_ids)
    d_vrc = JACC.array(sc.v_render_colors); d_vra = JACC.array(sc.v_render_alphas)
    d_render_alphas = JACC.zeros(Float32, pixels)
    d_last_ids = JACC.zeros(Int32, pixels)
    mkgrads() = (means2d = JACC.array(Float32, 2n), conics = JACC.array(Float32, 3n),
                 colors = JACC.array(Float32, 3n), opacities = JACC.array(Float32, n))
    base = mkgrads()
    opt = mkgrads()
    zero_grads(gr) = foreach(a -> fill!(a, 0.0f0), gr)

    JACC.parallel_for(range = tiles * 256, f = fwd_kernel,
                      args = (W, H, tw, th, n_isects, d_means2d, d_conics, d_opacities, d_tile_offsets,
                              d_flatten_ids, d_render_alphas, d_last_ids, z), threads = 256, shmem_size = 0)

    # pixels per work item: enough items to fill the GPU (~32K), fewer atomics beyond that
    gpix = clamp(prevpow(2, max(1, tiles * 256 ÷ 32768)), 1, 16)
    function launch(gr, v)
        launch(gr, v, Val(gpix))
    end
    function launch(gr, v, gv::Val{G}) where {G}
        JACC.parallel_for(range = tiles * (256 ÷ G), f = bwd_kernel,
                          args = (n_isects, d_means2d, d_conics, d_colors, d_opacities, W, H, tw, th,
                                  d_tile_offsets, d_flatten_ids, d_render_alphas, d_last_ids, d_vrc, d_vra,
                                  gr.means2d, gr.conics, gr.colors, gr.opacities, z, v, gv),
                          sync = false, threads = 64, shmem_size = 0)
    end
    launch_baseline(gr) = launch(gr, Val(false))
    launch_optimized(gr) = launch(gr, Val(true))

    zero_grads(base); launch_baseline(base); JACC.synchronize()
    zero_grads(opt); launch_optimized(opt); JACC.synchronize()

    ref = reference_rasterize(sc)
    gpu_alphas = Array(d_render_alphas)
    gpu_last = Array(d_last_ids)
    alpha_errors, max_alpha = compare_buffer("forward", "render_alphas", gpu_alphas, ref.render_alphas, 2.5f-6)
    last_errors = 0
    for i in 1:pixels
        if gpu_last[i] != ref.last_ids[i]
            last_errors < 4 && @printf("  forward last_ids[%d] device %d reference %d\n", i - 1, gpu_last[i], ref.last_ids[i])
            last_errors += 1
        end
    end
    download(gr) = map(Array, gr)
    base_errors, base_max = compare_grads("baseline", download(base), ref)
    opt_errors, opt_max = compare_grads("optimized", download(opt), ref)
    grad_sum = checksum(ref)
    nonzero = grad_sum != 0.0
    pass = alpha_errors == 0 && last_errors == 0 && base_errors == 0 && opt_errors == 0 && nonzero
    @printf("Rasterize backward: %s\n", pass ? "PASS" : "FAIL")
    @printf("  forward   max abs error  alpha %.3e  last_id mismatches %d\n", max_alpha, last_errors)
    @printf("  baseline  max abs error  means2d %.3e  conics %.3e  colors %.3e  opacities %.3e\n", base_max[1], base_max[2], base_max[3], base_max[4])
    @printf("  optimized max abs error  means2d %.3e  conics %.3e  colors %.3e  opacities %.3e\n", opt_max[1], opt_max[2], opt_max[3], opt_max[4])
    @printf("Checksum (reference gradient sum): %.8g\n", grad_sum)
    nonzero || println("Error: the reference gradients are all zero")

    function time_kernel(lf, gr, warmup, rep)
        for _ in 1:warmup
            zero_grads(gr)
            lf(gr)
        end
        JACC.synchronize()
        total_ns = 0.0
        for _ in 1:rep
            zero_grads(gr)
            total_ns += elapsed_ns(() -> lf(gr))
        end
        return Float32(total_ns * 1.0e-6 / rep)
    end
    warmup = 100
    base_ms = time_kernel(launch_baseline, base, warmup, repeat)
    opt_ms = time_kernel(launch_optimized, opt, warmup, repeat)
    @printf("Average execution time of the baseline kernel: %.3f (us)\n", base_ms * 1.0e3)
    @printf("Average execution time of the optimized kernel: %.3f (us)\n", opt_ms * 1.0e3)
    @printf("Speedup: %.3fx\n", opt_ms > 0.0f0 ? base_ms / opt_ms : 0.0)
    println(stderr, "gsplat3d: warp reductions (cub::WarpReduce, __shfl_xor) and shared-memory atomics are not expressible; " *
                    "both kernels sum $gpix pixel(s) per work item in registers and use global atomics")
    return pass ? 0 : 1
end

exit(main(ARGS))
