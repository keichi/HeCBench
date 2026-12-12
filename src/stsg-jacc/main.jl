# stsg: cuSTSG, spatial-temporal Savitzky-Golay reconstruction of NDVI time
# series. Ported from stsg-cuda. Usage: julia --project=../jacc-common main.jl PARAMETER_FILE
# The GeoTIFF inputs are read by a minimal TIFF reader below (uncompressed,
# little-endian, pixel-interleaved strips: the layout of the cuSTSG test data).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const i32 = Int32(1)   # Int32 literals: 3i32

# shortcut: CUDA uses min(totalGlobalMem, 4 GB); JACC exposes no device memory size, so this
# assumes a GPU with at least 4 GB (it sets the chunking, not what is measured). STSG_MEM
# (bytes) overrides it, e.g. to test the multi-chunk path on small inputs.
const TOTAL_GLOBAL_MEM = parse(Int, get(ENV, "STSG_MEM", string(4 * 1024 * 1024 * 1024)))

@inline good(q::Float32) = (q == 0.0f0) | (q == 1.0f0)
@inline csqrt(x) = Base.Math.sqrt_llvm(x)   # C sqrt: NaN, not DomainError

# SAVGOL(4, 4, 0, 2) and SAVGOL(4, 4, 0, 6)
const SG2 = (-0.0909091, 0.0606061, 0.168831, 0.233766, 0.255411, 0.233766, 0.168831, 0.0606061, -0.0909091)
const SG6 = (-0.00543880, 0.0435097, -0.152289, 0.304585, 0.619267, 0.304585, -0.152289, 0.0435097, -0.00543880)

@inline sel4(t, k) = ifelse(k == 0i32, t[1], ifelse(k == 1i32, t[2], ifelse(k == 2i32, t[3], t[4])))

# ---------------------------------------------------------------- kernels

@inline function short_to_float(t, imgNDVI, imgQA, n_X, n_Y, n_B, n_Years, img_NDVI, img_QA)
    j, i = divrem((t - 1) % Int32, n_X)
    @inbounds for k in 0i32:n_B-1i32, y in 0i32:n_Years-1i32
        idx = i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B + 1i32
        v = Float32(imgNDVI[idx]) / 10000.0f0
        q = Float32(imgQA[idx])
        img_NDVI[idx] = v
        img_QA[idx] = (v < -0.2f0 || v > 1.0f0 || q < -1.0f0 || q > 3.0f0) ? -1.0f0 : q
    end
    return nothing
end

# Linear inter/extrapolation over the entries missing from the sorted index
# list idx[ib+1 .. ib+c] (Generate_NDVI_reference on reference_data, the SG
# branch of STSG_filter on vector_in): a[ab + p*st + 1] is entry p.
@inline function fill_gaps!(a, ab, st, idx, ib, c, n_B)
    @inbounds begin
        V(q) = idx[ib + q + 1i32]
        A(p) = a[ab + p * st + 1i32]
        x = 0i32
        if V(c - 1i32) != n_B - 1i32
            k = Float64((A(V(c - 1i32)) - A(V(c - 2i32))) / Float32(V(c - 1i32) - V(c - 2i32)))
            a[ab + (n_B - 1i32) * st + 1i32] = Float32(Float64(A(V(c - 1i32))) + k * Float64(n_B - 1i32 - V(c - 1i32)))
            idx[ib + c + 1i32] = n_B - 1i32
            c += 1i32
        end
        cr = c
        while c < n_B && x < cr - 1i32
            l = V(x + 1i32) - V(x)
            n = 1i32
            while l > 1i32
                k = Float64((A(V(x + 1i32)) - A(V(x))) / Float32(V(x + 1i32) - V(x)))
                a[ab + (V(x) + n) * st + 1i32] = Float32(Float64(A(V(x))) + k * Float64(n))
                c += 1i32
                n += 1i32
                l -= 1i32
            end
            x += 1i32
        end
        if V(0i32) != 0i32
            k = Float64((A(V(1i32)) - A(V(0i32))) / Float32(V(1i32) - V(0i32)))
            l = V(0i32)
            n = 0i32
            while true
                a[ab + n * st + 1i32] = Float32(Float64(A(V(0i32))) - k * Float64(l))
                n += 1i32
                l -= 1i32
                l >= 1i32 || break
            end
        end
    end
    return nothing
end

# Generate_NDVI_reference, split in two launches. res_cosyear is a per-pixel
# scratch of (n_Years+1)*n_Years floats in d_res_3, but the dissimilar-year
# terms at c_k + n_dissimilar_year*n_B + n_Years (+2) can run past it into
# the next pixel's (x+1) scratch while that thread uses it: a race in the
# original. In CUDA the neighbour is almost always in the same warp, so the
# reads in the final pass see its scratch after its first pass; the split
# makes that ordering deterministic (the rare writes past the end stay racy).
@inline function generate_reference_a(t, cosyear, win_NDVI, img_NDVI, img_QA, n_X, n_Y, n_B, n_Years,
                                      reference_data, d_res_3)
    j, i = divrem((t - 1) % Int32, n_X)
    pix = i + j * n_X
    nXY = n_X * n_Y
    yS = nXY * n_B
    r = pix * (n_Years + 1i32) * n_Years + 1i32   # res_cosyear[q] is d_res_3[r + q]
    nn = n_Years * n_Years
    @inbounds begin
        # calculating cosine similarity
        for y_1 in 0i32:n_Years-1i32
            for y_2 in y_1+1i32:n_Years-1i32
                xy = 0.0; x2 = 0.0; y2 = 0.0
                for k in 0i32:n_B-1i32
                    idx1 = pix + k * nXY + y_1 * yS + 1i32
                    idx2 = pix + k * nXY + y_2 * yS + 1i32
                    if good(img_QA[idx1]) && good(img_QA[idx2])
                        a = img_NDVI[idx1]; b = img_NDVI[idx2]
                        xy += Float64(a * b); x2 += Float64(a * a); y2 += Float64(b * b)
                    end
                end
                if x2 != 0 && y2 != 0
                    c = xy / csqrt(x2 * y2)
                    d_res_3[r + y_2 + y_1 * n_Years] = Float32(c)
                    d_res_3[r + y_1 + y_2 * n_Years] = Float32(c)
                    d_res_3[r + y_1 + y_1 * n_Years] = Float32(Float64(d_res_3[r + y_1 + y_1 * n_Years]) + c)
                    d_res_3[r + y_2 + y_2 * n_Years] = Float32(Float64(d_res_3[r + y_2 + y_2 * n_Years]) + c)
                end
            end
            d_res_3[r + y_1 + y_1 * n_Years] = d_res_3[r + y_1 + y_1 * n_Years] / Float32(n_Years - 1i32)
            d_res_3[r + nn] += d_res_3[r + y_1 + y_1 * n_Years]
        end
        d_res_3[r + nn] = d_res_3[r + nn] / Float32(n_Years)
        for y in 0i32:n_Years-1i32
            d = d_res_3[r + y + y * n_Years] - d_res_3[r + nn]
            d_res_3[r + nn + 1i32] += d * d
        end
        d_res_3[r + nn + 1i32] = csqrt(d_res_3[r + nn + 1i32] / Float32(n_Years))
        d_res_3[r + nn] = d_res_3[r + nn] - d_res_3[r + nn + 1i32]

        # window
        for y_1 in 0i32:n_Years-1i32
            d_res_3[r + y_1] = d_res_3[r + y_1 + y_1 * n_Years]
        end
        d_res_3[r + n_Years] = d_res_3[r + nn]
        for y in n_Years+1i32:(n_Years+1i32)*n_Years-1i32
            d_res_3[r + y] = 0.0f0
        end

        for k in 0i32:n_B-1i32
            cnt = 0i32
            mean = 0.0f0
            for y in 0i32:n_Years-1i32
                if d_res_3[r + y] >= d_res_3[r + n_Years] || d_res_3[r + y] >= cosyear
                    idx = pix + k * nXY + y * yS + 1i32
                    if good(img_QA[idx])
                        cnt += 1i32
                        mean += img_NDVI[idx]
                    end
                end
            end
            if cnt >= 1i32
                reference_data[pix + k * nXY + 1i32] = mean / Float32(cnt)
            end
        end

        n_dissimilar_year = 0i32
        for y_1 in 0i32:n_Years-1i32
            if d_res_3[r + y_1] < d_res_3[r + n_Years] && d_res_3[r + y_1] < cosyear
                for k2 in -2i32:2i32
                    k2 == 0i32 && continue
                    xy = 0.0; x2 = 0.0; y2 = 0.0
                    for k in 0i32:n_B-1i32
                        (k + k2 < 0i32 || k + k2 >= n_B) && continue
                        idx = pix + (k + k2) * nXY + y_1 * yS + 1i32
                        ridx = pix + k * nXY + 1i32
                        if good(img_QA[idx]) && reference_data[ridx] != 0.0f0
                            a = img_NDVI[idx]; b = reference_data[ridx]
                            xy += Float64(a * b); x2 += Float64(a * a); y2 += Float64(b * b)
                        end
                    end
                    if x2 != 0 && y2 != 0
                        d_res_3[r + n_Years + 1i32] = Float32(xy / csqrt(x2 * y2))
                        if d_res_3[r + n_Years + 1i32] > d_res_3[r + y_1]
                            d_res_3[r + y_1] = d_res_3[r + n_Years + 1i32]
                        end
                    end
                end
                (d_res_3[r + y_1] >= d_res_3[r + n_Years] || d_res_3[r + y_1] >= cosyear) && continue

                for c_k in 0i32:n_B-1i32
                    n_similar_year = 0i32
                    for y_2 in 0i32:n_Years-1i32
                        if d_res_3[r + y_2] >= d_res_3[r + n_Years] ||
                           (d_res_3[r + y_2] >= cosyear && good(img_QA[pix + c_k * nXY + y_1 * yS + 1i32]) &&
                            good(img_QA[pix + c_k * nXY + y_2 * yS + 1i32]))
                            xy = 0.0; x2 = 0.0; y2 = 0.0
                            k = 1i32
                            n = 0i32
                            while n < win_NDVI * 2i32 + 1i32 && (c_k + k < n_B || c_k - k >= 0i32)
                                if c_k - k >= 0i32
                                    i1 = pix + (c_k - k) * nXY + y_1 * yS + 1i32
                                    i2 = pix + (c_k - k) * nXY + y_2 * yS + 1i32
                                    if good(img_QA[i1]) && good(img_QA[i2])
                                        a = img_NDVI[i1]; b = img_NDVI[i2]
                                        xy += Float64(a * b); x2 += Float64(a * a); y2 += Float64(b * b)
                                        n += 1i32
                                    end
                                end
                                if c_k + k < n_B
                                    i1 = pix + (c_k + k) * nXY + y_1 * yS + 1i32
                                    i2 = pix + (c_k + k) * nXY + y_2 * yS + 1i32
                                    if good(img_QA[i1]) && good(img_QA[i2])
                                        a = img_NDVI[i1]; b = img_NDVI[i2]
                                        xy += Float64(a * b); x2 += Float64(a * a); y2 += Float64(b * b)
                                        n += 1i32
                                    end
                                end
                                k += 1i32
                            end
                            if x2 != 0 && y2 != 0
                                q = r + c_k + n_dissimilar_year * n_B + n_Years
                                d_res_3[q] = Float32(Float64(d_res_3[q]) + xy / csqrt(x2 * y2))
                                n_similar_year += 1i32
                            end
                        end
                    end
                    if n_similar_year != 0i32
                        # +2 here but not in the sum above: as in the original
                        q = r + c_k + n_dissimilar_year * n_B + n_Years + 2i32
                        d_res_3[q] = d_res_3[q] / Float32(n_similar_year)
                    end
                end
                n_dissimilar_year += 1i32
            end
        end
    end
    return nothing
end

@inline function generate_reference_b(t, cosyear, img_NDVI, img_QA, n_X, n_Y, n_B, n_Years,
                                      reference_data, d_res_3, d_res_vec_res1)
    j, i = divrem((t - 1) % Int32, n_X)
    pix = i + j * n_X
    nXY = n_X * n_Y
    yS = nXY * n_B
    r = pix * (n_Years + 1i32) * n_Years + 1i32
    @inbounds begin
        count_vec_res1 = 0i32
        rv = pix * n_B
        for k in 0i32:n_B-1i32
            cnt = 0i32
            mean = 0.0f0
            n_dissimilar_year = 0i32
            for y in 0i32:n_Years-1i32
                idx = pix + k * nXY + y * yS + 1i32
                if d_res_3[r + y] >= d_res_3[r + n_Years] || d_res_3[r + y] >= cosyear
                    if good(img_QA[idx])
                        cnt += 1i32
                        mean += img_NDVI[idx]
                    end
                else
                    q = d_res_3[r + k + n_dissimilar_year * n_B + n_Years + 2i32]
                    if (q >= d_res_3[r + n_Years] || q >= cosyear) && good(img_QA[idx])
                        cnt += 1i32
                        mean += img_NDVI[idx]
                    end
                    n_dissimilar_year += 1i32
                end
            end
            if cnt >= 1i32
                reference_data[pix + k * nXY + 1i32] = mean / Float32(cnt)
                d_res_vec_res1[rv + count_vec_res1 + 1i32] = k
                count_vec_res1 += 1i32
            end
        end
    end
    if count_vec_res1 < n_B && count_vec_res1 > 1i32
        fill_gaps!(reference_data, pix, nXY, d_res_vec_res1, rv, count_vec_res1, n_B)
    end
    return nothing
end

@inline function compute_d_res(t, img_NDVI, img_QA, reference_data, StartY, TotalY, Buffer_Up,
                               n_X, n_Y, n_B, n_Years, win, d_res)
    j, i = divrem((t - 1) % Int32, n_X)
    W = 2i32 * win + 1i32
    WW = W * W
    nXY = n_X * n_Y
    yS = nXY * n_B
    own = (i + j * n_X) * WW * 4i32 + 1i32
    py = i + (j + Buffer_Up) * n_X + 1i32
    @inbounds for sj in 0i32:win, si in -win:win
        if i + si >= 0i32 && i + si < n_X && j + sj + StartY >= 0i32 && j + sj + StartY < TotalY
            px = (i + si) + (j + sj + Buffer_Up) * n_X + 1i32
            os = own + si + win + (sj + win) * W
            # The original also writes every pair's value into the neighbour's
            # slot; for sj == 0 that slot is the neighbour's own (a race with
            # an identical value), so only sj > 0 mirrors are written here.
            mirror = sj != 0i32
            ms = (i + si + (j + sj) * n_X) * WW * 4i32 - si + win + (-sj + win) * W + 1i32
            x_sum = 0.0; y_sum = 0.0
            for k in 0i32:n_B-1i32
                x_sum += Float64(reference_data[px + k * nXY])
                y_sum += Float64(reference_data[py + k * nXY])
            end
            x_mean = x_sum / n_B
            y_mean = y_sum / n_B
            xy = 0.0; x2 = 0.0; y2 = 0.0
            for k in 0i32:n_B-1i32
                a = Float64(reference_data[px + k * nXY]) - x_mean
                b = Float64(reference_data[py + k * nXY]) - y_mean
                xy += a * b; x2 += a * a; y2 += b * b
            end
            c = Float32(xy / csqrt(x2 * y2))
            d_res[os] = c
            mirror && (d_res[ms] = c)

            cnt = 0i32
            x_sum = 0.0; y_sum = 0.0; x_mean = 0.0; y_mean = 0.0
            xy = 0.0; x2 = 0.0; y2 = 0.0
            for k in 0i32:n_B-1i32, y in 0i32:n_Years-1i32
                ry = reference_data[py + k * nXY]
                rx = reference_data[px + k * nXY]
                if good(img_QA[py + k * nXY + y * yS]) && good(img_QA[px + k * nXY + y * yS]) &&
                   ry != 0.0f0 && rx != 0.0f0
                    cnt += 1i32
                    vx = img_NDVI[px + k * nXY + y * yS] / rx
                    vy = img_NDVI[py + k * nXY + y * yS] / ry
                    x_sum += Float64(vx)
                    y_sum += Float64(vy)
                    a = Float64(vx) - x_mean
                    b = Float64(vy) - y_mean
                    xy += a * b; x2 += a * a; y2 += b * b
                end
            end
            if cnt >= 30i32
                n = Float64(cnt)
                d_res[os + WW] = Float32((xy * n - x_sum * y_sum) / (x2 * n - x_sum * x_sum))
                d_res[os + 2i32 * WW] = Float32((x2 * y_sum - x_sum * xy) / (x2 * n - x_sum * x_sum))
                if mirror
                    d_res[ms + WW] = Float32((xy * n - y_sum * x_sum) / (y2 * n - y_sum * y_sum))
                    d_res[ms + 2i32 * WW] = Float32((y2 * x_sum - y_sum * xy) / (y2 * n - y_sum * y_sum))
                end
                x_mean = x_sum / cnt
                y_mean = y_sum / cnt
                xy = 0.0; x2 = 0.0; y2 = 0.0
                for k in 0i32:n_B-1i32, y in 0i32:n_Years-1i32
                    ry = reference_data[py + k * nXY]
                    rx = reference_data[px + k * nXY]
                    if good(img_QA[py + k * nXY + y * yS]) && good(img_QA[px + k * nXY + y * yS]) &&
                       ry != 0.0f0 && rx != 0.0f0
                        a = Float64(img_NDVI[px + k * nXY + y * yS] / rx) - x_mean
                        b = Float64(img_NDVI[py + k * nXY + y * yS] / ry) - y_mean
                        xy += a * b; x2 += a * a; y2 += b * b
                    end
                end
                c = Float32(xy / csqrt(x2 * y2))
                d_res[os + 3i32 * WW] = c
                mirror && (d_res[ms + 3i32 * WW] = c)
            end

            if reference_data[px + 3i32 * nXY] == 0.0f0   # "Why 3?" in the original
                for f in 0i32:3i32
                    d_res[os + f * WW] = 0.0f0
                end
            end
            if mirror && reference_data[py + 3i32 * nXY] == 0.0f0
                for f in 0i32:3i32
                    d_res[ms + f * WW] = 0.0f0
                end
            end
        end
    end
    return nothing
end

# Snow-contaminated values (QA == 2) become the mean of the good values of
# the first 6 composites of all years.
@inline function snow!(img_NDVI, img_QA, p0, plane, yst, y, n_B, n_Years, vin, vb, d_res, tr)
    @inbounds begin
        cq = 0i32
        for k in 0i32:n_B-1i32
            img_QA[p0 + k * plane + y * yst] == 2.0f0 && (cq += 1i32)
        end
        if cq != 0i32
            bv_count = 0i32
            bv_total = 0.0f0
            for yeari in 0i32:n_Years-1i32, k in 0i32:5i32
                if good(img_QA[p0 + k * plane + yeari * yst])
                    bv_count += 1i32
                    bv_total = bv_total + img_NDVI[p0 + k * plane + yeari * yst]
                end
            end
            if bv_count != 0i32
                bv = bv_total / Float32(bv_count)
                for k in 0i32:n_B-1i32
                    if img_QA[p0 + k * plane + y * yst] == 2.0f0
                        vin[vb + k] = bv
                        d_res[tr + k] = bv
                    end
                end
            end
        end
    end
    return nothing
end

# One SAVGOL(4,4,0,6) pass on max(vector_in, s) padded by 4, written back to s.
@inline function sg6_pass!(vin, vb, d_res, s, nra, n_B)
    @inbounds begin
        for ii in 0i32:9i32+n_B-2i32
            p = ii < 4i32 ? 0i32 : (ii > 4i32 + n_B - 1i32 ? n_B - 1i32 : ii - 4i32)
            d_res[nra + ii] = vin[vb + p] >= d_res[s + p] ? vin[vb + p] : d_res[s + p]
        end
        for ii in 0i32:n_B-1i32
            temp = 0.0f0
            Base.Cartesian.@nexprs 9 jj -> (temp = Float32(Float64(temp) + SG6[jj] * Float64(d_res[nra + ii + jj - 1i32])))
            d_res[s + ii] = temp
        end
    end
    return nothing
end

@inline function gdis_of(vin, vb, d_res, s, fl, n_B)
    gdis = 0.0f0
    @inbounds for k in 0i32:n_B-1i32
        if vin[vb + k] - d_res[s + k] >= 0.0f0
            gdis = gdis + d_res[fl + k] * (vin[vb + k] - d_res[s + k])
        else
            gdis = gdis + d_res[fl + k] * (d_res[s + k] - vin[vb + k])
        end
    end
    return gdis
end

@inline function stsg_filter(t, img_NDVI, img_QA, reference_data, StartY, TotalY, Buffer_Up, Buffer_Dn,
                             n_X, n_Y, n_B, n_Years, win, sampcorr, snow_address,
                             vector_out, d_vector_in, d_res, d_res_3, d_index)
    j, i = divrem((t - 1) % Int32, n_X)
    W = 2i32 * win + 1i32
    WW = W * W
    pix = i + j * n_X
    plane = n_X * (n_Y + Buffer_Up + Buffer_Dn)
    yst = plane * n_B
    p0 = i + (j + Buffer_Up) * n_X + 1i32      # this pixel in the chunk images
    oplane = n_X * TotalY
    o0 = i + (j + StartY) * n_X + 1i32         # this pixel in vector_out
    vb = pix * n_B + 1i32                      # vector_in
    dr = pix * WW * 4i32 + 1i32                # corr_res / trend_NDVI
    di = pix * WW * 3i32 + 1i32                # similar_index
    d3 = pix * WW * 3i32 + 1i32                # slope_intercept
    tr = dr                                    # trend_NDVI
    fl = dr + 2i32 * WW
    vf = dr + 3i32 * WW                        # vec_fil / rst
    nra = vf + n_B                             # new_ra4 / new_vector_in
    vin = d_vector_in
    samp = 0i32
    aap = 0i32
    @inbounds for y in 0i32:n_Years-1i32
        for k in 0i32:n_B-1i32
            vin[vb + k] = img_NDVI[p0 + k * plane + y * yst]
        end
        m1 = vin[vb]; m2 = vin[vb + 1i32]; m3 = vin[vb + 2i32]
        if m2 >= m1
            m2 = m1
            m1 = vin[vb + 1i32]
        end
        if m3 >= m1
            m3 = m2
            m2 = m1
            m1 = vin[vb + 2i32]
        elseif m3 >= m2 && m3 < m1
            m3 = m2
            m2 = vin[vb + 2i32]
        end
        for k in 3i32:n_B-1i32
            v = vin[vb + k]
            if v >= m1
                m3 = m2; m2 = m1; m1 = v
            elseif v >= m2 && v < m1
                m3 = m2; m2 = v
            elseif v >= m3 && v < m2
                m3 = v
            end
        end
        ((m1 + m2 + m3) / 3.0f0 > 0.15f0) || continue   # "Why top 3?"

        indic = 0i32
        # searching similar pixels
        if y == 0i32
            cnt = 0i32
            for m in 0i32:WW-1i32
                (d_res[dr + m] >= sampcorr && d_res[dr + WW + m] != 0.0f0) && (cnt += 1i32)
            end
            if cnt >= 2i32
                samp = cnt - 1i32
                nc = di + 2i32 * WW   # new_corr
                for m in 0i32:WW-1i32
                    d_index[nc + m] = m
                end
                for m in 0i32:cnt-1i32, n in m+1i32:WW-1i32
                    if d_res[dr + d_index[nc + m]] < d_res[dr + d_index[nc + n]]
                        tmp = d_index[nc + m]
                        d_index[nc + m] = d_index[nc + n]
                        d_index[nc + n] = tmp
                    end
                end
                for k in 0i32:samp-1i32
                    v = d_index[nc + k + 1i32]
                    row = v ÷ W
                    col = v - row * W
                    d_index[di + 1i32 + k * 2i32] = row + j - win
                    d_index[di + k * 2i32] = col + i - win
                    tix = row + W * col   # transposed, as in the original
                    d_res_3[d3 + 1i32 + k * 2i32] = d_res[dr + WW + tix]
                    d_res_3[d3 + k * 2i32] = d_res[dr + 2i32 * WW + tix]
                    d_res_3[d3 + 2i32 * WW + k] = d_res[dr + 3i32 * WW + tix]
                end
                aap = 1i32
            else
                aap = 0i32
            end
        end

        # generate the trend curve
        if aap == 1i32
            count_trend = 0i32
            nocount_trend = 0i32
            rt = di + 2i32 * WW       # res_trend_NDVI
            nrt = rt + n_B            # nores_trend_NDVI
            count_conres = 0i32
            tmpb = dr + WW            # temp_NDVI
            for k in 0i32:n_B-1i32
                count_temp = 0i32
                total_corr = 0.0f0
                total_temp = 0.0f0
                for m in 0i32:samp-1i32
                    sx = d_index[di + m * 2i32]
                    sy = d_index[di + m * 2i32 + 1i32]
                    hit = false
                    if sx >= 0i32 && sx < n_X && sy + Buffer_Up >= 0i32 && sy + Buffer_Up < TotalY
                        sp = sx + (sy + Buffer_Up) * n_X + k * plane + 1i32
                        hit = good(img_QA[sp + y * yst]) && reference_data[sp] != 0.0f0
                    end
                    if hit
                        sp = sx + (sy + Buffer_Up) * n_X + k * plane + 1i32
                        new_ratio = img_NDVI[sp + y * yst] / reference_data[sp]
                        tv = (d_res_3[d3 + m * 2i32] + new_ratio * d_res_3[d3 + 1i32 + m * 2i32]) * reference_data[p0 + k * plane]
                        d_res[tmpb + m] = tv
                        if d_res[tmpb + m] >= 1.0f0 || d_res[tmpb + m] <= -0.2f0
                            d_res[tmpb + m] = 0.0f0
                        end
                        if d_res[tmpb + m] != 0.0f0
                            count_temp += 1i32
                            total_corr += d_res_3[d3 + 2i32 * WW + m]
                        end
                    else
                        d_res[tmpb + m] = 0.0f0
                    end
                end
                if count_temp != 0i32
                    for m in 0i32:samp-1i32
                        if d_res[tmpb + m] != 0.0f0
                            total_temp += d_res_3[d3 + 2i32 * WW + m] / total_corr * d_res[tmpb + m]
                        end
                    end
                    d_res[tr + k] = total_temp
                    if d_res[tr + k] != 0.0f0
                        d_index[rt + count_trend] = k
                        count_trend += 1i32
                        if count_trend > 1i32 && k - d_index[rt + count_trend - 2i32] >= 3i32
                            count_conres += 1i32
                        end
                    else
                        d_index[nrt + nocount_trend] = k
                        nocount_trend += 1i32
                    end
                else
                    d_res[tr + k] = 0.0f0
                    d_index[nrt + nocount_trend] = k
                    nocount_trend += 1i32
                end
            end

            # generating the trend_NDVI (cubic spline through 4 points)
            if count_trend >= n_B ÷ 2i32 && count_conres == 0i32
                for m in 0i32:nocount_trend-1i32
                    nm = d_index[nrt + m]
                    sta = 0i32
                    if nm < d_index[rt]
                        sta = 0i32
                    elseif nm > d_index[rt + count_trend - 1i32]
                        sta = count_trend - 4i32
                    else
                        for n in 0i32:count_trend-2i32
                            if d_index[rt + n] < nm && nm < d_index[rt + n + 1i32]
                                if n - 1i32 < 0i32
                                    sta = 0i32
                                elseif count_trend - n < 4i32
                                    sta = count_trend - 4i32
                                else
                                    sta = n - 1i32
                                end
                                break
                            end
                        end
                    end
                    x0 = Float32(d_index[rt + sta]);       y0 = d_res[tr + d_index[rt + sta]]
                    x1 = Float32(d_index[rt + sta + 1i32]); y1 = d_res[tr + d_index[rt + sta + 1i32]]
                    x2 = Float32(d_index[rt + sta + 2i32]); y2 = d_res[tr + d_index[rt + sta + 2i32]]
                    x3 = Float32(d_index[rt + sta + 3i32]); y3 = d_res[tr + d_index[rt + sta + 3i32]]
                    s2_0 = 0.0f0; u0 = 0.0f0; s2_3 = 0.0f0
                    sig = (x1 - x0) / (x2 - x0)
                    p = sig * s2_0 + 2.0f0
                    s2_1 = (sig - 1.0f0) / p
                    u1 = (y2 - y1) / (x2 - x1) - (y1 - y0) / (x1 - x0)
                    u1 = (6.0f0 * u1 / (x2 - x0) - sig * u0) / p
                    sig = (x2 - x1) / (x3 - x1)
                    p = sig * s2_1 + 2.0f0
                    s2_2 = (sig - 1.0f0) / p
                    u2 = (y3 - y2) / (x3 - x2) - (y2 - y1) / (x2 - x1)
                    u2 = (6.0f0 * u2 / (x3 - x1) - sig * u1) / p
                    s2_2 = s2_2 * s2_3 + u2
                    s2_1 = s2_1 * s2_2 + u1
                    s2_0 = s2_0 * s2_1 + u0
                    xs = (x0, x1, x2, x3); ys = (y0, y1, y2, y3); s2 = (s2_0, s2_1, s2_2, s2_3)
                    klo = 0i32
                    khi = 3i32
                    while khi - klo > 1i32
                        kq = (khi + klo) >> 1
                        if sel4(xs, kq) > Float32(nm)
                            khi = kq
                        else
                            klo = kq
                        end
                    end
                    h = sel4(xs, khi) - sel4(xs, klo)
                    a = (sel4(xs, khi) - Float32(nm)) / h
                    b = (Float32(nm) - sel4(xs, klo)) / h
                    d_res[tr + nm] = a * sel4(ys, klo) + b * sel4(ys, khi) +
                                     ((a * a * a - a) * sel4(s2, klo) + (b * b * b - b) * sel4(s2, khi)) * h * h / 6.0f0
                end
                indic = 1i32
            else
                indic = 0i32
            end
        else
            indic = 0i32
        end

        # begin; STSG
        if indic == 1i32
            snow_address == 1i32 && snow!(img_NDVI, img_QA, p0, plane, yst, y, n_B, n_Years, vin, vb, d_res, tr)

            # Calculate the weights for each point
            count_fl = 0i32
            mean_fl = 0.0f0
            for k in 0i32:n_B-1i32
                if good(img_QA[p0 + k * plane + y * yst])
                    d_res[fl + k] = vin[vb + k] - d_res[tr + k]
                    count_fl += 1i32
                    mean_fl += d_res[fl + k]
                else
                    d_res[fl + k] = -1.0f0
                end
            end
            count_fl != 0i32 && (mean_fl = mean_fl / Float32(count_fl))
            for k in 0i32:n_B-1i32
                d_res[fl + k] == -1.0f0 && (d_res[fl + k] = mean_fl)
            end
            gdis = 0.0f0
            for k in 0i32:n_B-1i32
                min_fl = 0.0f0
                max_fl = 0.0f0
                for kk in 0i32:n_B-1i32
                    min_fl > d_res[fl + kk] && (min_fl = d_res[fl + kk])
                    max_fl < d_res[fl + kk] && (max_fl = d_res[fl + kk])
                end
                d_res[fl + k] = (d_res[fl + k] - min_fl) / (max_fl - min_fl)
                if vin[vb + k] - d_res[tr + k] >= 0.0f0
                    gdis = gdis + d_res[fl + k] * (vin[vb + k] - d_res[tr + k])
                else
                    gdis = gdis + d_res[fl + k] * (d_res[tr + k] - vin[vb + k])
                end
            end
            for k in 0i32:n_B-1i32
                q = img_QA[p0 + k * plane + y * yst]
                q == 0.0f0 && (d_res[tr + k] = vin[vb + k])
                (q != 0.0f0 && q != 1.0f0) && (vin[vb + k] = d_res[tr + k])
            end

            ormax = gdis
            loop_times = 1i32
            while gdis <= ormax && loop_times < 50i32
                loop_times += 1i32
                for k in 0i32:n_B-1i32
                    d_res[vf + k] = d_res[tr + k]
                end
                sg6_pass!(vin, vb, d_res, tr, nra, n_B)
                ormax = gdis
                gdis = gdis_of(vin, vb, d_res, tr, fl, n_B)
            end

            for k in 0i32:n_B-1i32
                vector_out[o0 + k * oplane + y * oplane * n_B] = d_res[vf + k]
            end
            for smi in 0i32:n_B-5i32
                a1 = d_res[vf + smi]; a2 = d_res[vf + smi + 1i32]; a3 = d_res[vf + smi + 2i32]
                a4 = d_res[vf + smi + 3i32]; a5 = d_res[vf + smi + 4i32]
                if a1 > a2 && a2 < a3 && a3 > a4 && a4 < a5
                    vector_out[o0 + (smi + 1i32) * oplane + y * oplane * n_B] = (a1 + a3) / 2.0f0
                    vector_out[o0 + (smi + 3i32) * oplane + y * oplane * n_B] = (a3 + a5) / 2.0f0
                end
            end
        end

        # SG filter
        if indic == 0i32
            snow_address == 1i32 && snow!(img_NDVI, img_QA, p0, plane, yst, y, n_B, n_Years, vin, vb, d_res, tr)

            count_vector_QA = 0i32
            rq = di + 2i32 * WW - 1i32   # res_vector_QA, 0-based for fill_gaps!
            for k in 0i32:n_B-1i32
                q = img_QA[p0 + k * plane + y * yst]
                if q <= 2.0f0 && q != -1.0f0
                    d_index[rq + count_vector_QA + 1i32] = k
                    count_vector_QA += 1i32
                end
            end
            if count_vector_QA < n_B && count_vector_QA > 1i32
                fill_gaps!(vin, vb - 1i32, 1i32, d_index, rq, count_vector_QA, n_B)
            end

            # SAVGOL(4, 4, 0, 2) for the trend curve
            for ii in 0i32:9i32+n_B-2i32
                p = ii < 4i32 ? 0i32 : (ii > 4i32 + n_B - 1i32 ? n_B - 1i32 : ii - 4i32)
                d_res[nra + ii] = vin[vb + p]
            end
            for ii in 0i32:n_B-1i32
                temp = 0.0f0
                Base.Cartesian.@nexprs 9 jj -> (temp = Float32(Float64(temp) + SG2[jj] * Float64(d_res[nra + ii + jj - 1i32])))
                d_res[vf + ii] = temp
            end

            # Calculate the weights for each point
            maxdif = 0.0f0
            for k in 0i32:n_B-1i32
                if vin[vb + k] - d_res[vf + k] >= 0.0f0
                    d_res[fl + k] = vin[vb + k] - d_res[vf + k]
                else
                    d_res[fl + k] = d_res[vf + k] - vin[vb + k]
                end
                if k == 0i32
                    maxdif = d_res[fl + k]
                elseif maxdif < d_res[fl + k]
                    maxdif = d_res[fl + k]
                end
            end
            gdis = 0.0f0
            for k in 0i32:n_B-1i32
                if vin[vb + k] >= d_res[vf + k]
                    d_res[fl + k] = 1.0f0
                    gdis = gdis + d_res[fl + k] * (vin[vb + k] - d_res[vf + k])
                else
                    d_res[fl + k] = 1.0f0 - (d_res[vf + k] - vin[vb + k]) / maxdif
                    gdis = gdis + d_res[fl + k] * (d_res[vf + k] - vin[vb + k])
                end
            end

            ormax = gdis
            loop_times = 1i32
            while gdis <= ormax && loop_times < 15i32
                loop_times += 1i32
                for k in 0i32:n_B-1i32
                    vector_out[o0 + k * oplane + y * oplane * n_B] = d_res[vf + k]
                end
                sg6_pass!(vin, vb, d_res, vf, nra, n_B)
                ormax = gdis
                gdis = gdis_of(vin, vb, d_res, vf, fl, n_B)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------- host

# Minimal TIFF reader: little-endian, uncompressed, pixel-interleaved strips
# with `bits` bits per sample. Anything else is rejected.
function tiff_open(path, bits)
    io = open(path)
    read(io, 2) == b"II" || error("$path: not a little-endian TIFF")
    read(io, UInt16) == 42 || error("$path: not a classic TIFF")
    seek(io, read(io, UInt32))
    tags = Dict{Int, Vector{Int}}()
    for _ in 1:read(io, UInt16)
        tag = read(io, UInt16); typ = read(io, UInt16); cnt = Int(read(io, UInt32)); raw = read(io, 4)
        T = typ == 3 ? UInt16 : typ == 4 ? UInt32 : nothing
        T === nothing && continue
        pos = position(io)
        if cnt * sizeof(T) <= 4
            data = raw[1:cnt*sizeof(T)]
        else
            seek(io, reinterpret(UInt32, raw)[1]); data = read(io, cnt * sizeof(T)); seek(io, pos)
        end
        tags[tag] = Int.(reinterpret(T, data))
    end
    g(tag, d) = get(tags, tag, [d])
    W, H, B = g(256, 0)[1], g(257, 0)[1], g(277, 1)[1]
    g(259, 1)[1] == 1 || error("$path: compressed TIFF is not supported")
    (B == 1 || g(284, 1)[1] == 1) || error("$path: planar TIFF is not supported")
    all(==(bits), g(258, 1)) || error("$path: expected $bits bits per sample")
    haskey(tags, 273) || error("$path: no strips")
    return (io = io, W = W, H = H, B = B, rps = g(278, H)[1], offs = tags[273])
end

# Rows y0 .. y0+rows-1 of all bands into dst[off+1 ..] as [band][row][x]
# (GDAL RasterIO's band-sequential buffer).
function tiff_read!(dst, off, f, y0, rows, row)
    nx, nb = f.W, f.B
    for r in 0:rows-1
        R = y0 + r
        seek(f.io, f.offs[R ÷ f.rps + 1] + (R % f.rps) * nx * nb * sizeof(eltype(row)))
        read!(f.io, row)
        for x in 0:nx-1, k in 0:nb-1
            dst[off + x + r * nx + k * nx * rows + 1] = row[x * nb + k + 1]
        end
    end
end

function launch_all(n_X, PerStep, Buffer_Up, Buffer_Dn, StartY, TotalY, n_B, n_Years, win, cosyear, win_year,
                    sampcorr, snow_address, d_imgNDVI, d_imgQA, d_img_NDVI, d_img_QA, d_ref, d_res, d_res_3,
                    d_res_vec_res1, d_vector_in, d_index, d_vector_out)
    rows = PerStep + Buffer_Up + Buffer_Dn
    JACC.parallel_for(range = Int(n_X) * Int(rows), f = short_to_float, threads = 256, shmem_size = 0, sync = false,
                      args = (d_imgNDVI, d_imgQA, n_X, rows, n_B, n_Years, d_img_NDVI, d_img_QA))
    JACC.parallel_for(range = Int(n_X) * Int(rows), f = generate_reference_a, threads = 256, shmem_size = 0, sync = false,
                      args = (cosyear, win_year, d_img_NDVI, d_img_QA, n_X, rows, n_B, n_Years, d_ref, d_res_3))
    JACC.parallel_for(range = Int(n_X) * Int(rows), f = generate_reference_b, threads = 256, shmem_size = 0, sync = false,
                      args = (cosyear, d_img_NDVI, d_img_QA, n_X, rows, n_B, n_Years, d_ref, d_res_3, d_res_vec_res1))
    fill!(d_res_3, 0.0f0)
    JACC.parallel_for(range = Int(n_X) * Int(PerStep), f = compute_d_res, threads = 256, shmem_size = 0, sync = false,
                      args = (d_img_NDVI, d_img_QA, d_ref, StartY, TotalY, Buffer_Up, n_X, rows, n_B, n_Years, win, d_res))
    JACC.parallel_for(range = Int(n_X) * Int(PerStep), f = stsg_filter, threads = 256, shmem_size = 0, sync = false,
                      args = (d_img_NDVI, d_img_QA, d_ref, StartY, TotalY, Buffer_Up, Buffer_Dn, n_X, PerStep, n_B,
                              n_Years, win, sampcorr, snow_address, d_vector_out, d_vector_in, d_res, d_res_3, d_index))
end

# Device buffers of one chunk (sizes as in the original).
function chunk_arrays(n_X, PerStep, Up, Dn, n_B, n_Years, win)
    rows = PerStep + Up + Dn
    WW = (2win + 1)^2
    n = rows * n_X * n_B * n_Years
    return (d_img_NDVI = JACC.zeros(Float32, n), d_img_QA = JACC.zeros(Float32, n),
            d_ref = JACC.zeros(Float32, rows * n_X * n_B),
            d_res = JACC.zeros(Float32, (PerStep + Dn) * n_X * WW * 4),
            d_res_vec_res1 = JACC.zeros(Int32, rows * n_X * n_B),
            d_vector_in = JACC.zeros(Float32, PerStep * n_X * n_B),
            d_res_3 = JACC.zeros(Float32, PerStep * n_X * WW * 3),
            d_index = JACC.zeros(Int32, PerStep * n_X * WW * 3))
end

function main(args)
    if length(args) != 1
        println("No parameter file!")
        exit(1)
    end
    if !isfile(args[1])
        println("Can't open parameter file!")
        exit(1)
    end
    Years = Int[]
    NDVI_path = Reliability_path = ""
    cosyear = sampcorr = 0.0f0
    win_year = win = snow_address = 0
    for line in eachline(args[1])
        (startswith(line, "//") || line == "") && continue
        par = filter(!isspace, line)
        key, val = occursin("=", par) ? split(par, "="; limit = 2) : (par, "")
        if key == "Years"
            Years = parse.(Int, split(val, ","))
        elseif key == "NDVI_path"
            NDVI_path = String(val)
        elseif key == "Reliability_path"
            Reliability_path = String(val)
        elseif key == "cosyear"
            cosyear = parse(Float32, val)
        elseif key == "win_year"
            win_year = parse(Int, val)
        elseif key == "win"
            win = parse(Int, val)
        elseif key == "sampcorr"
            sampcorr = parse(Float32, val)
        elseif key == "snow_address"
            snow_address = parse(Int, val)
        end
    end
    n_Years = length(Years)

    println("Device name:", JACC.backend)   # JACC exposes no device name
    totalGlobalMem = TOTAL_GLOBAL_MEM
    println("Device global memory used: ", totalGlobalMem ÷ 1024 ÷ 1024, " MB")

    NDVI = [tiff_open(NDVI_path * string(y), 16) for y in Years]
    QA = [tiff_open(Reliability_path * string(y), 8) for y in Years]
    n_X, n_Y, n_B = NDVI[1].W, NDVI[1].H, NDVI[1].B
    all(f -> (f.W, f.H, f.B) == (n_X, n_Y, n_B), [NDVI; QA]) || error("input rasters differ in size")
    n_B >= 3 || error("need at least 3 bands")

    println("Execution start ")
    WW = (2win + 1)^2
    PerYSize = n_X * n_B * (n_Years * 2 + n_Years + 2 * n_Years * 4 + 4 + 4 + n_Years * 4) + n_X * WW * (7 * 4 + 3 * 4)
    fixed = 2 * win * n_X * n_B * (n_Years * 2 + n_Years + 2 * n_Years * 4 + 4) + n_X * n_Y * n_B * n_Years * 4
    if totalGlobalMem <= fixed
        println("Size of vector_out is larger than total device global memory. Exit!")
        exit(1)
    end
    PerStep = (totalGlobalMem - fixed) ÷ PerYSize
    Loops = 1
    if PerStep < n_Y
        Loops = n_Y ÷ PerStep + 1
        PerStep = n_Y ÷ Loops + 1
    end

    I = Int32
    cy, sc = Float32(cosyear), Float32(sampcorr)

    # JIT warm-up on a one-pixel chunk (zeros)
    let a = chunk_arrays(1, 1, 0, 0, n_B, n_Years, win), nh = n_B * n_Years
        launch_all(I(1), I(1), I(0), I(0), I(0), I(1), I(n_B), I(n_Years), I(win), cy, I(win_year), sc,
                   I(snow_address), JACC.zeros(Int16, nh), JACC.zeros(UInt8, nh), a.d_img_NDVI, a.d_img_QA,
                   a.d_ref, a.d_res, a.d_res_3, a.d_res_vec_res1, a.d_vector_in, a.d_index, JACC.zeros(Float32, nh))
        JACC.synchronize()
    end

    d_vector_out = JACC.zeros(Float32, n_X * n_Y * n_B * n_Years)
    rowlen = win * n_X * WW * 4
    res = zeros(Float32, rowlen)
    last_Buffer_Dn = 0
    nrow = zeros(Int16, n_X * n_B)
    qrow = zeros(UInt8, n_X * n_B)

    @printf("Number of loops: %d\n", Loops)
    StartY = 0
    for i in 1:Loops
        StartY < n_Y || break
        println("Loop ", i)
        i == Loops && (PerStep = n_Y - StartY)
        Buffer_Dn = StartY + PerStep < n_Y - win ? win : n_Y - PerStep - StartY
        Buffer_Up = StartY >= win ? win : StartY
        rows = PerStep + Buffer_Up + Buffer_Dn

        img_NDVI = Vector{Int16}(undef, rows * n_X * n_B * n_Years)
        img_QA = Vector{UInt8}(undef, rows * n_X * n_B * n_Years)
        for y in 1:n_Years
            tiff_read!(img_NDVI, (y - 1) * rows * n_X * n_B, NDVI[y], StartY - Buffer_Up, rows, nrow)
            tiff_read!(img_QA, (y - 1) * rows * n_X * n_B, QA[y], StartY - Buffer_Up, rows, qrow)
        end
        d_imgNDVI = JACC.array(img_NDVI)
        d_imgQA = JACC.array(img_QA)
        a = chunk_arrays(n_X, PerStep, Buffer_Up, Buffer_Dn, n_B, n_Years, win)
        nres = last_Buffer_Dn * n_X * WW * 4
        nres > 0 && copyto!(a.d_res, 1, res, 1, nres)

        t = elapsed_ns() do
            launch_all(I(n_X), I(PerStep), I(Buffer_Up), I(Buffer_Dn), I(StartY), I(n_Y), I(n_B), I(n_Years),
                       I(win), cy, I(win_year), sc, I(snow_address), d_imgNDVI, d_imgQA, a.d_img_NDVI,
                       a.d_img_QA, a.d_ref, a.d_res, a.d_res_3, a.d_res_vec_res1, a.d_vector_in, a.d_index,
                       d_vector_out)
        end
        @printf("Total kernel time: %g s\n", Float32(t) * 1.0f-9)

        fill!(res, 0.0f0)
        nres = Buffer_Dn * n_X * WW * 4
        nres > 0 && copyto!(res, 1, a.d_res, (PerStep + Buffer_Dn - win) * n_X * WW * 4 + 1, nres)
        last_Buffer_Dn = Buffer_Dn

        finalize(d_imgNDVI); finalize(d_imgQA)
        foreach(finalize, a)
        StartY += PerStep
    end
    foreach(f -> close(f.io), [NDVI; QA])

    vector_out = Array(d_vector_out)
    finalize(d_vector_out)
    if haskey(ENV, "STSG_DUMP")   # verification only: raw Float32 output array
        write(ENV["STSG_DUMP"], vector_out)
    end

    cnt = 0
    s = 0.0
    for v in vector_out
        if v < 1.0f0 || v > 0.0f0   # every value but NaN
            s += v
            cnt += 1
        end
    end
    @printf("Checksum: %g %d %g\n", s, cnt, s / cnt)
end

main(ARGS)
