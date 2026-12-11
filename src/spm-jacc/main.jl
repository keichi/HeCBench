# spm: rigid transformation and trilinear interpolation of two volumes (joint histogram input).
# Ported from spm-cuda. Usage: julia --project=../jacc-common main.jl <dimension> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# 97 random values (double literals rounded to float, as in the original)
const RAN = Float32.((
    0.656619,0.891183,0.488144,0.992646,0.373326,0.531378,0.181316,0.501944,0.422195,
    0.660427,0.673653,0.95733,0.191866,0.111216,0.565054,0.969166,0.0237439,0.870216,
    0.0268766,0.519529,0.192291,0.715689,0.250673,0.933865,0.137189,0.521622,0.895202,
    0.942387,0.335083,0.437364,0.471156,0.14931,0.135864,0.532498,0.725789,0.398703,
    0.358419,0.285279,0.868635,0.626413,0.241172,0.978082,0.640501,0.229849,0.681335,
    0.665823,0.134718,0.0224933,0.262199,0.116515,0.0693182,0.85293,0.180331,0.0324186,
    0.733926,0.536517,0.27603,0.368458,0.0128863,0.889206,0.866021,0.254247,0.569481,
    0.159265,0.594364,0.3311,0.658613,0.863634,0.567623,0.980481,0.791832,0.152594,
    0.833027,0.191863,0.638987,0.669,0.772088,0.379818,0.441585,0.48306,0.608106,
    0.175996,0.00202556,0.790224,0.513609,0.213229,0.10345,0.157337,0.407515,0.407757,
    0.0526927,0.941815,0.149972,0.384374,0.311059,0.168534,0.896648))

# a * b + c: muladd in the kernel (nvcc contracts to fma), plain in the host reference
plain_mad(a, b, c) = a * b + c

@inline srem32(a::Int32, b::Int32) = Core.Intrinsics.srem_int(a, b)

# trilinear interpolation; d = (dx, dy, dz)
@inline function interp(mad, d::NTuple{3, Int32}, f, x::Float32, y::Float32, z::Float32)
    dX, dY = d[1], d[2]
    ix = unsafe_trunc(Int32, floor(x)); dx1 = x - Float32(ix); dx2 = 1.0f0 - dx1
    iy = unsafe_trunc(Int32, floor(y)); dy1 = y - Float32(iy); dy2 = 1.0f0 - dy1
    iz = unsafe_trunc(Int32, floor(z)); dz1 = z - Float32(iz); dz2 = 1.0f0 - dz1

    ff = ix - Int32(1) + dX * (iy - Int32(1) + dY * (iz - Int32(1))) + Int32(1)  # 1-based
    @inbounds begin
        k222 = Float32(f[ff]);      k122 = Float32(f[ff + Int32(1)])
        k212 = Float32(f[ff + dX]); k112 = Float32(f[ff + dX + Int32(1)])
        ff += dX * dY
        k221 = Float32(f[ff]);      k121 = Float32(f[ff + Int32(1)])
        k211 = Float32(f[ff + dX]); k111 = Float32(f[ff + dX + Int32(1)])
    end
    vf = mad(mad(mad(k222, dx2, k122 * dx1), dy2, mad(k212, dx2, k112 * dx1) * dy1), dz2,
             mad(mad(k221, dx2, k121 * dx1), dy2, mad(k211, dx2, k111 * dx1) * dy1) * dz1)
    return vf
end

# one iteration i (0-based) of the original's loop
@inline function spm_point(mad, i::Int32, M, g, f, dg, df, ivf, ivg, thr)
    x_datasize = dg[1] - Int32(2)
    y_datasize = dg[2] - Int32(2)

    xx_temp = Float32(srem32(i, x_datasize)) + 1.0f0
    yy_temp = Float32(srem32(unsafe_trunc(Int32, floor(Float32(i) / Float32(x_datasize))), y_datasize)) + 1.0f0
    zz_temp = floor(Float32(i) / Float32(x_datasize)) / Float32(y_datasize) + 1.0f0

    r = RAN[srem32(i, Int32(97)) + 1]
    rx = xx_temp + r
    ry = yy_temp + r
    rz = zz_temp + r

    @inbounds begin
        xp = mad(M[9], rz, mad(M[5], ry, M[1] * rx)) + M[13]
        yp = mad(M[10], rz, mad(M[6], ry, M[2] * rx)) + M[14]
        zp = mad(M[11], rz, mad(M[7], ry, M[3] * rx)) + M[15]
    end

    if zp >= 1.0f0 && zp < df[3] && yp >= 1.0f0 && yp < df[2] && xp >= 1.0f0 && xp < df[1]
        @inbounds ivf[i + 1] = unsafe_trunc(Int32, floor(interp(mad, df, f, xp, yp, zp) + 0.5f0)) % UInt8
        @inbounds ivg[i + 1] = unsafe_trunc(Int32, floor(interp(mad, dg, g, rx, ry, rz) + 0.5f0)) % UInt8
        @inbounds thr[i + 1] = true
    else
        @inbounds ivf[i + 1] = 0x00
        @inbounds ivg[i + 1] = 0x00
        @inbounds thr[i + 1] = false
    end
    return nothing
end

# The original's grid-stride loop becomes one work item per point.
@inline spm_kernel(i, M, g, f, dg, df, ivf, ivg, thr) =
    spm_point(muladd, (i - 1) % Int32, M, g, f, dg, df, ivf, ivg, thr)

function spm_reference(M, data_size, g, f, dg, df, ivf, ivg, thr)
    for i in Int32(0):Int32(data_size - 1)
        spm_point(plain_mad, i, M, g, f, dg, df, ivf, ivg, thr)
    end
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <dimension> <repeat>")
        exit(1)
    end
    v = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    g_vol = (v, v, v)
    f_vol = (v, v, v)

    data_size = (Int(v) + 1) * (Int(v) + 1) * (Int(v) + 5)
    vol_size = Int(v) * Int(v) * Int(v)

    hist_d = zeros(Int32, 65536)
    hist_h = zeros(Int32, 65536)

    ivf_h = Vector{UInt8}(undef, vol_size)
    ivg_h = Vector{UInt8}(undef, vol_size)
    data_threshold_h = Vector{Bool}(undef, vol_size)

    rng = CRand(123)
    M_h = [Float32(crand(rng)) / Float32(HeCBenchJACC.RAND_MAX) for _ in 1:16]
    d_M = JACC.array(M_h)

    g_h = Vector{UInt8}(undef, data_size)
    f_h = Vector{UInt8}(undef, data_size)
    for i in 1:data_size
        g_h[i] = (crand(rng) % 256) % UInt8
        f_h[i] = (crand(rng) % 256) % UInt8
    end
    d_g = JACC.array(g_h)
    d_f = JACC.array(f_h)

    d_ivf = JACC.array(UInt8, vol_size)
    d_ivg = JACC.array(UInt8, vol_size)
    d_thr = JACC.array(Bool, vol_size)

    launch() = JACC.parallel_for(range = vol_size, f = spm_kernel,
                                 args = (d_M, d_g, d_f, g_vol, f_vol, d_ivf, d_ivg, d_thr),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (Float32(t) * 1.0f-6) / repeat)

    copyto!(ivf_h, d_ivf)
    copyto!(ivg_h, d_ivg)
    copyto!(data_threshold_h, d_thr)

    count = 0
    for i in 1:vol_size
        if data_threshold_h[i]
            hist_d[ivf_h[i] + ivg_h[i] * 256 + 1] += 1
            count += 1
        end
    end
    @printf("Device count: %d\n", count)

    count = 0
    spm_reference(M_h, vol_size, g_h, f_h, g_vol, f_vol, ivf_h, ivg_h, data_threshold_h)
    for i in 1:vol_size
        if data_threshold_h[i]
            hist_h[ivf_h[i] + ivg_h[i] * 256 + 1] += 1
            count += 1
        end
    end
    @printf("Host count: %d\n", count)

    max_diff = 0
    for i in 1:65536
        if hist_h[i] != hist_d[i]
            max_diff = max(max_diff, abs(hist_h[i] - hist_d[i]))
        end
    end
    @printf("Maximum difference %d\n", max_diff)
    return 0
end

main(ARGS)
