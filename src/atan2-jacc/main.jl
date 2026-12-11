# atan2: polynomial approximations of atan2 with float, int and short outputs.
# Ported from atan2-cuda. Usage: julia --project=../jacc-common main.jl <number of coordinates> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The kernel and the reference share these helpers. `M(a, b, c)` is `a * b + c`:
# the kernels pass `muladd`, where nvcc contracts into FMA; the reference does not.
plainmad(a, b, c) = a * b + c

f(c) = Float32(c)  # C's float(double literal)

# Horner bodies without the leading `x *`; Pf<15> has a double-precision add as the original.
@inline Pf(::Val{3}, z, M)  = M(z, f(0x3.1238p-4), f(-0xf.8eed2p-4))
@inline Pf(::Val{5}, z, M)  = M(z, M(z, f(-0x1.44f924p-4), f(0x4.9e79dp-4)), f(-0xf.ecfc8p-4))
@inline Pf(::Val{7}, z, M)  = M(z, M(z, M(z, f(0x9.fb05p-8), f(-0x2.571968p-4)), f(0x5.23886p-4)), f(-0xf.fcc7ap-4))
@inline Pf(::Val{9}, z, M)  = M(z, M(z, M(z, M(z, f(-0x5.56245p-8), f(0x1.5cce54p-4)), f(-0x2.e1efe8p-4)),
                                     f(0x5.48ee1p-4)), f(-0xf.ff73ep-4))
@inline Pf(::Val{11}, z, M) = M(z, M(z, M(z, M(z, M(z, f(0x3.000eap-8), f(-0xd.7a64ap-8)), f(0x1.dce3bcp-4)),
                                          f(-0x3.18bea8p-4)), f(0x5.526c8p-4)), f(-0xf.ffe82p-4))
@inline Pf(::Val{13}, z, M) = M(z, M(z, M(z, M(z, M(z, M(z, f(-0x1.be0bc4p-8), f(0x8.99028p-8)), f(-0x1.46081p-4)),
                                               f(0x2.1df79p-4)), f(-0x3.2b4df8p-4)), f(0x5.54adp-4)), f(-0xf.fffbep-4))
@inline function Pf(::Val{15}, z, M)
    inner = M(z, M(z, M(z, M(z, M(z, f(0x1.0875dcp-8), f(-0x5.93d5p-8)), f(0xe.484d6p-8)), f(-0x1.8a880cp-4)),
                    f(0x2.39826p-4)), f(-0x3.30f728p-4))
    return M(z, Float32(0x5.552f9p-4 + Float64(z * inner)), f(-0xf.ffff4p-4))
end

@inline Pi(::Val{3}, z, M)  = M(z, 131209024.0f0, -664694912.0f0)
@inline Pi(::Val{5}, z, M)  = M(z, M(z, -54233256.0f0, 197338400.0f0), -680392064.0f0)
@inline Pi(::Val{7}, z, M)  = M(z, M(z, M(z, 26649684.0f0, -99981040.0f0), 219543904.0f0), -683027840.0f0)
@inline Pi(::Val{9}, z, M)  = M(z, M(z, M(z, M(z, -14249276.0f0, 58210592.0f0), -123151184.0f0), 225785056.0f0),
                                -683473920.0f0)
@inline Pi(::Val{11}, z, M) = M(z, M(z, M(z, M(z, M(z, 8010488.0f0, -35987016.0f0), 79584144.0f0), -132297008.0f0),
                                     227369312.0f0), -683549696.0f0)
@inline Pi(::Val{13}, z, M) = M(z, M(z, M(z, M(z, M(z, M(z, -4657049.0f0, 22973256.0f0), -54431464.0f0), 90460848.0f0),
                                          -135400128.0f0), 227746080.0f0), -683562624.0f0)
@inline Pi(::Val{15}, z, M) = Pi(Val(13), z, M)  # identical coefficients in the original

@inline Ps(::Val{3}, z, M) = M(z, 2002.0908203125f0, -10142.439453125f0)
@inline Ps(::Val{5}, z, M) = M(z, M(z, -827.538330078125f0, 3011.1513671875f0), -10381.9609375f0)
@inline Ps(::Val{7}, z, M) = M(z, M(z, M(z, 406.64190673828125f0, -1525.589599609375f0), 3349.97412109375f0),
                               -10422.177734375f0)
@inline Ps(::Val{9}, z, M) = M(z, M(z, M(z, M(z, -217.42669677734375f0, 888.22314453125f0), -1879.137939453125f0),
                                    3445.20654296875f0), -10428.984375f0)

@inline function ratio(y::Float32, x::Float32)
    r = (abs(x) - abs(y)) / (abs(x) + abs(y))
    return x < 0 ? -r : r
end

const pi4f = Float32(3.1415926535897932384626434 / 4)
const pi34f = Float32(3.1415926535897932384626434 * 3 / 4)

@inline function unsafe_atan2f(D, y::Float32, x::Float32, M)
    r = ratio(y, x)
    angle = x >= 0 ? pi4f : pi34f
    angle = M(r, Pf(D, r * r, M), angle)  # angle += x * (...)
    return y < 0 ? -angle : angle
end
@inline safe_atan2f(D, y, x, M) = unsafe_atan2f(D, y, ((y == 0.0f0) & (x == 0.0f0)) ? 0.2f0 : x, M)

const pi4 = Int32(2147483648 ÷ 4)
const pi34 = Int32(3 * 2147483648 ÷ 4)

@inline function unsafe_atan2i(D, y::Float32, x::Float32, M)
    r = ratio(y, x)
    angle = x >= 0 ? pi4 : pi34
    angle += unsafe_trunc(Int32, r * Pi(D, r * r, M))
    return y < 0 ? -angle : angle
end

const pi4s = Int16(32768 ÷ 4)
const pi34s = Int16(3 * 32768 ÷ 4)

@inline function unsafe_atan2s(D, y::Float32, x::Float32, M)
    r = ratio(y, x)
    angle = x >= 0 ? pi4s : pi34s
    angle += unsafe_trunc(Int32, r * Ps(D, r * r, M)) % Int16
    return y < 0 ? -angle : angle
end

@inline atan_f(vy, vx, M) =
    safe_atan2f(Val(3), vy, vx, M) + safe_atan2f(Val(5), vy, vx, M) + safe_atan2f(Val(7), vy, vx, M) +
    safe_atan2f(Val(9), vy, vx, M) + safe_atan2f(Val(11), vy, vx, M) + safe_atan2f(Val(13), vy, vx, M) +
    safe_atan2f(Val(15), vy, vx, M)
# int and short sums wrap as in the CUDA binary (int overflow; short via int, truncated)
@inline atan_i(vy, vx, M) =
    unsafe_atan2i(Val(3), vy, vx, M) + unsafe_atan2i(Val(5), vy, vx, M) + unsafe_atan2i(Val(7), vy, vx, M) +
    unsafe_atan2i(Val(9), vy, vx, M) + unsafe_atan2i(Val(11), vy, vx, M) + unsafe_atan2i(Val(13), vy, vx, M) +
    unsafe_atan2i(Val(15), vy, vx, M)
@inline atan_s(vy, vx, M) =
    unsafe_atan2s(Val(3), vy, vx, M) + unsafe_atan2s(Val(5), vy, vx, M) + unsafe_atan2s(Val(7), vy, vx, M) +
    unsafe_atan2s(Val(9), vy, vx, M)

# the kernels' x is the host y array and vice versa, as in the original's launch
@inline compute_f(i, x, y, r) = (@inbounds r[i] = atan_f(y[i], x[i], muladd); nothing)
@inline compute_i(i, x, y, r) = (@inbounds r[i] = atan_i(y[i], x[i], muladd); nothing)
@inline compute_s(i, x, y, r) = (@inbounds r[i] = atan_s(y[i], x[i], muladd); nothing)

function reference!(op, x, y, r)
    for i in eachindex(r)
        r[i] = op(y[i], x[i], plainmad)
    end
end

function timed(kernel, n, repeat, dy, dx, d)
    JACC.parallel_for(range = n, f = kernel, args = (dy, dx, d), threads = 256, sync = false, shmem_size = 0)
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = n, f = kernel, args = (dy, dx, d), threads = 256, sync = false, shmem_size = 0)
        end
    end
    @printf("Average execution time: %f (us)\n", (t * 1.0f-3) / repeat)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of coordinates> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int32, args[1])
    repeat = parse(Int32, args[2])

    x = Vector{Float32}(undef, n)
    y = Vector{Float32}(undef, n)
    hf = Vector{Float32}(undef, n)
    # zeros: the f32 check reads ri/hi before they are written (uninitialised malloc in the original)
    hi = zeros(Int32, n)
    hs = Vector{Int16}(undef, n)
    rf = Vector{Float32}(undef, n)
    ri = zeros(Int32, n)
    rs = Vector{Int16}(undef, n)

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for i in 1:n
        x[i] = Float32(crand(g)) / rmax + 1.57f0
        y[i] = Float32(crand(g)) / rmax + 1.57f0
    end

    dx = JACC.array(x)
    dy = JACC.array(y)
    df = JACC.array(Float32, Int(n))
    di = JACC.array(Int32, Int(n))
    ds = JACC.array(Int16, Int(n))

    sq(d) = d * d  # Int32 multiply, wraps as C int
    @printf("\n======== output type is f32 ========\n")
    timed(compute_f, n, repeat, dy, dx, df)
    copyto!(hf, df)
    reference!(atan_f, y, x, rf)
    error = 0.0f0
    for i in 1:n
        if abs(rf[i] - hf[i]) > 1.0f-3
            error += Float32(sq(ri[i] - hi[i]))
        end
    end
    @printf("RMSE: %f\n", sqrt(error / Float32(n)))

    @printf("\n======== output type is i32 ========\n")
    timed(compute_i, n, repeat, dy, dx, di)
    copyto!(hi, di)
    reference!(atan_i, y, x, ri)
    error = 0.0f0
    for i in 1:n
        if abs(ri[i] - hi[i]) > 0
            error += Float32(sq(ri[i] - hi[i]))
        end
    end
    @printf("RMSE: %f\n", sqrt(error / Float32(n)))

    @printf("\n======== output type is i16 ========\n")
    timed(compute_s, n, repeat, dy, dx, ds)
    copyto!(hs, ds)
    error = 0.0f0
    reference!(atan_s, y, x, rs)
    for i in 1:n
        d = Int32(rs[i]) - Int32(hs[i])
        if abs(d) > 0
            error += Float32(sq(d))
        end
    end
    @printf("RMSE: %f\n", sqrt(error / Float32(n)))
end

main(ARGS)
