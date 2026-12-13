# Shared helpers for the Julia + JACC.jl ports (src/<name>-jacc).
# Usage in a port: include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
module HeCBenchJACC

import JACC

export CRand, srand!, crand, MT19937, MinStdRand0, uniform_float, uniform_int, NormalFloat, elapsed_ns,
       SharedZeros, shared_inline

const RAND_MAX = Int32(2147483647)

# glibc-compatible srand()/rand() (TYPE_3 additive feedback generator), so a
# port draws the same inputs as the C/C++ benchmark it mirrors.
mutable struct CRand
    r::Vector{Int32}  # ring buffer of the last 34 values
    k::Int            # index of the oldest value in r
end

function srand!(g::CRand, seed::Integer)
    s = seed % UInt32
    r = Vector{Int32}(undef, 344)
    r[1] = reinterpret(Int32, s == 0 ? UInt32(1) : s)
    for i in 2:31
        # 16807 * r mod (2^31 - 1), computed as glibc does (Schrage's method)
        hi, lo = divrem(Int64(r[i-1]), 127773)
        w = 16807 * lo - 2836 * hi
        r[i] = Int32(w < 0 ? w + 2147483647 : w)
    end
    for i in 32:34
        r[i] = r[i-31]
    end
    for i in 35:344
        r[i] = r[i-31] + r[i-3]  # wraps like the uint32 arithmetic in glibc
    end
    g.r = r[311:344]
    g.k = 1
    return g
end

CRand(seed::Integer = 1) = srand!(CRand(Int32[], 0), seed)

function crand(g::CRand)
    r, k = g.r, g.k
    # new value = r[i-31] + r[i-3]; with 34 slots those are offsets 3 and 31 from the oldest
    @inbounds v = r[mod1(k + 3, 34)] + r[mod1(k + 31, 34)]
    @inbounds r[k] = v
    g.k = k == 34 ? 1 : k + 1
    return Int32(reinterpret(UInt32, v) >> 1)
end

# std::mt19937 (32-bit Mersenne Twister), bit-compatible with C++.
mutable struct MT19937
    mt::Vector{UInt32}
    idx::Int
end

function MT19937(seed::Integer = 5489)
    mt = Vector{UInt32}(undef, 624)
    mt[1] = seed % UInt32
    for i in 2:624
        p = mt[i-1]
        mt[i] = UInt32(1812433253) * (p ⊻ (p >> 30)) + UInt32(i - 1)
    end
    return MT19937(mt, 625)
end

function (g::MT19937)()
    mt = g.mt
    if g.idx > 624
        # same recurrence as mod1 indexing, split so indices need no wraparound
        @inbounds for i in 1:227
            y = (mt[i] & 0x80000000) | (mt[i+1] & 0x7fffffff)
            v = mt[i+397] ⊻ (y >> 1)
            mt[i] = isodd(y) ? v ⊻ 0x9908b0df : v
        end
        @inbounds for i in 228:623
            y = (mt[i] & 0x80000000) | (mt[i+1] & 0x7fffffff)
            v = mt[i-227] ⊻ (y >> 1)
            mt[i] = isodd(y) ? v ⊻ 0x9908b0df : v
        end
        @inbounds begin
            y = (mt[624] & 0x80000000) | (mt[1] & 0x7fffffff)
            v = mt[397] ⊻ (y >> 1)
            mt[624] = isodd(y) ? v ⊻ 0x9908b0df : v
        end
        g.idx = 1
    end
    y = mt[g.idx]
    g.idx += 1
    y ⊻= y >> 11
    y ⊻= (y << 7) & 0x9d2c5680
    y ⊻= (y << 15) & 0xefc60000
    return y ⊻ (y >> 18)
end

# libstdc++ std::uniform_real_distribution<float>(a, b) driven by std::mt19937.
function uniform_float(g::MT19937, a::Float32, b::Float32)
    u = Float32(g()) / 4.2949673f9  # generate_canonical<float, 24>
    u >= 1.0f0 && (u = prevfloat(1.0f0))
    return (b - a) * u + a
end

# std::minstd_rand0, which is std::default_random_engine in libstdc++.
mutable struct MinStdRand0
    x::UInt32
end
MinStdRand0(seed::Integer = 1) = MinStdRand0(seed % 2147483647 == 0 ? UInt32(1) : UInt32(seed % 2147483647))
(g::MinStdRand0)() = (g.x = UInt32((UInt64(g.x) * 16807) % 2147483647); g.x)

# std::uniform_real_distribution<float>(a, b) driven by std::minstd_rand0
function uniform_float(g::MinStdRand0, a::Float32, b::Float32)
    u = Float32(g() - UInt32(1)) / 2.147483646f9  # generate_canonical<float, 24>: one draw
    u >= 1.0f0 && (u = prevfloat(1.0f0))
    return (b - a) * u + a
end

# std::uniform_int_distribution<int>(a, b), libstdc++ (GCC >= 11).
# 32-bit engines (mt19937): Lemire's nearly divisionless method.
function uniform_int(g::MT19937, a::Integer, b::Integer)
    range = UInt32(b - a + 1)
    product = UInt64(g()) * range
    low = product % UInt32
    if low < range
        threshold = (-range) % range
        while low < threshold
            product = UInt64(g()) * range
            low = product % UInt32
        end
    end
    return Int32(a + Int64(product >> 32))
end
# Engines with a smaller range (minstd_rand0: 1 .. 2^31-2): downscaling by rejection.
function uniform_int(g::MinStdRand0, a::Integer, b::Integer)
    urngrange = UInt64(2147483646 - 1)
    urange = UInt64(b - a)
    @assert urange <= urngrange "range wider than the engine (upscaling not implemented)"
    if urange == urngrange
        return Int32(a + Int64(g() - 1))
    end
    uerange = urange + 1
    scaling = urngrange ÷ uerange
    past = uerange * scaling
    ret = UInt64(g() - 1)
    while ret >= past
        ret = UInt64(g() - 1)
    end
    return Int32(a + Int64(ret ÷ scaling))
end

# std::normal_distribution<float> (libstdc++: Marsaglia polar method, second
# value of each pair cached). Call as d(g) or d(g, mean, stddev) with an engine
# that has a uniform_float method. Host only: glibc logf keeps it bit-exact.
mutable struct NormalFloat
    saved::Float32
    available::Bool
end
NormalFloat() = NormalFloat(0.0f0, false)

function (d::NormalFloat)(g, mean::Float32 = 0.0f0, stddev::Float32 = 1.0f0)
    if d.available
        d.available = false
        ret = d.saved
    else
        local x::Float32, y::Float32, r2::Float32
        while true
            x = Float32(2.0 * uniform_float(g, 0.0f0, 1.0f0) - 1.0)
            y = Float32(2.0 * uniform_float(g, 0.0f0, 1.0f0) - 1.0)
            r2 = x * x + y * y
            (r2 > 1.0f0 || r2 == 0.0f0) || break
        end
        mult = sqrt(-2.0f0 * ccall((:logf, "libm.so.6"), Float32, (Float32,), r2) / r2)
        d.saved = x * mult
        d.available = true
        ret = y * mult
    end
    return ret * stddev + mean
end

# Wall time of `f()` in nanoseconds, measured after the device is idle.
function elapsed_ns(f)
    JACC.synchronize()
    t = time_ns()
    f()
    JACC.synchronize()
    return time_ns() - t
end

# Template for JACC.shared(tmpl) when the block's buffer is written before it
# is read, or only zeroed: an isbits vector of N zeros that reads no memory
# (a JACC.zeros device template costs a global load per element per block).
struct SharedZeros{T,N} <: AbstractVector{T} end
Base.size(::SharedZeros{T,N}) where {T,N} = (N,)
Base.@propagate_inbounds Base.getindex(::SharedZeros{T}, i::Int) where {T} = zero(T)

# JACC.shared(x) forwards to JACC.shared(backend, x) without inlining it: a real call per work
# item that spills the 32-byte shared-array descriptor to local memory (matrixT 3x, softmax-fused
# 1.9x). Calling the 2-argument form with a call-site @inline removes both.
@inline shared_inline(tmpl) = @inline JACC.shared(JACC.default_backend_type(), tmpl)

end # module
