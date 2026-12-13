import JACC
JACC.@init_backend
using Printf
using Random
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Warp-wide bitonic/merge sort of up to 128 floats (Facebook's WarpBitonicSort):
# one JACC block of 32 work items is the warp; each warp shuffle is a store to
# shared memory, a barrier, a load and a barrier (a two-slot ring with a Ref
# parity counter, one barrier per shuffle, was 10x slower: the Ref was allocated).

const WARP_SIZE = Int32(32)
const HALF_WARP_SIZE = Int32(16)
const SHMEM_WORDS = 2 * 32          # UInt32 words: key + value per lane

# Shuffle state of one work item: lane and shared buffer.
struct Warp{S}
    lane::Int32
    sh::S
end

@inline putw(sh, base, lane, x::Float32) = (@inbounds sh[base + lane + 1] = reinterpret(UInt32, x); nothing)
@inline function putw(sh, base, lane, x::Tuple{Float32,Int32})
    @inbounds sh[base + lane + 1] = reinterpret(UInt32, x[1])
    @inbounds sh[base + 32 + lane + 1] = reinterpret(UInt32, x[2])
    nothing
end
@inline getw(sh, base, lane, ::Float32) = @inbounds reinterpret(Float32, sh[base + lane + 1])
@inline getw(sh, base, lane, ::Tuple{Float32,Int32}) =
    @inbounds (reinterpret(Float32, sh[base + lane + 1]), reinterpret(Int32, sh[base + 32 + lane + 1]))

# __shfl_sync(x, src) with every lane participating
@inline function shfl(w::Warp, x, src::Int32)
    putw(w.sh, Int32(0), w.lane, x)
    JACC.sync_workgroup()
    y = getw(w.sh, Int32(0), src, x)
    JACC.sync_workgroup()
    return y
end
@inline shfl_xor(w::Warp, x, mask) = shfl(w, x, w.lane ⊻ Int32(mask))
@inline shfl_up(w::Warp, x, d) = shfl(w, x, w.lane >= d ? w.lane - Int32(d) : w.lane)
@inline shfl_down(w::Warp, x, d) = shfl(w, x, w.lane + d < WARP_SIZE ? w.lane + Int32(d) : w.lane)

struct GreaterKey end    # GreaterThan<float>
struct GreaterPair end   # GreaterThan<Pair<float, int>>
@inline compare(::GreaterKey, l::Float32, r::Float32) = l > r
@inline compare(::GreaterPair, l, r) = (l[1] > r[1]) || ((l[1] == r[1]) && (l[2] > r[2]))

@inline getBit(val::Int32, pos) = (val >> pos) & Int32(1)

@inline function shflSwap(w, cmp, x, mask, dir)
    y = shfl_xor(w, x, mask)
    return Int32(compare(cmp, x, y)) == dir ? y : x
end

@inline function warpBitonicSort(w, cmp, val)
    l = w.lane
    # 2
    val = shflSwap(w, cmp, val, 0x01, getBit(l, 1) ⊻ getBit(l, 0))
    # 4
    val = shflSwap(w, cmp, val, 0x02, getBit(l, 2) ⊻ getBit(l, 1))
    val = shflSwap(w, cmp, val, 0x01, getBit(l, 2) ⊻ getBit(l, 0))
    # 8
    val = shflSwap(w, cmp, val, 0x04, getBit(l, 3) ⊻ getBit(l, 2))
    val = shflSwap(w, cmp, val, 0x02, getBit(l, 3) ⊻ getBit(l, 1))
    val = shflSwap(w, cmp, val, 0x01, getBit(l, 3) ⊻ getBit(l, 0))
    # 16
    val = shflSwap(w, cmp, val, 0x08, getBit(l, 4) ⊻ getBit(l, 3))
    val = shflSwap(w, cmp, val, 0x04, getBit(l, 4) ⊻ getBit(l, 2))
    val = shflSwap(w, cmp, val, 0x02, getBit(l, 4) ⊻ getBit(l, 1))
    val = shflSwap(w, cmp, val, 0x01, getBit(l, 4) ⊻ getBit(l, 0))
    # 32
    val = shflSwap(w, cmp, val, 0x10, getBit(l, 4))
    val = shflSwap(w, cmp, val, 0x08, getBit(l, 3))
    val = shflSwap(w, cmp, val, 0x04, getBit(l, 2))
    val = shflSwap(w, cmp, val, 0x02, getBit(l, 1))
    val = shflSwap(w, cmp, val, 0x01, getBit(l, 0))
    return val
end

# RegisterIndexUtils get/set with a dynamic 0-based index
@inline function rget(t::NTuple{N}, idx::Int32) where {N}
    r = t[1]
    for j in 2:N
        r = ifelse(idx == Int32(j - 1), t[j], r)
    end
    return r
end
@inline rset(t::NTuple{N}, idx::Int32, v) where {N} = ntuple(j -> ifelse(idx == Int32(j - 1), v, t[j]), Val(N))

@inline function getMulti(w, arr, index::Int32, val)
    bucket = index ÷ WARP_SIZE
    halfWarp = (index ÷ HALF_WARP_SIZE) & Int32(1)
    load = rget(arr, bucket)
    shift = shfl_down(w, load, HALF_WARP_SIZE)
    load = halfWarp != 0 ? shift : load
    return w.lane < HALF_WARP_SIZE ? load : val
end

@inline function scatterHalfWarp(w, arr, index::Int32, val)
    bucket = index ÷ WARP_SIZE
    halfWarp = (index ÷ HALF_WARP_SIZE) & Int32(1)
    shift = shfl_up(w, val, HALF_WARP_SIZE)
    val = halfWarp != 0 ? shift : val
    if (w.lane & (halfWarp << 4)) == (halfWarp << 4)
        arr = rset(arr, bucket, val)
    end
    return arr
end

@inline function broadcast_reg(w, arr, index::Int32)
    lane = index & (WARP_SIZE - Int32(1))
    bucket = index ÷ WARP_SIZE
    return shfl(w, rget(arr, bucket), lane)
end

# warpMergeMN: merge warp-held sorted a[M] and b[N] into dst[M + N]
@inline function warpMergeMN(w, cmp, a::NTuple{M,T}, b::NTuple{N,T}) where {M,N,T}
    laneId = w.lane
    dst = ntuple(_ -> a[1], Val(M + N))
    val = shfl_up(w, b[1], HALF_WARP_SIZE)
    val = laneId < HALF_WARP_SIZE ? a[1] : val
    aIndex = HALF_WARP_SIZE
    bIndex = HALF_WARP_SIZE
    dstIndex = Int32(0)
    while true
        val = warpBitonicSort(w, cmp, val)
        if dstIndex < Int32((M + N) * 32 - 32)
            dst = scatterHalfWarp(w, dst, dstIndex, val)
            dstIndex += HALF_WARP_SIZE
        else
            dst = Base.setindex(dst, val, M + N)
            break
        end
        if aIndex == Int32(32 * M)
            val = getMulti(w, b, bIndex, val)
            bIndex += HALF_WARP_SIZE
        elseif bIndex == Int32(32 * N)
            val = getMulti(w, a, aIndex, val)
            aIndex += HALF_WARP_SIZE
        else
            compA = broadcast_reg(w, a, aIndex - Int32(1))
            compB = broadcast_reg(w, b, bIndex - Int32(1))
            if compare(cmp, compA, compB)
                val = getMulti(w, a, aIndex, val)
                aIndex += HALF_WARP_SIZE
            else
                val = getMulti(w, b, bIndex, val)
                bIndex += HALF_WARP_SIZE
            end
        end
    end
    return dst
end

# Merge<T, Comparator, N>::splitAndMerge
@inline splitAndMerge(w, cmp, x::NTuple{1}) = x
@inline splitAndMerge(w, cmp, x::NTuple{2}) =
    warpMergeMN(w, cmp, splitAndMerge(w, cmp, (x[1],)), splitAndMerge(w, cmp, (x[2],)))
@inline splitAndMerge(w, cmp, x::NTuple{3}) =
    warpMergeMN(w, cmp, splitAndMerge(w, cmp, (x[1],)), splitAndMerge(w, cmp, (x[2], x[3])))
@inline splitAndMerge(w, cmp, x::NTuple{4}) =
    warpMergeMN(w, cmp, splitAndMerge(w, cmp, (x[1], x[2])), splitAndMerge(w, cmp, (x[3], x[4])))

@inline function warpSortRegisters(w, cmp, a::NTuple{N}) where {N}
    s = ntuple(i -> warpBitonicSort(w, cmp, a[i]), Val(N))
    return splitAndMerge(w, cmp, s)
end

# WarpRegister(Pair)LoaderUtils load: pad with minPossible
@inline loadval(key, o, n, ::Nothing) = o < n ? (@inbounds key[o + 1]) : -Inf32
@inline loadval(key, o, n, indices) = o < n ? ((@inbounds key[o + 1]), o) : (-Inf32, typemin(Int32))
@inline storeval(out, ::Nothing, o, s::Float32) = (@inbounds out[o + 1] = s; nothing)
@inline function storeval(out, indices, o, s)
    @inbounds out[o + 1] = s[1]
    @inbounds indices[o + 1] = s[2]
    nothing
end

@inline function sort_n(w, cmp, key, out, indices, n::Int32, ::Val{N}) where {N}
    lane = w.lane
    val = ntuple(i -> loadval(key, lane + Int32(i - 1) * WARP_SIZE, n, indices), Val(N))
    sorted = warpSortRegisters(w, cmp, val)
    for i in 1:N
        o = lane + Int32(i - 1) * WARP_SIZE
        if o < n
            storeval(out, indices, o, sorted[i])
        end
    end
end

function sort_kernel(i, key, out, indices, n::Int32, cmp, tmpl)
    sh = shared_inline(tmpl)
    w = Warp(Int32(i - 1), sh)
    if n <= WARP_SIZE
        sort_n(w, cmp, key, out, indices, n, Val(1))
    elseif n <= 2 * WARP_SIZE
        sort_n(w, cmp, key, out, indices, n, Val(2))
    elseif n <= 3 * WARP_SIZE
        sort_n(w, cmp, key, out, indices, n, Val(3))
    elseif n <= 4 * WARP_SIZE
        sort_n(w, cmp, key, out, indices, n, Val(4))
    end
    return nothing
end

const TMPL = SharedZeros{UInt32,SHMEM_WORDS}()

function launch_sort(dkey, dout, dind, n, cmp)
    JACC.parallel_for(range = 32, threads = 32, f = sort_kernel,
                      args = (dkey, dout, dind, Int32(n), cmp, TMPL),
                      sync = false, shmem_size = SHMEM_WORDS * sizeof(UInt32))
end

function gpu_sort(data::Vector{Float32}, time::Base.RefValue{Float64})
    n = length(data)
    dkey = JACC.array(data)
    dout = JACC.zeros(Float32, n)
    time[] += elapsed_ns(() -> launch_sort(dkey, dout, nothing, n, GreaterKey()))
    return Array(dout)
end

function gpu_sort_indices(data::Vector{Float32}, time::Base.RefValue{Float64})
    n = length(data)
    dkey = JACC.array(data)
    dout = JACC.zeros(Float32, n)
    dind = JACC.zeros(Int32, n)
    time[] += elapsed_ns(() -> launch_sort(dkey, dout, dind, n, GreaterPair()))
    return Array(dout), Array(dind)
end

function addSpecialFloats!(vals)
    dm = nextfloat(0.0f0)   # denorm_min
    append!(vals, (Inf32, Inf32, -Inf32, -Inf32, 0.0f0, 0.0f0, -0.0f0, -0.0f0,
                   dm * 4.0f0, dm, dm, -dm, -dm, -dm * 4.0f0))
end

# std::shuffle with std::random_device: unseeded, so any shuffle will do
const RNG = Random.RandomDevice()

function test_sort(repeat)
    vals = Float32[]
    addSpecialFloats!(vals)
    sorted = sort(vals, rev = true)
    time = Ref(0.0)
    for i in 1:repeat
        shuffle!(RNG, vals)
        out = gpu_sort(vals, time)
        length(sorted) == length(out) || return false
        for j in eachindex(out)
            sorted[j] != out[j] && return false
        end
    end
    @printf("Size = %3d | average kernel execution time: %f (us)\n", length(sorted), (time[] * 1e-3) / repeat)
    return true
end

function test_sortInRegisters(repeat)
    size = 16
    while size <= 4 * 32
        vals = Float32[Float32(i) + 1 for i in 0:size-1]
        sorted = sort(vals, rev = true)
        time = Ref(0.0)
        for i in 1:repeat
            shuffle!(RNG, vals)
            out = gpu_sort(vals, time)
            length(sorted) == length(out) || return false
            for j in eachindex(out)
                sorted[j] != out[j] && return false
            end
        end
        @printf("Size = %3d | average kernel execution time: %f (us)\n", size, (time[] * 1e-3) / repeat)
        size *= 2
    end
    return true
end

function test_sortIndicesInRegisters(repeat)
    size = 16
    while size <= 4 * 32
        vals = Float32[Float32(i) for i in 0:size-1]
        sorted = sort(vals, rev = true)
        time = Ref(0.0)
        for i in 1:repeat
            shuffle!(RNG, vals)
            out, idx = gpu_sort_indices(vals, time)
            length(sorted) == length(out) || return false
            for j in eachindex(out)
                sorted[j] != out[j] && return false
                k = idx[j]
                (k < 0 || k >= length(vals) || out[j] != vals[k + 1]) && return false
            end
            # uniqueness of indices
            length(Set(idx)) == length(idx) || return false
        end
        @printf("Size = %3d | average kernel execution time: %f (us)\n", size, (time[] * 1e-3) / repeat)
        size *= 2
    end
    return true
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    # JIT warm-up of both kernels at every register count (untimed)
    t = Ref(0.0)
    for n in (14, 32, 64, 96, 128)
        gpu_sort(rand(Float32, n), t)
        gpu_sort_indices(rand(Float32, n), t)
    end

    ok = test_sort(repeat)
    @printf("test_sort: %s\n\n", ok ? "PASS" : "FAIL")
    ok = test_sortInRegisters(repeat)
    @printf("test_sortInRegisters: %s\n\n", ok ? "PASS" : "FAIL")
    ok = test_sortIndicesInRegisters(repeat)
    @printf("test_sortIndicesInRegisters: %s\n\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
