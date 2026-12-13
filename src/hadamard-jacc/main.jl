# hadamard: fast Hadamard transform of each row (Tri Dao's kernel) in fp32,
# fp16 and bf16. Ported from hadamard-cuda. Usage: julia main.jl <batch size> <repeat>
#
# One block per row with CUDA's thread count. CUDA keeps the row in
# registers and exchanges through warp shuffles and shared memory; here the
# row goes through shared memory in tiles of up to 8192 floats (32 KB, CUDA's
# exchange size), one barrier per butterfly stage, and for rows longer than
# a tile the stages across tiles run in registers. The stages run in the same
# order (low index bits first) with the same butterflies (a + b, a - b), so
# the output equals CUDA's and the CPU reference bit for bit.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TILE = 8192

# nv_bfloat16 stored as UInt16
@inline from_t(x::Float32) = x
@inline from_t(x::Float16) = Float32(x)
@inline from_t(x::UInt16) = reinterpret(Float32, UInt32(x) << 16)
@inline to_t(::Type{Float32}, f::Float32) = f
@inline to_t(::Type{Float16}, f::Float32) = Float16(f)
@inline function to_t(::Type{UInt16}, f::Float32)  # __float2bfloat16 (round to nearest even, no NaN inputs)
    u = reinterpret(UInt32, f)
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# load one tile of S elements and run its log2(S) butterfly stages
@inline function tile_stages!(sh, x, base::Int, t::Int32, nt::Val{NT}, sv::Val{S}) where {NT,S}
    JACC.sync_workgroup()  # earlier readers of sh are done
    p = t
    while p < S
        @inbounds sh[p + 1] = from_t(x[base + p + 1])
        p += Int32(NT)
    end
    stages!(sh, t, nt, sv)
end

@inline function stages!(sh, t::Int32, ::Val{NT}, ::Val{S}) where {NT,S}
    JACC.sync_workgroup()
    # two stages (s, then 2s) per barrier on quads lo + {0, s, 2s, 3s}, then
    # one if left: the same butterflies in the same order as one per barrier
    s = Int32(1)
    while 4 * s <= S
        q = t
        while q < S ÷ 4
            lo = ((q & ~(s - Int32(1))) << 2) | (q & (s - Int32(1)))
            @inbounds a, b, c, d = sh[lo + 1], sh[lo + s + 1], sh[lo + 2s + 1], sh[lo + 3s + 1]
            a, b, c, d = a + b, a - b, c + d, c - d
            @inbounds sh[lo + 1] = a + c
            @inbounds sh[lo + s + 1] = b + d
            @inbounds sh[lo + 2s + 1] = a - c
            @inbounds sh[lo + 3s + 1] = b - d
            q += Int32(NT)
        end
        JACC.sync_workgroup()
        s <<= 2
    end
    if s < S  # one stage left
        q = t
        while q < S ÷ 2
            lo = ((q & ~(s - Int32(1))) << 1) | (q & (s - Int32(1)))
            @inbounds a = sh[lo + 1]
            @inbounds b = sh[lo + s + 1]
            @inbounds sh[lo + 1] = a + b
            @inbounds sh[lo + s + 1] = a - b
            q += Int32(NT)
        end
        JACC.sync_workgroup()
    end
    return nothing
end

@inline function tile_vals(sh, x, base::Int, t::Int32, nt::Val{NT}, sv::Val{S}) where {NT,S}
    tile_stages!(sh, x, base, t, nt, sv)
    return Base.Cartesian.@ntuple 32 m -> (@inbounds sh[t + NT * (m - 1) + 1])  # N = 32768, NT = 256
end

@inline function hadamard_kernel(k, x, out::AbstractVector{T}, nt::Val{NT}, ::Val{N}, scale::Float32,
                                 tmpl) where {T,NT,N}
    S = min(N, TILE)
    sh = shared_inline(tmpl)
    w = (k - 1) % Int32
    b = w ÷ Int32(NT)
    t = w - b * Int32(NT)
    row = Int(b) * N
    if N == S
        tile_stages!(sh, x, row, t, nt, Val(S))
        p = t
        while p < S
            @inbounds out[row + p + 1] = to_t(T, sh[p + 1] * scale)
            p += Int32(NT)
        end
    else
        # by hand: an ntuple closure here stayed a real call returning through local memory
        sv = Val(min(N, TILE))
        v = (tile_vals(sh, x, row, t, nt, sv), tile_vals(sh, x, row + TILE, t, nt, sv),
             tile_vals(sh, x, row + 2 * TILE, t, nt, sv), tile_vals(sh, x, row + 3 * TILE, t, nt, sv))
        # the two stages on the tile bits, same butterflies, written out (N ÷ S == 4)
        a, b, c, d = v
        a, b, c, d = a .+ b, a .- b, c .+ d, c .- d
        v = (a .+ c, b .+ d, a .- c, b .- d)
        # unrolled, so v stays in registers (4 tiles of 32 values: N = 32768, NT = 256)
        Base.Cartesian.@nexprs 4 q -> begin
            vq = v[q]
            Base.Cartesian.@nexprs 32 m -> (@inbounds out[row + (q - 1) * S + t + NT * (m - 1) + 1] = to_t(T, vq[m] * scale))
        end
    end
    return nothing
end

const NTHREADS = Dict(3 => 1, 4 => 2, 5 => 4, 6 => 8, 7 => 16, 8 => 32, 9 => 32, 10 => 128,
                      11 => 256, 12 => 256, 13 => 256, 14 => 256, 15 => 256)

function fast_hadamard_transform!(out, x, batch, nt::Val{NT}, n::Val{N}, scale) where {NT,N}
    S = min(N, TILE)
    JACC.parallel_for(range = batch * NT, f = hadamard_kernel,
                      args = (x, out, nt, n, scale, SharedZeros{Float32,S}()),
                      sync = false, threads = NT, shmem_size = S * sizeof(Float32))
end

function fwht!(data)
    dim = length(data)
    len = 1
    while len < dim
        for i in 0:2len:dim - 1, j in 0:len - 1
            u = data[i + j + 1]
            v = data[i + j + len + 1]
            data[i + j + 1] = u + v
            data[i + j + len + 1] = u - v
        end
        len <<= 1
    end
end

function reference!(output::Vector{T}, x::Vector{T}, batch, dim, scale) where {T}
    dim_padded = nextpow(2, dim)
    Threads.@threads for b in 0:batch - 1
        temp = zeros(Float32, dim_padded)
        for i in 1:dim
            temp[i] = from_t(x[b * dim + i])
        end
        fwht!(temp)
        for i in 1:dim
            output[b * dim + i] = to_t(T, temp[i] * scale)
        end
    end
end

function verify(output, ref_output, eps::Float32)
    rel_tol = 2.0f0 * eps
    abs_tol = 1.0f-5
    for i in eachindex(output)
        o = from_t(output[i])
        r = from_t(ref_output[i])
        diff = abs(o - r)
        bound = rel_tol * abs(r) + abs_tol
        if !isfinite(o) || diff > bound
            @printf("Mismatch at index %d %f %f (diff=%e, bound=%e)\n", i - 1, o, r, diff, bound)
            return false
        end
    end
    return true
end

machine_eps(::Type{Float32}) = Float32(0x1p-23)
machine_eps(::Type{Float16}) = Float32(0x1p-10)
machine_eps(::Type{UInt16}) = Float32(0x1p-7)

function hadamard_transform(::Type{T}, batch_size, dim, repeat) where {T}
    @assert dim % 8 == 0
    @assert dim <= 32768
    scale = 1.0f0 / sqrt(Float32(dim))
    numel = batch_size * dim

    gen = MT19937(19937)
    h_x = T[to_t(T, uniform_float(gen, 0.0f0, 1.0f0)) for _ in 1:numel]

    d_x = JACC.array(h_x)
    d_out = JACC.array(T, numel)
    log_N = ceil(Int, log2(dim))
    nt = Val(NTHREADS[log_N])
    n = Val(dim)

    for _ in 1:30
        fast_hadamard_transform!(d_out, d_x, batch_size, nt, n, scale)
    end
    t = elapsed_ns() do
        for _ in 1:repeat
            fast_hadamard_transform!(d_out, d_x, batch_size, nt, n, scale)
        end
    end
    @printf("batch size: %d | hidden dimension: %d | Average kernel execution time : %f (us)\n",
            batch_size, dim, Float32(t) * 1.0f-3 / Float32(repeat))

    h_out = Array(d_out)
    r_out = similar(h_x)
    reference!(r_out, h_x, batch_size, dim, scale)
    ok = verify(h_out, r_out, machine_eps(T))
    println(ok ? "PASS" : "FAIL")
    finalize(d_x)
    finalize(d_out)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <batch size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    batch_size = parse(Int, args[1])
    repeat = parse(Int, args[2])
    dim = 8
    while dim <= 32768
        hadamard_transform(Float32, batch_size, dim, repeat)
        hadamard_transform(Float16, batch_size, dim, repeat)
        hadamard_transform(UInt16, batch_size, dim, repeat)  # __nv_bfloat16
        dim *= 8
    end
end

main(ARGS)
