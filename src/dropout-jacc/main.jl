# dropout: fused dropout (mask + scale) with per-thread Philox4x32-10 random
# numbers, scalar (VEC1) and vectorized (VEC2, VEC4) kernels.
# Ported from dropout-cuda. Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UNROLL = 4
const BLOCK_SIZE = 256
const GRID_VEC1 = 512

# --- cuRAND's curandStatePhilox4_32_10_t, curand_init and curand_uniform4 ---
const PHILOX_W32_0 = 0x9E3779B9
const PHILOX_W32_1 = 0xBB67AE85
const PHILOX_M4x32_0 = 0xD2511F53
const PHILOX_M4x32_1 = 0xCD9E8D57
const CURAND_2POW32_INV = 2.3283064f-10

@inline function mulhilo(a::UInt32, b::UInt32)
    p = UInt64(a) * UInt64(b)
    return (p >> 32) % UInt32, p % UInt32
end

@inline function philox_round(c::NTuple{4,UInt32}, k::NTuple{2,UInt32})
    hi0, lo0 = mulhilo(PHILOX_M4x32_0, c[1])
    hi1, lo1 = mulhilo(PHILOX_M4x32_1, c[3])
    return (hi1 ⊻ c[2] ⊻ k[1], lo1, hi0 ⊻ c[4] ⊻ k[2], lo0)
end

@inline function philox10(c::NTuple{4,UInt32}, k::NTuple{2,UInt32})
    Base.Cartesian.@nexprs 9 _ -> begin
        c = philox_round(c, k)
        k = (k[1] + PHILOX_W32_0, k[2] + PHILOX_W32_1)
    end
    return philox_round(c, k)
end

struct Philox
    ctr::NTuple{4,UInt32}
    output::NTuple{4,UInt32}
    key::NTuple{2,UInt32}
    state::UInt32
end

# Philox_State_Incr(s, n)
@inline function ctr_incr(c::NTuple{4,UInt32}, n::UInt64)
    nlo = n % UInt32
    nhi = (n >> 32) % UInt32
    x = c[1] + nlo
    x < nlo && (nhi += UInt32(1))
    y = c[2] + nhi
    nhi <= y && return (x, y, c[3], c[4])
    z = c[3] + UInt32(1)
    z != 0 && return (x, y, z, c[4])
    return (x, y, z, c[4] + UInt32(1))
end

# Philox_State_Incr(s)
@inline function ctr_incr(c::NTuple{4,UInt32})
    x = c[1] + UInt32(1)
    x != 0 && return (x, c[2], c[3], c[4])
    y = c[2] + UInt32(1)
    y != 0 && return (x, y, c[3], c[4])
    z = c[3] + UInt32(1)
    z != 0 && return (x, y, z, c[4])
    return (x, y, z, c[4] + UInt32(1))
end

@inline function curand_init(seed::UInt64, subsequence::UInt64, offset::UInt64)
    key = (seed % UInt32, (seed >> 32) % UInt32)
    # skipahead_sequence: Philox_State_Incr_hi
    nlo = subsequence % UInt32
    nhi = (subsequence >> 32) % UInt32
    z = nlo
    z < nlo && (nhi += UInt32(1))
    ctr = (UInt32(0), UInt32(0), z, nhi)
    # skipahead (the output computed by skipahead_sequence is overwritten)
    state = (offset & 3) % UInt32
    n = offset ÷ 4
    if state > 3
        n += 1
        state -= UInt32(4)
    end
    ctr = ctr_incr(ctr, n)
    return Philox(ctr, philox10(ctr, key), key, state)
end

@inline function curand4(s::Philox)
    tmp = s.output
    ctr = ctr_incr(s.ctr)
    out = philox10(ctr, s.key)
    r = s.state == 0 ? tmp :
        s.state == 1 ? (tmp[2], tmp[3], tmp[4], out[1]) :
        s.state == 2 ? (tmp[3], tmp[4], out[1], out[2]) :
                       (tmp[4], out[1], out[2], out[3])
    return r, Philox(ctr, out, s.key, s.state)
end

@inline uniform(x::UInt32) = fma(Float32(x), CURAND_2POW32_INV, CURAND_2POW32_INV / 2.0f0)

@inline function curand_uniform4(s::Philox)
    r, s = curand4(s)
    return (uniform(r[1]), uniform(r[2]), uniform(r[3]), uniform(r[4])), s
end

# --- kernels: one work item per CUDA thread (the RNG state follows the grid-stride loop) ---

@inline function fused_dropout_kernel(i, a, b, c, total::UInt32, p::Float32, seed1::UInt64, seed2::UInt64,
                                      nthreads::UInt32)
    scale = 1.0f0 / p
    idx = (i - 1) % UInt32
    st = curand_init(seed1, UInt64(idx), seed2)
    rounded_size = ((total - UInt32(1)) ÷ (nthreads * UInt32(UNROLL)) + UInt32(1)) * nthreads * UInt32(UNROLL)
    li0 = idx
    while li0 < rounded_size
        rnd, st = curand_uniform4(st)
        m = map(x -> Float32(x < p), rnd)
        Base.Cartesian.@nexprs 4 ii -> begin
            li_ii = li0 + nthreads * UInt32(ii - 1)
            src_ii = li_ii < total ? @inbounds(a[li_ii + 1]) : 0.0f0
        end
        Base.Cartesian.@nexprs 4 ii -> begin
            if li_ii < total
                @inbounds b[li_ii + 1] = src_ii * m[ii] * scale
                @inbounds c[li_ii + 1] = unsafe_trunc(UInt8, m[ii])
            end
        end
        li0 += nthreads * UInt32(UNROLL)
    end
    return nothing
end

@inline function fused_dropout_kernel_vec(i, ::Val{VEC}, a, b, c, total::UInt32, p::Float32, seed1::UInt64,
                                          seed2::UInt64, nthreads::UInt32) where {VEC}
    scale = 1.0f0 / p
    idx = (i - 1) % UInt32
    st = curand_init(seed1, UInt64(idx), seed2)
    # gridxvec_loop_state is never toggled on the taken branch: every iteration draws 4 numbers
    li = idx * UInt32(VEC)
    while li < total
        rnd, st = curand_uniform4(st)
        m = map(x -> Float32(x < p), rnd)
        Base.Cartesian.@nexprs 4 k -> (k <= VEC && (src_k = @inbounds a[li + k]))
        Base.Cartesian.@nexprs 4 k -> begin
            if k <= VEC
                @inbounds b[li + k] = src_k * m[k] * scale
                @inbounds c[li + k] = unsafe_trunc(UInt8, m[k])
            end
        end
        li += nthreads * UInt32(VEC)
    end
    return nothing
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nelem = parse(Int, args[1])
    repeat = parse(Int, args[2])

    seed1 = UInt64(12345678)
    seed2 = UInt64(87654321)
    total = nelem % UInt32

    d_self_info = JACC.array(fill(0.1f0, nelem))
    d_ret_info = JACC.array(Float32, nelem)
    d_mask_info = JACC.array(UInt8, nelem)

    prob(p) = Float32(p) / Float32(repeat)

    run1(pa) = JACC.parallel_for(range = GRID_VEC1 * BLOCK_SIZE, f = fused_dropout_kernel,
                                 args = (d_self_info, d_ret_info, d_mask_info, total, pa, seed1, seed2,
                                         UInt32(GRID_VEC1 * BLOCK_SIZE)),
                                 threads = BLOCK_SIZE, sync = false, shmem_size = 0)
    function runv(::Val{V}, pa) where {V}
        n = (GRID_VEC1 ÷ V) * BLOCK_SIZE
        JACC.parallel_for(range = n, f = fused_dropout_kernel_vec,
                          args = (Val(V), d_self_info, d_ret_info, d_mask_info, total, pa, seed1, seed2,
                                  UInt32(n)),
                          threads = BLOCK_SIZE, sync = false, shmem_size = 0)
    end
    # JIT warm-up (every launch overwrites the outputs completely)
    run1(1.0f0); runv(Val(2), 1.0f0); runv(Val(4), 1.0f0)

    t = elapsed_ns(() -> for p in 1:repeat; run1(prob(p)); end)
    @printf("Total kernel execution time (VEC1) %f (s)\n", t * 1.0f-9)
    t = elapsed_ns(() -> for p in 1:repeat; runv(Val(2), prob(p)); end)
    @printf("Total kernel execution time (VEC2) %f (s)\n", t * 1.0f-9)
    t = elapsed_ns(() -> for p in 1:repeat; runv(Val(4), prob(p)); end)
    @printf("Total kernel execution time (VEC4) %f (s)\n", t * 1.0f-9)
end

main(ARGS)
