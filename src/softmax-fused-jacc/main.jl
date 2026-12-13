# softmax-fused: scaled masked softmax (Megatron's warp-per-row kernel) on
# half and bfloat16 inputs with bert- and gpt2-style masks.
# Ported from softmax-fused-cuda (no -omp version). The warp xor-shuffle
# reductions emulate each xor shuffle step through JACC.shared memory (one
# barrier per step), giving the same values as CUDA. JACC.shared is called
# with a call-site @inline: the plain call is not inlined and writes a 32-byte
# descriptor per work item to local memory (1.9x here).
# Usage: julia --project=../jacc-common main.jl <batch> <head> <query length> <key length> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TPB = 128                 # threads_per_block

# ---- element types: half (Float16) and bfloat16, both stored as UInt16 bits ----
@inline tof(::Val{false}, u::UInt16) = Float32(reinterpret(Float16, u))
@inline tof(::Val{true}, u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
@inline function f32_to_bf16(f::Float32)  # __float2bfloat16 (round to nearest even)
    u = reinterpret(UInt32, f)
    isnan(f) && return 0x7fff
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end
@inline tobits(::Val{false}, f::Float32) = reinterpret(UInt16, Float16(f))
@inline tobits(::Val{true}, f::Float32) = f32_to_bf16(f)

# __double2bfloat16 (pre-sm_90 path): round to odd in float, then to nearest even
function f64_to_bf16(x::Float64)
    f = Float32(x)
    d = Float64(f)
    u = reinterpret(UInt32, f)
    notnan = (u << 1) <= 0xFF000000
    (x > 0.0 && d > x) && (u -= 0x00000001)
    (x < 0.0 && d < x) && (u -= 0x00000001)
    (d != x && notnan) && (u |= 0x00000001)
    return f32_to_bf16(reinterpret(Float32, u))
end
from_double(::Val{false}, x::Float64) = reinterpret(UInt16, Float16(x))
from_double(::Val{true}, x::Float64) = f64_to_bf16(x)
# scalar_t *= scalar_t(20): product in float, rounded to the type
mul20(bf::Val, u::UInt16) = tobits(bf, tof(bf, u) * 20.0f0)

# ---- warp reduction ----
const SHN = 4 * TPB   # two buffers of WARP_BATCH (<= 2) values per work item

# warp_reduce: __shfl_xor_sync with masks W/2..1 emulated through shared
# memory, one barrier per step, alternating between two buffers (a buffer is
# rewritten only after the next step's barrier, when every lane has read it).
# step0 is the number of steps already taken (selects the buffer).
@inline combine(op, sh, v::NTuple{WB,Float32}, idx::Int32) where {WB} =
    ntuple(@inline(bi -> op(v[bi], @inbounds sh[idx+Int32((bi-1)*TPB)+1])), Val(WB))
@inline function xor_reduce(op, sh, v::NTuple{WB,Float32}, tid::Int32, step0::Int32,
                            ::Val{W}) where {WB,W}
    k = Int32(W >> 1)
    step = step0
    while k > Int32(0)
        buf = (step & Int32(1)) * Int32(2 * TPB)
        for bi in 1:WB
            @inbounds sh[buf+Int32((bi-1)*TPB)+tid+1] = v[bi]
        end
        JACC.sync_workgroup()
        v = combine(op, sh, v, buf + xor(tid, k))
        k >>= 1
        step += Int32(1)
    end
    return v
end
@inline cmax(a, b) = a < b ? b : a   # Max<acc_t>

# vector loads/stores (copy_vector): E = 4 uses 8-byte (UInt64 / UInt32) views
@inline ldv(::Val{4}, a16, a64, k) = @inbounds a64[(k >> 2) + 1]
@inline ldv(::Val{1}, a16, a64, k) = @inbounds a16[k + 1]
@inline ldm(::Val{4}, m8, m32, k) = @inbounds m32[(k >> 2) + 1]
@inline ldm(::Val{1}, m8, m32, k) = @inbounds m8[k + 1]
@inline zv(::Val{4}) = (0x0000000000000000, 0x00000000)
@inline zv(::Val{1}) = (0x0000, 0x00)
@inline part(v::UInt64, e) = (v >> (16 * e)) % UInt16
@inline part(v::UInt16, e) = v
@inline mpart(m::UInt32, e) = (m >> (8 * e)) % UInt8
@inline mpart(m::UInt8, e) = m

# scaled_masked_softmax_warp_forward<log2_elements = L>; one work item per CUDA
# thread, blocks of TPB, warps of W lanes
function softmax_kernel(i, ::Val{L}, bf::Val, dst16, dst64, src16, src64, mask8, mask32,
                        scale::Float32, micro::Int32, C::Int32, pad_batches::Int32,
                        query::Int32, heads::Int32) where {L}
    NP2 = 1 << L
    W = NP2 < 32 ? NP2 : 32
    WI = NP2 ÷ W
    softmax_body(i, Val(W), Val(WI), Val(NP2 <= 128 ? 2 : 1), Val(WI < 4 ? 1 : 4), bf,
                 dst16, dst64, src16, src64, mask8, mask32, scale, micro, C, pad_batches,
                 query, heads)
end

# W lanes per warp, WI elements per lane, WB rows per warp, E elements per vector
@inline function softmax_body(i, ::Val{W}, ::Val{WI}, ::Val{WB}, ::Val{E}, bf::Val,
                              dst16, dst64, src16, src64, mask8, mask32, scale::Float32,
                              micro::Int32, C::Int32, pad_batches::Int32, query::Int32,
                              heads::Int32) where {W,WI,WB,E}
    t = (i - 1) % Int32
    sh = @inline JACC.shared(JACC.default_backend_type(), SharedZeros{Float32,SHN}())
    tid = t % Int32(TPB)
    local_idx = t % Int32(W)
    first_batch = (t ÷ Int32(W)) * Int32(WB)
    s = first_batch % query
    b = first_batch ÷ query ÷ heads
    pad_first_batch = pad_batches != Int32(1) ? b * query + s : s
    local_batches = min(micro - first_batch, Int32(WB))

    # load: elements[bi][it], vectors of E
    elements = ntuple(Val(WB)) do bi
        @inline
        vecs = ntuple(Val(WI ÷ E)) do q
            @inline
            it = Int32((q - 1) * E)
            element_index = Int32(E) * local_idx + it * Int32(W)
            if bi - 1 < local_batches && element_index < C
                off = Int32(bi - 1) * C + it * Int32(W) + Int32(E) * local_idx
                (true, ldv(Val(E), src16, src64, (first_batch * C + off)),
                 ldm(Val(E), mask8, mask32, (pad_first_batch * C + off)))
            else
                (false, zv(Val(E))...)
            end
        end
        ntuple(Val(WI)) do it
            @inline
            q = (it - 1) ÷ E + 1
            e = (it - 1) % E
            vq = vecs[q]
            vq[1] ? (mpart(vq[3], e) != 0x01 ? tof(bf, part(vq[2], e)) * scale : -10000.0f0) :
                    -Inf32
        end
    end

    max_part = ntuple(Val(WB)) do bi
        @inline
        m = elements[bi][1]
        for it in 2:WI
            m = m > elements[bi][it] ? m : elements[bi][it]
        end
        m
    end
    max_value = xor_reduce(cmax, sh, max_part, tid, Int32(0), Val(W))

    ex = ntuple(@inline(bi -> ntuple(@inline(it -> exp(elements[bi][it] - max_value[bi])), Val(WI))), Val(WB))
    sum_part = ntuple(Val(WB)) do bi
        @inline
        acc = 0.0f0
        for it in 1:WI
            acc += ex[bi][it]
        end
        acc
    end
    sums = xor_reduce(+, sh, sum_part, tid, Int32(trailing_zeros(W)), Val(W))

    for bi in 1:WB
        bi - 1 < local_batches || break
        mv = max_value[bi] == -10000.0f0 ? false : true
        for q in 1:(WI÷E)
            it = Int32((q - 1) * E)
            element_index = Int32(E) * local_idx + it * Int32(W)
            element_index < C || break
            k = (first_batch + Int32(bi - 1)) * C + it * Int32(W) + Int32(E) * local_idx
            o = ntuple(@inline(e -> mv ? tobits(bf, ex[bi][(q-1)*E+e] / sums[bi]) : 0x0000), Val(E))
            if E == 4
                @inbounds dst64[(k>>2)+1] = UInt64(o[1]) | (UInt64(o[2]) << 16) |
                                            (UInt64(o[3]) << 32) | (UInt64(o[4]) << 48)
            else
                @inbounds dst16[k+1] = o[1]
            end
        end
    end
    return nothing
end

function log2_ceil(value)
    l = 0
    while (1 << l) < value
        l += 1
    end
    return l
end

function forward!(bf, d_out, d_out64, d_in, d_in64, d_mask, d_mask32, scale, query, C,
                  batches, heads, pad_batches)
    @assert C >= 0 && C <= 1024
    C == 0 && return
    L = log2_ceil(C)
    np2 = 1 << L
    batch_count = batches * heads * query
    warp_size = min(np2, 32)
    batches_per_warp = np2 <= 128 ? 2 : 1
    warps_per_block = TPB ÷ warp_size
    batches_per_block = warps_per_block * batches_per_warp
    @assert query % batches_per_block == 0
    nthreads = (query ÷ batches_per_block) * heads * batches * TPB
    JACC.parallel_for(range = nthreads, f = softmax_kernel,
                      args = (Val(L), bf, d_out, d_out64, d_in, d_in64, d_mask, d_mask32,
                              scale, Int32(batch_count), Int32(C), Int32(pad_batches),
                              Int32(query), Int32(heads)),
                      sync = false, threads = TPB, shmem_size = SHN * 4)
end

const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)

function reference!(bf, out, inp, mask, scale::Float32, pad_batch, batch, head, seq_len, C)
    tmp_row = Vector{Float32}(undef, C)
    for b in 0:batch-1, h in 0:head-1, s in 0:seq_len-1
        i = b * head * seq_len + h * seq_len + s
        mrow = pad_batch != 1 ? (b * seq_len + s) * C : s * C
        for j in 1:C
            tmp_row[j] = mask[mrow+j] != 0x01 ? tof(bf, inp[i*C+j]) * scale : -10000.0f0
        end
        maxval = -10000.0f0
        for j in 1:C
            tmp_row[j] > maxval && (maxval = tmp_row[j])
        end
        mask_value = maxval == -10000.0f0
        sum = 0.0f0
        for j in 1:C
            tmp_row[j] = expf(tmp_row[j] - maxval)
            sum += tmp_row[j]
        end
        for j in 1:C
            out[i*C+j] = mask_value ? 0x0000 : tobits(bf, tmp_row[j] / sum)
        end
    end
end

function fused_softmax(bf, batches, heads, query, C, pad_batches, repeat)
    n = batches * heads * query * C
    nrows = batches * heads * query
    scale = @fastmath 1.0f0 / sqrt(Float32(C))   # rsqrtf
    mask = Vector{UInt8}(undef, n)
    g = CRand(123)
    for i in 0:nrows-1
        len = Int(crand(g) % (C ÷ 2))
        mask[i*C+1:i*C+len] .= 0x01
        mask[i*C+len+1:i*C+C] .= 0x00
    end
    input = Vector{UInt16}(undef, n)
    for i in 1:n
        input[i] = from_double(bf, Float64(Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)) * 2.0 - 1.0)
    end
    outliers = [Int(crand(g) % C) for _ in 1:nrows]
    for k in 0:query-1, j in 0:batches*heads-1
        idx = j * C + outliers[j*query+k+1] + 1
        input[idx] = mul20(bf, input[idx])
    end

    output = Vector{UInt16}(undef, n)
    output_ref = Vector{UInt16}(undef, n)
    d_in = JACC.array(input)
    d_out = JACC.array(output)
    d_mask = JACC.array(mask)
    # 8-byte views for copy_vector<T, 4> (n is a multiple of 4 whenever E = 4 is used)
    v64(a) = length(a) % 4 == 0 ? reinterpret(UInt64, a) : a
    v32(a) = length(a) % 4 == 0 ? reinterpret(UInt32, a) : a
    d_in64, d_out64, d_mask32 = v64(d_in), v64(d_out), v32(d_mask)
    args = (d_out, d_out64, d_in, d_in64, d_mask, d_mask32, scale, query, C, batches, heads, pad_batches)

    forward!(bf, args...)
    copyto!(output, d_out)
    reference!(bf, output_ref, input, mask, scale, pad_batches, batches, heads, query, C)
    ok = true
    for i in 1:n
        a = tof(bf, output[i])
        r = tof(bf, output_ref[i])
        if abs(a - r) > 1.0f-3
            @printf("Mismatch at index %d: %f %f\n", i - 1, a, r)
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    time = elapsed_ns() do
        for _ in 1:repeat
            forward!(bf, args...)
        end
    end
    @printf("Average kernel execution time: %f (ms)\n", (Float32(time) * 1.0f-6) / repeat)
end

function main(args)
    if length(args) != 5
        println("Usage: main.jl <batch> <head> <query length> <key length> <repeat>")
        return 1
    end
    batches, heads, query, C, repeat = parse.(Int, args)
    fused_softmax(Val(false), batches, heads, query, C, 0, repeat)  # half, bert mask
    fused_softmax(Val(false), batches, heads, query, C, 1, repeat)  # half, gpt2 mask
    fused_softmax(Val(true), batches, heads, query, C, 0, repeat)   # bfloat16
    fused_softmax(Val(true), batches, heads, query, C, 1, repeat)
    return 0
end

main(ARGS)
