# reverse2D: RAFT's matrix reverse along rows or columns of a row- or
# column-major matrix, with vectorized (up to 16-byte) loads and stores, for
# 1-, 2-, 4- and 8-byte elements.
# Ported from reverse2D-cuda (no -omp version). The original has no check;
# neither has the port.
# Usage: julia --project=../jacc-common main.jl <nrows> <ncols> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TPB = 256
const V16 = NTuple{2,VecElement{UInt64}}   # 16-byte vector (uint4)

# vector type of VB bytes (TxN_t's io_t)
unit_type(VB) = VB == 16 ? V16 : VB == 8 ? UInt64 : VB == 4 ? UInt32 : VB == 2 ? UInt16 : UInt8

# reverse the order of the ES-byte elements packed in x: swap halves, then
# quarters, ... down to the element size
@inline function rev(x::U, ::Val{ES}) where {U<:Unsigned,ES}
    w = 4 * sizeof(U)
    while w >= 8 * ES
        m = typemax(U) ÷ ((one(U) << w) + one(U))   # low w bits of every 2w-bit block
        x = ((x >> w) & m) | ((x & m) << w)
        w >>= 1
    end
    return x
end
@inline rev(v::V16, es::Val) = (VecElement(rev(v[2].value, es)), VecElement(rev(v[1].value, es)))

@inline ceildiv(a, b) = (a + b - one(a)) ÷ b
# C's / and % (divisors are positive here): no zero/overflow checks
const sdiv = Core.Intrinsics.sdiv_int
const srem = Core.Intrinsics.srem_int

# reverseKernel<data_t, veclen_ = R>: in/out are viewed as vectors of R
# elements of ES bytes each
function reverse_kernel(i, ::Val{R}, es::Val, out, in, nrows::Int32, ncols::Int32,
                        rowMajor::Bool, alongRows::Bool, len::Int32) where {R}
    idx = (i - 1) % Int32 * Int32(R)
    idx >= len && return nothing
    if !rowMajor && !alongRows
        srcRow = srem(idx, nrows)
        srcCol = sdiv(idx, nrows)
        dstRow = srcRow
        dstCol = ncols - srcCol - Int32(1)
        srcIdx = idx
        dstIdx = dstCol * nrows + dstRow
    elseif !rowMajor && alongRows
        mod = sdiv(nrows + Int32(1), Int32(2))
        srcRow = srem(idx, mod)
        srcCol = sdiv(idx, mod)
        dstRow = nrows - srcRow - Int32(R)
        dstCol = srcCol
        srcIdx = srcCol * nrows + srcRow
        dstIdx = dstCol * nrows + dstRow
    elseif rowMajor && !alongRows
        mod = sdiv(ncols + Int32(1), Int32(2))
        srcRow = sdiv(idx, mod)
        srcCol = srem(idx, mod)
        dstRow = srcRow
        dstCol = ncols - srcCol - Int32(R)
        srcIdx = srcCol + srcRow * ncols
        dstIdx = dstCol + dstRow * ncols
    else
        srcRow = sdiv(idx, ncols)
        srcCol = srem(idx, ncols)
        dstRow = nrows - srcRow - Int32(1)
        dstCol = srcCol
        srcIdx = idx
        dstIdx = dstCol + dstRow * ncols
    end
    a = @inbounds in[sdiv(srcIdx, Int32(R))+1]
    b = @inbounds in[sdiv(dstIdx, Int32(R))+1]
    # while reversing along the coalesced dimension, also reverse the elements
    if (rowMajor && !alongRows) || (!rowMajor && alongRows)
        a = rev(a, es)
        b = rev(b, es)
    end
    @inbounds out[sdiv(dstIdx, Int32(R))+1] = a
    @inbounds out[sdiv(srcIdx, Int32(R))+1] = b
    return nothing
end

# reverse(): pick the vector width as RAFT does
function veclen(::Type{T}, nrows, ncols, rowMajor) where {T}
    s = sizeof(T)
    bytes = (rowMajor ? ncols : nrows) * s
    for v in (16, 8, 4, 2)
        v ÷ s > 0 && bytes % v == 0 && return v ÷ s
    end
    return 1
end

function eval_case(d_in::AbstractVector{T}, h_in, d_out, rowMajor, alongRows, nrows, ncols,
                   repeat) where {T}
    @printf("\nInput matrix is %s major and reverse along %s\n",
            rowMajor ? "row" : "column", alongRows ? "rows" : "columns")
    copyto!(d_in, h_in)
    R = veclen(T, nrows, ncols, rowMajor)
    U = unit_type(R * sizeof(T))
    vin, vout = reinterpret(U, d_in), reinterpret(U, d_out)
    @assert UInt(pointer(vin)) % sizeof(U) == 0 && UInt(pointer(vout)) % sizeof(U) == 0
    len = alongRows ? ceildiv(nrows, 2) * ncols : nrows * ceildiv(ncols, 2)
    nblks = ceildiv(len ÷ R, TPB)
    args = (Val(R), Val(sizeof(T)), vout, vin, Int32(nrows), Int32(ncols), rowMajor, alongRows,
            Int32(len))
    work() = JACC.parallel_for(range = nblks * TPB, f = reverse_kernel, args = args,
                               sync = false, threads = TPB, shmem_size = 0)
    elapsed_ns(work)   # JIT warm-up
    time = 0
    for _ in 1:repeat
        time += Int(elapsed_ns(work))
    end
    @printf("Average kernel execution time: %f (ms)\n", Float32(time) * 1.0f-6 / repeat)
end

function eval_type(::Type{T}, nrows, ncols, repeat) where {T}
    n = nrows * ncols
    d_in = JACC.array(T, n)
    d_out = JACC.array(T, n)
    g = MinStdRand0(123)
    h_in = T[T(uniform_int(g, 0, 255)) for _ in 1:n]
    eval_case(d_in, h_in, d_out, true, true, nrows, ncols, repeat)
    eval_case(d_in, h_in, d_out, true, false, nrows, ncols, repeat)
    eval_case(d_in, h_in, d_out, false, true, nrows, ncols, repeat)
    eval_case(d_in, h_in, d_out, false, false, nrows, ncols, repeat)
    return d_out
end

function main(args)
    if length(args) != 3
        println("Usage: ./main <nrows> <ncols> <iterations>")
        return 1
    end
    nrows, ncols, repeat = parse.(Int, args)
    @printf("\nThe size of each matrix element is %d byte\n", sizeof(UInt8))
    eval_type(UInt8, nrows, ncols, repeat)
    @printf("\nThe size of each matrix element is %d bytes\n", sizeof(UInt16))
    eval_type(UInt16, nrows, ncols, repeat)
    @printf("\nThe size of each matrix element is %d bytes\n", sizeof(UInt32))
    eval_type(UInt32, nrows, ncols, repeat)
    @printf("\nThe size of each matrix element is %d bytes\n", sizeof(UInt64))
    eval_type(UInt64, nrows, ncols, repeat)
    return 0
end

main(ARGS)
