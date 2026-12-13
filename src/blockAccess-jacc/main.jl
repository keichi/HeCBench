# blockAccess: quantise floats to unsigned char with float4 loads (reference
# kernel) and with a cub-style blocked load/store (4 consecutive items per
# thread). Ported from blockAccess-cuda.
# Usage: julia --project=../jacc-common main.jl ROWS COLS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F4 = NTuple{4, VecElement{Float32}}
const U4 = NTuple{4, VecElement{UInt8}}
const ITEMS_PER_THREAD = Int32(4)

# C's (int)x followed by the implicit int -> unsigned char conversion
@inline quant(x::Float32) = unsafe_trunc(Int32, x) % UInt8

# reference: one float4 -> uchar4 per work item (grid-stride loop flattened)
@inline function reference_kernel(i, A4, out4)
    @inbounds v = A4[i]
    @inbounds out4[i] = (VecElement(quant(v[1].value)), VecElement(quant(v[2].value)),
                         VecElement(quant(v[3].value)), VecElement(quant(v[4].value)))
    return nothing
end

# BlockLoad/BlockStore with BLOCK_LOAD_DIRECT/BLOCK_STORE_DIRECT use no shared
# memory (NullType TempStorage): each thread loads ITEMS_PER_THREAD consecutive
# items, converts them and stores them to the same positions.
@inline function block_kernel(i, A, out)
    base = (i - 1) % Int32 * ITEMS_PER_THREAD
    vals = ntuple(j -> @inbounds(A[base + j]), Val(4))
    for j in 1:4
        @inbounds out[base + j] = quant(vals[j])
    end
    return nothing
end

function main(args)
    if length(args) != 3
        println("Block access N elements where N is represented as rows x columns")
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    nrows, ncols, repeat = parse.(Int, args)

    n = (nrows * ncols + 3) ÷ 4 * 4

    gen = MT19937(19937)
    d = NormalFloat()
    A = Vector{Float32}(undef, n)
    for i in 1:n
        A[i] = d(gen, -128.0f0, 127.0f0)
    end

    d_A = JACC.array(A)
    d_out = JACC.array(UInt8, n)
    d_out_ref = JACC.array(UInt8, n)
    d_A4 = reinterpret(F4, d_A)
    d_out_ref4 = reinterpret(U4, d_out_ref)

    run_reference() = JACC.parallel_for(range = n ÷ 4, f = reference_kernel,
        args = (d_A4, d_out_ref4), sync = false, shmem_size = 0)
    run_kernel() = JACC.parallel_for(range = n ÷ 4, f = block_kernel,
        args = (d_A, d_out), sync = false, shmem_size = 0)

    run_reference()
    run_kernel()

    out_ref = Array(d_out_ref)
    out = Array(d_out)
    error = false
    for i in 1:n
        t = quant(A[i])
        if out[i] != t
            @printf("@%d: out[%u] != %u\n", i - 1, out[i], t)
            error = true
            break
        end
        if out_ref[i] != t
            @printf("@%d: out_ref[%u] != %u\n", i - 1, out_ref[i], t)
            error = true
            break
        end
    end
    @printf("%s\n", error ? "FAIL" : "PASS")

    time = elapsed_ns() do
        for _ in 1:repeat
            run_reference()
        end
    end
    @printf("Average execution time of the reference kernel: %f (us)\n", Float32(time * 1.0f-3) / repeat)

    time = elapsed_ns() do
        for _ in 1:repeat
            run_kernel()
        end
    end
    @printf("Average execution time of the blockAccess kernel: %f (us)\n", Float32(time * 1.0f-3) / repeat)
end

main(ARGS)
