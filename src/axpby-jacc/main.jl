# axpby: multi-tensor apply (apex-style) out = a * x + b * y over many tensors,
# launched in chunks with the same launch boundaries as the original.
# Ported from axpby-cuda (the -omp version is a single loop per tensor).
# Usage: julia --project=../jacc-common main.jl <number of tensors>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DEPTH_TO_MAX_TENSORS = 48  # depth 3
const DEPTH_TO_MAX_BLOCKS = 320

# The original passes a per-launch metadata struct (tensor addresses, block ->
# tensor/chunk) as a kernel argument. Here the tensors are slices of one
# concatenated array per operand, and the host builds a block table (start
# offset, element count) for all launches of a call, copied once; each launch
# reads its slice of the table from `base`.
@inline function axpby_kernel(i, x, y, out, bstart, blen, base::Int32, chunk::Int32,
                              a::Float32, b::Float32, arg_to_check::Int32, noop)
    blk, j = divrem((i - 1) % Int32, chunk)
    k = base + blk + Int32(1)
    @inbounds if j < blen[k]
        p = bstart[k] + j + 1
        rx = x[p]
        ry = y[p]
        out[p] = a * rx + b * ry
        finite = true
        arg_to_check == Int32(-1) && (finite = isfinite(rx) && isfinite(ry))
        arg_to_check == Int32(0) && (finite = isfinite(rx))
        arg_to_check == Int32(1) && (finite = isfinite(ry))
        finite || (noop[1] = Int32(1))  # blindly fire off a write, races are ok
    end
    return nothing
end

# multi_tensor_apply: same launch splitting as multi_tensor_apply.cuh
function multi_tensor_axpby(chunk_size, noop, X, Y, OUT, offsets, sizes, a, b, arg_to_check)
    t = elapsed_ns() do
        ntensors = length(sizes)
        bstart = Int64[]
        blen = Int32[]
        launches = Tuple{Int32,Int32}[]  # (first block, number of blocks)
        loc_block_info = 0
        loc_tensor_info = 0
        fb = 0
        for tn in 1:ntensors
            loc_tensor_info += 1
            chunks_this_tensor = cld(sizes[tn], chunk_size)
            for chunk in 0:chunks_this_tensor-1
                push!(bstart, offsets[tn] + chunk * chunk_size)
                push!(blen, min(chunk_size, sizes[tn] - chunk * chunk_size))
                loc_block_info += 1
                tensors_full = loc_tensor_info == DEPTH_TO_MAX_TENSORS && chunk == chunks_this_tensor - 1
                blocks_full = loc_block_info == DEPTH_TO_MAX_BLOCKS
                last_chunk = tn == ntensors && chunk == chunks_this_tensor - 1
                if tensors_full || blocks_full || last_chunk
                    push!(launches, (Int32(fb), Int32(loc_block_info)))
                    fb += loc_block_info
                    loc_block_info = 0
                    loc_tensor_info = chunk == chunks_this_tensor - 1 ? 0 : 1
                end
            end
        end
        d_bstart = JACC.array(bstart)
        d_blen = JACC.array(blen)
        c = Int32(chunk_size)
        for (base, nb) in launches
            JACC.parallel_for(range = Int(nb) * chunk_size, f = axpby_kernel,
                              args = (X, Y, OUT, d_bstart, d_blen, base, c, a, b, arg_to_check, noop),
                              sync = false, shmem_size = 0)
        end
    end
    @printf("Chunk size %8d | Total execution time of multi_tensor_axpby: %f (us)\n",
            chunk_size, Float32(t * 1.0f-3))
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <number of tensors")
        exit(1)
    end
    max_tensors = parse(Int, args[1])

    g = CRand(123)
    sizes = Int[]
    offsets = Int[]
    hx = Float32[]
    hy = Float32[]
    for n in 1:max_tensors
        len = crand(g) % (1024 * 1024) + 1024
        push!(offsets, length(hx))
        push!(sizes, len)
        for h in (hx, hy)  # d = 0, 1; d = 2 (output) is left uninitialised
            for i in 1:len
                push!(h, Float32(crand(g) % len))
            end
        end
    end
    total = length(hx)
    X = JACC.array(hx)
    Y = JACC.array(hy)
    OUT = JACC.array(Float32, total)
    noop = JACC.array(Int32, 1)

    a = 1.0f0
    b = 1.0f0
    arg_to_check = Int32(-1)

    # JIT warm-up: one small launch (output is overwritten by every call)
    JACC.parallel_for(range = 256, f = axpby_kernel,
                      args = (X, Y, OUT, JACC.array([Int64(0)]), JACC.array([Int32(256)]), Int32(0),
                              Int32(256), a, b, arg_to_check, noop), sync = true, shmem_size = 0)
    redirect_stdout(devnull) do
        multi_tensor_axpby(256, noop, X, Y, OUT, offsets[1:1], sizes[1:1], a, b, arg_to_check)
    end

    hz = Vector{Float32}(undef, total)
    t = Vector{Float32}(undef, total)
    chunk_size = 256
    while chunk_size <= 1024 * 1024
        multi_tensor_axpby(chunk_size, noop, X, Y, OUT, offsets, sizes, a, b, arg_to_check)

        ok = true
        copyto!(t, OUT)
        for n in 1:max_tensors
            o = offsets[n]
            for i in o+1:o+sizes[n]
                hz[i] = a * hx[i] + b * hy[i]
            end
            for i in o+1:o+sizes[n]
                if abs(t[i] - hz[i]) > 1.0f-3
                    ok = false
                    break
                end
            end
            ok || break
        end
        println(ok ? "PASS" : "FAIL")
        chunk_size *= 2
    end
end

main(ARGS)
