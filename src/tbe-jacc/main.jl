# tbe: table-batched embedding bags (FP16): pooled forward gather and atomic scatter-add backward.
# Ported from tbe-cuda (tbe_common.h, tbe_gpu.h, tbe_gpu_main.h; -omp shares tbe_common.h).
# Usage: julia --project=../jacc-common main.jl [tables batch rows_per_table embedding_dim bag_size repeat]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# FP16 data are Float16 (Julia's Float16(::Float32) is round to nearest even
# with subnormals, as tbe_float_to_half; Float32(::Float16) is exact).

@inline function tbe_value(x::UInt32)
    x ⊻= x >> 16
    x *= 0x7feb352d
    x ⊻= x >> 15
    x *= 0x846ca68b
    x ⊻= x >> 16
    bin = Int32(x & 0x000007ff) - Int32(1024)
    return Float32(bin) / 1024.0f0
end

@inline half(x::UInt64, k) = Float32(reinterpret(Float16, (x >> (16 * k)) % UInt16))
@inline pack4(a, b, c, d) = UInt64(reinterpret(UInt16, Float16(a))) | (UInt64(reinterpret(UInt16, Float16(b))) << 16) |
                            (UInt64(reinterpret(UInt16, Float16(c))) << 32) | (UInt64(reinterpret(UInt16, Float16(d))) << 48)

# One work item per (pooled row, 4-wide column group): the original's warp
# lanes `v`. Weights and outputs are read/written 8 bytes (4 halves) at a time.
@inline function forward4(i, w4, indices, out4, batch::Int32, rows::Int32, bag_size::Int32, D4::Int32)
    bag, v = divrem((i - 1) % Int32, D4)
    table = bag ÷ batch
    ib = Int64(bag) * bag_size
    s0 = s1 = s2 = s3 = 0.0f0
    for l in Int32(0):(bag_size - Int32(1))
        @inbounds row = indices[ib + l + 1]
        @inbounds x = w4[(Int64(table) * rows + row) * D4 + v + 1]
        s0 += half(x, 0); s1 += half(x, 1); s2 += half(x, 2); s3 += half(x, 3)
    end
    @inbounds out4[Int64(bag) * D4 + v + 1] = pack4(s0, s1, s2, s3)
    return nothing
end

@inline function forward1(i, w16, indices, o16, batch::Int32, rows::Int32, bag_size::Int32, dim::Int32)
    bag, d = divrem((i - 1) % Int32, dim)
    table = bag ÷ batch
    ib = Int64(bag) * bag_size
    s = 0.0f0
    for l in Int32(0):(bag_size - Int32(1))
        @inbounds row = indices[ib + l + 1]
        @inbounds s += Float32(w16[(Int64(table) * rows + row) * dim + d + 1])
    end
    @inbounds o16[Int64(bag) * dim + d + 1] = Float16(s)
    return nothing
end

# Repeated indices each issue their own atomic (no run-length cache), as in the original.
@inline function backward4(i, indices, g4, gw16, batch::Int32, rows::Int32, bag_size::Int32, D4::Int32)
    bag, v = divrem((i - 1) % Int32, D4)
    table = bag ÷ batch
    ib = Int64(bag) * bag_size
    @inbounds g = g4[Int64(bag) * D4 + v + 1]
    g0 = reinterpret(Float16, g % UInt16)
    g1 = reinterpret(Float16, (g >> 16) % UInt16)
    g2 = reinterpret(Float16, (g >> 32) % UInt16)
    g3 = reinterpret(Float16, (g >> 48) % UInt16)
    for l in Int32(0):(bag_size - Int32(1))
        @inbounds row = indices[ib + l + 1]
        w = ((Int64(table) * rows + row) * D4 + v) * 4
        @inbounds JACC.@atomic :monotonic gw16[w + 1] += g0
        @inbounds JACC.@atomic :monotonic gw16[w + 2] += g1
        @inbounds JACC.@atomic :monotonic gw16[w + 3] += g2
        @inbounds JACC.@atomic :monotonic gw16[w + 4] += g3
    end
    return nothing
end

@inline function backward1(i, indices, g16, gw16, batch::Int32, rows::Int32, bag_size::Int32, dim::Int32)
    bag, d = divrem((i - 1) % Int32, dim)
    table = bag ÷ batch
    ib = Int64(bag) * bag_size
    @inbounds g = g16[Int64(bag) * dim + d + 1]
    for l in Int32(0):(bag_size - Int32(1))
        @inbounds row = indices[ib + l + 1]
        @inbounds JACC.@atomic :monotonic gw16[(Int64(table) * rows + row) * dim + d + 1] += g
    end
    return nothing
end

vector_dim(dim) = dim == 64 || dim == 128 || dim == 192 || dim == 256

function launch_forward(p, dw, di, dout)
    tables, batch, rows, dim, bag = p
    bags = Int(tables) * Int(batch)
    if vector_dim(dim)
        D4 = dim ÷ Int32(4)
        JACC.parallel_for(range = bags * Int(D4), f = forward4,
                          args = (reinterpret(UInt64, dw), di, reinterpret(UInt64, dout), batch, rows, bag, D4),
                          sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = bags * Int(dim), f = forward1, args = (dw, di, dout, batch, rows, bag, dim),
                          sync = false, shmem_size = 0)
    end
end

function launch_backward(p, di, dgo, dgw)
    tables, batch, rows, dim, bag = p
    bags = Int(tables) * Int(batch)
    if vector_dim(dim)
        D4 = dim ÷ Int32(4)
        JACC.parallel_for(range = bags * Int(D4), f = backward4,
                          args = (di, reinterpret(UInt64, dgo), dgw, batch, rows, bag, D4),
                          sync = false, shmem_size = 0)
    else
        JACC.parallel_for(range = bags * Int(dim), f = backward1, args = (di, dgo, dgw, batch, rows, bag, dim),
                          sync = false, shmem_size = 0)
    end
end

function forward_reference!(output, p, weights, indices)
    tables, batch, rows, dim, bag = Int.(p)
    Threads.@threads for tb in 0:(tables * batch - 1)
        t = tb ÷ batch
        o = tb * dim
        for d in 0:(dim - 1)
            s = 0.0f0
            for l in 0:(bag - 1)
                r = indices[tb * bag + l + 1]
                s += Float32(weights[(t * rows + r) * dim + d + 1])
            end
            output[o + d + 1] = Float16(s)
        end
    end
end

# Serial order of the original within each (table, column chunk): rows of a
# table are touched only by that table's bags, and columns are independent.
function backward_reference!(gw, p, indices, grad_output)
    tables, batch, rows, dim, bag = Int.(p)
    fill!(gw, Float16(0))
    chunks = cld(dim, 32)
    Threads.@threads for task in 0:(tables * chunks - 1)
        backward_ref_part!(gw, task ÷ chunks, (task % chunks) * 32, min(dim, (task % chunks) * 32 + 32),
                           batch, rows, dim, bag, indices, grad_output)
    end
end

function backward_ref_part!(gw, t, d0, d1, batch, rows, dim, bag, indices, grad_output)
    for b in 0:(batch - 1)
        tb = t * batch + b
        g = tb * dim
        for l in 0:(bag - 1)
            r = indices[tb * bag + l + 1]
            w = (t * rows + r) * dim
            for d in d0:(d1 - 1)
                gw[w + d + 1] = Float16(Float32(gw[w + d + 1]) + Float32(grad_output[g + d + 1]))
            end
        end
    end
end

function tbe_check(label, got, ref, atol = 5.0f-2)
    max_error = 0.0f0
    worst = 0
    for i in eachindex(ref)
        e = abs(Float32(got[i]) - Float32(ref[i]))
        if e > max_error
            max_error = e
            worst = i - 1
        end
    end
    ok = max_error <= atol
    @printf("%s validation: %s (max abs error %.6g at %d)\n", label, ok ? "PASS" : "FAIL", max_error, worst)
    return ok
end

function main(args)
    if length(args) != 0 && length(args) != 6
        @printf("Usage: %s [tables batch rows_per_table embedding_dim bag_size repeat]\n", PROGRAM_FILE)
        exit(1)
    end
    tables, batch, rows, dim, bag, repeat = length(args) == 6 ? parse.(Int32, args) : Int32.((8, 128, 4096, 128, 20, 20))
    if tables <= 0 || batch <= 0 || rows <= 0 || dim <= 0 || bag <= 0 || repeat <= 0
        println(stderr, "All arguments must be positive.")
        exit(1)
    end
    @printf("TBE %s: tables=%d batch=%d rows=%d D=%d bag=%d repeat=%d prec=fp16\n",
            "JACC", tables, batch, rows, dim, bag, repeat)
    p = (tables, batch, rows, dim, bag)

    weight_count = Int(tables) * Int(rows) * Int(dim)
    index_count = Int(tables) * Int(batch) * Int(bag)
    output_count = Int(tables) * Int(batch) * Int(dim)

    weights = Vector{Float16}(undef, weight_count)
    Threads.@threads for i in 0:(weight_count - 1)
        weights[i + 1] = Float16(tbe_value((i + 17) % UInt32))
    end
    indices = Vector{Int32}(undef, index_count)
    for t in 0:(tables - 1), b in 0:(batch - 1), l in 0:(bag - 1)
        i = (t * Int(batch) + b) * Int(bag) + l
        mixed = UInt64(t + 1) * 2654435761 + UInt64(b) * 97 + UInt64(l) * 13
        indices[i + 1] = (mixed % UInt64(rows)) % Int32
    end
    grad_output = Vector{Float16}(undef, output_count)
    Threads.@threads for i in 0:(output_count - 1)
        grad_output[i + 1] = Float16(0.25f0 * tbe_value((i + 991) % UInt32))
    end
    output_ref = Vector{Float16}(undef, output_count)
    forward_reference!(output_ref, p, weights, indices)
    grad_weight_ref = Vector{Float16}(undef, weight_count)
    backward_reference!(grad_weight_ref, p, indices, grad_output)

    dw = JACC.array(weights)
    di = JACC.array(indices)
    dout = JACC.array(Float16, output_count)
    dgo = JACC.array(grad_output)
    dgw = JACC.array(Float16, weight_count)

    launch_forward(p, dw, di, dout)
    fill!(dgw, Float16(0))
    launch_backward(p, di, dgo, dgw)
    output = Array(dout)
    grad_weight = Array(dgw)
    forward_ok = tbe_check("Forward", output, output_ref)
    backward_ok = tbe_check("Backward", grad_weight, grad_weight_ref)
    output = grad_weight = nothing

    for _ in 1:100
        launch_forward(p, dw, di, dout)
    end
    forward_us = elapsed_ns() do
        for _ in 1:repeat
            launch_forward(p, dw, di, dout)
        end
    end * 1.0e-3 / repeat

    fill!(dgw, Float16(0))
    for _ in 1:100
        launch_backward(p, di, dgo, dgw)
    end
    backward_us = elapsed_ns() do
        for _ in 1:repeat
            launch_backward(p, di, dgo, dgw)
        end
    end * 1.0e-3 / repeat
    @printf("Average execution time of forward kernel: %.3f (us)\n", forward_us)
    @printf("Average execution time of backward kernel: %.3f (us)\n", backward_us)
    exit(forward_ok && backward_ok ? 0 : 3)
end

main(ARGS)
