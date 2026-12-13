# babelstream: STREAM-like bandwidth kernels (copy, mul, add, triad, dot, nstream)
# in float and double. Ported from babelstream-cuda (the -omp text matches).
# Usage: julia --project=../jacc-common main.jl [-s SIZE] [-n NUM]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TBSIZE = 256
const DOT_NUM_BLOCKS = 256
const SCALAR = 0.4

@inline function init_kernel(i, a, b, c, initA, initB, initC)
    @inbounds a[i] = initA
    @inbounds b[i] = initB
    @inbounds c[i] = initC
    return nothing
end
@inline copy_kernel(i, a, c) = (@inbounds c[i] = a[i]; nothing)
@inline mul_kernel(i, b, c) = (@inbounds b[i] = eltype(b)(SCALAR) * c[i]; nothing)
@inline add_kernel(i, a, b, c) = (@inbounds c[i] = a[i] + b[i]; nothing)
@inline triad_kernel(i, a, b, c) = (@inbounds a[i] = b[i] + eltype(a)(SCALAR) * c[i]; nothing)
@inline nstream_kernel(i, a, b, c) = (@inbounds a[i] += b[i] + eltype(a)(SCALAR) * c[i]; nothing)

# dot_kernel: the original's DOT_NUM_BLOCKS x TBSIZE threads each sum a
# grid-strided slice, then reduce per block in shared memory. Here each work
# item stores its slice sum to partial[local * NB + block] and a second launch
# folds each block's TBSIZE partials (serially, not as a tree).
@inline function dot_partial_kernel(i, a, b, partial, array_size::Int32)
    gid = (i - 1) % Int32
    blk, loc = divrem(gid, Int32(TBSIZE))
    s = zero(eltype(a))
    k = gid
    stride = Int32(TBSIZE * DOT_NUM_BLOCKS)
    while k < array_size
        @inbounds s += a[k + 1] * b[k + 1]
        k += stride
    end
    @inbounds partial[loc * Int32(DOT_NUM_BLOCKS) + blk + 1] = s
    return nothing
end

@inline function dot_fold_kernel(i, partial, sum)
    s = zero(eltype(sum))
    for l in Int32(0):Int32(TBSIZE - 1)
        @inbounds s += partial[l * Int32(DOT_NUM_BLOCKS) + i]
    end
    @inbounds sum[i] = s
    return nothing
end

launch(n, f, args) = JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0)

function dot(da, db, partial, dsum, sums, n)
    launch(TBSIZE * DOT_NUM_BLOCKS, dot_partial_kernel, (da, db, partial, Int32(n)))
    launch(DOT_NUM_BLOCKS, dot_fold_kernel, (partial, dsum))
    copyto!(sums, 1, dsum, 1, DOT_NUM_BLOCKS)
    s = zero(eltype(sums))
    for i in 1:DOT_NUM_BLOCKS
        s += sums[i]
    end
    return s
end

function run(::Type{T}, n::Int, num_times::Int) where {T}
    println("Running kernels ", num_times, " times")
    n % TBSIZE != 0 && error("Array size must be a multiple of $TBSIZE")

    da = JACC.array(T, n)
    db = JACC.array(T, n)
    dc = JACC.array(T, n)
    dsum = JACC.array(T, DOT_NUM_BLOCKS)
    partial = JACC.array(T, TBSIZE * DOT_NUM_BLOCKS)
    sums = Vector{T}(undef, DOT_NUM_BLOCKS)

    println(T == Float32 ? "Precision: float" : "Precision: double")
    sz = n * sizeof(T)
    @printf("Array size: %.1f MB (=%.1f GB)\n", sz * 1.0e-6, sz * 1.0e-9)
    @printf("Total size: %.1f MB (=%.1f GB)\n", 3.0 * sz * 1.0e-6, 3.0 * sz * 1.0e-9)

    sync() = JACC.synchronize()
    launch(n, init_kernel, (da, db, dc, T(0.1), T(0.2), T(0.0))); sync()

    # simulation-based validation
    ha = fill(T(0.1), n)
    hb = fill(T(0.2), n)
    hc = Vector{T}(undef, n)
    hd = Vector{T}(undef, n)

    launch(n, copy_kernel, (da, dc)); sync()
    launch(n, mul_kernel, (db, dc)); sync()
    launch(n, add_kernel, (da, db, dc)); sync()
    launch(n, triad_kernel, (da, db, dc)); sync()
    sum_d = dot(da, db, partial, dsum, sums, n)
    launch(n, nstream_kernel, (da, db, dc)); sync()

    for i in 1:n
        hc[i] = ha[i]
        hb[i] = T(hc[i] * SCALAR)
        hc[i] = ha[i] + hb[i]
        ha[i] = T(hb[i] + SCALAR * hc[i])
    end
    sum_r = 0.0
    for i in 1:n
        sum_r += ha[i] * hb[i]
    end
    for i in 1:n
        ha[i] = T(ha[i] + (hb[i] + SCALAR * hc[i]))
    end
    copyto!(hd, 1, da, 1, n)
    ok = true
    if abs(sum_r - sum_d) >= 1
        @printf("dot: %g %g\n", sum_r, sum_d)
        ok = false
    end
    for i in 1:n
        if abs(hd[i] - ha[i]) > 1e-3
            @printf("a: %g %g\n", hd[i], ha[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    timings = [Float64[] for _ in 1:6]
    ops = (() -> (launch(n, copy_kernel, (da, dc)); sync()),
           () -> (launch(n, mul_kernel, (db, dc)); sync()),
           () -> (launch(n, add_kernel, (da, db, dc)); sync()),
           () -> (launch(n, triad_kernel, (da, db, dc)); sync()),
           () -> dot(da, db, partial, dsum, sums, n),
           () -> (launch(n, nstream_kernel, (da, db, dc)); sync()))
    for k in 1:num_times
        for (j, op) in enumerate(ops)
            push!(timings[j], elapsed_ns(op) * 1.0e-9)
        end
    end

    @printf("%-12s%-12s%-12s%-12s%-12s\n", "Function", "MBytes/sec", "Min (sec)", "Max", "Average")
    labels = ("Copy", "Mul", "Add", "Triad", "Dot", "Nstream")
    sizes = (2, 2, 3, 3, 2, 4) .* (sizeof(T) * n)
    for i in 1:6
        t = @view timings[i][2:end]  # ignore the first result
        tmin, tmax = extrema(t)
        average = sum(t) / (num_times - 1)
        bandwidth = 1.0e-6 * sizes[i] / tmin
        @printf("%-12s%-12.3f%-12.5f%-12.5f%-12.5f\n", labels[i], bandwidth, tmin, tmax, average)
    end
    println()
end

function main(args)
    n = 33554432
    num_times = 100
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--arraysize" || a == "-s"
            i += 1
            v = i <= length(args) ? tryparse(Int32, args[i]) : nothing
            if v === nothing || v <= 0
                println(stderr, "Invalid array size.")
                exit(1)
            end
            n = Int(v)
        elseif a == "--numtimes" || a == "-n"
            i += 1
            v = i <= length(args) ? tryparse(UInt32, args[i]) : nothing
            if v === nothing
                println(stderr, "Invalid number of times.")
                exit(1)
            end
            if v < 2
                println(stderr, "Number of times must be 2 or more")
                exit(1)
            end
            num_times = Int(v)
        elseif a == "--help" || a == "-h"
            println()
            println("Usage: main.jl [OPTIONS]")
            println()
            println("Options:")
            println("  -h  --help               Print the message")
            println("  -s  --arraysize  SIZE    Use SIZE elements in the array")
            println("  -n  --numtimes   NUM     Run the test NUM times (NUM >= 2)")
            println()
            exit(0)
        else
            println(stderr, "Unrecognized argument '", a, "' (try '--help')")
            exit(1)
        end
        i += 1
    end
    run(Float32, n, num_times)
    run(Float64, n, num_times)
end

main(ARGS)
