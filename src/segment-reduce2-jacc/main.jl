# segment-reduce2: segmented Sum/Min/Max over Zipf-sized int64 segments (cub::DeviceSegmentedReduce
# in the original). Ported from segment-reduce2-cuda.
# Usage: julia --project=../jacc-common main.jl <multiplier> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- zipf.h ----
const kZipfS = 1.2
const kSeed = 123

cpow(x::Float64, y::Float64) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)

# std::shuffle (libstdc++) with std::mt19937: two swaps per draw when n * n fits
# the engine's range (copied from present-jacc), otherwise one draw per swap.
function cpp_shuffle!(a, g)
    n = length(a)
    n == 0 && return a
    if typemax(UInt32) ÷ UInt64(n) < UInt64(n)
        for i in 1:n-1
            j = uniform_int(g, 0, i)
            a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        end
        return a
    end
    i = 1  # 0-based index of the next element to swap
    if n % 2 == 0
        j = uniform_int(g, 0, 1)
        a[i + 1], a[j + 1] = a[j + 1], a[i + 1]
        i += 1
    end
    while i != n
        swap_range = i + 1
        x = uniform_int(g, 0, swap_range * (swap_range + 1) - 1)
        j1, j2 = x ÷ (swap_range + 1), x % (swap_range + 1)
        a[i + 1], a[j1 + 1] = a[j1 + 1], a[i + 1]
        i += 1
        a[i + 1], a[j2 + 1] = a[j2 + 1], a[i + 1]
        i += 1
    end
    return a
end

function make_zipf_problem(num_items::Int64)
    n_nonzero = min(num_items, max(Int64(256), num_items ÷ 64))
    num_empty = max(Int64(1), n_nonzero ÷ 20)
    num_segments = n_nonzero + num_empty

    w = Vector{Float64}(undef, n_nonzero)
    sumw = 0.0
    for i in 0:n_nonzero-1
        w[i+1] = 1.0 / cpow(Float64(i + 1), kZipfS)
        sumw += w[i+1]
    end

    lengths = zeros(Int64, num_segments)
    assigned = Int64(0)
    for i in 1:n_nonzero
        take = max(Int64(1), unsafe_trunc(Int64, w[i] / sumw * Float64(num_items)))
        lengths[i] = take
        assigned += take
    end
    if assigned < num_items
        lengths[1] += num_items - assigned
    elseif assigned > num_items
        extra = assigned - num_items
        i = 1
        while extra > 0 && i <= n_nonzero
            take = min(lengths[i] - 1, extra)
            lengths[i] -= take
            extra -= take
            i += 1
        end
    end

    rng = MT19937(kSeed)
    cpp_shuffle!(lengths, rng)

    offsets = Vector{Int64}(undef, num_segments + 1)
    offsets[1] = 0
    min_nz = typemax(Int64)
    max_nz = Int64(0)
    nz_sum = Int64(0)
    nz_count = Int64(0)
    for i in 1:num_segments
        offsets[i+1] = offsets[i] + lengths[i]
        if lengths[i] > 0
            min_nz = min(min_nz, lengths[i])
            max_nz = max(max_nz, lengths[i])
            nz_sum += lengths[i]
            nz_count += 1
        end
    end
    avg_nz = nz_count != 0 ? Float64(nz_sum) / nz_count : 0.0

    values = Vector{Int64}(undef, num_items)
    for i in 1:num_items
        values[i] = uniform_int(rng, 1, 16)
    end
    return (; num_items, num_segments, num_empty, min_nz, max_nz, avg_nz, offsets, values)
end

function print_problem(p)
    @printf("num_items = %lld\n", p.num_items)
    @printf("num_segments = %lld (empty = %lld, zipf_s = %.1f)\n", p.num_segments, p.num_empty, kZipfS)
    @printf("nonzero group size min/avg/max = %lld / %.1f / %lld\n", p.min_nz, p.avg_nz, p.max_nz)
end

function cpu_segmented(p)
    n = p.num_segments
    sum = zeros(Int64, n)
    mn = fill(typemax(Int64), n)
    mx = fill(typemin(Int64), n)
    Threads.@threads for s in 1:n
        b, e = p.offsets[s], p.offsets[s+1]
        b == e && continue
        ssum, smin, smax = Int64(0), typemax(Int64), typemin(Int64)
        for i in b+1:e
            v = p.values[i]
            ssum += v
            smin = min(smin, v)
            smax = max(smax, v)
        end
        sum[s], mn[s], mx[s] = ssum, smin, smax
    end
    return sum, mn, mx
end

function count_errors(got, ref, op)
    errors = 0
    for i in eachindex(ref)
        if got[i] != ref[i]
            errors += 1
            errors < 10 && @printf("%s segment %lld got %lld expected %lld\n", op, i - 1, got[i], ref[i])
        end
    end
    errors > 0 && @printf("%s: segmented reduction does not agree with the reference! %d errors!\n", op, errors)
    println(errors == 0 ? "PASS" : "FAIL")
    return errors
end

# ---- device: cub::DeviceSegmentedReduce becomes two JACC launches ----
# Segments range from 1 to ~50M items, so one item per segment would serialise
# the longest one. Instead each item reduces a fixed CHUNK of the input, finds
# its first segment by binary search over the offsets, and folds each
# (segment, chunk) piece into the output with an atomic (int64 add/min/max are
# native). The output is first set to the op's identity, which is also cub's
# result for empty segments.
const CHUNK = 64

@inline identity_of(::typeof(+)) = Int64(0)
@inline identity_of(::typeof(min)) = typemax(Int64)
@inline identity_of(::typeof(max)) = typemin(Int64)

@inline init_kernel(i, out, v) = (@inbounds out[i] = v; nothing)

@inline function seg_kernel(i, op, d_in, d_out, d_offsets, num_segments::Int64, num_items::Int64)
    start = (i - 1) * Int64(CHUNK)          # 0-based
    stop = min(start + Int64(CHUNK), num_items)
    # last segment s (0-based) with offsets[s] <= start: non-empty, contains start
    lo, hi = Int64(0), num_segments - 1
    while lo < hi
        mid = (lo + hi + 1) >> 1
        @inbounds if d_offsets[mid + 1] <= start
            lo = mid
        else
            hi = mid - 1
        end
    end
    s = lo
    k = start
    while k < stop
        @inbounds e = min(d_offsets[s + 2], stop)
        if e > k
            acc = identity_of(op)
            for j in k+1:e
                @inbounds acc = op(acc, d_in[j])
            end
            JACC.@atomic :monotonic d_out[s + 1] op acc
        end
        k = e
        s += 1
    end
    return nothing
end

function seg_reduce!(op, d_in, d_out, d_offsets, num_segments, num_items)
    JACC.parallel_for(range = Int(num_segments), f = init_kernel, args = (d_out, identity_of(op)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = cld(Int(num_items), CHUNK), f = seg_kernel,
                      args = (op, d_in, d_out, d_offsets, num_segments, num_items),
                      sync = false, shmem_size = 0)
end

function bench_op(name, op, d_in, d_out, d_offsets, num_segments, num_items, repeat, ref)
    seg_reduce!(op, d_in, d_out, d_offsets, num_segments, num_items)  # the original's untimed call
    t = elapsed_ns() do
        for i in 1:repeat
            seg_reduce!(op, d_in, d_out, d_offsets, num_segments, num_items)
        end
    end
    @printf("%s throughput = %f (G/s)\n", name, 1.0f0 * num_items * repeat / t)
    h_out = Array(d_out)
    count_errors(h_out, ref, name)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <multiplier> <repeat>\n", PROGRAM_FILE)
        println("The total number of elements is 16384 x multiplier")
        return 1
    end
    multiplier = parse(Int32, args[1])
    repeat = parse(Int, args[2])
    num_items = 16384 * Int64(multiplier)
    num_items <= 0 && return 0

    p = make_zipf_problem(num_items)
    print_problem(p)
    ref_sum, ref_min, ref_max = cpu_segmented(p)

    d_in = JACC.array(p.values)
    d_out = JACC.array(Int64, Int(p.num_segments))
    d_offsets = JACC.array(p.offsets)

    bench_op("cub::DeviceSegmentedReduce::Sum", +, d_in, d_out, d_offsets, p.num_segments, num_items, repeat, ref_sum)
    bench_op("cub::DeviceSegmentedReduce::Min", min, d_in, d_out, d_offsets, p.num_segments, num_items, repeat, ref_min)
    bench_op("cub::DeviceSegmentedReduce::Max", max, d_in, d_out, d_offsets, p.num_segments, num_items, repeat, ref_max)
    return 0
end

exit(main(ARGS))
