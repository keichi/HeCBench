# rle: test of cub::DeviceRunLengthEncode::Encode on int keys (1M items):
# one constant-input run, then pointer inputs with growing run lengths.
# Encode becomes generic code: a kernel counting run heads per group of 4
# items, Base.accumulate! over the counts, a kernel where each run head
# writes its key, start and the previous run's length (when that run starts
# in the same group), and a per-group fix-up kernel for the other lengths and
# the run count. The port measures these generic kernels, not cub.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cub's ConstantInputIterator: a device "array" that reads no memory
struct ConstInput{T}
    v::T
end
Base.getindex(c::ConstInput, i) = c.v

const G = 4  # consecutive items per work item

# Run-head bits of group g (bit b: item base + b starts a run); loads first
@inline function head_bits(g, n, d_in)
    base = (g - 1) * G
    p_0 = d_in[max(base, 1)]
    Base.Cartesian.@nexprs 4 b -> p_b = d_in[min(base + b, n)]
    m = base == 0 ? UInt32(1) : UInt32(0)
    Base.Cartesian.@nexprs 4 b -> (m |= (base + b <= n && p_b != p_{b-1}) ? UInt32(1) << (b - 1) : UInt32(0))
    return m, p_1, p_2, p_3, p_4
end

@inline function count_kernel(g, n, d_in, cnt)
    m, _, _, _, _ = head_bits(g, n, d_in)
    cnt[g] = Int32(count_ones(m))
end

# Run heads write their key and start (run number = heads up to and including
# the item), and the length of the run before them when it starts in this group
@inline function start_kernel(g, d_in, n, cnt, incl, unique_out, starts, lengths_out)
    m, p_1, p_2, p_3, p_4 = head_bits(g, n, d_in)
    r = incl[g] - cnt[g]
    base = Int32((g - 1) * G)
    prev = Int32(0)
    Base.Cartesian.@nexprs 4 b -> begin
        if (m >> (b - 1)) & UInt32(1) == UInt32(1)
            r += Int32(1)
            s = base + Int32(b)
            unique_out[r] = p_b
            starts[r] = s
            prev != Int32(0) && (lengths_out[r-1] = s - prev)
            prev = s
        end
    end
end

# Lengths of runs that end in another group than they start, and the count
@inline function fixup_kernel(g, n, ngroups, cnt, incl, starts, lengths_out, num_runs)
    r0 = incl[g] - cnt[g] + Int32(1)
    if cnt[g] > Int32(0) && r0 > Int32(1)
        lengths_out[r0-1] = starts[r0] - starts[r0-1]
    end
    if g == ngroups
        nr = incl[g]
        lengths_out[nr] = Int32(n + 1) - starts[nr]
        num_runs[1] = nr
    end
end

function encode!(d_in, unique_out, lengths_out, num_runs, cnt, incl, starts, n)
    ngroups = cld(n, G)
    JACC.parallel_for(range = ngroups, f = count_kernel, args = (n, d_in, cnt), sync = false, shmem_size = 0)
    accumulate!(+, incl, cnt)
    JACC.parallel_for(range = ngroups, f = start_kernel,
        args = (d_in, n, cnt, incl, unique_out, starts, lengths_out), sync = false, shmem_size = 0)
    JACC.parallel_for(range = ngroups, f = fixup_kernel,
        args = (n, ngroups, cnt, incl, starts, lengths_out, num_runs), sync = false, shmem_size = 0)
end

function initialize!(h_in, entropy_reduction, num_items, max_segment)
    max_int = typemax(UInt32)
    key = Int32(0)
    i = 0
    while i < num_items
        if max_segment < 0
            rep = num_items
        elseif max_segment < 2
            rep = 1
        else
            mt = MT19937(19937 + i)
            rep = uniform_int(mt, 0, typemax(Int32))
            for _ in 1:entropy_reduction
                rep &= uniform_int(mt, 0, typemax(Int32))
            end
            rep = unsafe_trunc(Int32, (Float64(rep) * Float64(max_segment)) / Float64(max_int))
            rep = max(1, rep)
        end
        j = i
        while j < min(i + rep, num_items)
            h_in[j+1] = key
            j += 1
        end
        i = j
        key += Int32(1)
    end
end

# Returns the number of runs; fills the unique and length references
function solve!(h_in, h_unique, h_lengths, num_items)
    num_items == 0 && return 0
    previous = h_in[1]
    len = Int32(1)
    num_runs = 0
    for i in 2:num_items
        if previous != h_in[i]
            h_unique[num_runs+1] = previous
            h_lengths[num_runs+1] = len
            num_runs += 1
            len = Int32(1)
        else
            len += Int32(1)
        end
        previous = h_in[i]
    end
    h_unique[num_runs+1] = previous
    h_lengths[num_runs+1] = len
    return num_runs + 1
end

function compare(ref, d_data, n)
    n == 0 && return 0
    h = Array(d_data)[1:n]
    for i in 1:n
        if h[i] != ref[i]
            print("INCORRECT: [", i - 1, "]: ", h[i], " != ", ref[i])
            return 1
        end
    end
    return 0
end

function test(d_in, h_unique, h_lengths, num_runs, num_items, timing_iterations)
    T = Int32
    unique_out = JACC.zeros(T, num_items)
    lengths_out = JACC.zeros(Int32, num_items)
    d_num_runs = JACC.zeros(Int32, 1)
    # temporary storage
    ngroups = cld(num_items, G)
    cnt = JACC.array(Int32, ngroups)
    incl = JACC.array(Int32, ngroups)
    starts = JACC.array(Int32, num_items)

    work() = encode!(d_in, unique_out, lengths_out, d_num_runs, cnt, incl, starts, num_items)
    work()   # warmup/correctness iteration
    JACC.synchronize()

    c0 = compare(h_unique, unique_out, num_runs)
    @printf("\t Keys %s\n", c0 != 0 ? "FAIL" : "PASS")
    c1 = compare(h_lengths, lengths_out, num_runs)
    @printf("\t Lengths %s\n", c1 != 0 ? "FAIL" : "PASS")
    c2 = compare([Int32(num_runs)], d_num_runs, 1)
    @printf("\t Count %s\n", c2 != 0 ? "FAIL" : "PASS")
    flush(stdout)

    # each iteration synchronizes, as Dispatch does
    loop() = for _ in 1:timing_iterations
        work()
        JACC.synchronize()
    end
    t = time_ns()
    loop()
    elapsed_millis = Float32((time_ns() - t) * 1.0f-6)

    if timing_iterations > 0
        avg_millis = elapsed_millis / timing_iterations
        giga_rate = Float32(num_items) / avg_millis / 1000.0f0 / 1000.0f0
        bytes_moved = ((num_items * sizeof(T)) + (num_runs * (sizeof(Int32) + sizeof(Int32)))) % Int32
        giga_bandwidth = Float32(bytes_moved) / avg_millis / 1000.0f0 / 1000.0f0
        @printf(", %.3f avg ms, %.3f billion items/s, %.3f logical GB/s", avg_millis, giga_rate, giga_bandwidth)
    end
    print("\n\n")
    flush(stdout)
    finalize(unique_out); finalize(lengths_out); finalize(d_num_runs)
    finalize(cnt); finalize(incl); finalize(starts)
end

function test_pointer(num_items, entropy_reduction, max_segment, timing_iterations)
    h_in = Vector{Int32}(undef, num_items)
    h_unique = Vector{Int32}(undef, num_items)
    h_lengths = Vector{Int32}(undef, num_items)
    initialize!(h_in, entropy_reduction, num_items, max_segment)
    num_runs = solve!(h_in, h_unique, h_lengths, num_items)
    @printf("\nTest pointer: %d items, %d segments (avg run length %.3f), {%s key, %s offset, %s length}, max_segment %d, entropy_reduction %d\n",
            num_items, num_runs, Float32(num_items) / num_runs, "i", "i", "i", max_segment, entropy_reduction)
    flush(stdout)
    d_in = JACC.array(h_in)
    test(d_in, h_unique, h_lengths, num_runs, num_items, timing_iterations)
    finalize(d_in)
end

function test_iterator(num_items, timing_iterations)
    h_unique = Vector{Int32}(undef, num_items)
    h_lengths = Vector{Int32}(undef, num_items)
    h_in = fill(Int32(1), num_items)
    num_runs = solve!(h_in, h_unique, h_lengths, num_items)
    @printf("\nTest iterator: on %d items, %d segments (avg run length %.3f), {%s key, %s offset, %s length}\n",
            num_items, num_runs, Float32(num_items) / num_runs, "i", "i", "i")
    flush(stdout)
    test(ConstInput(Int32(1)), h_unique, h_lengths, num_runs, num_items, timing_iterations)
end

function test_size(num_items, timing_iterations)
    num_items < 0 && (num_items = 1000000)
    test_iterator(num_items, timing_iterations)
    max_seg_limit = min(num_items, 1 << 16)
    max_segment = 1
    entropy_reduction = 0
    while max_segment <= max_seg_limit
        test_pointer(num_items, entropy_reduction, max(1, max_segment), timing_iterations)
        max_segment <<= 4
        entropy_reduction += 1
    end
end

function main(args)
    num_items = -1
    timing_iterations = 0
    for a in args
        startswith(a, "--n=") && (num_items = parse(Int, a[5:end]))
        startswith(a, "--i=") && (timing_iterations = parse(Int, a[5:end]))
        if a == "--help"
            @printf("%s [--n=<input items> [--i=<timing iterations> [--v] \n", PROGRAM_FILE)
            exit(0)
        end
    end
    print("\n")
    test_size(num_items, timing_iterations)
end

main(ARGS)
