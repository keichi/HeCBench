import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# thrust::sort -> Base.sort!, thrust::sort_by_key -> sortperm! plus a gather
# of keys and values (both generic AcceleratedKernels sorts, see the note).

# helper_string.h: flags are -name or --name, values -name=value
function cmd_flag(args, name)
    for a in args
        s = lstrip(a, '-')
        (s == name || startswith(s, name * "=")) && return true
    end
    return false
end
function cmd_int(args, name)
    for a in args
        s = lstrip(a, '-')
        startswith(s, name * "=") || continue
        m = match(r"^[+-]?\d+", s[length(name)+2:end])
        return m === nothing ? 0 : parse(Int, m.match)
    end
    return 0
end

@inline function gather_kernel(i, ok, ov, k, v, p)
    @inbounds j = p[i]
    @inbounds ok[i] = k[j]
    @inbounds ov[i] = v[j]
end

function test_sort(::Type{T}, float_keys, args) where {T}
    keybits = 32
    num_elements = 1048576
    keys_only = cmd_flag(args, "keysonly")
    quiet = cmd_flag(args, "quiet")

    if cmd_flag(args, "n")
        cmd_val = cmd_int(args, "n")
        num_elements = cmd_val
        if cmd_val < 0
            @printf("Error: elements must be > 0, elements=%d is invalid\n", cmd_val)
            exit(0)
        end
    end
    if cmd_flag(args, "keybits")
        keybits = cmd_int(args, "keybits")
        if keybits <= 0
            @printf("Error: keybits must be > 0, keybits=%d is invalid\n", keybits)
            exit(0)
        end
    end

    num_iterations = num_elements >= 16777216 ? 10 : 100
    cmd_flag(args, "iterations") && (num_iterations = cmd_int(args, "iterations"))

    if cmd_flag(args, "help")
        println("Command line:\nradixSortThrust [-option]")
        println("Valid options:")
        println("-n=<N>        : number of elements to sort")
        println("-keybits=bits : keybits must be > 0")
        println("-keysonly     : only sort an array of keys (default sorts key-value pairs)")
        println("-float        : use 32-bit float keys (default is 32-bit unsigned int)")
        println("-quiet        : Output only the number of elements and the time to sort")
        println("-help         : Output a help message")
        exit(0)
    end

    quiet || @printf("\nSorting %d %d-bit %s keys %s\n\n", num_elements, keybits,
                     float_keys ? "float" : "unsigned int",
                     keys_only ? "(only)" : "and values")

    h_keys = Vector{T}(undef, num_elements)
    rng = MT19937(19937)
    if float_keys
        for i in 1:num_elements
            h_keys[i] = uniform_float(rng, 0.0f0, 1.0f0)
        end
    else
        # uniform_int_distribution<unsigned>(0, UINT_MAX): range equals the
        # engine's, so libstdc++ returns the raw draw
        for i in 1:num_elements
            h_keys[i] = rng()
        end
    end
    h_values = keys_only ? UInt32[] : UInt32.(0:num_elements-1)

    d_keys = JACC.array(T, num_elements)
    if keys_only
        sort_once = () -> sort!(d_keys)
    else
        d_values = JACC.array(UInt32, num_elements)
        perm = JACC.array(Int32, num_elements)
        out_keys = JACC.array(T, num_elements)
        out_values = JACC.array(UInt32, num_elements)
        sort_once = () -> begin
            sortperm!(perm, d_keys)
            JACC.parallel_for(range = num_elements, f = gather_kernel,
                              args = (out_keys, out_values, d_keys, d_values, perm),
                              sync = false, shmem_size = 0)
        end
    end

    total_time = 0.0
    for it in 0:num_iterations  # it == 0: untimed JIT warm-up
        copyto!(d_keys, h_keys)
        keys_only || copyto!(d_values, h_values)
        t = elapsed_ns(sort_once)
        it > 0 && (total_time += t)
    end
    total_time = total_time * Float64(1.0f-9) / num_iterations

    @printf("Throughput = %.4f MElements/s, Time = %.5f s\n",
            Float32(1.0f-6 * num_elements) / total_time, total_time)

    h_sorted = Array(keys_only ? d_keys : out_keys)
    return issorted(h_sorted)
end

function main(args)
    println("main.jl Starting...\n")
    ok = cmd_flag(args, "float") ? test_sort(Float32, true, args) :
                                   test_sort(UInt32, false, args)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
