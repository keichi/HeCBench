# mtf: move-to-front transform driven from the host, one device search per step.
# Ported from mtf-cuda. Usage: julia --project=../jacc-common main.jl <string length> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# thrust::find -> a tiny JACC kernel: atomic min of the matching positions in
# d[from:n], copied back to the host. GPUArrays' findfirst (an ordered mapreduce)
# was 5x slower than thrust here.
@inline function find_kernel(i, d, from::Int32, c::Int8, res)
    k = from + (i - 1) % Int32
    @inbounds d[k] == c && JACC.@atomic :monotonic res[1] min k
    return nothing
end

const NOT_FOUND = Int32[typemax(Int32)]

# 1-based position of the first c in d[from:n], or n + 1
function dfind(d, from, n, c, res, hres)
    from > n && return n + 1
    copyto!(res, NOT_FOUND)
    JACC.parallel_for(range = n - from + 1, f = find_kernel, args = (d, Int32(from), c, res),
                      sync = false, shmem_size = 0)
    copyto!(hres, res)
    return hres[1] == typemax(Int32) ? n + 1 : Int(hres[1])
end

function mtf(word::Vector{Int8})
    h_list = zeros(Int8, 256)
    d_list = JACC.zeros(Int8, 256)
    d_word = JACC.array(word)
    one = Int8[0]
    res = JACC.array(Int32, 1)
    hres = Int32[0]

    for counter in 1:length(word)
        copyto!(d_list, h_list)
        w = word[counter]
        pos = dfind(d_list, 1, 256, w, res, hres)  # 1-based position, 257 = not found
        if h_list[1] != w
            # shift [begin, iter) right by one; the original copies 256 bytes into
            # h_list + 1 when w is new, one past the end (UB): drop that byte.
            n = min(pos - 1, 255)
            n > 0 && copyto!(h_list, 2, d_list, 1, n)
            h_list[1] = w
        end
    end

    n = length(word)
    for counter in 0:255
        c = h_list[counter+1]
        p = dfind(d_word, 1, n, c, res, hres)
        while p <= n
            one[1] = counter % Int8  # *iter = counter (size_t to char)
            copyto!(d_word, p, one, 1, 1)
            p = dfind(d_word, p + 1, n, c, res, hres)
        end
    end

    return Array(d_word)
end

function reference(word::Vector{Int8})
    list = zeros(Int8, 256)
    d_list = zeros(Int8, 256)
    d_word = copy(word)
    for counter in 1:length(word)
        copyto!(d_list, list)
        w = d_word[counter]
        pos = something(findfirst(==(w), d_list), 257)
        if d_list[1] != w
            n = min(pos - 1, 255)  # same past-the-end copy as above
            n > 0 && copyto!(list, 2, d_list, 1, n)
            list[1] = w
        end
    end
    copyto!(d_list, list)
    for counter in 0:255
        for k in eachindex(d_word)
            d_word[k] == d_list[counter+1] && (d_word[k] = counter % Int8)
        end
    end
    return d_word
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <string length> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    len = parse(Int, args[1])
    repeat = parse(Int, args[2])
    a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

    g = CRand(123)
    word = Int8[a[crand(g) % 52 + 1] for _ in 1:len]

    d_result = mtf(word)  # also the JIT warm-up, as in the original
    h_result = reference(word)
    if d_result == h_result
        println("PASS")
    else
        if len < 16
            print("host: ")
            foreach(x -> print(x, " "), h_result)
            print("\ndevice: ")
            foreach(x -> print(x, " "), d_result)
            println()
        end
        println("FAIL")
        return 1
    end

    start = time_ns()
    for i in 1:repeat
        mtf(word)
    end
    t = time_ns() - start  # mtf ends with a device-to-host copy, as in the original
    @printf("Average execution time: %g (s)\n", (t * 1.0f-9) / repeat)
    return 0
end

exit(main(ARGS))
