# threadcpy: vectorized device-to-device copy, 1-16 elements per thread, for
# int, short and char. Ported from threadcpy-cuda. Usage: julia --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = 256

# One work item per CUDA thread: copies vec_size elements at index, one vector
# load/store (data_t) when whole, scalars in the tail.
@inline function threads_copy_kernel(i, in, out, in_vec, out_vec, n, ::Val{V}) where {V}
    index = (i - 1) * V
    index >= n && return nothing
    remaining = n - index
    if remaining < V
        for k in index:n-1
            @inbounds out[k+1] = in[k+1]
        end
    else
        @inbounds out_vec[i] = in_vec[i]
    end
    return nothing
end

function test_threads_copy(::Val{V}, ::Type{T}, n, repeat, g) where {V,T}
    block_work_size = BLOCK_SIZE * V
    num_blocks = cld(n, block_work_size)
    # padded to the whole launch grid, so a store past n is detected
    alloc_n = num_blocks * block_work_size

    in_h = Vector{T}(undef, alloc_n)
    out_h = Vector{T}(undef, alloc_n)
    for i in 1:n
        in_h[i] = (crand(g) % 127) % T
    end
    for i in n+1:alloc_n
        in_h[i] = T(127)
    end

    in_d = JACC.array(in_h)
    out_d = JACC.array(fill(T(-1), alloc_n))  # cudaMemset(0xFF)
    VT = NTuple{V,VecElement{T}}
    in_vec = reinterpret(VT, in_d)
    out_vec = reinterpret(VT, out_d)
    nitems = num_blocks * BLOCK_SIZE
    launch() = JACC.parallel_for(range = nitems, f = threads_copy_kernel,
        args = (in_d, out_d, in_vec, out_vec, n, Val(V)), sync = false, threads = BLOCK_SIZE, shmem_size = 0)

    # warmup and verify
    for i in 1:100
        launch()
    end
    copyto!(out_h, out_d)

    ok = view(out_h, 1:n) == view(in_h, 1:n)
    for i in n+1:alloc_n
        if out_h[i] != T(-1)
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    t = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    avg_time_ms = Float32(t * 1e-6 / repeat)
    total_GBytes = Float32(2 * n * sizeof(T) / 1000.0 / 1000.0)
    @printf("Average kernel execution time (ms):%g Throughput:%g GB/s\n", avg_time_ms, total_GBytes / avg_time_ms)

    finalize(in_d); finalize(out_d)
    return ok
end

function main(argv)
    if length(argv) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, argv[1])
    ok = true

    println("1GB threads copy test ...")
    numel = 1024 * 1024 * 256 + 2
    g = CRand(19937)

    for (T, name, m) in ((Int32, "int", 1), (Int16, "short", 2), (Int8, "char", 4))
        for V in (1, 2, 4, 8, 16)
            print(name, V, ": ")
            ok &= test_threads_copy(Val(V), T, numel * m, repeat, g)
            GC.gc()
        end
    end
    exit(ok ? 0 : 1)
end

main(ARGS)
