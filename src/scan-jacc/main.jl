# scan: exclusive prefix sum of independent N-element blocks (N = 128 ... 2048)
# for char, short, int and long elements.
# Ported from scan-cuda (scan-omp is the same program).
# Usage: julia --project=../jacc-common main.jl <number of elements> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels scan each N-element block in shared memory (Blelloch
# up/down sweeps, one with bank-conflict-avoiding padding). JACC has no
# block-local shared memory, so the port splits each block into chunks of
# one 32-byte sector (chunk(T) elements): one launch sums each chunk, a
# second one adds the sums of the earlier chunks of the same block and writes
# the chunk's exclusive scan serially. Both CUDA kernels (scan, scan_bcao)
# map to this same code. Integer sums wrap like the C types, so the result
# is exact.
@inline chunk(::Type{T}) where {T} = Int32(32 ÷ sizeof(T))

@inline function chunk_sum_kernel(i, csum, g_idata)
    T = eltype(csum)
    base = ((i - 1) % Int32) * chunk(T)
    s = zero(T)
    @inbounds for k in Int32(1):chunk(T)
        s += g_idata[base + k]
    end
    @inbounds csum[i] = s
    return nothing
end

@inline function chunk_scan_kernel(i, g_odata, g_idata, csum, cpb::Int32)
    c = (i - 1) % Int32
    first = c - c % cpb  # first chunk of this block
    T = eltype(csum)
    s = zero(T)
    @inbounds for k in first:(c - Int32(1))
        s += csum[k + Int32(1)]
    end
    base = c * chunk(T)
    @inbounds for k in Int32(1):chunk(T)
        g_odata[base + k] = s
        s += g_idata[base + k]
    end
    return nothing
end

function scan!(d_out, d_in, csum, N)
    nchunks = length(csum)
    JACC.parallel_for(range = nchunks, f = chunk_sum_kernel, args = (csum, d_in), sync = false, shmem_size = 0)
    JACC.parallel_for(range = nchunks, f = chunk_scan_kernel, args = (d_out, d_in, csum, Int32(N) ÷ chunk(eltype(csum))),
                      sync = false, shmem_size = 0)
end

function verify(cpu_out, gpu_out, n)
    error = cpu_out != gpu_out
    if error
        for i in 1:n
            if cpu_out[i] != gpu_out[i]
                @printf("@%d: %f != %f\n", i - 1, Float64(cpu_out[i]), Float64(gpu_out[i]))
                break
            end
        end
    end
    println(error ? "FAIL" : "PASS")
end

# srand(123); in[n] = rand() % 5 + 1 depends only on nelems: generate once.
const INPUTS = Dict{Int,Vector{Int8}}()
function input_values(nelems)
    get!(INPUTS, nelems) do
        g = CRand(123)
        Int8[crand(g) % 5 + 1 for _ in 1:nelems]
    end
end

function run_test(::Type{T}, N, n, repeat, timing) where {T}
    num_blocks = (n + N - 1) ÷ N
    nelems = num_blocks * N

    vals = input_values(nelems)
    in = Vector{T}(undef, nelems)
    in .= vals
    gpu_out = Vector{T}(undef, nelems)
    cpu_out = Vector{T}(undef, nelems)
    if !timing  # the reference is only compared in the verification pass
        for b in 0:(num_blocks - 1)
            o = b * N
            cpu_out[o + 1] = zero(T)
            for i in 2:N
                cpu_out[o + i] = cpu_out[o + i - 1] + in[o + i - 1]
            end
        end
    end

    d_in = JACC.array(in)
    d_out = JACC.array(T, nelems)
    csum = JACC.array(T, nelems ÷ Int(chunk(T)))

    t = Int(elapsed_ns() do
        for _ in 1:repeat
            scan!(d_out, d_in, csum, N)
        end
    end)  # Int: elapsed_ns is a UInt64, the difference below can be negative
    if timing
        @printf("Element size in bytes is %d. Average execution time of scan (w/  bank conflicts): %f (us)\n",
                sizeof(T), Float32(t * 1.0f-3) / repeat)
    end
    copyto!(gpu_out, 1, d_out, 1, nelems)
    timing || verify(cpu_out, gpu_out, nelems)

    # bcao: same port (see above)
    bcao_t = Int(elapsed_ns() do
        for _ in 1:repeat
            scan!(d_out, d_in, csum, N)
        end
    end)  # Int: elapsed_ns is a UInt64, the difference below can be negative
    if timing
        @printf("Element size in bytes is %d. Average execution time of scan (w/o bank conflicts): %f (us). ",
                sizeof(T), Float32(bcao_t * 1.0f-3) / repeat)
        @printf("Reduce the time by %.1f%%\n", (t - bcao_t) * 1.0 / t * 100)
    end
    copyto!(gpu_out, 1, d_out, 1, nelems)
    timing || verify(cpu_out, gpu_out, nelems)

    finalize(d_in); finalize(d_out); finalize(csum)
end

function run(N, n, repeat)
    for i in 0:1
        report_timing = i > 0
        @printf("\nThe number of elements to scan in a thread block: %d\n", N)
        for T in (Int8, Int16, Int32, Int64)
            run_test(T, N, n, repeat, report_timing)
        end
    end
    GC.gc()
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of elements> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n = parse(Int, args[1])
    repeat = parse(Int, args[2])
    for N in (128, 256, 512, 1024, 2048)
        run(N, n, repeat)
    end
end

main(ARGS)
