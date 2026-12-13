# sobol: Sobol quasi-random number generator (Bratley-Fox, Joe-Kuo direction numbers).
# Ported from sobol-omp / sobol-cuda. Usage: julia --project=../jacc-common main.jl NVECTORS NDIMS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const N_DIRECTIONS = 32
const K_2POWNEG32 = 2.3283064f-10
const THREADS = 128

# The joe-kuo-6.10200 table is read from the original's source (10200 entries):
# (degree, a, m) per dimension.
function read_primitives(n)
    src = read(joinpath(@__DIR__, "..", "sobol-cuda", "sobol_primitives.cu"), String)
    prims = Tuple{Int,UInt32,Vector{UInt32}}[]
    for m in eachmatch(r"\{(\d+), (\d+), (\d+), \{([^}]*)\}\}", src)
        ms = isempty(strip(m[4])) ? UInt32[] : parse.(UInt32, split(m[4], ","))
        push!(prims, (parse(Int, m[2]), parse(UInt32, m[3]), ms))
        length(prims) == n && break
    end
    @assert length(prims) == n "sobol_primitives has fewer than $n entries"
    return prims
end

function init_directions!(v, n_dimensions)
    prims = read_primitives(n_dimensions)
    for dim in 0:n_dimensions-1
        o = dim * N_DIRECTIONS  # 0-based offset of this dimension
        if dim == 0
            for i in 0:N_DIRECTIONS-1
                v[o+i+1] = UInt32(1) << (31 - i)
            end
        else
            d, a, m = prims[dim+1]
            for i in 0:d-1
                v[o+i+1] = m[i+1] << (31 - i)
            end
            for i in d:N_DIRECTIONS-1
                v[o+i+1] = v[o+i-d+1] ⊻ (v[o+i-d+1] >> d)
                for j in 1:d-1
                    v[o+i+1] ⊻= ((a >> (d - 1 - j)) & UInt32(1)) * v[o+i-j+1]
                end
            end
        end
    end
end

# One work item per CUDA thread (dimension = blockIdx.y): X carries along the
# grid-stride loop. The 32 direction numbers CUDA stages in shared memory are
# read from global memory (a cache).
@inline function sobol_kernel(t, n_vectors::UInt32, nthr::Int32, dirs, out)
    tt = (t - 1) % Int32
    dim, i0 = divrem(tt, nthr)
    vo = dim * Int32(N_DIRECTIONS)
    oo = Int(dim) * Int(n_vectors)
    stride = nthr
    g = reinterpret(UInt32, i0 ⊻ (i0 >> 1))
    X = UInt32(0)
    nb = trailing_zeros(stride) % UInt32  # __ffs(stride) - 1
    k = UInt32(0)
    @inbounds while k < nb
        mask = -(g & UInt32(1))
        X ⊻= mask & dirs[vo+k+1]
        g >>= 1
        k += UInt32(1)
    end
    if reinterpret(UInt32, i0) < n_vectors
        @inbounds out[oo+i0+1] = Float32(X) * K_2POWNEG32
    end
    @inbounds v_log2stridem1 = dirs[vo+nb]   # v[__ffs(stride) - 2]
    v_stridemask = reinterpret(UInt32, stride - Int32(1))
    s = reinterpret(UInt32, stride)
    i = reinterpret(UInt32, i0) + s
    @inbounds while i < n_vectors
        X ⊻= v_log2stridem1 ⊻ dirs[vo+trailing_zeros(~((i - s) | v_stridemask))+1]
        out[oo+Int(i)+1] = Float32(X) * K_2POWNEG32
        i += s
    end
    return nothing
end

function sobol_gpu(repeat, n_vectors, n_dimensions, d_dirs, d_out)
    gx = n_dimensions < 4 * 24 ? 4 * 24 : 1
    if gx > n_vectors ÷ THREADS
        gx = (n_vectors + THREADS - 1) ÷ THREADS
    end
    target = gx
    gx = 1
    while gx < target
        gx *= 2
    end
    nthr = Int32(gx * THREADS)
    nv = UInt32(n_vectors)
    launch() = JACC.parallel_for(range = Int(nthr) * n_dimensions, f = sobol_kernel,
                                 args = (nv, nthr, d_dirs, d_out), sync = false,
                                 shmem_size = 0, threads = THREADS)
    launch()  # JIT warm-up (idempotent)
    return Float64(elapsed_ns(() -> for _ in 1:repeat
        launch()
    end))
end

function sobol_cpu!(output, n_vectors, n_dimensions, v)
    for d in 0:n_dimensions-1
        X = UInt32(0)
        vo = d * N_DIRECTIONS
        output[n_vectors*d+1] = 0.0f0
        for i in 1:n_vectors-1
            X ⊻= v[vo+trailing_zeros(~UInt32(i - 1))+1]
            output[i+n_vectors*d+1] = Float32(X) * K_2POWNEG32
        end
    end
end

function l1sums(gpu, cpu, n_vectors, n_dimensions)
    diff = 0.0f0
    ref = 0.0f0
    for d in 0:n_dimensions-1, v in 0:n_vectors-1
        r = cpu[d*n_vectors+v+1]
        diff += abs(gpu[d*n_vectors+v+1] - r)
        ref += abs(r)
    end
    return diff, ref
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of vectors> <number of dimensions> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    n_vectors, n_dimensions, repeat = parse.(Int, args)

    println("Allocating CPU memory...")
    h_directions = Vector{UInt32}(undef, n_dimensions * N_DIRECTIONS)
    h_outputCPU = Vector{Float32}(undef, n_vectors * n_dimensions)
    h_outputGPU = Vector{Float32}(undef, n_vectors * n_dimensions)

    println("Allocating GPU memory...")
    d_output = JACC.array(Float32, n_vectors * n_dimensions)

    println("Initializing direction numbers...")
    init_directions!(h_directions, n_dimensions)

    println("Executing QRNG on GPU...")
    d_directions = JACC.array(h_directions)

    ktime = sobol_gpu(repeat, n_vectors, n_dimensions, d_directions, d_output)
    # ktime * 1e-9f: the float literal is widened to double
    @printf("Average kernel execution time: %g (s)\n", (ktime * Float64(1.0f-9)) / repeat)

    copyto!(h_outputGPU, d_output)

    println()
    println("Executing QRNG on CPU...")
    sobol_cpu!(h_outputCPU, n_vectors, n_dimensions, h_directions)

    println("Checking results...")
    if n_vectors == 1
        l1norm_diff, l1norm_ref = l1sums(h_outputGPU, h_outputCPU, 1, n_dimensions)
        l1error = l1norm_diff
        if l1norm_ref != 0
            println(stderr, "Error: L1-Norm of the reference is not zero (for single vector), golden generator appears broken")
        else
            @printf("L1-Error: %g\n", l1error)
        end
    else
        l1norm_diff, l1norm_ref = l1sums(h_outputGPU, h_outputCPU, n_vectors, n_dimensions)
        l1error = l1norm_diff / l1norm_ref
        if l1norm_ref == 0
            println(stderr, "Error: L1-Norm of the reference is zero, golden generator appears broken")
        else
            @printf("L1-Error: %g\n", l1error)
        end
    end

    println("Shutting down...")
    println(l1error < 1e-6 ? "PASS" : "FAIL")
end

main(ARGS)
