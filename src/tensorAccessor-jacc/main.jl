# tensorAccessor: matrix-vector multiply through a PyTorch-style packed tensor
# accessor (sizes + strides) and through raw pointers.
# Ported from tensorAccessor-cuda. Usage: julia --project=../jacc-common main.jl <rows> <cols> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# PackedTensorAccessor64<float, N>: data plus Int64 sizes and strides.
accessor(data, sizes::NTuple{N, Int64}, strides::NTuple{N, Int64}) where {N} =
    (data = data, sizes = sizes, strides = strides)

@inline function tensor_packed_accessor_kernel(it, r, m, v)
    i = Int64(it - 1)
    if i < r.sizes[1]
        val = 0.0f0
        j = Int64(0)
        while j < m.sizes[2]
            # m[i][j] * v[j]
            @inbounds val += m.data[i * m.strides[1] + j * m.strides[2] + 1] * v.data[j * v.strides[1] + 1]
            j += 1
        end
        @inbounds r.data[i * r.strides[1] + 1] = val
    end
    return nothing
end

@inline function raw_accessor_kernel(it, nrow::Int64, ncol::Int64, r, m, v)
    i = Int64(it - 1)
    if i < nrow
        val = 0.0f0
        for j in Int64(0):(ncol - 1)
            @inbounds val += m[i * ncol + j + 1] * v[j + 1]
        end
        @inbounds r[i + 1] = val
    end
    return nothing
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    nrow = parse(Int64, args[1])
    ncol = parse(Int64, args[2])
    repeat = parse(Int, args[3])

    numel = nrow * ncol
    m = Vector{Float32}(undef, numel)
    v = Vector{Float32}(undef, ncol)
    r = Vector{Float32}(undef, nrow)
    r_ref = Vector{Float32}(undef, nrow)

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for i in 1:numel
        m[i] = Float32(crand(g)) / rmax
    end
    for i in 1:ncol
        v[i] = Float32(crand(g)) / rmax
    end

    Threads.@threads for i in 0:(nrow - 1)
        val = 0.0f0
        for j in 0:(ncol - 1)
            val += m[i * ncol + j + 1] * v[j + 1]
        end
        r_ref[i + 1] = val
    end

    d_m = JACC.array(m)
    d_v = JACC.array(v)
    d_r = JACC.array(Float32, Int(nrow))

    m_acc = accessor(d_m, (nrow, ncol), (ncol, Int64(1)))
    v_acc = accessor(d_v, (ncol,), (Int64(1),))
    r_acc = accessor(d_r, (nrow,), (Int64(1),))

    nthreads = cld(Int(nrow), 256) * 256  # grid of 256-thread blocks
    packed() = JACC.parallel_for(range = nthreads, f = tensor_packed_accessor_kernel,
                                 args = (r_acc, m_acc, v_acc), sync = false, threads = 256, shmem_size = 0)
    raw() = JACC.parallel_for(range = nthreads, f = raw_accessor_kernel,
                              args = (nrow, ncol, d_r, d_m, d_v), sync = false, threads = 256, shmem_size = 0)

    @printf("Warmup..\n")
    for _ in 1:repeat
        packed()
        raw()
    end

    t = elapsed_ns() do
        for _ in 1:repeat
            raw()
        end
    end
    @printf("Average execution time of raw_accessor_kernel: %f (us)\n", t * 1.0f-3 / repeat)

    t = elapsed_ns() do
        for _ in 1:repeat
            packed()
        end
    end
    @printf("Average execution time of tensor_packed_accessor_kernel: %f (us)\n", t * 1.0f-3 / repeat)

    copyto!(r, d_r)

    # verify (may fail due to floating-point rounding)
    ok = true
    for i in 1:nrow
        if abs(r[i] - r_ref[i]) > 1.0f-3
            @printf("%f %f\n", r[i], r_ref[i])
            ok = false
            break
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
    return 0
end

exit(main(ARGS))
