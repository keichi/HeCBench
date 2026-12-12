import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_DIMS = 2

# write_indices: flat (1-based) positions -> per-dimension 0-based indices,
# out[index + dim * nzero] for dim = ndim-1 .. 0 (one output buffer instead of in place).
# Unrolled with constant tuple indices (a run-time index spills the arguments to local
# memory); dim = MAX_DIMS of the original's loop is always skipped.
@inline function write_indices(index, flat, out, sizes, ndim, nzero)
    div = Int64(1)
    idx_flat = flat[index] - 1
    Base.Cartesian.@nexprs 2 k -> begin
        dim = MAX_DIMS - k  # 1, 0
        if dim <= ndim - 1
            dim_size = sizes[MAX_DIMS-k+1]
            # C / and % without Julia's zero/overflow checks (sizes are >= 1)
            out[index+dim*nzero] = Core.Intrinsics.srem_int(Core.Intrinsics.sdiv_int(idx_flat, div), dim_size)
            div *= dim_size
        end
    end
    return nothing
end

function nonzero(::Type{T}, nrows::Int, ncols::Int, repeat::Int) where {T}
    in_ndims = MAX_DIMS
    in_sizes = (Int64(nrows), Int64(ncols))
    num_items = prod(in_sizes)

    gen = MT19937(19937)
    h_in = Vector{T}(undef, num_items)

    # JIT warm-up (not in the original, whose first timed calls are cold too)
    w_in = JACC.array(T[1, 0])
    w_out = JACC.array(Int64, 2)
    count(!iszero, w_in)
    w_flat = findall(!iszero, w_in)
    JACC.parallel_for(range = Int64(1), f = write_indices, args = (w_flat, w_out, in_sizes, in_ndims, Int64(1)),
                      threads = 256, shmem_size = 0)

    ok = true
    sum_time = 0
    idx_time = 0

    for n in 1:repeat
        r_nzeros = Int64(0)
        # Ensure non-zero element(s)
        while true
            for i in 1:num_items
                h_in[i] = T(uniform_int(gen, -1, 1))
                h_in[i] != zero(T) && (r_nzeros += 1)
            end
            r_nzeros == 0 || break
        end

        d_in = JACC.array(h_in)

        # cub::DeviceReduce::Sum over a NonZero transform iterator -> count
        nz = Ref(Int64(0))  # not a captured local: a boxed one slows the check loop
        sum_time += elapsed_ns() do
            nz[] = count(!iszero, d_in)
        end
        h_nzeros = nz[]

        if h_nzeros != r_nzeros
            @printf("Number of non-zero elements mismatch: %ld != %ld (expected)\n", h_nzeros, r_nzeros)
            ok = false
        else
            d_out_size = h_nzeros * in_ndims
            h_out = Vector{Int64}(undef, d_out_size)
            d_out = JACC.array(Int64, d_out_size)

            # cub::DeviceSelect::Flagged with a counting iterator -> findall
            idx_time += elapsed_ns() do
                flat = findall(!iszero, d_in)
                JACC.parallel_for(range = h_nzeros, f = write_indices,
                                  args = (flat, d_out, in_sizes, in_ndims, h_nzeros),
                                  sync = false, threads = 256, shmem_size = 0)
            end

            copyto!(h_out, d_out)
            finalize(d_out)

            cnt_nzero = Int64(0)
            for i in 1:h_nzeros
                if in_ndims == 1
                    h_in[h_out[i]+1] != 0 && (cnt_nzero += 1)
                end
                if in_ndims == 2
                    h_in[in_sizes[2]*h_out[i]+h_out[h_nzeros+i]+1] != 0 && (cnt_nzero += 1)
                end
            end
            ok = cnt_nzero == h_nzeros
        end

        finalize(d_in)
        ok || break
    end

    @printf("Average time for sum reduction: %lf (us)\n", sum_time * 1e-3 / repeat)
    @printf("Average time for write index operations: %lf (us)\n", idx_time * 1e-3 / repeat)
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    nrows = parse(Int, args[1])
    ncols = parse(Int, args[2])
    repeat = parse(Int, args[3])
    nrows <= 0 && (nrows = 1)
    ncols <= 0 && (ncols = 1)

    # Warmup may be needed for more accurate performance measurement
    for w in 1:2
        println("=========== Data type is I8 ==========")
        nonzero(Int8, nrows, ncols, repeat)
        println("=========== Data type is I16 ==========")
        nonzero(Int16, nrows, ncols, repeat)
        println("=========== Data type is I32 ==========")
        nonzero(Int32, nrows, ncols, repeat)
        println("=========== Data type is FP32 ==========")
        nonzero(Float32, nrows, ncols, repeat)
        println("=========== Data type is FP64 ==========")
        nonzero(Float64, nrows, ncols, repeat)
    end
    return 0
end

exit(main(ARGS))
