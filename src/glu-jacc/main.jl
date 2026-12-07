# glu: gated linear unit Y = X1 * sigmoid(X2), splitting the input along each dimension in turn.
# Ported from glu-omp. Usage: julia --project=../jacc-common main.jl <number of dimensions> <size of each dimension> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

size_from_dim(k, dims) = prod(Int64.(dims[(k + 1):end]); init = Int64(1))
size_to_dim(k, dims) = prod(Int64.(dims[1:k]); init = Int64(1))

@inline function glu_kernel(index, M::Int32, split_dim_size::Int32, N::Int32, X, Y)
    index0 = (index - 1) % Int32
    o = Int32(1)
    xOffset = Int32(2) * split_dim_size * N
    yOffset = split_dim_size * N
    i = index0 ÷ split_dim_size ÷ N
    j = index0 ÷ N % split_dim_size
    k = index0 % N
    @inbounds x1 = X[i * xOffset + j * N + k + o]
    @inbounds x2 = X[i * xOffset + (j + split_dim_size) * N + k + o]
    @inbounds Y[i * yOffset + j * N + k + o] = x1 * (1.0f0 / (1.0f0 + exp(-x2)))
    return nothing
end

sigmoid(x::Float32) = x >= 0 ? 1.0f0 / (1.0f0 + exp(-x)) : (e = exp(x); e / (1.0f0 + e))

function compute_glu!(Y, M, split_dim, N, X)
    yStride = split_dim * N
    xStride = 2 * yStride
    # (i, j) rows are independent
    Threads.@threads for ij in 0:(M * split_dim - 1)
        i, j = divrem(ij, split_dim)
        idx = i * xStride
        idy = i * yStride
        jN = j * N
        jdx1 = idx + jN
        jdx2 = idx + (j + split_dim) * N
        jdy = idy + jN
        for k in 0:(N - 1)
            @inbounds Y[jdy + k + 1] = X[jdx1 + k + 1] * sigmoid(X[jdx2 + k + 1])
        end
    end
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of dimensions> <size of each dimension> <repeat>")
        exit(1)
    end
    ndims, dim_size, repeat = parse.(Int, args)
    Xshape = fill(dim_size, ndims)
    Yshape = copy(Xshape)

    print("Shape of input tensor: ( ")
    for i in 1:ndims
        @printf("%d ", Xshape[i])
    end
    print(")\n")

    nelems = size_from_dim(0, Xshape)
    X = Vector{Float32}(undef, nelems)
    Y_ref = Vector{Float32}(undef, nelems)
    g = MinStdRand0(123)
    for i in 1:nelems
        X[i] = uniform_float(g, -6.0f0, 6.0f0)
    end

    d_X = JACC.array(X)
    d_Y = JACC.zeros(Float32, nelems)
    warmed = false

    for input_dim in -1:(3 * (ndims - 1) - 1)
        split_index = input_dim == -1 ? ndims - 1 : input_dim % ndims
        if Yshape[split_index + 1] % 2 != 0
            @printf("Split dimension %d should be divided by two. Skip\n", Yshape[split_index + 1])
            continue
        end
        split_dim_size = Yshape[split_index + 1] ÷ 2
        m = size_to_dim(split_index, Xshape)
        n = size_from_dim(split_index + 1, Xshape)

        compute_glu!(Y_ref, m, split_dim_size, n, X)

        total = m * split_dim_size * n
        kargs = (Int32(m), Int32(split_dim_size), Int32(n), d_X, d_Y)
        if !warmed  # JIT warm-up; d_Y is overwritten by the timed launches
            JACC.parallel_for(range = total, f = glu_kernel, args = kargs, shmem_size = 0)
            warmed = true
        end
        t = elapsed_ns() do
            for _ in 1:repeat
                JACC.parallel_for(range = total, f = glu_kernel, args = kargs, sync = false, shmem_size = 0)
            end
        end
        @printf("Average execution time of GLU kernel (split dimension = %d): %f (us)\n",
                split_index, (t * 1.0f-3) / repeat)

        Y = Array(d_Y)
        ok = true
        for i in 1:(nelems ÷ 2)
            if abs(Y[i] - Y_ref[i]) > 1.0f-3
                ok = false
                break
            end
        end
        println(ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
