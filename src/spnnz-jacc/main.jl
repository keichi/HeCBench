import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cusparseSnnz (CUSPARSE_DIRECTION_COLUMN, lda = N) has no generic Julia call:
# it becomes Base.count! (GPUArrays' generic mapreducedim kernel) over the
# columns of the column-major N x M view of the row-major dense matrix, i.e.
# the nonzeros per row that the check expects, plus a reduce for the total
# (host pointer mode: one sync per call, as in cuSPARSE).

drand48() = ccall((:drand48, "libc.so.6"), Float64, ())
srand48(s) = ccall((:srand48, "libc.so.6"), Cvoid, (Clong,), s)

# spd2s-cuda/utils.h init_matrix
function init_matrix(num_rows, num_cols, nnz)
    n = num_rows * num_cols
    d = Vector{Float32}(undef, n)
    for i in 0:n-1
        d[i+1] = Float32(i)
    end
    g = CRand(123)
    for i in n:-1:1
        a = i - 1
        b = crand(g) % i
        if a != b
            d[a+1], d[b+1] = d[b+1], d[a+1]
        end
    end
    srand48(123)
    nz = Float32(nnz)
    matrix = Vector{Float32}(undef, n)
    for k in 1:n
        matrix[k] = d[k] >= nz ? 0.0f0 : Float32(drand48() + 1)
    end
    return matrix
end

function main(args)
    if length(args) != 4
        print("This function computes the number of nonzero elements per row or column")
        print(" and the total number of nonzero elements in a dense matrix.\n")
        @printf("Usage %s <M> <N> <nnz> <repeat>\n", PROGRAM_FILE)
        print("nnz is the number of non-zero elements\n")
        return 1
    end
    m = parse(Int64, args[1])
    n = parse(Int64, args[2])
    h_nnz = parse(Int64, args[3])
    repeat = parse(Int32, args[4])
    num_rows, num_cols = m, n

    print("Initializing host matrices..\n")
    h_dense = init_matrix(num_rows, num_cols, h_nnz)

    d_dense = JACC.array(h_dense)
    # column j of this view is row j of the row-major matrix (cuSPARSE's
    # column-major m x n with lda = n; identical when m == n)
    A = reshape(d_dense, num_cols, num_rows)
    d_nnzPerRowColumn = JACC.zeros(Int32, 1, num_rows)

    snnz() = (count!(!iszero, d_nnzPerRowColumn, A); reduce(+, d_nnzPerRowColumn))
    nnzTotal = Ref(snnz())  # JIT warm-up

    time = elapsed_ns() do
        for i in 1:repeat
            nnzTotal[] = snnz()
        end
    end
    @printf("Average execution time of cusparseSnnz : %f (us)\n", (time * 1.0f-3) / repeat)

    nnzPerRowColumn = Array(d_nnzPerRowColumn)
    correct = true
    if h_nnz != nnzTotal[]
        @printf("nnz: %d != %d\n", h_nnz, nnzTotal[])
        correct = false
    else
        for i in 0:num_rows-1
            nnz = Int32(0)
            for j in 0:num_cols-1
                if h_dense[i*num_cols+j+1] != 0
                    nnz += Int32(1)
                end
            end
            if nnz != nnzPerRowColumn[i+1]
                @printf("@row %d %d != %d\n", i, nnz, nnzPerRowColumn[i+1])
                correct = false
                break
            end
        end
    end
    if correct
        print("sparse_nnz_example test PASSED\n")
    else
        print("sparse_nnz_example test FAILED: wrong result\n")
    end
    return 0
end

exit(main(ARGS))
