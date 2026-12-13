# sptrsv: sync-free sparse triangular solve L x = b (CSR, unit-lower structure of
# a Matrix Market matrix). Ported from sptrsv-cuda (+ sptrsv-sycl/main.cpp, read_mtx.h,
# tranpose.h). Usage: julia --project=../jacc-common main.jl <example.mtx> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARP_SIZE = Int32(32)
const WARP_PER_BLOCK = 8

# read_mtx + change2tran + get_x_b. change2tran keeps, per row, the columns
# below the diagonal in ascending order (values set to 1) plus a unit diagonal,
# so only the sparsity pattern of the file matters.
function read_lower(filename)
    open(filename) do f
        banner = lowercase(readline(f))
        startswith(banner, "%%matrixmarket matrix coordinate") || error("Could not process Matrix Market banner.")
        occursin("complex", banner) && error("Sorry, data type 'COMPLEX' is not supported.")
        symmetric = occursin("symmetric", banner) || occursin("hermitian", banner)
        line = readline(f)
        while startswith(line, "%") || isempty(strip(line))
            line = readline(f)
        end
        m, n, nnz = parse.(Int, split(line))
        rows = [Int32[] for _ in 1:m]
        k = 0
        while k < nnz
            line = readline(f)
            (startswith(line, "%") || isempty(strip(line))) && continue
            t = split(line)
            i = parse(Int32, t[1]) - Int32(1)
            j = parse(Int32, t[2]) - Int32(1)
            push!(rows[i+1], j)
            symmetric && i != j && push!(rows[j+1], i)
            k += 1
        end
        m = min(m, n)
        rowptr = zeros(Int32, m + 1)
        colidx = Int32[]
        for i in 0:m-1
            for c in sort!(rows[i+1])
                c < i || break
                push!(colidx, c)
            end
            push!(colidx, Int32(i))
            rowptr[i+2] = length(colidx)
        end
        return m, rowptr, colidx
    end
end

function matrix_warp4(m, rowptr, border)
    warp_num = zeros(Int32, m + 1)
    k = 1
    row = Int32(0)
    for i in 0:WARP_SIZE:m-1
        e = min(i + WARP_SIZE, m)
        element_n = rowptr[e+1] - rowptr[i+1]
        if element_n / (e - i) >= border
            for _ in 1:(e-i)
                row += Int32(1)
                warp_num[k+1] = row
                k += 1
            end
        else
            row += Int32(e - i)
            warp_num[k+1] = row
            k += 1
        end
    end
    return k, warp_num  # Len
end

# The original maps each warp to either 32 rows (one per lane) or one dense row
# (lanes stride its entries, then a shared-memory reduction). Here each work
# item takes its CUDA global thread id from an atomic ticket, so every row it
# waits on belongs to a work item that already runs (no dispatch order can
# deadlock). A dense row's lanes add their partial sums to rowsum[row]
# atomically; the last of the 32 (counter) solves the row.
@inline function sptrsv_kernel(t, rowptr, colidx, val, get_value, m::Int32, b, x, warp_num, Len::Int32,
                               ticket, rowsum, rowcnt)
    @inbounds begin
        global_id = (JACC.@atomic :monotonic ticket[1] += Int32(1)) - Int32(1)
        warp_id = global_id ÷ WARP_SIZE
        warp_id >= Len - Int32(1) && return nothing
        lane_id = global_id & (WARP_SIZE - Int32(1))

        if warp_num[warp_id+2] > warp_num[warp_id+1] + Int32(1)
            # thread per row
            row = warp_num[warp_id+1] + lane_id
            row >= m && return nothing
            i = row
            j = rowptr[i+1]
            left_sum = 0.0
            while j < rowptr[i+2]
                col = colidx[j+1]
                if (JACC.@atomic :acquire get_value[col+1]) == Int32(1)
                    left_sum += val[j+1] * x[col+1]
                    j += Int32(1)
                    col = colidx[j+1]
                end
                if i == col
                    x[i+1] = (b[i+1] - left_sum) / val[rowptr[i+2]]
                    JACC.@atomic :release get_value[i+1] = Int32(1)
                    j += Int32(1)
                end
            end
        else
            # warp per row
            row = warp_num[warp_id+1]
            row >= m && return nothing
            j = rowptr[row+1] + lane_id
            s = 0.0
            while j < rowptr[row+2] - Int32(1)
                col = colidx[j+1]
                if (JACC.@atomic :acquire get_value[col+1]) == Int32(1)
                    s += x[col+1] * val[j+1]
                    j += WARP_SIZE
                end
            end
            s != 0.0 && JACC.@atomic :monotonic rowsum[row+1] += s
            if (JACC.@atomic :acquire_release rowcnt[row+1] += Int32(1)) == WARP_SIZE
                x[row+1] = (b[row+1] - rowsum[row+1]) / val[rowptr[row+2]]
                JACC.@atomic :release get_value[row+1] = Int32(1)
            end
        end
    end
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <example.mtx> <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[2])

    m, rowptr, colidx = read_lower(args[1])
    m <= 1 && return
    n = m
    nnz = length(colidx)
    nnz == 0 && exit(3)
    val = ones(Float64, nnz)
    x_ref = ones(Float64, n)
    b = zeros(Float64, m)
    for i in 1:m
        for j in rowptr[i]+1:rowptr[i+1]
            b[i] += val[j] * x_ref[colidx[j]+1]
        end
    end
    x = zeros(Float64, m)

    # (the original recomputes this `repeat` times; the result is the same)
    Len, warp_num = matrix_warp4(m, rowptr, 10)

    d_rowptr = JACC.array(rowptr)
    d_colidx = JACC.array(colidx)
    d_val = JACC.array(val)
    d_b = JACC.array(b)
    d_x = JACC.array(Float64, n)
    d_get_value = JACC.array(Int32, m)
    d_warp_num = JACC.array(warp_num[1:Len])
    d_ticket = JACC.array(Int32, 1)
    d_rowsum = JACC.array(Float64, m)
    d_rowcnt = JACC.array(Int32, m)

    num_threads = WARP_PER_BLOCK * Int(WARP_SIZE)
    num_blocks = cld((Len - 1) * Int(WARP_SIZE), num_threads)
    m32, Len32 = Int32(m), Int32(Len)
    solve = () -> JACC.parallel_for(range = num_blocks * num_threads, f = sptrsv_kernel,
        args = (d_rowptr, d_colidx, d_val, d_get_value, m32, d_b, d_x, d_warp_num, Len32,
                d_ticket, d_rowsum, d_rowcnt),
        threads = num_threads, sync = false, shmem_size = 0)

    time = 0
    for i in 0:repeat  # i == 0 is the untimed warm-up
        fill!(d_get_value, Int32(0))
        fill!(d_ticket, Int32(0))
        fill!(d_rowsum, 0.0)
        fill!(d_rowcnt, Int32(0))
        copyto!(d_x, x)
        t = elapsed_ns(solve)
        i > 0 && (time += t)
    end
    @printf("Average kernel execution time: %f (us)\n", (time * 1.0f-3) / repeat)

    copyto!(x, d_x)

    # validate x
    accuracy = 1e-4
    ref = 0.0
    res = 0.0
    for i in 1:n
        ref += abs(x_ref[i])
        res += abs(x[i] - x_ref[i])
    end
    res = ref == 0 ? res : res / ref
    @printf("|x-xref|/|xref| = %8.2e\n", res)
    println(res < accuracy ? "PASS" : "FAIL")
end

main(ARGS)
