# jaccard: Jaccard similarity weights of a random sparse matrix in CSR form
# (nvGRAPH's kernels), weighted and unweighted.
# Ported from jaccard-cuda (no -omp version). The row sums' 16-lane
# shuffle prefix sum becomes one work item per row replaying the same scan in
# registers (same summation order); the intersection kernel runs one work item
# per nonzero (CUDA: grid-stride loops with one active lane in 8), finding its
# row by binary search over the row pointers.
# Usage: julia --project=../jacc-common main.jl <number of rows> <number of columns> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_KERNEL_THREADS = 256
const PSW = 16    # blockDim.x of jaccard_row_sum: shuffle width of the prefix sum

function fill_kernel(j, ::Val{weighted}, w, value::Float32) where {weighted}
    e = length(w) % Int32
    @inbounds w[j] = weighted ? Float32(j % Int32) / Float32(e) : value
    return nothing
end

# lane PSW-1's value of the inclusive __shfl_up_sync scan (strides 1, 2, 4, 8)
@inline scanstep(s::NTuple{16,Float32}, d) = ntuple(@inline(l -> l > d ? s[l] + s[l-d] : s[l]), Val(16))
@inline lastof(s) = scanstep(scanstep(scanstep(scanstep(s, 1), 2), 4), 8)[16]

# values of lanes 0..15 (0 past the row's end) at 0-based offset k of csrInd
@inline chunk(w, csrInd, k, rem) =
    ntuple(@inline(l -> l - 1 < rem ? (@inbounds w[csrInd[k+l]+1]) : 0.0f0), Val(PSW))

# jaccard_row_sum (parallel_prefix_sum): one work item per row
function row_sum_kernel(row, ::Val{weighted}, csrPtr, csrInd, w, work) where {weighted}
    @inbounds start = csrPtr[row]
    @inbounds n = csrPtr[row+1] - start
    if weighted
        last = 0.0f0
        i = Int32(0)
        while i < n
            last = lastof(chunk(w, csrInd, start + i, n - i)) + last
            i += Int32(PSW)
        end
        @inbounds work[row] = last
    else
        @inbounds work[row] = Float32(n)
    end
    return nothing
end

# jaccard_is_opt: one work item per nonzero j
function is_kernel(j, ::Val{weighted}, n::Int32, csrPtr, csrInd, v, work, weight_i,
                   weight_s) where {weighted}
    jj = (j - 1) % Int32    # 0-based nonzero index
    lo, hi = Int32(0), n    # row: last r with csrPtr[r] <= jj
    while hi - lo > Int32(1)
        mid = (lo + hi) >> 1
        if @inbounds csrPtr[mid+1] <= jj
            lo = mid
        else
            hi = mid
        end
    end
    row = lo
    @inbounds col = csrInd[j]
    @inbounds Ni = csrPtr[row+2] - csrPtr[row+1]
    @inbounds Nj = csrPtr[col+2] - csrPtr[col+1]
    ref = Ni < Nj ? row : col
    cur = Ni < Nj ? col : row
    @inbounds weight_s[j] = work[row+1] + work[col+1]
    local_sum = 0.0f0
    @inbounds i_ptr = csrPtr[ref+1]
    @inbounds j_ptr = csrPtr[cur+1]
    @inbounds ref_end = csrPtr[ref+2]
    @inbounds cur_end = csrPtr[cur+2]
    while i_ptr < ref_end && j_ptr < cur_end
        @inbounds ref_col = csrInd[i_ptr+1]
        @inbounds cur_col = csrInd[j_ptr+1]
        if ref_col == cur_col
            ref_val = weighted ? (@inbounds v[ref_col+1]) : 1.0f0
            local_sum += ref_val
            i_ptr += Int32(1)
            j_ptr += Int32(1)
        elseif ref_col < cur_col
            i_ptr += Int32(1)
        else
            j_ptr += Int32(1)
        end
    end
    # CUDA's atomicAdd: j has a single writer here
    if local_sum != 0.0f0
        @inbounds weight_i[j] += local_sum
    end
    return nothing
end

function jw_kernel(j, csrVal, gamma::Float32, weight_i, weight_s, weight_j)
    @inbounds Wi = weight_i[j]
    @inbounds Ws = weight_s[j]
    @inbounds weight_j[j] = (gamma * csrVal[j]) * (Wi / (Ws - Wi))
    return nothing
end

function iteration!(wv::Val, n, e, d_csrPtr, d_csrInd, d_csrVal, gamma, d_work, d_weight_i,
                    d_weight_s, d_weight_j)
    JACC.parallel_for(range = e, f = fill_kernel, args = (wv, d_weight_j, 1.0f0),
                      sync = false, threads = MAX_KERNEL_THREADS, shmem_size = 0)
    JACC.parallel_for(range = e, f = fill_kernel, args = (Val(false), d_weight_i, 0.0f0),
                      sync = false, threads = MAX_KERNEL_THREADS, shmem_size = 0)
    JACC.parallel_for(range = n, f = row_sum_kernel, args = (wv, d_csrPtr, d_csrInd, d_weight_j, d_work),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = e, f = is_kernel,
                      args = (wv, Int32(n), d_csrPtr, d_csrInd, d_weight_j, d_work, d_weight_i, d_weight_s),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = e, f = jw_kernel,
                      args = (d_csrVal, gamma, d_weight_i, d_weight_s, d_weight_j),
                      sync = false, threads = min(e, MAX_KERNEL_THREADS), shmem_size = 0)
end

function verify_weights(weighted, n, e, csr_ptr, csr_ind, csr_val, gamma::Float32, weight_j)
    vertex_weight(c) = weighted ? Float64(Float32(c + 1) / Float32(e)) : 1.0
    work = zeros(Float64, n)
    for row in 0:n-1
        s = 0.0
        for k in csr_ptr[row+1]:csr_ptr[row+2]-1
            s += vertex_weight(csr_ind[k+1])
        end
        work[row+1] = s
    end
    errors = 0
    for row in 0:n-1, j in csr_ptr[row+1]:csr_ptr[row+2]-1
        col = csr_ind[j+1]
        wi = 0.0
        a, a_end = csr_ptr[row+1], csr_ptr[row+2]
        b, b_end = csr_ptr[col+1], csr_ptr[col+2]
        while a < a_end && b < b_end
            if csr_ind[a+1] == csr_ind[b+1]
                wi += vertex_weight(csr_ind[a+1])
                a += 1
                b += 1
            elseif csr_ind[a+1] < csr_ind[b+1]
                a += 1
            else
                b += 1
            end
        end
        ws = work[row+1] + work[col+1]
        ref = (Float64(gamma) * csr_val[j+1]) * (wi / (ws - wi))
        err = abs(weight_j[j+1] - ref)
        # the device sums in a different order and precision
        if !(err <= 1e-6 || err <= 1e-4 * abs(ref))
            if errors < 10
                @printf("Mismatch at %d: %f (device) != %f (host)\n", j, weight_j[j+1], ref)
            end
            errors += 1
        end
    end
    return errors == 0
end

function jaccard_weight(weighted::Bool, iteration, n, e, csr_ptr, csr_ind, csr_val)
    gamma = 0.46f0
    wv = Val(weighted)
    d_work = JACC.array(Float32, n)
    d_weight_i = JACC.array(Float32, e)
    d_weight_s = JACC.array(Float32, e)
    d_weight_j = JACC.array(Float32, e)
    d_csrVal = JACC.array(csr_val)
    d_csrPtr = JACC.array(csr_ptr)
    d_csrInd = JACC.array(csr_ind)
    args = (wv, n, e, d_csrPtr, d_csrInd, d_csrVal, gamma, d_work, d_weight_i, d_weight_s, d_weight_j)
    iteration!(args...)   # JIT warm-up (every iteration recomputes from the fills)
    time = elapsed_ns() do
        for _ in 1:iteration
            iteration!(args...)
        end
    end
    @printf("Average execution time of kernels: %g (s)\n", (Float32(time) * 1.0f-9) / iteration)
    weight_j = Array(d_weight_j)
    return verify_weights(weighted, n, e, csr_ptr, csr_ind, csr_val, gamma, weight_j)
end

fmtg(x) = @sprintf("%g", x)

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of rows> <number of columns> <repeat>")
        return 1
    end
    numRow, numCol, iteration = parse.(Int, args)
    # column indices are also used as row indices
    if numRow <= 0 || numCol <= 0 || numCol > numRow || iteration <= 0
        println("Error: require 0 < number of columns <= number of rows and repeat > 0")
        return 1
    end
    g = CRand(2)
    M = [Float32[crand(g) % 10 for c in 1:numCol] for r in 1:numRow]   # row-major draws

    row, col = numRow, numCol
    @printf("Number of matrix rows and cols: %d %d\n", row, col)
    csr_val = Float32[]
    csr_ptr = Int32[0]
    csr_ind = Int32[]
    nnz = 0
    for i in 1:row
        for j in 1:col
            if M[i][j] != 0.0f0
                push!(csr_val, M[i][j])
                push!(csr_ind, j - 1)
                nnz += 1
            end
        end
        push!(csr_ptr, nnz)
    end
    if nnz < col
        println("Error: the number of non-zero elements is less than the number of columns")
        return 1
    end
    if row <= 16 && col <= 16
        for r in M
            println(join(fmtg.(r), " "), " ")
        end
        println("values = [ ", join(Int.(trunc.(csr_val)), " "), " ]")
        println("row pointer = [ ", join(csr_ptr, " "), " ]")
        println("col indices = [ ", join(csr_ind, " "), " ]")
    end

    ok = jaccard_weight(true, iteration, row, nnz, csr_ptr, csr_ind, csr_val)
    ok = jaccard_weight(false, iteration, row, nnz, csr_ptr, csr_ind, csr_val) && ok
    println(ok ? "PASS" : "FAIL")
    return ok ? 0 : 1
end

exit(main(ARGS))
