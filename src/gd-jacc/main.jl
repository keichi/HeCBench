# gd: gradient descent for L2-regularised logistic regression on a LIBSVM
# sparse (CRS) data set. Ported from gd-omp; output follows gd-cuda.
# Usage: julia --project=../jacc-common main.jl <path to file> <lambda> <alpha> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# LIBSVM reader (utils.cpp): labels, 0-based column indices, values, then each
# row normalised by its Euclidean norm computed in double precision.
function read_svm(path)
    isfile(path) || (println("Could not find the SMV file, check again!"); exit(1))
    println("Processing the SVM file")
    values = Float32[]; col_index = Int32[]; row_ptr = Int32[0]; y_label = Int32[]
    n = 0
    for line in eachline(path)
        tok = split(line)
        isempty(tok) && continue
        push!(y_label, parse(Int32, tok[1]))
        for t in @view tok[2:end]
            c, v = split(t, ':')
            col = parse(Int, c)
            push!(col_index, col - 1)
            push!(values, parse(Float32, v))
            n = max(n, col)
        end
        push!(row_ptr, length(col_index))
    end
    m = length(row_ptr) - 1
    for i in 1:m
        r = (row_ptr[i] + 1):row_ptr[i + 1]
        norm_sqrd = 0.0
        for j in r
            norm_sqrd += Float64(values[j])^2
        end
        norm = sqrt(norm_sqrd)
        for j in r
            values[j] = Float32(values[j] / norm)
        end
    end
    println("Finished processing the LIBSVM file. ", m, " observations and ", n,
            " features were read. The total number of non-zero elements are: ", length(values))
    return (; m, n, values, col_index, row_ptr, y_label)
end

@inline function compute_kernel(i, x, grad, row_ptr, col_index, value, y_label, total_obj_val, correct)
    @inbounds begin
        lo = row_ptr[i]; hi = row_ptr[i + 1]
        # Simple sparse matrix multiply x' = A * x
        xp = 0.0f0
        for j in (lo + Int32(1)):hi
            xp = muladd(value[j], x[col_index[j] + Int32(1)], xp)
        end
        y = y_label[i]
        # compute objective
        v = log(1.0f0 + exp(-xp * y))
        JACC.@atomic :monotonic total_obj_val[1] += v
        # compute errors
        prediction = 1.0f0 / (1.0f0 + exp(-xp))
        t = prediction >= 0.5f0 ? Int32(1) : Int32(-1)
        if y == t
            JACC.@atomic :monotonic correct[1] += Int32(1)
        end
        # compute gradient at x
        accum = exp(-y * xp)
        accum = accum / (1.0f0 + accum)
        for j in (lo + Int32(1)):hi
            temp = -accum * value[j] * y
            JACC.@atomic :monotonic grad[col_index[j] + Int32(1)] += temp
        end
    end
    return nothing
end

# The CUDA kernel block-reduces x*x before an atomicAdd per block; here each
# item adds its square atomically (float order differs; the check is a tolerance).
@inline function update_kernel(i, x, grad, l2_norm, m::Int32, lambda::Float32, alpha::Float32)
    @inbounds begin
        xi = x[i]
        JACC.@atomic :monotonic l2_norm[1] += xi * xi
        g = muladd(lambda, xi, grad[i] / Float32(m))
        x[i] = muladd(-alpha, g, xi)
    end
    return nothing
end

function step!(d, m::Int32, n::Int32, lambda::Float32, alpha::Float32)
    fill!(d.total_obj_val, 0.0f0)
    fill!(d.l2_norm, 0.0f0)
    fill!(d.correct, Int32(0))
    fill!(d.grad, 0.0f0)
    JACC.parallel_for(range = Int(m), f = compute_kernel,
                      args = (d.x, d.grad, d.row_ptr, d.col_index, d.value, d.y_label,
                              d.total_obj_val, d.correct), sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = Int(n), f = update_kernel,
                      args = (d.x, d.grad, d.l2_norm, m, lambda, alpha), sync = false, shmem_size = 0)
end

# reference.h, serially in the original order
function reference(A, m, n, iters, alpha, lambda, obj_val, train_error)
    h_obj_val = 0.0f0
    h_train_error = 0.0f0
    h_x = zeros(Float32, n)
    h_grad = zeros(Float32, n)
    for _ in 1:iters
        total_obj_val = 0.0f0
        correct = 0
        fill!(h_grad, 0.0f0)
        for i in 1:m
            lo = A.row_ptr[i] + 1; hi = A.row_ptr[i + 1]
            xp = 0.0f0
            for j in lo:hi
                xp += A.values[j] * h_x[A.col_index[j] + 1]
            end
            y = A.y_label[i]
            v = log(1.0f0 + exp(-xp * y))
            total_obj_val += v
            prediction = 1.0f0 / (1.0f0 + exp(-xp))
            t = prediction >= 0.5f0 ? 1 : -1
            y == t && (correct += 1)
            accum = exp(-y * xp)
            accum = accum / (1.0f0 + accum)
            for j in lo:hi
                temp = -accum * A.values[j] * y
                h_grad[A.col_index[j] + 1] += temp
            end
        end
        l2_norm = 0.0f0
        for i in 1:n
            l2_norm += h_x[i] * h_x[i]
        end
        h_obj_val = total_obj_val / Float32(m) + 0.5f0 * lambda * l2_norm
        h_train_error = 1.0f0 - (correct / Float32(m))
        for i in 1:n
            g = h_grad[i] / Float32(m) + lambda * h_x[i]
            h_x[i] = h_x[i] - alpha * g
        end
    end

    atol = 1.0f-4  # absolute tolerance floor
    rtol = 1.0f-3  # relative tolerance (no UNSAFE_FP_ATOMICS in the build)
    obj_diff = abs(obj_val - h_obj_val)
    obj_bound = atol + rtol * abs(h_obj_val)
    err_diff = abs(train_error - h_train_error)
    err_bound = atol + rtol * abs(h_train_error)
    @printf("Objective value : device = %f, reference = %f, |diff| = %e (bound %e)\n",
            obj_val, h_obj_val, obj_diff, obj_bound)
    @printf("Training error  : device = %f, reference = %f, |diff| = %e (bound %e)\n",
            train_error, h_train_error, err_diff, err_bound)
    ok = (obj_diff <= obj_bound) && (err_diff <= err_bound)
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <path to file> <lambda> <alpha> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    lambda = Float32(parse(Float64, args[2]))
    alpha = Float32(parse(Float64, args[3]))
    iters = trunc(Int, parse(Float64, args[4]))

    A = read_svm(args[1])
    m, n = Int32(A.m), Int32(A.n)

    d = (x = JACC.zeros(Float32, n), grad = JACC.zeros(Float32, n),
         total_obj_val = JACC.zeros(Float32, 1), l2_norm = JACC.zeros(Float32, 1),
         correct = JACC.zeros(Int32, 1), row_ptr = JACC.array(A.row_ptr),
         col_index = JACC.array(A.col_index), value = JACC.array(A.values),
         y_label = JACC.array(A.y_label))

    step!(d, m, n, lambda, alpha)  # JIT warm-up, then restart from x = 0
    fill!(d.x, 0.0f0)

    t = elapsed_ns() do
        for _ in 1:iters
            step!(d, m, n, lambda, alpha)
        end
    end
    @printf("Training time takes %f (s) for %d iterations\n\n", t * 1e-9, iters)

    total_obj_val = Array(d.total_obj_val)[1]
    l2_norm = Array(d.l2_norm)[1]
    correct = Array(d.correct)[1]
    obj_val = total_obj_val / Float32(m) + 0.5f0 * lambda * l2_norm
    train_error = 1.0f0 - (correct / Float32(m))
    @printf("object value = %f train_error = %f\n", obj_val, train_error)

    reference(A, A.m, A.n, iters, alpha, lambda, obj_val, train_error)
end

main(ARGS)
