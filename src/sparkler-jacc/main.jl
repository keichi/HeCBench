# Port of sparkler-cuda (CoMet-style comparison GEMM, FP32 method only).
# The cublasSgemm(N, T) is LinearAlgebra.mul!(C, A, transpose(B)) on JACC
# arrays (cuBLAS SGEMM on CUDA); set_input_matrix_kernel is a JACC kernel.
# Single process: MPI is not ported (the CUDA run uses one rank), so
# num_proc = 1 and the barriers/allreduces are no-ops.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function cassert(cond, text)
    if !cond
        @printf(stderr, "%s: \"%s\". At file %s, line %i.\n", "Assertion error", text, @__FILE__, 0)
        exit(1)
    end
end

const ROUNDUP = 8
roundup(x) = ((x + ROUNDUP - 1) ÷ ROUNDUP) * ROUNDUP

# device matrix with padded column-major storage, as class Matrix
struct Mat
    nr::Int; nc::Int; nru::Int; ncu::Int
    d::Any
end
Mat(nr, nc) = Mat(nr, nc, roundup(nr), roundup(nc), JACC.array(Float32, roundup(nr) * roundup(nc)))

nonzero_stride(i) = 1 + i % 499  # prime, to randomize against sizes

@inline function set_input_matrix_kernel(idx, nr, nru, d, base_vector_num, value)
    index = idx - 1
    r = index % nr
    c = index ÷ nr
    stride = 1 + (r + base_vector_num) % 499
    @inbounds d[r+nru*c+1] = c % stride != 0 ? 0.0f0 : value
    return nothing
end

set_input_matrix(a::Mat, base_vector_num, value) =
    JACC.parallel_for(range = a.nr * a.nc, f = set_input_matrix_kernel,
                      args = (a.nr, a.nru, a.d, base_vector_num, value),
                      threads = 256, sync = false, shmem_size = 0)

elt_hash(v::UInt64, r::UInt64, c::UInt64) = UInt64(1) + (v * r * c) % (UInt64(1) << 40)

# column-major view of the m x k leading block (leading dimension nru)
lead(a::Mat, r, c) = view(reshape(a.d, a.nru, a.ncu), 1:r, 1:c)

perform_gemm(m, n, k, left::Mat, right::Mat, c_buf::Mat) =
    mul!(lead(c_buf, m, n), lead(left, m, k), transpose(lead(right, n, k)), 1.0f0, 0.0f0)

function perform_run(num_vector, num_field, num_iterations)
    # JIT warm-up of the GEMM wrappers and the set-up kernel (untimed)
    # (padded sizes, so the strided-view path of mul! is compiled too)
    let l = Mat(10, 9), r = Mat(10, 9), c = Mat(10, 10)
        set_input_matrix(l, 0, 1.0f0); set_input_matrix(r, 0, 1.0f0)
        elapsed_ns(() -> perform_gemm(10, 10, 9, l, r, c))
    end

    timetotal1 = time_ns()
    num_proc = 1; proc_num = 0

    base_vector_num_left = (num_vector * proc_num) ÷ num_proc
    base_vector_num_leftp1 = (num_vector * (proc_num + 1)) ÷ num_proc
    num_vector_local = base_vector_num_leftp1 - base_vector_num_left
    num_vector_local_up = (num_vector + num_proc - 1) ÷ num_proc
    num_field_local = num_field

    @printf("num_vector %d num_field %d num_iterations %i num_proc %i\n",
            num_vector, num_field, num_iterations, num_proc)

    m = 2 * num_vector_local_up  # each vec gets 2 matrix rows
    n = m
    k = num_field_local

    tc_buf_left = Mat(m, k)
    tc_buf_right = Mat(n, k)
    c_buf = Mat(m, n)
    c_h = zeros(Float32, c_buf.nru * c_buf.ncu)

    set_input_matrix(tc_buf_left, base_vector_num_left, 1.0f0)
    copyto!(c_buf.d, c_h)

    timegemm = UInt64(0)
    flops_local = 0.0
    hash_local = UInt64(0)
    num_steps = (num_proc + 2) ÷ 2
    num_steps_this_proc = num_proc % 2 == 0 && proc_num >= num_proc ÷ 2 ? num_steps - 1 : num_steps

    for iteration in 1:num_iterations
        for step in 1:num_steps
            JACC.synchronize()
            timetotal = time_ns() - timetotal1
            do_out = proc_num == 0 && ((iteration & (iteration - 1)) == 0 ||
                                       iteration % 256 == 0 || iteration == num_iterations)
            if do_out
                @printf("Iteration %i of %i, step %i of %i, elapsed sec %.3f: setup...",
                        iteration, num_iterations, step, num_steps, timetotal * 1e-9)
                flush(stdout)
            end

            proc_num_right = (proc_num + step - 1) % num_proc
            base_vector_num_right = (num_vector * proc_num_right) ÷ num_proc
            base_vector_num_rightp1 = (num_vector * (proc_num_right + 1)) ÷ num_proc
            num_vector_local_right = base_vector_num_rightp1 - base_vector_num_right

            is_step_active = step <= num_steps_this_proc
            is_step_active && set_input_matrix(tc_buf_right, base_vector_num_right, 1.0f0)

            if do_out
                print(" GEMM..."); flush(stdout)
            end

            JACC.synchronize()
            if is_step_active
                timegemm += elapsed_ns(() -> perform_gemm(m, n, k, tc_buf_left, tc_buf_right, c_buf))
                flops_local += 2.0 * m * n * k
            end

            if do_out
                print(" check..."); flush(stdout)
            end

            if is_step_active
                copyto!(c_h, c_buf.d)
                elt(r, c) = c_h[r+c_buf.nru*c+1]
                for c in 0:89:m-1  # spot check, for speed
                    stride2 = nonzero_stride(c + base_vector_num_right)
                    for r in 0:113:m-1
                        stride1 = nonzero_stride(r + base_vector_num_left)
                        l = lcm(stride1, stride2)
                        cassert(elt(r, c) == Float32(1 + (k - 1) ÷ l),
                                "c_buf.elt(r,c) == 1 + (k-1)/l && \"Error in computed result.\"")
                    end
                end

                for c in 0:num_vector_local_right-1
                    c_global = c + base_vector_num_right
                    for r in 0:num_vector_local-1
                        r_global = r + base_vector_num_left
                        step == 1 && r >= c && continue  # not in upper
                        value = UInt64(elt(r, c))
                        hash_local += elt_hash(value, UInt64(r_global), UInt64(c_global))
                    end
                end
            end

            do_out && (print("\n"); flush(stdout))
        end
    end

    flops = flops_local
    hash = hash_local
    JACC.synchronize()
    timetotal = time_ns() - timetotal1
    @printf("TFLOPS %.3f\nGEMM time %.3f (s)\nGEMM TFLOPS/s %.3f\nTotal time %.3f (s)\nhash %d\n",
            flops / 1e12, timegemm * 1e-9, flops * 1e-3 / timegemm, timetotal * 1e-9, hash)
end

function main(args)
    num_vector = 0
    num_field = 0
    num_iterations = 1
    i = 1
    while i <= length(args)
        if args[i] == "--num_vector"
            i += 1
            num_vector = parse(Int, args[i])
        end
        if args[i] == "--num_field"
            i += 1
            num_field = parse(Int, args[i])
        end
        if args[i] == "--num_iterations"
            i += 1
            num_iterations = parse(Int, args[i])
        end
        i += 1
    end
    cassert(num_vector >= 2, "num_vector >= 2")
    cassert(num_field >= 1, "num_field >= 1")
    cassert(num_iterations >= 1, "num_iterations >= 1")
    perform_run(num_vector, num_field, num_iterations)
end

main(ARGS)
