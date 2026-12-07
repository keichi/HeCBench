# pad: in-place matrix padding (Chai), CPU/GPU collaborative with a static
# partition of the tasks. Ported from pad-cuda (without DYNAMIC_PARTITION, as
# the Makefile and CMake builds).
# Usage: julia --project=../jacc-common main.jl [-i threads] [-g blocks] [-t host threads]
#        [-w warmup] [-r reps] [-a alpha] [-m rows] [-n cols] [-e pad]
#
# The CUDA kernel pads in place, ordering the blocks with a chain of global
# flags (block s stores only after block s-1 loaded). Inter-block spinning is
# not portable, so the device part gathers out of place from a copy of the
# input instead; the host part runs its tasks serially in task order, which
# satisfies the same chain. -g and -t are validated but otherwise unused.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const T = Float64  # DOUBLE_PRECISION
const REGS = 32
const RAND_MAX = 2147483647

divceil(n, m) = (n - 1) ÷ m + 1

function usage()
    print(stderr, """

Usage:  ./pad [options]

General options:
    -h        help
    -i <I>    # of device threads per block (default=256)
    -g <G>    # of device blocks (default=8)
    -t <T>    # of host threads (default=4)
    -w <W>    # of untimed warmup iterations (default=5)
    -r <R>    # of timed repetition iterations (default=50)

Data-partitioning-specific options:
    -a <A>    fraction of input elements to process on host (default=0.1)
              NOTE: <A> must be between 0.0 and 1.0

Benchmark-specific options:
    -m <M>    # of rows (default=1000)
    -n <N>    # of columns (default=999)
    -e <B>    # of extra columns to pad (default=1)
""")
end

function parse_params(args)
    p = Dict{Char, Any}('i' => 256, 'g' => 8, 't' => 4, 'w' => 5, 'r' => 1000,
                        'a' => 0.1f0, 'm' => 1000, 'n' => 999, 'e' => 1)
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-h"
            usage(); exit(0)
        elseif length(a) >= 2 && a[1] == '-' && a[2] in "igtwramne"
            v = length(a) > 2 ? a[3:end] : (k += 1; args[k])
            p[a[2]] = a[2] == 'a' ? Float32(parse(Float64, v)) : parse(Int, v)
        else
            print(stderr, "\nUnrecognized option!\n"); usage(); exit(0)
        end
        k += 1
    end
    alpha = p['a']
    if alpha == 0.0f0
        @assert p['i'] > 0 "Invalid # of device threads!"
        @assert p['g'] > 0 "Invalid # of device blocks!"
    elseif alpha == 1.0f0
        @assert p['t'] > 0 "Invalid # of host threads!"
    elseif 0.0f0 < alpha < 1.0f0
        @assert p['i'] > 0 "Invalid # of device threads!"
        @assert p['g'] > 0 "Invalid # of device blocks!"
        @assert p['t'] > 0 "Invalid # of host threads!"
    else
        @assert false "Illegal value for -a"
    end
    return (n_gpu_threads = p['i'], n_gpu_blocks = p['g'], n_threads = p['t'], n_warmup = p['w'],
            n_reps = p['r'], alpha = alpha, m = p['m'], n = p['n'], pad = p['e'])
end

function read_input!(input, p)
    g = CRand(123)
    for i in 0:p.m - 1, j in 0:p.n - 1
        input[i * p.n + j + 1] = T(crand(g)) / RAND_MAX
    end
    for i in p.n * p.m:(p.n + p.pad) * p.m - 1
        input[i + 1] = 0.0
    end
end

# Device tasks cover the positions [0, n_tasks_gpu * ldim * REGS) of the padded
# matrix; one work item per position, reading the unpadded input.
@inline function padding_kernel(i, n::Int32, pad::Int32, matrix_out, matrix)
    pos = (i - 1) % Int32
    my_s_row, my_x = divrem(pos, n + pad)
    pos2 = my_s_row * n + my_x
    @inbounds matrix_out[pos + 1] = my_x < n ? matrix[pos2 + 1] : T(0)
    return nothing
end

# Host tasks 0..cut-1 (the tail of the matrix), in task order.
function run_cpu!(matrix, reg, n, m, pad, ldim, cut)
    REGS_CPU = REGS * ldim
    matrix_size = m * (n + pad)
    matrix_size_align = (matrix_size + ldim * REGS - 1) ÷ (ldim * REGS) * (ldim * REGS)
    for my_s in 0:cut - 1
        pos = matrix_size_align - 1 - (my_s * REGS_CPU)
        for j in 1:REGS_CPU
            my_s_row, my_x = divrem(pos, n + pad)
            pos2 = my_s_row * n + my_x
            @inbounds reg[j] = (pos2 >= 0 && my_x < n && pos2 < matrix_size) ? matrix[pos2 + 1] : T(0)
            pos -= 1
        end
        pos = matrix_size_align - 1 - (my_s * REGS_CPU)
        for j in 1:REGS_CPU
            if pos >= 0 && pos < matrix_size
                @inbounds matrix[pos + 1] = reg[j]
            end
            pos -= 1
        end
    end
end

function cpu_padding!(matrix, x_size, y_size, pad_size)
    for my_y in y_size - 1:-1:0, my_x in pad_size - 1:-1:0
        matrix[my_y * pad_size + my_x + 1] = my_x < x_size ? matrix[my_y * x_size + my_x + 1] : 0.0
    end
end

function compare_output(outp, outpCPU, size)
    sum_delta2 = 0.0
    sum_ref2 = 0.0
    for i in 1:size
        sum_delta2 += abs(outp[i] - outpCPU[i])
        sum_ref2 += abs(outpCPU[i])
    end
    L1norm2 = sum_delta2 / sum_ref2
    println(L1norm2 >= 1e-6 ? "Test failed" : "Test Passed")
end

function main(args)
    p = parse_params(args)

    in_size = p.m * (p.n + p.pad)
    n_tasks = divceil(in_size, p.n_gpu_threads * REGS)
    n_tasks_cpu = unsafe_trunc(Int32, n_tasks * p.alpha)
    n_tasks_gpu = n_tasks - n_tasks_cpu
    gpu_size = n_tasks_gpu * p.n_gpu_threads * REGS
    out_size = min(gpu_size, in_size)  # positions the device writes (and copies back)

    h_in_out = Vector{T}(undef, in_size)
    read_input!(h_in_out, p)
    h_in_backup = copy(h_in_out)
    d_in = JACC.zeros(T, gpu_size)
    d_out = JACC.zeros(T, gpu_size)
    reg = Vector{T}(undef, REGS * p.n_gpu_threads)

    max_gpu_threads = 256
    function rep!()
        copyto!(h_in_out, h_in_backup)
        copyto!(d_in, 1, h_in_out, 1, out_size)
        if p.n_gpu_blocks > 0
            @assert p.n_gpu_threads <= max_gpu_threads "The thread block size is greater than the maximum thread block size that can be used on this device"
            out_size > 0 && JACC.parallel_for(range = out_size, f = padding_kernel,  # empty range errors in JACC
                              args = (Int32(p.n), Int32(p.pad), d_out, d_in),
                              sync = false, shmem_size = 0)
        end
        run_cpu!(h_in_out, reg, p.n, p.m, p.pad, p.n_gpu_threads, n_tasks_cpu)
        JACC.synchronize()
    end

    rep!()  # JIT warm-up, outside the timed region

    start = time_ns()
    for _ in 1:p.n_warmup + p.n_reps
        rep!()
    end
    elapsed = time_ns() - start
    @printf("Total padding execution time for %d iterations: %f (ms)\n", p.n_reps + p.n_warmup,
            Float32(elapsed * 1.0f-6))

    if p.alpha < 1.0f0
        copyto!(h_in_out, 1, Array(d_out), 1, out_size)
    end

    cpu_padding!(h_in_backup, p.n, p.m, p.n + p.pad)
    compare_output(h_in_out, h_in_backup, p.m * (p.n + p.pad))
    return 0
end

main(ARGS)
