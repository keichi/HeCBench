# sc: in-place stream compaction (Chai), CPU/GPU collaborative with a static
# partition of the tasks. Ported from sc-cuda (without DYNAMIC_PARTITION, as
# the Makefile and CMake builds).
# Usage: julia --project=../jacc-common main.jl [-i threads] [-g blocks] [-t host threads]
#        [-w warmup] [-r reps] [-a alpha] [-n input size] [-c compaction factor]
#
# The CUDA kernel compacts in place, chaining the blocks' output offsets
# through global flags with inter-block spinning, which is not portable. The
# device part here compacts its partition out of place with an ordered scan:
# a kept-element bit mask and count per 32-element tile, a 32-ary tree of
# tile counts summed up and scanned down level by level, then one item per
# element writes at its tile's offset. The host part runs its tasks serially
# in task order, which gives the same offsets as the flag chain. -g and -t are
# validated but otherwise unused.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const T = Int32
const REGS = 32
const RAND_MAX = 2147483647
const V4 = NTuple{4, VecElement{Int32}}

divceil(n, m) = (n - 1) ÷ m + 1

function usage()
    print(stderr, """

Usage:  ./sc [options]

General options:
    -h        help
    -i <I>    # of device threads per block (default=256)
    -g <G>    # of device blocks (default=1024)
    -t <T>    # of host threads (default=4)
    -w <W>    # of untimed warmup iterations (default=5)
    -r <R>    # of timed repetition iterations (default=100)

Data-partitioning-specific options:
    -a <A>    fraction of input elements to process on host (default=0.1)
              NOTE: <A> must be between 0.0 and 1.0

Benchmark-specific options:
    -n <N>    input size (default=8388608)
    -c <C>    compaction factor (default=50)
""")
end

function parse_params(args)
    p = Dict{Char, Any}('i' => 256, 'g' => 1024, 't' => 4, 'w' => 5, 'r' => 100,
                        'a' => 0.1f0, 'n' => 8388608, 'c' => 50)
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-h"
            usage(); exit(0)
        elseif length(a) >= 2 && a[1] == '-' && a[2] in "igtwranc"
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
            n_reps = p['r'], alpha = alpha, in_size = Int32(p['n']), compaction_factor = Int32(p['c']),
            remove_value = Int32(0))
end

function read_input!(input, p)
    for i in 1:p.in_size
        input[i] = p.remove_value
    end
    g = CRand(123)
    M = (p.in_size * p.compaction_factor) ÷ Int32(100)
    m = M
    while m > 0
        x = unsafe_trunc(Int32, Float32(p.in_size) * (Float32(crand(g)) / Float32(RAND_MAX)))
        if x < p.in_size
            if input[x + 1] == p.remove_value
                input[x + 1] = x + Int32(2)
                m -= 1
            end
        end
    end
end

# Bit mask and count of the kept elements of 32-element tile t. As in the
# CUDA kernel, positions are relative to the device partition and compared
# with the whole input size.
@inline function count_kernel(t, tcnt, tmask, in4, size::Int32, value::Int32)
    m = UInt32(0)
    b = (t - 1) % Int32 * Int32(8)
    e0 = (t - 1) % Int32 * Int32(32)
    Base.Cartesian.@nexprs 8 j -> begin
        @inbounds v_j = in4[b + Int32(j)]
        Base.Cartesian.@nexprs 4 q -> begin
            keep = (v_j[q].value != value) & (e0 + Int32(4 * (j - 1) + q - 1) < size)
            m |= ifelse(keep, UInt32(1) << (4 * (j - 1) + q - 1), UInt32(0))
        end
    end
    @inbounds tmask[t] = m
    @inbounds tcnt[t] = count_ones(m) % Int32
    return nothing
end

# parent[g] = sum of the (up to) 32 children of group g
@inline function sum32_kernel(g, parent, child, nchild::Int32)
    c0 = (g - 1) % Int32 * Int32(32)
    s = Int32(0)
    for c in c0 + Int32(1):min(c0 + Int32(32), nchild)
        @inbounds s += child[c]
    end
    @inbounds parent[g] = s
    return nothing
end

# children of group g become exclusive offsets, starting at the group's offset
@inline function scan32_kernel(g, parent, child, nchild::Int32)
    c0 = (g - 1) % Int32 * Int32(32)
    @inbounds off = parent[g]
    for c in c0 + Int32(1):min(c0 + Int32(32), nchild)
        @inbounds v = child[c]
        @inbounds child[c] = off
        off += v
    end
    return nothing
end

@inline function zero_kernel(i, a)
    @inbounds a[i] = Int32(0)
    return nothing
end

@inline function write_kernel(i, output, input, toff, tmask)
    e = (i - 1) % Int32
    t = e >> 5 + Int32(1)
    @inbounds m = tmask[t]
    bit = e & Int32(31)
    if (m >> bit) & UInt32(1) != UInt32(0)
        c = count_ones(m & ((UInt32(1) << bit) - UInt32(1))) % Int32
        @inbounds output[toff[t] + c + Int32(1)] = input[i]
    end
    return nothing
end

function compact_gpu!(output, input, in4, levels, tmask, size::Int32, value::Int32)
    ntiles = length(levels[1])
    JACC.parallel_for(range = ntiles, f = count_kernel, args = (levels[1], tmask, in4, size, value),
                      sync = false, shmem_size = 0)
    for k in 2:length(levels)
        JACC.parallel_for(range = length(levels[k]), f = sum32_kernel,
                          args = (levels[k], levels[k - 1], Int32(length(levels[k - 1]))),
                          sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = 1, f = zero_kernel, args = (levels[end],), sync = false, shmem_size = 0)
    for k in length(levels):-1:2
        JACC.parallel_for(range = length(levels[k]), f = scan32_kernel,
                          args = (levels[k], levels[k - 1], Int32(length(levels[k - 1]))),
                          sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = length(input), f = write_kernel, args = (output, input, levels[1], tmask),
                      sync = false, shmem_size = 0)
end

# Host tasks 0..cut-1, in task order; returns the number of kept elements.
function run_cpu!(matrix, reg, size, value, ldim, cut)
    REGS_CPU = REGS * ldim
    count = 0
    for my_s in 0:cut - 1
        l_count = 0
        pos = my_s * REGS_CPU
        for j in 1:REGS_CPU
            if pos < size
                @inbounds reg[j] = matrix[pos + 1]
                reg[j] != value && (l_count += 1)
            else
                @inbounds reg[j] = value
            end
            pos += 1
        end
        pos = count
        count += l_count
        for j in 1:REGS_CPU
            @inbounds if reg[j] != value
                matrix[pos + 1] = reg[j]
                pos += 1
            end
        end
    end
    return count
end

function cpu_streamcompaction!(input, size, value)
    pos = 0
    for my in 1:size
        if input[my] != value
            input[pos + 1] = input[my]
            pos += 1
        end
    end
end

function compare_output(outp, outpCPU, size)
    sum_delta2 = 0.0
    sum_ref2 = 0.0
    for i in 1:size
        sum_delta2 += abs(outp[i] - outpCPU[i])
        sum_ref2 += abs(outpCPU[i])
    end
    sum_ref2 == 0 && (sum_ref2 = 1.0)
    L1norm2 = sum_delta2 / sum_ref2
    println(L1norm2 >= 1e-6 ? "Test failed" : "Test Passed")
end

function main(args)
    p = parse_params(args)

    n_tasks = divceil(p.in_size, p.n_gpu_threads * REGS)
    n_tasks_cpu = unsafe_trunc(Int32, n_tasks * p.alpha)
    n_tasks_gpu = n_tasks - n_tasks_cpu
    task_size = p.n_gpu_threads * REGS
    gpu_size = n_tasks_gpu * task_size

    # zeros: the original leaves the tail past in_size uninitialised (malloc)
    h_in_out = zeros(T, n_tasks * task_size)
    read_input!(h_in_out, p)
    h_in_backup = h_in_out[1:p.in_size]

    @assert task_size % 32 == 0 "the device tiles need a multiple of 32 elements per task"
    d_in = JACC.zeros(T, gpu_size)
    d_in4 = reinterpret(V4, d_in)
    d_out = JACC.zeros(T, gpu_size)
    d_tmask = JACC.zeros(UInt32, gpu_size ÷ 32)
    levels = [JACC.zeros(Int32, gpu_size ÷ 32)]
    while length(levels[end]) > 1
        push!(levels, JACC.zeros(Int32, cld(length(levels[end]), 32)))
    end
    reg = Vector{T}(undef, task_size)

    max_gpu_threads = 256
    cpu_count = 0
    function rep!()
        copyto!(h_in_out, 1, h_in_backup, 1, p.in_size)
        gpu_size > 0 && copyto!(d_in, 1, h_in_out, n_tasks_cpu * task_size + 1, gpu_size)
        if p.n_gpu_blocks > 0
            @assert p.n_gpu_threads <= max_gpu_threads "The thread block size is greater than the maximum thread block size that can be used on this device"
            gpu_size > 0 && compact_gpu!(d_out, d_in, d_in4, levels, d_tmask, p.in_size, p.remove_value)
        end
        cpu_count = run_cpu!(h_in_out, reg, p.in_size, p.remove_value, p.n_gpu_threads, n_tasks_cpu)
        JACC.synchronize()
    end

    rep!()  # JIT warm-up, outside the timed region

    start = time_ns()
    for _ in 1:p.n_warmup + p.n_reps
        rep!()
    end
    elapsed = time_ns() - start
    @printf("Total stream compaction time for %d iterations: %f (ms)\n", p.n_reps + p.n_warmup,
            Float32(elapsed * 1.0f-6))

    if p.alpha < 1.0f0
        # h_flags[n_tasks_cpu] - offset in the original: the host's kept count
        copyto!(h_in_out, cpu_count + 1, Array(d_out), 1, gpu_size)
    end

    cpu_streamcompaction!(h_in_backup, p.in_size, p.remove_value)
    compare_output(h_in_out, h_in_backup, (p.in_size * p.compaction_factor) ÷ Int32(100))
    return 0
end

main(ARGS)
