# romberg: Romberg integration of exp(x)*sin(x) over [A, B], one sub-interval per work-group.
# Ported from romberg-cuda (romberg-omp races on the shared limits a, b and sums
# the result on the host inside the timed loop).
# Usage: julia --project=../jacc-common main.jl NWG WGS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const A = 0
const B = 15
const ROW_SIZE = Int32(17)
const EPS = 1e-7

@inline f(x::Float64) = exp(x) * sin(x)
# Host reference with glibc's exp/sin, as the original's (Julia's differ in the
# last bit; the GPU sum sits at 0.96 EPS from the reference at 128 64).
f_host(x::Float64) = ccall((:exp, "libm.so.6"), Float64, (Float64,), x) * ccall((:sin, "libm.so.6"), Float64, (Float64,), x)

# Interval of work-group blk (0-based) out of nwg, as the CUDA kernel computes it.
@inline function interval(a::Float64, b::Float64, blk::Int32, nwg::Int32)
    diff = (b - a) / nwg
    return a + blk * diff, a + (blk + Int32(1)) * diff
end

# Stage 1 (the CUDA kernel up to __syncthreads): work item `tid` of work-group
# `blk` accumulates its trapezoid samples per Romberg row, written to
# partial[(blk * ROW_SIZE + row) * wgs + tid + 1] (CUDA's per-thread local_col).
@inline function sample_kernel(i, partial, a0::Float64, b0::Float64, nwg::Int32, wgs::Int32)
    i0 = (i - 1) % Int32
    blk, tid = divrem(i0, wgs)
    a, b = interval(a0, b0, blk, nwg)
    max_eval = Int32(1) << (ROW_SIZE - Int32(1))
    step = (b - a) / max_eval
    base = blk * ROW_SIZE * wgs + tid + Int32(1)
    for r in Int32(0):(ROW_SIZE - Int32(1))
        @inbounds partial[base + r * wgs] = 0.0
    end
    if tid == Int32(0)
        k = wgs
        @inbounds partial[base] = f(a) + f(b)
    else
        k = tid
    end
    while k < max_eval
        # ROW_SIZE - getFirstSetBitPos(k), getFirstSetBitPos = log2(k & -k) + 1
        r = ROW_SIZE - Int32(1) - trailing_zeros(k) % Int32
        j = base + r * wgs
        @inbounds partial[j] += 2.0 * f(a + step * k)
        k += wgs
    end
    return nothing
end

# Stage 2 (thread 0 after the column sums): sum each row over the work-group's
# work items in thread order, then the Romberg table.
@inline function table_kernel(blk1, result, partial, a0::Float64, b0::Float64, nwg::Int32, wgs::Int32)
    blk = (blk1 - 1) % Int32
    a, b = interval(a0, b0, blk, nwg)
    table = ntuple(_ -> 0.0, Val(17))
    acc = 0.0
    for k in Int32(0):(ROW_SIZE - Int32(1))
        s = 0.0
        off = (blk * ROW_SIZE + k) * wgs
        for t in Int32(1):wgs
            @inbounds s += partial[off + t]
        end
        acc = k == Int32(0) ? s : acc + s  # table[k] = table[k-1] + smem[k]
        table = Base.setindex(table, acc * ((b - a) / (Int32(1) << (k + Int32(1)))), k + 1)
    end
    for col in Int32(0):(ROW_SIZE - Int32(2))
        for row in (ROW_SIZE - Int32(1)):Int32(-1):(col + Int32(1))
            @inbounds t = table[row + 1] + (table[row + 1] - table[row]) / ((Int32(1) << (Int32(2) * col + Int32(1))) - Int32(1))
            table = Base.setindex(table, t, row + 1)
        end
    end
    @inbounds result[blk1] = table[ROW_SIZE]
    return nothing
end

function reference(f, a::Float64, b::Float64, max_steps::Int, acc::Float64)
    Rp = zeros(max_steps)
    Rc = zeros(max_steps)
    h = b - a
    Rp[1] = (f(a) + f(b)) * h * 0.5
    for i in 1:(max_steps - 1)
        h /= 2.0
        c = 0.0
        ep = 1 << (i - 1)
        for j in 1:ep
            c += f(a + (2 * j - 1) * h)
        end
        Rc[1] = h * c + 0.5 * Rp[1]
        for j in 1:i
            n_k = 4.0^j
            Rc[j + 1] = (n_k * Rc[j] - Rp[j]) / (n_k - 1)
        end
        if i > 1 && abs(Rp[i] - Rc[i + 1]) < acc
            return Rc[i]
        end
        Rp, Rc = Rc, Rp
    end
    return Rp[max_steps]
end

function main(args)
    if length(args) != 3
        print("Usage: main.jl <number of work-groups> ")
        print("<work-group size> <repeat>\n")
        exit(1)
    end
    nwg, wgs, repeat = parse.(Int, args)
    nwg32, wgs32 = Int32(nwg), Int32(wgs)

    d_result = JACC.array(Float64, nwg)
    d_partial = JACC.array(Float64, nwg * wgs * Int(ROW_SIZE))
    a, b = Float64(A), Float64(B)

    function launch()
        JACC.parallel_for(range = nwg * wgs, f = sample_kernel, threads = wgs, sync = false, shmem_size = 0,
            args = (d_partial, a, b, nwg32, wgs32))
        JACC.parallel_for(range = nwg, f = table_kernel, sync = false, shmem_size = 0,
            args = (d_result, d_partial, a, b, nwg32, wgs32))
    end
    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", Float32(t) * 1.0f-9 / repeat)

    h_result = Array(d_result)
    s = 0.0
    for k in 1:nwg
        s += h_result[k]
    end
    ref_sum = reference(f_host, a, b, Int(ROW_SIZE), EPS)
    println(abs(s - ref_sum) > EPS ? "FAIL" : "PASS")
end

main(ARGS)
