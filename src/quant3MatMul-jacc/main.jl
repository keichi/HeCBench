# quant3MatMul: 3-bit quantized matrix-vector multiply (GPTQ), float and
# half2 ("faster") kernels. Ported from quant3MatMul-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCKWIDTH = Int32(256)
const BLOCKHEIGHT = Int32(24)

# The original's blocks are (row block, 256 columns); each thread caches the
# row block's 256 vector entries in shared memory (and, in the faster kernel,
# a 64x32 half2 dequantisation table) and atomically adds its partial dot
# product to mul[col]. Here a work item is one (row block, column): it reads
# the vector entries directly (uniform loads), computes the table entry
# deq2[v] = (v & 7, v >> 3) in place, and adds atomically as the original.
# Consecutive work items are consecutive columns.

@inline deq(s, t, z) = s * Float32(t) - z

@inline function vecquant3_kernel(i, vec, mat, mul, scales, zeros, width::Int32)
    i0 = (i - 1) % Int32
    rb, col = divrem(i0, width)
    row = BLOCKHEIGHT * rb
    vb = rb * BLOCKWIDTH  # (row / BLOCKHEIGHT) * BLOCKWIDTH, 0-based
    @inbounds scale = scales[col + 1]
    @inbounds zero = zeros[col + 1]
    res = 0.0f0
    idx = width * row + col
    k = Int32(0)
    while k < BLOCKWIDTH
        @inbounds tmp1 = reinterpret(UInt32, mat[idx + 1])
        for s in Int32(0):Int32(9)
            @inbounds res += deq(scale, (tmp1 >> (3 * s)) & 0x7, zero) * vec[vb + k + s + 1]
        end
        idx += width
        @inbounds tmp2 = reinterpret(UInt32, mat[idx + 1])
        tmp = (tmp1 >> 30) | ((tmp2 << 2) & 0x4)
        tmp2 >>= 1
        @inbounds res += deq(scale, tmp, zero) * vec[vb + k + 10 + 1]
        k += Int32(11)
        for s in Int32(0):Int32(9)
            @inbounds res += deq(scale, (tmp2 >> (3 * s)) & 0x7, zero) * vec[vb + k + s + 1]
        end
        idx += width
        @inbounds tmp1 = reinterpret(UInt32, mat[idx + 1])
        tmp = (tmp2 >> 30) | ((tmp1 << 1) & 0x6)
        tmp1 >>= 2
        @inbounds res += deq(scale, tmp, zero) * vec[vb + k + 10 + 1]
        k += Int32(11)
        for s in Int32(0):Int32(9)
            @inbounds res += deq(scale, (tmp1 >> (3 * s)) & 0x7, zero) * vec[vb + k + s + 1]
        end
        idx += width
        k += Int32(10)
    end
    @inbounds JACC.@atomic :monotonic mul[col + 1] += res
    return nothing
end

# __hfma2(__hfma2(deq2[v][off], scale, zero), blockvec[k], res2) on (x, y)
@inline function hstep(v::UInt32, sc::Float16, ze::Float16, vx::Float16, vy::Float16, rx::Float16, ry::Float16)
    dx = Float16(Int32(v & 0x7))
    dy = Float16(Int32(v >> 3))
    rx = fma(fma(dx, sc, ze), vx, rx)
    ry = fma(fma(dy, sc, ze), vy, ry)
    return rx, ry
end

@inline function vecquant3_faster_kernel(i, vec, mat, mul, scales, zeros, width::Int32)
    i0 = (i - 1) % Int32
    rb, col = divrem(i0, width)
    row = BLOCKHEIGHT * rb
    vb = rb * BLOCKWIDTH  # half index of blockvec[0].x
    @inbounds sc = Float16(scales[col + 1])
    @inbounds ze = Float16(-zeros[col + 1])
    idx = width * row + col
    k = Int32(0)
    res = 0.0f0
    blockwidth2 = BLOCKWIDTH ÷ Int32(2)
    while k < blockwidth2
        rx = ry = Float16(0)
        @inbounds tmp1 = reinterpret(UInt32, mat[idx + 1])
        for s in Int32(0):Int32(4)
            h = vb + 2 * (k + s)
            @inbounds rx, ry = hstep((tmp1 >> (6 * s)) & 0x3f, sc, ze, vec[h + 1], vec[h + 2], rx, ry)
        end
        idx += width
        @inbounds tmp2 = reinterpret(UInt32, mat[idx + 1])
        tmp = (tmp1 >> 30) | ((tmp2 << 2) & 0x3c)
        h = vb + 2 * (k + 5)
        @inbounds rx, ry = hstep(tmp, sc, ze, vec[h + 1], vec[h + 2], rx, ry)
        tmp2 >>= 4
        k += Int32(6)
        for s in Int32(0):Int32(3)
            h = vb + 2 * (k + s)
            @inbounds rx, ry = hstep((tmp2 >> (6 * s)) & 0x3f, sc, ze, vec[h + 1], vec[h + 2], rx, ry)
        end
        idx += width
        @inbounds tmp1 = reinterpret(UInt32, mat[idx + 1])
        tmp = (tmp2 >> 24) | ((tmp1 << 4) & 0x30)
        h = vb + 2 * (k + 4)
        @inbounds rx, ry = hstep(tmp, sc, ze, vec[h + 1], vec[h + 2], rx, ry)
        tmp1 >>= 2
        k += Int32(5)
        for s in Int32(0):Int32(4)
            h = vb + 2 * (k + s)
            @inbounds rx, ry = hstep((tmp1 >> (6 * s)) & 0x3f, sc, ze, vec[h + 1], vec[h + 2], rx, ry)
        end
        idx += width
        k += Int32(5)
        res += Float32(rx) + Float32(ry)
    end
    @inbounds JACC.@atomic :monotonic mul[col + 1] += res
    return nothing
end

function vecquant3matmul!(f, vec, mat, mul, scales, zeros, height::Int32, width::Int32)
    nrb = (height + BLOCKHEIGHT - Int32(1)) ÷ BLOCKHEIGHT
    fill!(mul, 0.0f0)  # cudaMemset
    JACC.parallel_for(range = Int(nrb) * Int(width), f = f,
                      args = (vec, mat, mul, scales, zeros, width), sync = false, shmem_size = 0)
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    m = 12288 * 4
    n = 12288
    mat_height = m ÷ 1024 * 96  # 4608
    mat_width = n
    mat_size = mat_height * mat_width
    vec_size = m
    mul_size = n

    h_input = ones(Float32, vec_size)
    h_input_half = ones(Float16, vec_size)

    h_weight = Vector{Int32}(undef, mat_size)
    p1 = Int32(0b01001001001001001001001001001001)
    for i in 0:3:(mat_height - 1), j in 0:(mat_width - 1)
        h_weight[i * mat_width + j + 1] = p1
        h_weight[(i + 1) * mat_width + j + 1] = p1 << 1
        h_weight[(i + 2) * mat_width + j + 1] = p1 << 2
    end
    h_scale = fill(-1.0f0, mul_size)
    h_bias = zeros(Float32, mul_size)
    h_output = Vector{Float32}(undef, mul_size)

    d_input = JACC.array(h_input)
    d_input_half = JACC.array(h_input_half)
    d_weight = JACC.array(h_weight)
    d_scale = JACC.array(h_scale)
    d_bias = JACC.array(h_bias)
    d_output = JACC.array(Float32, mul_size)
    H, W = Int32(mat_height), Int32(mat_width)

    for (f, vin) in ((vecquant3_kernel, d_input), (vecquant3_faster_kernel, d_input_half))
        vecquant3matmul!(f, vin, d_weight, d_output, d_scale, d_bias, H, W)
        copyto!(h_output, 1, d_output, 1, mul_size)
        ok = all(==(-49152.0f0), h_output)
        println(ok ? "PASS" : "FAIL")
    end

    reps = Ref(0)
    for (f, vin, label) in ((vecquant3_kernel, d_input, "kernel"),
                            (vecquant3_faster_kernel, d_input_half, "faster kernel"))
        work = () -> for _ in 1:reps[]
            vecquant3matmul!(f, vin, d_weight, d_output, d_scale, d_bias, H, W)
        end
        reps[] = 0
        elapsed_ns(work)  # compile the timed closure
        reps[] = repeat
        t = elapsed_ns(work)
        @printf("Average execution time of the %s: %f (us)\n", label, (t * 1.0f-3) / repeat)
    end
end

main(ARGS)
