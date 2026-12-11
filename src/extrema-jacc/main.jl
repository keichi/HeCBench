# extrema: relative extrema (boolrelextrema) in 1D and 2D.
# Ported from extrema-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const sdiv = Core.Intrinsics.sdiv_int
const srem = Core.Intrinsics.srem_int

@inline clip_plus(clip, n, plus) = plus >= n ? (clip ? n - Int32(1) : plus - n) : plus
@inline clip_minus(clip, n, minus) = minus < 0 ? (clip ? Int32(0) : minus + n) : minus

# The loop over o, unrolled 4x as nvcc does (the loads of 4 steps overlap);
# pm(o) gives the 0-based (plus, minus) indices.
@inline function extremum(data, inp, order, pm)
    temp = true
    o = Int32(1)
    while o + Int32(3) <= order
        Base.Cartesian.@nexprs 4 k -> begin
            (plus_k, minus_k) = pm(o + Int32(k - 1))
            @inbounds a_k = inp[plus_k+1]
            @inbounds b_k = inp[minus_k+1]
        end
        Base.Cartesian.@nexprs 4 k -> (temp &= (data > a_k) & (data >= b_k))
        o += Int32(4)
    end
    while o <= order
        plus, minus = pm(o)
        @inbounds temp &= data > inp[plus+1]
        @inbounds temp &= data >= inp[minus+1]
        o += Int32(1)
    end
    return temp
end

@inline function relextrema_1D(i, n, order, clip, inp, results)
    tid = (i - 1) % Int32
    @inbounds data = inp[tid+1]
    temp = extremum(data, inp, order,
                    o -> (clip_plus(clip, n, tid + o), clip_minus(clip, n, tid - o)))
    @inbounds results[tid+1] = temp
    return nothing
end

# Each run of 256 items covers one 16x16 block of the original grid (gx blocks
# along x), so neighbouring rows are reused through L1 as in CUDA.
@inline function relextrema_2D(i, gx, in_x, in_y, order, clip, axis, inp, results)
    l = (i - 1) % Int32
    b = l >> 8
    ty = srem(b, gx) * Int32(16) + (l & Int32(15))
    tx = sdiv(b, gx) * Int32(16) + ((l >> 4) & Int32(15))
    (tx < in_y && ty < in_x) || return nothing
    tid = tx * in_x + ty
    @inbounds data = inp[tid+1]
    temp = if axis == 0
        extremum(data, inp, order, o -> (clip_plus(clip, in_y, tx + o) * in_x + ty,
                                          clip_minus(clip, in_y, tx - o) * in_x + ty))
    else
        extremum(data, inp, order, o -> (tx * in_x + clip_plus(clip, in_x, ty + o),
                                          tx * in_x + clip_minus(clip, in_x, ty - o)))
    end
    @inbounds results[tid+1] = temp
    return nothing
end

# reference.h: clip_both, serial loops
function clip_both(clip, n, plus, minus)
    if clip
        plus >= n && (plus = n - 1)
        minus < 0 && (minus = 0)
    else
        plus >= n && (plus -= n)
        minus < 0 && (minus += n)
    end
    return plus, minus
end

function cpu_relextrema_1D(n, order, clip, inp, results)
    for tid in 0:n-1
        data = inp[tid+1]
        temp = true
        for o in 1:order
            plus, minus = clip_both(clip, n, tid + o, tid - o)
            temp &= data > inp[plus+1]
            temp &= data >= inp[minus+1]
        end
        results[tid+1] = temp
    end
end

function cpu_relextrema_2D(in_x, in_y, order, clip, axis, inp, results)
    for tx in 0:in_y-1, ty in 0:in_x-1
        tid = tx * in_x + ty
        data = inp[tid+1]
        temp = true
        for o in 1:order
            if axis == 0
                plus, minus = clip_both(clip, in_y, tx + o, tx - o)
                plus = plus * in_x + ty
                minus = minus * in_x + ty
            else
                plus, minus = clip_both(clip, in_x, ty + o, ty - o)
                plus = tx * in_x + plus
                minus = tx * in_x + minus
            end
            temp &= data > inp[plus+1]
            temp &= data >= inp[minus+1]
        end
        results[tid+1] = temp
    end
end

const g = CRand(1)  # the original never calls srand

function gen_input(::Type{T}, length) where {T}
    x = Vector{T}(undef, length)
    for i in 1:length
        x[i] = T(crand(g) % Int32(length))
    end
    return x
end

function test_1D(::Type{T}, length, order, clip, repeat, type) where {T}
    x = gen_input(T, length)
    cpu_r = Vector{Bool}(undef, length)
    gpu_r = Vector{Bool}(undef, length)
    d_x = JACC.array(x)
    d_result = JACC.array(Bool, length)
    n, ord = Int32(length), Int32(order)

    launch() = JACC.parallel_for(range = length, f = relextrema_1D,
        args = (n, ord, clip, d_x, d_result), threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average 1D kernel (type = %s, order = %d, clip = %d) execution time %f (s)\n",
            type, order, clip, Float32(time) * 1.0f-9 / repeat)

    copyto!(gpu_r, d_result)
    cpu_relextrema_1D(length, order, clip, x, cpu_r)
    cpu_r != gpu_r && println("1D test: FAILED")
    return Int64(time)
end

function test_2D(::Type{T}, length_x, length_y, order, clip, axis, repeat, type) where {T}
    length = length_x * length_y
    x = gen_input(T, length)
    cpu_r = Vector{Bool}(undef, length)
    gpu_r = Vector{Bool}(undef, length)
    d_x = JACC.array(x)
    d_result = JACC.array(Bool, length)

    gx, gy = cld(length_x, 16), cld(length_y, 16)
    launch() = JACC.parallel_for(range = gx * gy * 256, f = relextrema_2D,
        args = (Int32(gx), Int32(length_x), Int32(length_y), Int32(order), clip, Int32(axis), d_x, d_result),
        threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average 2D kernel (type = %s, order = %d, clip = %d, axis = %d) execution time %f (s)\n",
            type, order, clip, axis, Float32(time) * 1.0f-9 / repeat)

    copyto!(gpu_r, d_result)
    cpu_relextrema_2D(length_x, length_y, order, clip, axis, x, cpu_r)
    cpu_r != gpu_r && println("2D test: FAILED")
    return Int64(time)
end

function main(args)
    if length(args) != 1
        println("Usage ./main <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    types = ((Int32, "int"), (Int64, "long"), (Float32, "float"), (Float64, "double"))

    time = Int64(0)
    order = 1
    while order <= 128
        for (T, s) in types
            time += test_1D(T, 1000000, order, true, repeat, s)
        end
        order *= 2
    end
    for axis in (1, 0)
        order = 1
        while order <= 128
            for (T, s) in types
                time += test_2D(T, 1000, 1000, order, true, axis, repeat, s)
            end
            order *= 2
        end
    end

    @printf("\n-----------------------------------------------\n")
    @printf("Total kernel execution time: %f (s)", time * 1e-9)
    @printf("\n-----------------------------------------------\n")
end

main(ARGS)
