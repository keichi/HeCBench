# popcount: six implementations of a 64-bit population count.
# Ported from popcount-cuda. Usage: julia --project=../jacc-common main.jl <length> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const m1  = 0x5555555555555555
const m2  = 0x3333333333333333
const m4  = 0x0f0f0f0f0f0f0f0f
const h01 = 0x0101010101010101

const BLOCK_SIZE = 256

function popcount_ref(x::UInt64)
    count = Int32(0)
    while x != 0
        x &= x - 1
        count += Int32(1)
    end
    return count
end

@inline function pc1(i, data, r)
    @inbounds x = data[i]
    x -= (x >> 1) & m1
    x = (x & m2) + ((x >> 2) & m2)
    x = (x + (x >> 4)) & m4
    x += x >> 8
    x += x >> 16
    x += x >> 32
    @inbounds r[i] = (x & 0x7f) % Int32
    return nothing
end

@inline function pc2(i, data, r)
    @inbounds x = data[i]
    x -= (x >> 1) & m1
    x = (x & m2) + ((x >> 2) & m2)
    x = (x + (x >> 4)) & m4
    @inbounds r[i] = ((x * h01) >> 56) % Int32
    return nothing
end

@inline function pc3(i, data, r)
    count = Int32(0)  # char in the original; the count is at most 64
    @inbounds x = data[i]
    while x != 0
        x &= x - 1
        count += Int32(1)
    end
    @inbounds r[i] = count
    return nothing
end

@inline function pc4(i, data, r)
    @inbounds x = data[i]
    cnt = Int8(0)
    for _ in Int8(0):Int8(63)
        cnt += (x & 0x1) % Int8
        x = x >> 1
    end
    @inbounds r[i] = Int32(cnt)
    return nothing
end

@inline function pc5(i, data, r, lut)
    @inbounds begin
        x = data[i]
        i1 = lut[(x & 0xFF) + 1]
        i2 = lut[((x >> 8) & 0xFF) + 1]
        i3 = lut[((x >> 16) & 0xFF) + 1]
        i4 = lut[((x >> 24) & 0xFF) + 1]
        i5 = lut[((x >> 32) & 0xFF) + 1]
        i6 = lut[((x >> 40) & 0xFF) + 1]
        i7 = lut[((x >> 48) & 0xFF) + 1]
        i8 = lut[((x >> 56) & 0xFF) + 1]
        r[i] = (Int32(i1) + Int32(i2)) + (Int32(i3) + Int32(i4)) +
               (Int32(i5) + Int32(i6)) + (Int32(i7) + Int32(i8))
    end
    return nothing
end

@inline pc6(i, data, r) = (@inbounds r[i] = Int32(count_ones(data[i])); nothing)

const LUT = UInt8[count_ones(b) for b in 0:255]

function checkResults(d, r)
    error = any(i -> popcount_ref(d[i]) != r[i], eachindex(d))
    println(error ? "Fail" : "Success")
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <length> <repeat>")
        exit(1)
    end
    len = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    g = CRand(2)
    data = Vector{UInt64}(undef, len)
    for i in 1:len
        t = UInt64(crand(g)) << 32
        data[i] = t | UInt64(crand(g))
    end
    result = Vector{Int32}(undef, len)

    d_data = JACC.array(data)
    d_result = JACC.array(Int32, Int(len))
    d_lut = JACC.array(UInt8, 256)  # the original's __constant__ lut

    for (name, k) in (("pc1", pc1), ("pc2", pc2), ("pc3", pc3), ("pc4", pc4), ("pc5", pc5), ("pc6", pc6))
        if k === pc5
            launch = () -> begin
                copyto!(d_lut, LUT)  # cudaMemcpyToSymbol inside the timed loop, as the original
                JACC.parallel_for(range = len, f = pc5, args = (d_data, d_result, d_lut),
                                  threads = BLOCK_SIZE, sync = false, shmem_size = 0)
            end
        else
            launch = () -> JACC.parallel_for(range = len, f = k, args = (d_data, d_result),
                                             threads = BLOCK_SIZE, sync = false, shmem_size = 0)
        end
        launch()  # JIT warm-up (the original has none)
        t = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        @printf("Average kernel execution time (%s): %f (us)\n", name, (t * 1e-3) / repeat)
        copyto!(result, d_result)
        checkResults(data, result)
    end
end

main(ARGS)
