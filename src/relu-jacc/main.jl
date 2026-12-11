# relu: ReluGrad on half precision (half2 and 8-half vector kernels) and
# Relu on four packed signed chars per int (two kernels).
# Ported from relu-cuda. Usage: julia --project=../jacc-common main.jl <count> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const H2 = NTuple{2, VecElement{Float16}}  # half2: 32-bit loads/stores
const H8 = NTuple{8, VecElement{Float16}}  # float4 of halves: 128-bit loads/stores
const VectorSize = 8
const kThreadInBlock = 256

divup(count, size) = (count + size - 1) ÷ size

# scalar tail element, as in the CUDA kernels and the reference
@inline function relu_grad_scalar(grad_h::Float16, feature_h::Float16)
    grad_f = Float32(grad_h)
    feature_f = Float32(feature_h)
    backprop_f = feature_f > 0 ? grad_f : 0.0f0
    return Float16(backprop_f)
end

# __hmul2(__hgt2(feature, 0), gradient) on one half lane
@inline relu_grad_lane(g::VecElement{Float16}, f::VecElement{Float16}) =
    VecElement(ifelse(f.value > Float16(0), Float16(1), Float16(0)) * g.value)

# CUDA: grid-stride loop over half2; the grid has one thread per half2 (plus
# the odd tail), so here one work item per half2 and one for the tail.
@inline function relu_grad_impl1(i, gradient2, feature2, backprop2, gradient, feature, backprop,
                                 half2_count::Int32, count::Int32)
    index = (i - 1) % Int32
    if index < half2_count
        @inbounds g = gradient2[index + 1]
        @inbounds f = feature2[index + 1]
        @inbounds backprop2[index + 1] = (relu_grad_lane(g[1], f[1]), relu_grad_lane(g[2], f[2]))
    elseif (count & Int32(1)) == 1 && index == half2_count
        @inbounds backprop[count] = relu_grad_scalar(gradient[count], feature[count])
    end
    return nothing
end

@inline function relu_grad_impl2(i, gradient8, feature8, backprop8, gradient, feature, backprop,
                                 half8_count::Int32, count::Int32)
    index = (i - 1) % Int32
    if index < half8_count
        @inbounds g = gradient8[index + 1]
        @inbounds f = feature8[index + 1]
        @inbounds backprop8[index + 1] = (relu_grad_lane(g[1], f[1]), relu_grad_lane(g[2], f[2]),
                                          relu_grad_lane(g[3], f[3]), relu_grad_lane(g[4], f[4]),
                                          relu_grad_lane(g[5], f[5]), relu_grad_lane(g[6], f[6]),
                                          relu_grad_lane(g[7], f[7]), relu_grad_lane(g[8], f[8]))
    end
    remaining_count = count % Int32(VectorSize)
    if index < remaining_count
        j = half8_count * Int32(VectorSize) + index + 1
        @inbounds backprop[j] = relu_grad_scalar(gradient[j], feature[j])
    end
    return nothing
end

# max(signed char, 0) on each byte of x
@inline function relu4(x::Int32)
    bx = (x & 0xFF) % Int8
    by = ((x >> 8) & 0xFF) % Int8
    bz = ((x >> 16) & 0xFF) % Int8
    bw = ((x >> 24) & 0xFF) % Int8
    vx = UInt32(max(bx, Int8(0)))
    vy = UInt32(max(by, Int8(0)))
    vz = UInt32(max(bz, Int8(0)))
    vw = UInt32(max(bw, Int8(0)))
    return reinterpret(Int32, vw << 24 | vz << 16 | vy << 8 | vx)
end

@inline function relu_impl1(i, count::Int32, input, output)
    @inbounds output[i] = relu4(input[i])
    return nothing
end

# __vmaxs4(x, 0): no byte-SIMD intrinsic in JACC, same per-byte code as impl1
@inline function relu_impl2(i, count::Int32, input, output)
    @inbounds output[i] = relu4(input[i])
    return nothing
end

function relu_grad_reference!(backprop, gradient, feature)
    for i in eachindex(backprop)
        backprop[i] = relu_grad_scalar(gradient[i], feature[i])
    end
end

function relu_reference!(output, input)
    for i in eachindex(output)
        c1 = (input[i] & 0xFF) % Int8
        c2 = ((input[i] >> 8) & 0xFF) % Int8
        c3 = ((input[i] >> 16) & 0xFF) % Int8
        c4 = ((input[i] >> 24) & 0xFF) % Int8
        x = c1 > 0 ? UInt32(c1) : UInt32(0)
        y = c2 > 0 ? UInt32(c2) : UInt32(0)
        z = c3 > 0 ? UInt32(c3) : UInt32(0)
        w = c4 > 0 ? UInt32(c4) : UInt32(0)
        output[i] = reinterpret(Int32, w << 24 | z << 16 | y << 8 | x)
    end
end

function check_half(h, r)
    for i in eachindex(h)
        if abs(Float32(h[i]) - Float32(r[i])) > 1.0f-3
            return true
        end
    end
    return false
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <count> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    count = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    h_feature = Vector{Float16}(undef, count)
    h_gradient = Vector{Float16}(undef, count)
    h_backprop = Vector{Float16}(undef, count)
    r_backprop = Vector{Float16}(undef, count)

    engine = MT19937(19937)
    for i in 1:count
        h_feature[i] = Float16(uniform_float(engine, -1.0f0, 1.0f0))
        h_gradient[i] = Float16(1.0f0)
    end

    relu_grad_reference!(r_backprop, h_gradient, h_feature)

    d_gradient = JACC.array(h_gradient)
    d_feature = JACC.array(h_feature)
    d_backprop = JACC.array(Float16, Int(count))

    aligned = UInt(pointer(d_gradient)) % 16 == 0 &&
              UInt(pointer(d_feature)) % 16 == 0 &&
              UInt(pointer(d_backprop)) % 16 == 0
    @printf("16-byte aligned pointers: %s\n", aligned ? "Yes" : "No")

    half2_count = count >> 1
    v2(a) = reinterpret(H2, view(a, 1:2 * Int(half2_count)))
    g2, f2, b2 = v2(d_gradient), v2(d_feature), v2(d_backprop)
    n1 = Int(half2_count) + Int(count & 1)
    impl1() = n1 > 0 && JACC.parallel_for(range = n1, f = relu_grad_impl1,
        args = (g2, f2, b2, d_gradient, d_feature, d_backprop, half2_count, count),
        threads = kThreadInBlock, shmem_size = 0, sync = false)

    half8_count = count ÷ Int32(VectorSize)
    v8(a) = reinterpret(H8, view(a, 1:VectorSize * Int(half8_count)))
    g8, f8, b8 = v8(d_gradient), v8(d_feature), v8(d_backprop)
    n2 = max(Int(half8_count), Int(count % VectorSize))
    impl2() = n2 > 0 && JACC.parallel_for(range = n2, f = relu_grad_impl2,
        args = (g8, f8, b8, d_gradient, d_feature, d_backprop, half8_count, count),
        threads = kThreadInBlock, shmem_size = 0, sync = false)

    impl1(); impl2()  # JIT warm-up; every timed launch rewrites d_backprop

    time = elapsed_ns() do
        for _ in 1:repeat
            impl1()
        end
    end
    @printf("Average execution time of ReluGrad_impl1 Kernel: %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_backprop, d_backprop)
    @printf("%s\n", check_half(h_backprop, r_backprop) ? "FAIL" : "PASS")

    time = elapsed_ns() do
        for _ in 1:repeat
            impl2()
        end
    end
    @printf("Average execution time of ReluGrad_impl2 Kernel: %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_backprop, d_backprop)
    @printf("%s\n", check_half(h_backprop, r_backprop) ? "FAIL" : "PASS")

    #---------------------------------------------------------------------------
    # RELU
    #---------------------------------------------------------------------------

    h_in = Vector{Int32}(undef, count)
    h_out = Vector{Int32}(undef, count)
    r_out = Vector{Int32}(undef, count)

    # uniform_int_distribution<unsigned char>(0, 255): same Lemire draw as <int>;
    # the four operands of | are drawn left to right (checked against g++)
    for i in 1:count
        b0 = UInt32(uniform_int(engine, 0, 255))
        b1 = UInt32(uniform_int(engine, 0, 255))
        b2 = UInt32(uniform_int(engine, 0, 255))
        b3 = UInt32(uniform_int(engine, 0, 255))
        h_in[i] = reinterpret(Int32, b0 | b1 << 8 | b2 << 16 | b3 << 24)
    end

    relu_reference!(r_out, h_in)

    d_in = JACC.array(h_in)
    d_out = JACC.array(Int32, Int(count))

    relu1() = JACC.parallel_for(range = Int(count), f = relu_impl1, args = (count, d_in, d_out),
                                threads = kThreadInBlock, shmem_size = 0, sync = false)
    relu2() = JACC.parallel_for(range = Int(count), f = relu_impl2, args = (count, d_in, d_out),
                                threads = kThreadInBlock, shmem_size = 0, sync = false)
    relu1(); relu2()  # JIT warm-up

    time = elapsed_ns() do
        for _ in 1:repeat
            relu1()
        end
    end
    @printf("Average execution time of Relu_impl1 Kernel : %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_out, d_out)
    @printf("%s\n", h_out != r_out ? "FAIL" : "PASS")

    time = elapsed_ns() do
        for _ in 1:repeat
            relu2()
        end
    end
    @printf("Average execution time of Relu_impl2 Kernel: %f (us)\n",
            (Float32(time) * 1.0f-3) / repeat)

    copyto!(h_out, d_out)
    @printf("%s\n", h_out != r_out ? "FAIL" : "PASS")
end

main(ARGS)
