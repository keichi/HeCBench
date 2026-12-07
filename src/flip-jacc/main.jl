# flip: torch.flip of a 3D tensor along its first num_flip_dims dimensions (FP32 and FP64).
# Ported from flip-omp (same as flip-cuda). Usage:
#   julia --project=../jacc-common main.jl <number of dimensions> <size of each dimension> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Source offset (0-based) of output element linear_index; shared by the device
# kernel and the CPU reference (reference.h is the same code). 64-bit math as the original.
@inline function flip_offset(linear_index::Int64, flip_dims, flip_dims_size::Int64, strides,
                             strides_contiguous, shape, total_dims::Int64)
    cur_indices = linear_index
    rem = Int64(0)
    dst_offset = Int64(0)
    for i in Int64(0):(total_dims - 1)
        temp = cur_indices
        @inbounds cur_indices = cur_indices ÷ strides_contiguous[i + 1]
        @inbounds rem = temp - cur_indices * strides_contiguous[i + 1]
        for j in Int64(0):(flip_dims_size - 1)
            # flip the indices if it is in flip_dims
            @inbounds if i == flip_dims[j + 1]
                cur_indices = shape[i + 1] - 1 - cur_indices
            end
        end
        @inbounds dst_offset += cur_indices * strides[i + 1]
        cur_indices = rem
    end
    return dst_offset
end

@inline function flip_kernel(i, in_tensor, out_tensor, flip_dims, flip_dims_size, strides,
                             strides_contiguous, shape, total_dims)
    linear_index = Int64(i - 1)
    dst_offset = flip_offset(linear_index, flip_dims, flip_dims_size, strides,
                             strides_contiguous, shape, total_dims)
    @inbounds out_tensor[i] = in_tensor[dst_offset + 1]
    return nothing
end

function flip_kernel_cpu(in_tensor, out_tensor, n, flip_dims, flip_dims_size, strides,
                         strides_contiguous, shape, total_dims)
    # elements are independent (the original uses omp parallel for)
    Threads.@threads for lid in Int64(0):(n - 1)
        dst_offset = flip_offset(lid, flip_dims, flip_dims_size, strides,
                                 strides_contiguous, shape, total_dims)
        out_tensor[lid + 1] = in_tensor[dst_offset + 1]
    end
end

# display the values of a property in a tensor
function property(name, p)
    @printf("%s: ( ", name)
    for v in p
        @printf("%lu ", v)
    end
    @printf(")\n")
end

function flip(::Type{T}, num_dims::Int64, num_flip_dims::Int64, dim_size::Int32, repeat::Int32) where {T}
    shape = Int64[dim_size for _ in 1:num_dims]
    n = Int64(1)
    for i in 1:num_dims
        n = n * shape[i]
    end
    flipd = Int64[i for i in 0:(num_flip_dims - 1)]
    stride = Int64[shape[2] * shape[3], shape[3], 1]

    property("shape", shape)
    property("flip_dims", flipd)
    property("stride", stride)

    input = Vector{T}(undef, n)
    for i in 0:(n - 1)
        input[i + 1] = T(i % Int32)  # (scalar_t) i with an int i
    end
    output_ref = Vector{T}(undef, n)

    d_input = JACC.array(input)
    d_output = JACC.zeros(T, n)
    d_flip_dims = JACC.array(flipd)
    d_shape = JACC.array(shape)
    d_strides = JACC.array(stride)
    d_strides_contiguous = JACC.array(stride)

    launch() = JACC.parallel_for(range = n, f = flip_kernel,
        args = (d_input, d_output, d_flip_dims, num_flip_dims, d_strides,
                d_strides_contiguous, d_shape, num_dims),
        threads = 256, shmem_size = 0, sync = false)

    # warmup and verify
    launch()
    flip_kernel_cpu(input, output_ref, n, flipd, num_flip_dims, stride, stride, shape, num_dims)
    output = Array(d_output)
    # memcmp: bitwise comparison
    error = reinterpret(UInt8, output) != reinterpret(UInt8, output_ref)
    println(error ? "FAIL" : "PASS")

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average execution time of the flip kernel: %f (ms)\n", (t * 1.0f-6) / repeat)
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of dimensions> <size of each dimension> <repeat>")
        exit(1)
    end
    num_dims = Int64(parse(Int32, args[1]))
    dim_size = parse(Int32, args[2])
    repeat = parse(Int32, args[3])
    num_flip_dims = num_dims

    println("=========== Data type is FP32 ==========")
    flip(Float32, num_dims, num_flip_dims, dim_size, repeat)
    GC.gc()
    println("=========== Data type is FP64 ==========")
    flip(Float64, num_dims, num_flip_dims, dim_size, repeat)
end

main(ARGS)
