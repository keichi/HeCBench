# maxpool3d: 2x2 max pooling over a stack of images.
# Ported from maxpool3d-omp. Usage: julia --project=../jacc-common main.jl <image width> <image height> <image count> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DTYPE = Float32

# One work item per output pixel, x fastest (the CUDA version's 3D grid).
@inline function maxpool3d_kernel(i, i_img, o_img, Hstride::Int32, Vstride::Int32,
                                  pool_width::Int32, pool_height::Int32,
                                  i_img_width::Int32, i_img_height::Int32,
                                  o_img_width::Int32, o_img_height::Int32)
    z, rem = divrem((i - 1) % Int32, o_img_width * o_img_height)
    y, x = divrem(rem, o_img_width)
    xidx = Hstride * x
    yidx = Vstride * y
    maxval = DTYPE(0)
    for r in Int32(0):(pool_height - Int32(1))
        idxIntmp = ((z * i_img_height + yidx + r) * i_img_width) + xidx
        for c in Int32(0):(pool_width - Int32(1))
            idxIn = idxIntmp + c
            @inbounds maxval = max(maxval, i_img[idxIn + Int32(1)])
        end
    end
    @inbounds o_img[i] = maxval  # = (((z * o_img_height) + y) * o_img_width) + x
    return nothing
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <image width> <image height> <image count> <repeat>")
        exit(1)
    end
    i_img_width, i_img_height, i_img_count, repeat = parse.(Int32, args)

    Hstride, Vstride = Int32(2), Int32(2)
    o_img_width = i_img_width ÷ Hstride
    o_img_height = i_img_height ÷ Vstride

    @printf("input image width %d Hstride %d\n", i_img_width, Hstride)
    @printf("input image height %d Vstride %d\n", i_img_height, Vstride)
    @printf("output image width %d\n", o_img_width)
    @printf("output image height %d\n", o_img_height)

    # Generate random values for each image
    size_image = Int(i_img_width) * Int(i_img_height)
    h_image = Vector{DTYPE}(undef, size_image * i_img_count)
    g = CRand(2)
    for k in eachindex(h_image)
        h_image[k] = (crand(g) % 256) / DTYPE(255)
    end

    size_output = Int(o_img_width) * Int(o_img_height)
    n_out = size_output * i_img_count

    d_image = JACC.array(h_image)
    d_result = JACC.zeros(DTYPE, n_out)

    # filter size same as stride size
    pool_width = Hstride
    pool_height = Vstride

    launch() = JACC.parallel_for(range = n_out, f = maxpool3d_kernel,
                                 args = (d_image, d_result, Hstride, Vstride, pool_width, pool_height,
                                         i_img_width, i_img_height, o_img_width, o_img_height),
                                 sync = false, shmem_size = 0)
    launch()  # JIT warm-up

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

    # verification using the CPU results
    d_output = Array(d_result)
    h_output = Vector{DTYPE}(undef, n_out)
    Threads.@threads for z in 0:(i_img_count - 1)
        for y in 0:(o_img_height - 1)
            for x in 0:(o_img_width - 1)
                xidx = Hstride * x
                yidx = Vstride * y
                maxval = DTYPE(0)
                for r in 0:(pool_height - 1)
                    idxIntmp = ((z * i_img_height + yidx + r) * i_img_width) + xidx
                    for c in 0:(pool_width - 1)
                        idxIn = idxIntmp + c
                        maxval = max(maxval, h_image[idxIn + 1])
                    end
                end
                h_output[(((z * o_img_height) + y) * o_img_width) + x + 1] = maxval
            end
        end
    end

    # memcmp: bitwise equality
    status = reinterpret(UInt32, h_output) == reinterpret(UInt32, d_output) ? 0 : 1
    println(status == 0 ? "PASS" : "FAIL")
    exit(status)
end

main(ARGS)
