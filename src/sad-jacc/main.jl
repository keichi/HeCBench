# sad: template matching by the sum of absolute differences (SAD) of RGB
# pixels, then the minimum SAD and the number of placements reaching it.
# Ported from sad-cuda (its reference.h check; sad-omp has no such file).
# Usage: julia --project=../jacc-common main.jl <image> <template image> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THRESHOLD = Int32(20)
const FOUND_MIN = Int32(5000)
# Elements each work item folds in registers before one atomic, replacing
# the CUDA kernels' per-block shared-memory reduction / counter.
const FOLD = Int32(32)

# bitmap_image::load_bitmap + get_pixel: 24-bit uncompressed BMP, rows stored
# bottom-up with 4-byte padding; returns RGB bytes, row-major from the top.
function load_bitmap(path)
    data = read(path)
    rd16(o) = Int(data[o + 1]) | Int(data[o + 2]) << 8
    rd32(o) = rd16(o) | rd16(o + 2) << 16
    type, off = rd16(0), 14
    bih_size, width, height, bit_count = rd32(off), rd32(off + 4), rd32(off + 8), rd16(off + 14)
    type == 19778 || error("bitmap_image - Invalid type value $type expected 19778.")
    bit_count == 24 || error("bitmap_image - Invalid bit depth $bit_count expected 24.")
    bih_size == 40 || error("bitmap_image - Invalid BIH size $bih_size expected 40")
    padding = (4 - ((3 * width) % 4)) % 4
    logical = height * width * 3 + height * padding + 40 + 14
    length(data) == logical ||
        error("bitmap_image - Mismatch between logical and physical sizes of bitmap. Logical: $logical Physical: $(length(data))")
    rgb = Vector{UInt8}(undef, 3 * width * height)
    for i in 0:(height - 1)
        row = height - i - 1  # read in inverted row order
        src = 54 + i * (3 * width + padding)
        for col in 0:(width - 1)
            p = src + 3 * col
            d = (row * width + col) * 3
            rgb[d + 1] = data[p + 3]  # red
            rgb[d + 2] = data[p + 2]  # green
            rgb[d + 3] = data[p + 1]  # blue
        end
    end
    return rgb, width, height
end

@inline function compute_sad_array(i, sad_array, image, kernel, out_width::Int32,
                                   image_width::Int32, kernel_width::Int32,
                                   kernel_height::Int32, kernel_size::Int32)
    idx = (i - 1) % Int32
    row, col = divrem(idx, out_width)
    sad_result = Int32(0)
    @inbounds for kr in Int32(0):(kernel_height - Int32(1))
        rowi = ((row + kr) * image_width + col) * Int32(3)
        rowk = kr * kernel_width * Int32(3)
        kc = Int32(0)
        while kc + Int32(4) <= kernel_width
            Base.Cartesian.@nexprs 4 u -> begin
                ia_u = rowi + (kc + Int32(u - 1)) * Int32(3)
                ka_u = rowk + (kc + Int32(u - 1)) * Int32(3)
                mr_u = Int32(image[ia_u + Int32(1)]); mg_u = Int32(image[ia_u + Int32(2)]); mb_u = Int32(image[ia_u + Int32(3)])
                tr_u = Int32(kernel[ka_u + Int32(1)]); tg_u = Int32(kernel[ka_u + Int32(2)]); tb_u = Int32(kernel[ka_u + Int32(3)])
            end
            Base.Cartesian.@nexprs 4 u -> (sad_result += abs(mr_u - tr_u) + abs(mg_u - tg_u) + abs(mb_u - tb_u))
            kc += Int32(4)
        end
        while kc < kernel_width
            ia = rowi + kc * Int32(3); ka = rowk + kc * Int32(3)
            sad_result += abs(Int32(image[ia + Int32(1)]) - Int32(kernel[ka + Int32(1)])) +
                          abs(Int32(image[ia + Int32(2)]) - Int32(kernel[ka + Int32(2)])) +
                          abs(Int32(image[ia + Int32(3)]) - Int32(kernel[ka + Int32(3)]))
            kc += Int32(1)
        end
    end
    @inbounds sad_array[idx + Int32(1)] = unsafe_trunc(Int32, Float32(sad_result) / Float32(kernel_size))
    return nothing
end

@inline function find_min_in_sad_array(i, size::Int32, nitems::Int32, sad_array, min_sad)
    temp = FOUND_MIN
    k = (i - 1) % Int32
    @inbounds while k < size
        temp = min(temp, sad_array[k + Int32(1)])
        k += nitems
    end
    if temp < (JACC.@atomic :monotonic min_sad[1])
        @inbounds JACC.@atomic :monotonic min_sad[1] min temp
    end
    return nothing
end

@inline function get_num_of_occurrences(i, size::Int32, nitems::Int32, sad_array, min_sad, num_occurrences)
    m = @inbounds min_sad[1]
    s = Int32(0)
    k = (i - 1) % Int32
    @inbounds while k < size
        s += sad_array[k + Int32(1)] == m ? Int32(1) : Int32(0)
        k += nitems
    end
    if s > Int32(0)
        @inbounds JACC.@atomic :monotonic num_occurrences[1] += s
    end
    return nothing
end

function run_kernels(d_sad, d_main, d_tmpl, d_min, d_num, sad_size, out_width, main_width, tw, th, tsize)
    JACC.parallel_for(range = Int(sad_size), f = compute_sad_array,
                      args = (d_sad, d_main, d_tmpl, out_width, main_width, tw, th, tsize),
                      sync = false, shmem_size = 0)
    nitems = cld(sad_size, FOLD)
    JACC.parallel_for(range = Int(nitems), f = find_min_in_sad_array, args = (sad_size, nitems, d_sad, d_min),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = Int(nitems), f = get_num_of_occurrences,
                      args = (sad_size, nitems, d_sad, d_min, d_num), sync = false, shmem_size = 0)
end

function reference(sad_array, image, kernel, sad_array_size, image_width, image_height,
                   kernel_width, kernel_height, threshold, min_mse, num_occurrences)
    out_width = image_width - kernel_width + 1
    out_height = image_height - kernel_height + 1
    kernel_size = kernel_width * kernel_height
    if out_width * out_height != sad_array_size
        @printf("SAD array size %d does not match %d x %d placements\n", sad_array_size, out_width, out_height)
        return false
    end
    ref = Vector{Int32}(undef, sad_array_size)
    Threads.@threads for row in 0:(out_height - 1)  # independent rows
        for col in 0:(out_width - 1)
            sad_result = Int32(0)
            for kr in 0:(kernel_height - 1), kc in 0:(kernel_width - 1)
                image_addr = ((row + kr) * image_width + (col + kc)) * 3
                kernel_addr = (kr * kernel_width + kc) * 3
                sad_result += abs(Int32(image[image_addr + 1]) - Int32(kernel[kernel_addr + 1])) +
                              abs(Int32(image[image_addr + 2]) - Int32(kernel[kernel_addr + 2])) +
                              abs(Int32(image[image_addr + 3]) - Int32(kernel[kernel_addr + 3]))
            end
            ref[row * out_width + col + 1] = unsafe_trunc(Int32, Float32(sad_result) / Float32(kernel_size))
        end
    end
    ref_min = Int32(threshold)
    for v in ref  # same row-major order as the original
        v < ref_min && (ref_min = v)
    end
    ref_occurrences = count(==(ref_min), ref)

    ok = true
    mismatches = 0
    for i in 0:(sad_array_size - 1)
        if sad_array[i + 1] != ref[i + 1]
            mismatches < 10 && @printf("SAD mismatch at placement (row %d, col %d): %d != %d (expected)\n",
                                       i ÷ out_width, i % out_width, sad_array[i + 1], ref[i + 1])
            mismatches += 1
        end
    end
    if mismatches > 0
        @printf("%d of %d SAD entries differ from the reference\n", mismatches, sad_array_size)
        ok = false
    end
    if min_mse != ref_min
        @printf("Minimum mismatch: %d != %d (expected)\n", min_mse, ref_min)
        ok = false
    end
    if num_occurrences != ref_occurrences
        @printf("Occurrence mismatch: %d != %d (expected)\n", num_occurrences, ref_occurrences)
        ok = false
    end
    return ok
end

function main(args)
    if length(args) != 3
        println(stderr, "Usage: ./main <image> <template image> <repeat>")
        exit(1)
    end
    h_main_image, main_width, main_height = load_bitmap(args[1])
    h_template_image, template_width, template_height = load_bitmap(args[2])
    repeat = parse(Int, args[3])

    template_size = template_width * template_height
    height_difference = main_height - template_height
    width_difference = main_width - template_width
    sad_array_size = (height_difference + 1) * (width_difference + 1)
    out_width = width_difference + 1

    h_sad_array = Vector{Int32}(undef, sad_array_size)
    d_main_image = JACC.array(h_main_image)
    d_template_image = JACC.array(h_template_image)
    d_sad_array = JACC.array(fill(Int32(-1), sad_array_size))  # cudaMemset 0xFF
    d_min_mse = JACC.array(Int32, 1)
    d_num_occurances = JACC.array(Int32, 1)
    h_min = Int32[THRESHOLD]
    h_num = Int32[0]
    zero1 = Int32[0]

    kargs = (d_sad_array, d_main_image, d_template_image, d_min_mse, d_num_occurances, Int32(sad_array_size),
             Int32(out_width), Int32(main_width), Int32(template_width), Int32(template_height), Int32(template_size))
    work = () -> run_kernels(kargs...)

    # untimed warm-up iteration (JIT); every iteration resets min and count
    copyto!(d_num_occurances, zero1)
    copyto!(d_min_mse, h_min)
    elapsed_ns(work)

    kernel_time = 0.0
    begin_t = time_ns()
    for _ in 1:repeat
        h_min[1] = THRESHOLD
        copyto!(d_num_occurances, zero1)
        copyto!(d_min_mse, h_min)
        kernel_time += Int(elapsed_ns(work)) ÷ 1_000_000  # duration_cast<milliseconds> truncates
        copyto!(h_min, d_min_mse)
        copyto!(h_num, d_num_occurances)
    end
    elapsed_time = Float32((time_ns() - begin_t) ÷ 1_000_000)

    copyto!(h_sad_array, d_sad_array)

    println("Parallel Computation Results: ")
    @printf("Kernel time in msec: %g\n", kernel_time)
    @printf("Elapsed time in msec: %g\n", elapsed_time)
    println("Main Image Dimensions: ", main_width, "*", main_height)
    println("Template Image Dimensions: ", template_width, "*", template_height)
    println("Found Minimum: ", h_min[1])
    println("Number of Occurances: ", h_num[1])

    ok = reference(h_sad_array, h_main_image, h_template_image, sad_array_size, main_width, main_height,
                   template_width, template_height, THRESHOLD, h_min[1], h_num[1])
    println(ok ? "PASS" : "FAIL")
    exit(ok ? 0 : 1)
end

main(ARGS)
