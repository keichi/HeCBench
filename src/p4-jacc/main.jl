# p4: PointPillars post-processing (box decoding with an atomic output counter).
# Ported from p4-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# params.h
const num_classes = 3
const min_x_range = 0.0f0
const max_x_range = 69.12f0
const min_y_range = -39.68f0
const max_y_range = 39.68f0
const pillar_x_size = 0.16f0
const pillar_y_size = 0.16f0
const dir_offset = 0.78539f0
const num_dir_bins = 2
const num_anchors = num_classes * 2
const len_per_anchor = 4
const anchors = Float32[3.9, 1.6, 1.56, 0.0,
                        3.9, 1.6, 1.56, 1.57,
                        0.8, 0.6, 1.73, 0.0,
                        0.8, 0.6, 1.73, 1.57,
                        1.76, 0.6, 1.73, 0.0,
                        1.76, 0.6, 1.73, 1.57]
const anchor_bottom_heights = Float32[-1.78, -0.6, -0.6]
const score_thresh = 0.1f0
const num_box_values = 7
const grid_x_size = unsafe_trunc(Int32, (max_x_range - min_x_range) / pillar_x_size)
const grid_y_size = unsafe_trunc(Int32, (max_y_range - min_y_range) / pillar_y_size)
const feature_x_size = grid_x_size ÷ Int32(2)
const feature_y_size = grid_y_size ÷ Int32(2)

# One anchor of one location: decodes the box in place and returns
# (keep, box[1:7] as yaw-adjusted outputs, class, score, box_offset).
# Shared by the kernel and the reference; `ex` is the exponential: the kernel
# passes the fast one (-use_fast_math: __expf), the reference exp.
@inline function decode(ex, loc_index, ith_anchor, cls_input, box_input, dir_cls_input, anchors,
                        anchor_bottom_heights, min_x_range, max_x_range, min_y_range, max_y_range,
                        feature_x_size, feature_y_size, num_anchors, num_classes, num_box_values,
                        score_thresh, dir_offset)
    col = loc_index % feature_x_size
    row = loc_index ÷ feature_x_size
    x_offset = min_x_range + Float32(col) * (max_x_range - min_x_range) / Float32(feature_x_size - 1)
    y_offset = min_y_range + Float32(row) * (max_y_range - min_y_range) / Float32(feature_y_size - 1)
    cls_offset = loc_index * num_anchors * num_classes + ith_anchor * num_classes + 1

    max_score = 1.0f0 / (1.0f0 + ex(-cls_input[cls_offset]))
    cls_id = 0
    for i in 1:(num_classes - 1)
        cls_score = 1.0f0 / (1.0f0 + ex(-cls_input[cls_offset + i]))
        if cls_score > max_score
            max_score = cls_score
            cls_id = i
        end
    end
    max_score >= score_thresh || return nothing

    box_offset = loc_index * num_anchors * num_box_values + ith_anchor * num_box_values
    dir_cls_offset = loc_index * num_anchors * 2 + ith_anchor * 2 + 1
    ap = ith_anchor * 4
    z_offset = anchors[ap + 3] / 2 + anchor_bottom_heights[ith_anchor ÷ 2 + 1]
    xa, ya, za = x_offset, y_offset, z_offset
    dxa, dya, dza, ra = anchors[ap + 1], anchors[ap + 2], anchors[ap + 3], anchors[ap + 4]
    diagonal = sqrt(dxa * dxa + dya * dya)
    b = box_offset + 1
    b0 = box_input[b] * diagonal + xa
    b1 = box_input[b + 1] * diagonal + ya
    b2 = box_input[b + 2] * dza + za
    b3 = ex(box_input[b + 3]) * dxa
    b4 = ex(box_input[b + 4]) * dya
    b5 = ex(box_input[b + 5]) * dza
    b6 = box_input[b + 6] + ra
    box_input[b] = b0; box_input[b + 1] = b1; box_input[b + 2] = b2
    box_input[b + 3] = b3; box_input[b + 4] = b4; box_input[b + 5] = b5; box_input[b + 6] = b6

    dir_label = dir_cls_input[dir_cls_offset] > dir_cls_input[dir_cls_offset + 1] ? 0 : 1
    period = Float32(pi)
    val = b6 - dir_offset
    dir_rot = val - floor(val / (period + 1.0f-8)) * period
    yaw = dir_rot + dir_offset + period * dir_label
    return (b0, b1, b2, b3, b4, b5, yaw, Float32(cls_id), Float32(box_offset)), max_score
end

# One work item per (location, anchor); the CUDA kernel runs one block of
# num_anchors threads per location, in the same order.
@inline function postprocess(t, cls_input, box_input, dir_cls_input, anchors, anchor_bottom_heights,
                             bndbox_output, score_output, object_counter,
                             min_x_range::Float32, max_x_range::Float32, min_y_range::Float32,
                             max_y_range::Float32, feature_x_size::Int32, feature_y_size::Int32,
                             num_anchors::Int32, num_classes::Int32, num_box_values::Int32,
                             score_thresh::Float32, dir_offset::Float32)
    loc_index, ith_anchor = divrem((t - 1) % Int32, num_anchors)
    r = @inbounds decode(Base.FastMath.exp_fast, loc_index, ith_anchor, cls_input, box_input, dir_cls_input, anchors,
                                   anchor_bottom_heights, min_x_range, max_x_range, min_y_range,
                                   max_y_range, feature_x_size, feature_y_size, num_anchors,
                                   num_classes, num_box_values, score_thresh, dir_offset)
    r === nothing && return nothing
    data, max_score = r
    # atomicAdd(object_counter, 1) returns the old value
    resCount = (JACC.@atomic :monotonic object_counter[1] += Int32(1)) - Int32(1)
    o = resCount * Int32(9)
    Base.Cartesian.@nexprs 9 k -> (@inbounds bndbox_output[o + k] = data[k])
    @inbounds score_output[resCount + 1] = max_score
    return nothing
end

function reference(cls_input, box_input, dir_cls_input, bndbox_output, score_output, feature_size)
    resCount = 0
    for loc_index in 0:(feature_size - 1), itanchor in 0:(num_anchors - 1)
        r = decode(exp, loc_index, itanchor, cls_input, box_input, dir_cls_input, anchors,
                   anchor_bottom_heights, min_x_range, max_x_range, min_y_range, max_y_range,
                   Int(feature_x_size), Int(feature_y_size), num_anchors, num_classes,
                   num_box_values, score_thresh, dir_offset)
        r === nothing && continue
        data, max_score = r
        bndbox_output[resCount * 9 .+ (1:9)] .= data
        score_output[resCount + 1] = max_score
        resCount += 1
    end
    return resCount
end

function verify(bndbox_num, cls_input, box_input, dir_cls_input, bndbox_output, score_output, feature_size)
    feature_anchor_size = feature_size * num_anchors
    score_output_r = zeros(Float32, feature_anchor_size)
    bndbox_output_r = zeros(Float32, feature_anchor_size * 9)
    bndbox_num_r = reference(cls_input, box_input, dir_cls_input, bndbox_output_r, score_output_r, feature_size)

    ok = true
    if bndbox_num != bndbox_num_r
        @printf("Box count mismatch: device %d reference %d\n", bndbox_num, bndbox_num_r)
        ok = false
    elseif bndbox_num > 0
        # atomicAdd stores boxes in an arbitrary order. Match on the box offset,
        # which is a unique anchor index, and compare every box.
        dev_order = sortperm(0:(bndbox_num - 1), by = a -> bndbox_output[a * 9 + 9]) .- 1
        ref_order = sortperm(0:(bndbox_num - 1), by = a -> bndbox_output_r[a * 9 + 9]) .- 1
        for n in 0:(bndbox_num - 1)
            d = dev_order[n + 1]
            r = ref_order[n + 1]
            dev_offset = bndbox_output[d * 9 + 9]
            ref_offset = bndbox_output_r[r * 9 + 9]
            if dev_offset != ref_offset
                @printf("Box offset mismatch at sorted index %d: device %f reference %f\n", n, dev_offset, ref_offset)
                ok = false
                break
            end
            if n + 1 < bndbox_num && bndbox_output[dev_order[n + 2] * 9 + 9] == dev_offset
                @printf("Duplicate box offset %f\n", dev_offset)
                ok = false
                break
            end
            for k in 0:6
                if abs(bndbox_output[d * 9 + k + 1] - bndbox_output_r[r * 9 + k + 1]) > 1.0f-3
                    @printf("Box %f component %d mismatch: %f %f\n", dev_offset, k,
                            bndbox_output[d * 9 + k + 1], bndbox_output_r[r * 9 + k + 1])
                    ok = false
                    break
                end
            end
            ok || break
            if bndbox_output[d * 9 + 8] != bndbox_output_r[r * 9 + 8]
                @printf("Box %f class mismatch: %f %f\n", dev_offset, bndbox_output[d * 9 + 8], bndbox_output_r[r * 9 + 8])
                ok = false
                break
            end
            if abs(score_output[d + 1] - score_output_r[r + 1]) > 1.0f-4
                @printf("Box %f score mismatch: %f %f\n", dev_offset, score_output[d + 1], score_output_r[r + 1])
                ok = false
                break
            end
        end
    end
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    feature_size = Int(feature_x_size) * feature_y_size
    feature_anchor_size = feature_size * num_anchors
    cls_size = feature_anchor_size * num_classes
    box_size = feature_anchor_size * num_box_values
    dir_cls_size = feature_anchor_size * num_dir_bins
    bndbox_size = feature_anchor_size * 9

    g = CRand(123)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    h_cls_input = Float32[crand(g) / rmax for _ in 1:cls_size]
    h_box_input = Float32[crand(g) / rmax for _ in 1:box_size]
    h_dir_cls_input = Float32[crand(g) / rmax for _ in 1:dir_cls_size]

    d_cls_input = JACC.array(h_cls_input)
    d_box_input = JACC.array(h_box_input)
    d_dir_cls_input = JACC.array(h_dir_cls_input)
    d_bndbox_output = JACC.zeros(Float32, bndbox_size)
    d_score_output = JACC.zeros(Float32, feature_anchor_size)
    d_anchors = JACC.array(anchors)
    d_anchor_bottom_heights = JACC.array(anchor_bottom_heights)
    d_object_counter = JACC.zeros(Int32, 1)

    args = (d_cls_input, d_box_input, d_dir_cls_input, d_anchors, d_anchor_bottom_heights,
            d_bndbox_output, d_score_output, d_object_counter,
            min_x_range, max_x_range, min_y_range, max_y_range, feature_x_size, feature_y_size,
            Int32(num_anchors), Int32(num_classes), Int32(num_box_values), score_thresh, dir_offset)
    # JIT warm-up; the loop below resets the inputs it changes
    JACC.parallel_for(range = feature_anchor_size, f = postprocess, args = args, shmem_size = 0)

    time = 0.0
    for _ in 1:repeat
        copyto!(d_box_input, h_box_input)
        fill!(d_object_counter, Int32(0))
        time += elapsed_ns() do
            JACC.parallel_for(range = feature_anchor_size, f = postprocess, args = args,
                              sync = false, threads = 256, shmem_size = 0)
        end
    end
    @printf("Average execution time of postprocess kernel: %f (us)\n", (time * 1.0f-3) / repeat)

    bndbox_num = Array(d_object_counter)[1]
    h_bndbox_output = Array(d_bndbox_output)
    h_score_output = Array(d_score_output)

    verify(bndbox_num, h_cls_input, h_box_input, h_dir_cls_input, h_bndbox_output, h_score_output, feature_size)
end

main(ARGS)
