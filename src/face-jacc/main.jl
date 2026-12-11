# face: Viola-Jones face detection (haar cascade) over an image pyramid.
# Ported from face-cuda (GPU build, -DGPU): the device computes the
# rectangle corner offsets of every filter per scale (filter_kernel), the
# cascade itself runs on the host as in the original.
# Usage: julia --project=../jacc-common main.jl IMAGE.pgm INFO.txt CLASS.txt OUTPUT.pgm
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The original stores pointers into the integral image; the port stores
# offsets from its start, with NONE for NULL.
const NONE = typemin(Int32)

mutable struct MyImage
    width::Int32
    height::Int32
    maxgrey::Int32
    data::Vector{UInt8}
end

mutable struct MyIntImage
    width::Int32
    height::Int32
    data::Vector{Int32}
end

struct MyRect
    x::Int32
    y::Int32
    width::Int32
    height::Int32
end

struct Classifier
    stages_array::Vector{Int32}
    rectangles_array::Vector{Int32}
    weights_array::Vector{Int32}
    alpha1_array::Vector{Int32}
    alpha2_array::Vector{Int32}
    tree_thresh_array::Vector{Int32}
    stages_thresh_array::Vector{Int32}
    scaled_rectangles_array::Vector{Int32}
end

myRound(value::Float32) = unsafe_trunc(Int32, value + (value >= 0 ? 0.5 : -0.5))

# C atoi: leading whitespace, optional sign, digits
function c_atoi(s::AbstractVector{UInt8})
    i = 1
    while i <= length(s) && s[i] in (UInt8(' '), UInt8('\t'), UInt8('\n'), UInt8('\r'), UInt8('\v'), UInt8('\f'))
        i += 1
    end
    sign = Int32(1)
    if i <= length(s) && (s[i] == UInt8('-') || s[i] == UInt8('+'))
        s[i] == UInt8('-') && (sign = Int32(-1))
        i += 1
    end
    n = Int32(0)
    while i <= length(s) && UInt8('0') <= s[i] <= UInt8('9')
        n = n * Int32(10) + Int32(s[i] - UInt8('0'))
        i += 1
    end
    return sign * n
end

# C fgets on a byte buffer: up to n-1 bytes, stops after '\n'
mutable struct CFile
    buf::Vector{UInt8}
    pos::Int  # 0-based
end
CFile(path::AbstractString) = CFile(read(path), 0)
function fgets(f::CFile, n)
    f.pos >= length(f.buf) && return nothing
    start = f.pos
    while f.pos - start < n - 1 && f.pos < length(f.buf)
        c = f.buf[f.pos + 1]
        f.pos += 1
        c == UInt8('\n') && break
    end
    return view(f.buf, (start + 1):f.pos)
end
fgetc(f::CFile) = f.pos < length(f.buf) ? (f.pos += 1; Int(f.buf[f.pos])) : -1
isspace_c(c) = c in (32, 9, 10, 11, 12, 13)

function readPgm(fileName, image)
    if !isfile(fileName)
        @printf("ERROR: Unable to open file %s\n\n", fileName)
        return -1
    end
    f = CFile(fileName)
    @printf("\nReading image file: %s\n", fileName)
    ch = fgetc(f)
    if ch != Int('P')
        @printf("ERROR: Not valid pgm file type\n")
        return -1
    end
    ch = fgetc(f)
    if ch - 48 != 5
        @printf("ERROR: only pgm raw format is allowed\n")
        return -1
    end
    while (ch = fgetc(f)) != -1 && isspace_c(ch); end
    position = f.pos
    if ch == Int('#')
        fgets(f, 100)
        while (ch = fgetc(f)) != -1 && isspace_c(ch); end
        position = f.pos
    end
    f.pos = position - 1
    mystring = collect(fgets(f, 20))
    toks = split(String(copy(mystring)), ' ')
    image.width = c_atoi(codeunits(toks[1]))
    image.height = c_atoi(codeunits(toks[2]))
    image.maxgrey = c_atoi(fgets(f, 5))
    n = Int(image.height) * Int(image.width)
    image.data = Vector{UInt8}(undef, n)
    for i in 1:n
        c = fgetc(f)
        image.data[i] = c % UInt8  # (unsigned char)EOF = 255
    end
    return 0
end

function itochar(x)
    s = UInt8[]
    n = x
    while n > 0
        push!(s, UInt8('0') + UInt8(n % 10))
        n = n ÷ 10
    end
    return String(reverse(s))
end

function writePgm(fileName, image)
    open(fileName, "w") do fp
        write(fp, "P5", '\n', itochar(image.width), ' ', itochar(image.height), '\n', itochar(image.maxgrey), '\n')
        write(fp, view(image.data, 1:(Int(image.width) * Int(image.height))))
    end
    return 0
end

function readTextClassifier(info_file, class_file)
    if !isfile(info_file)
        @printf(stderr, "Failed to open file %s. Exit\n", info_file)
        return nothing
    end
    if !isfile(class_file)
        @printf(stderr, "Failed to open file %s. Exit\n", class_file)
        return nothing
    end
    finfo = CFile(info_file)
    fp = CFile(class_file)
    stages = Int32(0)
    total_nodes = Int32(0)
    (s = fgets(finfo, 12)) !== nothing && (stages = c_atoi(s))
    if stages == 0
        @printf("The number of stages in the cascaded filter must be postive\n")
        return nothing
    end
    stages_array = Vector{Int32}(undef, stages)
    i = 1
    while (s = fgets(finfo, 12)) !== nothing
        stages_array[i] = c_atoi(s)
        total_nodes += stages_array[i]
        i += 1
    end

    tn = Int(total_nodes)
    rectangles_array = Vector{Int32}(undef, tn * 12)
    weights_array = Vector{Int32}(undef, tn * 3)
    alpha1_array = Vector{Int32}(undef, tn)
    alpha2_array = Vector{Int32}(undef, tn)
    tree_thresh_array = Vector{Int32}(undef, tn)
    stages_thresh_array = Vector{Int32}(undef, stages)

    r_index = w_index = tree_index = 1
    # the C loops `break` out of the innermost loop on EOF; the file is complete
    for i in 1:stages
        for j in 1:stages_array[i]
            for k in 1:3
                for l in 1:4
                    rectangles_array[r_index] = c_atoi(fgets(fp, 12))
                    r_index += 1
                end
                weights_array[w_index] = c_atoi(fgets(fp, 12))
                w_index += 1
            end
            tree_thresh_array[tree_index] = c_atoi(fgets(fp, 12))
            alpha1_array[tree_index] = c_atoi(fgets(fp, 12))
            alpha2_array[tree_index] = c_atoi(fgets(fp, 12))
            tree_index += 1
            if j == stages_array[i]
                stages_thresh_array[i] = c_atoi(fgets(fp, 12))
            end
        end
    end
    return Classifier(stages_array, rectangles_array, weights_array, alpha1_array, alpha2_array,
                      tree_thresh_array, stages_thresh_array, Vector{Int32}(undef, tn * 12))
end

mutable struct Cascade
    n_stages::Int32
    total_nodes::Int32
    orig_window_size::Tuple{Int32, Int32}  # (width, height)
    inv_window_area::Int32
    sum::MyIntImage
    sqsum::MyIntImage
    p0::Int32; p1::Int32; p2::Int32; p3::Int32
    pq0::Int32; pq1::Int32; pq2::Int32; pq3::Int32
end

@inline function filter_kernel(gid, d_rectangles_array, d_scaled_rectangles_array, width::Int32)
    idx = (gid - 1) % Int32 * Int32(12)
    @inbounds for k in Int32(0):Int32(2)
        tr_x = d_rectangles_array[idx + k * Int32(4) + 1]
        tr_y = d_rectangles_array[idx + Int32(1) + k * Int32(4) + 1]
        tr_width = d_rectangles_array[idx + Int32(2) + k * Int32(4) + 1]
        tr_height = d_rectangles_array[idx + Int32(3) + k * Int32(4) + 1]
        p0 = width * tr_y + tr_x
        p1 = width * tr_y + (tr_x + tr_width)
        p2 = width * (tr_y + tr_height) + tr_x
        p3 = width * (tr_y + tr_height) + (tr_x + tr_width)
        z = k == Int32(2) && tr_x == 0 && tr_y == 0 && tr_width == 0 && tr_height == 0
        d_scaled_rectangles_array[idx + k * Int32(4) + 1] = z ? NONE : p0
        d_scaled_rectangles_array[idx + k * Int32(4) + 2] = z ? NONE : p1
        d_scaled_rectangles_array[idx + k * Int32(4) + 3] = z ? NONE : p2
        d_scaled_rectangles_array[idx + k * Int32(4) + 4] = z ? NONE : p3
    end
    return nothing
end

function setImageForCascadeClassifier(cascade, sum, sqsum, d_rectangles_array, total_nodes, cl)
    cascade.sum = sum
    cascade.sqsum = sqsum
    w, h = cascade.orig_window_size
    cascade.inv_window_area = w * h
    cascade.p0 = 0
    cascade.p1 = w - 1
    cascade.p2 = sum.width * (h - 1)
    cascade.p3 = sum.width * (h - 1) + w - 1
    cascade.pq0 = 0
    cascade.pq1 = w - 1
    cascade.pq2 = sqsum.width * (h - 1)
    cascade.pq3 = sqsum.width * (h - 1) + w - 1

    d_scaled_rectangles_array = JACC.array(Int32, Int(total_nodes) * 12)
    JACC.parallel_for(range = Int(total_nodes), f = filter_kernel,
                      args = (d_rectangles_array, d_scaled_rectangles_array, sum.width),
                      sync = false, threads = 256, shmem_size = 0)
    copyto!(cl.scaled_rectangles_array, d_scaled_rectangles_array)
    finalize(d_scaled_rectangles_array)
end

function int_sqrt(value::UInt32)
    a = b = c = UInt32(0)
    for i in 0:15
        c <<= 2
        c += value >> 30
        value <<= 2
        a <<= 1
        b = (a << 1) | UInt32(1)
        if c >= b
            c -= b
            a += UInt32(1)
        end
    end
    return a
end

@inline function evalWeakClassifier(cl, data, variance_norm_factor::Int32, p_offset::Int32, tree_index, w_index, r_index)
    @inbounds begin
        sra = cl.scaled_rectangles_array
        t = cl.tree_thresh_array[tree_index] * variance_norm_factor
        s = (data[sra[r_index] + p_offset + 1] - data[sra[r_index + 1] + p_offset + 1] -
             data[sra[r_index + 2] + p_offset + 1] + data[sra[r_index + 3] + p_offset + 1]) * cl.weights_array[w_index]
        s += (data[sra[r_index + 4] + p_offset + 1] - data[sra[r_index + 5] + p_offset + 1] -
              data[sra[r_index + 6] + p_offset + 1] + data[sra[r_index + 7] + p_offset + 1]) * cl.weights_array[w_index + 1]
        if sra[r_index + 8] != NONE
            s += (data[sra[r_index + 8] + p_offset + 1] - data[sra[r_index + 9] + p_offset + 1] -
                  data[sra[r_index + 10] + p_offset + 1] + data[sra[r_index + 11] + p_offset + 1]) * cl.weights_array[w_index + 2]
        end
        return s >= t ? cl.alpha2_array[tree_index] : cl.alpha1_array[tree_index]
    end
end

function runCascadeClassifier(cascade, cl, x::Int32, y::Int32, start_stage)
    p_offset = y * cascade.sum.width + x
    pq_offset = y * cascade.sqsum.width + x
    sd = cascade.sum.data
    qd = cascade.sqsum.data
    @inbounds begin
        variance_norm_factor = (qd[cascade.pq0 + pq_offset + 1] - qd[cascade.pq1 + pq_offset + 1] -
                                qd[cascade.pq2 + pq_offset + 1] + qd[cascade.pq3 + pq_offset + 1]) % UInt32
        mean = (sd[cascade.p0 + p_offset + 1] - sd[cascade.p1 + p_offset + 1] -
                sd[cascade.p2 + p_offset + 1] + sd[cascade.p3 + p_offset + 1]) % UInt32
    end
    variance_norm_factor = variance_norm_factor * (cascade.inv_window_area % UInt32)
    variance_norm_factor = variance_norm_factor - mean * mean
    variance_norm_factor = variance_norm_factor > 0 ? int_sqrt(variance_norm_factor) : UInt32(1)
    vnf = variance_norm_factor % Int32

    haar_counter = 1
    w_index = 1
    r_index = 1
    for i in start_stage:(cascade.n_stages - 1)
        stage_sum = Int32(0)
        for j in 1:cl.stages_array[i + 1]
            stage_sum += evalWeakClassifier(cl, sd, vnf, p_offset, haar_counter, w_index, r_index)
            haar_counter += 1
            w_index += 3
            r_index += 12
        end
        if stage_sum < 0.4 * cl.stages_thresh_array[i + 1]
            return -Int32(i)
        end
    end
    return Int32(1)
end

function ScaleImage_Invoker(cascade, cl, factor::Float32, sum_row, sum_col, vec)
    w0, h0 = cascade.orig_window_size
    winw = myRound(w0 * factor)
    winh = myRound(h0 * factor)
    y2 = sum_row - h0
    x2 = sum_col - w0
    for x in Int32(0):x2
        for y in Int32(0):y2
            result = runCascadeClassifier(cascade, cl, x, y, 0)
            if result > 0
                push!(vec, MyRect(myRound(x * factor), myRound(y * factor), winw, winh))
            end
        end
    end
end

function integralImages(src, sum, sqsum)
    height, width = src.height, src.width
    data, sumData, sqsumData = src.data, sum.data, sqsum.data
    @inbounds for y in Int32(0):(height - Int32(1))
        s = Int32(0)
        sq = Int32(0)
        for x in Int32(0):(width - Int32(1))
            it = Int32(data[y * width + x + 1])
            s += it
            sq += it * it
            t = s
            tq = sq
            if y != 0
                t += sumData[(y - 1) * width + x + 1]
                tq += sqsumData[(y - 1) * width + x + 1]
            end
            sumData[y * width + x + 1] = t
            sqsumData[y * width + x + 1] = tq
        end
    end
end

function nearestNeighbor(src, dst)
    w1, h1, w2, h2 = src.width, src.height, dst.width, dst.height
    x_ratio = ((w1 << 16) ÷ w2) + Int32(1)
    y_ratio = ((h1 << 16) ÷ h2) + Int32(1)
    @inbounds for i in Int32(0):(h2 - Int32(1))
        y = (i * y_ratio) >> 16
        rat = Int32(0)
        for j in Int32(0):(w2 - Int32(1))
            x = rat >> 16
            dst.data[i * w2 + j + 1] = src.data[y * w1 + x + 1]
            rat += x_ratio
        end
    end
end

# rectangles.cu
predicate(eps::Float32, r1, r2) = begin
    delta = Float32(eps * (min(r1.width, r2.width) + min(r1.height, r2.height)) * 0.5)
    abs(r1.x - r2.x) <= delta && abs(r1.y - r2.y) <= delta &&
        abs(r1.x + r1.width - r2.x - r2.width) <= delta &&
        abs(r1.y + r1.height - r2.y - r2.height) <= delta
end

function partition(vec, eps)
    N = length(vec)
    parent = fill(-1, N)  # 0-based node indices
    rank = zeros(Int, N)
    for i in 0:(N - 1)
        root = i
        while parent[root + 1] >= 0
            root = parent[root + 1]
        end
        for j in 0:(N - 1)
            (i == j || !predicate(eps, vec[i + 1], vec[j + 1])) && continue
            root2 = j
            while parent[root2 + 1] >= 0
                root2 = parent[root2 + 1]
            end
            if root2 != root
                r, r2 = rank[root + 1], rank[root2 + 1]
                if r > r2
                    parent[root2 + 1] = root
                else
                    parent[root + 1] = root2
                    rank[root2 + 1] += r == r2
                    root = root2
                end
                k = j
                while (p = parent[k + 1]) >= 0
                    parent[k + 1] = root
                    k = p
                end
                k = i
                while (p = parent[k + 1]) >= 0
                    parent[k + 1] = root
                    k = p
                end
            end
        end
    end
    labels = Vector{Int}(undef, N)
    nclasses = 0
    for i in 0:(N - 1)
        root = i
        while parent[root + 1] >= 0
            root = parent[root + 1]
        end
        if rank[root + 1] >= 0
            rank[root + 1] = ~nclasses
            nclasses += 1
        end
        labels[i + 1] = ~rank[root + 1]
    end
    return nclasses, labels
end

function groupRectangles(rectList, groupThreshold, eps::Float32)
    (groupThreshold <= 0 || isempty(rectList)) && return rectList
    nclasses, labels = partition(rectList, eps)
    sx = zeros(Int32, nclasses); sy = zeros(Int32, nclasses)
    sw = zeros(Int32, nclasses); sh = zeros(Int32, nclasses)
    rweights = zeros(Int32, nclasses)
    for i in eachindex(labels)
        cls = labels[i] + 1
        sx[cls] += rectList[i].x; sy[cls] += rectList[i].y
        sw[cls] += rectList[i].width; sh[cls] += rectList[i].height
        rweights[cls] += 1
    end
    rrects = [begin
                  s = 1.0f0 / rweights[i]
                  MyRect(myRound(sx[i] * s), myRound(sy[i] * s), myRound(sw[i] * s), myRound(sh[i] * s))
              end for i in 1:nclasses]
    out = MyRect[]
    for i in 1:nclasses
        r1 = rrects[i]
        n1 = rweights[i]
        n1 <= groupThreshold && continue
        j = 1
        while j <= nclasses
            n2 = rweights[j]
            if !(j == i || n2 <= groupThreshold)
                r2 = rrects[j]
                dx = myRound(r2.width * eps)
                dy = myRound(r2.height * eps)
                if i != j && r1.x >= r2.x - dx && r1.y >= r2.y - dy &&
                   r1.x + r1.width <= r2.x + r2.width + dx &&
                   r1.y + r1.height <= r2.y + r2.height + dy &&
                   (n2 > max(3, n1) || n1 < 3)
                    break
                end
            end
            j += 1
        end
        j == nclasses + 1 && push!(out, r1)
    end
    return out
end

function drawRectangle(image, r)
    col = image.width
    d = image.data
    for i in 0:(r.width - 1); d[col * r.y + r.x + i + 1] = 255; end
    for i in 0:(r.height - 1); d[col * (r.y + i) + r.x + r.width + 1] = 255; end
    for i in 0:(r.width - 1); d[col * (r.y + r.height) + r.x + r.width - i + 1] = 255; end
    for i in 0:(r.height - 1); d[col * (r.y + r.height - i) + r.x + 1] = 255; end
end

function detectObjects(img, minSize, maxSize, cascade, cl, scaleFactor::Float32, minNeighbors, total_nodes)
    GROUP_EPS = 0.4f0
    allCandidates = MyRect[]
    if maxSize[2] == 0 || maxSize[1] == 0
        maxSize = (img.width, img.height)
    end
    w0, h0 = cascade.orig_window_size
    npix = (Int(img.height) + 1) * (Int(img.width) + 1)
    img1 = MyImage(img.width, img.height, 0, Vector{UInt8}(undef, Int(img.height) * Int(img.width)))
    sum1 = MyIntImage(img.width, img.height, zeros(Int32, npix))
    sqsum1 = MyIntImage(img.width, img.height, zeros(Int32, npix))

    d_rectangles_array = JACC.array(cl.rectangles_array)

    iter_counter = 0
    factor = 1.0f0
    while true
        iter_counter += 1
        winSize = (myRound(w0 * factor), myRound(h0 * factor))
        sz = (unsafe_trunc(Int32, img.width / factor), unsafe_trunc(Int32, img.height / factor))
        sz1 = (sz[1] - w0, sz[2] - h0)
        (sz1[1] < 0 || sz1[2] < 0) && break
        if winSize[1] < minSize[1] || winSize[2] < minSize[2]
            factor *= scaleFactor
            continue
        end
        img1.width, img1.height = sz
        sum1.width, sum1.height = sz
        sqsum1.width, sqsum1.height = sz
        nearestNeighbor(img, img1)
        integralImages(img1, sum1, sqsum1)
        setImageForCascadeClassifier(cascade, sum1, sqsum1, d_rectangles_array, total_nodes, cl)
        @printf("detecting faces, iter := %d\n", iter_counter)
        ScaleImage_Invoker(cascade, cl, factor, sum1.height, sum1.width, allCandidates)
        factor *= scaleFactor
    end
    if minNeighbors != 0
        allCandidates = groupRectangles(allCandidates, minNeighbors, GROUP_EPS)
    end
    finalize(d_rectangles_array)
    return allCandidates
end

function main(args)
    if length(args) != 4
        @printf("Usage: %s <input image file> <classifier information> ", PROGRAM_FILE)
        @printf("<class information> <output image file>\n")
        exit(255)
    end
    scaleFactor = Float32(1.2)
    minNeighbours = 1

    print("-- entering main function --\r\n")
    print("-- loading image --\r\n")
    image = MyImage(0, 0, 0, UInt8[])
    if readPgm(args[1], image) == -1
        @printf("Unable to open input image\n")
        exit(1)
    end
    cl = readTextClassifier(args[2], args[3])
    cl === nothing && exit(1)
    total_nodes = Int32(sum(cl.stages_array))

    print("-- loading cascade classifier --\r\n")
    cascade = Cascade(25, 2913, (24, 24), 0, MyIntImage(0, 0, Int32[]), MyIntImage(0, 0, Int32[]), 0, 0, 0, 0, 0, 0, 0, 0)
    minSize = (Int32(20), Int32(20))
    maxSize = (Int32(0), Int32(0))

    # JIT warm-up on a copy of the image (not in the original), output discarded
    redirect_stdout(devnull) do
        detectObjects(MyImage(image.width, image.height, image.maxgrey, copy(image.data)),
                      minSize, maxSize, cascade, cl, scaleFactor, minNeighbours, total_nodes)
    end

    print("-- detecting faces --\r\n")
    start = time_ns()
    result = detectObjects(image, minSize, maxSize, cascade, cl, scaleFactor, minNeighbours, total_nodes)
    t = time_ns() - start
    @printf("Object detection time %f (s)\n", Float32(t) * 1.0f-9)

    for r in result
        drawRectangle(image, r)
    end
    print("-- saving output --\r\n")
    writePgm(args[4], image)
    print("-- image saved --\r\n")
end

main(ARGS)
