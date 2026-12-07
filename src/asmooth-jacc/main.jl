# asmooth: adaptive smoothing of an image (box size grown until a threshold).
# Ported from asmooth-cuda. Usage: julia --project=../jacc-common main.jl <image dimension> <threshold> <max box size> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels stage each 16x16 block's pixels in shared memory and read
# box elements from it when the whole box lies inside the block (global
# memory otherwise); the values are the same. JACC has no block-shared
# memory, so the port reads Img from global memory (cache) throughout. Work
# items are numbered so that each run of 256 covers one 16x16 block, like the
# CUDA 2D grid.
@inline function tile_ij(q, Lx)
    ntx = (Lx + Int32(15)) >> 4
    t, r = q >> 8, q & Int32(255)
    ty, tx = divrem(t, ntx)
    return (tx << 4) + (r & Int32(15)), (ty << 4) + (r >> 4)  # (i, j)
end

@inline function smoothingFilter(n, Lx::Int32, Ly::Int32, Threshold::Int32, MaxRad::Int32, Img, Box, Norm)
    i, j = tile_ij((n - 1) % Int32, Lx)
    if i < Lx && j < Ly
        gtid = j * Lx + i
        sum = 0.0f0
        q = Int32(1)
        s = q
        ksum = Int32(0)
        while sum < Threshold && q < MaxRad
            s = q
            sum = 0.0f0
            ksum = Int32(0)
            for ii in -s:s, jj in -s:s
                if (i - s >= 0) && (i + s < Ly) && (j - s >= 0) && (j + s < Lx)
                    ksum += Int32(1)
                    @inbounds sum += Img[gtid + ii * Lx + jj + 1]
                end
            end
            q += Int32(1)
        end
        @inbounds Box[gtid + 1] = s
        for ii in -s:s, jj in -s:s
            if ksum != 0
                JACC.@atomic :monotonic Norm[gtid + ii * Lx + jj + 1] += @fastmath 1.0f0 / Float32(ksum)
            end
        end
    end
    return nothing
end

@inline function normalizeFilter(n, Lx::Int32, Ly::Int32, Img, Norm)
    i, j = tile_ij((n - 1) % Int32, Lx)
    if i < Lx && j < Ly
        gtid = j * Lx + i
        @inbounds norm = Norm[gtid + 1]
        if norm != 0
            @inbounds Img[gtid + 1] = @fastmath Img[gtid + 1] / norm
        end
    end
    return nothing
end

@inline function outFilter(n, Lx::Int32, Ly::Int32, Img, Box, Out)
    i, j = tile_ij((n - 1) % Int32, Lx)
    if i < Lx && j < Ly
        gtid = j * Lx + i
        @inbounds s = Box[gtid + 1]
        sum = 0.0f0
        ksum = Int32(0)
        for ii in -s:s, jj in -s:s
            if (i - s >= 0) && (i + s < Lx) && (j - s >= 0) && (j + s < Ly)
                ksum += Int32(1)
                @inbounds sum += Img[gtid + ii * Ly + jj + 1]
            end
        end
        if ksum != 0
            @inbounds Out[gtid + 1] = @fastmath sum / Float32(ksum)
        end
    end
    return nothing
end

function reference(Lx, Ly, threshold, maxRad, img, box, norm, out)
    for x in 0:(Lx - 1), y in 0:(Ly - 1)
        sum = 0.0f0
        s = q = 1.0f0
        ksum = 0
        while sum < threshold && q < maxRad
            s = q
            sum = 0.0f0
            ksum = 0
            si = Int(s)
            for i in -si:si, j in -si:si
                if x - s >= 0 && x + s < Lx && y - s >= 0 && y + s < Ly
                    sum += img[(x + i) * Ly + y + j + 1]
                    ksum += 1
                end
            end
            q += 1
        end
        box[x * Ly + y + 1] = Int32(s)
        si = Int(s)
        for i in -si:si, j in -si:si
            if x - s >= 0 && x + s < Lx && y - s >= 0 && y + s < Ly
                ksum != 0 && (norm[(x + i) * Ly + y + j + 1] += 1.0f0 / Float32(ksum))
            end
        end
    end
    for x in 0:(Lx - 1), y in 0:(Ly - 1)
        norm[x * Ly + y + 1] != 0 && (img[x * Ly + y + 1] /= norm[x * Ly + y + 1])
    end
    for x in 0:(Lx - 1), y in 0:(Ly - 1)
        s = box[x * Ly + y + 1]
        sum = 0.0f0
        ksum = 0
        for i in -s:s, j in -s:s
            if x - s >= 0 && x + s < Lx && y - s >= 0 && y + s < Ly
                sum += img[(x + i) * Ly + y + j + 1]
                ksum += 1
            end
        end
        ksum != 0 && (out[x * Ly + y + 1] = sum / Float32(ksum))
    end
end

function verify(size, MaxRad, norm, h_norm, out, h_out, box, h_box)
    ok = true
    cnt = zeros(Int, 10)
    for i in 1:size
        if abs(norm[i] - h_norm[i]) > 1.0f-3
            @printf("norm: %d %f %f\n", i - 1, norm[i], h_norm[i]); ok = false; break
        end
        if abs(out[i] - h_out[i]) > 1.0f-3
            @printf("out: %d %f %f\n", i - 1, out[i], h_out[i]); ok = false; break
        end
        if box[i] != h_box[i]
            @printf("box: %d %d %d\n", i - 1, box[i], h_box[i]); ok = false; break
        else
            for j in 0:(MaxRad - 1)
                if box[i] == j
                    cnt[j + 1] += 1
                    break
                end
            end
        end
    end
    println(ok ? "PASS" : "FAIL")
    if ok
        print("Distribution of box sizes:\n")
        for j in 1:(MaxRad - 1)
            @printf("size=%d: %f\n", j, Float32(cnt[j + 1]) / size)
        end
    end
end

function main(args)
    if length(args) != 4
        @printf("./%s <image dimension> <threshold> <max box size> <iterations>\n", PROGRAM_FILE)
        exit(1)
    end
    Lx = parse(Int32, args[1])
    Ly = Lx
    size = Int(Lx) * Int(Ly)
    Threshold = parse(Int32, args[2])
    MaxRad = parse(Int32, args[3])
    repeat = parse(Int, args[4])

    g = CRand(123)
    img = Vector{Float32}(undef, size)
    for i in 1:size
        img[i] = Float32(crand(g) % 256)
    end
    norm = zeros(Float32, size)
    h_norm = zeros(Float32, size)
    h_box = zeros(Int32, size)
    h_out = zeros(Float32, size)

    d_img = JACC.zeros(Float32, size)
    d_norm = JACC.zeros(Float32, size)
    d_box = JACC.zeros(Int32, size)
    d_out = JACC.zeros(Float32, size)
    nitems = Int(cld(Lx, 16) * cld(Ly, 16) * 256)

    function filters()
        JACC.parallel_for(range = nitems, f = smoothingFilter,
                          args = (Lx, Ly, Threshold, MaxRad, d_img, d_box, d_norm),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = nitems, f = normalizeFilter, args = (Lx, Ly, d_img, d_norm),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = nitems, f = outFilter, args = (Lx, Ly, d_img, d_box, d_out),
                          sync = false, threads = 256, shmem_size = 0)
    end
    filters()  # JIT warm-up; every iteration restores the inputs below

    time = 0
    for i in 1:repeat
        copyto!(d_img, img)
        copyto!(d_norm, norm)
        time += elapsed_ns(filters)
    end
    @printf("Average filtering time %f (s)\n", (time * 1e-9) / repeat)

    out = Array(d_out)
    box = Array(d_box)
    norm_d = Array(d_norm)

    reference(Lx, Ly, Threshold, MaxRad, img, h_box, h_norm, h_out)
    verify(size, MaxRad, norm_d, h_norm, out, h_out, box, h_box)
end

main(ARGS)
