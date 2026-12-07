# degrid: degridding (interpolation of visibilities from an image through a
# gridding convolution function). Ported from degrid-omp (PRECISION=double,
# as in the CUDA build). Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NPOINTS = 40000
const GCF_DIM = 256
const IMG_SIZE = 8192
const GCF_GRID = 8
const REPEAT = 100

const IMG_OFF = IMG_SIZE * GCF_DIM + GCF_DIM       # img padding before element 0
const GCF_OFF = GCF_DIM * (GCF_DIM + 1) ÷ 2        # gcf points to its middle
const LANES = Int32(32)                            # CUDA blockDim.x

function init_gcf!(gcf, size)
    for sub_x in 0:GCF_GRID-1, sub_y in 0:GCF_GRID-1, x in 0:size-1, y in 0:size-1
        tmp = sin(6.28 * x / size / GCF_GRID) * exp(-(1.0 * x * x + 1.0 * y * y * sub_y) / size / size / 2)
        gcf[size*size*(sub_x+sub_y*GCF_GRID)+x+y*size+1] =
            ComplexF64(tmp * sin(1.0 * x * sub_x / (y + 1)), tmp * cos(1.0 * x * sub_x / (y + 1)))
    end
end

# One work item per (point, lane): lane l sums a = l-128, l-96, ... over all b,
# as each thread of the CUDA kernel does before its warp reduction.
@inline function degrid_partial(i, part, inp, img, gcf)
    t = (i - 1) % Int32
    n, lane = divrem(t, LANES)
    @inbounds inn = inp[n+1]
    sub_x = unsafe_trunc(Int32, floor(GCF_GRID * (real(inn) - floor(real(inn)))))
    sub_y = unsafe_trunc(Int32, floor(GCF_GRID * (imag(inn) - floor(imag(inn)))))
    main_x = unsafe_trunc(Int32, floor(real(inn)))
    main_y = unsafe_trunc(Int32, floor(imag(inn)))
    gbase = Int32(GCF_DIM * GCF_DIM) * (Int32(GCF_GRID) * sub_y + sub_x) + Int32(GCF_OFF) + Int32(1)
    sr = 0.0
    si = 0.0
    a = lane - Int32(GCF_DIM ÷ 2)
    while a < Int32(GCF_DIM ÷ 2)
        for b in Int32(-GCF_DIM ÷ 2):Int32(GCF_DIM ÷ 2 - 1)
            @inbounds p = img[main_x+a+Int32(IMG_SIZE)*(main_y+b)+Int32(IMG_OFF)+Int32(1)]
            inside = main_x + a >= 0 && main_y + b >= 0 && main_x + a < IMG_SIZE && main_y + b < IMG_SIZE
            r1 = ifelse(inside, real(p), 0.0)
            i1 = ifelse(inside, imag(p), 0.0)
            @inbounds g = gcf[gbase+Int32(GCF_DIM)*b+a]
            r2, i2 = real(g), imag(g)
            sr += muladd(r1, r2, -(i1 * i2))
            si += muladd(r1, i2, r2 * i1)
        end
        a += LANES
    end
    @inbounds part[t+1] = ComplexF64(sr, si)
    return nothing
end

# Combine the 32 lane sums in the order of the CUDA shuffle-down tree.
@inline function degrid_reduce(n, out, part)
    base = (n - 1) * 32
    s = 16
    while s > 0
        for l in 1:s
            @inbounds part[base+l] += part[base+l+s]
        end
        s ÷= 2
    end
    @inbounds out[n] = part[base+1]
    return nothing
end

function degrid_gpu!(out, inp, img, gcf)
    d_img = JACC.array(img)
    d_gcf = JACC.array(gcf)
    d_in = JACC.array(inp)
    d_out = JACC.array(Vector{ComplexF64}(undef, NPOINTS))
    d_part = JACC.array(Vector{ComplexF64}(undef, NPOINTS * LANES))
    step() = begin
        JACC.parallel_for(range = NPOINTS * LANES, f = degrid_partial,
                          args = (d_part, d_in, d_img, d_gcf), sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = NPOINTS, f = degrid_reduce, args = (d_out, d_part), sync = false, shmem_size = 0)
    end
    step()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:REPEAT
            step()
        end
    end
    @printf("Average kernel execution time %g (s)\n", Float32(t * 1.0f-9) / REPEAT)
    copyto!(out, Array(d_out))
end

function degrid_cpu!(out, inp, img, gcf)
    Threads.@threads for n in 1:NPOINTS
        x, y = real(inp[n]), imag(inp[n])
        sub_x = Int(floor(GCF_GRID * (x - floor(x))))
        sub_y = Int(floor(GCF_GRID * (y - floor(y))))
        main_x = Int(floor(x))
        main_y = Int(floor(y))
        sum_r = 0.0
        sum_i = 0.0
        for a in -GCF_DIM÷2:GCF_DIM÷2-1, b in -GCF_DIM÷2:GCF_DIM÷2-1
            p = img[main_x+a+IMG_SIZE*(main_y+b)+IMG_OFF+1]
            g = gcf[GCF_DIM*GCF_DIM*(GCF_GRID*sub_y+sub_x)+GCF_DIM*b+a+GCF_OFF+1]
            r1, i1, r2, i2 = real(p), imag(p), real(g), imag(g)
            if main_x + a >= 0 && main_y + b >= 0 && main_x + a < IMG_SIZE && main_y + b < IMG_SIZE
                sum_r += r1 * r2 - i1 * i2
                sum_i += r1 * i2 + r2 * i1
            end
        end
        out[n] = ComplexF64(sum_r, sum_i)
    end
end

# qsort key of w_comp_sub
function sub_key(c)
    sub_x = trunc(Int, GCF_GRID * (real(c) - trunc(real(c))))
    return trunc(Int, GCF_GRID * (imag(c) - trunc(imag(c)))) + GCF_GRID * sub_x
end

function main()
    img_len = IMG_SIZE * IMG_SIZE + 2 * IMG_SIZE * GCF_DIM + 2 * GCF_DIM
    @printf("img size in bytes: %d\n", img_len * 16)
    @printf("out size in bytes: %d\n", NPOINTS * 16)

    gcf = Vector{ComplexF64}(undef, 64 * GCF_DIM * GCF_DIM)
    init_gcf!(gcf, GCF_DIM)
    g = CRand(2541617)
    inp = Vector{ComplexF64}(undef, NPOINTS)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    for n in 1:NPOINTS
        x = Float32(crand(g)) / rmax * 8000.0f0
        y = Float32(crand(g)) / rmax * 8000.0f0
        inp[n] = ComplexF64(x, y)
    end
    img = zeros(ComplexF64, img_len)  # padding stays zero
    for x in 0:IMG_SIZE-1, y in 0:IMG_SIZE-1
        img[x+IMG_SIZE*y+IMG_OFF+1] =
            ComplexF64(exp(-((x - 1400.0) * (x - 1400.0) + (y - 3800.0) * (y - 3800.0)) / 8000000.0) + 1.0, 0.4)
    end
    # qsort is not stable; a stable sort on the same key (only the order of ties may differ)
    sort!(inp; by = sub_key)

    println("Computing on GPU...")
    out = Vector{ComplexF64}(undef, NPOINTS)
    degrid_gpu!(out, inp, img, gcf)

    println("Computing on CPU...")
    out_cpu = Vector{ComplexF64}(undef, NPOINTS)
    degrid_cpu!(out_cpu, inp, img, gcf)

    println("Checking results against CPU:")
    EPS = 1e-7
    @printf("Error bound: %g\n", EPS)
    ok = true
    for n in 1:NPOINTS
        if abs(real(out[n]) - real(out_cpu[n])) > EPS || abs(imag(out[n]) - imag(out_cpu[n])) > EPS
            ok = false
            @printf("%d: F(%g, %g) = %g, %g vs. %g, %g\n", n - 1, real(inp[n]), imag(inp[n]),
                    real(out[n]), imag(out[n]), real(out_cpu[n]), imag(out_cpu[n]))
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main()
