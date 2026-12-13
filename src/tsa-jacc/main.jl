# tsa: Trotter-Suzuki approximation of a 2D quantum time step (checkerboard
# pair rotations). Ported from tsa-cuda (tsa-omp has the same kernels).
# Usage: julia --project=../jacc-common main.jl <matrix width> <matrix height> <repeat>
#
# The CUDA kernel does one full step per launch on shared-memory tiles with a
# recomputed halo. A step is eight sweeps of disjoint pair rotations
# (vertical/horizontal, forward/backward: 12344321). Here each launch does up
# to two sweeps out of place, one work item per cell recomputing its partner's
# first-sweep value from global memory (4 launches per step; one launch per
# sweep in place was ~1.65x slower in Float32).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# A stage is (VERT, BACK, TIMES): VERT pairs a black cell (x + y even) with the
# cell below (BACK = 0) or above (BACK = 1), otherwise with the cell to the right
# (BACK = 0) or left (BACK = 1); TIMES applies the pair rotation that many times.
@inline function rotate(a, b, cell_r, cell_i, peer_r, peer_i, times)
    for _ in 1:times
        pr = a * peer_r - b * cell_i
        pim = a * peer_i + b * cell_r
        cell_r, cell_i = a * cell_r - b * peer_i, a * cell_i + b * peer_r
        peer_r, peer_i = pr, pim
    end
    return cell_r, cell_i, peer_r, peer_i
end

# Value of cell (x, y) after the given stages, recomputed from src (the cone of
# 2^k cells it depends on).
@inline function value(src_r, src_i, ::Val{()}, x::Int32, y::Int32, a, b, w::Int32, h::Int32)
    @inbounds return (src_r[y * w + x + Int32(1)], src_i[y * w + x + Int32(1)])
end

@inline function value(src_r, src_i, ::Val{S}, x::Int32, y::Int32, a, b, w::Int32, h::Int32) where {S}
    vert, back, times = last(S)
    rest = Val(Base.front(S))
    black = iseven(x + y)
    d = (black == (back == 0)) ? Int32(1) : Int32(-1)  # direction of the partner
    px = vert ? x : x + d
    py = vert ? y + d : y
    if !(Int32(0) <= px < w && Int32(0) <= py < h)
        return value(src_r, src_i, rest, x, y, a, b, w, h)
    end
    me_r, me_i = value(src_r, src_i, rest, x, y, a, b, w, h)
    ot_r, ot_i = value(src_r, src_i, rest, px, py, a, b, w, h)
    if black
        cr, ci, _, _ = rotate(a, b, me_r, me_i, ot_r, ot_i, times)
        return cr, ci
    else
        _, _, pr, pim = rotate(a, b, ot_r, ot_i, me_r, me_i, times)
        return pr, pim
    end
end

@inline function stages_kernel(k, dst_r, dst_i, src_r, src_i, a, b, w::Int32, h::Int32, stages)
    k0 = (k - 1) % Int32
    y = k0 ÷ w
    x = k0 - y * w
    r, im = value(src_r, src_i, stages, x, y, a, b, w, h)
    @inbounds dst_r[k0 + Int32(1)] = r
    @inbounds dst_i[k0 + Int32(1)] = im
    return nothing
end

# The step's sweeps 12344321 as four out-of-place launches (ping-pong, so
# the result is back in rl, im): V0 H0 | V1 H1 H1 | V1 H0 | V0.
const S1 = Val(((true, 0, 1), (false, 0, 1)))
const S2 = Val(((true, 1, 1), (false, 1, 2)))
const S3 = Val(((true, 1, 1), (false, 0, 1)))
const S4 = Val(((true, 0, 1),))

function launch(dst_r, dst_i, src_r, src_i, a, b, width, height, stages)
    JACC.parallel_for(range = Int(width) * Int(height), f = stages_kernel,
                      args = (dst_r, dst_i, src_r, src_i, a, b, width, height, stages),
                      sync = false, shmem_size = 0)
end

function step(rl, im, tr, ti, a, b, width, height)
    launch(tr, ti, rl, im, a, b, width, height, S1)
    launch(rl, im, tr, ti, a, b, width, height, S2)
    launch(tr, ti, rl, im, a, b, width, height, S3)
    launch(rl, im, tr, ti, a, b, width, height, S4)
end

# ---- CPU reference (reference.h): a and b are float, kernel3 keeps float temporaries

function kernel1(p_real, p_imag, a::Float32, b::Float32, width, height)
    x = 0; peer = width
    while x < width
        tmp_real = p_real[x+1]; tmp_imag = p_imag[x+1]
        p_real[x+1] = a * tmp_real - b * p_imag[peer+1]
        p_imag[x+1] = a * tmp_imag + b * p_real[peer+1]
        p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
        p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
        x += 2; peer += 2
    end
    for y in 1:height-2
        idx = y * width + y % 2; peer = idx + width
        while idx < (y + 1) * width
            tmp_real = p_real[idx+1]; tmp_imag = p_imag[idx+1]
            p_real[idx+1] = a * p_real[idx+1] - b * p_imag[peer+1]
            p_imag[idx+1] = a * p_imag[idx+1] + b * p_real[peer+1]
            p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
            p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
            idx += 2; peer += 2
        end
    end
end

function kernel2(p_real, p_imag, a::Float32, b::Float32, width, height)
    for y in 0:height-1
        idx = y * width + y % 2; peer = idx + 1
        while idx < (y + 1) * width - 1
            tmp_real = p_real[idx+1]; tmp_imag = p_imag[idx+1]
            p_real[idx+1] = a * tmp_real - b * p_imag[peer+1]
            p_imag[idx+1] = a * tmp_imag + b * p_real[peer+1]
            p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
            p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
            idx += 2; peer += 2
        end
    end
end

function kernel3(p_real, p_imag, a::Float32, b::Float32, width, height)
    x = 1; peer = width + 1
    while x < width
        tmp_real = Float32(p_real[x+1]); tmp_imag = Float32(p_imag[x+1])
        p_real[x+1] = a * tmp_real - b * p_imag[peer+1]
        p_imag[x+1] = a * tmp_imag + b * p_real[peer+1]
        p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
        p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
        x += 2; peer += 2
    end
    for y in 1:height-2
        idx = y * width + 1 - y % 2; peer = idx + width
        while idx < (y + 1) * width
            tmp_real = Float32(p_real[idx+1]); tmp_imag = Float32(p_imag[idx+1])
            p_real[idx+1] = a * tmp_real - b * p_imag[peer+1]
            p_imag[idx+1] = a * tmp_imag + b * p_real[peer+1]
            p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
            p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
            idx += 2; peer += 2
        end
    end
end

function kernel4(p_real, p_imag, a::Float32, b::Float32, width, height)
    for y in 0:height-1
        idx = y * width + 1 - (y % 2); peer = idx + 1
        while idx < (y + 1) * width - 1
            tmp_real = p_real[idx+1]; tmp_imag = p_imag[idx+1]
            p_real[idx+1] = a * tmp_real - b * p_imag[peer+1]
            p_imag[idx+1] = a * tmp_imag + b * p_real[peer+1]
            p_real[peer+1] = a * p_real[peer+1] - b * tmp_imag
            p_imag[peer+1] = a * p_imag[peer+1] + b * tmp_real
            idx += 2; peer += 2
        end
    end
end

function reference(p_real, p_imag, a::Float32, b::Float32, width, height, repeat)
    for _ in 1:repeat
        kernel1(p_real, p_imag, a, b, width, height)
        kernel2(p_real, p_imag, a, b, width, height)
        kernel3(p_real, p_imag, a, b, width, height)
        kernel4(p_real, p_imag, a, b, width, height)
        kernel4(p_real, p_imag, a, b, width, height)
        kernel3(p_real, p_imag, a, b, width, height)
        kernel2(p_real, p_imag, a, b, width, height)
        kernel1(p_real, p_imag, a, b, width, height)
    end
end

cosf(x::Float32) = ccall((:cosf, "libm.so.6"), Float32, (Float32,), x)
sinf(x::Float32) = ccall((:sinf, "libm.so.6"), Float32, (Float32,), x)
cexp_imag(y::Float32) = (cosf(y), sinf(y))  # glibc cexpf(0 + iy)
cexp_imag(y::Float64) = (cos(y), sin(y))

function init_p(::Type{T}, p_real, p_imag, width, height) where {T}
    s = 64.0
    for j in 1:height, i in 1:width
        r = T(exp(-((i - 180.0)^2.0 + (j - 300.0)^2.0) / (2.0 * s^2.0)))
        c, sn = cexp_imag(T(0.4 * (i + j - 480.0)))
        p_real[(j-1) * width + i] = r * c
        p_imag[(j-1) * width + i] = r * sn
    end
end

function tsa(::Type{T}, width, height, repeat) where {T}
    numel = width * height
    p_real = Vector{T}(undef, numel)
    p_imag = Vector{T}(undef, numel)
    init_p(T, p_real, p_imag, width, height)

    a = T(cos(0.02))
    b = T(sin(0.02))

    h_real = copy(p_real)
    h_imag = copy(p_imag)
    reference(h_real, h_imag, Float32(a), Float32(b), width, height, repeat)

    d_real = JACC.array(p_real)
    d_imag = JACC.array(p_imag)
    t_real = similar(d_real)
    t_imag = similar(d_imag)
    w32, h32 = Int32(width), Int32(height)

    step(d_real, d_imag, t_real, t_imag, a, b, w32, h32)  # JIT warm-up, then restore the input
    JACC.synchronize()
    copyto!(d_real, p_real)
    copyto!(d_imag, p_imag)

    t = elapsed_ns() do
        for _ in 1:repeat
            step(d_real, d_imag, t_real, t_imag, a, b, w32, h32)
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    copyto!(p_real, d_real)
    copyto!(p_imag, d_imag)

    ok = true
    for i in 1:numel
        if abs(p_real[i] - h_real[i]) > 1e-3
            ok = false
            break
        end
        if abs(p_imag[i] - h_imag[i]) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <matrix width> <matrix height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    width, height, repeat = parse.(Int, args)

    println("TSA in float32")
    tsa(Float32, width, height, repeat)
    println()
    println("TSA in float64")
    tsa(Float64, width, height, repeat)
end

main(ARGS)
