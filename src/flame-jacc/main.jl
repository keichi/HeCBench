# flame: fractal flame iteration (three kernels per frame). Ported from flame-cuda.
# Usage: julia --project=../jacc-common main.jl <repeat>
# DUMP=yes prints the vertices as the CUDA build with -DDUMP does.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_FUNCTIONS = 20
const VARIATIONS_PER_FUNCTION = 5
const NUM_THREADS = 1 << 14
const THREADS_PER_BLOCK = 32
const NUM_POINTS_PER_THREAD = 64
const NUM_ITERATIONS = 15
const NUM_RANDOMS = 1 << 22
const NUM_PERMUTATIONS = 2048
const M_PI = 3.1415926535f0

# ---------------------------------------------------------------- host helpers

# utils.cu mersenne_twister (its static index starts at N+1)
mutable struct MT
    s::Vector{UInt32}
    index::Int
end
function (m::MT)()
    N, M = 624, 397
    s = m.s
    A(h) = (h & 0x1) != 0 ? 0x9908b0df : 0x00000000
    if m.index >= N
        for k in 0:N - M - 1
            h = (s[k + 1] & 0x80000000) | (s[k + 2] & 0x7fffffff)
            s[k + 1] = s[k + M + 1] ⊻ (h >> 1) ⊻ A(h)
        end
        for k in N - M:N - 2
            h = (s[k + 1] & 0x80000000) | (s[k + 2] & 0x7fffffff)
            s[k + 1] = s[k + (M - N) + 1] ⊻ (h >> 1) ⊻ A(h)
        end
        h = (s[N] & 0x80000000) | (s[1] & 0x7fffffff)
        s[N] = s[M] ⊻ (h >> 1) ⊻ A(h)
        m.index = 0
    end
    e = s[m.index + 1]
    m.index += 1
    e ⊻= (e >> 11)
    e ⊻= (e << 7) & 0x9d2c5680
    e ⊻= (e << 15) & 0xefc60000
    e ⊻= (e >> 18)
    return e
end

function radical_inverse(n::UInt32, base::UInt32)
    res = 0.0f0
    div = 1.0f0 / Float32(base)
    while n > 0
        digit = Float32(n % base)
        res = res + digit * div
        n = unsafe_trunc(UInt32, (Float32(n) - digit) / Float32(base))
        div /= Float32(base)
    end
    return res
end

# libstdc++ std::sort (introsort + final insertion sort) on (value, idx) pairs
# compared by value only: the keys can tie, and the tie order must match.
function std_sort!(v::Vector{Tuple{Int32, UInt16}})
    n = length(v)
    n <= 1 && return v
    lt(a, b) = a[1] < b[1]
    introsort_loop!(v, 1, n + 1, 2 * (63 - leading_zeros(n)), lt)
    # __final_insertion_sort
    if n > 16
        insertion_sort!(v, 1, 17, lt)
        for i in 17:n
            unguarded_linear_insert!(v, i, lt)
        end
    else
        insertion_sort!(v, 1, n + 1, lt)
    end
    return v
end

function introsort_loop!(v, first, last, depth, lt)
    while last - first > 16
        # shortcut: the heap-sort fallback is not ported; the inputs are fixed and never reach it
        depth == 0 && error("std_sort!: introsort depth limit reached (heap sort fallback not ported)")
        depth -= 1
        # __unguarded_partition_pivot
        mid = first + (last - first) ÷ 2
        a, b, c = first + 1, mid, last - 1
        if lt(v[a], v[b])
            if lt(v[b], v[c]); v[first], v[b] = v[b], v[first]
            elseif lt(v[a], v[c]); v[first], v[c] = v[c], v[first]
            else v[first], v[a] = v[a], v[first] end
        elseif lt(v[a], v[c]); v[first], v[a] = v[a], v[first]
        elseif lt(v[b], v[c]); v[first], v[c] = v[c], v[first]
        else v[first], v[b] = v[b], v[first] end
        lo, hi = first + 1, last
        pivot = v[first]
        while true
            while lt(v[lo], pivot); lo += 1; end
            hi -= 1
            while lt(pivot, v[hi]); hi -= 1; end
            lo < hi || break
            v[lo], v[hi] = v[hi], v[lo]
            lo += 1
        end
        introsort_loop!(v, lo, last, depth, lt)
        last = lo
    end
end

function insertion_sort!(v, first, last, lt)
    for i in first + 1:last - 1
        if lt(v[i], v[first])
            val = v[i]
            for k in i:-1:first + 1
                v[k] = v[k - 1]
            end
            v[first] = val
        else
            unguarded_linear_insert!(v, i, lt)
        end
    end
end

function unguarded_linear_insert!(v, last, lt)
    val = v[last]
    nxt = last - 1
    while lt(val, v[nxt])
        v[last] = v[nxt]
        last = nxt
        nxt -= 1
    end
    v[last] = val
end

# ---------------------------------------------------------------- device code

# short <- __float2half_rn(x): the CUDA code stores halfs into short arrays, so
# __half::operator short() (__half2short_rz, saturating, NaN -> 0) truncates them
@inline function f2h2short(x::Float32)
    f = Float32(Float16(x))
    isnan(f) && return Int16(0)
    f > 32767.0f0 && return typemax(Int16)
    f < -32768.0f0 && return typemin(Int16)
    return unsafe_trunc(Int32, f) % Int16
end
# __half2float(short): short -> __half (__short2half_rn) -> float
@inline short2f(s::Int16) = Float32(Float16(s))

@inline csqrt(x::Float32) = Base.Math.sqrt_llvm(x)

# mapping[k + 1] with constant indices: a run-time index into the by-value tuple
# copies all launch arguments to local memory (3x slower kernels)
@inline function tuple_get(t::NTuple{NUM_FUNCTIONS, Int32}, k::Int32)
    v = t[1]
    Base.Cartesian.@nexprs 19 j -> (v = ifelse(k == Int32(j), t[j + 1], v))
    return v
end

@inline function get_function_idx(idx::Int32, mapping)
    func = Int32(0)
    start = Int32(0); stop = Int32(NUM_FUNCTIONS)
    idx &= ~Int32(31)
    for _ in 1:6
        func = (start + stop) ÷ Int32(2)
        if tuple_get(mapping, func) <= idx
            start = func + Int32(1)
        else
            stop = func
        end
    end
    return func
end

@inline function affine(px, py, t, o)
    @inbounds x = t[o + 1] * px + t[o + 2] * py + t[o + 3]
    @inbounds y = t[o + 4] * px + t[o + 5] * py + t[o + 6]
    return x, y
end

# The variation switch. Not inlined: inlined into the kernels, LLVM keeps values
# of the 49 cases live together (215-225 registers vs nvcc's 128, half the
# resident blocks; kernel_generate_points 2x slower).
@noinline function variation(vi::Int32, factor::Float32, px::Float32, py::Float32, rad_square::Float32,
                             radius::Float32, inv_radius::Float32, theta::Float32,
                             B::Float32, C::Float32, E::Float32, F::Float32, rnd0::Float32, rnd1::Float32)
    rnd(i) = i == 0 ? rnd0 : rnd1
    # cases that leave point uninitialized in the original (UB) use 0
    x = 0.0f0; y = 0.0f0
    if vi == 0
        x = px; y = py
    elseif vi == 1
        x = sin(px); y = sin(py)
    elseif vi == 2
        x = px / rad_square; y = py / rad_square
    elseif vi == 3
        x = px * sin(rad_square) - py * cos(rad_square)
        y = px * cos(rad_square) + py * sin(rad_square)
    elseif vi == 4
        x = (px - py) * (px + py) * inv_radius
        y = 2.0f0 * px * py * inv_radius
    elseif vi == 5
        x = theta / M_PI; y = radius - 1.0f0
    elseif vi == 6
        x = radius * sin(theta + radius); y = radius * cos(theta - radius)
    elseif vi == 7
        x = radius * sin(theta * radius); y = -radius * cos(theta * radius)
    elseif vi == 8
        pi_r = M_PI * radius; theta_pi = theta / M_PI
        x = theta_pi * sin(pi_r); y = theta_pi * cos(pi_r)
    elseif vi == 9
        x = radius * (cos(theta) + sin(radius))
        y = radius * (sin(theta) - cos(radius))
    elseif vi == 10
        x = sin(theta) / radius; y = radius * cos(theta)
    elseif vi == 11
        x = sin(theta) * cos(radius); y = cos(theta) * sin(radius)
    elseif vi == 12
        p0 = sin(theta + radius)^3.0f0
        p1 = sin(theta - radius)^3.0f0
        x = radius * (p0 + p1); y = radius * (p0 - p1)
    elseif vi == 13
        sqrt_r = csqrt(radius)
        omega = rnd(0) > 0.5f0 ? 0.0f0 : M_PI
        x = sqrt_r * cos(theta / 2.0f0 + omega)
        y = sqrt_r * sin(theta / 2.0f0 + omega)
    elseif vi == 14
        q = ((px >= 0.0f0) << 1) | (py >= 0.0f0)
        if q == 3
            x = px; y = py
        elseif q == 1
            x = 2.0f0 * px; y = py
        elseif q == 2
            x = px; y = py / 2.0f0
        else
            x = 2.0f0 * px; y = py / 2.0f0
        end
    elseif vi == 15
        x = px + B * sin(py / (C * C)); y = py + E * sin(px / (F * F))
    elseif vi == 16
        x = y = 2.0f0 / (radius + 1.0f0)
        x *= py; y *= px
    elseif vi == 17
        x = px + C * sin(tan(3.0f0 * py)); y = py + F * sin(tan(3.0f0 * px))
    elseif vi == 18
        x = y = exp(px - 1.0f0)
        x *= cos(M_PI * py); y *= sin(M_PI * py)
    elseif vi == 19
        x = y = radius^sin(theta)
        x *= cos(theta); y *= sin(theta)
    elseif vi == 20
        x = cos(M_PI * px) * cosh(py); y = -sin(M_PI * px) * sinh(py)
    elseif vi == 21
        x = y = rem(radius + C * C, 2.0f0 * C * C) - C * C + radius * (1.0f0 - C * C)
        x *= cos(theta); y *= sin(theta)
    elseif vi == 22
        t = M_PI * C * C
        if rem(theta + F, t) > t / 2.0f0
            x = radius * cos(theta - t / 2.0f0); y = radius * sin(theta - t / 2.0f0)
        else
            x = radius * cos(theta + t / 2.0f0); y = radius * sin(theta + t / 2.0f0)
        end
    elseif vi == 27
        x = y = 2.0f0 / (radius + 1.0f0)
        x *= px; y *= py
    elseif vi == 28
        x = y = 4.0f0 / (radius * radius + 4.0f0)
        x *= px; y *= py
    elseif vi == 29
        x = sin(px); y = py
    elseif vi == 31  # reads the uninitialized point (0 here)
        t = rnd(0) * 2.0f0 * M_PI
        x = rnd(1) * x * cos(t); y = rnd(1) * y * sin(t)
    elseif vi == 34
        t = rnd(0) * 2.0f0 * M_PI
        x = rnd(1) * cos(t); y = rnd(1) * sin(t)
    elseif vi == 41
        t = rnd(0) * M_PI * factor
        x = sin(t); y = x * x / cos(t)
    elseif vi == 42
        x = sin(px) / cos(py); y = tan(py)
    elseif vi == 43
        x = rnd(0) - 0.5f0; y = rnd(1) - 0.5f0
    elseif vi == 44
        x = y = factor * tan(rnd(0) * M_PI * factor) / (radius * radius)
        x *= cos(px); y *= sin(py)
    elseif vi == 45
        t = rnd(0) * radius * factor
        x = px * (cos(t) + sin(t)); y = px * (cos(t) - sin(t))
    elseif vi == 46
        x = px; y = 1.0f0 / (factor * cos(radius * factor))
    elseif vi == 47
        f = rnd(0) * radius * factor
        t = log10(f * f) + cos(f)
        x = px * t; y = t - M_PI * sin(f)
    elseif vi == 48
        x = y = abs(1.0f0 / (px * px - py * py))
        x *= px; y *= py
    end
    return x, y
end

@inline function iteration_fractal_flame(px::Float32, py::Float32, color::Float32, idx::Int32,
                                         threadidx::Int32, random_numbers, P)
    # RANDOM(0), RANDOM(1), loaded before the call: an array argument to the
    # non-inlined variation() copies all launch arguments to local memory
    @inbounds rnd0 = random_numbers[((threadidx + (P.frame_counter << 7) * Int32(0)) & Int32(NUM_RANDOMS - 1)) + 1]
    @inbounds rnd1 = random_numbers[((threadidx + (P.frame_counter << 7) * Int32(1)) & Int32(NUM_RANDOMS - 1)) + 1]
    o = idx * Int32(6)
    @inbounds B = P.pre[o + 2]; @inbounds C = P.pre[o + 3]
    @inbounds E = P.pre[o + 5]; @inbounds F = P.pre[o + 6]

    if P.enable_sierpinski == 1 || P.enable_sierpinski == 2
        k = P.enable_sierpinski == 1 ? threadidx : idx
        px = px / 2.0f0
        py = py / 2.0f0
        r = k % Int32(3)
        if r == 1
            px += 0.5f0
        elseif r == 2
            py += 0.5f0
        end
    end

    px, py = affine(px, py, P.pre, o)

    rad_square = px * px + py * py
    radius = csqrt(rad_square)
    inv_radius = 1.0f0 / radius
    theta = atan(px, py)
    phi = atan(py, px)

    ox = 0.0f0; oy = 0.0f0
    for i in Int32(0):Int32(VARIATIONS_PER_FUNCTION - 1)
        v = idx * Int32(VARIATIONS_PER_FUNCTION) + i + Int32(1)
        @inbounds factor = P.vp_factor[v]
        abs(factor) < 0.01f0 && continue
        @inbounds vi = P.vp_idx[v]
        x, y = variation(vi, factor, px, py, rad_square, radius, inv_radius, theta, B, C, E, F, rnd0, rnd1)
        ox += factor * x
        oy += factor * y
    end
    @inbounds col = P.colors[idx + 1]
    color = (color + col) / 2.0f0
    px, py = affine(ox, oy, P.post, o)
    return px, py, color
end

@inline function kernel_initialize(i, short_points, colors, perms, perm_num::Int32, start_pos, random_numbers, P)
    idx = (i - 1) % Int32
    func = get_function_idx(idx, P.mapping)
    @inbounds perm_idx = Int32(perms[NUM_THREADS * perm_num + idx + 1])
    @inbounds px = start_pos[2 * perm_idx + 1]
    @inbounds py = start_pos[2 * perm_idx + 2]
    px, py, color = iteration_fractal_flame(px, py, 0.5f0, func, idx, random_numbers, P)
    @inbounds colors[idx + 1] = f2h2short(color)
    @inbounds short_points[2 * idx + 1] = f2h2short(px)
    @inbounds short_points[2 * idx + 2] = f2h2short(py)
    return nothing
end

@inline function kernel_iterate(i, short_points, colors, perms, perm_num::Int32, random_numbers, P)
    idx = (i - 1) % Int32
    func = get_function_idx(idx, P.mapping)
    @inbounds perm_idx = Int32(perms[NUM_THREADS * perm_num + idx + 1])
    @inbounds color = short2f(colors[perm_idx + 1])
    @inbounds px = short2f(short_points[2 * perm_idx + 1])
    @inbounds py = short2f(short_points[2 * perm_idx + 2])
    px, py, color = iteration_fractal_flame(px, py, color, func, idx, random_numbers, P)
    @inbounds colors[perm_idx + 1] = f2h2short(color)
    @inbounds short_points[2 * perm_idx + 1] = f2h2short(px)
    @inbounds short_points[2 * perm_idx + 2] = f2h2short(py)
    return nothing
end

@inline function kernel_generate_points(i, vertices, short_points, colors, perms, perm_num::Int32, random_numbers, P)
    idx = (i - 1) % Int32
    func = get_function_idx(idx, P.mapping)
    for k in Int32(0):Int32(NUM_POINTS_PER_THREAD - 1)
        @inbounds perm_idx = Int32(perms[((perm_num + k) % Int32(NUM_PERMUTATIONS)) * NUM_THREADS + idx + 1])
        @inbounds px = short2f(short_points[2 * perm_idx + 1])
        @inbounds py = short2f(short_points[2 * perm_idx + 2])
        @inbounds color = short2f(colors[perm_idx + 1])
        px, py, color = iteration_fractal_flame(px, py, color, func, idx, random_numbers, P)
        o = 3 * (idx + k * Int32(NUM_THREADS))
        @inbounds vertices[o + 1] = px
        @inbounds vertices[o + 2] = py
        @inbounds vertices[o + 3] = color
    end
    return nothing
end

# ---------------------------------------------------------------- main

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])

    println("reset parameters..")
    vp_idx = zeros(Int32, VARIATIONS_PER_FUNCTION, NUM_FUNCTIONS)     # [b, a] = variation_parameters[a][b]
    vp_factor = zeros(Float32, VARIATIONS_PER_FUNCTION, NUM_FUNCTIONS)
    pre = zeros(Float32, 6, NUM_FUNCTIONS)
    post = zeros(Float32, 6, NUM_FUNCTIONS)
    fcolors = zeros(Float32, NUM_FUNCTIONS)
    weights = zeros(Float32, NUM_FUNCTIONS)
    for i in 1:NUM_FUNCTIONS
        vp_factor[1, i] = 1.0f0
        pre[1, i] = 1.0f0; pre[5, i] = 1.0f0
        post[1, i] = 1.0f0; post[5, i] = 1.0f0
    end
    weights[1] = 1.0f0
    pre[1, 1] = 1.4f0; pre[2, 1] = 0.6f0
    pre[3, 2] = 0.4f0
    pre[1, 3] = 0.3f0; pre[3, 3] = 1.0f0
    fcolors[1] = 1.0f0; fcolors[3] = 0.4f0
    weights[2] = 0.5f0; weights[3] = 0.6f0
    enable_sierpinski = Int32(1)
    vp_idx[1, 3] = 9; vp_idx[1, 1] = 13; vp_idx[1, 2] = 5; vp_idx[2, 2] = 7
    vp_factor[1, 3] = 1.0f0; vp_factor[1, 1] = 1.0f0; vp_factor[1, 2] = 1.0f0; vp_factor[2, 2] = -0.3f0
    pre[3, 3] = -1.0f0; pre[6, 3] = -1.0f0

    g = CRand(2)
    mt = MT(UInt32[crand(g) % UInt32 for _ in 1:624], 624 + 1)
    for _ in 1:10000; mt(); end

    println("generating random numbers")
    rn_tmp = Float32[Float32(mt()) * (1.0f0 / 4294967296.0f0) for _ in 1:NUM_RANDOMS]
    random_numbers = JACC.array(rn_tmp)

    println("generating permutations")
    to_sort = Vector{Tuple{Int32, UInt16}}(undef, NUM_THREADS)
    perm_data = Vector{UInt16}(undef, NUM_THREADS * NUM_PERMUTATIONS)
    for i in 0:NUM_PERMUTATIONS - 1
        for j in 0:NUM_THREADS - 1
            to_sort[j + 1] = (reinterpret(Int32, mt()), UInt16(j))
        end
        std_sort!(to_sort)
        for j in 0:NUM_THREADS - 1
            perm_data[i * NUM_THREADS + j + 1] = to_sort[j + 1][2]
        end
    end
    permutations = JACC.array(perm_data)

    short_points = JACC.array(Int16, 2 * NUM_THREADS)  # short2
    colors = JACC.array(Int16, NUM_THREADS)
    points_tmp = Vector{Float32}(undef, 2 * NUM_THREADS)  # float2
    for i in 0:NUM_THREADS - 1
        points_tmp[2i + 1] = (Float32(i) / NUM_THREADS - 0.5f0) * 2.0f0
        points_tmp[2i + 2] = (radical_inverse(UInt32(i), UInt32(2)) - 0.5f0) * 2.0f0
    end
    start_points = JACC.array(points_tmp)
    vertices = JACC.array(Float32, 3 * NUM_POINTS_PER_THREAD * NUM_THREADS)  # float3

    d_pre, d_post = JACC.array(vec(pre)), JACC.array(vec(post))
    d_colors = JACC.array(fcolors)
    d_vp_idx, d_vp_factor = JACC.array(vec(vp_idx)), JACC.array(vec(vp_factor))

    launch(f, args) = JACC.parallel_for(range = NUM_THREADS, f = f, args = args,
        threads = THREADS_PER_BLOCK, sync = false, shmem_size = 0)

    function frame(perm_pos)
        s = 0.0f0
        for i in 1:NUM_FUNCTIONS; s += weights[i]; end
        mapping = zeros(Int32, NUM_FUNCTIONS)
        num_threads_sum = Int32(0)
        for i in 1:NUM_FUNCTIONS
            nt = unsafe_trunc(Int32, (weights[i] / s) * Float32(NUM_THREADS))
            mapping[i] = nt
            num_threads_sum += nt
        end
        mapping[1] += Int32(NUM_THREADS) - num_threads_sum
        for i in 2:NUM_FUNCTIONS; mapping[i] += mapping[i - 1]; end
        # ConstMemParams by value: the mapping as a tuple, the fixed tables as device arrays
        P = (mapping = NTuple{NUM_FUNCTIONS, Int32}(mapping), frame_counter = Int32(0),
             enable_sierpinski = enable_sierpinski, pre = d_pre, post = d_post, colors = d_colors,
             vp_idx = d_vp_idx, vp_factor = d_vp_factor)

        launch(kernel_initialize, (short_points, colors, permutations, Int32(perm_pos), start_points, random_numbers, P))
        perm_pos += 1
        JACC.synchronize()
        for _ in 1:NUM_ITERATIONS
            launch(kernel_iterate, (short_points, colors, permutations, Int32(perm_pos), random_numbers, P))
            perm_pos += 1
            perm_pos %= NUM_PERMUTATIONS
            JACC.synchronize()
        end
        launch(kernel_generate_points, (vertices, short_points, colors, permutations, Int32(perm_pos), random_numbers, P))
        perm_pos += 1
        JACC.synchronize()
        perm_pos += NUM_POINTS_PER_THREAD - 1
        perm_pos %= NUM_PERMUTATIONS
        return perm_pos
    end

    frame(0)  # JIT warm-up; kernel_initialize rewrites all state, perm_pos restarts at 0

    println("entering mainloop")
    t = elapsed_ns() do
        perm_pos = 0
        for _ in 1:repeat
            perm_pos = frame(perm_pos)
        end
    end
    @printf("Total frame time is %.3f s\n", t * 1e-9)

    if get(ENV, "DUMP", "") == "yes"
        pixels = Array(vertices)
        io = IOBuffer()
        for i in 0:NUM_POINTS_PER_THREAD * NUM_THREADS - 1
            @printf(io, "%d x=%.1f y=%.1f color=%.1f\n", i, pixels[3i + 1], pixels[3i + 2], pixels[3i + 3])
        end
        write(stdout, take!(io))
    end
    return 0
end

exit(main(ARGS))
