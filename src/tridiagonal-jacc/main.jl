# tridiagonal: batched small tridiagonal solvers (PCR, CR, sweep), NVIDIA sample.
# Ported from tridiagonal-cuda. Usage: julia --project=../jacc-common main.jl
#   [-num_systems=N] [-system_size=N] [--lmem] [--vec4] [-sweep-cta=N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BENCH_ITERATIONS = 100  # -DBENCH_ITERATIONS=100 in the CUDA build
# NATIVE_DIVIDE is defined: __fdiv_rn / __frcp_rn are IEEE divisions, as Julia's `/`.
# nvcc contracts x - y * z into an FMA; muladd does the same here.
@inline fms(y, z, x) = muladd(-y, z, x)  # x - y * z

# The PCR and CR kernels keep one system per block in shared memory, with a
# __syncthreads per reduction level. JACC has no block-shared memory, so the
# levels run on global copies of the coefficients, up to FUSE levels per
# launch: a work item computes its equation's value after those levels from
# the cone of values it depends on, recomputing neighbours' intermediate
# values in registers (temporal blocking; Val recursion unrolls the cone).
# The arithmetic of every update is the original's. PCR ping-pongs between
# two buffers; CR's forward levels write the equations they update to one
# scratch copy (the others are read from the inputs), and its backward
# levels write x_d directly.
const FUSE = 2

# one PCR update of (a, b, c, d) at an equation from itself, left and right
@inline function pcr_both(e, l, r)
    tmp1 = e[1] / l[2]
    tmp2 = e[3] / r[2]
    return (-l[1] * tmp1,
            fms(r[1], tmp2, fms(l[3], tmp1, e[2])),
            -r[3] * tmp2,
            fms(r[4], tmp2, fms(l[4], tmp1, e[4])))
end
@inline function pcr_right(e, r)  # i < delta
    tmp2 = e[3] / r[2]
    return (0.0f0, fms(r[1], tmp2, e[2]), -r[3] * tmp2, fms(r[4], tmp2, e[4]))
end
@inline function pcr_left(e, l)  # (system_size - i - 1) < delta
    tmp = e[1] / l[2]
    return (-l[1] * tmp, fms(l[3], tmp, e[2]), 0.0f0, fms(l[4], tmp, e[4]))
end

@inline load4(s, j) = @inbounds (s[1][j], s[2][j], s[3][j], s[4][j])

# (a, b, c, d) of equation k (0-based in the system at offset o) after L
# levels whose first one has distance delta0
@inline pcr_val(::Val{0}, s, o, k, delta0, N, bf) = load4(s, o + k)
@inline function pcr_val(::Val{L}, s, o, k, delta0, N, bf) where {L}
    delta = delta0 << (L - 1)
    e = pcr_val(Val(L - 1), s, o, k, delta0, N, bf)
    if bf
        return pcr_both(e, pcr_val(Val(L - 1), s, o, (k - delta) & (N - Int32(1)), delta0, N, bf),
                           pcr_val(Val(L - 1), s, o, (k + delta) & (N - Int32(1)), delta0, N, bf))
    elseif k < delta
        return pcr_right(e, pcr_val(Val(L - 1), s, o, k + delta, delta0, N, bf))
    elseif (N - k - Int32(1)) < delta
        return pcr_left(e, pcr_val(Val(L - 1), s, o, k - delta, delta0, N, bf))
    else
        return pcr_both(e, pcr_val(Val(L - 1), s, o, k - delta, delta0, N, bf),
                           pcr_val(Val(L - 1), s, o, k + delta, delta0, N, bf))
    end
end

@inline function pcr_levels(k, src, dst, ::Val{L}, system_size::Int32, delta0::Int32,
                            branch_free::Bool) where {L}
    sys, i = divrem((k - 1) % Int32, system_size)
    o = sys * system_size + Int32(1)
    v = pcr_val(Val(L), src, o, i, delta0, system_size, branch_free)
    @inbounds dst[1][o + i], dst[2][o + i], dst[3][o + i], dst[4][o + i] = v
    return nothing
end

# the final 2x2 solves (thid < delta), shared by PCR and CR
@inline function solve2(s, x, o, addr1, addr2)
    a1, b1, c1, d1 = load4(s, o + addr1)
    a2, b2, c2, d2 = load4(s, o + addr2)
    tmp3 = fms(c1, a2, b2 * b1)
    @inbounds x[o + addr1] = fms(c1, d2, b2 * d1) / tmp3
    @inbounds x[o + addr2] = fms(d1, a2, d2 * b1) / tmp3
end

@inline function pcr_final(k, s, x, system_size::Int32, delta::Int32)
    sys, thid = divrem((k - 1) % Int32, delta)
    solve2(s, x, sys * system_size + Int32(1), thid, thid + delta)
    return nothing
end

function pcr_launches(bufs, inputs, x_d, system_size, num_systems, iterations, branch_free)
    src = inputs
    delta = 1
    j = 0
    while j < iterations
        L = min(FUSE, iterations - j)
        dst = bufs[(j ÷ FUSE) % 2 + 1]
        JACC.parallel_for(range = num_systems * system_size, f = pcr_levels,
                          args = (src, dst, Val(L), Int32(system_size), Int32(delta), branch_free),
                          sync = false, threads = system_size, shmem_size = 0)
        src = dst
        delta <<= L
        j += L
    end
    JACC.parallel_for(range = num_systems * delta, f = pcr_final,
                      args = (src, x_d, Int32(system_size), Int32(delta)),
                      sync = false, shmem_size = 0)
end

# --- CR ---
# forward: equation k is updated at a level of distance delta when
# k % (2 delta) == 2 delta - 1, else it keeps its value. Level-0 values come
# from the inputs for the first chunk, else from the scratch copy.
@inline cr_load(::Val{0}, inp, scr, first, o, k) = first ? load4(inp, o + k) : load4(scr, o + k)
@inline function cr_fwd(::Val{L}, inp, scr, first, o, k, delta0, N, bf) where {L}
    L == 0 && return cr_load(Val(0), inp, scr, first, o, k)
    delta = delta0 << (L - 1)
    Lm = Val(max(L - 1, 0))
    e = cr_fwd(Lm, inp, scr, first, o, k, delta0, N, bf)
    k & (Int32(2) * delta - Int32(1)) == Int32(2) * delta - Int32(1) || return e
    if bf
        return pcr_both(e, cr_fwd(Lm, inp, scr, first, o, k - delta, delta0, N, bf),
                           cr_fwd(Lm, inp, scr, first, o, (k + delta) & (N - Int32(1)), delta0, N, bf))
    elseif k == N - Int32(1)
        e2 = pcr_left(e, cr_fwd(Lm, inp, scr, first, o, k - delta, delta0, N, bf))
        return (e2[1], e2[2], 0.0f0, e2[4])
    else
        return pcr_both(e, cr_fwd(Lm, inp, scr, first, o, k - delta, delta0, N, bf),
                           cr_fwd(Lm, inp, scr, first, o, k + delta, delta0, N, bf))
    end
end

# one item per equation updated in the chunk (k % (2 delta0) == 2 delta0 - 1)
@inline function cr_forward(q, inp, scr, first::Bool, ::Val{L}, system_size::Int32,
                            delta0::Int32, branch_free::Bool) where {L}
    nper = system_size ÷ (Int32(2) * delta0)
    sys, t = divrem((q - 1) % Int32, nper)
    o = sys * system_size + Int32(1)
    k = Int32(2) * delta0 * t + Int32(2) * delta0 - Int32(1)
    v = cr_fwd(Val(L), inp, scr, first, o, k, delta0, system_size, branch_free)
    @inbounds scr[1][o + k], scr[2][o + k], scr[3][o + k], scr[4][o + k] = v
    return nothing
end

@inline function cr_solve2(k, scr, x, system_size::Int32, stride::Int32)
    o = ((k - 1) % Int32) * system_size + Int32(1)
    solve2(scr, x, o, stride - Int32(1), (stride << 1) - Int32(1))
    return nothing
end

# backward: x at k is computed at a level of distance delta when
# k % (2 delta) == delta - 1 (the original's i = stride * thid + delta - 1),
# from the coefficients k was last updated with (the inputs when delta == 1).
@inline function cr_bwd(::Val{L}, inp, scr, x, o, k, delta0) where {L}
    L == 0 && return @inbounds x[o + k]
    delta = delta0 >> (L - 1)
    Lm = Val(max(L - 1, 0))
    k & (Int32(2) * delta - Int32(1)) == delta - Int32(1) || return cr_bwd(Lm, inp, scr, x, o, k, delta0)
    a, b, c, d = delta == Int32(1) ? load4(inp, o + k) : load4(scr, o + k)
    if k == delta - Int32(1)
        return fms(c, cr_bwd(Lm, inp, scr, x, o, k + delta, delta0), d) / b
    else
        return fms(c, cr_bwd(Lm, inp, scr, x, o, k + delta, delta0),
                   fms(a, cr_bwd(Lm, inp, scr, x, o, k - delta, delta0), d)) / b
    end
end

# one item per equation computed in the chunk (k % (2 deltaL) == deltaL - 1,
# deltaL the chunk's last distance)
@inline function cr_backward(q, inp, scr, x, ::Val{L}, system_size::Int32, delta0::Int32) where {L}
    deltaL = delta0 >> (L - 1)
    nper = system_size ÷ deltaL
    sys, t = divrem((q - 1) % Int32, nper)
    o = sys * system_size + Int32(1)
    k = deltaL * t + deltaL - Int32(1)
    # equations already known before the chunk stay as they are
    if k & (Int32(2) * delta0 - Int32(1)) != Int32(2) * delta0 - Int32(1)
        @inbounds x[o + k] = cr_bwd(Val(L), inp, scr, x, o, k, delta0)
    end
    return nothing
end

function cr_launches(scr, inputs, x_d, system_size, num_systems, iterations, branch_free)
    delta = 1
    j = 0
    while j < iterations
        L = min(FUSE, iterations - j)
        nupd = system_size ÷ (2 * delta)
        JACC.parallel_for(range = num_systems * nupd, f = cr_forward,
                          args = (inputs, scr, j == 0, Val(L), Int32(system_size), Int32(delta), branch_free),
                          sync = false, shmem_size = 0)
        delta <<= L
        j += L
    end
    stride = delta
    JACC.parallel_for(range = num_systems, f = cr_solve2,
                      args = (scr, x_d, Int32(system_size), Int32(stride)),
                      sync = false, shmem_size = 0)
    delta = stride >> 1
    j = 0
    while j < iterations
        L = min(FUSE, iterations - j)
        deltaL = delta >> (L - 1)
        JACC.parallel_for(range = num_systems * (system_size ÷ deltaL), f = cr_backward,
                          args = (inputs, scr, x_d, Val(L), Int32(system_size), Int32(delta)),
                          sync = false, shmem_size = 0)
        delta >>= L
        j += L
    end
end


# --- sweep ---
# sweep_small_systems_global_kernel; the local-memory kernel (--lmem) keeps
# its float a[128] per thread, which here lives in the same interleaved
# global scratch w_d (a run-time indexed per-thread array cannot stay in registers).
@inline function sweep_kernel(k, a_d, b_d, c_d, d_d, x_d, w_d, system_size::Int32,
                              num_systems::Int32, reorder::Bool)
    i = (k - 1) % Int32
    i >= num_systems && return nothing
    stride = reorder ? num_systems : Int32(1)
    base_idx = (reorder ? i : i * system_size) + Int32(1)
    w(kk) = i + num_systems * kk + Int32(1)  # getLocalIdx
    @inbounds begin
        c1 = c_d[base_idx]
        c2 = b_d[base_idx]
        f_i = d_d[base_idx]
        w_d[w(Int32(1))] = -c1 / c2
        x_prev = f_i / c2
        idx = base_idx
        x_d[base_idx] = x_prev
        for kk in Int32(1):(system_size - Int32(2))
            idx += stride
            c1 = c_d[idx]
            c2 = b_d[idx]
            c3 = a_d[idx]
            f_i = d_d[idx]
            q = muladd(c3, w_d[w(kk)], c2)
            t = 1.0f0 / q
            x_prev = fms(c3, x_prev, f_i) * t
            x_d[idx] = x_prev
            w_d[w(kk + Int32(1))] = -c1 * t
        end
        idx += stride
        c2 = b_d[idx]
        c3 = a_d[idx]
        f_i = d_d[idx]
        q = muladd(c3, w_d[w(system_size - Int32(1))], c2)
        t = 1.0f0 / q
        x_prev = fms(c3, x_prev, f_i) * t
        x_d[idx] = x_prev
        for kk in (system_size - Int32(2)):Int32(-1):Int32(0)
            idx -= stride
            x_prev = muladd(x_prev, w_d[w(kk + Int32(1))], x_d[idx])
            x_d[idx] = x_prev
        end
    end
    return nothing
end

# sweep_small_systems_global_vec4_kernel: 4 consecutive systems per work
# item, the float4 lanes as 4 scalars advanced together. Lanes past
# num_systems, which the original reads past the data, are skipped.
@inline function sweep_vec4_kernel(j, a_d, b_d, c_d, d_d, x_d, w_d, system_size::Int32,
                                   num_systems::Int32, reorder::Bool)
    i = ((j - 1) % Int32) << 2
    i >= num_systems && return nothing
    stride = reorder ? num_systems : Int32(4)
    base = (reorder ? i : i * system_size) + Int32(1)
    w(kk) = i + num_systems * kk + Int32(1)  # getLocalIdx
    Base.Cartesian.@nexprs 4 l -> (ok_l = i + Int32(l - 1) < num_systems)
    @inbounds begin
        Base.Cartesian.@nexprs 4 l -> if ok_l
            c1_l = c_d[base + l - 1]
            c2_l = b_d[base + l - 1]
            f_l = d_d[base + l - 1]
            w_d[w(Int32(1)) + l - 1] = -c1_l / c2_l
            xp_l = f_l / c2_l
            x_d[base + l - 1] = xp_l
        else
            xp_l = 0.0f0
        end
        idx = base
        for kk in Int32(1):(system_size - Int32(2))
            idx += stride
            Base.Cartesian.@nexprs 4 l -> if ok_l
                c1 = c_d[idx + l - 1]
                c2 = b_d[idx + l - 1]
                c3 = a_d[idx + l - 1]
                f_i = d_d[idx + l - 1]
                t = 1.0f0 / muladd(c3, w_d[w(kk) + l - 1], c2)
                xp_l = fms(c3, xp_l, f_i) * t
                x_d[idx + l - 1] = xp_l
                w_d[w(kk + Int32(1)) + l - 1] = -c1 * t
            end
        end
        idx += stride
        Base.Cartesian.@nexprs 4 l -> if ok_l
            c2 = b_d[idx + l - 1]
            c3 = a_d[idx + l - 1]
            f_i = d_d[idx + l - 1]
            t = 1.0f0 / muladd(c3, w_d[w(system_size - Int32(1)) + l - 1], c2)
            xp_l = fms(c3, xp_l, f_i) * t
            x_d[idx + l - 1] = xp_l
        end
        for kk in (system_size - Int32(2)):Int32(-1):Int32(0)
            idx -= stride
            Base.Cartesian.@nexprs 4 l -> if ok_l
                xp_l = muladd(xp_l, w_d[w(kk + Int32(1)) + l - 1], x_d[idx + l - 1])
                x_d[idx + l - 1] = xp_l
            end
        end
    end
    return nothing
end

# transpose: odata[r + c * height] = idata[c + r * width], one item per
# element, numbered by 32x32 tile so that a tile's reads and writes are
# close in time (the original stages the tile in shared memory)
@inline function transpose_kernel(k, odata, idata, width::Int32, height::Int32, ntr::Int32)
    t, l = divrem((k - 1) % Int32, Int32(1024))
    tc, tr = divrem(t, ntr)
    lc, lr = divrem(l, Int32(32))
    r = tr * Int32(32) + lr
    c = tc * Int32(32) + lc
    if r < height && c < width
        @inbounds odata[r + c * height + Int32(1)] = idata[c + r * width + Int32(1)]
    end
    return nothing
end

# --- host ---
function timed_bench(launch, log = true)
    launch()  # warm up
    JACC.synchronize()
    log && @printf("  looping %i times..\n", BENCH_ITERATIONS)
    t = elapsed_ns() do
        for _ in 1:BENCH_ITERATIONS
            launch()
        end
    end
    return t * 1e-9 / BENCH_ITERATIONS
end

function pcr_small_systems(a, b, c, d, x, system_size, num_systems, id)
    @printf(" %s\n", ("pcr_small_systems_kernel", "pcr_branch_free_kernel")[id + 1])
    inputs = (JACC.array(a), JACC.array(b), JACC.array(c), JACC.array(d))
    x_d = JACC.zeros(Float32, length(a))
    bufs = ntuple(_ -> ntuple(_ -> JACC.zeros(Float32, length(a)), 4), 2)
    iterations = ilog2(system_size ÷ 2)
    time = timed_bench(() -> pcr_launches(bufs, inputs, x_d, system_size,
                                          num_systems, iterations, id == 1))
    copyto!(x, x_d)
    return time
end

function cyclic_small_systems(a, b, c, d, x, system_size, num_systems, id)
    @printf(" %s\n", ("cyclic_small_systems_kernel", "cyclic_branch_free_kernel")[id + 1])
    inputs = (JACC.array(a), JACC.array(b), JACC.array(c), JACC.array(d))
    x_d = JACC.zeros(Float32, length(a))
    scr = ntuple(_ -> JACC.zeros(Float32, length(a)), 4)
    iterations = ilog2(system_size ÷ 2)
    time = timed_bench(() -> cr_launches(scr, inputs, x_d, system_size,
                                         num_systems, iterations, id == 1))
    copyto!(x, x_d)
    return time
end

function runReorderKernel(d_a, d_t, width, height)
    ntr, ntc = cld(height, 32), cld(width, 32)
    timed_bench(() -> JACC.parallel_for(range = ntr * ntc * 1024, f = transpose_kernel,
                                        args = (d_t, d_a, Int32(width), Int32(height), Int32(ntr)),
                                        sync = false, threads = 256, shmem_size = 0), false)
end

function sweep_small_systems(a, b, c, d, x, system_size, num_systems, reorder, opts)
    reorder && println("sweep_data_reorder_kernel")
    println(opts.useLmem ? "sweep_small_systems_local_kernel" :
            opts.useVec4 ? "sweep_small_systems_global_vec4_kernel" : "sweep_small_systems_global_kernel")
    a_d, b_d, c_d, d_d = JACC.array(a), JACC.array(b), JACC.array(c), JACC.array(d)
    n = length(a)
    x_d, t_d, w_d = JACC.zeros(Float32, n), JACC.zeros(Float32, n), JACC.zeros(Float32, n)
    workSize = num_systems
    reorder_time = 0.0
    if reorder
        # transpose input data
        reorder_time += runReorderKernel(a_d, t_d, system_size, workSize); a_d, t_d = t_d, a_d
        reorder_time += runReorderKernel(b_d, t_d, system_size, workSize); b_d, t_d = t_d, b_d
        reorder_time += runReorderKernel(c_d, t_d, system_size, workSize); c_d, t_d = t_d, c_d
        reorder_time += runReorderKernel(d_d, t_d, system_size, workSize); d_d, t_d = t_d, d_d
    end
    # run solver
    lws = opts.useVec4 ? opts.SWEEP_BLOCK_SIZE ÷ 4 : opts.SWEEP_BLOCK_SIZE
    items = cld(workSize, opts.SWEEP_BLOCK_SIZE) * opts.SWEEP_BLOCK_SIZE  # shrRoundUp
    items = opts.useVec4 ? items ÷ 4 : items
    kern = opts.useVec4 ? sweep_vec4_kernel : sweep_kernel
    # captured as one tuple: the swapped buffer variables would be boxed in the closure
    kargs = (a_d, b_d, c_d, d_d, x_d, w_d, Int32(system_size), Int32(workSize), reorder)
    solver_time = timed_bench(() -> JACC.parallel_for(range = items, f = kern, args = kargs,
        sync = false, threads = lws, shmem_size = 0))
    if reorder
        # transpose result back
        reorder_time += runReorderKernel(x_d, t_d, workSize, system_size); x_d, t_d = t_d, x_d
    end
    copyto!(x, x_d)
    return solver_time + reorder_time
end

ilog2(n) = (res = 0; while n > 1; n >>= 1; res += 1; end; res)

function serial(a, b, c, d, x, o, n)
    c[o + n] = 0
    c[o + 1] = c[o + 1] / b[o + 1]
    d[o + 1] = d[o + 1] / b[o + 1]
    for i in 1:(n - 1)
        c[o + i + 1] = c[o + i + 1] / (b[o + i + 1] - a[o + i + 1] * c[o + i])
        d[o + i + 1] = (d[o + i + 1] - d[o + i] * a[o + i + 1]) / (b[o + i + 1] - a[o + i + 1] * c[o + i])
    end
    x[o + n] = d[o + n]
    for i in (n - 2):-1:0
        x[o + i + 1] = d[o + i + 1] - c[o + i + 1] * x[o + i + 2]
    end
end

function serial_small_systems(a, b, c, d, x, system_size, num_systems)
    cc = copy(c)
    dd = copy(d)
    t = time_ns()
    for i in 0:(num_systems - 1)
        serial(a, b, cc, dd, x, i * system_size, system_size)
    end
    return (time_ns() - t) * 1e-9
end

function compare(x1, x2, o, n)
    root = 0.0f0
    for i in (o + 1):(o + n)
        root += (x1[i] - x2[i]) * (x1[i] - x2[i])
    end
    root /= Float32(n)
    return sqrt(root)
end

function compare_small_systems(x1, x2, system_size, num_systems)
    avg = 0.0f0
    for i in 0:(num_systems - 1)
        avg = avg + compare(x1, x2, i * system_size, system_size)
    end
    avg /= Float32(num_systems)
    @printf("  err = %.4f\n\n", avg * 1.0e6)
end

function report(name, num_systems, t)
    @printf("Tridiagonal-%s, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n",
            name, 1.0e-3 * num_systems / t, t, num_systems)
end

function run(system_size, num_systems, opts)
    n = num_systems * system_size
    a = Vector{Float32}(undef, n); b = similar(a); c = similar(a); d = similar(a)
    x1 = zeros(Float32, n); x2 = zeros(Float32, n)
    # test_gen_cyclic(choice 0): fixed values
    for i in 0:(num_systems - 1), j in 0:(system_size - 1)
        o = i * system_size + j + 1
        a[o] = Float32(j); b[o] = Float32(j + 1); c[o] = Float32(j + 1); d[o] = Float32(j + 1)
    end
    for i in 0:(num_systems - 1)
        a[i * system_size + 1] = 0.0f0
        c[i * system_size + system_size] = 0.0f0
    end
    @printf("  Num_systems = %d, system_size = %d\n", num_systems, system_size)

    t_cpu = serial_small_systems(a, b, c, d, x2, system_size, num_systems)
    print("\n----- CPU  solvers -----\n")
    @printf("  CPU Time =    %.5f s\n", t_cpu)
    @printf("  Throughput =  %.4f systems/sec\n", Float32(num_systems) / (t_cpu * 1000.0))

    print("\n----- optimized GPU solvers -----\n\n")
    t = pcr_small_systems(a, b, c, d, x1, system_size, num_systems, 0)
    report("pcrsmall-base", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
    t = pcr_small_systems(a, b, c, d, x1, system_size, num_systems, 1)
    report("pcrsmall-optimized", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
    t = cyclic_small_systems(a, b, c, d, x1, system_size, num_systems, 0)
    report("cyclicsmall-base", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
    t = cyclic_small_systems(a, b, c, d, x1, system_size, num_systems, 1)
    report("cyclicsmall-optimized", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
    # Warning: reorder must be enabled for the global vec4 kernel to produce meaning results
    if !opts.useVec4
        t = sweep_small_systems(a, b, c, d, x1, system_size, num_systems, false, opts)
        report("sweepsmall-noreorder", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
    end
    t = sweep_small_systems(a, b, c, d, x1, system_size, num_systems, true, opts)
    report("sweepsmall-reorder", num_systems, t); compare_small_systems(x1, x2, system_size, num_systems)
end

# shrCheckCmdLineFlag / shrGetCmdLineArgumentstr: -name[=value] or --name[=value]
function cmd_args(args)
    d = Dict{String, String}()
    for s in args
        startswith(s, "-") || continue
        kv = split(lstrip(s, '-'), '='; limit = 2)
        d[kv[1]] = length(kv) == 2 ? kv[2] : ""
    end
    return d
end
# strtok(" ,.-") then atoi
cmd_int(s) = (tok = split(s, (' ', ',', '.', '-'); keepempty = false);
              m = isempty(tok) ? nothing : match(r"^[+]?\d+", tok[1]);
              m === nothing ? 0 : parse(Int, m.match))

function main(args)
    @printf("%s Starting...\n\n", PROGRAM_FILE)
    cl = cmd_args(args)
    num_systems = 128 * 128
    system_size = 128
    haskey(cl, "num_systems") && (num_systems = cmd_int(cl["num_systems"]))
    # system size must be less than 128. The system size is 128 in sweep kernel float a[128]
    if haskey(cl, "system_size")
        system_size = cmd_int(cl["system_size"])
        if system_size > 128
            println("system size must be no more than 128")
            exit(255)
        end
    end
    opts = (useLmem = haskey(cl, "lmem"), useVec4 = haskey(cl, "vec4"),
            SWEEP_BLOCK_SIZE = haskey(cl, "sweep-cta") ? cmd_int(cl["sweep-cta"]) : 256)
    @printf("Using CTA of size %i for Sweep\n\n", opts.useVec4 ? opts.SWEEP_BLOCK_SIZE ÷ 4 : opts.SWEEP_BLOCK_SIZE)
    run(system_size, num_systems, opts)
end

main(ARGS)
