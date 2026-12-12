# Port of tgvnn-cuda: dynamic MRI reconstruction (primal-dual, second-order TGV
# + nuclear norm). Library calls map to generic Julia calls on JACC arrays
# (CUDA libraries on CUDA; other backends untested):
#   cufftPlanMany C2C (2D, batch ndyn; inembed = NULL makes cuFFT ignore the
#   stride/dist arguments, so it is the basic contiguous layout) ->
#   AbstractFFTs plan_fft / plan_fft! / plan_bfft over dims (1, 2) of a
#   (rows, cols, ndyn) reshape (cuFFT);
#   cublasIcamax -> findmax of |re| + |im| (generic kernel);
#   cublasSnrm2 -> norm (generic reduction);
#   cusolverDnCgesvd('S', 'S') -> LAPACK.gesvd! (cuSOLVER gesvd; allocates U,
#   S, Vt per call and reads devInfo, which the original does not);
#   cublasCdgmm -> broadcast; cublasCgemm -> mul! (cuBLAS).
# Grid-stride kernels become one work item per element; -G/-B are parsed and
# printed but do not set the launch shape. No PASS/FAIL, as in the original.
# The whole-run timer starts after an untimed 1-iteration warm-up run (JIT),
# so CUDA's figure also includes cuBLAS/cuSOLVER handle creation; the port's
# does not.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!, norm, LAPACK
using AbstractFFTs: plan_fft, plan_fft!, plan_bfft
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const C32 = ComplexF32
libm_expf(x::Float32) = ccall((:expf, "libm.so.6"), Float32, (Float32,), x)
libm_logf(x::Float32) = ccall((:logf, "libm.so.6"), Float32, (Float32,), x)
libm_log10f(x::Float32) = ccall((:log10f, "libm.so.6"), Float32, (Float32,), x)

# float2math.h: float2 / float multiplies by the reciprocal
@inline cdiv(a::C32, s::Float32) = a * (1.0f0 / s)
@inline cabs(a::C32) = hypot(real(a), imag(a))
@inline i32(i) = (i - 1) % Int32   # 0-based Int32 work item index

# ---------------------------------------------------------------- kernels
@inline k_scale(i, a, f::Float32) = (@inbounds a[i] *= f; nothing)
@inline k_add(i, c, a, b, al::Float32, be::Float32) = (@inbounds c[i] = al * a[i] + be * b[i]; nothing)
@inline k_dot(i, c, a, b) = (@inbounds c[i] = 1.0f0 * a[i] * b[i]; nothing)
@inline k_real(i, o, a) = (@inbounds o[i] = C32(max(real(a[i]), 0.0f0), 0.0f0); nothing)

@inline function k_update_r(i, r, tmp, imgb, sigma::Float32)
    @inbounds begin
        tmp[i] = tmp[i] - imgb[i]
        r[i] = cdiv(r[i] + sigma * tmp[i], 1.0f0 + sigma)
    end
    return nothing
end

@inline function k_grad_xx(i, o, a, rows::Int32, cols::Int32)
    id = i32(i); g = rows * (cols - Int32(1))
    idx = id % g + id ÷ g * (rows * cols) + Int32(1)
    @inbounds o[idx] = a[idx+rows] - a[idx]
    return nothing
end
@inline function k_grad_xx_bound(i, o, rows::Int32, cols::Int32)
    id = i32(i)
    idx = id % rows + id ÷ rows * (rows * cols) + rows * (cols - Int32(1)) + Int32(1)
    @inbounds o[idx] = zero(C32)
    return nothing
end
@inline function k_grad_yy(i, o, a, rows::Int32)
    id = i32(i)
    idx = id % (rows - Int32(1)) + id ÷ (rows - Int32(1)) * rows + Int32(1)
    @inbounds o[idx] = a[idx+1] - a[idx]
    return nothing
end
@inline k_grad_yy_bound(i, o, rows::Int32) = (@inbounds o[i32(i)*rows+rows] = zero(C32); nothing)
@inline k_grad_tt(i, o, a, rc::Int32, mu::Float32) = (@inbounds o[i] = cdiv(a[i+rc] - a[i], mu); nothing)
@inline k_grad_tt_bound(i, o, rc::Int32, ndyn::Int32) = (@inbounds o[i+(ndyn-Int32(1))*rc] = zero(C32); nothing)

@inline function k_grad_xx_adj(i, o, a, rows::Int32, cols::Int32)
    id = i32(i); g = rows * (cols - Int32(2))
    idx = id % g + id ÷ g * (rows * cols) + rows + Int32(1)
    @inbounds o[idx] = a[idx] - a[idx-rows]
    return nothing
end
@inline function k_grad_xx_adj_zero(i, o, a, rows::Int32, cols::Int32)
    id = i32(i)
    idx = id % rows + id ÷ rows * (rows * cols) + Int32(1)
    @inbounds o[idx] = a[idx]
    return nothing
end
@inline function k_grad_xx_adj_bound(i, o, a, rows::Int32, cols::Int32)
    id = i32(i)
    idx = id % rows + id ÷ rows * (rows * cols) + rows * (cols - Int32(1)) + Int32(1)
    @inbounds o[idx] = -1.0f0 * a[idx-rows]
    return nothing
end
@inline function k_grad_yy_adj(i, o, a, rows::Int32)
    id = i32(i)
    idx = id % (rows - Int32(2)) + id ÷ (rows - Int32(2)) * rows + Int32(2)
    @inbounds o[idx] = a[idx] - a[idx-1]
    return nothing
end
@inline k_grad_yy_adj_zero(i, o, a, rows::Int32) = (idx = i32(i) * rows + Int32(1); @inbounds o[idx] = a[idx]; nothing)
@inline k_grad_yy_adj_bound(i, o, a, rows::Int32) = (idx = i32(i) * rows + rows; @inbounds o[idx] = -1.0f0 * a[idx-1]; nothing)
@inline k_grad_tt_adj(i, o, a, rc::Int32, mu::Float32) = (@inbounds o[i+rc] = cdiv(a[i+rc] - a[i], mu); nothing)
@inline k_copy(i, o, a) = (@inbounds o[i] = a[i]; nothing)
@inline k_grad_tt_adj_bound(i, o, a, rc::Int32, ndyn::Int32) =
    (idx = i + rc * (ndyn - Int32(1)); @inbounds o[idx] = -1.0f0 * a[idx-rc]; nothing)

@inline function k_proj_p(i, p, tmp, wbar, N::Int32, sigma::Float32, alpha::Float32)
    @inbounds begin
        p0 = p[i] - sigma * (tmp[i] + wbar[i])
        p1 = p[i+N] - sigma * (tmp[i+N] + wbar[i+N])
        p2 = p[i+2N] - sigma * (tmp[i+2N] + wbar[i+2N])
        absp = sqrt(cabs(p0) * cabs(p0) + cabs(p1) * cabs(p1) + cabs(p2) * cabs(p2))
        denom = max(1.0f0, absp / alpha)
        p[i] = cdiv(p0, denom); p[i+N] = cdiv(p1, denom); p[i+2N] = cdiv(p2, denom)
    end
    return nothing
end

@inline function k_proj_q(i, q, tmp, N::Int32, sigma::Float32, alpha::Float32)
    @inbounds begin
        t0 = tmp[i+3N]; t1 = tmp[i+4N]; t2 = tmp[i+5N]
        t3 = cdiv(tmp[i+6N] + tmp[i+7N], 2.0f0)
        t4 = cdiv(tmp[i+8N] + tmp[i+9N], 2.0f0)
        t5 = cdiv(tmp[i+10N] + tmp[i+11N], 2.0f0)
        tmp[i] = t0; tmp[i+N] = t1; tmp[i+2N] = t2
        tmp[i+3N] = t3; tmp[i+4N] = t4; tmp[i+5N] = t5
        q0 = q[i] - sigma * t0; q1 = q[i+N] - sigma * t1; q2 = q[i+2N] - sigma * t2
        q3 = q[i+3N] - sigma * t3; q4 = q[i+4N] - sigma * t4; q5 = q[i+5N] - sigma * t5
        absq = sqrt(cabs(q0) * cabs(q0) + cabs(q1) * cabs(q1) + cabs(q2) * cabs(q2) +
                    2 * cabs(q3) * cabs(q3) + 2 * cabs(q4) * cabs(q4) + 2 * cabs(q5) * cabs(q5))
        denom = max(1.0f0, absq / alpha)
        q[i] = cdiv(q0, denom); q[i+N] = cdiv(q1, denom); q[i+2N] = cdiv(q2, denom)
        q[i+3N] = cdiv(q3, denom); q[i+4N] = cdiv(q4, denom); q[i+5N] = cdiv(q5, denom)
    end
    return nothing
end

@inline function k_update_s(i, s, tmp, z, N::Int32, tau::Float32)
    @inbounds begin
        divp = tmp[i] + tmp[i+N] + tmp[i+2N]
        s[i] = s[i] - tau * (z[i] + divp)
    end
    return nothing
end

@inline function k_update_w(i, w, tmp, p, N::Int32, tau::Float32)
    @inbounds begin
        d = tmp[i+3N] + tmp[i+4N] + tmp[i+5N]
        w[i] = w[i] - tau * (d - p[i])
        d = tmp[i+6N] + tmp[i+7N] + tmp[i+8N]
        w[i+N] = w[i+N] - tau * (d - p[i+N])
        d = tmp[i+9N] + tmp[i+10N] + tmp[i+11N]
        w[i+2N] = w[i+2N] - tau * (d - p[i+2N])
    end
    return nothing
end

@inline k_abs(i, o, a) = (@inbounds o[i] = cabs(a[i]); nothing)

# ---------------------------------------------------------------- host side
pf(n, f, args...) = JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0)

struct Ctx
    N::Int32; rows::Int32; cols::Int32; ndyn::Int32
    fwd::Any; fwdi::Any; bwd::Any   # cuFFT plans over dims (1, 2) of (rows, cols, ndyn)
end
seg(a, k, N) = view(a, k*N+1:(k+1)*N)
cube(a, c) = reshape(a, Int(c.rows), Int(c.cols), Int(c.ndyn))

function forward!(c::Ctx, out, inp, mask)
    if out === inp   # in-place exec (update_r)
        c.fwdi * cube(out, c)
    else
        mul!(cube(out, c), c.fwd, cube(inp, c))
    end
    pf(c.N, k_scale, out, 1.0f0 / sqrt(Float32(c.rows * c.cols)))
    pf(c.N, k_dot, out, out, mask)
end

function backward!(c::Ctx, out, inp, mask)
    tmp = similar(inp)
    copyto!(tmp, inp)
    pf(c.N, k_dot, tmp, tmp, mask)
    mul!(cube(out, c), c.bwd, cube(tmp, c))
    pf(c.N, k_scale, out, 1.0f0 / sqrt(Float32(c.rows * c.cols)))
    finalize(tmp)
end

function grad!(c::Ctx, o, a, mu, mode)
    N, rows, cols, ndyn = c.N, c.rows, c.cols, c.ndyn
    if mode == 'x'
        pf(N - rows * ndyn, k_grad_xx, o, a, rows, cols)
        pf(rows * ndyn, k_grad_xx_bound, o, rows, cols)
    elseif mode == 'y'
        pf(N - cols * ndyn, k_grad_yy, o, a, rows)
        pf(cols * ndyn, k_grad_yy_bound, o, rows)
    else
        pf(N - rows * cols, k_grad_tt, o, a, rows * cols, mu)
        pf(rows * cols, k_grad_tt_bound, o, rows * cols, ndyn)
    end
end

function grad_adj!(c::Ctx, o, a, mu, mode)
    N, rows, cols, ndyn = c.N, c.rows, c.cols, c.ndyn
    if mode == 'x'
        pf(N - 2 * rows * ndyn, k_grad_xx_adj, o, a, rows, cols)
        pf(rows * ndyn, k_grad_xx_adj_zero, o, a, rows, cols)
        pf(rows * ndyn, k_grad_xx_adj_bound, o, a, rows, cols)
    elseif mode == 'y'
        pf(N - 2 * cols * ndyn, k_grad_yy_adj, o, a, rows)
        pf(cols * ndyn, k_grad_yy_adj_zero, o, a, rows)
        pf(cols * ndyn, k_grad_yy_adj_bound, o, a, rows)
    else
        pf(N - 2 * rows * cols, k_grad_tt_adj, o, a, rows * cols, mu)
        pf(rows * cols, k_copy, o, a)
        pf(rows * cols, k_grad_tt_adj_bound, o, a, rows * cols, ndyn)
    end
end

compute_alpha(a0::Float32, a1::Float32, iter, index) =
    libm_expf(Float32(index) / Float32(iter) * libm_logf(a1) +
              (Float32(iter) - Float32(index)) / Float32(iter) * libm_logf(a0))

function compute_maxmag(d)   # cublasIcamax: first index of max |re| + |im|
    a1 = map(z -> abs(real(z)) + abs(imag(z)), d)
    _, idx = findmax(a1)
    finalize(a1)
    h = Array(view(d, idx:idx))
    return abs(real(h[1]))
end

function compute_ser(d_array, d_img, N)
    d_diff = JACC.array(Float32, N); d_tmp = JACC.array(Float32, N)
    pf(N, k_abs, d_diff, d_array)
    pf(N, k_abs, d_tmp, d_img)
    pf(N, k_add, d_diff, d_diff, d_tmp, 1.0f0, -1.0f0)
    img_norm = norm(d_tmp)
    diff_norm = norm(d_diff)
    ser = -20.0f0 * libm_log10f(diff_norm / img_norm)
    finalize(d_diff); finalize(d_tmp)
    return ser
end

function tgv_cs(d_imgl, d_imgs, h_img, h_mask, N, rows, cols, ndyn,
                alpha, beta, mu, tau, sigma, reduction, iter, verbose)
    d_img = JACC.array(h_img)
    d_mask = JACC.array(h_mask)
    img_max = compute_maxmag(d_img)
    pf(N, k_scale, d_img, 1.0f0 / img_max)
    d_imgz = JACC.array(C32, N); d_imgb = JACC.array(C32, N)

    shape = JACC.array(C32, rows, cols, ndyn)
    c = Ctx(Int32(N), Int32(rows), Int32(cols), Int32(ndyn),
            plan_fft(shape, (1, 2)), plan_fft!(shape, (1, 2)), plan_bfft(shape, (1, 2)))
    finalize(shape)

    forward!(c, d_imgb, d_img, d_mask)
    backward!(c, d_imgz, d_imgb, d_mask)

    d_w = JACC.zeros(C32, 3N); d_p = JACC.zeros(C32, 3N); d_q = JACC.zeros(C32, 6N)
    d_r = JACC.zeros(C32, N)
    d_lbar = JACC.array(C32, N); d_sbar = JACC.array(C32, N); d_wbar = JACC.array(C32, 3N)
    d_lold = JACC.array(C32, N); d_sold = JACC.array(C32, N); d_wold = JACC.array(C32, 3N)
    d_tmp = JACC.zeros(C32, 12N)

    pf(N, k_real, d_imgl, d_imgz)
    fill!(d_imgs, zero(C32))
    copyto!(d_sbar, d_imgs); copyto!(d_lbar, d_imgl); copyto!(d_wbar, d_w)

    alpha0 = sqrt(2.0f0) * alpha
    alpha1 = alpha
    alpha00 = alpha0; alpha10 = alpha1
    alpha01 = alpha0 * reduction; alpha11 = alpha1 * reduction

    T(k) = seg(d_tmp, k, N)
    W(k) = seg(d_wbar, k, N)
    P(k) = seg(d_p, k, N)
    Q(k) = seg(d_q, k, N)
    L = reshape(d_imgl, rows * cols, ndyn)

    verbose && println("Running recon ...")
    for i in 1:iter
        alpha0 = compute_alpha(alpha00, alpha01, iter, i)
        alpha1 = compute_alpha(alpha10, alpha11, iter, i)
        copyto!(d_lold, d_imgl); copyto!(d_sold, d_imgs); copyto!(d_wold, d_w)

        # update r
        tmp0 = T(0)
        pf(N, k_add, tmp0, d_lbar, d_sbar, 1.0f0, 1.0f0)
        forward!(c, tmp0, tmp0, d_mask)
        pf(N, k_update_r, d_r, tmp0, d_imgb, sigma)

        # update p
        grad!(c, T(0), d_sbar, mu, 'x')
        grad!(c, T(1), d_sbar, mu, 'y')
        grad!(c, T(2), d_sbar, mu, 't')
        pf(N, k_proj_p, d_p, d_tmp, d_wbar, Int32(N), sigma, alpha1)

        # update q
        grad_adj!(c, T(3), W(0), mu, 'x')
        grad_adj!(c, T(4), W(1), mu, 'y')
        grad_adj!(c, T(5), W(2), mu, 't')
        grad_adj!(c, T(6), W(0), mu, 'y')
        grad_adj!(c, T(7), W(1), mu, 'x')
        grad_adj!(c, T(8), W(2), mu, 'x')
        grad_adj!(c, T(9), W(0), mu, 't')
        grad_adj!(c, T(10), W(1), mu, 't')
        grad_adj!(c, T(11), W(2), mu, 'y')
        pf(N, k_proj_q, d_q, d_tmp, Int32(N), sigma, alpha0)

        # update s
        backward!(c, d_imgz, d_r, d_mask)
        grad_adj!(c, T(0), P(0), mu, 'x')
        grad_adj!(c, T(1), P(1), mu, 'y')
        grad_adj!(c, T(2), P(2), mu, 't')
        pf(N, k_update_s, d_imgs, d_tmp, d_imgz, Int32(N), tau)

        # update w
        grad!(c, T(3), Q(0), mu, 'x')
        grad!(c, T(4), Q(3), mu, 'y')
        grad!(c, T(5), Q(4), mu, 't')
        grad!(c, T(6), Q(3), mu, 'x')
        grad!(c, T(7), Q(1), mu, 'y')
        grad!(c, T(8), Q(5), mu, 't')
        grad!(c, T(9), Q(4), mu, 'x')
        grad!(c, T(10), Q(5), mu, 'y')
        grad!(c, T(11), Q(2), mu, 't')
        pf(N, k_update_w, d_w, d_tmp, d_p, Int32(N), tau)

        # update l: nuclear-norm shrinkage via SVD
        pf(N, k_add, d_imgl, d_imgl, d_imgz, 1.0f0, -1.0f0 * tau)
        U, S, Vt = LAPACK.gesvd!('S', 'S', L)      # cusolverDnCgesvd
        S .= max.(S .- beta, 0.0f0)                 # shrink
        lsvt = Vt .* S                              # cublasCdgmm (left)
        mul!(L, U, lsvt)                            # cublasCgemm
        finalize(U); finalize(S); finalize(Vt); finalize(lsvt)

        pf(N, k_add, d_sbar, d_imgs, d_sold, 2.0f0, -1.0f0)
        pf(3N, k_add, d_wbar, d_w, d_wold, 2.0f0, -1.0f0)
        pf(N, k_add, d_lbar, d_imgl, d_lold, 2.0f0, -1.0f0)
    end

    d_imgr = JACC.array(C32, N)
    pf(N, k_add, d_imgr, d_imgl, d_imgs, 1.0f0, 1.0f0)
    backward!(c, d_imgz, d_imgb, d_mask)
    ser_imgz = compute_ser(d_imgz, d_img, N)
    ser_imgr = compute_ser(d_imgr, d_img, N)
    if verbose
        @printf("The SER of zerofill: %.2f dB\n", ser_imgz)
        @printf("The SER of recon:    %.2f dB\n", ser_imgr)
    end
    for a in (d_img, d_imgb, d_imgz, d_imgr, d_mask, d_w, d_p, d_q, d_r, d_lbar, d_sbar,
              d_wbar, d_lold, d_sold, d_wold, d_tmp)
        finalize(a)
    end
end

function ra_read(path)
    open(path) do io
        hdr = Vector{UInt64}(undef, 6)
        read!(io, hdr)
        dims = Vector{UInt64}(undef, hdr[6])
        read!(io, dims)
        data = Vector{C32}(undef, hdr[5] ÷ sizeof(C32))
        read!(io, data)
        return dims, data
    end
end

function ra_write(path, data::Vector{C32}, dims)
    open(path, "w") do io
        write(io, UInt64(0x7961727261776172), UInt64(0), UInt64(4), UInt64(sizeof(C32)),
              UInt64(sizeof(data)), UInt64(length(dims)))
        write(io, collect(UInt64, dims))
        write(io, data)
    end
end

function print_usage()
    s = stderr
    println(s, "Dynamic MRI reconstruction using Primal-Dual algorithm")
    println(s, "Decomposition of second order TGV and nuclear norm")
    println(s, "Usage: runtgv [OPTION] <img.ra> <mask.ra>")
    println(s, "\t-o, --output <output.ra>\t recon output RA file")
    println(s, "\t-i, --iter n\t\t\t iteration number")
    println(s, "\t-a, --alpha n\t\t\t parameter for TGV")
    println(s, "\t-b, --beta n\t\t\t parameter for nuclear norm")
    println(s, "\t-s, --sigma n\t\t\t dual stepsize")
    println(s, "\t-t, --tau n\t\t\t primal stepsize")
    println(s, "\t-m, --mu n\t\t\t temporal stepsize")
    println(s, "\t-G, --gridsize n\t\t set GPU gridsize")
    println(s, "\t-B, --blocksize n\t\t set GPU blocksize")
    println(s, "\t-h\t\t\t\t show this help")
end

c_atoi(s) = (m = match(r"^\s*[+-]?\d+", s); m === nothing ? 0 : parse(Int, m.match))
c_atof(s) = (m = match(r"^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s); m === nothing ? 0.0 : parse(Float64, m.match))

function main(args)
    in_img = "../data/pincat.ra"; in_mask = "../data/pincat_mask.ra"; out_img = "pincat_recon.ra"
    alpha = 0.004f0; beta = 0.5f0; sigma = 0.25f0; tau = 0.25f0; mu = 1.0f0
    reduction = 0.5f0; iter = 500; gridsize = 128; blocksize = 128

    # getopt_long("i:a:b:s:t:m:o:G:B:h"); getopt moves non-options to the end
    longs = Dict("iter" => 'i', "alpha" => 'a', "beta" => 'b', "sigma" => 's', "tau" => 't',
                 "mu" => 'm', "output" => 'o', "gridsize" => 'G', "blocksize" => 'B', "help" => 'h')
    rest = String[]
    k = 1
    while k <= length(args)
        a = args[k]; k += 1
        if a == "--"
            append!(rest, args[k:end]); break
        elseif startswith(a, "--")
            name, val = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], nothing)
            c = get(longs, name, '?')
        elseif startswith(a, "-") && length(a) > 1
            c = a[2]; val = length(a) > 2 ? a[3:end] : nothing
            c in "iabstmoGBh" || (c = '?')
        else
            push!(rest, a); continue
        end
        if c != 'h' && c != '?' && val === nothing
            k <= length(args) || (print_usage(); return 1)
            val = args[k]; k += 1
        end
        if c == 'i'; iter = c_atoi(val)
        elseif c == 'a'; alpha = Float32(c_atof(val))
        elseif c == 'b'; beta = Float32(c_atof(val))
        elseif c == 's'; sigma = Float32(c_atof(val))
        elseif c == 't'; tau = Float32(c_atof(val))
        elseif c == 'm'; mu = Float32(c_atof(val)); out_img = val   # falls through to 'o' in the original
        elseif c == 'o'; out_img = val
        elseif c == 'G'; gridsize = c_atoi(val)
        elseif c == 'B'; blocksize = c_atoi(val)
        else print_usage(); return 1
        end
    end
    ra_count = 0
    for a in rest
        occursin(".ra", a) || continue
        if ra_count == 0; in_img = a; ra_count += 1
        elseif ra_count == 1; in_mask = a; ra_count += 1
        else break
        end
    end

    println("Reading input ...")
    println("Input image: ", in_img)
    println("Input mask:  ", in_mask)
    @printf("gridsize:  %d\n", gridsize)
    @printf("blocksize: %d\n", blocksize)
    @printf("alpha: %.4f\n", alpha)
    @printf("beta:  %.4f\n", beta)
    @printf("sigma: %.4f\n", sigma)
    @printf("tau:   %.4f\n", tau)
    @printf("iter:  %d\n", iter)

    dims, h_img = ra_read(in_img)
    _, h_mask = ra_read(in_mask)
    rows, cols, ndyn = Int(dims[1]), Int(dims[2]), Int(dims[3])
    N = ndyn * rows * cols
    @printf("rows = %d, cols = %d, ndyn = %d, N = %d\n", rows, cols, ndyn, N)
    println()

    d_imgl = JACC.array(C32, N); d_imgs = JACC.array(C32, N)

    # untimed JIT warm-up: one iteration, no output
    tgv_cs(d_imgl, d_imgs, h_img, h_mask, N, rows, cols, ndyn,
           alpha, beta, mu, tau, sigma, reduction, 1, false)
    JACC.synchronize()

    t = elapsed_ns() do
        tgv_cs(d_imgl, d_imgs, h_img, h_mask, N, rows, cols, ndyn,
               alpha, beta, mu, tau, sigma, reduction, iter, true)
    end
    @printf("Total execution time of tgv: %f (s)\n", Float32(t) * 1.0f-9)

    println("Saving output ...")
    println("Output: ", out_img)
    ra_write(out_img, vcat(Array(d_imgl), Array(d_imgs)), (rows, cols, ndyn, 2))
    return 0
end

exit(main(ARGS))
