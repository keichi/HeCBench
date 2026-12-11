import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# `2i32` is an Int32 literal (the generated kernels keep C's int index math).
struct I32Lit end
Base.:*(n::Int, ::I32Lit) = Int32(n)
const i32 = I32Lit()

# curvilinear4sg.h
const i6 = Float64(1.0 / 6)
const tf = Float64(0.75)
const c1 = Float64(2.0 / 3)
const c2 = Float64(-1.0 / 12)

include(joinpath(@__DIR__, "kernels.jl"))

# Sarray: only the extents are needed (m_nc, m_ni, m_nj, m_nk).
struct Sarray
    nc::Int
    ni::Int
    nj::Int
    nk::Int
end
npts(s::Sarray) = s.nc * s.ni * s.nj * s.nk

function init(s::Sarray)
    dx = 0.001
    nc = s.nc
    offi = nc
    offj = nc * s.ni
    offk = nc * s.ni * s.nj
    data = Vector{Float64}(undef, npts(s))
    Threads.@threads for k in 0:s.nk-1
        for j in 0:s.nj-1, i in 0:s.ni-1, c in 0:nc-1
            indx = c + i * offi + j * offj + k * offk
            x = i * dx
            y = j * dx
            z = k * dx
            data[indx+1] = sin(x) * sin(y) * sin(z)
        end
    end
    return data
end

function norm(data)
    ret = 0.0
    for v in data
        ret += v * v
    end
    return ret
end

# Range<N>: [start, end); `invalid` when it holds no block.
struct Rng
    start::Int32
    stop::Int32
end
Rng(a, b) = Rng(Int32(a), Int32(b))
count(r::Rng) = max(r.stop - r.start, 0)

function launch(f, I, J, K, tpb, args)
    n = count(I) * count(J) * count(K)
    n == 0 && return
    JACC.parallel_for(range = n, f = f,
                      args = (I.start, I.stop, J.start, J.stop, K.start, K.stop, args...),
                      threads = tpb, shmem_size = 0, sync = false)
end

function curvilinear4sg_ci(ifirst, ilast, jfirst, jlast, kfirst, klast,
                           d_u, d_mu, d_lambda, d_met, d_jac, d_lu, onesided,
                           d_acof, d_bope, d_ghcof, d_acof_no_gp, d_ghcof_no_gp,
                           d_strx, d_stry, nk, op)
    a1 = 0.0
    sgn = 1.0
    if op == '='
        a1 = 0.0; sgn = 1.0
    elseif op == '+'
        a1 = 1.0; sgn = 1.0
    elseif op == '-'
        a1 = 1.0; sgn = -1.0
    end

    kstart = kfirst + 2
    kend = klast - 2
    if onesided[6] == 1
        kend = nk - 6
    end
    bnd = (ifirst, ilast, jfirst, jlast, kfirst, klast)
    arrs = (d_u, d_mu, d_lambda, d_met, d_jac, d_lu,
            d_acof, d_bope, d_ghcof, d_acof_no_gp, d_ghcof_no_gp, d_strx, d_stry)

    if onesided[5] == 1
        kstart = 7
        launch(kernel1, Rng(ifirst + 2, ilast - 1), Rng(jfirst + 2, jlast - 1),
               Rng(1, 6 + 1), 16 * 4 * 3, (bnd..., a1, sgn, arrs...))
    end

    I = Rng(ifirst + 2, ilast - 1)
    J = Rng(jfirst + 2, jlast - 1)
    K = Rng(kstart, kend + 1)
    launch(kernel2, I, J, K, 64 * 2 * 2, (bnd..., a1, sgn, arrs...))
    launch(kernel3, I, J, K, 64 * 2 * 2, (bnd..., a1, sgn, arrs...))
    launch(kernel4, I, J, K, 64 * 2 * 2, (bnd..., a1, sgn, arrs...))

    if onesided[6] == 1
        launch(kernel5, Rng(ifirst + 2, ilast - 1), Rng(jfirst + 2, jlast - 1),
               Rng(nk - 5, nk + 1), 16 * 4 * 4, (bnd..., nk, a1, sgn, arrs...))
    end
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <path to file> <repeat>")
        exit(1)
    end
    if !isfile(args[1])
        println(stderr, "Error: failed to open input file ", args[1])
        exit(1)
    end
    repeat = something(tryparse(Int, args[2]), 0)

    arrays = Vector{Dict{String,Sarray}}()
    onesided = Vector{Vector{Int32}}()
    N = 16
    println("Reading from file ", args[1])
    lc = 0
    for line in eachline(args[1])
        tok = split(line)
        if lc % N == 0
            v = length(tok) >= 14 ? tryparse.(Int32, tok[1:14]) : nothing
            if v === nothing || any(isnothing, v)
                println(stderr, "Error reading data on line ", lc + 1)
                exit(1)
            end
            push!(onesided, v)
            push!(arrays, Dict{String,Sarray}())
        else
            v = length(tok) >= 18 ? tryparse.(Int, tok[2:18]) : nothing
            if v === nothing || any(isnothing, v)
                println(stderr, "Error reading Sarray data on line ", lc + 1)
                exit(1)
            end
            arrays[lc÷N+1][tok[1]] = Sarray(v[2], v[3], v[4], v[5])
        end
        lc += 1
    end
    if lc % N != 0
        println(stderr, "Error: truncated dataset in ", args[1], " at line ", lc + 1)
        exit(1)
    end
    ndata = length(onesided)
    if ndata == 0
        println(stderr, "Error: no input datasets in ", args[1])
        exit(1)
    end

    size = 6 + 384 + 24 + 48 + 6 + 384 + 6 + 6
    cof = [i / 1000.0 for i in 0:size-1]
    # Offsets of d_sbop, d_acof, d_bope, ... in the original's d_cof_ptr.
    seg(off, n) = JACC.array(cof[off+1:off+n])
    d_bope = seg(6 + 384 + 24, 48)
    d_acof_no_gp = seg(6 + 384 + 24 + 48 + 6, 384)
    d_ghcof_no_gp = seg(6 + 384 + 24 + 48 + 6 + 384, 6)

    exact_norm = (2.2502232733796421194, 202.0512747393526638)
    nref = length(exact_norm)

    for i in 1:ndata
        optr = onesided[i]
        a = arrays[i]
        d_alpha = JACC.array(init(a["a_AlphaVE_0"]))
        d_mua = JACC.array(init(a["mMuVE_0"]))
        d_lambdaa = JACC.array(init(a["mLambdaVE_0"]))
        d_met = JACC.array(init(a["mMetric"]))
        d_jac = JACC.array(init(a["mJ"]))
        uacc = init(a["a_Uacc"])
        d_uacc = JACC.array(Float64, length(uacc))

        nkg = optr[13]
        op = '-'
        nx = optr[8] - optr[7] + 1
        sg_str_size = optr[8] - optr[7] + optr[10] - optr[9] + 2
        sg_str = [n / 1000.0 for n in 0:sg_str_size-1]
        d_sg_str_x = JACC.array(sg_str[1:nx])
        d_sg_str_y = JACC.array(sg_str[nx+1:end])

        call() = curvilinear4sg_ci(optr[7], optr[8], optr[9], optr[10], optr[11], optr[12],
            d_alpha, d_mua, d_lambdaa, d_met, d_jac, d_uacc, optr,
            d_acof_no_gp, d_bope, d_ghcof_no_gp, d_acof_no_gp, d_ghcof_no_gp,
            d_sg_str_x, d_sg_str_y, nkg, op)

        # JIT warm-up; the loop resets d_uacc before each call.
        copyto!(d_uacc, uacc)
        call()
        JACC.synchronize()

        time = 0.0
        for p in 1:repeat
            copyto!(d_uacc, uacc)
            time += elapsed_ns(call)
        end

        @printf("\nAverage execution time of sw4ck kernels: %g milliseconds\n\n",
                (time * Float64(1.0f-6)) / repeat)

        copyto!(uacc, d_uacc)
        nrm = norm(uacc)
        if i <= nref
            err = (nrm - exact_norm[i]) / exact_norm[i] * 100
            @printf("Error = %g %%\n", err)
        else
            @printf("Norm = %.17g\n", nrm)
        end

        foreach(finalize, (d_alpha, d_mua, d_lambdaa, d_met, d_jac, d_uacc,
                           d_sg_str_x, d_sg_str_y))
    end
end

main(ARGS)
