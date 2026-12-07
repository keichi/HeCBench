# libor: Monte Carlo LIBOR market model path calculation and portfolio valuation (with and without Greeks).
# Ported from libor-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
# The per-thread arrays (L, L2, B, S, B_b, S_b; CUDA local memory) are global
# scratch arrays here, interleaved by path like CUDA local memory. z is the
# constant 0.3f the original stores in every z[i].
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# parameters for device execution
const BLOCK_SIZE = 64
const GRID_SIZE = 1500

# parameters for LIBOR calculation
const NN = 80
const NMAT = 40
const L2_SIZE = 3280  # NN*(NMAT+1)
const NOPT = 15
const NPATH = 96000

const ZVAL = 0.3f0  # for real application, z should be randomly generated

# element k (0-based) of the per-path array of path p (1-based)
@inline ix(k, p) = k * Int32(NPATH) + p

# __fdividef / __expf
@inline fdiv(a, b) = @fastmath a / b
@inline fexp(x) = @fastmath exp(x)

# forward path calculation storing data for subsequent reverse path calculation
@inline function path_calc_b1(L, L2, p, lambda, delta::Float32, Nmat::Int32, N::Int32)
    @inbounds for i in Int32(0):(N - Int32(1))
        L2[ix(i, p)] = L[ix(i, p)]
    end
    for n in Int32(0):(Nmat - Int32(1))
        sqez = sqrt(delta) * ZVAL
        v = 0.0f0
        @inbounds for i in (n + Int32(1)):(N - Int32(1))
            lam = lambda[i - n]
            con1 = delta * lam
            Li = L[ix(i, p)]
            v += fdiv(con1 * Li, 1.0f0 + delta * Li)
            vrat = fexp(con1 * v + lam * (sqez - 0.5f0 * con1))
            Li = Li * vrat
            L[ix(i, p)] = Li
            # store these values for reverse path
            L2[ix(i + (n + Int32(1)) * N, p)] = Li
        end
    end
end

# Monte Carlo LIBOR path calculation
@inline function path_calc(L, p, lambda, delta::Float32, Nmat::Int32, N::Int32)
    for n in Int32(0):(Nmat - Int32(1))
        sqez = sqrt(delta) * ZVAL
        v = 0.0f0
        @inbounds for i in (n + Int32(1)):(N - Int32(1))
            lam = lambda[i - n]
            con1 = delta * lam
            Li = L[ix(i, p)]
            v += fdiv(con1 * Li, 1.0f0 + delta * Li)
            vrat = fexp(con1 * v + lam * (sqez - 0.5f0 * con1))
            L[ix(i, p)] = Li * vrat
        end
    end
end

# reverse path calculation of deltas using stored data
@inline function path_calc_b2(L_b, L2, p, lambda, delta::Float32, Nmat::Int32, N::Int32)
    for n in (Nmat - Int32(1)):Int32(-1):Int32(0)
        v1 = 0.0f0
        @inbounds for i in (N - Int32(1)):Int32(-1):(n + Int32(1))
            l2n1 = L2[ix(i + (n + Int32(1)) * N, p)]
            l2n = L2[ix(i + n * N, p)]
            v1 += lambda[i - n] * l2n1 * L_b[ix(i, p)]
            faci = fdiv(delta, 1.0f0 + delta * l2n)
            L_b[ix(i, p)] = L_b[ix(i, p)] * fdiv(l2n1, l2n) + v1 * lambda[i - n] * faci * faci
        end
    end
end

# calculate the portfolio value v, and its sensitivity to L (L_b aliases L, as in the original)
# hand-coded reverse mode sensitivity; BS holds B, S, B_b, S_b (NMAT each)
@inline function portfolio_b(L, L_b, BS, p, maturities, swaprates, delta::Float32, Nmat::Int32, N::Int32, Nopt::Int32)
    B(m) = ix(m, p)
    S(m) = ix(m + Int32(NMAT), p)
    B_b(m) = ix(m + Int32(2 * NMAT), p)
    S_b(m) = ix(m + Int32(3 * NMAT), p)
    b = 1.0f0
    s = 0.0f0
    @inbounds for m in Int32(0):(N - Nmat - Int32(1))
        n = m + Nmat
        b = fdiv(b, 1.0f0 + delta * L[ix(n, p)])
        s = s + delta * b
        BS[B(m)] = b
        BS[S(m)] = s
    end

    v = 0.0f0
    @inbounds for m in Int32(0):Int32(NMAT - 1)
        BS[B_b(m)] = 0.0f0
        BS[S_b(m)] = 0.0f0
    end

    @inbounds for n in Int32(0):(Nopt - Int32(1))
        m = maturities[n + 1] - Int32(1)
        swapval = BS[B(m)] + swaprates[n + 1] * BS[S(m)] - 1.0f0
        if swapval < 0
            v += -100.0f0 * swapval
            BS[S_b(m)] += -100.0f0 * swaprates[n + 1]
            BS[B_b(m)] += -100.0f0
        end
    end

    @inbounds for m in (N - Nmat - Int32(1)):Int32(-1):Int32(0)
        n = m + Nmat
        BS[B_b(m)] += delta * BS[S_b(m)]
        L_b[ix(n, p)] = -BS[B_b(m)] * BS[B(m)] * fdiv(delta, 1.0f0 + delta * L[ix(n, p)])
        if m > 0
            BS[S_b(m - Int32(1))] += BS[S_b(m)]
            BS[B_b(m - Int32(1))] += fdiv(BS[B_b(m)], 1.0f0 + delta * L[ix(n, p)])
        end
    end

    # apply discount
    b = 1.0f0
    @inbounds for n in Int32(0):(Nmat - Int32(1))
        b = b / (1.0f0 + delta * L[ix(n, p)])
    end
    v = b * v
    @inbounds for n in Int32(0):(Nmat - Int32(1))
        L_b[ix(n, p)] = -v * delta / (1.0f0 + delta * L[ix(n, p)])
    end
    @inbounds for n in Nmat:(N - Int32(1))
        L_b[ix(n, p)] = b * L_b[ix(n, p)]
    end
    return v
end

# calculate the portfolio value v; BS holds B and S (40 each)
@inline function portfolio(L, BS, p, maturities, swaprates, delta::Float32, Nmat::Int32, N::Int32, Nopt::Int32)
    b = 1.0f0
    s = 0.0f0
    @inbounds for n in Nmat:(N - Int32(1))
        b = b / (1.0f0 + delta * L[ix(n, p)])
        s = s + delta * b
        BS[ix(n - Nmat, p)] = b
        BS[ix(n - Nmat + Int32(40), p)] = s
    end
    v = 0.0f0
    @inbounds for i in Int32(0):(Nopt - Int32(1))
        m = maturities[i + 1] - Int32(1)
        swapval = BS[ix(m, p)] + swaprates[i + 1] * BS[ix(m + Int32(40), p)] - 1.0f0
        if swapval < 0
            v += -100.0f0 * swapval
        end
    end
    # apply discount
    b = 1.0f0
    @inbounds for n in Int32(0):(Nmat - Int32(1))
        b = b / (1.0f0 + delta * L[ix(n, p)])
    end
    return b * v
end

# one work item per path (the original's 1500 x 64 threads = NPATH, one path each)
@inline function Pathcalc_Portfolio_KernelGPU(path, d_v, d_Lb, Ls, L2s, BSs, lambda, maturities, swaprates,
                                              delta::Float32, Nmat::Int32, N::Int32, Nopt::Int32)
    p = path % Int32
    # initialise the data for current thread
    @inbounds for i in Int32(0):(N - Int32(1))
        Ls[ix(i, p)] = 0.05f0
    end
    path_calc_b1(Ls, L2s, p, lambda, delta, Nmat, N)
    @inbounds d_v[path] = portfolio_b(Ls, Ls, BSs, p, maturities, swaprates, delta, Nmat, N, Nopt)
    path_calc_b2(Ls, L2s, p, lambda, delta, Nmat, N)
    @inbounds d_Lb[path] = Ls[ix(Int32(NN - 1), p)]
    return nothing
end

@inline function Pathcalc_Portfolio_KernelGPU2(path, d_v, Ls, BSs, lambda, maturities, swaprates,
                                               delta::Float32, Nmat::Int32, N::Int32, Nopt::Int32)
    p = path % Int32
    @inbounds for i in Int32(0):(N - Int32(1))
        Ls[ix(i, p)] = 0.05f0
    end
    path_calc(Ls, p, lambda, delta, Nmat, N)
    @inbounds d_v[path] = portfolio(Ls, BSs, p, maturities, swaprates, delta, Nmat, N, Nopt)
    return nothing
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    h_delta = 0.25f0
    h_N, h_Nmat, h_Nopt = Int32(NN), Int32(NMAT), Int32(NOPT)
    h_maturities = Int32[4, 4, 4, 8, 8, 8, 20, 20, 20, 28, 28, 28, 40, 40, 40]
    h_swaprates = Float32[.045, .05, .055, .045, .05, .055, .045, .05,
                          .055, .045, .05, .055, .045, .05, .055]
    h_lambda = fill(0.2f0, NN)
    ok = true

    d_maturities = JACC.array(h_maturities)
    d_swaprates = JACC.array(h_swaprates)
    d_lambda = JACC.array(h_lambda)
    d_v = JACC.zeros(Float32, NPATH)
    d_Lb = JACC.zeros(Float32, NPATH)
    d_L = JACC.zeros(Float32, NN * NPATH)
    d_L2 = JACC.zeros(Float32, L2_SIZE * NPATH)
    d_BS = JACC.zeros(Float32, 4 * NMAT * NPATH)

    # Execute GPU kernel -- no Greeks
    k2() = JACC.parallel_for(range = NPATH, f = Pathcalc_Portfolio_KernelGPU2,
        args = (d_v, d_L, d_BS, d_lambda, d_maturities, d_swaprates, h_delta, h_Nmat, h_N, h_Nopt),
        threads = BLOCK_SIZE, shmem_size = 0, sync = false)
    k2()  # JIT warm-up (idempotent)
    time = elapsed_ns() do
        for _ in 1:repeat
            k2()
        end
    end
    @printf("Average kernel execution time : %f (s)\n", (Float32(time) * 1.0f-9) / repeat)

    h_v = Array(d_v)
    v = 0.0
    for i in 1:NPATH
        v += h_v[i]
    end
    v = v / NPATH
    if abs(v - 224.323) > 1e-3
        ok = false
        @printf("Expected: 224.323 Actual %15.3f\n", v)
    end

    # Execute GPU kernel -- Greeks
    k1() = JACC.parallel_for(range = NPATH, f = Pathcalc_Portfolio_KernelGPU,
        args = (d_v, d_Lb, d_L, d_L2, d_BS, d_lambda, d_maturities, d_swaprates, h_delta, h_Nmat, h_N, h_Nopt),
        threads = BLOCK_SIZE, shmem_size = 0, sync = false)
    k1()  # JIT warm-up (idempotent)
    time = elapsed_ns() do
        for _ in 1:repeat
            k1()
        end
    end
    @printf("Average kernel execution time : %f (s)\n", (Float32(time) * 1.0f-9) / repeat)

    h_v = Array(d_v)
    h_Lb = Array(d_Lb)
    v = 0.0
    for i in 1:NPATH
        v += h_v[i]
    end
    v = v / NPATH
    Lb = 0.0
    for i in 1:NPATH
        Lb += h_Lb[i]
    end
    Lb = Lb / NPATH

    if abs(v - 224.323) > 1e-3
        ok = false
        @printf("Expected: 224.323 Actual %15.3f\n", v)
    end
    if abs(Lb - 21.348) > 1e-3
        ok = false
        @printf("Expected:  21.348 Actual %15.3f\n", Lb)
    end

    @printf("%s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
