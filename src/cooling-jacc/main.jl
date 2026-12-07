# cooling: primordial hydrogen/helium cooling curve (Katz et al. 1996), double precision.
# Ported from cooling-omp. Usage: julia --project=../jacc-common main.jl <number of points> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Real_ = Float64

# Half of the temperatures are negative: C's sqrt/pow/log return NaN there,
# Julia's throw a DomainError. These return NaN like C (exponents are never integers).
@inline csqrt(x) = x < 0 ? NaN : sqrt(x)
@inline cpow(x, y) = x < 0 ? NaN : x^y
@inline clog(x) = x < 0 ? NaN : log(x)

# set heat_flag to 1 for photoionization & heating
@inline function primordial_cool(n::Real_, T::Real_, heat_flag::Int32)
    Y = 0.24  # helium abundance by mass
    y = Y / (4 - 4 * Y)

    # set the hydrogen number density
    n_h = n

    # calculate the recombination and collisional ionization rates
    # (Table 2 from Katz 1996)
    alpha_hp   = (8.4e-11) * (1.0 / csqrt(T)) * cpow((T / 1e3), (-0.2)) * (1.0 / (1.0 + cpow((T / 1e6), (0.7))))
    alpha_hep  = (1.5e-10) * (cpow(T, (-0.6353)))
    alpha_d    = (1.9e-3) * (cpow(T, (-1.5))) * exp(-470000.0 / T) * (1.0 + 0.3 * exp(-94000.0 / T))
    alpha_hepp = (3.36e-10) * (1.0 / csqrt(T)) * cpow((T / 1e3), (-0.2)) * (1.0 / (1.0 + cpow((T / 1e6), (0.7))))
    gamma_eh0  = (5.85e-11) * csqrt(T) * exp(-157809.1 / T) * (1.0 / (1.0 + csqrt(T / 1e5)))
    gamma_ehe0 = (2.38e-11) * csqrt(T) * exp(-285335.4 / T) * (1.0 / (1.0 + csqrt(T / 1e5)))
    gamma_ehep = (5.68e-12) * csqrt(T) * exp(-631515.0 / T) * (1.0 / (1.0 + csqrt(T / 1e5)))
    # externally evaluated integrals for photoionization rates
    # assumed J(nu) = 10^-22 (nu_L/nu)
    gamma_lh0 = 3.19851e-13
    gamma_lhe0 = 3.13029e-13
    gamma_lhep = 2.00541e-14
    # externally evaluated integrals for heating rates
    e_h0 = 2.4796e-24
    e_he0 = 6.86167e-24
    e_hep = 6.21868e-25

    # assuming no photoionization, solve equations for number density of
    # each species
    n_e = n_h  # as a first guess, use the hydrogen number density
    n_iter = Int32(20)
    tol = 1.0e-6
    n_h0 = n_hp = n_hep = n_he0 = n_hepp = 0.0
    if heat_flag != 0
        i = Int32(0)
        while i < n_iter
            n_e_old = n_e
            n_h0   = n_h * alpha_hp / (alpha_hp + gamma_eh0 + gamma_lh0 / n_e)
            n_hp   = n_h - n_h0
            n_hep  = y * n_h / (1.0 + (alpha_hep + alpha_d) / (gamma_ehe0 + gamma_lhe0 / n_e) + (gamma_ehep + gamma_lhep / n_e) / alpha_hepp)
            n_he0  = n_hep * (alpha_hep + alpha_d) / (gamma_ehe0 + gamma_lhe0 / n_e)
            n_hepp = n_hep * (gamma_ehep + gamma_lhep / n_e) / alpha_hepp
            n_e    = n_hp + n_hep + 2 * n_hepp
            diff = abs(n_e_old - n_e)
            diff < tol && break
            i += Int32(1)
        end
    else
        n_h0   = n_h * alpha_hp / (alpha_hp + gamma_eh0)
        n_hp   = n_h - n_h0
        n_hep  = y * n_h / (1.0 + (alpha_hep + alpha_d) / (gamma_ehe0) + (gamma_ehep) / alpha_hepp)
        n_he0  = n_hep * (alpha_hep + alpha_d) / (gamma_ehe0)
        n_hepp = n_hep * (gamma_ehep) / alpha_hepp
        n_e    = n_hp + n_hep + 2 * n_hepp
    end

    # using number densities, calculate cooling rates for
    # various processes (Table 1 from Katz 1996)
    le_h0 = (7.50e-19) * exp(-118348.0 / T) * (1.0 / (1.0 + csqrt(T / 1e5))) * n_e * n_h0
    le_hep = (5.54e-17) * cpow(T, (-0.397)) * exp(-473638.0 / T) * (1.0 / (1.0 + csqrt(T / 1e5))) * n_e * n_hep
    li_h0 = (1.27e-21) * csqrt(T) * exp(-157809.1 / T) * (1.0 / (1.0 + csqrt(T / 1e5))) * n_e * n_h0
    li_he0 = (9.38e-22) * csqrt(T) * exp(-285335.4 / T) * (1.0 / (1.0 + csqrt(T / 1e5))) * n_e * n_he0
    li_hep = (4.95e-22) * csqrt(T) * exp(-631515.0 / T) * (1.0 / (1.0 + csqrt(T / 1e5))) * n_e * n_hep
    lr_hp = (8.70e-27) * csqrt(T) * cpow((T / 1e3), (-0.2)) * (1.0 / (1.0 + cpow((T / 1e6), (0.7)))) * n_e * n_hp
    lr_hep = (1.55e-26) * cpow(T, (0.3647)) * n_e * n_hep
    lr_hepp = (3.48e-26) * csqrt(T) * cpow((T / 1e3), (-0.2)) * (1.0 / (1.0 + cpow((T / 1e6), (0.7)))) * n_e * n_hepp
    ld_hep = (1.24e-13) * cpow(T, (-1.5)) * exp(-470000.0 / T) * (1.0 + 0.3 * exp(-94000.0 / T)) * n_e * n_hep
    g_ff = 1.1 + 0.34 * exp(-(5.5 - clog(T)) * (5.5 - clog(T)) / 3.0)  # Gaunt factor
    l_ff = (1.42e-27) * g_ff * csqrt(T) * (n_hp + n_hep + 4 * n_hepp) * n_e

    # calculate total cooling rate (erg s^-1 cm^-3)
    cool = le_h0 + le_hep + li_h0 + li_he0 + li_hep + lr_hp + lr_hep + lr_hepp + ld_hep + l_ff

    # calculate total photoionization heating rate
    H = 0.0
    if heat_flag != 0
        H = n_h0 * e_h0 + n_he0 * e_he0 + n_hep * e_hep
    end

    cool -= H
    return cool
end

@inline function cool_kernel(i, n, T, r, heat_flag)
    @inbounds r[i] = primordial_cool(n, T[i], heat_flag)
    return nothing
end

cool!(num, n, d_T, d_r, heat_flag; sync = false) =
    JACC.parallel_for(range = num, f = cool_kernel, args = (n, d_T, d_r, heat_flag),
                      threads = 256, shmem_size = 0, sync = sync)

function reference(num, n, T, r, heat_flag)
    for i in 1:num
        r[i] = primordial_cool(n, T[i], heat_flag)
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <number of points> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    num = parse(Int32, args[1])
    repeat = parse(Int, args[2])

    n = 0.0899  # density

    T = Vector{Real_}(undef, num)
    for i in 0:(num - 1)
        T[i + 1] = -275.0 + Int32(i) * Int32(275) * 2.0 / num
    end

    h_r = Vector{Real_}(undef, num)
    d_T = JACC.array(T)
    d_r = JACC.zeros(Real_, Int(num))

    # warmup
    for _ in 1:repeat
        cool!(Int(num), n, d_T, d_r, Int32(1))
    end

    t = elapsed_ns() do
        for _ in 1:repeat
            cool!(Int(num), n, d_T, d_r, Int32(1))
        end
    end
    @printf("Average kernel execution time %f (ms)\n", (t * 1.0f-6) / repeat)

    r = Array(d_r)

    # verify
    reference(Int(num), n, T, h_r, Int32(1))

    error = false
    for i in 1:num
        if abs(r[i] - h_r[i]) > 1e-3
            error = true
            break
        end
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
