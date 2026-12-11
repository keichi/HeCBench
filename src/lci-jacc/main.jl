# lci: right-hand side of a Legendre-coefficient expansion ODE (one kernel per time step).
# Ported from lci-cuda. Usage: julia --project=../jacc-common main.jl
# DUMP=yes writes output.csv as the original's -DDUMP build.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const one_over_theta0 = 5.0 / (2.0 * pi^4.0)
const kappa = pi^2.0 / 3.0 - 2 * 1.2020569031595942

# there are some limitation on L_max (factorials in the tables); thus L_max < 85
const L_max = Int32(64)

const t_init = 0.1
const t_final = 200.0

# fact_table and double_fact_table, read from the original's tables.h
function read_table(name)
    src = read(joinpath(@__DIR__, "..", "lci-cuda", "tables.h"), String)
    body = match(Regex("\\b" * name * "\\[\\] = \\{(.*?)\\};", "s"), src)[1]
    return [parse(Float64, m.match) for m in eachmatch(r"[0-9][0-9.eE+-]*", body)]
end

@inline B(l) = 2.0 * (14.0 * l * l + 7.0 * l - 2.0) / (4.0 * l - 1.0) / (4.0 * l + 3.0)
@inline U(l) = -(2.0 * l - 1) * (2.0 * l + 1) * (2.0 * l + 2) / (4.0 * l + 3) / (4.0 * l + 5)
@inline C(l) = (2.0 * l - 1) * 2.0 * l * (2.0 * l + 2) / (4.0 * l - 3.0) / (4.0 * l - 1.0)

@inline function alpha(l, dft, ft)
    l < 0 && return 0.0
    l == 0 && return 1.0
    return @inbounds dft[2 * l - 1 + 1] / ft[l + 1]
end

@inline Omega(l, m, n, dft, ft) =
    alpha(m - n + l, dft, ft) * alpha(m + n - l, dft, ft) * alpha(n - m + l, dft, ft) /
    alpha(m + n + l, dft, ft) * (4 * l + 1) / (2.0 * (n + m + l) + 1)

@inline function Sum_Omega(l, c, dft, ft)
    sum = 0.0
    for m in Int32(1):L_max-Int32(1)
        for n in Int32(1):L_max-Int32(1)
            if abs(m - n) < l + 1
                sum += @inbounds Omega(l, m, n, dft, ft) * c[m+1] * c[n+1]
            end
        end
    end
    return sum
end

@inline function Sum_NL(l, c)
    sum = 0.0
    for n in Int32(1):L_max-Int32(1)
        sum += @inbounds c[n+1]^2.0 / (4.0 * n + 1.0)
    end
    return @inbounds sum * (2 * l - 1) * (l + 1) * c[l+1] / 3.0
end

@inline function RHS_f(i, t::Float64, c, RHS, dft, ft)
    l = (i - 1) % Int32
    @inbounds T = c[1]
    if l == 0
        @inbounds RHS[1] = -T / 3.0 / t * (1.0 + 0.1 * c[2])
    elseif l < L_max
        B_bar = B(l) - 4.0 / 3.0
        if l > 1
            LHS_119 = @inbounds 1.0 / t * (U(l) * c[l+2] + (B_bar - 2.0 / 15.0 * c[2]) + C(l) * c[l])
        else
            LHS_119 = @inbounds 1.0 / t * (U(Int32(1)) * c[3] + (B_bar - 2.0 / 15.0 * c[2]) + C(Int32(1)))
        end

        Sum1 = Sum_Omega(l, c, dft, ft)
        Sum2 = Sum_NL(l, c)

        RHS_119 = @inbounds -T * one_over_theta0 * (
            (kappa + pi * pi * l * (2 * l + 1) / 3.0) * c[l+1] +
            kappa * Sum1 + kappa * Sum2)

        @inbounds RHS[l+1] = -LHS_119 + RHS_119
    end
    return nothing
end

# std::uniform_real_distribution<double>(a, b) with std::mt19937:
# generate_canonical<double, 53> takes two 32-bit draws
function uniform_double(g::MT19937, a::Float64, b::Float64)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return (b - a) * u + a
end

function initial(c, seed)
    gen = MT19937(seed)
    for l in 1:L_max-1
        c[l+1] = uniform_double(gen, -6.0, 6.0)
    end
    c[1] = uniform_double(gen, 0.1, 0.9)  # random temperature
    c[L_max+1] = 0.0  # truncation; do not modify
end

function dump(out, c, t)
    @printf(out, "%.5e ", t)
    L = (L_max > 4) ? 4 : L_max  # print a subset
    for l in 1:L
        @printf(out, "%.5e ", c[l])
    end
    @printf(out, "\n")
    flush(out)
end

function main()
    dodump = get(ENV, "DUMP", "") == "yes"
    outdata = dodump ? open("output.csv", "w") : nothing

    tmin = t_init
    tmax = t_final
    delta_t = 0.1

    dimension = L_max
    seed = dimension
    size = dimension + 1

    c = Vector{Float64}(undef, size)
    n = Vector{Float64}(undef, size)

    initial(c, seed)
    dodump && dump(outdata, c, tmin)

    # The kernel reads alpha(l) for l up to 3 * (L_max - 1), past the end of both
    # tables (undefined behaviour in the original); pad them with zeros.
    ft = read_table("fact_table")
    dft = read_table("double_fact_table")
    d_ft = JACC.array(vcat(ft, zeros(max(0, 3 * Int(L_max - 1) + 1 - length(ft)))))
    d_dft = JACC.array(vcat(dft, zeros(max(0, 6 * Int(L_max - 1) - length(dft)))))

    d_c = JACC.array(Float64, size)
    d_n = JACC.array(Float64, size)

    # JIT warm-up (untimed)
    copyto!(d_c, c)
    JACC.parallel_for(range = Int(L_max), f = RHS_f, args = (tmin + delta_t, d_c, d_n, d_dft, d_ft), shmem_size = 0)

    total_time = 0.0f0
    t_next = tmin + delta_t
    while t_next <= tmax
        copyto!(d_c, c)

        tn = t_next  # not reassigned, so the closure does not box it
        time = elapsed_ns() do
            JACC.parallel_for(range = Int(L_max), f = RHS_f, args = (tn, d_c, d_n, d_dft, d_ft),
                sync = false, shmem_size = 0)
        end
        total_time += Float32(time)

        if dodump
            copyto!(n, d_n)
            dump(outdata, n, t_next)
        end
        seed += 1
        initial(c, seed)
        t_next += delta_t
    end
    @printf("Total kernel execution time %f (s)\n", total_time * 1.0f-9)

    dodump && close(outdata)
    return 0
end

exit(main())
