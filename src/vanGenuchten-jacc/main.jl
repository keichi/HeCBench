# vanGenuchten: van Genuchten soil moisture / hydraulic conductivity model per cell.
# Ported from vanGenuchten-omp. Usage: julia --project=../jacc-common main.jl <dimX> <dimY> <dimZ> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const alpha = 0.02
const theta_S = 0.45
const theta_R = 0.1
const n = 1.8

@inline function vg_kernel(i, Ksat, psi, C, theta, K)
    lambda = n - 1.0
    m = lambda / n

    # Compute the volumetric moisture content [eqn 21]
    @inbounds _psi = psi[i] * 100.0
    if _psi < 0.0
        _theta = (theta_S - theta_R) / (1.0 + (alpha * (-_psi))^n)^m + theta_R
    else
        _theta = theta_S
    end
    @inbounds theta[i] = _theta

    # Compute the effective saturation [eqn 2]
    Se = (_theta - theta_R) / (theta_S - theta_R)

    # Compute the hydraulic conductivity [eqn 8]
    t = 1.0 - (1.0 - Se^(1.0 / m))^m
    @inbounds K[i] = Ksat[i] * sqrt(Se) * t * t
    # Specific moisture storage derivative of eqn (21), C = d(theta)/dh in [1/m].
    if _psi < 0.0
        @inbounds C[i] = 100.0 * alpha * n * (1.0 / n - 1.0) * (alpha * abs(_psi))^(n - 1.0) *
                         (theta_R - theta_S) * ((alpha * abs(_psi))^n + 1.0)^(1.0 / n - 2.0)
    else
        @inbounds C[i] = 0.0
    end
    return nothing
end

function reference!(Ksat, psi, C, theta, K, size)
    for i in 1:size
        lambda = n - 1.0
        m = lambda / n

        _psi = psi[i] * 100
        if _psi < 0
            _theta = (theta_S - theta_R) / (1.0 + (alpha * (-_psi))^n)^m + theta_R
        else
            _theta = theta_S
        end
        theta[i] = _theta

        Se = (_theta - theta_R) / (theta_S - theta_R)

        K[i] = Ksat[i] * sqrt(Se) * (1.0 - (1.0 - Se^(1.0 / m))^m) * (1.0 - (1.0 - Se^(1.0 / m))^m)

        if _psi < 0
            C[i] = 100 * alpha * n * (1.0 / n - 1.0) * (alpha * abs(_psi))^(n - 1) *
                   (theta_R - theta_S) * ((alpha * abs(_psi))^n + 1)^(1.0 / n - 2.0)
        else
            C[i] = 0.0
        end
    end
end

function main(args)
    if length(args) != 4
        println("Usage: ./main.jl <dimX> <dimY> <dimZ> <repeat>")
        exit(1)
    end
    dimX, dimY, dimZ, repeat = parse.(Int32, args)
    size = Int(dimX * dimY * dimZ)

    # arbitrary numbers
    Ksat = Vector{Float64}(undef, size)
    psi = Vector{Float64}(undef, size)
    for i in 0:(size - 1)
        Ksat[i + 1] = 1e-6 + (1.0 - 1e-6) * i / size
        psi[i + 1] = -100.0 + 101.0 * i / size
    end

    # for verification
    C_ref = Vector{Float64}(undef, size)
    theta_ref = similar(C_ref)
    K_ref = similar(C_ref)
    reference!(Ksat, psi, C_ref, theta_ref, K_ref, size)

    d_Ksat = JACC.array(Ksat)
    d_psi = JACC.array(psi)
    d_C = JACC.zeros(Float64, size)
    d_theta = JACC.zeros(Float64, size)
    d_K = JACC.zeros(Float64, size)
    kargs = (d_Ksat, d_psi, d_C, d_theta, d_K)

    JACC.parallel_for(range = size, f = vg_kernel, args = kargs, shmem_size = 0)  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = size, f = vg_kernel, args = kargs, sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

    C, theta, K = Array(d_C), Array(d_theta), Array(d_K)
    ok = true
    for i in 1:size
        if abs(C[i] - C_ref[i]) > 1e-3 || abs(theta[i] - theta_ref[i]) > 1e-3 || abs(K[i] - K_ref[i]) > 1e-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
