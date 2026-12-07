# cobahh: COBAHH neuron group state update (Brian2-generated kernel).
# Ported from cobahh-omp (same as cobahh-cuda). Usage: julia --project=../jacc-common main.jl <neurons> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline _timestep(t::Float32, dt::Float32) = unsafe_trunc(Int32, (t + 1.0f-3 * dt) / dt)

const _lio_2 = 9.939082f0
const _lio_3 = -55.555556f0
const _lio_4 = 0.00001f0
const _lio_5 = -200.0f0
const _lio_6 = -0.02016f0
const _lio_7 = -0.000001f0
const _lio_8 = 0.0f0
const _lio_9 = -250.0f0
const _lio_10 = 0.00416f0
const _lio_11 = 0.02016f0
const _lio_12 = -0.01764f0
const _lio_13 = -0.000001f0
const _lio_14 = 0.000099f0
const _lio_15 = 200.0f0
const _lio_16 = 0.0112f0
const _lio_17 = -0.002016f0
const _lio_18 = 0.0f0
const _lio_19 = 0.00048f0
const _lio_20 = 0.002016f0
const _lio_21 = 132.901474f0
const _lio_22 = -25.0f0
const _lio_24 = -3.0f0
const _lio_25 = -2700.0f0
const _lio_26 = 5000.0f0
const _lio_27 = 0.0f0
const _lio_28 = -400000000.0f0
const _lio_29 = -50.0f0
const _lio_30 = -30000.0f0
const _lio_31 = 100000.0f0
const _lio_32 = 5000000000.0f0

# One neuron (1-based _idx); shared by the device kernel and the CPU reference.
@inline function cobahh_point(_idx, d_h, d_m, d_n, d_ge, d_v, d_gi, d_lastspike, d_not_refractory,
                              dt::Float32, t::Float32, _lio_1::Int32, _lio_23::Float32, _lio_33::Float32)
    @inbounds begin
        h = d_h[_idx]
        m = d_m[_idx]
        n = d_n[_idx]
        ge = d_ge[_idx]
        v = d_v[_idx]
        lastspike = d_lastspike[_idx]
        gi = d_gi[_idx]
    end
    not_refractory = _timestep(t - lastspike, dt) >= _lio_1
    _BA_h = (_lio_2 * exp(_lio_3 * v))/(((-4.0f0)/(0.001f0 + (_lio_4 * exp(_lio_5 * v)))) - (_lio_2 * exp(_lio_3 * v)))
    _h = (- _BA_h) + ((_BA_h + h) * exp(dt * (((-4.0f0)/(0.001f0 + (_lio_4 * exp(_lio_5 * v)))) - (_lio_2 * exp(_lio_3 * v)))))
    _BA_m = (((_lio_6/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))) + (_lio_10/(_lio_7 + (_lio_8 * exp(_lio_9 * v))))) - ((0.32f0 * v)/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))))/(((((_lio_11/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))) + ((0.32f0 * v)/(_lio_7 + (_lio_8 * exp(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))) + ((0.28f0 * v)/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))))
    _m = (- _BA_m) + ((_BA_m + m) * exp(dt * (((((_lio_11/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))) + ((0.32f0 * v)/(_lio_7 + (_lio_8 * exp(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * exp(_lio_9 * v)))) + ((0.28f0 * v)/(_lio_13 + (_lio_14 * exp(_lio_15 * v))))))))
    _BA_n = (((_lio_17/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))) + (_lio_19/(_lio_7 + (_lio_18 * exp(_lio_5 * v))))) - ((0.032f0 * v)/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))))/(((_lio_20/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))) + ((0.032f0 * v)/(_lio_7 + (_lio_18 * exp(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))) + (_lio_21 * exp(_lio_22 * v))))
    _n = (- _BA_n) + ((_BA_n + n) * exp(dt * (((_lio_20/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))) + ((0.032f0 * v)/(_lio_7 + (_lio_18 * exp(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * exp(_lio_5 * v)))) + (_lio_21 * exp(_lio_22 * v))))))
    _ge = _lio_23 * ge
    _BA_v = (_lio_24 + ((((_lio_25 * (n*n*n*n)) + (_lio_26 * (h * (m*m*m)))) + (_lio_27 * ge)) + (_lio_28 * gi)))/((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)))
    _v = (- _BA_v) + ((_BA_v + v) * exp(dt * ((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)))))
    _gi = _lio_33 * gi

    @inbounds begin
        d_h[_idx] = _h
        d_m[_idx] = _m
        d_n[_idx] = _n
        d_ge[_idx] = _ge
        d_v[_idx] = _v
        d_gi[_idx] = _gi
        d_not_refractory[_idx] = not_refractory
    end
    return nothing
end

lio(dt::Float32) = (_timestep(Float32(0.003), dt), exp(-2000.0f0 * dt), exp(-100.0f0 * dt))

function neurongroup_stateupdater_host(ge, gi, h, m, n, v, lastspike, dt, t, not_refract, N, iteration)
    _lio_1, _lio_23, _lio_33 = lio(dt)
    for _ in 1:iteration
        for _idx in 1:N
            cobahh_point(_idx, h, m, n, ge, v, gi, lastspike, not_refract, dt, t, _lio_1, _lio_23, _lio_33)
        end
    end
end

function neurongroup_stateupdater(ge, gi, h, m, n, v, lastspike, dt, t, not_refract, N, iteration)
    _lio_1, _lio_23, _lio_33 = lio(dt)
    d = JACC.array.((h, m, n, ge, v, gi, lastspike))
    d_not_refractory = JACC.zeros(Int8, N)
    args = (d..., d_not_refractory, dt, t, _lio_1, _lio_23, _lio_33)

    # JIT warm-up on one-element scratch arrays (the update is applied in place)
    s = ntuple(_ -> JACC.zeros(Float32, 1), 7)
    JACC.parallel_for(range = 1, f = cobahh_point, args = (s..., JACC.zeros(Int8, 1), args[9:end]...),
                      shmem_size = 0)

    time = elapsed_ns() do
        for _ in 1:iteration
            JACC.parallel_for(range = N, f = cobahh_point, args = args, threads = 256, shmem_size = 0, sync = false)
        end
    end
    @printf("Average kernel execution time %f (us)\n", Float32(time * 1.0f-3) / iteration)

    for (dst, src) in zip((h, m, n, ge, v, gi), d)
        copyto!(dst, Array(src))
    end
    copyto!(not_refract, Array(d_not_refractory))
end

function main(args)
    if length(args) != 2
        @printf("Usage: main.jl <neurons> <repeat>\n")
        exit(1)
    end
    N = parse(Int, args[1])
    iteration = parse(Int, args[2])
    g = CRand(2)

    # element 0 is never initialized in the original; zeros here
    h_ge, h_gi, h_h, h_m, h_n, h_v, h_lastspike = ntuple(_ -> zeros(Float32, N), 7)
    h_not_refract = zeros(Int8, N)

    @printf("initializing ... ")
    for i in 2:N
        h_ge[i] = Float32(0.15f0 + ((crand(g) % 2 == 0) ? 0.1 : -0.1))
        h_gi[i] = Float32(0.25f0 + ((crand(g) % 2 == 0) ? 0.2 : -0.2))
        h_h[i] = Float32(0.35f0 + ((crand(g) % 2 == 0) ? 0.3 : -0.3))
        h_m[i] = Float32(0.45f0 + ((crand(g) % 2 == 0) ? 0.4 : -0.4))
        h_n[i] = Float32(0.55f0 + ((crand(g) % 2 == 0) ? 0.5 : -0.5))
        h_v[i] = Float32(0.65f0 + ((crand(g) % 2 == 0) ? 0.6 : -0.6))
        h_lastspike[i] = 1.0f0 / Float32(crand(g) % 1000 + 1)
    end
    ge, gi, h, m, n, v, lastspike = copy.((h_ge, h_gi, h_h, h_m, h_n, h_v, h_lastspike))
    not_refract = zeros(Int8, N)
    dt = Float32(0.0001)
    t = Float32(0.01)
    @printf("done.\n")

    neurongroup_stateupdater_host(h_ge, h_gi, h_h, h_m, h_n, h_v, h_lastspike, dt, t, h_not_refract, N, iteration)
    neurongroup_stateupdater(ge, gi, h, m, n, v, lastspike, dt, t, not_refract, N, iteration)

    rsme = 0.0
    for i in 1:N
        rsme += (ge[i]-h_ge[i])*(ge[i]-h_ge[i])
        rsme += (gi[i]-h_gi[i])*(gi[i]-h_gi[i])
        rsme += (h[i]-h_h[i])*(h[i]-h_h[i])
        rsme += (m[i]-h_m[i])*(m[i]-h_m[i])
        rsme += (n[i]-h_n[i])*(n[i]-h_n[i])
        rsme += (v[i]-h_v[i])*(v[i]-h_v[i])
        rsme += Int32(not_refract[i]-h_not_refract[i])*Int32(not_refract[i]-h_not_refract[i])
    end
    @printf("RSME = %lf\n", sqrt(rsme/N))
end

main(ARGS)
