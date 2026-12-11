# rushlarsen: Rush-Larsen time steps of the ten Tusscher-Panfilov 2006 cell
# model, one node per work item (FP64). Ported from rushlarsen-cuda; the model
# body in kernel.jl is generated from rushlarsen-cuda/kernels.cu by
# gen_kernel.py and shared by the kernel and the host reference.
# Usage: julia --project=../jacc-common main.jl [num_timesteps num_nodes]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const STATE_NAMES = (:Xr1, :Xr2, :Xs, :m, :h, :j, :d, :f, :f2, :fCass, :s, :r, :Ca_SR,
                     :Ca_i, :Ca_ss, :R_prime, :Na_i, :V, :K_i)
const PARAM_NAMES = (:P_kna, :g_K1, :g_Kr, :g_Ks, :g_Na, :g_bna, :g_CaL, :g_bca, :g_to,
                     :K_mNa, :K_mk, :P_NaK, :K_NaCa, :K_sat, :Km_Ca, :Km_Nai, :alpha,
                     :gamma, :K_pCa, :g_pCa, :g_pK, :Buf_c, :Buf_sr, :Buf_ss, :Ca_o, :EC,
                     :K_buf_c, :K_buf_sr, :K_buf_ss, :K_up, :V_leak, :V_rel, :V_sr, :V_ss,
                     :V_xfer, :Vmax_up, :k1_prime, :k2_prime, :k3, :k4, :max_sr, :min_sr,
                     :Na_o, :Cm, :F, :R, :T, :V_c, :stim_amplitude, :stim_duration,
                     :stim_period, :stim_start, :K_o)
# C enums (0-based)
for (k, s) in enumerate(STATE_NAMES)
    @eval const $(Symbol("STATE_", s)) = Int32($(k - 1))
end
for (k, s) in enumerate(PARAM_NAMES)
    @eval const $(Symbol("PARAM_", s)) = Int32($(k - 1))
end
const NUM_STATES = length(STATE_NAMES)
const NUM_PARAMS = length(PARAM_NAMES)

include(joinpath(@__DIR__, "kernel.jl"))

function init_state_values!(states, n)
    vals = (Xr1 = 0.0165, Xr2 = 0.473, Xs = 0.0174, m = 0.00165, h = 0.749, j = 0.6788,
            d = 3.288e-05, f = 0.7026, f2 = 0.9526, fCass = 0.9942, s = 0.999998,
            r = 2.347e-08, Ca_i = 0.000153, R_prime = 0.8978, Ca_SR = 4.272,
            Ca_ss = 0.00042, Na_i = 10.132, V = -85.423, K_i = 138.52)
    for (k, s) in enumerate(STATE_NAMES), i in 1:n
        states[n * (k - 1) + i] = vals[s]
    end
end

function init_parameters_values!(parameters, n)
    vals = (P_kna = 0.03, g_K1 = 5.405, g_Kr = 0.153, g_Ks = 0.098, g_Na = 14.838,
            g_bna = 0.00029, g_CaL = 3.98e-05, g_bca = 0.000592, g_to = 0.294, K_mNa = 40,
            K_mk = 1, P_NaK = 2.724, K_NaCa = 1000, K_sat = 0.1, Km_Ca = 1.38,
            Km_Nai = 87.5, alpha = 2.5, gamma = 0.35, K_pCa = 0.0005, g_pCa = 0.1238,
            g_pK = 0.0146, Buf_c = 0.2, Buf_sr = 10, Buf_ss = 0.4, Ca_o = 2, EC = 1.5,
            K_buf_c = 0.001, K_buf_sr = 0.3, K_buf_ss = 0.00025, K_up = 0.00025,
            V_leak = 0.00036, V_rel = 0.102, V_sr = 0.001094, V_ss = 5.468e-05,
            V_xfer = 0.0038, Vmax_up = 0.006375, k1_prime = 0.15, k2_prime = 0.045,
            k3 = 0.06, k4 = 0.005, max_sr = 2.5, min_sr = 1.0, Na_o = 140, Cm = 0.185,
            F = 96485.3415, R = 8314.472, T = 310, V_c = 0.016404, stim_amplitude = 52,
            stim_duration = 1, stim_period = 1000, stim_start = 10, K_o = 5.4)
    for (k, s) in enumerate(PARAM_NAMES), i in 1:n
        parameters[n * (k - 1) + i] = Float64(vals[s])
    end
end

# nodes are independent: threads over nodes keep each node's serial order
function forward_rush_larsen!(states, t, dt, parameters, n::Int32)
    Threads.@threads for i in Int32(1):n
        rush_larsen_node(i, states, t, dt, parameters, n)
    end
end

@inline k_forward_rush_larsen(i, states, t, dt, parameters, n) =
    rush_larsen_node(i % Int32, states, t, dt, parameters, n)

function main(args)
    t_start = 0.0
    dt = 0.02E-3
    num_timesteps = 1000000
    num_nodes = 1
    if length(args) > 0
        num_timesteps = parse(Int32, args[1])
        @printf("num_timesteps set to %d\n", num_timesteps)
        num_nodes = parse(Int32, args[2])
        @printf("num_nodes set to %d\n", num_nodes)
        (num_timesteps <= 0 || num_nodes <= 0) && exit(1)
    end
    n = Int32(num_nodes)

    total_num_states = num_nodes * NUM_STATES
    states = Vector{Float64}(undef, total_num_states)
    init_state_values!(states, num_nodes)
    states2 = copy(states)
    parameters = Vector{Float64}(undef, num_nodes * NUM_PARAMS)
    init_parameters_values!(parameters, num_nodes)

    println("Host: Rush Larsen (exp integrator on all gates)")
    t = t_start
    for it in 1:num_timesteps
        forward_rush_larsen!(states, t, dt, parameters, n)
        t += dt
    end

    println("Device: Rush Larsen (exp integrator on all gates)")
    d_states = JACC.array(states2)
    d_parameters = JACC.array(parameters)
    launch(t) = JACC.parallel_for(range = num_nodes, f = k_forward_rush_larsen,
                                  args = (d_states, t, dt, d_parameters, n),
                                  threads = 256, sync = false, shmem_size = 0)
    # JIT warm-up on a scratch copy (the steps update the states in place)
    JACC.parallel_for(range = num_nodes, f = k_forward_rush_larsen,
                      args = (JACC.array(states2), t_start, dt, d_parameters, n),
                      threads = 256, sync = false, shmem_size = 0)
    JACC.synchronize()

    time_elapsed = elapsed_ns() do
        tt = t_start
        for it in 1:num_timesteps
            launch(tt)
            tt += dt
        end
    end * 1e-9
    @printf("Device: computed %d time steps in %g s. Time steps per second: %g\n\n",
            num_timesteps, time_elapsed, num_timesteps / time_elapsed)

    copyto!(states2, Array(d_states))

    rmse = 0.0
    for i in 1:total_num_states
        rmse += (states2[i] - states[i]) * (states2[i] - states[i])
    end
    @printf("RMSE = %lf\n", sqrt(rmse / total_num_states))
    if get(ENV, "VERBOSE_RMSE", "") == "yes"  # scratch check: the %lf RMSE prints 0.000000
        @printf(stderr, "RMSE (full precision) = %.6e\n", sqrt(rmse / total_num_states))
    end
end

main(ARGS)
