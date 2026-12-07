# lif: leaky integrate-and-fire neuron simulation (one step per launch).
# Ported from lif-omp. Usage: julia --project=../jacc-common main.jl <neurons per item> <num_items> <num_steps>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline fmaxf(a::Float32, b::Float32) = a > b ? a : (isnan(b) ? a : b)
@inline fminf(a::Float32, b::Float32) = a < b ? a : (isnan(b) ? a : b)

@inline function lif_kernel(i, neurons_per_item::Int32, dt::Float32, encode_result, voltage_array,
                            reftime_array, tau_rc::Float32, tau_ref::Float32, bias, gain, spikes)
    item_index, neuron_index = divrem((i - 1) % Int32, neurons_per_item)

    @inbounds voltage = voltage_array[i]
    @inbounds ref_time = reftime_array[i]
    @inbounds current = muladd(gain[neuron_index + 1], encode_result[item_index + 1], bias[neuron_index + 1])

    dV = -expm1(-dt / tau_rc) * (current - voltage)
    voltage = fmaxf(voltage + dV, 0.0f0)

    ref_time -= dt

    mult = ref_time
    mult *= -1.0f0 / dt
    mult += 1.0f0

    mult = fminf(mult, 1.0f0)
    mult = fmaxf(mult, 0.0f0)

    voltage *= mult

    if voltage > 1.0f0
        spike = 1.0f0 / dt
        ref_time = tau_ref + dt * (1.0f0 - (voltage - 1.0f0) / dV)
        voltage = 0.0f0
    else
        spike = 0.0f0
    end

    @inbounds reftime_array[i] = ref_time
    @inbounds voltage_array[i] = voltage
    @inbounds spikes[i] = spike
    return nothing
end

lif!(num_neurons, args...; sync = false) =
    JACC.parallel_for(range = num_neurons, f = lif_kernel, args = args,
                      threads = 256, shmem_size = 0, sync = sync)

# reference.h
function reference(numNeurons, neurons_per_item, dt::Float32, encode_result, voltage_array,
                   reftime_array, tau_rc::Float32, tau_ref::Float32, bias, gain, spikes)
    for i in 0:(numNeurons - 1)
        neuron_index = i % neurons_per_item
        item_index = i ÷ neurons_per_item

        voltage = voltage_array[i + 1]
        ref_time = reftime_array[i + 1]
        current = bias[neuron_index + 1] + gain[neuron_index + 1] * encode_result[item_index + 1]

        dV = -expm1(-dt / tau_rc) * (current - voltage)
        voltage = fmaxf(voltage + dV, 0.0f0)

        ref_time -= dt

        mult = ref_time
        mult *= -1.0f0 / dt
        mult += 1.0f0

        mult = mult > 1.0f0 ? 1.0f0 : mult
        mult = mult < 0.0f0 ? 0.0f0 : mult

        voltage *= mult

        if voltage > 1.0f0
            spike = 1.0f0 / dt
            ref_time = tau_ref + dt * (1.0f0 - (voltage - 1.0f0) / dV)
            voltage = 0.0f0
        else
            spike = 0.0f0
        end

        reftime_array[i + 1] = ref_time
        voltage_array[i + 1] = voltage
        spikes[i + 1] = spike
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <neurons per item> <num_items> <num_steps>\n", PROGRAM_FILE)
        exit(1)
    end
    neurons_per_item = parse(Int32, args[1])
    num_items = parse(Int32, args[2])
    num_steps = parse(Int, args[3])

    num_neurons = Int(neurons_per_item) * Int(num_items)

    dt = 0.1f0     # time step
    tau_rc = 10.0f0  # membrane time constant
    tau_ref = 2.0f0  # refactory time

    encode_result = Vector{Float32}(undef, num_items)
    bias = Vector{Float32}(undef, neurons_per_item)
    gain = Vector{Float32}(undef, neurons_per_item)
    voltage = Vector{Float32}(undef, num_neurons)
    reftime = Vector{Float32}(undef, num_neurons)
    spikes_host = zeros(Float32, num_neurons)

    RAND_MAX = 2147483647.0f0
    g = CRand(123)
    for i in 1:num_items
        encode_result[i] = Float32(crand(g)) / RAND_MAX
    end
    for i in 1:num_neurons
        voltage[i] = 1.0f0 + Float32(crand(g)) / RAND_MAX
        reftime[i] = Float32(crand(g) % Int32(5)) / 10.0f0
    end
    for i in 1:neurons_per_item
        bias[i] = Float32(crand(g)) / RAND_MAX
        gain[i] = Float32(crand(g)) / RAND_MAX + 0.5f0
    end
    voltage_host = copy(voltage)
    reftime_host = copy(reftime)

    d_encode_result = JACC.array(encode_result)
    d_bias = JACC.array(bias)
    d_gain = JACC.array(gain)
    d_voltage = JACC.array(voltage)
    d_reftime = JACC.array(reftime)
    d_spikes = JACC.zeros(Float32, num_neurons)

    # JIT warm-up on scratch copies: the kernel updates the state in place
    s_voltage = JACC.array(voltage)
    s_reftime = JACC.array(reftime)
    s_spikes = JACC.zeros(Float32, num_neurons)
    lif!(num_neurons, neurons_per_item, dt, d_encode_result, s_voltage, s_reftime,
         tau_rc, tau_ref, d_bias, d_gain, s_spikes; sync = true)
    s_voltage = s_reftime = s_spikes = nothing

    elapsed_time = elapsed_ns() do
        for _ in 1:num_steps
            lif!(num_neurons, neurons_per_item, dt, d_encode_result, d_voltage, d_reftime,
                 tau_rc, tau_ref, d_bias, d_gain, d_spikes)
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (elapsed_time * 1e-3) / num_steps)

    spikes = Array(d_spikes)
    voltage = Array(d_voltage)
    reftime = Array(d_reftime)

    for _ in 1:num_steps
        reference(num_neurons, Int(neurons_per_item), dt, encode_result, voltage_host, reftime_host,
                  tau_rc, tau_ref, bias, gain, spikes_host)
    end

    num_spikes = 0
    num_spikes_host = 0
    reftime_on_spike = Float32[]
    reftime_on_spike_host = Float32[]
    for i in 1:num_neurons
        if spikes[i] == 1.0f0 / dt
            num_spikes += 1
            push!(reftime_on_spike, reftime[i])
        end
        if spikes_host[i] == 1.0f0 / dt
            num_spikes_host += 1
            push!(reftime_on_spike_host, reftime_host[i])
        end
    end
    # spikes may occur at slightly different time steps due to
    # numerical differences on host and device
    @printf("Number of spikes on host and device: %d %d\n", num_spikes_host, num_spikes)
    num_spikes = min(num_spikes, num_spikes_host)
    ok = true
    for i in 1:num_spikes
        if abs(reftime_on_spike[i] - reftime_on_spike_host[i]) > 0.1f0
            @printf("%f %f\n", reftime_on_spike[i], reftime_on_spike_host[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
