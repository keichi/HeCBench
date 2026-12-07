# pointwise: fused LSTM element-wise kernel run over layers and time steps in a diagonal wavefront.
# Ported from pointwise-cuda (its reference.h CPU check; -omp has the same check).
# Usage: julia --project=../jacc-common main.jl <seqLength> <numLayers> <hiddenSize> <miniBatch> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Pre-activation gate i (0-based) of one element; also stored in linearGates.
@inline function gate(i::Int32, hiddenSize::Int32, gateIndex::Int32, hidx::Int32, tmp_h, otmp_h::Int32,
                      tmp_i, otmp_i::Int32, bias, obias::Int32, linearGates, olg::Int32)
    @inbounds g = tmp_i[otmp_i + i * hiddenSize + gateIndex + 1] + tmp_h[otmp_h + i * hiddenSize + gateIndex + 1]
    @inbounds g += bias[obias + i * hiddenSize + hidx + 1] + bias[obias + (i + Int32(4)) * hiddenSize + hidx + 1]
    @inbounds linearGates[olg + gateIndex + i * hiddenSize + 1] = g
    return g
end

# Fused kernel body for one element; the o* arguments are 0-based offsets of
# the sub-arrays the original passes as pointers. Shared with the CPU reference.
# (An ntuple(...) do-block for the four gates made the kernel ~8x slower.)
@inline function elementwise_point(index::Int32, hiddenSize::Int32,
                                   tmp_h, otmp_h::Int32, tmp_i, otmp_i::Int32, bias, obias::Int32,
                                   linearGates, olg::Int32, h_out, oh::Int32, i_out, oi::Int32,
                                   c_in, oc_in::Int32, c_out, oc_out::Int32)
    batch, hidx = divrem(index, hiddenSize)
    gateIndex = hidx + Int32(4) * batch * hiddenSize
    g = (gate(Int32(0), hiddenSize, gateIndex, hidx, tmp_h, otmp_h, tmp_i, otmp_i, bias, obias, linearGates, olg),
         gate(Int32(1), hiddenSize, gateIndex, hidx, tmp_h, otmp_h, tmp_i, otmp_i, bias, obias, linearGates, olg),
         gate(Int32(2), hiddenSize, gateIndex, hidx, tmp_h, otmp_h, tmp_i, otmp_i, bias, obias, linearGates, olg),
         gate(Int32(3), hiddenSize, gateIndex, hidx, tmp_h, otmp_h, tmp_i, otmp_i, bias, obias, linearGates, olg))

    in_gate = 1.0f0 / (1.0f0 + exp(-g[1]))
    forget_gate = 1.0f0 / (1.0f0 + exp(-g[2]))
    in_gate2 = tanh(g[3])
    out_gate = 1.0f0 / (1.0f0 + exp(-g[4]))

    @inbounds val = (forget_gate * c_in[oc_in + index + 1]) + (in_gate * in_gate2)
    @inbounds c_out[oc_out + index + 1] = val
    val = out_gate * tanh(val)
    @inbounds h_out[oh + index + 1] = val
    @inbounds i_out[oi + index + 1] = val
    return nothing
end

@inline elementwise_kernel(i, hiddenSize, args...) = elementwise_point((i - 1) % Int32, hiddenSize, args...)

@inline function LCG_random(seed::UInt32)
    m = UInt32(2147483648)
    a = UInt32(26757677)
    c = UInt32(1)
    seed = (a * seed + c) % m
    return Float32(seed) / Float32(m)
end

@inline function init_kernel(i, data, size::Int32)
    index = (i - 1) % Int32
    @inbounds data[i] = LCG_random(reinterpret(UInt32, index ⊻ size))
    return nothing
end

init_ref(data, size) = for index in Int32(0):(size - Int32(1))
    data[index + 1] = LCG_random(reinterpret(UInt32, index ⊻ size))
end

# Diagonal wavefront scheduler; calls tile(layer, i) for every (layer, timestep)
# tile and step() after each wavefront step.
function schedule(tile, step, numLayers, seqLength)
    lStart = lEnd = rStart = rEnd = 0
    recurBatchSize = 2
    while true
        # Many layer "scheduling".
        if lEnd == 0
            lStart = 0
            lEnd = 1
            rStart = 0
        else
            # Move "up" and "left"
            lStart += 1
            lEnd += 1
            rStart -= recurBatchSize
            # Over the top or off the left, reset to layer 0
            if lEnd > numLayers || rStart < 0
                rStart += (lStart + 1) * recurBatchSize
                lStart = 0
                lEnd = 1
            end
            # Off the right, step up
            while rStart >= seqLength && lEnd <= numLayers
                lStart += 1
                lEnd += 1
                rStart -= recurBatchSize
            end
            # Over the top or off the left, done!
            (lEnd > numLayers || rStart < 0) && break
        end
        rEnd = min(rStart + recurBatchSize, seqLength)
        step() do
            for layer in lStart:(lEnd - 1), i in rStart:(rEnd - 1)
                tile(layer, i)
            end
        end
    end
end

# Offsets (0-based) of the sub-arrays for tile (layer, i), as in the original's pointer arithmetic.
tile_args(layer, i, numElements, hiddenSize, seqLength) = Int32.((
    4 * layer * numElements,                                          # tmp_h
    4 * i * numElements,                                              # tmp_i
    8 * layer * hiddenSize,                                           # bias
    4 * (i * numElements + layer * seqLength * numElements),          # linearGates
    (i + 1) * numElements + layer * (seqLength + 1) * numElements,    # h_out
    i * numElements + (layer + 1) * seqLength * numElements,          # i_out
    i * numElements + layer * (seqLength + 1) * numElements,          # c_in
    (i + 1) * numElements + layer * (seqLength + 1) * numElements))   # c_out

function test(hiddenSize, miniBatch, seqLength, numLayers, testOutputi, testOutputh, testOutputc)
    numElements = hiddenSize * miniBatch
    hc_size = (seqLength + 1) * numLayers * numElements
    i_size = seqLength * (numLayers + 1) * numElements
    bias_size = numLayers * hiddenSize * 8
    tmp_h_size = 4 * numLayers * numElements
    tmp_i_size = 4 * seqLength * numElements

    # h_data and i_data are uninitialized device memory in the original
    h_data = JACC.zeros(Float32, hc_size)
    i_data = JACC.zeros(Float32, i_size)
    c_data = JACC.zeros(Float32, hc_size)
    bias = JACC.zeros(Float32, bias_size)
    tmp_h = JACC.zeros(Float32, tmp_h_size)
    tmp_i = JACC.zeros(Float32, tmp_i_size)
    linearGates = JACC.zeros(Float32, 4 * seqLength * numLayers * numElements)

    # Initialise with random values on a device
    for (d, n) in ((tmp_h, tmp_h_size), (tmp_i, tmp_i_size), (c_data, hc_size), (bias, bias_size))
        JACC.parallel_for(range = n, f = init_kernel, args = (d, Int32(n)), threads = 256, shmem_size = 0)
    end

    function tile(layer, i)
        o = tile_args(layer, i, numElements, hiddenSize, seqLength)
        JACC.parallel_for(range = numElements, f = elementwise_kernel,
            args = (Int32(hiddenSize), tmp_h, o[1], tmp_i, o[2], bias, o[3], linearGates, o[4],
                    h_data, o[5], i_data, o[6], c_data, o[7], c_data, o[8]),
            threads = 256, shmem_size = 0, sync = false)
    end
    # JIT warm-up: tile (0, 0) recomputes the same values when it is scheduled
    tile(0, 0)
    JACC.synchronize()

    ktime = Ref(0)
    schedule((l, i) -> tile(l, i), f -> (ktime[] += elapsed_ns(f)), numLayers, seqLength)

    copyto!(testOutputi, 1, Array(i_data), numLayers * seqLength * numElements + 1, seqLength * numElements)
    h = Array(h_data)
    c = Array(c_data)
    for layer in 0:(numLayers - 1)
        o = seqLength * numElements + layer * (seqLength + 1) * numElements
        copyto!(testOutputh, layer * numElements + 1, h, o + 1, numElements)
        copyto!(testOutputc, layer * numElements + 1, c, o + 1, numElements)
    end
    return ktime[]
end

function test_ref(hiddenSize, miniBatch, seqLength, numLayers, testOutputi, testOutputh, testOutputc)
    numElements = hiddenSize * miniBatch
    hc_size = (seqLength + 1) * numLayers * numElements
    i_size = seqLength * (numLayers + 1) * numElements
    bias_size = numLayers * hiddenSize * 8
    tmp_h_size = 4 * numLayers * numElements
    tmp_i_size = 4 * seqLength * numElements
    lg_size = 4 * seqLength * numLayers * numElements

    h_data = zeros(Float32, hc_size)
    i_data = zeros(Float32, i_size)
    c_data = Vector{Float32}(undef, hc_size)
    bias = Vector{Float32}(undef, bias_size)
    tmp_h = Vector{Float32}(undef, tmp_h_size)
    tmp_i = Vector{Float32}(undef, tmp_i_size)
    linearGates = zeros(Float32, lg_size)

    init_ref(tmp_h, Int32(tmp_h_size))
    init_ref(tmp_i, Int32(tmp_i_size))
    init_ref(c_data, Int32(hc_size))
    init_ref(bias, Int32(bias_size))

    function tile(layer, i)
        o = tile_args(layer, i, numElements, hiddenSize, seqLength)
        for index in Int32(0):Int32(numElements - 1)
            elementwise_point(index, Int32(hiddenSize), tmp_h, o[1], tmp_i, o[2], bias, o[3],
                              linearGates, o[4], h_data, o[5], i_data, o[6], c_data, o[7], c_data, o[8])
        end
    end
    schedule(tile, f -> f(), numLayers, seqLength)

    copyto!(testOutputi, 1, i_data, numLayers * seqLength * numElements + 1, seqLength * numElements)
    for layer in 0:(numLayers - 1)
        o = seqLength * numElements + layer * (seqLength + 1) * numElements
        copyto!(testOutputh, layer * numElements + 1, h_data, o + 1, numElements)
        copyto!(testOutputc, layer * numElements + 1, c_data, o + 1, numElements)
    end
end

function main(args)
    if length(args) == 5
        seqLength, numLayers, hiddenSize, miniBatch, numRuns = parse.(Int, args)
    elseif length(args) == 0
        println("Running with default settings")
        seqLength, numLayers, hiddenSize, miniBatch, numRuns = 100, 4, 512, 64, 1
    else
        println("Usage: main.jl <seqLength> <numLayers> <hiddenSize> <miniBatch> <repeat>")
        exit(1)
    end

    @printf("seqLength %d, numLayers %d, hiddenSize %d, miniBatch %d\n",
            seqLength, numLayers, hiddenSize, miniBatch)

    numElements = hiddenSize * miniBatch
    testOutputi = Vector{Float32}(undef, numElements * seqLength)
    testOutputh = Vector{Float32}(undef, numElements * numLayers)
    testOutputc = Vector{Float32}(undef, numElements * numLayers)
    testOutputi_ref = similar(testOutputi)
    testOutputh_ref = similar(testOutputh)
    testOutputc_ref = similar(testOutputc)

    time = 0.0
    for run in 1:numRuns
        time += test(hiddenSize, miniBatch, seqLength, numLayers, testOutputi, testOutputh, testOutputc)
        test_ref(hiddenSize, miniBatch, seqLength, numLayers, testOutputi_ref, testOutputh_ref, testOutputc_ref)
    end

    @printf("Average kernel execution time: %f (s)\n", (Float32(time) * 1.0f-9) / numRuns)

    error = 0
    for m in 0:(miniBatch - 1)
        for j in 0:(seqLength - 1), i in 0:(hiddenSize - 1)
            k = j * numElements + m * hiddenSize + i + 1
            abs(testOutputi[k] - testOutputi_ref[k]) > 1.0f-4 && (error += 1)
        end
        for j in 0:(numLayers - 1), i in 0:(hiddenSize - 1)
            k = j * numElements + m * hiddenSize + i + 1
            abs(testOutputh[k] - testOutputh_ref[k]) > 1.0f-4 && (error += 1)
            abs(testOutputc[k] - testOutputc_ref[k]) > 1.0f-4 && (error += 1)
        end
    end
    @printf("%s\n", error == 0 ? "PASS" : "FAIL")
end

main(ARGS)
