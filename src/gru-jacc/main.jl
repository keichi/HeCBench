# gru: GRU cell forward (half storage, float accumulation). Ported from gru-cuda.
# Usage: julia --project=../jacc-common main.jl <number of sequences> <hidden size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline sigmoid(x::Float32) = 1.0f0 / (1.0f0 + exp(-x))

@inline function gru_cell_forward(i, Input, Hidden, Bias1, Bias2, _hx, _hy, storage, hsz::Int32)
    linearIdx = (i - 1) % Int32
    batch_idx = Core.Intrinsics.sdiv_int(linearIdx, hsz)
    hidden_idx = Core.Intrinsics.srem_int(linearIdx, hsz)
    offset = batch_idx * Int32(3) * hsz + hidden_idx

    @inbounds begin
        ir = Input[offset + 0 * hsz + 1]
        ii = Input[offset + 1 * hsz + 1]
        in = Input[offset + 2 * hsz + 1]
        hr = Hidden[offset + 0 * hsz + 1]
        hi = Hidden[offset + 1 * hsz + 1]
        hn = Hidden[offset + 2 * hsz + 1]
        hx = _hx[linearIdx + 1]
        b1r = Bias1[hidden_idx + 0 * hsz + 1]
        b1i = Bias1[hidden_idx + 1 * hsz + 1]
        b1n = Bias1[hidden_idx + 2 * hsz + 1]
        b2r = Bias2[hidden_idx + 0 * hsz + 1]
        b2i = Bias2[hidden_idx + 1 * hsz + 1]
        b2n = Bias2[hidden_idx + 2 * hsz + 1]
    end
    offset = batch_idx * Int32(5) * hsz + hidden_idx

    rg = sigmoid(Float32(ir) + Float32(hr) + Float32(b1r) + Float32(b2r))
    ig = sigmoid(Float32(ii) + Float32(hi) + Float32(b1i) + Float32(b2i))
    ng = Float32(in) + Float32(b1n) + rg * (Float32(hn) + Float32(b2n))
    ng = tanh(ng)

    @inbounds begin
        _hy[linearIdx + 1] = Float16(ng + ig * (Float32(hx) - ng))
        storage[offset + 0 * hsz + 1] = Float16(rg)
        storage[offset + 1 * hsz + 1] = Float16(ig)
        storage[offset + 2 * hsz + 1] = Float16(ng)
        storage[offset + 3 * hsz + 1] = hx
        storage[offset + 4 * hsz + 1] = Float16(Float32(hn) + Float32(b2n))
    end
    return nothing
end

# reference.h (independent iterations, threaded)
function reference!(Input, Hidden, Bias1, Bias2, hx, hy, storage, hsz::Int, total)
    Threads.@threads for li in 0:total - 1
        batch_idx = li ÷ hsz
        hidden_idx = li % hsz
        inp = batch_idx * 3 * hsz + hidden_idx
        ir = Input[inp + 0 * hsz + 1]; ii = Input[inp + 1 * hsz + 1]; in_ = Input[inp + 2 * hsz + 1]
        hr = Hidden[inp + 0 * hsz + 1]; hi = Hidden[inp + 1 * hsz + 1]; hn = Hidden[inp + 2 * hsz + 1]
        hx_ = hx[li + 1]
        b1r = Bias1[hidden_idx + 0 * hsz + 1]; b1i = Bias1[hidden_idx + 1 * hsz + 1]; b1n = Bias1[hidden_idx + 2 * hsz + 1]
        b2r = Bias2[hidden_idx + 0 * hsz + 1]; b2i = Bias2[hidden_idx + 1 * hsz + 1]; b2n = Bias2[hidden_idx + 2 * hsz + 1]
        rg = 1.0f0 / (1.0f0 + exp(-(Float32(ir) + Float32(hr) + Float32(b1r) + Float32(b2r))))
        ig = 1.0f0 / (1.0f0 + exp(-(Float32(ii) + Float32(hi) + Float32(b1i) + Float32(b2i))))
        ng = Float32(in_) + Float32(b1n) + rg * (Float32(hn) + Float32(b2n))
        ng = tanh(ng)
        hy[li + 1] = Float16(ng + ig * (Float32(hx_) - ng))
        so = batch_idx * 5 * hsz + hidden_idx
        storage[so + 0 * hsz + 1] = Float16(rg)
        storage[so + 1 * hsz + 1] = Float16(ig)
        storage[so + 2 * hsz + 1] = Float16(ng)
        storage[so + 3 * hsz + 1] = hx_
        storage[so + 4 * hsz + 1] = Float16(Float32(hn) + Float32(b2n))
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of sequences> <hidden size> <repeat>\n", PROGRAM_FILE)
        return 1
    end
    vsz = parse(Int32, args[1])
    hsz = parse(Int32, args[2])
    repeat = parse(Int32, args[3])

    total = Int(vsz) * Int(hsz)
    input_size = 3 * total
    hidden_size = 3 * total
    bias_size = 3 * Int(hsz)
    store_size = 5 * total
    state_size = total

    g = MinStdRand0(123)
    h_input = Vector{Float16}(undef, input_size)
    h_hidden = Vector{Float16}(undef, hidden_size)
    h_input_bias = Vector{Float16}(undef, bias_size)
    h_hidden_bias = Vector{Float16}(undef, bias_size)
    h_hx = Vector{Float16}(undef, state_size)
    for i in 1:input_size; h_input[i] = Float16(uniform_float(g, -2.0f0, 2.0f0)); end
    for i in 1:hidden_size; h_hidden[i] = Float16(uniform_float(g, -2.0f0, 2.0f0)); end
    for i in 1:bias_size
        h_input_bias[i] = Float16(uniform_float(g, -2.0f0, 2.0f0))
        h_hidden_bias[i] = Float16(uniform_float(g, -2.0f0, 2.0f0))
    end
    for i in 1:state_size; h_hx[i] = Float16(uniform_float(g, -2.0f0, 2.0f0)); end

    d_input = JACC.array(h_input)
    d_hidden = JACC.array(h_hidden)
    d_input_bias = JACC.array(h_input_bias)
    d_hidden_bias = JACC.array(h_hidden_bias)
    d_hx = JACC.array(h_hx)
    d_hy = JACC.array(Float16, state_size)
    d_store = JACC.array(Float16, store_size)

    launch() = JACC.parallel_for(range = total, f = gru_cell_forward,
        args = (d_input, d_hidden, d_input_bias, d_hidden_bias, d_hx, d_hy, d_store, hsz),
        sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the kernel is idempotent)

    t = elapsed_ns(() -> for _ in 1:repeat; launch(); end)
    @printf("Average execution time of gru_cell_forward: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    h_hy = Array(d_hy)
    h_store = Array(d_store)
    h_hy_ref = Vector{Float16}(undef, state_size)
    h_store_ref = Vector{Float16}(undef, store_size)
    reference!(h_input, h_hidden, h_input_bias, h_hidden_bias, h_hx, h_hy_ref, h_store_ref, Int(hsz), total)

    ok = true
    for i in 1:state_size
        if abs(Float32(h_hy[i]) - Float32(h_hy_ref[i])) > 1.0f-3
            ok = false
            break
        end
    end
    for i in 1:store_size
        if abs(Float32(h_store[i]) - Float32(h_store_ref[i])) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
    return 0
end

exit(main(ARGS))
