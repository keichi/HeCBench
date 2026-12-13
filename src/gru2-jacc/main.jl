# gru2: multi-layer GRU forward pass (torch.nn.GRU gate order r, z, n), one
# launch per layer and time step, checked against a serial CPU reference.
# Ported from gru2-cuda (-omp is a different design: one work item per
# output, serial dot products, 12x slower kernels than CUDA's warp layout).
# Usage: julia --project=../jacc-common main.jl seq_len batch input hidden layers repeat
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

@inline sigmoidf(x::Float32) = 1.0f0 / (1.0f0 + exp(-x))

# 0-based offsets as in the original; weights padded to max_input_size columns
@inline wih_off(layer, gate, h, k, H, M) = ((layer * 3 + gate) * H + h) * M + k
@inline whh_off(layer, gate, h, k, H) = ((layer * 3 + gate) * H + h) * H + k
@inline bias_off(layer, gate, h, H) = (layer * 3 + gate) * H + h

const THREADS = 128            # THREADS_PER_BLOCK
const TILE = THREADS ÷ 32      # hidden elements per block, one warp each

# CUDA's layout: block (b, hidden tile), one warp per hidden element h. Lanes
# sum strided slices of the 6 dot products (3 gates, input and hidden); the
# __shfl_down_sync tree (offsets 16..1) becomes the same tree over shared
# memory with a barrier per step. x is read at x_off, h_prev at hp_off;
# out_off < 0 means "no output_t" (not the last layer).
function gru_layer_kernel(i, x, x_off::Int, h_prev, hp_off::Int, w_ih, w_hh, b_ih, b_hh,
                          layer_out, h_next, hn_off::Int, output, out_off::Int,
                          layer::Int32, B::Int32, in_size::Int32, H::Int32, M::Int32)
    sh = shared_inline(SharedZeros{Float32,6 * THREADS}())
    i0 = (i - 1) % Int32
    bid = i0 ÷ Int32(THREADS)
    t = i0 % Int32(THREADS)
    b = bid % B
    lane = t & Int32(31)
    h = (bid ÷ B) * Int32(TILE) + (t >> 5)
    active = h < H
    hrow = hp_off + Int(b) * Int(H)
    xrow = x_off + Int(b) * Int(in_size)
    for gate in 0:2
        in_s = 0.0f0
        hid_s = 0.0f0
        if active
            wo = wih_off(Int(layer), gate, Int(h), 0, Int(H), Int(M))
            k = lane
            while k < in_size
                @inbounds in_s += x[xrow+k+1] * w_ih[wo+k+1]
                k += Int32(32)
            end
            wo = whh_off(Int(layer), gate, Int(h), 0, Int(H))
            k = lane
            while k < H
                @inbounds hid_s += h_prev[hrow+k+1] * w_hh[wo+k+1]
                k += Int32(32)
            end
        end
        @inbounds sh[2*gate*THREADS+t+1] = in_s
        @inbounds sh[(2*gate+1)*THREADS+t+1] = hid_s
    end
    JACC.sync_workgroup()
    off = Int32(16)
    while off > Int32(0)
        if lane < off
            for j in 0:5
                @inbounds sh[j*THREADS+t+1] += sh[j*THREADS+t+off+1]
            end
        end
        JACC.sync_workgroup()
        off >>= 1
    end
    if lane == 0 && active
        gi = ntuple(g -> @inbounds(sh[2*(g-1)*THREADS+t+1] + b_ih[bias_off(Int(layer), g - 1, Int(h), Int(H))+1]), Val(3))
        gh = ntuple(g -> @inbounds(sh[(2*g-1)*THREADS+t+1] + b_hh[bias_off(Int(layer), g - 1, Int(h), Int(H))+1]), Val(3))
        idx = Int(b) * Int(H) + Int(h) + 1
        @inbounds hx = h_prev[hp_off+idx]
        r = sigmoidf(gi[1] + gh[1])
        z = sigmoidf(gi[2] + gh[2])
        n = tanh(gi[3] + r * gh[3])
        ht = n + z * (hx - n)
        @inbounds h_next[hn_off+idx] = ht
        @inbounds layer_out[idx] = ht
        if out_off >= 0
            @inbounds output[out_off+idx] = ht
        end
    end
    return nothing
end

# returns (buffer, offset) of the final hidden state, as gru() returns a pointer
function gru!(input, w_ih, w_hh, b_ih, b_hh, h0, output, hidden, hidden_a, lo_a, lo_b,
              seq_len, B, I, H, L, M)
    hidden_read = h0
    bufs = (hidden, hidden_a)
    wi = 1
    for t in 0:seq_len-1
        hidden_write = bufs[wi]
        cur_in = input
        cur_off = t * B * I
        cur_size = I
        for layer in 0:L-1
            hoff = layer * B * H
            cur_out = iseven(layer) ? lo_a : lo_b
            if layer > 0
                cur_in = isodd(layer) ? lo_a : lo_b
                cur_off = 0
                cur_size = H
            end
            out_off = layer == L - 1 ? t * B * H : -1
            JACC.parallel_for(range = B * cld(H, TILE) * THREADS, f = gru_layer_kernel,
                              args = (cur_in, cur_off, hidden_read, hoff, w_ih, w_hh, b_ih, b_hh,
                                      cur_out, hidden_write, hoff, output, out_off,
                                      Int32(layer), Int32(B), Int32(cur_size), Int32(H), Int32(M)),
                              sync = false, threads = THREADS, shmem_size = 6 * THREADS * sizeof(Float32))
        end
        hidden_read = hidden_write
        wi = 3 - wi
    end
    return hidden_read
end

# one layer of the reference for all (b, h); a function so the captured
# input buffer is not boxed
function ref_layer!(layer_out, cur, cur_off, cur_size, hn, w_ih, w_hh, b_ih, b_hh, layer, B, H, M)
    for b in 0:B-1, h in 0:H-1
        hp = (layer * B + b) * H
        ig = ntuple(Val(3)) do g
            s = b_ih[bias_off(layer, g - 1, h, H)+1]
            for k in 0:cur_size-1
                s += cur[cur_off+b*cur_size+k+1] * w_ih[wih_off(layer, g - 1, h, k, H, M)+1]
            end
            s
        end
        hg = ntuple(Val(3)) do g
            s = b_hh[bias_off(layer, g - 1, h, H)+1]
            for k in 0:H-1
                s += hn[hp+k+1] * w_hh[whh_off(layer, g - 1, h, k, H)+1]
            end
            s
        end
        r = sigmoidf(ig[1] + hg[1])
        z = sigmoidf(ig[2] + hg[2])
        n = tanh(ig[3] + r * hg[3])
        layer_out[b*H+h+1] = n + z * (hn[hp+h+1] - n)
    end
end

# serial CPU reference (reference.h), same loop and summation order
function gru_reference(input, w_ih, w_hh, b_ih, b_hh, h0, output, hn, seq_len, B, I, H, L, M)
    hn .= h0
    layer_in = zeros(Float32, B * M)
    layer_out = zeros(Float32, B * H)
    for t in 0:seq_len-1
        cur = input
        cur_off = t * B * I
        cur_size = I
        for layer in 0:L-1
            if layer > 0
                cur = layer_in
                cur_off = 0
                cur_size = H
            end
            ref_layer!(layer_out, cur, cur_off, cur_size, hn, w_ih, w_hh, b_ih, b_hh, layer, B, H, M)
            for b in 0:B-1, h in 0:H-1
                hn[(layer*B+b)*H+h+1] = layer_out[b*H+h+1]
                layer_in[b*H+h+1] = layer_out[b*H+h+1]
            end
        end
        copyto!(output, t * B * H + 1, layer_out, 1, B * H)
    end
end

function main(args)
    if length(args) != 7 - 1
        @printf("Usage: %s <seq_len> <batch_size> <input_size> <hidden_size> <num_layers> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    seq_len, B, I, H, L, repeat = parse.(Int, args)
    if seq_len <= 0 || B <= 0 || I <= 0 || H <= 0 || L <= 0 || repeat <= 0
        println(stderr, "All arguments must be positive integers.")
        exit(1)
    end
    M = max(I, H)
    n_in = seq_len * B * I
    n_out = seq_len * B * H
    n_hs = L * B * H
    n_wih = L * 3 * H * M
    n_whh = L * 3 * H * H
    n_b = L * 3 * H

    gen = MT19937(123)
    draw!(v) = (for i in eachindex(v); v[i] = uniform_float(gen, -0.2f0, 0.2f0); end; v)
    h_input = draw!(Vector{Float32}(undef, n_in))
    h_w_ih = draw!(Vector{Float32}(undef, n_wih))
    h_w_hh = draw!(Vector{Float32}(undef, n_whh))
    h_b_ih = draw!(Vector{Float32}(undef, n_b))
    h_b_hh = draw!(Vector{Float32}(undef, n_b))
    h_h0 = draw!(Vector{Float32}(undef, n_hs))

    d_input = JACC.array(h_input)
    d_w_ih = JACC.array(h_w_ih)
    d_w_hh = JACC.array(h_w_hh)
    d_b_ih = JACC.array(h_b_ih)
    d_b_hh = JACC.array(h_b_hh)
    d_h0 = JACC.array(h_h0)
    d_output = JACC.array(Float32, n_out)
    d_hidden = JACC.array(Float32, n_hs)
    d_hidden_a = JACC.array(Float32, n_hs)
    d_lo_a = JACC.array(Float32, B * H)
    d_lo_b = JACC.array(Float32, B * H)

    run() = gru!(d_input, d_w_ih, d_w_hh, d_b_ih, d_b_hh, d_h0, d_output, d_hidden, d_hidden_a,
                 d_lo_a, d_lo_b, seq_len, B, I, H, L, M)
    d_final = run()   # untimed, as in the original (also the JIT warm-up)
    h_output = Array(d_output)
    h_hidden = Array(d_final)

    h_output_ref = zeros(Float32, n_out)
    h_hidden_ref = zeros(Float32, n_hs)
    gru_reference(h_input, h_w_ih, h_w_hh, h_b_ih, h_b_hh, h_h0, h_output_ref, h_hidden_ref,
                  seq_len, B, I, H, L, M)
    max_output_error = maximum(abs.(h_output .- h_output_ref); init = 0.0f0)
    max_hidden_error = maximum(abs.(h_hidden .- h_hidden_ref); init = 0.0f0)

    ns = elapsed_ns() do
        for _ in 1:repeat
            run()
        end
    end
    @printf("Average execution time of multi_layer_gru: %f (us)\n", (ns * 1.0f-3) / repeat)
    @printf("max_output_error: %.8e\n", max_output_error)
    @printf("max_hidden_error: %.8e\n", max_hidden_error)
    ok = max_output_error < 1.0f-4 && max_hidden_error < 1.0f-4
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
