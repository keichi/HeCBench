# bgmv: batched gather matrix-vector products of LoRA adapters (shrink and expand).
# Ported from bgmv-cuda (-omp is the same computation).
# Usage: julia --project=../jacc-common main.jl [--op bgmv_shrink|bgmv_expand] [--tokens N]
#        [--hidden H] [--rank R] [--loras L] [--repeat N] [--add_to_output] [--scaling S] [--vectorize]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels run one block per output and reduce the block's strided
# partial dot products with cub::BlockReduce, templated on the block size.
# JACC has no block reduction: shrink uses `lanes` items per output, each
# summing a strided part of the hidden dimension and adding it atomically to
# the output (the original also accumulates into it). `lanes` adapts to the
# output count (8..128, about 32K items; 256 lanes cost 1.6x at 16 outputs): 128 lanes for 8192 outputs
# serialised 1M same-address atomics (4.7x). The block-size loop is kept for
# the output lines, but every block size runs the same launch.
shrink_lanes(nout) = Int32(clamp(nextpow(2, cld(32768, nout)), 8, 64))

@inline function shrink_kernel(i, output, input, weights, lora_indices,
                               hidden_size::Int32, lora_rank::Int32, scaling::Float32, LANES::Int32)
    o, lane = divrem((i - 1) % Int32, LANES)
    token_idx, rank_idx = divrem(o, lora_rank)
    lora_id = @inbounds lora_indices[token_idx + Int32(1)]
    inp = token_idx * hidden_size
    wt = lora_id * lora_rank * hidden_size + rank_idx * hidden_size
    acc = 0.0f0
    # latency-bound with few outputs: 4x unroll, loads first (as nvcc)
    k = lane + Int32(1)
    while k + Int32(3) * LANES <= hidden_size
        Base.Cartesian.@nexprs 4 u -> (a_u = @inbounds input[inp + k + Int32(u - 1) * LANES];
                                       b_u = @inbounds weights[wt + k + Int32(u - 1) * LANES])
        Base.Cartesian.@nexprs 4 u -> (acc += Float32(a_u) * Float32(b_u))
        k += Int32(4) * LANES
    end
    while k <= hidden_size
        @inbounds acc += Float32(input[inp + k]) * Float32(weights[wt + k])
        k += LANES
    end
    JACC.@atomic :monotonic output[o + Int32(1)] += scaling * acc
    return nothing
end

# --vectorize: each lane loads 8 halves at a time (the CUDA float4 loads);
# input8/weights8 view the arrays as NTuple{4, VecElement{UInt32}}.
@inline function shrink_kernel_vec(i, output, input, weights, input8, weights8, lora_indices,
                                   hidden_size::Int32, lora_rank::Int32, scaling::Float32, LANES::Int32)
    o, lane = divrem((i - 1) % Int32, LANES)
    token_idx, rank_idx = divrem(o, lora_rank)
    lora_id = @inbounds lora_indices[token_idx + Int32(1)]
    inp = token_idx * hidden_size
    wt = lora_id * lora_rank * hidden_size + rank_idx * hidden_size
    acc = 0.0f0
    offset = lane * Int32(8)
    while offset < hidden_size
        remain = hidden_size - offset
        if remain >= Int32(8)
            a = @inbounds input8[(inp + offset) >> 3 + Int32(1)]
            b = @inbounds weights8[(wt + offset) >> 3 + Int32(1)]
            Base.Cartesian.@nexprs 4 j -> begin
                acc += half_lo(a[j].value) * half_lo(b[j].value)
                acc += half_hi(a[j].value) * half_hi(b[j].value)
            end
        else
            for k in Int32(1):remain
                @inbounds acc += Float32(input[inp + offset + k]) * Float32(weights[wt + offset + k])
            end
        end
        offset += LANES * Int32(8)
    end
    JACC.@atomic :monotonic output[o + Int32(1)] += scaling * acc
    return nothing
end

@inline half_lo(x::UInt32) = Float32(reinterpret(Float16, (x & 0xffff) % UInt16))
@inline half_hi(x::UInt32) = Float32(reinterpret(Float16, (x >> 16) % UInt16))

# One item per output: the rank dimension is short (16), so the CUDA block
# (most of whose threads idle) becomes a serial loop.
@inline function expand_kernel(i, output, input, weights, lora_indices,
                               hidden_size::Int32, lora_rank::Int32, add_to_output::Bool)
    token_idx, hidden_idx = divrem((i - 1) % Int32, hidden_size)
    lora_id = @inbounds lora_indices[token_idx + Int32(1)]
    inp = token_idx * lora_rank
    wt = lora_id * hidden_size * lora_rank + hidden_idx * lora_rank
    acc = 0.0f0
    for r in Int32(1):lora_rank
        @inbounds acc += input[inp + r] * Float32(weights[wt + r])
    end
    prev = add_to_output ? Float32(@inbounds output[i]) : 0.0f0
    @inbounds output[i] = Float16(prev + acc)
    return nothing
end

function launch_shrink(d_out, d_inp, d_wt, d_inp8, d_wt8, d_idx, T, H, R, scaling, vectorize)
    LANES = shrink_lanes(T * R)
    if vectorize
        JACC.parallel_for(range = T * R * LANES, f = shrink_kernel_vec,
                          args = (d_out, d_inp, d_wt, d_inp8, d_wt8, d_idx, H, R, scaling, LANES),
                          sync = false, shmem_size = 0, threads = 64)
    else
        JACC.parallel_for(range = T * R * LANES, f = shrink_kernel,
                          args = (d_out, d_inp, d_wt, d_idx, H, R, scaling, LANES),
                          sync = false, shmem_size = 0, threads = 64)
    end
end

launch_expand(d_out, d_inp, d_wt, d_idx, T, H, R, add) =
    JACC.parallel_for(range = T * H, f = expand_kernel,
                      args = (d_out, d_inp, d_wt, d_idx, H, R, add),
                      sync = false, shmem_size = 0)

# C fmaxf: a NaN argument is ignored
fmaxf(a, b) = isnan(b) ? a : isnan(a) ? b : max(a, b)

# reference.h
function ref_bgmv_shrink_cpu(output, input, weights, lora_indices, num_tokens, hidden_size, lora_rank, scaling)
    for t in 0:num_tokens-1
        lid = lora_indices[t+1]
        for r in 0:lora_rank-1
            acc = 0.0f0
            for k in 0:hidden_size-1
                acc += input[t * hidden_size + k + 1] * weights[lid * lora_rank * hidden_size + r * hidden_size + k + 1]
            end
            output[t * lora_rank + r + 1] += scaling * acc
        end
    end
end

function ref_bgmv_expand_cpu(output, input, weights, lora_indices, num_tokens, hidden_size, lora_rank, add_inputs::Bool)
    for t in 0:num_tokens-1
        lid = lora_indices[t+1]
        for r in 0:hidden_size-1
            acc = 0.0f0
            for k in 0:lora_rank-1
                acc += input[t * lora_rank + k + 1] * weights[lid * lora_rank * hidden_size + r * lora_rank + k + 1]
            end
            p = add_inputs ? output[t * hidden_size + r + 1] : 0.0f0
            output[t * hidden_size + r + 1] = p + acc
        end
    end
end

function usage()
    @printf("Usage: %s [options]\n  --op       <bgmv_shrink|bgmv_expand\n  --tokens   <num_tokens>     (default 128)\n  --hidden   <hidden_size>    (default 4096)\n  --rank     <lora_rank>      (default 16)\n  --loras    <num_loras>      (default 4)\n  --repeat   <N>             (default 200)\n  --add_to_output            (add_to_output=true for expand ops)\n  --scaling  <float>         (default 1.0)\n  --vectorize                (select the vectorized kernels for shrink ops)\n", "main.jl")
end

function parse_args(argv)
    cfg = Dict{Symbol,Any}(:op => "bgmv_shrink", :tokens => 128, :hidden => 4096, :rank => 16,
                           :loras => 4, :repeat => 200, :add_to_output => false, :vectorize => false,
                           :scaling => 1.0f0)
    i = 1
    n = length(argv)
    while i <= n
        a = argv[i]
        if a == "--op" && i + 1 <= n
            cfg[:op] = first(argv[i += 1], 31)
        elseif a in ("--tokens", "--hidden", "--rank", "--loras", "--repeat") && i + 1 <= n
            cfg[Symbol(a[3:end])] = something(tryparse(Int, argv[i += 1]), 0)
        elseif a == "--scaling" && i + 1 <= n
            cfg[:scaling] = Float32(something(tryparse(Float64, argv[i += 1]), 0.0))
        elseif a == "--add_to_output"
            cfg[:add_to_output] = true
        elseif a == "--vectorize"
            cfg[:vectorize] = true
        else
            usage()
            exit(0)
        end
        i += 1
    end
    return cfg
end

function main(argv)
    cfg = parse_args(argv)
    T = Int32(cfg[:tokens]); H = Int32(cfg[:hidden]); R = Int32(cfg[:rank]); NL = Int32(cfg[:loras])
    # typed locals: Any-typed launch arguments dispatched dynamically (+4 us per launch)
    repeat::Int = cfg[:repeat]; scaling::Float32 = cfg[:scaling]; add_to_output::Bool = cfg[:add_to_output]
    op::String = cfg[:op]

    @printf("\n=== BGMV Benchmark ===\n")
    @printf("  op          : %s\n", op)
    @printf("  num_tokens  : %d\n", T)
    @printf("  hidden_size : %d\n", H)
    @printf("  lora_rank   : %d\n", R)
    @printf("  num_loras   : %d\n", NL)
    @printf("  repeat      : %d\n", repeat)
    @printf("  add_to_output  : %s\n", add_to_output ? "true" : "false")
    @printf("------------------------------------------------------------------\n")

    rng = MT19937(19937)
    rand_vec_f32(n) = [uniform_float(rng, -1.0f0, 1.0f0) for _ in 1:n]

    h_lora_indices = Int32[Int32(uniform_int(rng, 0, NL - 1)) for _ in 1:T]
    d_lora_indices = JACC.array(h_lora_indices)

    is_shrink = op == "bgmv_shrink"
    is_expand = op == "bgmv_expand"
    block_sizes = (32, 64, 128, 256, 512, 1024)

    if is_shrink
        input_size = Int(T) * H
        weight_size = Int(NL) * R * H
        output_size = Int(T) * R

        h_inp_f32 = rand_vec_f32(input_size)
        h_wt_f32 = rand_vec_f32(weight_size)
        d_inp = JACC.array(Float16.(h_inp_f32))
        d_wt = JACC.array(Float16.(h_wt_f32))
        d_out = JACC.zeros(Float32, output_size)
        V = NTuple{4, VecElement{UInt32}}
        # the CUDA float4 loads need 16-byte aligned rows
        vectorize::Bool = cfg[:vectorize]
        if vectorize && H % 8 != 0
            println(stderr, "--vectorize needs hidden_size % 8 == 0 (16-byte aligned float4 loads)")
            exit(1)
        end
        d_inp8 = reinterpret(V, vectorize ? d_inp : d_inp[1:0])  # one concrete type
        d_wt8 = reinterpret(V, vectorize ? d_wt : d_wt[1:0])

        h_out_gpu = zeros(Float32, output_size)
        h_out_ref = zeros(Float32, output_size)
        ref_bgmv_shrink_cpu(h_out_ref, h_inp_f32, h_wt_f32, h_lora_indices, T, H, R, scaling)

        run_shrink!() = launch_shrink(d_out, d_inp, d_wt, d_inp8, d_wt8, d_lora_indices, T, H, R, scaling, vectorize)

        for block_size in block_sizes
            fill!(d_out, 0.0f0)
            run_shrink!()
            copyto!(h_out_gpu, d_out)
            max_err = 0.0f0
            for i in 1:output_size
                max_err = fmaxf(max_err, abs(h_out_gpu[i] - h_out_ref[i]))
            end
            @printf("block_size %4d | correctness check max_err = %e  => %s\n",
                    block_size, max_err, max_err < 0.1f0 ? "PASS" : "FAIL")
        end

        for block_size in block_sizes
            fill!(d_out, 0.0f0)
            time = elapsed_ns() do
                for _ in 1:repeat
                    run_shrink!()
                end
            end
            bytes_read = input_size * 2 + weight_size * 2 + T * 4
            bytes_write = output_size * 4
            total_bytes = Float64((bytes_read + bytes_write) * repeat)
            bw_gb_s = total_bytes / time
            @printf("bgmv_shrink  | block_size %4d | avg latency: %.3f us  (over %d iters) | bandwidth (approx): %.1f GB/s\n",
                    block_size, Float32(time * 1.0f-3) / repeat, repeat, bw_gb_s)
        end
    elseif is_expand
        input_size = Int(T) * R
        weight_size = Int(NL) * H * R
        output_size = Int(T) * H

        h_inp_f32 = rand_vec_f32(input_size)
        h_wt_f32 = rand_vec_f32(weight_size)
        d_inp = JACC.array(h_inp_f32)
        d_wt = JACC.array(Float16.(h_wt_f32))
        d_out = JACC.zeros(Float16, output_size)

        h_out_gpu = zeros(Float16, output_size)
        h_out_ref = zeros(Float32, output_size)
        # the original passes scaling (1.0) as add_inputs; output_ref starts at 0 either way
        ref_bgmv_expand_cpu(h_out_ref, h_inp_f32, h_wt_f32, h_lora_indices, T, H, R, scaling != 0)

        run_expand!() = launch_expand(d_out, d_inp, d_wt, d_lora_indices, T, H, R, add_to_output)

        for block_size in block_sizes
            fill!(d_out, Float16(0))
            run_expand!()
            copyto!(h_out_gpu, d_out)
            max_err = 0.0f0
            for i in 1:output_size
                max_err = fmaxf(max_err, abs(Float32(h_out_gpu[i]) - h_out_ref[i]))
            end
            @printf("block_size %4d | correctness check max_err = %e  => %s\n",
                    block_size, max_err, max_err < 0.1f0 ? "PASS" : "FAIL")
        end

        for block_size in block_sizes
            fill!(d_out, Float16(0))
            time = elapsed_ns() do
                for _ in 1:repeat
                    run_expand!()
                end
            end
            bytes_read = input_size * 4 + weight_size * 2 + T * 4
            bytes_write = output_size * 2
            total_bytes = Float64((bytes_read + bytes_write) * repeat)
            bw_gb_s = total_bytes / time
            @printf("bgmv_expand | block_size %4d | add_to_output=%s  avg latency: %.3f us | bandwidth (approx): %.1f GB/s\n",
                    block_size, add_to_output ? "true" : "false", Float32(time * 1.0f-3) / repeat, bw_gb_s)
        end
    else
        println(stderr, "Unknown op '", op, "'")
        usage()
        exit(1)
    end
    @printf("------------------------------------------------------------------\n")
end

main(ARGS)
