# moe-combine: weighted bf16 combine of top-k expert outputs (MoE combine).
# Ported from moe-combine-cuda (no -omp). The original is an MPI program with
# one rank per GPU that maps peer buffers through CUDA IPC; JACC has no peer
# access, so this port is the single-rank run (what the CUDA binary does when
# started without mpirun): every expert lives on rank 0, no rendezvous kernel.
# Usage: julia --project=../jacc-common main.jl [--tokens N] [--hidden N]
#        [--topk 1|2|4|8] [--experts N] [--iters N] [--warmup N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const V4 = NTuple{4, VecElement{UInt32}}  # eight bf16 values, one 16-byte load

# ---- reference.hpp ----
@inline function stage_mod(rank::Int32, slot::Int32, h::Int32)
    m = Int64(rank + Int32(1)) * 17 + Int64(slot) * 3 + Int64(h % Int32(251))
    return (m % 251) % Int32
end
@inline stage_unit(rank, slot, h) = Float32(stage_mod(rank, slot, h)) / 251.0f0
@inline weight_of(token::Int32, k::Int32, topk::Int32) =
    Float32((token * topk + k) % Int32(7) + Int32(1)) / 8.0f0
@inline function f32_to_bf16(x::Float32)
    bits = reinterpret(UInt32, x)
    lsb = (bits >> 16) & 0x1
    return ((bits + 0x7fff + lsb) >> 16) % UInt16
end
@inline bf16_to_f32(b::UInt16) = reinterpret(Float32, UInt32(b) << 16)

function route_mix(x::UInt64)
    x ⊻= x >> 30
    x *= 0xbf58476d1ce4e5b9
    x ⊻= x >> 27
    x *= 0x94d049bb133111eb
    x ⊻= x >> 31
    return x
end

struct CombineRoute
    world::Int; tokens::Int; topk::Int; hidden::Int; experts::Int
    dest::Vector{Int32}; slot::Vector{Int32}; recv::Vector{Int32}
end
index(r::CombineRoute, src, token, k) = (src * r.tokens + token) * r.topk + k + 1

function build_route(world, tokens, topk, hidden, experts)
    n = world * tokens * topk
    r = CombineRoute(world, tokens, topk, hidden, experts,
                     zeros(Int32, n), zeros(Int32, n), zeros(Int32, world))
    pool = experts * world
    need = min(topk, pool)
    picked = Int[]
    for src in 0:world-1, token in 0:tokens-1
        state = route_mix((UInt64(UInt32(src)) << 32) | UInt64(UInt32(token)))
        empty!(picked)
        while length(picked) < need
            state = route_mix(state + 0x9e3779b97f4a7c15)
            expert = Int(state % UInt64(pool))
            expert in picked || push!(picked, expert)
        end
        for k in 0:topk-1
            id = index(r, src, token, k)
            if k >= length(picked)
                r.dest[id] = -1; r.slot[id] = -1
                continue
            end
            dest = picked[k+1] ÷ experts
            seen = false
            for prev in 0:k-1
                seen = seen || r.dest[index(r, src, token, prev)] == dest
            end
            if seen
                r.dest[id] = -1; r.slot[id] = -1
            else
                r.dest[id] = dest
                r.slot[id] = r.recv[dest+1]
                r.recv[dest+1] += 1
            end
        end
    end
    return r
end

function remote_slots(r::CombineRoute, rank)
    n = 0
    for token in 0:r.tokens-1, k in 0:r.topk-1
        d = r.dest[index(r, rank, token, k)]
        (d >= 0 && d != rank) && (n += 1)
    end
    return n
end
algo_bytes_of(r, rank) = Float64(r.recv[rank+1]) * r.hidden * 2
fabric_bytes_of(r, rank) = Float64(remote_slots(r, rank)) * r.hidden * 2

function max_abs_error(r::CombineRoute, rank, got::Vector{UInt16}, checked)
    err = 0.0
    function consider(token)
        for h in 0:r.hidden-1
            acc = 0.0f0
            for k in 0:r.topk-1
                id = index(r, rank, token, k)
                r.dest[id] < 0 && continue
                x = bf16_to_f32(f32_to_bf16(stage_unit(r.dest[id], r.slot[id], Int32(h))))
                acc += weight_of(Int32(token), Int32(k), Int32(r.topk)) * x
            end
            expect = bf16_to_f32(f32_to_bf16(acc))
            actual = bf16_to_f32(got[token * r.hidden + h + 1])
            diff = abs(Float64(actual) - Float64(expect))
            isfinite(diff) || return diff
            err = max(err, diff)
        end
        return 0.0
    end
    n = min(checked, r.tokens)
    for token in 0:n-1
        bad = consider(token)
        isfinite(bad) || return bad
    end
    if r.tokens > n
        bad = consider(r.tokens - 1)
        isfinite(bad) || return bad
    end
    return err
end

# ---- combine.cuh ----
# One work item per (token, 8-value vector); CUDA's grid-stride loops over
# tokens and vectors become the range. Single rank: stage[td[k]] is `stage`.
@inline function combine_kernel(i, ::Val{K}, hidden::Int32, dest, slot, stage, out) where {K}
    nvec = hidden >> 3
    token, vec = divrem((i - 1) % Int32, nvec)
    acc = ntuple(_ -> 0.0f0, Val(8))
    @inbounds for k in Int32(0):Int32(K - 1)
        td = dest[token * Int32(K) + k + Int32(1)]
        td < Int32(0) && continue
        ts = slot[token * Int32(K) + k + Int32(1)]
        raw = stage[ts * nvec + vec + Int32(1)]
        w = weight_of(token, k, Int32(K))
        acc = add8(acc, w, raw)
    end
    @inbounds out[i] = store8(acc)
    return nothing
end

# acc[j] += w * x[j] over the eight decoded bf16 values (decode8).
@inline add8(acc, w, raw) = ntuple(Val(8)) do j
    word = raw[(j - 1) >> 1 + 1].value
    x = bf16_to_f32((isodd(j) ? word : word >> 16) % UInt16)
    acc[j] + w * x
end
@inline store8(acc) = ntuple(Val(4)) do j
    VecElement(UInt32(f32_to_bf16(acc[2j-1])) | (UInt32(f32_to_bf16(acc[2j])) << 16))
end

@inline function fill_stage(i, rank::Int32, hidden::Int32, stage)
    i0 = (i - 1) % Int32
    s, h = divrem(i0, hidden)
    @inbounds stage[i] = f32_to_bf16(stage_unit(rank, s, h))
    return nothing
end

function intarg(text, name, lo, hi)
    v = tryparse(Int, text)
    if v === nothing || v < lo || v > hi
        println(stderr, "invalid $name: $text")
        exit(1)
    end
    return v
end

function main(args)
    tokens, hidden, topk, experts, iterations, warmup = 4096, 7168, 8, 32, 100, 100
    i = 1
    while i <= length(args)
        has_value = i + 1 <= length(args)
        a = args[i]
        if has_value && a == "--tokens"
            tokens = intarg(args[i += 1], "token count", 1, 1 << 20)
        elseif has_value && a == "--hidden"
            hidden = intarg(args[i += 1], "hidden size", 8, 16384)
        elseif has_value && a == "--topk"
            topk = intarg(args[i += 1], "top-k", 1, 8)
        elseif has_value && a == "--experts"
            experts = intarg(args[i += 1], "experts per rank", 1, 4096)
        elseif has_value && a == "--iters"
            iterations = intarg(args[i += 1], "iteration count", 1, 100000)
        elseif has_value && a == "--warmup"
            warmup = intarg(args[i += 1], "warmup count", 0, 100000)
        else
            println(stderr, "usage: main.jl [--tokens N] [--hidden N] [--topk 1|2|4|8] ",
                    "[--experts N] [--iters N] [--warmup N]")
            exit(1)
        end
        i += 1
    end
    if hidden % 8 != 0
        println(stderr, "hidden size must be a multiple of 8"); exit(1)
    end
    if !(topk in (1, 2, 4, 8))
        println(stderr, "topk must be 1, 2, 4, or 8"); exit(1)
    end
    world, rank = 1, 0

    route = build_route(world, tokens, topk, hidden, experts)
    slots = Int(route.recv[rank+1])
    nvec = hidden ÷ 8
    base = index(route, rank, 0, 0)
    map_n = tokens * topk
    dest = JACC.array(route.dest[base:base+map_n-1])
    slot = JACC.array(route.slot[base:base+map_n-1])
    stage16 = JACC.array(UInt16, max(slots * hidden, 8))
    out = JACC.array(V4, tokens * nvec)

    slots > 0 && JACC.parallel_for(range = slots * hidden, f = fill_stage,
        args = (Int32(rank), Int32(hidden), stage16), shmem_size = 0)
    stage = reinterpret(V4, stage16)

    kv = Val(topk)
    step() = (JACC.parallel_for(range = tokens * nvec, f = combine_kernel,
                  args = (kv, Int32(hidden), dest, slot, stage, out), sync = true, shmem_size = 0); nothing)
    step()  # JIT warm-up
    for _ in 1:warmup
        step()
    end
    t0 = time_ns()
    for _ in 1:iterations
        step()
    end
    t1 = time_ns()
    ms = (t1 - t0) / 1e6 / iterations

    hostv = Vector{V4}(undef, tokens * nvec)
    copyto!(hostv, out)
    host = collect(reinterpret(UInt16, hostv))
    err = max_abs_error(route, rank, host, 8)
    pass = isfinite(err) && err < 2.0e-2

    seconds = ms / 1e3
    println("device: JACC backend ", JACC.backend)
    @printf("ranks: %d  tokens: %d  hidden: %d  topk: %d  experts_per_rank: %d\n",
            world, tokens, hidden, topk, experts)
    println("transport: peer")
    @printf("recv_tokens: %d  iterations: %d  warmup: %d\n", route.recv[rank+1], iterations, warmup)
    @printf("kernel: %.6f ms\n", ms)
    @printf("algo_bandwidth: %.3f GB/s\n", algo_bytes_of(route, rank) / 1e9 / seconds)
    @printf("fabric_bandwidth: %.3f GB/s\n", fabric_bytes_of(route, rank) / 1e9 / seconds)
    @printf("max_abs_error: %.3e\n", err)
    println("moe-combine: ", pass ? "PASS" : "FAIL")
    pass || exit(1)
end

main(ARGS)
