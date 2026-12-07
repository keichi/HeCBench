# pns: Petri net simulation (Parboil-style), one trajectory per CUDA block.
# Ported from pns-cuda. Usage: julia --project=../jacc-common main.jl N S T
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_DEVICE_MEM = 750000000
const BLOCK_SIZE = Int32(256)
const BLOCK_SIZE_BITS = 8
const MERS_N = Int32(624)
const MERS_M = Int32(397)
const UPPER_MASK = 0x80000000
const LOWER_MASK = 0x7fffffff
const MERS_A = 0x9908B0DF

# The CUDA kernel runs each trajectory in one 256-thread block, with the
# Mersenne Twister state in shared memory and __syncthreads between the
# phases of every transition firing. JACC has no block cooperation, so each
# phase is one launch over (block, thread) work items, with the state that
# crosses a phase in global scratch: mt (624 words per block), and per
# thread the enable flag and the two markings read. The places are the bytes
# of the first NSQUARE2/4 ints of each block's slice of g_s (read as Int8,
# the device's signed char), followed by the conflict array (NSQUARE2 ints).
# Racy byte updates between threads of a block stay non-atomic, as in CUDA.

# RandomInit (thread 0's loop); one work item per block.
@inline function random_init(b, mt, seed::UInt32)
    base = (b - 1) * MERS_N
    @inbounds mt[base + 1] = UInt32(b - 1) + seed
    @inbounds for i in Int32(1):(MERS_N - Int32(1))
        p = mt[base + i]
        mt[base + i + 1] = UInt32(1812433253) * (p ⊻ (p >> 30)) + UInt32(i)
    end
    return nothing
end

# BRandom: the four parallel steps regenerate the state exactly as the
# sequential MT19937 twist does (the tempered value is discarded there).
@inline function brandom(b, mt)
    base = (b - 1) * MERS_N
    @inbounds for i in Int32(0):(MERS_N - Int32(1))
        y = (mt[base + i + 1] & UPPER_MASK) | (mt[base + (i + Int32(1)) % MERS_N + 1] & LOWER_MASK)
        mt[base + i + 1] = mt[base + (i + MERS_M) % MERS_N + 1] ⊻ (y >> 1) ⊻ ((y & 1) != 0 ? MERS_A : UInt32(0))
    end
    return nothing
end

# initialize_grid: every place holds one token (0x01010101 per int).
@inline function init_places(k, g_s, nints::Int32, stride::Int32)
    b, w = divrem((k - 1) % Int32, nints)
    @inbounds g_s[b * stride + w + Int32(1)] = Int32(0x01010101)
    return nothing
end

@inline function transition_of(mt, b::Int32, t::Int32, phase::Int32, N::Int32)
    NSQUARE2 = (N + N) * N
    val = Int32(@inbounds(mt[b * MERS_N + t + phase * BLOCK_SIZE + Int32(1)]) % UInt32(NSQUARE2))
    tr, tc = divrem(val, N)
    val1 = tr == Int32(0) ? (N + N) - Int32(1) : tr - Int32(1)
    val2 = (tr & Int32(1)) != Int32(0) ? (tc == N - Int32(1) ? Int32(0) : tc + Int32(1)) : tc
    val3 = tr == (N + N) - Int32(1) ? Int32(0) : tr + Int32(1)
    return tr, tc, val1, val2, val3
end

# fire_transition, part before the first __syncthreads
@inline function fire_check(k, places, g_s, mt, upd, m1, m2, N::Int32, stride::Int32,
                            phase::Int32, step::Int32, thd_thrd::Int32)
    b, t = divrem((k - 1) % Int32, BLOCK_SIZE)
    to_update = Int32(0)
    if t < thd_thrd
        tr, tc, val1, val2, val3 = transition_of(mt, b, t, phase, N)
        pbase = Int32(4) * b * stride
        @inbounds mark1 = places[pbase + val1 * N + val2 + Int32(1)]
        @inbounds mark2 = places[pbase + tr * N + tc + Int32(1)]
        if mark1 > Int8(0) && mark2 > Int8(0)
            to_update = Int32(1)
            cbase = b * stride + (((N + N) * N) >> 2)
            @inbounds g_s[cbase + tr * N + tc + Int32(1)] = step
        end
        @inbounds m1[k] = mark1
        @inbounds m2[k] = mark2
    end
    @inbounds upd[k] = to_update
    return nothing
end

# between the first and second __syncthreads: conflict resolution, take tokens
@inline function fire_take(k, places, g_s, mt, upd, m1, m2, N::Int32, stride::Int32,
                           phase::Int32, step::Int32)
    @inbounds upd[k] == Int32(0) && return nothing
    b, t = divrem((k - 1) % Int32, BLOCK_SIZE)
    tr, tc, val1, val2, val3 = transition_of(mt, b, t, phase, N)
    cbase = b * stride + (((N + N) * N) >> 2)
    # If there are conflicts, transitions on even/odd rows are kept when the step is even/odd
    @inbounds to_update = ((step & Int32(1)) == (tr & Int32(1))) ||
        (g_s[cbase + val1 * N + val2 + Int32(1)] != step &&
         g_s[cbase + val3 * N + (val2 == Int32(0) ? N - Int32(1) : val2 - Int32(1)) + Int32(1)] != step)
    if to_update
        pbase = Int32(4) * b * stride
        @inbounds places[pbase + val1 * N + val2 + Int32(1)] = m1[k] - Int8(1)  # the place above
        @inbounds places[pbase + tr * N + tc + Int32(1)] = m2[k] - Int8(1)  # the place on the left
    else
        @inbounds upd[k] = Int32(0)
    end
    return nothing
end

# after the second __syncthreads: put tokens
@inline function fire_put(k, places, mt, upd, N::Int32, stride::Int32, phase::Int32)
    @inbounds upd[k] == Int32(0) && return nothing
    b, t = divrem((k - 1) % Int32, BLOCK_SIZE)
    tr, tc, val1, val2, val3 = transition_of(mt, b, t, phase, N)
    pbase = Int32(4) * b * stride
    @inbounds places[pbase + val3 * N + val2 + Int32(1)] += Int8(1)  # the place below
    @inbounds places[pbase + tr * N + (tc == N - Int32(1) ? Int32(0) : tc + Int32(1)) + Int32(1)] += Int8(1)  # the place on the right
    return nothing
end

@inline function accum(sum::Float32, mx::Int32, data::Int32)
    Base.Cartesian.@nexprs 4 s -> begin
        temp = (data >> (8 * (s - 1))) & Int32(0x0FF)
        sum += Float32(temp * temp)
        mx = mx < temp ? temp : mx
    end
    return sum, mx
end

# compute_reward_stat, per-thread part (before the block reduction)
@inline function reward_partial(k, g_s, psum, pmax, NSQUARE2::Int32, stride::Int32)
    b, t = divrem((k - 1) % Int32, BLOCK_SIZE)
    base = b * stride
    sum = 0.0f0
    mx = Int32(0)
    loop_num = NSQUARE2 >> (BLOCK_SIZE_BITS + 2)
    @inbounds for i in Int32(0):(loop_num - Int32(1))
        sum, mx = accum(sum, mx, g_s[base + t + (i << BLOCK_SIZE_BITS) + Int32(1)])
    end
    i = (NSQUARE2 >> 2) & Int32(0x0FF)
    if t <= i - Int32(1)
        @inbounds sum, mx = accum(sum, mx, g_s[base + t + loop_num * BLOCK_SIZE + Int32(1)])
    end
    @inbounds psum[k] = sum
    @inbounds pmax[k] = mx
    return nothing
end

# compute_reward_stat, the block's tree reduction in its order; one item per block
@inline function reward_reduce(b, psum, pmax, g_vars, g_maxs, NSQUARE2::Int32)
    base = (b - 1) * BLOCK_SIZE
    i = BLOCK_SIZE >> 1
    @inbounds while i > Int32(0)
        for t in Int32(1):i
            psum[base + t] += psum[base + t + i]
            pmax[base + t] = max(pmax[base + t] % UInt32, pmax[base + t + i] % UInt32) % Int32
        end
        i >>= 1
    end
    @inbounds g_vars[b] = psum[base + 1] / Float32(NSQUARE2) - 1.0f0  # D(X)=E(X^2)-E(X)^2, E(X)=1
    @inbounds g_maxs[b] = pmax[base + 1]
    return nothing
end

# PetrinetKernel<<<nblocks, 256>>>(g_s, g_v, g_m, n, s, seed)
function petrinet!(nblocks, buf, n, s, seed)
    (; g_s, places, mt, upd, m1, m2, psum, pmax, g_vars, g_maxs) = buf
    N = Int32(n)
    NSQUARE2 = N * N * Int32(2)
    stride = (NSQUARE2 >> 2) + NSQUARE2
    items = nblocks * Int(BLOCK_SIZE)
    pf = (r, f, args) -> JACC.parallel_for(range = r, f = f, args = args, sync = false,
                                          threads = Int(BLOCK_SIZE), shmem_size = 0)
    pf(nblocks * Int(NSQUARE2 >> 2), init_places, (g_s, NSQUARE2 >> 2, stride))
    pf(nblocks, random_init, (mt, seed % UInt32))
    step = Int32(0)
    while step < s
        pf(nblocks, brandom, (mt,))  # select the next MERS_N (624) transitions
        # 256, 256 and 112 transitions
        for (phase, inc, thd) in ((0, 7, BLOCK_SIZE), (1, 11, BLOCK_SIZE), (2, 13, MERS_N - (BLOCK_SIZE << 1)))
            st = step + Int32(inc)
            pf(items, fire_check, (places, g_s, mt, upd, m1, m2, N, stride, Int32(phase), st, thd))
            pf(items, fire_take, (places, g_s, mt, upd, m1, m2, N, stride, Int32(phase), st))
            pf(items, fire_put, (places, mt, upd, N, stride, Int32(phase)))
        end
        step += MERS_N >> 1
    end
    pf(items, reward_partial, (g_s, psum, pmax, NSQUARE2, stride))
    pf(nblocks, reward_reduce, (psum, pmax, g_vars, g_maxs, NSQUARE2))
end

function alloc_buffers(n, block_num)
    NSQUARE2 = n * n * 2
    g_s = JACC.zeros(Int32, ((NSQUARE2 >> 2) + NSQUARE2) * block_num)  # cudaMalloc: zeros here
    items = block_num * Int(BLOCK_SIZE)
    return (g_s = g_s, places = reinterpret(Int8, g_s), mt = JACC.zeros(UInt32, block_num * MERS_N),
            upd = JACC.zeros(Int32, items), m1 = JACC.zeros(Int8, items), m2 = JACC.zeros(Int8, items),
            psum = JACC.zeros(Float32, items), pmax = JACC.zeros(Int32, items),
            g_vars = JACC.zeros(Float32, block_num), g_maxs = JACC.zeros(Int32, block_num))
end

function PetrinetOnDevice(N, S, T, h_vars, h_maxs)
    NSQUARE2 = N * (N + N)
    unit_size = Int32(NSQUARE2 * (4 + 1) + 4 + 4)
    block_num = MAX_DEVICE_MEM ÷ unit_size
    @printf("Number of thread blocks: %d\n", block_num)
    buf = alloc_buffers(N, block_num)
    ktime = 0
    p = 0
    i = 0
    while i < T - block_num
        ktime += elapsed_ns(() -> petrinet!(block_num, buf, N, S, 5489 * (i + 1)))
        copyto!(h_maxs, p + 1, Array(buf.g_maxs), 1, block_num)
        copyto!(h_vars, p + 1, Array(buf.g_vars), 1, block_num)
        p += block_num
        i += block_num
    end
    ktime += elapsed_ns(() -> petrinet!(T - i, buf, N, S, 5489 * (i + 1)))
    copyto!(h_maxs, p + 1, Array(buf.g_maxs), 1, T - i)
    copyto!(h_vars, p + 1, Array(buf.g_vars), 1, T - i)
    for (k, a) in pairs(buf)
        k === :places || finalize(a)  # places shares g_s's memory
    end
    return ktime
end

function compute_statistics(h_vars, h_maxs, T)
    sum = 0.0f0
    sum_vars = 0.0f0
    sum_max = 0.0f0
    sum_max_vars = 0.0f0
    for i in 1:T
        sum += h_vars[i]
        sum_vars += h_vars[i] * h_vars[i]
        sum_max += Float32(h_maxs[i])
        sum_max_vars += Float32(h_maxs[i] * h_maxs[i])
    end
    r1 = sum / T
    r2 = sum_vars / T - r1 * r1
    r3 = sum_max / T
    r4 = sum_max_vars / T - r3 * r3
    return (r1, r2, r3, r4)
end

function main(args)
    if length(args) < 3
        @printf("Usage: %s N S T\n", PROGRAM_FILE)
        print("N: the place-transition grid is 2nX2n\nS: the maximum steps in a trajectory\nT: number of trajectories\n")
        exit(255)
    end
    N = parse(Int, args[1]); N < 1 && exit(255)
    S = parse(Int, args[2]); S < 1 && exit(255)
    T = parse(Int, args[3]); T < 1 && exit(255)

    h_vars = zeros(Float32, T)
    h_maxs = zeros(Int32, T)

    # JIT warm-up of all kernels on a tiny grid with its own buffers (the
    # conflict arrays carry over between launches, so the real ones stay untouched)
    petrinet!(1, alloc_buffers(2, 1), 2, 1, 1)
    JACC.synchronize()

    start = time_ns()
    ktime = PetrinetOnDevice(N, S, T, h_vars, h_maxs)
    t = time_ns() - start

    @printf("Total kernel execution time: %.2f s\n", ktime * 1e-9)
    @printf("Total device execution time: %.2f s\n", t * 1e-9)

    results = compute_statistics(h_vars, h_maxs, T)
    @printf("petri N=%d S=%d T=%d\n", N, S, T)
    @printf("mean_vars: %f    var_vars: %f\n", results[1], results[2])
    @printf("mean_maxs: %f    var_maxs: %f\n", results[3], results[4])
end

main(ARGS)
