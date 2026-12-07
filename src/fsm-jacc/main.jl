# fsm: genetic algorithm searching finite-state machines that predict a
# binary trace. Ported from fsm-cuda.
# Usage: julia --project=../jacc-common main.jl <trace_length>
#
# The CUDA kernel runs each block's generations in one launch with
# __syncthreads between phases; here each phase of a generation is a launch
# (evaluate, select best per block, mutate/crossover, update the loop flag)
# and the host loops until no block is alive. Blocks run in batches so the
# per-thread 32 KB state tables fit in device memory.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const REPEAT = 10
const SEED = UInt32(1234)
const FSMSIZE = 8
const TABSIZE = 32768
const POPCNT = 1024
const POPSIZE = 256
const CUTOFF = 1
const BATCH = 128  # blocks per batch: 128 * 256 * 32 KB = 1 GiB of state tables

@inline function lcg!(rndstate, id)
    @inbounds s = (UInt32(26757677) * rndstate[id] + UInt32(1)) % UInt32(2147483648)
    @inbounds rndstate[id] = s
    return s
end

# Kernel start: block flags and per-thread random state and initial FSM.
@inline function init_kernel(t, b0::Int32, rndstate, fsm, oldmax, same, alive, gens)
    id = (t - 1) % Int32 + b0 * Int32(POPSIZE)  # global thread id
    b = id ÷ Int32(POPSIZE) + Int32(1)
    if id % Int32(POPSIZE) == 0
        @inbounds oldmax[b] = 0
        @inbounds same[b] = 0
        @inbounds alive[b] = 0x01
        @inbounds gens[b] = 0
    end
    @inbounds rndstate[id + 1] = SEED ⊻ (id % UInt32)
    lcg!(rndstate, id + 1)
    for i in 1:2 * FSMSIZE
        @inbounds fsm[id * 2 * FSMSIZE + i] = (lcg!(rndstate, id + 1) & UInt32(FSMSIZE - 1)) % UInt8
    end
    return nothing
end

# Evaluate each thread's FSM over the trace; state tables are interleaved by thread.
@inline function eval_kernel(t, b0::Int32, nb::Int, length::Int32, data, state, fsm, hits, alive)
    tl = t - 1
    id = tl % Int32 + b0 * Int32(POPSIZE)
    @inbounds alive[id ÷ Int32(POPSIZE) + 1] == 0x00 && return nothing
    packed = UInt64(0)  # the 16 transitions (3 bits each) as nibbles, kept in registers
    for i in 0:2 * FSMSIZE - 1
        @inbounds packed |= UInt64(fsm[id * 2 * FSMSIZE + i + 1]) << (4 * i)
    end
    for pc in 0:TABSIZE - 1
        @inbounds state[tl + pc * nb + 1] = 0x00
    end
    misses = Int32(0)
    for i in Int32(1):length
        @inbounds d = Int32(data[i])
        pc = (d >> 1) & Int32(TABSIZE - 1)
        bit = d & Int32(1)
        @inbounds s = Int32(state[tl + pc * nb + 1])
        misses += bit ⊻ (s & Int32(1))
        @inbounds state[tl + pc * nb + 1] = ((packed >> (4 * (s + s + bit))) & 0xf) % UInt8
    end
    @inbounds hits[id + 1] = length - misses
    return nothing
end

# Per block: best hits and the highest thread id reaching it (atomicMax pair),
# generation count, and the improvement bookkeeping of the best thread.
@inline function select_kernel(bl, b0::Int32, smax, sbest, hits, oldmax, same, alive, gens)
    b = (bl - 1) % Int32 + b0 + Int32(1)
    @inbounds alive[b] == 0x00 && return nothing
    base = (b - Int32(1)) * Int32(POPSIZE)
    m = Int32(0)
    for t in Int32(1):Int32(POPSIZE)
        @inbounds m = max(m, hits[base + t])
    end
    sb = Int32(0)
    for t in Int32(0):Int32(POPSIZE - 1)
        @inbounds hits[base + t + 1] == m && (sb = t)
    end
    @inbounds begin
        smax[b] = m
        sbest[b] = sb
        gens[b] += Int32(1)
        same[b] += 0x01
        if oldmax[b] < m
            oldmax[b] = m
            same[b] = 0x00
        end
    end
    return nothing
end

@inline function breed_kernel(t, b0::Int32, rndstate, fsm, sbest, alive)
    id = (t - 1) % Int32 + b0 * Int32(POPSIZE)
    b = id ÷ Int32(POPSIZE) + Int32(1)
    @inbounds alive[b] == 0x00 && return nothing
    tid = id % Int32(POPSIZE)
    @inbounds sb = sbest[b]
    bit = false
    if sb != tid
        # select 1/8 of threads for mutation (best FSM does crossover)
        (lcg!(rndstate, id + 1) & UInt32(7)) == 0 && (bit = true)
    end
    nxt = ((b - Int32(1)) * Int32(POPSIZE) + sb) * Int32(2 * FSMSIZE)
    own = id * Int32(2 * FSMSIZE)
    for i in 1:2 * FSMSIZE
        rnd = lcg!(rndstate, id + 1) & lcg!(rndstate, id + 1)
        if tid != sb
            @inbounds n = UInt32(fsm[nxt + i])
            @inbounds f = UInt32(fsm[own + i])
            v = bit ? (n ⊻ rnd) & UInt32(FSMSIZE - 1) : (f & rnd) | (n & ~rnd)
            @inbounds fsm[own + i] = v % UInt8
        end
    end
    return nothing
end

@inline function loop_kernel(bl, b0::Int32, same, alive)
    b = (bl - 1) % Int32 + b0 + Int32(1)
    @inbounds alive[b] != 0x00 && same[b] >= CUTOFF && (alive[b] = 0x00)
    return nothing
end

# MaxKernel plus the block results: atomicMax of (hits << 32) + block id, and
# the generation counter, reduced serially over the blocks.
@inline function max_kernel(i, best, smax, sbest, fsm, gens)
    myresult = UInt64(0)
    g = Int32(0)
    for b in 1:POPCNT
        @inbounds myresult = max(myresult, (UInt64(smax[b]) << 32) + UInt64(b - 1))
        @inbounds g += gens[b]
    end
    id = Int32(myresult & 0xffffffff)
    @inbounds best[1] = id
    @inbounds best[2] = Int32(myresult >> 32)
    @inbounds best[3] = g
    @inbounds src = (id * Int32(POPSIZE) + sbest[id + 1]) * Int32(2 * FSMSIZE)
    for i in 1:2 * FSMSIZE
        @inbounds best[i + 3] = Int32(fsm[src + i])
    end
    return nothing
end

function fsm_run!(length::Int32, d)
    nb = BATCH * POPSIZE
    for b0 in Int32(0):Int32(BATCH):Int32(POPCNT - 1)
        JACC.parallel_for(range = nb, f = init_kernel,
                          args = (b0, d.rndstate, d.fsm, d.oldmax, d.same, d.alive, d.gens),
                          sync = false, threads = POPSIZE, shmem_size = 0)
        while true
            JACC.parallel_for(range = nb, f = eval_kernel,
                              args = (b0, nb, length, d.data, d.state, d.fsm, d.hits, d.alive),
                              sync = false, threads = POPSIZE, shmem_size = 0)
            JACC.parallel_for(range = BATCH, f = select_kernel,
                              args = (b0, d.smax, d.sbest, d.hits, d.oldmax, d.same, d.alive, d.gens),
                              sync = false, shmem_size = 0)
            JACC.parallel_for(range = nb, f = breed_kernel,
                              args = (b0, d.rndstate, d.fsm, d.sbest, d.alive),
                              sync = false, threads = POPSIZE, shmem_size = 0)
            JACC.parallel_for(range = BATCH, f = loop_kernel, args = (b0, d.same, d.alive),
                              sync = false, shmem_size = 0)
            any(!=(0x00), Array(view(d.alive, b0 + 1:b0 + BATCH))) || break
        end
    end
    JACC.parallel_for(range = 1, f = max_kernel, args = (d.best, d.smax, d.sbest, d.fsm, d.gens),
                      sync = false, shmem_size = 0)
end

function main(args)
    if length(args) != 1
        println(stderr, "usage: main.jl trace_length")
        exit(255)
    end
    len = parse(Int32, args[1])
    @assert 0 < len

    data = Vector{UInt16}(undef, len)
    g = CRand(123)
    for i in 1:len
        data[i] = crand(g) % UInt16
    end

    @printf("%d\t#kernel execution times\n", REPEAT)
    @printf("%d\t#fsm size\n", FSMSIZE)
    @printf("%d\t#entries\n", len)
    @printf("%d\t#tab size\n", TABSIZE)
    @printf("%d\t#blocks\n", POPCNT)
    @printf("%d\t#threads\n", POPSIZE)
    @printf("%d\t#cutoff\n", CUTOFF)

    d = (data = JACC.array(data),
         best = JACC.zeros(Int32, FSMSIZE * 2 + 3),
         rndstate = JACC.zeros(UInt32, POPCNT * POPSIZE),
         fsm = JACC.zeros(UInt8, POPCNT * POPSIZE * FSMSIZE * 2),
         hits = JACC.zeros(Int32, POPCNT * POPSIZE),
         state = JACC.zeros(UInt8, BATCH * POPSIZE * TABSIZE),
         same = JACC.zeros(UInt8, POPCNT), alive = JACC.zeros(UInt8, POPCNT),
         smax = JACC.zeros(Int32, POPCNT), sbest = JACC.zeros(Int32, POPCNT),
         oldmax = JACC.zeros(Int32, POPCNT), gens = JACC.zeros(Int32, POPCNT))

    fsm_run!(min(len, Int32(64)), d)  # JIT warm-up on a short trace
    JACC.synchronize()

    start = time_ns()
    for _ in 1:REPEAT
        fill!(d.best, Int32(0))  # cudaMemset
        fsm_run!(len, d)
    end
    JACC.synchronize()
    avg_runtime = (time_ns() - start) * 1e-9 / REPEAT
    @printf("%.6f\t#runtime [s]\n", avg_runtime)

    best = Array(d.best)
    besthits = best[2]
    generations = best[3]
    @printf("%.6f\t#throughput [Gtr/s]\n", 1e-9 * POPSIZE * generations * len / avg_runtime)

    # evaluate saturating up/down counter
    fsm = zeros(UInt8, FSMSIZE * 2)
    for i in 0:FSMSIZE - 1
        fsm[i * 2 + 1] = (i - 1) % UInt8
        fsm[i * 2 + 2] = (i + 1) % UInt8
    end
    fsm[1] = 0
    fsm[(FSMSIZE - 1) * 2 + 2] = FSMSIZE - 1
    state = zeros(UInt8, TABSIZE)
    misses = 0
    for i in 1:len
        d_ = Int(data[i])
        pc = (d_ >> 1) & (TABSIZE - 1)
        bit = d_ & 1
        s = Int(state[pc + 1])
        misses += bit ⊻ (((s + s) ÷ FSMSIZE) & 1)
        state[pc + 1] = fsm[s + s + bit + 1]
    end
    @printf("%d\t#sudcnt hits\n", len - misses)
    @printf("%d\t#GAfsm hits\n", besthits)

    @printf("%.3f%%\t#sudcnt hits\n", 100.0 * (len - misses) / len)
    @printf("%.3f%%\t#GAfsm hits\n\n", 100.0 * besthits / len)

    # verify result
    for i in 1:FSMSIZE * 2
        fsm[i] = best[i + 3] % UInt8
    end
    fill!(state, 0)
    misses = 0
    for i in 1:len
        d_ = Int(data[i])
        pc = (d_ >> 1) & (TABSIZE - 1)
        bit = d_ & 1
        s = Int(state[pc + 1])
        misses += bit ⊻ (s & 1)
        state[pc + 1] = fsm[s + s + bit + 1]
    end

    ok = (len - misses) == besthits
    println(ok ? "PASS" : "FAIL")
    return 0
end

main(ARGS)
