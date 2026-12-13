# is: NAS Parallel Benchmarks IS (integer sort, class S): key ranking by
# counting with atomics and block scans in shared memory, partial and full
# verification. Ported from is-cuda (there is no -omp version); the block
# scans and the verify reduction keep CUDA's structure with JACC.shared.
# Usage: julia --project=../jacc-common main.jl <threads per block for create_seq> <... for rank> <... for verify>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# class S (is.h default; the CMake build sets no CLASS)
const CLASS = 'S'
const TOTAL_KEYS_LOG_2 = 16
const MAX_KEY_LOG_2 = 11
const TOTAL_KEYS = Int32(1) << TOTAL_KEYS_LOG_2
const MAX_KEY = Int32(1) << MAX_KEY_LOG_2
const NUM_KEYS = TOTAL_KEYS
const SIZE_OF_BUFFERS = NUM_KEYS
const MAX_ITERATIONS = 24
const TEST_ARRAY_SIZE = 5

const S_test_index_array = Int32[48427, 17148, 23627, 62548, 4431]
const S_test_rank_array = Int32[0, 18, 346, 64917, 65463]

const R23 = 0.5^23
const R46 = R23 * R23
const T23 = 2.0^23
const T46 = T23 * T23

# Template for JACC.shared: every entry the kernels read is written first
struct ZeroTemplate <: AbstractVector{Int32}
    n::Int32
end
Base.size(t::ZeroTemplate) = (Int(t.n),)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

# randlc: returns (new X, R46 * X); C's `j = T1` truncates to int
@inline function randlc(X::Float64, A::Float64)
    T1 = R23 * A
    j = unsafe_trunc(Int32, T1)
    A1 = Float64(j)
    A2 = A - T23 * A1

    T1 = R23 * X
    j = unsafe_trunc(Int32, T1)
    X1 = Float64(j)
    X2 = X - T23 * X1
    T1 = A1 * X2 + A2 * X1

    j = unsafe_trunc(Int32, R23 * T1)
    T2 = Float64(j)
    Z = T1 - T23 * T2
    T3 = T23 * Z + A2 * X2
    j = unsafe_trunc(Int32, R46 * T3)
    T4 = Float64(j)
    X = T3 - T46 * T4
    return X, R46 * X
end

@inline function find_my_seed(kn::Int32, np::Int32, nn::Int64, s::Float64, a::Float64)
    kn == 0 && return s
    mq = (nn ÷ 4 + np - 1) ÷ np
    nq = mq * 4 * kn
    t1 = s
    t2 = a
    kk = nq
    while kk > 1
        ik = kk ÷ 2
        if 2 * ik == kk
            t2, _ = randlc(t2, t2)
            kk = ik
        else
            t1, _ = randlc(t1, t2)
            kk = kk - 1
        end
    end
    t1, _ = randlc(t1, t2)
    return t1
end

# one work item per CUDA thread: each generates its own run of keys
function create_seq_kernel(i, key_array, seed::Float64, a::Float64, amount_of_work::Int32)
    myid = (i - 1) % Int32
    num_procs = amount_of_work
    mq = (NUM_KEYS + num_procs - Int32(1)) ÷ num_procs
    k1 = mq * myid
    k2 = k1 + mq
    k2 > NUM_KEYS && (k2 = NUM_KEYS)
    s = find_my_seed(myid, num_procs, Int64(4) * NUM_KEYS, seed, a)
    an = a
    k = MAX_KEY ÷ Int32(4)
    for ii in k1:k2-Int32(1)
        s, x = randlc(s, an)
        s, r = randlc(s, an); x += r
        s, r = randlc(s, an); x += r
        s, r = randlc(s, an); x += r
        @inbounds key_array[ii+1] = unsafe_trunc(Int32, Float64(k) * x)
    end
    return nothing
end

function rank_kernel_1(i, key_array, partial_verify_vals, test_index_array, iteration::Int32)
    @inbounds begin
        key_array[iteration+1] = iteration
        key_array[iteration+MAX_ITERATIONS+1] = MAX_KEY - iteration
        for t in 1:TEST_ARRAY_SIZE
            partial_verify_vals[t] = key_array[test_index_array[t]+1]
        end
    end
    return nothing
end

rank_kernel_2(i, key_buff1) = (@inbounds key_buff1[i] = Int32(0); nothing)

function rank_kernel_3(i, key_buff_ptr, key_buff_ptr2)
    @inbounds k = key_buff_ptr2[i]
    @inbounds JACC.@atomic :monotonic key_buff_ptr[k+1] += Int32(1)
    return nothing
end

# block-wise inclusive Hillis-Steele scan in shared memory (in place: source
# and destiny are the same buffer, as in the original)
function rank_kernel_4(i, tmpl, source, destiny, sum, number_of_blocks::Int32, nt::Int32)
    shared_data = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    bid = i0 ÷ nt
    tid = i0 % nt
    @inbounds shared_data[tid+1] = Int32(0)
    position = nt + tid
    factor = MAX_KEY ÷ number_of_blocks
    start = factor * bid
    end_ = start + factor
    ii = start
    while ii < end_
        @inbounds shared_data[position+1] = source[ii+tid+1]
        offset = Int32(1)
        while offset < nt
            JACC.sync_workgroup()
            @inbounds t = shared_data[position+1] + shared_data[position-offset+1]
            JACC.sync_workgroup()
            @inbounds shared_data[position+1] = t
            offset <<= 1
        end
        prv_val = ii == start ? Int32(0) : (@inbounds destiny[ii])
        @inbounds destiny[ii+tid+1] = shared_data[position+1] + prv_val
        ii += nt
    end
    JACC.sync_workgroup()
    if tid == 0
        @inbounds sum[bid+1] = destiny[end_]
    end
    return nothing
end

# exclusive scan of the block sums (one block)
function rank_kernel_5(i, tmpl, source, destiny, nt::Int32)
    shared_data = shared_inline(tmpl)
    tid = (i - 1) % Int32
    @inbounds shared_data[tid+1] = Int32(0)
    position = nt + tid
    @inbounds shared_data[position+1] = source[tid+1]
    offset = Int32(1)
    while offset < nt
        JACC.sync_workgroup()
        @inbounds t = shared_data[position+1] + shared_data[position-offset+1]
        JACC.sync_workgroup()
        @inbounds shared_data[position+1] = t
        offset <<= 1
    end
    JACC.sync_workgroup()
    @inbounds destiny[tid+1] = shared_data[position]
    return nothing
end

function rank_kernel_6(i, source, destiny, offset, number_of_blocks::Int32, nt::Int32)
    i0 = (i - 1) % Int32
    bid = i0 ÷ nt
    tid = i0 % nt
    factor = MAX_KEY ÷ number_of_blocks
    start = factor * bid
    end_ = start + factor
    @inbounds s = offset[bid+1]
    ii = start
    while ii < end_
        @inbounds destiny[ii+tid+1] = source[ii+tid+1] + s
        ii += nt
    end
    return nothing
end

# partial verify (class S rule)
function rank_kernel_7(i, partial_verify_vals, key_buff_ptr, test_rank_array,
                       passed_verification_device, iteration::Int32)
    passed_verification = Int32(0)
    @inbounds for t in 0:TEST_ARRAY_SIZE-1
        k = partial_verify_vals[t+1]
        if Int32(0) < k && k <= NUM_KEYS - Int32(1)
            key_rank = key_buff_ptr[k]
            if t <= 2
                key_rank == test_rank_array[t+1] + iteration && (passed_verification += Int32(1))
            else
                key_rank == test_rank_array[t+1] - iteration && (passed_verification += Int32(1))
            end
        end
    end
    @inbounds passed_verification_device[1] += passed_verification
    return nothing
end

full_verify_kernel_1(i, key_array, key_buff2) = (@inbounds key_buff2[i] = key_array[i]; nothing)

function full_verify_kernel_2(i, key_buff2, key_buff_ptr_global, key_array)
    @inbounds value = key_buff2[i]
    # atomicAdd(..., -1) - 1: Atomix returns the new value
    index = @inbounds JACC.@atomic :monotonic key_buff_ptr_global[value+1] -= Int32(1)
    @inbounds key_array[index+1] = value
    return nothing
end

function full_verify_kernel_3(i, tmpl, key_array, global_aux, nt::Int32)
    shared_data = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    bid = i0 ÷ nt
    tid = i0 % nt
    g = i0 + Int32(1)
    if g < NUM_KEYS
        @inbounds shared_data[tid+1] = key_array[g] > key_array[g+1] ? Int32(1) : Int32(0)
    else
        @inbounds shared_data[tid+1] = Int32(0)
    end
    JACC.sync_workgroup()
    s = nt ÷ Int32(2)
    while s > 0
        if tid < s
            @inbounds shared_data[tid+1] += shared_data[tid+s+1]
        end
        JACC.sync_workgroup()
        s >>= 1
    end
    if tid == 0
        @inbounds global_aux[bid+1] = shared_data[1]
    end
    return nothing
end

blocks(work, tpb) = Int32(ceil(Float64(work) / Float64(tpb)))

function main(args)
    @printf("\n\n NAS Parallel Benchmarks 4.1 IS Benchmark\n\n")
    @printf(" Size:  %d  (class %c)\n", TOTAL_KEYS, CLASS)
    @printf(" Iterations:   %d\n", MAX_ITERATIONS)
    if length(args) != 3
        @printf("Usage: %s <threads per block for the create_seq kernel>\n", PROGRAM_FILE)
        @printf("           <threads per block for the rank kernel>\n")
        @printf("           <threads per block for the verify kernel>\n")
        exit(1)
    end
    tpb_create = parse(Int32, args[1])
    tpb_rank = parse(Int32, args[2])
    tpb_verify = parse(Int32, args[3])

    amount_create = tpb_create * tpb_create
    amount_rank_4 = min(tpb_rank * tpb_rank, MAX_KEY)
    amount_rank_6 = min(tpb_rank * tpb_rank, MAX_KEY)
    bpg_create = blocks(amount_create, tpb_create)
    bpg_rank_4 = blocks(amount_rank_4, tpb_rank)
    bpg_rank_6 = blocks(amount_rank_6, tpb_rank)
    bpg_verify_3 = blocks(NUM_KEYS, tpb_verify)

    key_array = JACC.array(Int32, SIZE_OF_BUFFERS)
    key_buff1 = JACC.array(Int32, MAX_KEY)
    key_buff2 = JACC.array(Int32, SIZE_OF_BUFFERS)
    index_array = JACC.array(S_test_index_array)
    rank_array = JACC.array(S_test_rank_array)
    partial_verify_vals = JACC.array(Int32, TEST_ARRAY_SIZE)
    passed_verification_device = JACC.zeros(Int32, 1)
    sum_device = JACC.zeros(Int32, tpb_rank)  # read past the block sums by rank 5

    # generate random number sequence and subsequent keys
    JACC.parallel_for(range = Int(bpg_create) * Int(tpb_create), f = create_seq_kernel,
        threads = Int(tpb_create), args = (key_array, 314159265.00, 1220703125.00, amount_create),
        shmem_size = 0)

    tmpl_rank = ZeroTemplate(2 * tpb_rank)
    shm_rank = 2 * Int(tpb_rank) * sizeof(Int32)
    function rank_iteration(iteration::Int32)
        JACC.parallel_for(range = 1, f = rank_kernel_1,
            args = (key_array, partial_verify_vals, index_array, iteration), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(MAX_KEY), f = rank_kernel_2, threads = Int(tpb_rank),
            args = (key_buff1,), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(NUM_KEYS), f = rank_kernel_3, threads = Int(tpb_rank),
            args = (key_buff1, key_array), sync = false, shmem_size = 0)
        JACC.parallel_for(range = Int(bpg_rank_4) * Int(tpb_rank), f = rank_kernel_4, threads = Int(tpb_rank),
            args = (tmpl_rank, key_buff1, key_buff1, sum_device, bpg_rank_4, tpb_rank),
            sync = false, shmem_size = shm_rank)
        JACC.parallel_for(range = Int(tpb_rank), f = rank_kernel_5, threads = Int(tpb_rank),
            args = (tmpl_rank, sum_device, sum_device, tpb_rank), sync = false, shmem_size = shm_rank)
        JACC.parallel_for(range = Int(bpg_rank_6) * Int(tpb_rank), f = rank_kernel_6, threads = Int(tpb_rank),
            args = (key_buff1, key_buff1, sum_device, bpg_rank_6, tpb_rank), sync = false, shmem_size = 0)
        JACC.parallel_for(range = 1, f = rank_kernel_7,
            args = (partial_verify_vals, key_buff1, rank_array, passed_verification_device, iteration),
            sync = false, shmem_size = 0)
    end

    # JIT warm-up of the rank kernels on a scratch copy of the keys (iteration
    # 1 modifies them), then restore
    keys0 = Array(key_array)
    rank_iteration(Int32(1))
    JACC.synchronize()
    copyto!(key_array, keys0)
    fill!(passed_verification_device, Int32(0))

    time = elapsed_ns() do
        for iteration in Int32(1):Int32(MAX_ITERATIONS)
            rank_iteration(iteration)
        end
    end
    @printf("Average execution time of the rank kernels %f (s)\n",
            (Float32(time) * 1.0f-9) / Float32(MAX_ITERATIONS))

    passed_verification = Array(passed_verification_device)[1]

    # full verify: sorting of the last ranked key sequence (untimed)
    size_aux = NUM_KEYS ÷ tpb_verify
    memory_aux_device = JACC.array(Int32, max(Int(bpg_verify_3), Int(size_aux)))
    JACC.parallel_for(range = Int(NUM_KEYS), f = full_verify_kernel_1, threads = Int(tpb_verify),
        args = (key_array, key_buff2), shmem_size = 0)
    JACC.parallel_for(range = Int(NUM_KEYS), f = full_verify_kernel_2, threads = Int(tpb_verify),
        args = (key_buff2, key_buff1, key_array), shmem_size = 0)
    JACC.parallel_for(range = Int(bpg_verify_3) * Int(tpb_verify), f = full_verify_kernel_3,
        threads = Int(tpb_verify), args = (ZeroTemplate(tpb_verify), key_array, memory_aux_device, tpb_verify),
        shmem_size = Int(tpb_verify) * sizeof(Int32))

    memory_aux_host = Array(memory_aux_device)
    j = Int32(0)
    for i in 1:size_aux
        j += memory_aux_host[i]
    end
    if j != 0
        @printf("Full_verify: number of keys out of sort: %d\n", j)
    else
        passed_verification += 1
    end

    if passed_verification != 5 * MAX_ITERATIONS + 1
        passed_verification = 0
    end
    println(passed_verification != 0 ? "PASS" : "FAIL")
end

main(ARGS)
