# shmembench: shared memory bandwidth microbenchmark (gpumembench), 128-bit swaps.
# Ported from shmembench-cuda. Usage: main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TOTAL_ITERATIONS = 1024
const BLOCK_SIZE = 256
const VECTOR_SIZE = 1024 * 1024
const F4 = NTuple{4, VecElement{Float32}}  # float4: 16-byte vector loads/stores

@inline f4(x, y, z, w) = (VecElement(x), VecElement(y), VecElement(z), VecElement(w))
@inline init_val(i::Int32) = f4(Float32(i), Float32(i + Int32(11)), Float32(i + Int32(19)), Float32(i + Int32(23)))

# Per-block initial buffer (slot tid + k*BLOCK_SIZE holds init_val(tid + off[k])):
# JACC.shared copies it into the block's shared memory, replacing CUDA's set_vector stores.
@inline function init_kernel(i, tmpl)
    tid = (i - 1) % Int32
    @inbounds begin
        tmpl[tid + 0 * BLOCK_SIZE + 1] = init_val(tid)
        tmpl[tid + 1 * BLOCK_SIZE + 1] = init_val(tid + Int32(1))
        tmpl[tid + 2 * BLOCK_SIZE + 1] = init_val(tid + Int32(3))
        tmpl[tid + 3 * BLOCK_SIZE + 1] = init_val(tid + Int32(7))
        tmpl[tid + 4 * BLOCK_SIZE + 1] = init_val(tid + Int32(13))
        tmpl[tid + 5 * BLOCK_SIZE + 1] = init_val(tid + Int32(17))
    end
    return nothing
end

@inline function shmem_swap(shm, p, q)
    @inbounds begin
        tmp = shm[q]
        shm[q] = shm[p]
        shm[p] = tmp
    end
end

@inline function benchmark_shmem(i, g_data, tmpl)
    shm = shared_inline(tmpl)  # includes the barrier after the initial stores
    tid = ((i - 1) % Int32) % Int32(BLOCK_SIZE) + Int32(1)
    b = Int32(BLOCK_SIZE)
    for _ in 1:TOTAL_ITERATIONS
        shmem_swap(shm, tid, tid + b)
        shmem_swap(shm, tid + 2b, tid + 3b)
        shmem_swap(shm, tid + 4b, tid + 5b)
        JACC.sync_workgroup()
        shmem_swap(shm, tid + b, tid + 2b)
        shmem_swap(shm, tid + 3b, tid + 4b)
        JACC.sync_workgroup()
    end
    @inbounds v1, v2, v3, v4, v5, v6 = shm[tid], shm[tid + b], shm[tid + 2b], shm[tid + 3b], shm[tid + 4b], shm[tid + 5b]
    @inbounds g_data[i] = ntuple(k -> VecElement(v1[k].value + v2[k].value + v3[k].value +
                                                 v4[k].value + v5[k].value + v6[k].value), 4)
    return nothing
end

launch!(cd, tmpl, num_float4) =
    JACC.parallel_for(range = num_float4, f = benchmark_shmem, args = (cd, tmpl), sync = false,
                      threads = BLOCK_SIZE, shmem_size = 6 * BLOCK_SIZE * sizeof(F4))

# Host reference (reference.h): replay one block; every block stores the same values.
function reference_block(block_size, iterations)
    ref_init(i) = Float32[i, i + 11, i + 19, i + 23]
    shm = Vector{Vector{Float32}}(undef, block_size * 6)
    for tid in 0:block_size-1
        for (s, off) in enumerate((0, 1, 3, 7, 13, 17))
            shm[tid + (s - 1) * block_size + 1] = ref_init(tid + off)
        end
    end
    sw!(a, b) = (shm[a + 1], shm[b + 1]) = (shm[b + 1], shm[a + 1])
    for _ in 1:iterations, tid in 0:block_size-1
        sw!(tid + 0 * block_size, tid + 1 * block_size)
        sw!(tid + 2 * block_size, tid + 3 * block_size)
        sw!(tid + 4 * block_size, tid + 5 * block_size)
        sw!(tid + 1 * block_size, tid + 2 * block_size)
        sw!(tid + 3 * block_size, tid + 4 * block_size)
    end
    out = Vector{Vector{Float32}}(undef, block_size)
    for tid in 0:block_size-1
        sum = zeros(Float32, 4)
        for s in 0:5
            sum .+= shm[tid + s * block_size + 1]
        end
        out[tid + 1] = sum
    end
    return out
end

function shmembench_verify(c, num_float4, block_size, iterations)
    ref = reference_block(block_size, iterations)
    errors = 0
    for i in 0:num_float4-1
        r = ref[i % block_size + 1]
        v = @view c[4i+1:4i+4]
        if v != r
            errors += 1
        end
    end
    return errors
end

function shmembenchGPU(c, size, repeat)
    if size % (BLOCK_SIZE * 4) != 0
        @printf("size must be a multiple of %d\n", BLOCK_SIZE * 4)
        println("FAIL")
        return
    end
    num_float4 = size ÷ 4
    cd = JACC.array(F4, num_float4)
    tmpl = JACC.array(F4, 6 * BLOCK_SIZE)
    JACC.parallel_for(range = BLOCK_SIZE, f = init_kernel, args = (tmpl,), sync = true, shmem_size = 0)
    launch!(cd, tmpl, num_float4)  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch!(cd, tmpl, num_float4)
        end
    end
    time_shmem_128b = t / repeat
    @printf("Average kernel execution time : %f (ms)\n", time_shmem_128b * 1e-6)
    copyto!(c, reinterpret(Float32, Array(cd)))

    errors = shmembench_verify(c, num_float4, BLOCK_SIZE, TOTAL_ITERATIONS)
    println(errors != 0 ? "FAIL" : "PASS")
    errors != 0 && return
    println("Memory throughput")
    nops = (6 + 4 * 5 * TOTAL_ITERATIONS + 6) * size
    operations_bytes = nops * sizeof(Float32)
    operations_128bit = nops ÷ 4
    @printf("\tusing 128bit operations : %8.2f GB/sec (%6.2f billion accesses/sec)\n",
            operations_bytes / time_shmem_128b, operations_128bit / time_shmem_128b)
end

function main(args)
    println("Shared memory bandwidth microbenchmark")
    if length(args) != 1
        println("Usage: ", PROGRAM_FILE, " <repeat>")
        exit(1)
    end
    n = parse(Int, args[1])
    nbytes = VECTOR_SIZE * sizeof(Float32)
    @printf("Buffer sizes: %dMB\n", nbytes ÷ (1024 * 1024))
    c = zeros(Float32, VECTOR_SIZE)
    shmembenchGPU(c, VECTOR_SIZE, n)
end

main(ARGS)
