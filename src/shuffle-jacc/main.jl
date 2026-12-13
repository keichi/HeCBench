# shuffle: warp shuffle broadcasts (__shfl, __shfl_xor butterfly sums over 8/16/32 lanes) and an
# in-block reversal with __shfl. Ported from shuffle-cuda.
# JACC has no warp shuffles: the broadcast kernels keep CUDA's one 256-item block and exchange
# values through JACC.shared (store, barrier, read the partner's slot, barrier); the transpose
# keeps CUDA's 8/16/32-item blocks and reads the partner's element from global memory.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BUF_SIZE = 256
const PATTERN = reinterpret(Int32, 0xDEADBEEF)

function matrixTransposeCPUReference(output, input, numGroups, subGroupSize)
    for i in 0:numGroups-1, j in 0:subGroupSize-1
        output[i*subGroupSize+j+1] = input[i*subGroupSize+subGroupSize-j-1+1]
    end
end

function verifyBroadcast(out, subGroupSize, pattern = Int32(0))
    expected = pattern
    if pattern == 0
        for i in 0:subGroupSize-1
            expected += Int32(i)
        end
    end
    errors = 0
    for i in 1:BUF_SIZE
        if out[i] != expected
            print("(sg", subGroupSize, ") ")
            print("ERROR @ ", i - 1, ":  ", out[i], "\n")
            errors += 1
            break
        end
    end
    println(errors == 0 ? "PASS" : "FAIL")
end

cfmt(x::Float32) = @sprintf("%g", x)  # std::cout << float

function verifyTransposeMatrix(T, cpuT, total, subGroupSize)
    errors = 0
    eps = 1.0f-6
    for i in 1:total
        if abs(T[i] - cpuT[i]) > eps
            print("(sg", subGroupSize, ") ")
            print("ITEM: ", i - 1, " cpu: ", cfmt(cpuT[i]), " gpu: ", cfmt(T[i]), "\n")
            errors += 1
            break
        end
    end
    println(errors == 0 ? "PASS" : "FAIL")
end

# __shfl(value, 0): every lane reads lane 0 of its warp (lane 0 holds arg)
@inline function bcast_shfl_kernel(i, ::Val{SG}, arg::Int32, out) where {SG}
    sh = shared_inline(SharedZeros{Int32,BUF_SIZE}())
    tid = (i - 1) % Int32
    value = (tid & Int32(SG - 1)) == 0 ? arg : Int32(0)
    @inbounds sh[tid+1] = value
    JACC.sync_workgroup()
    @inbounds out_v = sh[(tid & ~Int32(31)) + 1]
    @inbounds out[i] = out_v
    return nothing
end

# value += __shfl_xor(value, mask) for mask = 1, 2, 4, ... < SG - 1
@inline function bcast_shfl_xor_kernel(i, ::Val{SG}, out) where {SG}
    sh = shared_inline(SharedZeros{Int32,BUF_SIZE}())
    tid = (i - 1) % Int32
    value = tid & Int32(SG - 1)
    mask = Int32(1)
    while mask < Int32(SG - 1)
        @inbounds sh[tid+1] = value
        JACC.sync_workgroup()
        @inbounds value += sh[xor(tid, mask)+1]
        JACC.sync_workgroup()
        mask *= Int32(2)
    end
    @inbounds out[i] = value
    return nothing
end

# out[b_offs] = __shfl(in[b_offs], blockDim - tid - 1)
@inline function transpose_kernel(i, out, inp, bs::Int32)
    b_start, tid = divrem((i - 1) % Int32, bs)
    b_start *= bs
    @inbounds out[i] = inp[b_start + bs - tid - Int32(1) + Int32(1)]
    return nothing
end

function time_loop(launch, warmup, repeat)
    for _ in 1:warmup
        launch()
    end
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    return Float32(t) * 1.0f-3 / Float32(repeat)
end

# function barriers: the launch closures are concrete inside (no dynamic dispatch per launch)
function bcast_xor_case(::Val{SG}, d_out, out, warmup, repeat) where {SG}
    launch() = JACC.parallel_for(range = BUF_SIZE, f = bcast_shfl_xor_kernel, args = (Val(SG), d_out),
                                 sync = false, threads = BUF_SIZE, shmem_size = BUF_SIZE * 4)
    t = time_loop(launch, warmup, repeat)
    print("Average kernel time (subgroup size = ", SG, "): ", cfmt(t), " (us)\n")
    copyto!(out, d_out)
    verifyBroadcast(out, SG)
end

function bcast_case(::Val{SG}, d_out, out, warmup, repeat) where {SG}
    launch() = JACC.parallel_for(range = BUF_SIZE, f = bcast_shfl_kernel, args = (Val(SG), PATTERN, d_out),
                                 sync = false, threads = BUF_SIZE, shmem_size = BUF_SIZE * 4)
    t = time_loop(launch, warmup, repeat)
    print("Average kernel time (subgroup size = ", SG, "): ", cfmt(t), " (us)\n")
    copyto!(out, d_out)
    verifyBroadcast(out, SG, PATTERN)
end

function main(args)
    if length(args) != 2
        println(stderr, "Usage: ", PROGRAM_FILE, " <repeat for broadcast> <repeat for matrix transpose>")
        exit(1)
    end
    repeat = parse(Int32, args[1])
    repeat2 = parse(Int32, args[2])

    println(stderr, "note: JACC has no warp shuffles; broadcasts exchange values through JACC.shared, ",
            "the transpose reads the partner element from global memory")
    print("Broadcast using the shuffle xor function (subgroup sizes 8, 16, and 32) \n")
    out = Vector{Int32}(undef, BUF_SIZE)
    d_out = JACC.array(Int32, BUF_SIZE)
    warmup = repeat

    for sg in (8, 16, 32)
        bcast_xor_case(Val(sg), d_out, out, warmup, repeat)
    end

    print("Broadcast using the shuffle function (subgroup sizes 8, 16, and 32) \n")
    for sg in (8, 16, 32)
        bcast_case(Val(sg), d_out, out, warmup, repeat)
    end

    print("matrix transpose using the shuffle function (subgroup sizes are 8, 16, and 32)\n")
    total = 1 << 27
    Matrix = Float32[Float32(i) * 10.0f0 for i in 0:total-1]
    TransposeMatrix = Vector{Float32}(undef, total)
    cpuTransposeMatrix = Vector{Float32}(undef, total)
    gpuMatrix = JACC.array(Matrix)
    gpuTransposeMatrix = JACC.array(Float32, total)
    warmup = repeat2

    for sg in (8, 16, 32)
        launch() = JACC.parallel_for(range = total, f = transpose_kernel,
                                     args = (gpuTransposeMatrix, gpuMatrix, Int32(sg)),
                                     sync = false, threads = sg, shmem_size = 0)
        t = time_loop(launch, warmup, repeat2)
        print("Average kernel time (subgroup size = ", sg, "): ", cfmt(t), " (us)\n")
        copyto!(TransposeMatrix, gpuTransposeMatrix)
        matrixTransposeCPUReference(cpuTransposeMatrix, Matrix, total ÷ sg, sg)
        verifyTransposeMatrix(TransposeMatrix, cpuTransposeMatrix, total, sg)
    end
end

main(ARGS)
