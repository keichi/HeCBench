# resnet-kernels: ResNet 3x3 Winograd F(4x4,3x3) convolutions (128 and 256
# channels) and 1x1 convolutions with batch-norm folding.
# Ported from resnet-kernels-cuda. Usage: julia --project=../jacc-common main.jl <mode> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DATA = joinpath(@__DIR__, "..", "resnet-kernels-cuda", "data")

function get_parameter(name, size)
    p = zeros(Float32, size)
    open(io -> readbytes!(io, reinterpret(UInt8, p)), joinpath(DATA, name))
    return p
end

# ---------------------------------------------------------------------------
# 1x1 convolution: C[pos, oc] = act(scale[oc] * sum_k A[pos, k] * B[k, oc] + bias[oc]).
# The CUDA kernels stage A and B in shared memory as a cache; read global directly.
@inline function one_kernel(i, A, B, bnBias, bnScale, C, K::Int32, N::Int32, relu::Bool)
    pos, oc = divrem((i - 1) % Int32, N)
    acc = 0.0f0
    a0 = pos * K
    @inbounds for k in Int32(0):(K - Int32(1))
        acc += A[a0 + k + 1] * B[k * N + oc + 1]
    end
    @inbounds res = bnScale[oc + 1] * acc + bnBias[oc + 1]
    @inbounds C[pos * N + oc + 1] = relu ? (res > 0 ? res : 0.0f0) : res
    return nothing
end

# mode 2..5: K in-channels, N out-channels, 14x14 positions
function kernel_one(K, N, relu, free_in_timer)
    nInput = 14 * 14 * K
    nOutput = 14 * 14 * N
    input = get_parameter("input_one_14_1024.bin", nInput)
    weight = get_parameter("weight_one_1024.bin", K * N)
    bnBias = get_parameter("bnBias_myKernel_one_1024.bin", N)
    bnScale = get_parameter("bnScale_myKernel_one_1024.bin", N)
    result = Vector{Float32}(undef, nOutput)

    start = time_ns()
    input_ = JACC.array(input)
    output_ = JACC.array(Float32, nOutput)
    weight_ = JACC.array(weight)
    bnBias_ = JACC.array(bnBias)
    bnScale_ = JACC.array(bnScale)

    ktime = elapsed_ns() do
        JACC.parallel_for(range = nOutput, f = one_kernel,
                          args = (input_, weight_, bnBias_, bnScale_, output_, Int32(K), Int32(N), relu),
                          sync = false, shmem_size = 0)
    end

    copyto!(result, output_)
    free_in_timer && foreach(finalize, (input_, output_, weight_, bnBias_, bnScale_))
    time = time_ns() - start
    free_in_timer || foreach(finalize, (input_, output_, weight_, bnBias_, bnScale_))
    checksum(result)
    return Float64(time), Float64(ktime)
end

# ---------------------------------------------------------------------------
# Winograd. C channels; the padded 16x16 map is split into 4x4 tiles of 6x6
# inputs (stride 4).

# B^T row y applied to v (the CUDA switch cases, stage 1 and 2 use the same formulas)
@inline function bt(y, v)
    @inbounds begin
        y == 0 && return v[1] * 4 - v[3] * 5 + v[5]
        y == 1 && return -v[2] * 4 - v[3] * 4 + v[4] + v[5]
        y == 2 && return v[2] * 4 - v[3] * 4 - v[4] + v[5]
        y == 3 && return -v[2] * 2 - v[3] + v[4] * 2 + v[5]
        y == 4 && return v[2] * 2 - v[3] - v[4] * 2 + v[5]
        return v[2] * 4 - v[4] * 5 + v[6]
    end
end

# A^T row x applied to v (x = 0..3)
@inline function at(x, v)
    @inbounds begin
        x == 0 && return v[1] + v[2] + v[3] + v[4] + v[5]
        x == 1 && return v[2] - v[3] + 2 * v[4] - 2 * v[5]
        x == 2 && return v[2] + v[3] + 4 * v[4] + 4 * v[5]
        return v[2] - v[3] + 8 * v[4] - 8 * v[5] + v[6]
    end
end

# One work item per (tile, channel) computes all 36 transformed values.
# The original reads rows 16 and 17 of the 16-row input for the last tile
# row (past the end of the buffer); they are read as zero here.
@inline function btdb_kernel(i, pInputs, pOutputs, C::Int32)
    tile, ch = divrem((i - 1) % Int32, C)
    Inx = (tile >> 2) << 2
    Iny0 = (tile & Int32(3)) << 2
    n = Int32(256) * C
    D = ntuple(Val(36)) do e
        r = Int32(e - 1) ÷ Int32(6)
        c = Int32(e - 1) - r * Int32(6)
        idx = (Inx + r) * Int32(16) * C + (Iny0 + c) * C + ch
        @inbounds idx < n ? pInputs[idx + 1] : 0.0f0
    end
    # BTd[y][j] = bt(y, column j of D)
    BTd = ntuple(Val(36)) do e
        y = Int32(e - 1) ÷ Int32(6)
        j = Int32(e - 1) - y * Int32(6)
        bt(y, ntuple(r -> D[(r - 1) * 6 + j + 1], Val(6)))
    end
    for i6 in Int32(0):Int32(5), y in Int32(0):Int32(5)
        v = bt(y, ntuple(c -> BTd[i6 * 6 + c], Val(6)))
        @inbounds pOutputs[(y + i6 * Int32(6)) * Int32(16) * C + tile * C + ch + 1] = v
    end
    return nothing
end

# out[Tile, t, oc] = sum_ic A[Tile, t, ic] * B[Tile, ic, oc], in chunks of 32
# summed separately and then added (as the CUDA kernel's per-k partial sums).
@inline function outer_kernel(i, A, B, Cout, C::Int32)
    i0 = (i - 1) % Int32
    oc = i0 % C
    tt = i0 ÷ C          # Tile*16 + t
    Tile = tt >> 4
    a0 = tt * C
    b0 = Tile * C * C
    out = 0.0f0
    for k in Int32(0):Int32(32):(C - Int32(1))
        sum = 0.0f0
        @inbounds for j in Int32(0):Int32(31)
            sum += A[a0 + k + j + 1] * B[b0 + (k + j) * C + oc + 1]
        end
        out += sum
    end
    @inbounds Cout[a0 + oc + 1] = out
    return nothing
end

# One work item per (tile, channel) computes the tile's 4x4 outputs.
@inline function atia_kernel(i, pInputs, pBiases, pScales, pOutputs, C::Int32)
    tile, kz = divrem((i - 1) % Int32, C)
    Tilex = tile >> 2
    Tiley = tile & Int32(3)
    M = ntuple(e -> @inbounds(pInputs[(e - 1) * 16 * C + tile * C + kz + 1]), Val(36))
    @inbounds bias = pBiases[kz + 1]
    @inbounds scale = pScales[kz + 1]
    nx = Tilex == 3 ? Int32(1) : Int32(3)
    ny = Tiley == 3 ? Int32(1) : Int32(3)
    for Inx in Int32(0):nx
        tmp = ntuple(c -> at(Inx, ntuple(r -> M[(r - 1) * 6 + c], Val(6))), Val(6))
        for Iny in Int32(0):ny
            o = scale * at(Iny, tmp) + bias
            @inbounds pOutputs[(((Tilex << 2) + 1 + Inx) * Int32(16) + (Tiley << 2) + 1 + Iny) * C + kz + 1] =
                o > 0 ? o : 0.0f0
        end
    end
    return nothing
end

# mode 0 (C = 128) and 1 (C = 256)
function kernel_winograd(C)
    input_ = get_parameter("input_14_1_$C.bin", 16 * 16 * C)
    C == 128 && get_parameter("bias_128.bin", 128) # read and unused, as in the original
    kernel = get_parameter("weight_winograd_$(C)_$C.bin", 36 * C * C)
    nOutput = 16 * 16 * C
    nTransInput = 16 * 6 * 6 * C
    result = Vector{Float32}(undef, nOutput)
    bnBias = get_parameter("bnBias_winograd_$C.bin", C)
    bnScale = get_parameter("bnScale_winograd_$C.bin", C)
    C32 = Int32(C)

    start = time_ns()
    output = JACC.zeros(Float32, nOutput)
    t_input = JACC.zeros(Float32, nTransInput)
    ip = JACC.zeros(Float32, nTransInput)
    input = JACC.array(input_)
    l_weights = JACC.array(kernel)
    l_bnBias = JACC.array(bnBias)
    l_bnScale = JACC.array(bnScale)

    ktime = elapsed_ns() do
        JACC.parallel_for(range = 16 * C, f = btdb_kernel, args = (input, t_input, C32),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = 36 * 16 * C, f = outer_kernel, args = (t_input, l_weights, ip, C32),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = 16 * C, f = atia_kernel,
                          args = (ip, l_bnBias, l_bnScale, output, C32), sync = false, shmem_size = 0)
    end

    copyto!(result, output)
    foreach(finalize, (t_input, output, l_weights, ip, input, l_bnScale, l_bnBias))
    time = time_ns() - start
    checksum(result)
    return Float64(time), Float64(ktime)
end

# The original's #ifdef DEBUG checksum, behind DEBUG=yes
function checksum(result)
    get(ENV, "DEBUG", "") == "yes" || return
    s = 0.0
    for v in result
        s += v
    end
    @printf("Check sum: %lf\n", s)
    out = get(ENV, "OUTPUT", "")
    isempty(out) || write(out, result)
end

function main(args)
    if length(args) != 2
        @printf("Usage %s <mode> <repeat more than twice>\n", PROGRAM_FILE)
        return 1
    end
    mode = parse(Int, args[1])
    repeat = parse(Int, args[2])

    time_total = 0.0
    ktime_total = 0.0
    for i in 0:(repeat - 1)
        time, ktime = if mode == 0
            kernel_winograd(128)
        elseif mode == 1
            kernel_winograd(256)
        elseif mode == 2
            kernel_one(512, 128, true, true)
        elseif mode == 3
            kernel_one(128, 512, false, false)
        elseif mode == 4
            kernel_one(1024, 256, true, false)
        elseif mode == 5
            kernel_one(256, 1024, false, true)
        else
            0.0, 0.0
        end
        if i > 1   # the first two calls are untimed (JIT warm-up)
            time_total += time
            ktime_total += ktime
        end
    end
    @printf("Case %d: Average device offload time: [%lf us]\n", mode, time_total * 1e-3 / (repeat - 2))
    @printf("        Average kernel time: [%lf us]\n", ktime_total * 1e-3 / (repeat - 2))
    return 0
end

exit(main(ARGS))
