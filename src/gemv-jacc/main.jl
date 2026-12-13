# gemv: matrix-vector product with an int8 or int4 quantized matrix and an fp16
# vector (fp32 accumulation, fp16 result), checked on the device against a
# straightforward dot product per row.
# Ported from gemv-cuda (no -omp version). Blocks keep CUDA's
# (block_x, block_y) shape; the warp shuffle reductions become one lane per warp
# folding the warp's 32 partials from shared memory in the shfl_down tree's
# order, then lane 0 of the row folding the warp sums the same way.
# Usage: julia --project=../jacc-common main.jl [-s size -i iter -x block_x -y block_y -u scale -v zero_point]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const WARP_SIZE = Int32(32)
const SHARED_MEM_MAX_ROWS = 64
const MAX_THREADS_PER_BLOCK = 1024
const SHN = MAX_THREADS_PER_BLOCK + 32  # lane partials, then the warp sums of all rows

const V128 = NTuple{2,VecElement{UInt64}}

@inline shbuf() = shared_inline(SharedZeros{Float32,SHN}())

@inline h2f(w::UInt64, k) = Float32(reinterpret(Float16, (w >> (16 * k)) % UInt16))

# lane 0's value of `warpReduceSum` over n = 2^k <= 32 values at sh[base+1:base+n]:
# the shfl_down tree (offsets n/2, ..., 1), in registers; padding with -0.0 leaves it unchanged
@inline function tree_fold(sh, base::Int32, n::Int32)
    t32 = ntuple(@inline(k -> k <= n ? (@inbounds sh[base+k]) : -0.0f0), Val(32))
    t16 = ntuple(@inline(k -> t32[k] + t32[k+16]), Val(16))
    t8 = ntuple(@inline(k -> t16[k] + t16[k+8]), Val(8))
    t4 = ntuple(@inline(k -> t8[k] + t8[k+4]), Val(4))
    t2 = ntuple(@inline(k -> t4[k] + t4[k+2]), Val(2))
    return t2[1] + t2[2]
end

# number of lanes warpReduceSum(sum, threadNum) folds into lane 0
@inline tree_lanes(tn::Int32) = tn >= Int32(32) ? Int32(32) : tn >= Int32(16) ? Int32(16) :
                                tn >= Int32(8) ? Int32(8) : tn >= Int32(4) ? Int32(4) :
                                tn >= Int32(2) ? Int32(2) : Int32(1)

# the block reduction shared by both kernels; returns nothing, writes res[row]
@inline function block_reduce!(res, sh, sum::Float32, t::Int32, tx::Int32, ty::Int32, row::Int32, bx::Int32)
    @inbounds sh[t+1] = sum
    JACC.sync_workgroup()
    seg = tree_lanes(bx)  # lanes per warp-level tree (x <= 32: one row's lanes)
    if tx % seg == Int32(0)
        s = tree_fold(sh, t, seg)
        if bx <= WARP_SIZE
            @inbounds res[row+1] = Float16(s)
        else
            # warpLevelSums[threadIdx.y][warpId]; only rows of this block, packed after the partials
            @inbounds sh[MAX_THREADS_PER_BLOCK+ty*(bx>>5)+(tx>>5)+1] = s
        end
    end
    if bx > WARP_SIZE
        JACC.sync_workgroup()
        if tx == Int32(0)
            nw = bx >> 5
            s = tree_fold(sh, Int32(MAX_THREADS_PER_BLOCK) + ty * nw, tree_lanes(nw))
            @inbounds res[row+1] = Float16(s)
        end
    end
    return nothing
end

# unchecked division (operands in range; bx is a power of two)
@inline function ids(i, bx::Int32, by::Int32)
    i0 = (i - 1) % Int32
    nt = bx * by
    b = Core.Intrinsics.sdiv_int(i0, nt)
    t = i0 - b * nt
    ty = t >> trailing_zeros(bx)
    tx = t & (bx - Int32(1))
    return t, tx, ty, b * by + ty
end

# CUDA unrolls the per-lane loop (#pragma unroll) so its loads overlap; here the
# loads of UNROLL iterations are issued together, then summed in the original order.
const UNROLL = 2

@inline function load8(mat64, vec128, it::Int32, iters::Int32, tx::Int32, bx::Int32, rown8::Int32, n8::Int32)
    j = tx + it * bx
    ok = it < iters && j < n8
    v = ok ? (@inbounds vec128[j+1]) : (VecElement(UInt64(0)), VecElement(UInt64(0)))
    m = ok ? (@inbounds mat64[rown8+j+1]) : UInt64(0)
    return ok, v[1].value, v[2].value, m
end

@inline function load4(mat64, vec64, it::Int32, iters::Int32, tx::Int32, bx::Int32, rown8::Int32, n8::Int32)
    j = Int32(2) * (tx + it * bx)
    ok = it < iters && j < n8
    m = ok ? (@inbounds mat64[(rown8+j)>>1+1]) : UInt64(0)
    v = ntuple(@inline(q -> ok ? (@inbounds vec64[2*j+q]) : UInt64(0)), Val(4))
    return ok, v, m
end

@inline function chunk_int8(mat64, vec128, it0::Int32, iters::Int32, tx::Int32, bx::Int32, rown8::Int32, n8::Int32,
                            zero_point_f::Float32, sum::Float32)
    ld = ntuple(@inline(u -> load8(mat64, vec128, it0 + Int32(u - 1), iters, tx, bx, rown8, n8)), Val(UNROLL))
    Base.Cartesian.@nexprs 2 u -> begin  # UNROLL; constant tuple indices keep ld in registers
        ok, v0, v1, m = ld[u]
        if ok
            for k in 0:7
                vw = k < 4 ? v0 : v1
                mk = Float32(reinterpret(Int8, (m >> (8 * k)) % UInt8))
                sum += h2f(vw, k & 3) * (mk - zero_point_f)
            end
        end
    end
    return sum
end

@inline function chunk_int4(mat64, vec64, it0::Int32, iters::Int32, tx::Int32, bx::Int32, rown8::Int32, n8::Int32,
                            zero_point_f::Float32, sum::Float32)
    ld = ntuple(@inline(u -> load4(mat64, vec64, it0 + Int32(u - 1), iters, tx, bx, rown8, n8)), Val(UNROLL))
    Base.Cartesian.@nexprs 2 u -> begin  # UNROLL
        ok, v, m = ld[u]
        if ok
            # 16 halves of vec4[j], vec4[j + 1]; 16 nibbles of mat4[row * n8 + j], [... + 1]
            Base.Cartesian.@nexprs 4 q1 -> begin
                q = q1 - 1
                vw = v[q1]
                for k in 0:1
                    byte = (m >> (8 * (2 * q + k))) % UInt8
                    sum += h2f(vw, 2 * k) * (Float32(byte & 0x0f) - zero_point_f)
                    sum += h2f(vw, 2 * k + 1) * (Float32((byte >> 4) & 0x0f) - zero_point_f)
                end
            end
        end
    end
    return sum
end

# mat64: the int8 matrix as 8-byte words; vec128: the fp16 vector as 16-byte words (float4 loads)
function gemv_int8_kernel(i, mat64, vec128, res, n::Int32, scale_f::Float32, zero_point_f::Float32,
                          num_per_thread::Int32, bx::Int32, by::Int32)
    sh = shbuf()
    t, tx, ty, row = ids(i, bx, by)
    sum = 0.0f0
    n8 = n >> 3
    iters = num_per_thread >> 3
    for it0 in Int32(0):Int32(UNROLL):(iters-Int32(1))
        sum = chunk_int8(mat64, vec128, it0, iters, tx, bx, row * n8, n8, zero_point_f, sum)
    end
    sum *= scale_f
    block_reduce!(res, sh, sum, t, tx, ty, row, bx)
    return nothing
end

# mat64: the packed int4 matrix (two values per byte) as 8-byte words
function gemv_int4_kernel(i, mat64, vec64, res, n::Int32, scale_f::Float32, zero_point_f::Float32,
                          num_per_thread::Int32, bx::Int32, by::Int32)
    sh = shbuf()
    t, tx, ty, row = ids(i, bx, by)
    sum = 0.0f0
    n8 = n >> 3
    iters = num_per_thread >> 4
    for it0 in Int32(0):Int32(UNROLL):(iters-Int32(1))
        sum = chunk_int4(mat64, vec64, it0, iters, tx, bx, row * n8, n8, zero_point_f, sum)
    end
    sum *= scale_f
    block_reduce!(res, sh, sum, t, tx, ty, row, bx)
    return nothing
end

function check_int8_kernel(idx, mat, vec, res, scale::Float32, zero_point::Float32, n::Int32, out)
    result = 0.0f0
    for j in Int32(0):(n-Int32(1))
        @inbounds dq = (Float32(mat[(idx-1)*n+j+1]) - zero_point) * scale
        @inbounds result += dq * Float32(vec[j+1])
    end
    @inbounds out[idx] = result
    return nothing
end

function check_int4_kernel(idx, mat, vec, res, scale::Float32, zero_point::Float32, mat_size::Int32, out)
    result = 0.0f0
    for j in Int32(0):(mat_size-Int32(1))
        @inbounds b = mat[(idx-1)*mat_size+j+1]
        dx = (Float32(b & 0x0f) - zero_point) * scale
        dy = (Float32((b >> 4) & 0x0f) - zero_point) * scale
        @inbounds result += dx * Float32(vec[2*j+1])
        @inbounds result += dy * Float32(vec[2*j+2])
    end
    @inbounds out[idx] = result
    return nothing
end

# the device check's printf, in index order
function report(out, res, delta::Float32)
    for idx in eachindex(out)
        result = out[idx]
        r = Float32(res[idx])
        diff = result - r
        if diff > delta || diff < -delta
            @printf("!!![idx=%d] %f != %f, diff=%f\n", idx - 1, r, result, diff)
        end
    end
end

function random_vec(size)
    g = MT19937(19937)
    return [Float16(uniform_float(g, 0.0f0, 1.0f0)) for _ in 1:size]
end

function solve!(kernel, res, mat64, vec64, n::Int32, repeat, bx::Int32, by::Int32, rows, scale, zero_point,
                num_per_thread::Int32)
    launch() = JACC.parallel_for(range = rows * Int(bx), f = kernel,
                                 args = (mat64, vec64, res, n, Float32(scale), Float32(zero_point),
                                         num_per_thread, bx, by),
                                 threads = Int(bx * by), shmem_size = SHN * 4, sync = false)
    launch()  # JIT warm-up
    time = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (Float32(time) * 1.0f-3) / Float32(repeat))
end

function test_int8(size, repeat, bx, by, scale_f, zero_point_f)
    vec = random_vec(size)
    g = MT19937(19937)
    mat = Vector{Int8}(undef, size * size)
    for k in eachindex(mat)
        mat[k] = uniform_int(g, -128, 127) % Int8
    end
    println("GEMV int8 quantized...")
    scale = Float16(scale_f)
    zero_point = Float16(zero_point_f)
    @assert by <= SHARED_MEM_MAX_ROWS
    @assert bx * by <= MAX_THREADS_PER_BLOCK
    num_per_thread = Int32(size ÷ bx)
    @assert num_per_thread >= 8
    res = JACC.array(Float16, size)
    vec64 = JACC.array(collect(reinterpret(V128, vec)))
    mat64 = JACC.array(collect(reinterpret(UInt64, mat)))
    solve!(gemv_int8_kernel, res, mat64, vec64, Int32(size), repeat, Int32(bx), Int32(by),
           (size ÷ by) * by, scale, zero_point, num_per_thread)
    finalize(mat64)

    println("Check correctness on the device")
    d_mat = JACC.array(mat)
    d_vec = JACC.array(vec)
    out = JACC.array(Float32, size)
    JACC.parallel_for(range = size, f = check_int8_kernel,
                      args = (d_mat, d_vec, res, Float32(scale), Float32(zero_point), Int32(size), out),
                      threads = 256, shmem_size = 0)
    report(Array(out), Array(res), Float32(0.125 * size / 512))
end

function test_int4(size, repeat, bx, by, scale_f, zero_point_f)
    mat_width = size ÷ 2
    vec = random_vec(size)
    g = MT19937(19937)
    mat = Vector{UInt8}(undef, size * mat_width)
    for k in eachindex(mat)
        x = uniform_int(g, 0, 15) % UInt8
        y = uniform_int(g, 0, 15) % UInt8
        mat[k] = (x & 0x0f) | ((y & 0x0f) << 4)
    end
    println("GEMV int4 quantized...")
    scale = Float16(scale_f)
    zero_point = Float16(zero_point_f)
    @assert mat_width * 2 == size
    @assert by <= SHARED_MEM_MAX_ROWS
    @assert bx * by <= MAX_THREADS_PER_BLOCK
    num_per_thread = Int32(size ÷ bx)
    @assert num_per_thread >= 16
    res = JACC.array(Float16, size)
    vec64 = JACC.array(collect(reinterpret(UInt64, vec)))
    mat64 = JACC.array(collect(reinterpret(UInt64, mat)))
    solve!(gemv_int4_kernel, res, mat64, vec64, Int32(size), repeat, Int32(bx), Int32(by),
           (size ÷ by) * by, scale, zero_point, num_per_thread)
    finalize(mat64)

    println("Check correctness on the device")
    d_mat = JACC.array(mat)
    d_vec = JACC.array(vec)
    out = JACC.array(Float32, size)
    JACC.parallel_for(range = size, f = check_int4_kernel,
                      args = (d_mat, d_vec, res, Float32(scale), Float32(zero_point), Int32(mat_width), out),
                      threads = 256, shmem_size = 0)
    report(Array(out), Array(res), Float32(0.125 * mat_width / 256))
end

function main(args)
    size = 512
    iter = 1
    block_dim_x = 32
    block_dim_y = 4
    scale = 0.0625f0
    zero_point = 0.01f0
    k = 1
    while k <= length(args)
        opt = args[k]
        val = k < length(args) ? args[k+1] : nothing
        if opt in ("-s", "--size")
            size = parse(Int, val)
        elseif opt in ("-i", "--iter")
            iter = parse(Int, val)
        elseif opt in ("-x", "--block_x")
            block_dim_x = parse(Int, val)
        elseif opt in ("-y", "--block_y")
            block_dim_y = parse(Int, val)
        elseif opt in ("-u", "--scale")
            scale = parse(Float32, val)
        elseif opt in ("-v", "--zero_point")
            zero_point = parse(Float32, val)
        else
            println("Invalid option. Usage: main.jl [-s <size> -i <iter> -x <block_x> -y <block_y> -u <scale> -v <zero_point>]")
            exit(-1)
        end
        k += 2
    end
    # shortcut: warps spanning two rows (block_x not a power of two) are not reproduced; add if needed
    if !ispow2(block_dim_x)
        println(stderr, "block_x must be a power of two in this port")
        exit(1)
    end

    grid_dim_x = 1
    @printf("size=%u, iter=%u\n", size, iter)
    @printf("GPU block_dim\t(%d, %d)\n", block_dim_x, block_dim_y)
    @printf("GPU grid_dim\t(%d, %d)\n", grid_dim_x, size ÷ block_dim_y)
    @printf("num_per_thread=%d\n", size ÷ (block_dim_x * grid_dim_x))

    @printf("int8/int4: scale=%f, zero_point=%f\n", scale, zero_point)
    test_int8(size, iter, block_dim_x, block_dim_y, scale, zero_point)
    test_int4(size, iter, block_dim_x, block_dim_y, scale, zero_point)
end

main(ARGS)
