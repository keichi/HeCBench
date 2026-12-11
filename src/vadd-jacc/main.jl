# vadd: element-wise add of two fp16 matrices with three kernels: one item per
# element, 8 x fp16 (128-bit) per item, and a 16x256 block-tile layout.
# Ported from vadd-cuda. Usage: julia --project=../jacc-common main.jl <rows> <columns> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const H8 = NTuple{8, VecElement{Float16}}  # float4 = 8 x fp16: 128-bit loads/stores

const VEC_SIZE = 8
const WARP_SIZE = Int32(32)
const TILE_M = Int32(16)
const TILE_N = Int32(256)
const VALS_M = Int32(4)
const VALS_N = Int32(8)
const WARPS = TILE_M ÷ VALS_M
const TV_THREADS = WARPS * WARP_SIZE  # 128

function fill_values!(r, a, b, g)
    for i in eachindex(r)
        ta = crand(g) % 2 != 0 ? -1.0f0 : 1.0f0
        tb = crand(g) % 2 != 0 ? -1.0f0 : 1.0f0
        r[i] = ta + tb
        a[i] = Float16(ta)
        b[i] = Float16(tb)
    end
end

function allclose(ref, got, atol = 1.0f-2)
    for i in eachindex(ref)
        r = ref[i]
        g = Float32(got[i])
        if abs(r - g) > atol + 1.0f-5 * abs(r)
            @printf(stderr, "  mismatch at [%d]: ref=%.4f  got=%.4f\n", i - 1, r, g)
            return false
        end
    end
    return true
end

@inline function base_kernel(i, a, b, c)
    @inbounds c[i] = a[i] + b[i]
    return nothing
end

@inline hadd8(a::H8, b::H8) = ntuple(k -> VecElement(a[k].value + b[k].value), Val(8))

# a8/b8/c8 are the 128-bit views of the first 8 * (n ÷ 8) elements
@inline function vectorized_kernel(i, a, b, c, a8, b8, c8, n)
    index = (i - 1) * VEC_SIZE  # 0-based first element of this item
    if n - index < VEC_SIZE  # tail (an item past n does nothing)
        for k in index+1:n
            @inbounds c[k] = a[k] + b[k]
        end
    else
        @inbounds c8[i] = hadd8(a8[i], b8[i])
    end
    return nothing
end

# 128 consecutive items cover one CUDA block's 16x256 tile; a8/b8/c8 index 8-element groups
@inline function tv_kernel(i, a8, b8, c8, M, N)
    t = (i - 1) % Int32
    blk, tid = divrem(t, TV_THREADS)
    by, bx = divrem(blk, N ÷ TILE_N)  # blk = by * gridDim.x + bx
    blk_row = by * TILE_M
    blk_col = bx * TILE_N
    warp_id, lane_id = divrem(tid, WARP_SIZE)
    row_start = blk_row + warp_id * VALS_M
    col_start = blk_col + lane_id * VALS_N
    for vm in Int32(0):VALS_M-Int32(1)
        row = row_start + vm
        base = Int(row) * N + col_start  # multiple of 8
        j = base ÷ 8 + 1
        @inbounds c8[j] = hadd8(a8[j], b8[j])
    end
    return nothing
end

function tv_layout_supported(M, N)
    if M <= 0 || N <= 0
        @printf(stderr, "tv_layout: M and N must be positive (got %d x %d)\n", M, N)
        return false
    end
    if M % TILE_M != 0
        @printf(stderr, "tv_layout: M=%d must be divisible by TILE_M=%d (%d warps x %d rows per thread)\n",
                M, TILE_M, WARPS, VALS_M)
        return false
    end
    if N % TILE_N != 0
        @printf(stderr, "tv_layout: N=%d must be divisible by TILE_N=%d (%d lanes x %d values per thread)\n",
                N, TILE_N, WARP_SIZE, VALS_N)
        return false
    end
    return true
end

function print_result(pass, ms, gbps, repeat)
    @printf("  correctness : %s\n", pass ? "PASS" : "FAIL")
    @printf("  avg  time   : %.3f ms  (%d iters)\n", ms, repeat)
    @printf("  bandwidth   : %.1f GB/s\n\n", gbps)
end

function bench(run, dC, hRef, hOut, repeat, bytes_moved)
    fill!(dC, Float16(0))
    run()  # also the JIT warm-up
    copyto!(hOut, dC)
    pass = allclose(hRef, hOut)
    t = elapsed_ns() do
        for _ in 1:repeat
            run()
        end
    end
    ms = Float32(t * 1e-6 / repeat)
    gbps = Float32(bytes_moved / (ms * 1e-3) / 1e9)
    print_result(pass, ms, gbps, repeat)
    return ms, gbps
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of rows> <number of columns> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    M = parse(Int32, args[1])
    N = parse(Int32, args[2])
    repeat = parse(Int, args[3])

    if M <= 0 || N <= 0 || repeat <= 0
        println(stderr, "rows, columns and repeat must all be positive")
        exit(1)
    end
    tv_layout_supported(M, N) || exit(1)

    total = Int(M) * N
    hA = Vector{Float16}(undef, total)
    hB = Vector{Float16}(undef, total)
    hOut = Vector{Float16}(undef, total)
    hRef = Vector{Float32}(undef, total)

    fill_values!(hRef, hA, hB, CRand(42))

    dA = JACC.array(hA)
    dB = JACC.array(hB)
    dC = JACC.array(Float16, total)
    n8 = VEC_SIZE * (total ÷ VEC_SIZE)
    dA8, dB8, dC8 = (reinterpret(H8, view(d, 1:n8)) for d in (dA, dB, dC))

    bytes_moved = 3.0 * total * sizeof(Float16)

    run_base() = JACC.parallel_for(range = total, f = base_kernel, args = (dA, dB, dC),
                                   threads = 256, sync = false, shmem_size = 0)
    run_vec() = JACC.parallel_for(range = cld(total, VEC_SIZE), f = vectorized_kernel,
                                  args = (dA, dB, dC, dA8, dB8, dC8, total),
                                  threads = 256, sync = false, shmem_size = 0)
    run_tv() = JACC.parallel_for(range = total ÷ (VALS_M * VALS_N), f = tv_kernel,
                                 args = (dA8, dB8, dC8, M, N),
                                 threads = Int(TV_THREADS), sync = false, shmem_size = 0)

    println("=== Base (one thread per element) ===")
    r1 = bench(run_base, dC, hRef, hOut, repeat, bytes_moved)
    println("=== Vectorised (8×fp16 = 128-bit load per thread) ===")
    r2 = bench(run_vec, dC, hRef, hOut, repeat, bytes_moved)
    println("=== TV-layout (block tile 16×256, 8×fp16 per thread per row) ===")
    r3 = bench(run_tv, dC, hRef, hOut, repeat, bytes_moved)

    line = "─"^53
    println(line)
    @printf("%-12s  %9s  %10s\n", "Kernel", "Avg(ms)", "BW(GB/s)")
    println(line)
    @printf("%-12s  %9.3f  %10.1f\n", "base", r1...)
    @printf("%-12s  %9.3f  %10.1f\n", "vectorized", r2...)
    @printf("%-12s  %9.3f  %10.1f\n", "tv_layout", r3...)
    println(line)
end

main(ARGS)
