# Port of qkv-cuda (llm.c matmul forward, out = inp @ weight^T + bias).
# Kernel 1 (naive) and kernel 4 (8x8 outputs per thread) are JACC kernels.
# Kernel 2 (cublasSgemm T,N + add_bias kernel) is LinearAlgebra.mul! on JACC
# arrays (cuBLAS SGEMM on CUDA) + a JACC add_bias kernel. Kernel 3
# (cublasLtMatmul with the BIAS epilogue, TF32 off) is the same mul! + a JACC
# bias kernel: the epilogue is not fused into the GEMM.
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra: mul!
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

make_random_float(g, N) = [Float32(crand(g)) / Float32(2147483647) * 2.0f0 - 1.0f0 for _ in 1:N]

ceil_div(a, b) = (a + b - 1) ÷ b

# ---- CPU reference (OpenMP collapse(2) over b, t: independent rows) ----
function matmul_forward_cpu!(out, inp, weight, bias, B, T, C, OC)
    Threads.@threads for bt in 0:B*T-1
        @inbounds for o in 0:OC-1
            val = bias[o+1]
            for i in 0:C-1
                val += inp[bt*C+i+1] * weight[o*C+i+1]
            end
            out[bt*OC+o+1] = val
        end
    end
end

# ---- kernel 1: one item per output, 16x16 tiles (x = bt fastest) ----
@inline function matmul_forward_kernel1(p, out, inp, weight, bias, BT, C, OC, gx)
    blk, lane = divrem((p - 1) % Int32, Int32(256))
    by, bx = divrem(blk, gx)
    ty, tx = divrem(lane, Int32(16))
    bt = bx * Int32(16) + tx
    oc = by * Int32(16) + ty
    @inbounds if bt < BT && oc < OC
        val = bias[oc+1]
        for i in Int32(0):C-Int32(1)
            val += inp[bt*C+i+1] * weight[oc*C+i+1]
        end
        out[bt*OC+oc+1] = val
    end
    return nothing
end

# ---- add_bias (grid-stride loop -> one item per element) ----
@inline function add_bias(i, out, bias, OC)
    col = Core.Intrinsics.srem_int((i - 1) % Int32, OC)
    @inbounds out[i] += bias[col+1]
    return nothing
end

# ---- kernel 4: each item 8x8 outputs, 16x16 items per 128x128 tile ----
const F4 = NTuple{4, VecElement{Float32}}

@inline function matmul_forward_kernel4(p, out, inp4, w4, bias, C4, OC, gx)
    blk, lane = divrem((p - 1) % Int32, Int32(256))
    by, bx = divrem(blk, gx)
    # a warp covers 4 tx x 8 ty (12 distinct rows per load instead of 18)
    w, l = divrem(lane, Int32(32))
    tx = (w & Int32(3)) * Int32(4) + (l & Int32(3))
    ty = (w >> Int32(2)) * Int32(8) + (l >> Int32(2))
    row0 = Int32(128) * bx + Int32(8) * tx  # bt
    col0 = Int32(128) * by + Int32(8) * ty  # oc
    @inbounds begin
        @nexprs 8 i -> @nexprs 8 j -> v_i_j = bias[col0+j]
        for k in Int32(1):C4
            @nexprs 8 j -> r_j = w4[(col0+j-1)*C4+k]
            @nexprs 8 i -> begin
                l_i = inp4[(row0+i-1)*C4+k]
                @nexprs 8 j -> begin
                    v_i_j += l_i[1].value * r_j[1].value
                    v_i_j += l_i[2].value * r_j[2].value
                    v_i_j += l_i[3].value * r_j[3].value
                    v_i_j += l_i[4].value * r_j[4].value
                end
            end
        end
        @nexprs 8 i -> @nexprs 8 j -> out[(row0+i-1)*OC+col0+j] = v_i_j
    end
    return nothing
end

mat(a, r, c) = reshape(view(a, 1:r*c), r, c)

function matmul_forward(kernel_num, out, inp, weight, bias, B, T, C, OC)
    BT = B * T
    if kernel_num == 1
        gx = ceil_div(BT, 16)
        JACC.parallel_for(range = gx * ceil_div(OC, 16) * 256, f = matmul_forward_kernel1,
                          args = (out, inp, weight, bias, Int32(BT), Int32(C), Int32(OC), Int32(gx)),
                          threads = 256, sync = false, shmem_size = 0)
    elseif kernel_num == 2 || kernel_num == 3
        # out^T (OC x BT) = weight^T (C x OC)^T * inp^T (C x BT), column-major
        mul!(mat(out, OC, BT), transpose(mat(weight, C, OC)), mat(inp, C, BT))
        JACC.parallel_for(range = OC * BT, f = add_bias, args = (out, bias, Int32(OC)),
                          sync = false, shmem_size = 0)
    elseif kernel_num == 4
        gx = ceil_div(BT, 128)
        inp4 = reinterpret(F4, view(inp, 1:BT*C))
        w4 = reinterpret(F4, view(weight, 1:OC*C))
        JACC.parallel_for(range = gx * ceil_div(OC, 128) * 256, f = matmul_forward_kernel4,
                          args = (out, inp4, w4, bias, Int32(C ÷ 4), Int32(OC), Int32(gx)),
                          threads = 256, sync = false, shmem_size = 0)
    else
        println("Invalid kernel number")
        exit(1)
    end
    JACC.synchronize()
end

function validate_result(d_out, ref, name, n, tolerance)
    out_gpu = Array(d_out)
    nfaults = 0
    epsilon = eps(Float32)
    for i in 1:n
        isfinite(ref[i]) || continue
        t_eff = tolerance + abs(ref[i]) * epsilon
        if abs(ref[i] - out_gpu[i]) > t_eff
            @printf("Mismatch of %s at %d: CPU_ref: %f vs GPU: %f\n", name, i - 1, ref[i], out_gpu[i])
            nfaults += 1
            nfaults >= 10 && exit(1)
        end
    end
    nfaults > 0 && exit(1)
end

function main(args)
    g = CRand(0)
    B = 4; T = 1024; C = 768; OC = 768 * 3

    @printf("Device %d: %s\n", 0, JACC.backend)  # JACC exposes no device name
    enable_tf32 = 0
    @printf("enable_tf32: %d\n", enable_tf32)

    out = Vector{Float32}(undef, B * T * OC)
    inp = make_random_float(g, B * T * C)
    weight = make_random_float(g, OC * C)
    bias = make_random_float(g, OC)

    d_out = JACC.array(Float32, B * T * OC)
    d_inp = JACC.array(inp)
    d_weight = JACC.array(weight)
    d_bias = JACC.array(bias)

    kernel_num = length(args) > 0 ? something(tryparse(Int, args[1]), 0) : 1
    @printf("Using kernel %d\n", kernel_num)

    matmul_forward_cpu!(out, inp, weight, bias, B, T, C, OC)
    matmul_forward(kernel_num, d_out, d_inp, d_weight, d_bias, B, T, C, OC)
    validate_result(d_out, out, "out", B * T * OC, 1.0f-1)
    print("All results match. Starting benchmarks.\n\n")

    repeat_times = 100
    elapsed_time = 0.0f0
    for i in 1:repeat_times
        t0 = time_ns()
        matmul_forward(kernel_num, d_out, d_inp, d_weight, d_bias, B, T, C, OC)
        elapsed_time += Float32((time_ns() - t0) * 1e-6)
    end
    elapsed_time /= repeat_times

    tflops = Float32(B) * T * C * OC * 2 / elapsed_time * 1.0f3 / 1.0f12
    @printf("time %.4f ms | tflops %.2f\n", elapsed_time, tflops)
end

main(ARGS)
