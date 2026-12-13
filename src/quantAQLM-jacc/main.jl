# quantAQLM: AQLM 1x16 codebook matrix-vector product (Code1x16MatVec).
# Ported from quantAQLM-cuda. Usage: julia --project=../jacc-common main.jl
#
# CUDA's launch shape is kept: one warp per output row, 32 * thread_m threads
# per block, the input vector staged through a padded shared tile, then a
# __shfl_down_sync tree; the shuffle tree becomes a shared-memory tree with
# JACC.sync_workgroup at each step (same order for lane 0). int4 loads are
# 16-byte VecElement tuples; __hfma2 is a Float16 fma per component.
#
# The original writes each output vector as prob_m = 12288 halves starting at
# 384 * i in a 1536-half buffer (out of bounds); here the buffer is large
# enough for those writes, and the first 1536 halves are the result.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F = Int32(9)
const THREAD_M = 16
const V4 = NTuple{4,VecElement{UInt32}}     # int4 of half2 pairs
const C8 = NTuple{8,VecElement{UInt16}}     # int4 of 8 codes
const SH_B = 4 * 32 * Int(F)                # sh_b as UInt32, then the reduction slots

@inline lo(x::UInt32) = reinterpret(Float16, x % UInt16)
@inline hi(x::UInt32) = reinterpret(Float16, (x >> 16) % UInt16)

@inline function code1x16_matvec_kernel(i, A, B, b_off::Int32, C, c_off::Int32, codebook,
                                        prob_m::Int32, prob_k::Int32, sizes::NTuple{4,Int32},
                                        codebook_stride::Int32, ::Val{TH}, tmpl) where {TH}
    sh = shared_inline(tmpl)
    bid, t = divrem((i - 1) % Int32, Int32(TH))
    lane = t & Int32(31)
    a_gl_stride = prob_k ÷ Int32(64)
    a_gl_rd = Int32(TH ÷ 32) * bid + (t >> Int32(5))
    pred = a_gl_rd < prob_m

    cb = Int32(0)
    if pred
        j = 1
        while a_gl_rd >= sizes[j]
            cb += codebook_stride
            j += 1
        end
    end

    b_gl_rd = Int32(0)
    c_gl_wr = a_gl_rd
    a_gl_rd = a_gl_stride * a_gl_rd + lane
    a_gl_end = a_gl_rd + a_gl_stride - lane
    res = 0.0f0
    kb = prob_k ÷ Int32(8)

    iters = (kb + Int32(8 * 32 - 1)) ÷ Int32(8 * 32)
    while iters > Int32(0)
        JACC.sync_workgroup()
        ii = t
        while ii < Int32(32 * 8)
            if b_gl_rd + ii < kb
                @inbounds v = B[b_off + b_gl_rd + ii + Int32(1)]
                d = Int32(4) * (F * (ii ÷ Int32(8)) + ii % Int32(8))
                Base.Cartesian.@nexprs 4 w -> (@inbounds sh[d + w] = v[w].value)
            end
            ii += Int32(TH)
        end
        JACC.sync_workgroup()
        b_gl_rd += Int32(32 * 8)

        b_sh_rd = F * lane
        if pred && a_gl_rd < a_gl_end
            @inbounds enc = A[a_gl_rd + Int32(1)]
            Base.Cartesian.@nexprs 8 k -> begin
                @inbounds dec = codebook[cb + Int32(enc[k].value) + Int32(1)]
                rx = Float16(0)
                ry = Float16(0)
                Base.Cartesian.@nexprs 4 j -> begin
                    @inbounds bj = sh[Int32(4) * b_sh_rd + Int32(j)]
                    aj = dec[j].value
                    rx = fma(lo(aj), lo(bj), rx)
                    ry = fma(hi(aj), hi(bj), ry)
                end
                res += Float32(rx) + Float32(ry)
                b_sh_rd += Int32(1)
            end
            a_gl_rd += Int32(32)
        end
        iters -= Int32(1)
    end

    # __shfl_down_sync tree (res += partner), every work item reaches the barriers
    r = Int32(SH_B) + t + Int32(1)
    @inbounds sh[r] = reinterpret(UInt32, res)
    JACC.sync_workgroup()
    off = Int32(16)
    while off > Int32(0)
        if lane < off
            @inbounds sh[r] = reinterpret(UInt32, reinterpret(Float32, sh[r]) + reinterpret(Float32, sh[r + off]))
        end
        JACC.sync_workgroup()
        off >>= Int32(1)
    end
    if pred && lane == Int32(0)
        @inbounds C[c_off + c_gl_wr + Int32(1)] = Float16(reinterpret(Float32, sh[r]))
    end
    return nothing
end

function code1x16_matvec(A, B, b_off, C, c_off, codebook, prob_m, prob_k, sizes, codebook_stride, sms)
    waves = 0
    thread_m = 0
    while true
        waves += 1
        thread_m = cld(prob_m, waves * sms)
        thread_m > THREAD_M || break
    end
    blocks = cld(prob_m, thread_m)
    threads = 32 * thread_m
    launch!(Val(threads), blocks, A, B, b_off, C, c_off, codebook, prob_m, prob_k, sizes, codebook_stride)
end

function launch!(::Val{TH}, blocks, A, B, b_off, C, c_off, codebook, prob_m, prob_k, sizes, codebook_stride) where {TH}
    tmpl = SharedZeros{UInt32,SH_B + TH}()
    run = () -> JACC.parallel_for(range = blocks * TH, f = code1x16_matvec_kernel,
                                  args = (A, B, Int32(b_off), C, Int32(c_off), codebook, Int32(prob_m),
                                          Int32(prob_k), sizes, Int32(codebook_stride), Val(TH), tmpl),
                                  sync = false, threads = TH, shmem_size = sizeof(UInt32) * (SH_B + TH))
    t = elapsed_ns(run)
    @printf("kernel execution time: %f (us)\n", (Float32(t) * 1.0f-3) / 1)
end

function main(args)
    b = 4
    input_size = b * 4096
    output_size = b * 12288 ÷ 32
    rows = 512
    cols = 12288
    code_size = cols * rows
    entries = 65536
    codebook_size = 3 * entries * 8
    sizes = (Int32(4096), Int32(8192), Int32(12288), Int32(122880))
    codebook_stride = entries * 8 * 2 ÷ 16

    g = CRand(123)
    h_input = Vector{Float16}(undef, input_size)
    for i in 0:input_size-1
        h_input[i + 1] = Float16(Float32(i) / Float32(input_size))
    end
    h_codes = Vector{UInt16}(undef, code_size)
    for i in 1:code_size
        h_codes[i] = (crand(g) % Int32(65536) - Int32(32768)) % UInt16
    end
    h_codebook = Vector{Float16}(undef, codebook_size)
    for i in 0:codebook_size-1
        h_codebook[i + 1] = Float16(Float32(i) / Float32(codebook_size))
    end

    d_input = JACC.array(collect(reinterpret(V4, reinterpret(UInt32, h_input))))
    d_codes = JACC.array(collect(reinterpret(C8, h_codes)))
    d_codebook = JACC.array(collect(reinterpret(V4, reinterpret(UInt32, h_codebook))))
    # room for the original's out-of-bounds writes (see the header)
    d_output = JACC.zeros(Float16, 384 * (b - 1) + 12288)

    prob_m = 12288
    prob_k = 4096
    # shortcut: cudaDevAttrMultiProcessorCount fixed to the RTX 3060's 28 SMs (JACC
    # exposes no SM count); set SM_COUNT for another GPU.
    sms = parse(Int, get(ENV, "SM_COUNT", "28"))

    # untimed JIT warm-up of the same launch (overwritten below)
    redirect_stdout(devnull) do
        code1x16_matvec(d_codes, d_input, 0, d_output, 0, d_codebook, prob_m, prob_k, sizes, codebook_stride, sms)
    end

    for i in 0:b-1
        code1x16_matvec(d_codes, d_input, 512 * i, d_output, 12288 ÷ 32 * i, d_codebook,
                        prob_m, prob_k, sizes, codebook_stride, sms)
    end

    h_output = Array(d_output)[1:output_size]

    if get(ENV, "DEBUG", "") == "yes"
        for i in 0:b-1, j in 0:12288÷32-1
            @printf("row=%d col=%d val=%f\n", i, j, Float32(h_output[12288 ÷ 32 * i + j + 1]))
        end
    end
end

main(ARGS)
