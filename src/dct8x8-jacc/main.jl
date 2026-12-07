# dct8x8: forward and inverse 8x8 DCT of an image.
# Ported from dct8x8-cuda. Usage: julia --project=../jacc-common main.jl <image width> <image height> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC
using Base.Cartesian: @nexprs, @ntuple

const BLOCK_SIZE = 8
const C_a = 1.3870398453221474618216191915664f0
const C_b = 1.3065629648763765278566431734272f0
const C_c = 1.1758756024193587169744671046113f0
const C_d = 0.78569495838710218127789736765722f0
const C_e = 0.54119610014619698439972320536639f0
const C_f = 0.27589937928294301233595756366937f0
const C_norm = 0.35355339059327376220042218105242f0

# The fast 8-point (i)DCT on 8 values, shared by the kernels and the reference.
@inline function DCT8(D::NTuple{8,Float32})
    X07P = D[1] + D[8]; X16P = D[2] + D[7]; X25P = D[3] + D[6]; X34P = D[4] + D[5]
    X07M = D[1] - D[8]; X61M = D[7] - D[2]; X25M = D[3] - D[6]; X43M = D[5] - D[4]
    X07P34PP = X07P + X34P; X07P34PM = X07P - X34P
    X16P25PP = X16P + X25P; X16P25PM = X16P - X25P
    return (C_norm * (X07P34PP + X16P25PP),
            C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M),
            C_norm * (C_b * X07P34PM + C_e * X16P25PM),
            C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M),
            C_norm * (X07P34PP - X16P25PP),
            C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M),
            C_norm * (C_e * X07P34PM - C_b * X16P25PM),
            C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M))
end

@inline function IDCT8(D::NTuple{8,Float32})
    Y04P = D[1] + D[5]
    Y2b6eP = C_b * D[3] + C_e * D[7]
    Y04P2b6ePP = Y04P + Y2b6eP
    Y04P2b6ePM = Y04P - Y2b6eP
    Y7f1aP3c5dPP = C_f * D[8] + C_a * D[2] + C_c * D[4] + C_d * D[6]
    Y7a1fM3d5cMP = C_a * D[8] - C_f * D[2] + C_d * D[4] - C_c * D[6]
    Y04M = D[1] - D[5]
    Y2e6bM = C_e * D[3] - C_b * D[7]
    Y04M2e6bMP = Y04M + Y2e6bM
    Y04M2e6bMM = Y04M - Y2e6bM
    Y1c7dM3f5aPM = C_c * D[2] - C_d * D[8] - C_f * D[4] - C_a * D[6]
    Y1d7cP3a5fMM = C_d * D[2] + C_c * D[8] - C_a * D[4] + C_f * D[6]
    return (C_norm * (Y04P2b6ePP + Y7f1aP3c5dPP),
            C_norm * (Y04M2e6bMP + Y1c7dM3f5aPM),
            C_norm * (Y04M2e6bMM + Y1d7cP3a5fMM),
            C_norm * (Y04P2b6ePM - Y7a1fM3d5cMP),
            C_norm * (Y04P2b6ePM + Y7a1fM3d5cMP),
            C_norm * (Y04M2e6bMM - Y1d7cP3a5fMM),
            C_norm * (Y04M2e6bMP - Y1c7dM3f5aPM),
            C_norm * (Y04P2b6ePP - Y7f1aP3c5dPP))
end

# The CUDA kernel stages 32x16 pixels in shared memory: each thread loads a
# column of its 8x8 block, transforms one row, then one column, through the
# shared tile (warp-synchronous, no __syncthreads). JACC has no block-shared
# memory, so here one work item transforms a whole 8x8 block in registers:
# 8 row transforms, then 8 column transforms. Only full blocks are
# processed, as in the original. Rows are loaded and stored as two 16-byte
# vectors (src and dst are viewed as 4-float vectors): with scalar accesses
# the kernel was 3.2x slower than CUDA (8 partial stores per 32-byte sector).
const F4 = NTuple{4,VecElement{Float32}}

@inline function dct8x8_kernel(q, dst, src, stride4::Int32, nbx::Int32, f::F) where {F}
    by, bx = divrem((q - 1) % Int32, nbx)
    base = (by * Int32(BLOCK_SIZE)) * stride4 + bx * Int32(2) + Int32(1)  # in 4-float units
    @nexprs 8 i -> begin
        @inbounds a_i = src[base + Int32(i - 1) * stride4]
        @inbounds b_i = src[base + Int32(i - 1) * stride4 + Int32(1)]
        r_i = f((a_i[1].value, a_i[2].value, a_i[3].value, a_i[4].value,
                 b_i[1].value, b_i[2].value, b_i[3].value, b_i[4].value))
    end
    @nexprs 8 j -> (c_j = f(@ntuple 8 i -> r_i[j]))
    @nexprs 8 i -> begin
        @inbounds dst[base + Int32(i - 1) * stride4] = (VecElement(c_1[i]), VecElement(c_2[i]), VecElement(c_3[i]), VecElement(c_4[i]))
        @inbounds dst[base + Int32(i - 1) * stride4 + Int32(1)] = (VecElement(c_5[i]), VecElement(c_6[i]), VecElement(c_7[i]), VecElement(c_8[i]))
    end
    return nothing
end

# stride is a multiple of 4 here (imageW, and blocks start at multiples of 8)
function DCT8x8!(d_Dst, d_Src, stride, imageH, imageW, f)
    @assert stride % 4 == 0 "the vector loads need the image width to be a multiple of 4"
    nbx = imageW ÷ BLOCK_SIZE
    nby = imageH ÷ BLOCK_SIZE
    JACC.parallel_for(range = Int(nbx * nby), f = dct8x8_kernel,
                      args = (reinterpret(F4, d_Dst), reinterpret(F4, d_Src), Int32(stride ÷ 4), Int32(nbx), f),
                      sync = false, threads = 256, shmem_size = 0)
end

function DCT8x8CPU!(dst, src, stride, imageH, imageW, f)
    i = 0
    while i + BLOCK_SIZE - 1 < imageH
        j = 0
        while j + BLOCK_SIZE - 1 < imageW
            for k in 0:(BLOCK_SIZE - 1)  # rows
                o = (i + k) * stride + j
                r = f(ntuple(l -> src[o + l], Val(8)))
                for l in 1:8; dst[o + l] = r[l]; end
            end
            for k in 0:(BLOCK_SIZE - 1)  # columns
                o = i * stride + j + k + 1
                c = f(ntuple(l -> dst[o + (l - 1) * stride], Val(8)))
                for l in 1:8; dst[o + (l - 1) * stride] = c[l]; end
            end
            j += BLOCK_SIZE
        end
        i += BLOCK_SIZE
    end
end

function Verify(h_OutputGPU, h_OutputCPU, h_Input, stride, imageH, imageW, f)
    print("Comparing against Host/C++ computation...\n")
    DCT8x8CPU!(h_OutputCPU, h_Input, stride, imageH, imageW, f)
    sum = 0.0
    delta = 0.0
    for i in 0:(imageH - 1), j in 0:(imageW - 1)
        c = h_OutputCPU[i * stride + j + 1]
        g = h_OutputGPU[i * stride + j + 1]
        sum += c * c          # float products, accumulated in double as in C
        delta += (g - c) * (g - c)
    end
    L2norm = sqrt(delta / sum)
    @printf("Relative L2 norm: %.3e\n\n", L2norm)
    println(L2norm < 1e-6 ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <image width> <image height> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    imageW = parse(Int, args[1])
    imageH = parse(Int, args[2])
    numIterations = parse(Int, args[3])
    stride = imageW

    print("Allocating and initializing host memory...\n")
    g = CRand(2009)
    h_Input = Vector{Float32}(undef, imageH * stride)
    for i in 0:(imageH - 1), j in 0:(imageW - 1)
        h_Input[i * stride + j + 1] = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    end
    h_OutputCPU = zeros(Float32, imageH * stride)

    d_Input = JACC.array(h_Input)
    d_Output = JACC.zeros(Float32, imageH * stride)

    @printf("Performing Forward DCT8x8 of %u x %u image on the device\n\n", imageH, imageW)
    for (f, name) in ((DCT8, "DCT8x8"), (IDCT8, "IDCT8x8"))
        if f === IDCT8
            @printf("Performing Inverse DCT8x8 of %u x %u image on the device\n\n", imageH, imageW)
        end
        DCT8x8!(d_Output, d_Input, stride, imageH, imageW, f)  # JIT warm-up
        t = elapsed_ns() do
            for iter in 1:numIterations
                DCT8x8!(d_Output, d_Input, stride, imageH, imageW, f)
            end
        end
        @printf("Average %s kernel execution time %f (s)\n", name, (t * 1.0f-9) / numIterations)
        Verify(Array(d_Output), h_OutputCPU, h_Input, stride, imageH, imageW, f)
    end
end

main(ARGS)
