# mriQ: Q matrix computation for non-Cartesian MRI reconstruction (Parboil).
# Ported from mriQ-cuda. Usage: julia --project=../jacc-common main.jl <input filename> <output filename>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const PIx2 = 6.2831853071795864769252867665590058f0
const KERNEL_PHI_MAG_THREADS_PER_BLOCK = 256
const KERNEL_Q_THREADS_PER_BLOCK = 256
const KERNEL_Q_K_ELEMS_PER_GRID = 1024

struct KValues
    Kx::Float32
    Ky::Float32
    Kz::Float32
    PhiMag::Float32
end

@inline function phimag_kernel(i, phiR, phiI, phiMag)
    @inbounds begin
        real = phiR[i]
        imag = phiI[i]
        phiMag[i] = real * real + imag * imag
    end
    return nothing
end

# ck holds the tile of k values (constant memory in the original) plus one
# extra element: for odd numK the pair loop reads ck[1024], past the CUDA
# constant array; here it reads the next tile's first value instead.
@inline function q_kernel(xi, numK::Int32, kGlobalIndex::Int32, ck, x, y, z, Qr, Qi)
    @fastmath @inbounds begin
        sX = x[xi]
        sY = y[xi]
        sZ = z[xi]
        sQr = Qr[xi]
        sQi = Qi[xi]
        kIndex = Int32(0)
        if numK % Int32(2) != Int32(0)
            k = ck[1]
            expArg = PIx2 * (k.Kx * sX + k.Ky * sY + k.Kz * sZ)
            sQr += k.PhiMag * cos(expArg)
            sQi += k.PhiMag * sin(expArg)
            kIndex += Int32(1)
            kGlobalIndex += Int32(1)
        end
        while kIndex < KERNEL_Q_K_ELEMS_PER_GRID && kGlobalIndex < numK
            k = ck[kIndex + 1]
            expArg = PIx2 * (k.Kx * sX + k.Ky * sY + k.Kz * sZ)
            sQr += k.PhiMag * cos(expArg)
            sQi += k.PhiMag * sin(expArg)
            k1 = ck[kIndex + 2]
            expArg1 = PIx2 * (k1.Kx * sX + k1.Ky * sY + k1.Kz * sZ)
            sQr += k1.PhiMag * cos(expArg1)
            sQi += k1.PhiMag * sin(expArg1)
            kIndex += Int32(2)
            kGlobalIndex += Int32(2)
        end
        Qr[xi] = sQr
        Qi[xi] = sQi
    end
    return nothing
end

computePhiMag(numK, phiR_d, phiI_d, phiMag_d) =
    JACC.parallel_for(range = numK, f = phimag_kernel, args = (phiR_d, phiI_d, phiMag_d),
                      sync = false, threads = KERNEL_PHI_MAG_THREADS_PER_BLOCK, shmem_size = 0)

function computeQ(numK, numX, x_d, y_d, z_d, kVals, ck_d, Qr_d, Qi_d)
    QGrids = cld(numK, KERNEL_Q_K_ELEMS_PER_GRID)
    for QGrid in 0:QGrids-1
        QGridBase = QGrid * KERNEL_Q_K_ELEMS_PER_GRID
        numElems = min(KERNEL_Q_K_ELEMS_PER_GRID + 1, numK - QGridBase)
        copyto!(ck_d, 1, kVals, QGridBase + 1, numElems)  # cudaMemcpyToSymbol (synchronous)
        JACC.parallel_for(range = numX, f = q_kernel,
                          args = (Int32(numK), Int32(QGridBase), ck_d, x_d, y_d, z_d, Qr_d, Qi_d),
                          sync = false, threads = KERNEL_Q_THREADS_PER_BLOCK, shmem_size = 0)
    end
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <input filename> <output filename>")
        exit(1)
    end
    inputFileName, outputFileName = args

    if !isfile(inputFileName)
        println(stderr, "Cannot open input file")
        exit(255)
    end
    kx, ky, kz, x, y, z, phiR, phiI = open(inputFileName) do io
        numK = read(io, Int32)
        numX = read(io, Int32)
        # fread with short reads: the data set holds only kx..z, so phiR and
        # phiI stay as memalign returned them (fresh mmap pages, zero); zero-fill
        rd(n) = (a = zeros(Float32, n); readbytes!(io, reinterpret(UInt8, a)); a)
        rd(numK), rd(numK), rd(numK), rd(numX), rd(numX), rd(numX), rd(numK), rd(numK)
    end
    numK, numX = length(kx), length(x)
    @printf("%d pixels in output; %d samples in trajectory\n", numX, numK)

    # GPU section 1 (precompute PhiMag)
    phiR_d = JACC.array(phiR)
    phiI_d = JACC.array(phiI)
    phiMag_d = JACC.array(Float32, numK)

    computePhiMag(numK, phiR_d, phiI_d, phiMag_d)  # JIT warm-up (idempotent)
    time = elapsed_ns(() -> computePhiMag(numK, phiR_d, phiI_d, phiMag_d))
    @printf("computePhiMag time: %f s\n", time * 1e-9)
    phiMag = Array(phiMag_d)

    kVals = [KValues(kx[k], ky[k], kz[k], phiMag[k]) for k in 1:numK]

    # GPU section 2
    x_d = JACC.array(x)
    y_d = JACC.array(y)
    z_d = JACC.array(z)
    Qr_d = JACC.zeros(Float32, numX)
    Qi_d = JACC.zeros(Float32, numX)
    ck_d = JACC.array(KValues, KERNEL_Q_K_ELEMS_PER_GRID + 1)

    # JIT warm-up on a one-tile problem, then reset the accumulators
    computeQ(min(numK, 2), numX, x_d, y_d, z_d, kVals, ck_d, Qr_d, Qi_d)
    fill!(Qr_d, 0.0f0)
    fill!(Qi_d, 0.0f0)

    time = elapsed_ns(() -> computeQ(numK, numX, x_d, y_d, z_d, kVals, ck_d, Qr_d, Qi_d))
    @printf("computeQ time: %f s\n", time * 1e-9)

    Qr = Array(Qr_d)
    Qi = Array(Qi_d)
    open(outputFileName, "w") do io
        write(io, UInt32(numX))
        write(io, Qr)
        write(io, Qi)
    end
end

main(ARGS)
