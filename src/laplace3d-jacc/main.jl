# laplace3d: Jacobi iteration of the 6-point Laplace stencil on a 3D grid.
# Ported from laplace3d-cuda. Usage: julia --project=../jacc-common main.jl <NX> <NY> <NZ> <repeat> <verify>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_X = 32
const BLOCK_Y = 8

# The CUDA kernel gives each thread of a 32x8 block one (i, j) column; the
# block marches in k, keeping three planes of the tile plus halo in shared
# memory. Here a work item marches only KC planes of its column, keeping the
# values of its own node in registers and reading the four in-plane
# neighbours from global memory (cached; no block cooperation): the CUDA
# grid has only NX * NY threads, too few to hide the global loads. Each run
# of 256 consecutive work items covers one 32x8 tile, as a CUDA block does.
const KC = 8

@inline function laplace3d(t, NX::Int32, NY::Int32, NZ::Int32, pitch::Int32, d_u1, d_u2)
    sixth = 1.0f0 / 6.0f0
    blk, r = divrem((t - 1) % Int32, Int32(BLOCK_X * BLOCK_Y))
    nbx = NX ÷ Int32(BLOCK_X)
    nby = (NY + Int32(BLOCK_Y - 1)) ÷ Int32(BLOCK_Y)
    kc, blk = divrem(blk, nbx * nby)
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(r, Int32(BLOCK_X))
    i = bx * Int32(BLOCK_X) + tx
    j = by * Int32(BLOCK_Y) + ty
    j < NY || return nothing
    plane = pitch * NY
    k0 = kc * Int32(KC)
    kend = min(k0 + Int32(KC), NZ)
    indg = i + j * pitch + k0 * plane + Int32(1)
    edge = i == Int32(0) || i == NX - Int32(1) || j == Int32(0) || j == NY - Int32(1)
    um = k0 > Int32(0) ? (@inbounds d_u1[indg - plane]) : 0.0f0
    @inbounds uc = d_u1[indg]
    for k in k0:(kend - Int32(1))
        up = k < NZ - Int32(1) ? (@inbounds d_u1[indg + plane]) : 0.0f0
        if edge || k == Int32(0) || k == NZ - Int32(1)
            u2 = uc  # Dirichlet b.c.'s
        else
            @inbounds u2 = (d_u1[indg - Int32(1)] + d_u1[indg + Int32(1)] +
                            d_u1[indg - pitch] + d_u1[indg + pitch] +
                            um + up) * sixth
        end
        @inbounds d_u2[indg] = u2
        um, uc = uc, up
        indg += plane
    end
    return nothing
end

# reference.h
function reference(NX, NY, NZ, u1, u2)
    sixth = 1.0f0 / 6.0f0
    for k in 0:(NZ - 1), j in 0:(NY - 1), i in 0:(NX - 1)
        ind = i + j * NX + k * NX * NY + 1
        if i == 0 || i == NX - 1 || j == 0 || j == NY - 1 || k == 0 || k == NZ - 1
            u2[ind] = u1[ind]  # Dirichlet b.c.'s
        else
            u2[ind] = (u1[ind - 1] + u1[ind + 1] +
                       u1[ind - NX] + u1[ind + NX] +
                       u1[ind - NX * NY] + u1[ind + NX * NY]) * sixth
        end
    end
end

function printHelp()
    @printf("Usage:  laplace3d [OPTION]...\n")
    @printf("6-point stencil 3D Laplace test \n")
    @printf("\n")
    @printf("Example: run 100 iterations on a 256x128x128 grid\n")
    @printf("./main 256 128 128 100 1\n")
    @printf("\n")
    @printf("Options:\n")
    @printf("Grid width\n")
    @printf("Grid height\n")
    @printf("Grid depth\n")
    @printf("Number of repetitions\n")
    @printf("verify the result\n")
end

function main(args)
    if length(args) != 5
        printHelp()
        exit(1)
    end
    NX, NY, NZ, REPEAT, verify = parse.(Int32, args)

    # NX is a multiple of 32
    (NX <= 0 || NX % 32 != 0 || NY <= 0 || NZ <= 0 || REPEAT <= 0) && exit(1)

    @printf("\nGrid dimensions: %d x %d x %d\n", NX, NY, NZ)
    @printf("Result verification %s \n", verify != 0 ? "enabled" : "disabled")

    n = Int(NX) * NY * NZ
    h_u1 = Vector{Float32}(undef, n)
    for k in 0:(NZ - 1), j in 0:(NY - 1), i in 0:(NX - 1)
        ind = i + j * NX + k * NX * NY + 1
        h_u1[ind] = (i == 0 || i == NX - 1 || j == 0 || j == NY - 1 || k == 0 || k == NZ - 1) ? 1.0f0 : 0.0f0
    end

    d_u1 = JACC.array(h_u1)
    d_u2 = JACC.zeros(Float32, n)
    pitch = NX

    bx = 1 + (NX - 1) ÷ BLOCK_X
    by = 1 + (NY - 1) ÷ BLOCK_Y
    @printf("\ndimGrid  = %d %d %d \n", bx, by, 1)
    @printf("dimBlock = %d %d %d \n", BLOCK_X, BLOCK_Y, 1)
    nthreads = Int(bx) * by * BLOCK_X * BLOCK_Y * cld(NZ, KC)

    # Warmup
    JACC.parallel_for(range = nthreads, f = laplace3d, args = (NX, NY, NZ, pitch, d_u1, d_u2), shmem_size = 0)

    # swap local copies: reassigning the captured d_u1/d_u2 would box them
    # (dynamic dispatch on every launch)
    time = elapsed_ns() do
        a, b = d_u1, d_u2
        for _ in 1:REPEAT
            JACC.parallel_for(range = nthreads, f = laplace3d, args = (NX, NY, NZ, pitch, a, b),
                              sync = false, threads = BLOCK_X * BLOCK_Y, shmem_size = 0)
            a, b = b, a
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (time * 1.0f-9) / REPEAT)

    h_u2 = Array(iseven(REPEAT) ? d_u1 : d_u2)

    if verify != 0
        h_u3 = similar(h_u1)
        for _ in 1:REPEAT
            reference(NX, NY, NZ, h_u1, h_u3)
            h_u1, h_u3 = h_u3, h_u1
        end
        ok = true
        err = 0.0f0
        for ind in 1:n  # k, j, i order
            err += (h_u1[ind] - h_u2[ind]) * (h_u1[ind] - h_u2[ind])
            if abs(h_u1[ind] - h_u2[ind]) > 1.0f-3
                ok = false
            end
        end
        # sqrtf(err / NX*NY*NZ): int operands convert to float, left to right
        @printf("\n RMS error = %f \n", sqrt(err / Float32(NX) * Float32(NY) * Float32(NZ)))
        @printf(" %s\n", ok ? "PASS" : "FAIL")
    end
end

main(ARGS)
