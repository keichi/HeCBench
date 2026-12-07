# heat2d: 2D Laplacian (heat diffusion) stencil with periodic boundaries.
# Ported from heat2d-omp. Usage: julia --project=../jacc-common main.jl LX LY NITER
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NTX = 16
const NTY = 16

# Index math is Int32 on purpose: 64-bit division (JACC's N-D ranges and Int
# arithmetic) made the kernel ~2x slower than the CUDA version.
@inline function lapl_point(x::Int32, y::Int32, out, inp, delta, norm, Lx::Int32, Ly::Int32)
    o = Int32(1)
    xp = x == Lx ? o : x + o
    xm = x == o ? Lx : x - o
    yp = y == Ly ? o : y + o
    ym = y == o ? Ly : y - o
    v00 = (y - o) * Lx + x
    @inbounds out[v00] = norm * inp[v00] + delta * (inp[(y - o) * Lx + xp] + inp[(y - o) * Lx + xm] +
                                                    inp[(yp - o) * Lx + x] + inp[(ym - o) * Lx + x])
    return nothing
end

@inline function lapl_kernel(i, out, inp, delta, norm, Lx, Ly)
    y0, x0 = divrem((i - 1) % Int32, Lx)
    lapl_point(x0 + Int32(1), y0 + Int32(1), out, inp, delta, norm, Lx, Ly)
end

function reference!(out, inp, delta, norm, Lx, Ly)
    Threads.@threads for y in Int32(1):Ly
        for x in Int32(1):Lx
            lapl_point(x, y, out, inp, delta, norm, Lx, Ly)
        end
    end
end

dev_lapl_iter!(out, inp, delta, norm, Lx, Ly) =
    JACC.parallel_for(range = Int(Lx) * Int(Ly), f = lapl_kernel,
                      args = (out, inp, delta, norm, Lx, Ly), sync = false, shmem_size = 0)

function main(args)
    if length(args) != 3
        println(stderr, " Usage: main.jl LX LY NITER")
        exit(1)
    end
    Lx, Ly, niter = parse.(Int, args)
    if Lx % NTX != 0 || Ly % NTY != 0
        @printf("Array length LX and LY must be a multiple of block size %d and %d, respectively\n", NTX, NTY)
        exit(1)
    end
    @assert niter >= 1

    Lx32, Ly32 = Int32(Lx), Int32(Ly)
    sigma = 0.01f0
    xdelta = Float32(sigma / (1.0 + 4.0 * sigma))
    xnorm = Float32(1.0 / (1.0 + 4.0 * sigma))

    @printf(" Ly,Lx = %d,%d\n", Ly, Lx)
    @printf(" niter = %d\n", niter)

    g = CRand(123)
    buffer = zeros(Float32, Lx * Ly)
    for _ in 0:16:(Lx - 1)
        x = crand(g) % Lx
        for j in 0:(Ly - 1)
            buffer[x + j * Lx + 1] = 1.0f0
        end
    end
    for _ in 0:16:(Ly - 1)
        y = crand(g) % Ly
        for j in 0:(Lx - 1)
            buffer[j + y * Lx + 1] = 1.0f0
        end
    end

    h_in = copy(buffer)
    h_out = similar(buffer)
    for _ in 1:niter
        reference!(h_out, h_in, xdelta, xnorm, Lx32, Ly32)
        h_in, h_out = h_out, h_in
    end

    d_in = JACC.array(buffer)
    d_out = JACC.zeros(Float32, Lx * Ly)
    dev_lapl_iter!(d_out, d_in, xdelta, xnorm, Lx32, Ly32)  # JIT warm-up; d_out is overwritten below

    t = elapsed_ns() do
        for _ in 1:niter
            dev_lapl_iter!(d_out, d_in, xdelta, xnorm, Lx32, Ly32)
            d_in, d_out = d_out, d_in
        end
    end
    t0 = t * 1e-3 / niter

    @printf("Device: iters = %8d, (Lx,Ly) = %6d, %6d, t = %8.1f usec/iter, BW = %6.3f GB/s, P = %6.3f Gflop/s\n",
            niter, Lx, Ly, t0, Lx * Ly * sizeof(Float32) * 2.0 / (t0 * 1.0e3), (Lx * Ly * 6.0) / (t0 * 1.0e3))

    r = Array(d_in)
    ok = true
    for i in eachindex(h_in)
        # 1e-2 as in the original: the error grows with the iteration count
        if abs(h_in[i] - r[i]) > 1e-2
            @printf("Mismatch at %d cpu=%f gpu=%f\n", i - 1, h_in[i], r[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
