# fhd: MRI F^H d computation (MRI-Q style). Ported from fhd-cuda.
# Usage: julia --project=../jacc-common main.jl <#samples> <#voxels> <verify>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const CHUNK_S = 4096

struct KData
    x::Float32
    y::Float32
    z::Float32
end

const TWO_PI = 2.0f0 * Float32(pi)

# k is the chunk buffer (__constant__ in the original); rmu/imu are read from offset off
@inline function cmpfhd(n, k, rmu, imu, rfhd, ifhd, x, y, z, off::Int32, voxels::Int32)
    @inbounds begin
        xn = x[n]; yn = y[n]; zn = z[n]
        rfhdn = rfhd[n]; ifhdn = ifhd[n]
        for m in Int32(1):voxels
            km = k[m]
            e = TWO_PI * muladd(km.z, zn, muladd(km.y, yn, km.x * xn))
            c = @fastmath cos(e)  # __cosf
            s = @fastmath sin(e)  # __sinf
            r = rmu[off + m]; im = imu[off + m]
            rfhdn += muladd(r, c, -im * s)
            ifhdn += muladd(im, c, r * s)
        end
        rfhd[n] = rfhdn; ifhd[n] = ifhdn
    end
    return nothing
end

pm(r) = r % 2 != 0 ? 0.1 : -0.1

function main(args)
    if length(args) != 3
        @printf("Usage: %s <#samples> <#voxels> <verify>\n", PROGRAM_FILE)
        exit(1)
    end
    samples = parse(Int32, args[1])
    voxels = parse(Int32, args[2])
    verify = parse(Int32, args[3])

    h_rmu = Vector{Float32}(undef, voxels)
    h_imu = Vector{Float32}(undef, voxels)
    h_kx = Vector{Float32}(undef, voxels)
    h_ky = Vector{Float32}(undef, voxels)
    h_kz = Vector{Float32}(undef, voxels)
    h_k = Vector{KData}(undef, voxels)

    h_rfhd = Vector{Float32}(undef, samples)
    h_ifhd = Vector{Float32}(undef, samples)
    h_x = Vector{Float32}(undef, samples)
    h_y = Vector{Float32}(undef, samples)
    h_z = Vector{Float32}(undef, samples)

    rfhd = Vector{Float32}(undef, samples)
    ifhd = Vector{Float32}(undef, samples)

    g = CRand(2)
    for i in 1:samples
        h_rfhd[i] = Float32(i - 1) / Float32(samples)
        h_ifhd[i] = Float32(i - 1) / Float32(samples)
        # float + double, then narrowed to float
        h_x[i] = Float32(Float64(0.3f0) + pm(crand(g)))
        h_y[i] = Float32(Float64(0.2f0) + pm(crand(g)))
        h_z[i] = Float32(Float64(0.1f0) + pm(crand(g)))
    end

    for i in 1:voxels
        h_rmu[i] = Float32(i - 1) / Float32(voxels)
        h_imu[i] = Float32(i - 1) / Float32(voxels)
        h_kx[i] = Float32(Float64(0.1f0) + pm(crand(g)))
        h_ky[i] = Float32(Float64(0.2f0) + pm(crand(g)))
        h_kz[i] = Float32(Float64(0.3f0) + pm(crand(g)))
        h_k[i] = KData(h_kx[i], h_ky[i], h_kz[i])
    end

    print("Run FHd on a device\n")
    d_rmu = JACC.array(h_rmu)
    d_imu = JACC.array(h_imu)
    d_rfhd = JACC.array(h_rfhd)
    d_ifhd = JACC.array(h_ifhd)
    d_x = JACC.array(h_x)
    d_y = JACC.array(h_y)
    d_z = JACC.array(h_z)
    d_k = JACC.array(KData, CHUNK_S)

    nchunks = cld(Int(voxels), CHUNK_S)

    # JIT warm-up with an empty voxel loop (leaves rfhd/ifhd unchanged)
    JACC.parallel_for(range = Int(samples), f = cmpfhd,
                      args = (d_k, d_rmu, d_imu, d_rfhd, d_ifhd, d_x, d_y, d_z, Int32(0), Int32(0)),
                      threads = 256, shmem_size = 0)

    time = elapsed_ns() do
        c = CHUNK_S
        for i in 0:nchunks - 1
            if i == nchunks - 1
                c = Int(voxels) - CHUNK_S * i
            end
            copyto!(d_k, 1, h_k, i * CHUNK_S + 1, c)  # cudaMemcpyToSymbol
            JACC.parallel_for(range = Int(samples), f = cmpfhd,
                              args = (d_k, d_rmu, d_imu, d_rfhd, d_ifhd, d_x, d_y, d_z,
                                      Int32(i * CHUNK_S), Int32(c)),
                              threads = 256, sync = false, shmem_size = 0)
        end
    end
    @printf("Device execution time %f (s)\n", time * 1.0f-9)

    copyto!(rfhd, d_rfhd)
    copyto!(ifhd, d_ifhd)

    if verify != 0
        print("Computing root mean square error between host and device results.\n")
        print("This will take a while..\n")

        Threads.@threads for n in 1:samples
            r = h_rfhd[n]
            i = h_ifhd[n]
            for m in 1:voxels
                e = TWO_PI * (h_kx[m] * h_x[n] + h_ky[m] * h_y[n] + h_kz[m] * h_z[n])
                c = cos(e)
                s = sin(e)
                r += h_rmu[m] * c - h_imu[m] * s
                i += h_imu[m] * c + h_rmu[m] * s
            end
            h_rfhd[n] = r
            h_ifhd[n] = i
        end

        err = 0.0f0
        for i in 1:samples
            err += (h_rfhd[i] - rfhd[i]) * (h_rfhd[i] - rfhd[i]) +
                   (h_ifhd[i] - ifhd[i]) * (h_ifhd[i] - ifhd[i])
        end
        @printf("RMSE = %f\n", sqrt(err / Float32(2 * samples)))
    end
    return 0
end

exit(main(ARGS))
