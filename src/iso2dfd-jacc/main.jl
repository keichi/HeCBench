# iso2dfd: 2D finite-difference acoustic isotropic wave propagation (2nd order in space and time).
# Ported from iso2dfd-omp (output text as in iso2dfd-cuda). Usage: julia --project=../jacc-common main.jl n1 n2 Iterations
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DT = 0.002f0
const DXY = 20.0f0
const HALF_LENGTH = 1

function usage(programName)
    println(" Incorrect parameters ")
    print(" Usage: ")
    println(programName, " n1 n2 Iterations ")
    println()
    println(" n1 n2      : Grid sizes for the stencil ")
    println(" Iterations : No. of timesteps. ")
end

function initialize(ptr_prev, ptr_next, ptr_vel, nRows, nCols)
    println("Initializing ... ")
    # Define source wavelet
    wavelet = Float32[0.016387336, -0.041464937, -0.067372555, 0.386110067,
                      0.812723635, 0.416998396, 0.076488599, -0.059434419,
                      0.023680172, 0.005611435, 0.001823209, -0.000720549]
    fill!(ptr_prev, 0.0f0)
    fill!(ptr_next, 0.0f0)
    # pre-compute squared value of sample wave velocity v*v (v = 1500 m/s)
    fill!(ptr_vel, 2250000.0f0)
    # Add a source to initial wavefield as an initial condition
    for s in 11:-1:0
        for i in (nRows ÷ 2 - s):(nRows ÷ 2 + s - 1)
            offset = i * nCols
            for k in (nCols ÷ 2 - s):(nCols ÷ 2 + s - 1)
                ptr_prev[offset + k + 1] = wavelet[s + 1]
            end
        end
    end
end

function within_epsilon(output, reference, dimx, dimy, radius, delta)
    # The original writes the error lines to ./error_diff.txt (stderr if it cannot open it).
    fp = open("./error_diff.txt", "w")
    error = false
    norm2 = 0.0
    p = 1
    for iy in 0:(dimy - 1), ix in 0:(dimx - 1)
        if ix >= radius && ix < dimx - radius && iy >= radius && iy < dimy - radius
            difference = abs(reference[p] - output[p])
            norm2 += difference * difference
            if difference > delta
                error = true
                @printf(fp, " ERROR: (%d,%d)\t%e instead of %e (|e|=%e)\n", ix, iy,
                        output[p], reference[p], difference)
            end
        end
        p += 1
    end
    close(fp)
    norm2 = sqrt(norm2)
    error && @printf("error (Euclidean norm): %.9e\n", norm2)
    return error
end

# CPU implementation for wavefield modeling (rows within a time step are independent)
function iso_2dfd_iteration_cpu(next, prev, vel, dtDIVdxy, nRows, nCols, nIterations)
    for k in 1:nIterations
        Threads.@threads for i in 1:(nRows - HALF_LENGTH - 1)
            for j in 1:(nCols - HALF_LENGTH - 1)
                gid = j + i * nCols + 1
                value = 0.0f0
                value += prev[gid + 1] - 2.0f0 * prev[gid] + prev[gid - 1]
                value += prev[gid + nCols] - 2.0f0 * prev[gid] + prev[gid - nCols]
                value *= dtDIVdxy * vel[gid]
                next[gid] = 2.0f0 * prev[gid] - next[gid] + value
            end
        end
        next, prev = prev, next  # Swap arrays
    end
end

@inline function iso_2dfd_kernel(i, next, prev, vel, dtDIVdxy::Float32, nRows::Int32, nCols::Int32)
    gidRow, gidCol = divrem((i - 1) % Int32, nCols)
    # First check if gid is inside the effective grid (not in halo)
    if (gidCol >= HALF_LENGTH && gidCol < nCols - HALF_LENGTH) &&
       (gidRow >= HALF_LENGTH && gidRow < nRows - HALF_LENGTH)
        gid = i
        @inbounds begin
            p = prev[gid]
            value = 0.0f0
            value += prev[gid + 1] - 2.0f0 * p + prev[gid - 1]
            value += prev[gid + nCols] - 2.0f0 * p + prev[gid - nCols]
            value *= dtDIVdxy * vel[gid]
            next[gid] = 2.0f0 * p - next[gid] + value
        end
    end
    return nothing
end

function main(args)
    local nRows, nCols, nIterations
    try
        nRows = parse(Int, args[1])
        nCols = parse(Int, args[2])
        nIterations = parse(Int, args[3])
    catch
        usage("main.jl")
        exit(1)
    end

    nsize = nRows * nCols
    prev_base = Vector{Float32}(undef, nsize)
    next_base = Vector{Float32}(undef, nsize)
    next_cpu = Vector{Float32}(undef, nsize)
    vel_base = Vector{Float32}(undef, nsize)

    # Compute constant value (delta t)^2 (delta x)^2. To be used in wavefield update
    dtDIVdxy = (DT * DT) / (DXY * DXY)

    initialize(prev_base, next_base, vel_base, nRows, nCols)

    println("Grid Sizes: ", nRows, " ", nCols)
    println("Iterations: ", nIterations)
    println()
    println("Computing wavefield in device ..")

    d_next = JACC.array(next_base)
    d_prev = JACC.array(prev_base)
    d_vel = JACC.array(vel_base)

    launch(next, prev) = JACC.parallel_for(range = nsize, f = iso_2dfd_kernel,
        args = (next, prev, d_vel, dtDIVdxy, Int32(nRows), Int32(nCols)),
        threads = 256, shmem_size = 0, sync = false)

    # JIT warm-up on scratch copies (the kernel updates the wavefield in place)
    launch(JACC.array(next_base), JACC.array(prev_base))

    ktime = elapsed_ns() do
        for k in 0:(nIterations - 1)
            # alternating the 'next' and 'prev' parameters which effectively
            #    swaps their content at every iteration.
            launch(k % 2 != 0 ? d_prev : d_next, k % 2 != 0 ? d_next : d_prev)
        end
    end
    @printf("Total kernel execution time %g (ms)\n", Float32(ktime) * 1.0f-6)
    @printf("Average kernel execution time %g (us)\n", (Float32(ktime) * 1.0f-3) / nIterations)

    copyto!(next_base, d_next)

    # Output final wavefield (computed by device) to binary file
    write("wavefield_snapshot.bin", next_base)

    println("Computing wavefield in CPU ..")
    initialize(prev_base, next_cpu, vel_base, nRows, nCols)
    start = time_ns()
    iso_2dfd_iteration_cpu(next_cpu, prev_base, vel_base, dtDIVdxy, nRows, nCols, nIterations)
    println("Host time: ", (time_ns() - start) ÷ 1000000, " ms")
    println()

    println("Check difference between final wavefields computed in device and host")
    error = within_epsilon(next_base, next_cpu, nRows, nCols, HALF_LENGTH, 0.1f0)
    println(error ? "FAIL" : "PASS")

    write("wavefield_snapshot_cpu.bin", next_cpu)
    println("Final wavefields (from device and CPU) written to disk")
    println("Finished.  ")
    exit(error ? 1 : 0)
end

main(ARGS)
