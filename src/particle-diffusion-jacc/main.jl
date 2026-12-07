# particle-diffusion: Monte Carlo simulation of the diffusion of water molecules in tissue.
# Ported from particle-diffusion-omp (checked against particle-diffusion-cuda).
# Usage: julia --project=../jacc-common main.jl <Number of iterations within the kernel> <Kernel execution count>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# One particle (0-based ii); shared by the device kernel and the CPU reference.
@inline function simulate(ii::Int, a_particleX, a_particleY, a_randomX, a_randomY, a_map,
                          n_particles::Int, nIterations::Int32, grid_size::Int32, radius::Float32)
    # Each iteration:
    #  1. Updates the position of all water molecules
    #  2. Checks if water molecule is inside a cell or not.
    #  3. Updates counter in cells array
    iter = 0
    @inbounds pX = a_particleX[ii + 1]
    @inbounds pY = a_particleY[ii + 1]
    map_base = ii * grid_size * grid_size
    while iter < nIterations
        # random displacements between -0.05 and 0.05 units in both X and Y directions
        @inbounds randnumX = a_randomX[iter * n_particles + ii + 1]
        @inbounds randnumY = a_randomY[iter * n_particles + ii + 1]

        # Transform the scaled random numbers into small displacements
        displacementX = randnumX / 1000.0f0 - 0.0495f0
        displacementY = randnumY / 1000.0f0 - 0.0495f0

        # Move particles using random displacements
        pX += displacementX
        pY += displacementY

        # Compute distances from particle position to grid point
        dX = pX - trunc(pX)
        dY = pY - trunc(pY)

        # Compute grid point indices
        iX = unsafe_trunc(Int32, floor(pX))
        iY = unsafe_trunc(Int32, floor(pY))

        # Check if particle is still in computation grid
        if pX < grid_size && pY < grid_size && pX >= 0 && pY >= 0
            # Check if particle is (or remained) inside cell.
            # Increment cell counter in map array if so
            if dX * dX + dY * dY <= radius * radius
                # The map array is organized as (particle, y, x)
                @inbounds a_map[map_base + iY * grid_size + iX + 1] += UInt64(1)
            end
        end
        iter += 1
    end
    @inbounds a_particleX[ii + 1] = pX
    @inbounds a_particleY[ii + 1] = pY
    return nothing
end

Simulation(i, args...) = simulate(i - 1, args...)

function motion_device(particleX, particleY, randomX, randomY, grid, grid_size, n_particles,
                       nIterations, radius, map, nRepeat)
    println(" Running on JACC (", JACC.backend, " backend)")
    println(" The number of iterations is ", nIterations)
    println(" The number of kernel execution is ", nRepeat)
    println(" The number of particles is ", n_particles)

    d_randomX = JACC.array(randomX)
    d_randomY = JACC.array(randomY)
    d_particleX = JACC.array(particleX)
    d_particleY = JACC.array(particleY)
    MAP_SIZE = n_particles * grid_size * grid_size
    d_map = JACC.array(map)

    args = (d_particleX, d_particleY, d_randomX, d_randomY, d_map, n_particles,
            Int32(nIterations), Int32(grid_size), radius)
    launch(sync) = JACC.parallel_for(range = n_particles, f = Simulation, args = args,
                                     threads = 256, shmem_size = 0, sync = sync)
    launch(true)  # JIT warm-up; the data is reset before every timed launch

    time_total = 0.0
    for _ in 1:nRepeat
        # reset the device data
        copyto!(d_particleX, particleX)
        copyto!(d_particleY, particleY)
        copyto!(d_map, map)
        time_total += elapsed_ns(() -> launch(false))
    end
    println()
    @printf("Average kernel execution time: %g (s)\n", (time_total * 1e-9) / nRepeat)

    copyto!(map, Array(d_map))

    # For every cell in the grid, add all the counters from different
    # particles (workers) which are stored in the 3rd dimension of the 'map' array
    for i in 0:(n_particles - 1), y in 0:(grid_size - 1), x in 0:(grid_size - 1)
        v = map[i * grid_size * grid_size + y * grid_size + x + 1]
        if v > 0
            grid[y + 1, x + 1] += v % Int32
        end
    end
end

function main(args)
    if length(args) != 2
        println(" Incorrect number of parameters ")
        print(" Usage: main.jl <Number of iterations within the kernel> ")
        print("<Kernel execution count>\n\n")
        exit(1)
    end
    nIterations = parse(Int32, args[1])
    nRepeat = parse(Int32, args[2])

    # Cell and Particle parameters
    grid_size = 21         # Size of square grid
    n_particles = 147456   # Number of particles
    radius = 0.5f0         # Cell radius = 0.5*(grid spacing)

    grid = zeros(Int32, grid_size, grid_size)
    randomX = Vector{Float32}(undef, n_particles * nIterations)
    randomY = Vector{Float32}(undef, n_particles * nIterations)
    # Initial position of particles in cell grid
    particleX = fill(10.0f0, n_particles)
    particleY = fill(10.0f0, n_particles)

    # 'map' array replicates grid to be used by each particle
    MAP_SIZE = n_particles * grid_size * grid_size
    map = zeros(UInt64, MAP_SIZE)
    map_ref = zeros(UInt64, MAP_SIZE)

    # Compute vectors of random values for X and Y directions
    g = CRand(17)
    scale = 100  # Scale of random numbers
    for i in 1:(n_particles * nIterations)
        randomX[i] = crand(g) % scale
        randomY[i] = crand(g) % scale
    end

    start = time_ns()
    motion_device(particleX, particleY, randomX, randomY, grid, grid_size,
                  n_particles, nIterations, radius, map, nRepeat)
    t = time_ns() - start
    println()
    @printf("Simulation time: %g (s) \n", t * 1e-9)

    # motion_host: the host positions are still the initial ones
    for ii in 0:(n_particles - 1)
        simulate(ii, particleX, particleY, randomX, randomY, map_ref, n_particles,
                 nIterations, Int32(grid_size), radius)
    end

    count = 0
    for i in 1:MAP_SIZE
        if map[i] != map_ref[i]
            count += 1
        end
    end
    println(count <= 2 ? "PASS" : "FAIL")
end

main(ARGS)
