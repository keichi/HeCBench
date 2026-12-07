# projectile: range, flight time and maximum height of N projectiles.
# Ported from projectile-omp. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const num_elements = 10000000
const kPIValue = 3.1415f0
const kGValue = 9.81f0

# Array-of-structs layout, as in the original Projectile class.
struct Projectile
    angle::Float32
    velocity::Float32
    range::Float32
    totalTime::Float32
    maxHeight::Float32
end
Projectile() = Projectile(0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)

# Shared by the device kernel and the CPU reference.
@inline function calculate_range(p::Projectile)
    proj_angle = p.angle
    proj_vel = p.velocity
    sin_value = sin(proj_angle * kPIValue / 180.0f0)
    cos_value = cos(proj_angle * kPIValue / 180.0f0)
    total_time = abs(2 * proj_vel * sin_value) / kGValue
    max_range = abs(proj_vel * total_time * cos_value)
    max_height = (proj_vel * proj_vel * sin_value * sin_value) / 2.0f0 * kGValue  # h = v^2 * sin^2theta/2g
    return Projectile(proj_angle, proj_vel, max_range, total_time, max_height)
end

@inline function calculate_range_kernel(i, obj, pObj)
    @inbounds pObj[i] = calculate_range(obj[i])
    return nothing
end

function differs(a::Projectile, b::Projectile)
    err_bound = 1.0f0
    return abs(a.angle - b.angle) > err_bound ||
           abs(a.velocity - b.velocity) > err_bound ||
           abs(a.range - b.range) > err_bound ||
           abs(a.totalTime - b.totalTime) > err_bound ||
           abs(a.maxHeight - b.maxHeight) > err_bound
end

show_projectile(p) = println("Angle: ", p.angle, " Velocity: ", p.velocity, " Range: ", p.range,
                             " Total time: ", p.totalTime, " Maximum Height: ", p.maxHeight, "\n")

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    g = CRand(2)
    input_vect = Vector{Projectile}(undef, num_elements)
    for i in 1:num_elements
        init_angle = Float32(crand(g) % 90 + 10)
        init_vel = Float32(crand(g) % 400 + 10)
        input_vect[i] = Projectile(init_angle, init_vel, 1.0f0, 1.0f0, 1.0f0)
    end

    d_in = JACC.array(input_vect)
    d_out = JACC.array(fill(Projectile(), num_elements))

    # JIT warm-up (the output is overwritten by every launch)
    JACC.parallel_for(range = num_elements, f = calculate_range_kernel, args = (d_in, d_out), shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = num_elements, f = calculate_range_kernel, args = (d_in, d_out), sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1e-9) / repeat)

    out_parallel = Array(d_out)
    out_scalar = Vector{Projectile}(undef, num_elements)
    Threads.@threads for i in 1:num_elements
        out_scalar[i] = calculate_range(input_vect[i])
    end

    ok = true
    for i in 1:num_elements
        if differs(out_parallel[i], out_scalar[i])
            ok = false
            show_projectile(out_parallel[i])
            show_projectile(out_scalar[i])
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
