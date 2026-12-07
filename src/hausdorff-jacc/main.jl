# hausdorff: Hausdorff distance (squared) between two 2D point sets.
# Ported from hausdorff-cuda. Usage: julia --project=../jacc-common main.jl <number of points in space A> <number of points in space B> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Float2 = NTuple{2, Float32}

@inline hd(ap::Float2, bp::Float2) = (ap[1] - bp[1]) * (ap[1] - bp[1]) + (ap[2] - bp[2]) * (ap[2] - bp[2])
# nvcc contracts the sum above into an FMA
@inline hd_fma(ap::Float2, bp::Float2) = muladd(ap[1] - bp[1], ap[1] - bp[1], (ap[2] - bp[2]) * (ap[2] - bp[2]))

# The CUDA atomic_max is an atomicCAS loop on the float's bits that only
# tries a CAS while `val` is larger than the stored value. `JACC.@atomic
# a[i] max v` on Float32 compiles to a CAS loop too (no native float max),
# but always performs at least one CAS; reading the value first keeps the
# uncontended early exit of the original.
@inline function atomic_max!(a, val::Float32)
    if val > JACC.@atomic :monotonic a[1]
        JACC.@atomic :monotonic a[1] max val
    end
    return nothing
end

@inline function compute_distance(i, Apoints, Bpoints, distance, numB::Int32)
    d = floatmax(Float32)
    @inbounds p = Apoints[i]
    for j in Int32(1):numB
        @inbounds t = hd_fma(p, Bpoints[j])
        d = min(t, d)
    end
    atomic_max!(distance, d)
    return nothing
end

function compute_dir_distance(Apoints, Bpoints)
    disA = Vector{Float32}(undef, length(Apoints))
    Threads.@threads for i in eachindex(Apoints)
        d = floatmax(Float32)
        for j in eachindex(Bpoints)
            t = hd(Apoints[i], Bpoints[j])
            d = min(t, d)
        end
        disA[i] = d
    end
    # The original sorts with qsort and an inconsistent comparator (never
    # returns -1) and takes the last element; the intent is the maximum.
    return maximum(disA)
end

hausdorff_distance(A, B) = max(compute_dir_distance(A, B), compute_dir_distance(B, A))

function main(args)
    if length(args) != 3
        @printf("Usage: %s <number of points in space A>", PROGRAM_FILE)
        @printf(" <number of points in space B> <repeat>\n")
        exit(1)
    end
    num_Apoints, num_Bpoints, repeat = parse.(Int, args)
    if repeat < 2
        @printf("repeat must be at least 2\n")
        exit(1)
    end

    g = CRand(123)
    rnd() = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    h_A = [Vector{Float2}(undef, num_Apoints) for _ in 1:2]
    h_B = [Vector{Float2}(undef, num_Bpoints) for _ in 1:2]
    for b in 1:2
        for i in 1:num_Apoints
            x = rnd()
            y = rnd()
            h_A[b][i] = (x, y)
        end
        for i in 1:num_Bpoints
            x = rnd()
            y = rnd()
            # Slot 0 is shifted so its distance stays above slot 1 for any point count.
            h_B[b][i] = b == 1 ? (x + 10.0f0, y + 10.0f0) : (x, y)
        end
    end

    d_A = [JACC.array(h_A[b]) for b in 1:2]
    d_B = [JACC.array(h_B[b]) for b in 1:2]
    d_distance = [JACC.zeros(Float32, 1) for _ in 1:2]
    nA, nB = Int32(num_Apoints), Int32(num_Bpoints)

    launch(slot) = begin
        JACC.parallel_for(range = num_Apoints, f = compute_distance,
                          args = (d_A[slot], d_B[slot], d_distance[1], nB),
                          sync = false, threads = 256, shmem_size = 0)
        JACC.parallel_for(range = num_Bpoints, f = compute_distance,
                          args = (d_B[slot], d_A[slot], d_distance[2], nA),
                          sync = false, threads = 256, shmem_size = 0)
    end

    launch(1)  # JIT warm-up (the distances are reset before every timed iteration)

    got = zeros(Float32, 2)
    time = 0.0
    for i in 0:(repeat - 1)
        slot = (i & 1) + 1
        fill!(d_distance[1], -1.0f0)
        fill!(d_distance[2], -1.0f0)
        time += elapsed_ns(() -> launch(slot))
        if i < 2
            got[i + 1] = max(Array(d_distance[1])[1], Array(d_distance[2])[1])
        end
    end
    @printf("Average execution time of kernels: %f (ms)\n", (time * 1.0f-6) / repeat)

    @printf("Verifying the result may take a while..\n")
    error = false
    for s in 1:2
        r_distance = hausdorff_distance(h_A[s], h_B[s])
        if abs(got[s] - r_distance) > 1.0f-3 * r_distance
            error = true
        end
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
