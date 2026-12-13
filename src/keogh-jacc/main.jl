# keogh: LB_Keogh lower bound of a query envelope against every subject window.
# Ported from keogh-cuda/keogh-omp. Usage: julia --project=../jacc-common main.jl M N REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel stages the block's subject window in shared memory; here each
# work item reads it from global memory (neighbouring work items share lines in L1).
# Float32(bool) keeps C's `x * (cond)` (Julia's `x * false` is a strong zero).
@inline function lb_keogh(i, subject, avgs, stds, lb, lower_bound, upper_bound, M::Int32)
    idx = (i - 1) % Int32
    residues = 0.0f0
    @inbounds avg = avgs[idx + 1]
    @inbounds rec_std = 1.0f0 / stds[idx + 1]
    for k in Int32(0):(M - Int32(1))
        @inbounds value = (subject[idx + k + 1] - avg) * rec_std
        @inbounds lower = value - lower_bound[k + 1]
        @inbounds upper = value - upper_bound[k + 1]
        residues += upper * upper * Float32(upper > 0) + lower * lower * Float32(lower < 0)
    end
    @inbounds lb[idx + 1] = residues
    return nothing
end

function reference!(lb, subject, avgs, stds, zlower, zupper, M, N)
    Threads.@threads for indx in 0:(N - M)
        residues = 0.0f0
        avg = avgs[indx + 1]
        std = stds[indx + 1]
        for i in 0:(M - 1)
            value = (subject[indx + i + 1] - avg) / std
            lower = value - zlower[i + 1]
            upper = value - zupper[i + 1]
            residues += upper * upper * Float32(upper > 0) + lower * lower * Float32(lower < 0)
        end
        lb[indx + 1] = residues
    end
end

function main(args)
    if length(args) != 3
        println("Usage: ./main <query length> <subject length> <repeat>")
        exit(1)
    end
    M, N, repeat = parse.(Int, args)
    @printf("Query length = %d\n", M)
    @printf("Subject length = %d\n", N)
    L = N - M + 1

    g = CRand(123)
    r() = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)
    subject = [r() for _ in 1:N]
    avgs = [r() for _ in 1:L]
    stds = [r() for _ in 1:L]
    upper = [r() for _ in 1:M]
    lower = [r() for _ in 1:M]

    d_subject, d_avgs, d_stds = JACC.array(subject), JACC.array(avgs), JACC.array(stds)
    d_lower, d_upper = JACC.array(lower), JACC.array(upper)
    d_lb = JACC.array(Float32, L)
    M32 = Int32(M)

    launch() = JACC.parallel_for(range = L, f = lb_keogh, sync = false, shmem_size = 0,
        args = (d_subject, d_avgs, d_stds, d_lb, d_lower, d_upper, M32))
    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

    lb = Array(d_lb)
    lb_h = zeros(Float32, L)
    reference!(lb_h, subject, avgs, stds, lower, upper, M, N)
    ok = true
    for i in 1:L
        err = abs(lb[i] - lb_h[i])
        if err > 1.0f-2 && err > 1.0f-4 * abs(lb_h[i])
            @printf("%d %f %f\n", i - 1, lb[i], lb_h[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
