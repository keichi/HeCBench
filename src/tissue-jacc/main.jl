# tissue: accumulate contributions of tissue source strengths qt and previous
# solute levels ctprev to tissue solute levels ct (step work items per tissue point).
# Ported from tissue-cuda (tissue-omp uses a looser tolerance, 1e-1 instead of 1e-2).
# Usage: julia --project=../jacc-common main.jl <dimension of a 3D grid> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RAND_MAX = 2147483647

function reference(d_tisspoints, d_gtt, d_gbartt, d_ct, d_ctprev, d_qt,
                   nnt::Int32, nntDev::Int32, step::Int32, isp::Int32)
    for i in Int32(0):(step * nnt - Int32(1))
        nnt2 = Int32(2) * nnt
        p = 0.0f0
        itp = i ÷ step
        itp1 = i % step
        if itp < nnt
            ix = d_tisspoints[itp + 1]
            iy = d_tisspoints[itp + nnt + 1]
            iz = d_tisspoints[itp + nnt2 + 1]
            jtp = itp1
            while jtp < nnt
                jx = d_tisspoints[jtp + 1]
                jy = d_tisspoints[jtp + nnt + 1]
                jz = d_tisspoints[jtp + nnt2 + 1]
                ixyz = abs(jx - ix) + abs(jy - iy) + abs(jz - iz) + (isp - Int32(1)) * nntDev
                p += d_gtt[ixyz + 1] * d_ctprev[jtp + 1] + d_gbartt[ixyz + 1] * d_qt[jtp + 1]
                jtp += step
            end
            itp1 == 0 && (d_ct[itp + 1] = p)
        end
        for istep in Int32(1):(step - Int32(1))
            if itp1 == istep && itp < nnt
                d_ct[itp + 1] += p
            end
        end
    end
end

@inline function tissue(ii, d_tisspoints, d_gtt, d_gbartt, d_ct, d_ctprev, d_qt,
                        nnt::Int32, nntDev::Int32, step::Int32, isp::Int32)
    i = (ii - 1) % Int32
    nnt2 = Int32(2) * nnt
    p = 0.0f0
    itp = i ÷ step
    itp1 = i % step
    if itp < nnt
        @inbounds ix = d_tisspoints[itp + 1]
        @inbounds iy = d_tisspoints[itp + nnt + 1]
        @inbounds iz = d_tisspoints[itp + nnt2 + 1]
        jtp = itp1
        while jtp < nnt
            @inbounds jx = d_tisspoints[jtp + 1]
            @inbounds jy = d_tisspoints[jtp + nnt + 1]
            @inbounds jz = d_tisspoints[jtp + nnt2 + 1]
            ixyz = abs(jx - ix) + abs(jy - iy) + abs(jz - iz) + (isp - Int32(1)) * nntDev
            @inbounds p += muladd(d_gtt[ixyz + 1], d_ctprev[jtp + 1], d_gbartt[ixyz + 1] * d_qt[jtp + 1])
            jtp += step
        end
        itp1 == 0 && (@inbounds d_ct[itp + 1] = p)
    end
    # d_ct is incremented in sequence from the needed threads (relies on the
    # lockstep execution of the work items of one warp, as the original does)
    for istep in Int32(1):(step - Int32(1))
        if itp1 == istep && itp < nnt
            @inbounds d_ct[itp + 1] += p
        end
    end
    return nothing
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <dimension of a 3D grid> <repeat>")
        exit(1)
    end
    dim = parse(Int32, args[1])
    if dim > 32
        println("Maximum dimension is 32")
        exit(1)
    end
    repeat = parse(Int, args[2])

    nnt = dim * dim * dim
    nntDev = Int32(32 * 32 * 32)  # maximum number of tissue points
    nsp = 2

    h_tisspoints = Vector{Int32}(undef, 3 * nntDev)
    h_gtt = Vector{Float32}(undef, nsp * nntDev)
    h_gbartt = Vector{Float32}(undef, nsp * nntDev)
    h_ct = zeros(Float32, nntDev)
    h_ct_gold = zeros(Float32, nntDev)
    h_ctprev = Vector{Float32}(undef, nntDev)
    h_qt = Vector{Float32}(undef, nntDev)

    g = CRand(1)  # rand() without srand()
    # bound the distance between any two 3D points
    for i in 1:(3 * nntDev)
        h_tisspoints[i] = crand(g) % (nntDev ÷ Int32(3))
    end
    for i in 1:(nsp * nntDev)
        h_gtt[i] = crand(g) / Float32(RAND_MAX)
        h_gbartt[i] = crand(g) / Float32(RAND_MAX)
    end
    for i in 1:nntDev
        h_ctprev[i] = crand(g) / Float32(RAND_MAX)
        h_qt[i] = crand(g) / Float32(RAND_MAX)
    end

    d_tisspoints = JACC.array(h_tisspoints)
    d_gtt = JACC.array(h_gtt)
    d_gbartt = JACC.array(h_gbartt)
    d_ct = JACC.array(h_ct)
    d_ctprev = JACC.array(h_ctprev)
    d_qt = JACC.array(h_qt)

    step = Int32(4)  # a power of two
    launch() = JACC.parallel_for(range = Int(step * nnt), f = tissue,
        args = (d_tisspoints, d_gtt, d_gbartt, d_ct, d_ctprev, d_qt, nnt, nntDev, step, Int32(2)),
        threads = 256, shmem_size = 0, sync = false)

    # quick verification and warmup
    for _ in 1:2
        launch()
    end

    # may take long for a large grid on host
    for _ in 1:2
        reference(h_tisspoints, h_gtt, h_gbartt, h_ct_gold, h_ctprev, h_qt, nnt, nntDev, step, Int32(2))
    end

    ok = true
    h_ct = Array(d_ct)
    for i in 1:nntDev
        if abs(h_ct[i] - h_ct_gold[i]) > 1.0f-2
            @printf("@%d: %f %f\n", i - 1, h_ct[i], h_ct_gold[i])
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")

    # timing kernel execution
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)
end

main(ARGS)
