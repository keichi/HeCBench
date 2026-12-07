# chi2: chi-square statistic per SNP (column) over case and control individuals (rows).
# Ported from chi2-omp. Usage: julia --project=../jacc-common main.jl <rows> <cols> <cases> <controls> <threads> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const C0 = UInt8('0')
const C1 = UInt8('1')
const C2 = UInt8('2')

@inline function chi_kernel(i, cols::Int64, ncases::Int32, ncontrols::Int32, snpdata, results)
    cases0 = cases1 = cases2 = Int32(1)
    controls0 = controls1 = controls2 = Int32(1)

    # read cases: each work item reads a column of the snpdata matrix
    off = Int64(i)
    for m in Int32(1):ncases
        @inbounds y = snpdata[off]
        if y == C0
            cases0 += Int32(1)
        elseif y == C1
            cases1 += Int32(1)
        elseif y == C2
            cases2 += Int32(1)
        end
        off += cols
    end

    # read controls
    for n in Int32(1):ncontrols
        @inbounds y = snpdata[off]
        if y == C0
            controls0 += Int32(1)
        elseif y == C1
            controls1 += Int32(1)
        elseif y == C2
            controls2 += Int32(1)
        end
        off += cols
    end

    tot_cases = Int32(1) + cases0 + cases1 + cases2
    tot_controls = Int32(1) + controls0 + controls1 + controls2
    total = tot_cases + tot_controls

    chisquare = 0.0f0
    for (c, k) in ((cases0, controls0), (cases1, controls1), (cases2, controls2))
        e = Float32(c) + Float32(k)
        Cexpected = Float32(tot_cases) * e / Float32(total)
        Conexpected = Float32(tot_controls) * e / Float32(total)
        numerator1 = Float32(c) - Cexpected
        numerator2 = Float32(k) - Conexpected
        chisquare += numerator1 * numerator1 / Cexpected + numerator2 * numerator2 / Conexpected
    end
    @inbounds results[i] = chisquare
    return nothing
end

function cpu_kernel!(results, rows, cols, cRows, contRows, snpdata)
    # Columns are independent.
    Threads.@threads for tid in 1:cols
        cases = Int32[1, 1, 1]
        controls = Int32[1, 1, 1]
        for m in 0:(cRows - 1)
            y = snpdata[m * cols + tid]
            if y == C0; cases[1] += 1
            elseif y == C1; cases[2] += 1
            elseif y == C2; cases[3] += 1
            end
        end
        for n in cRows:(cRows + contRows - 1)
            y = snpdata[n * cols + tid]
            if y == C0; controls[1] += 1
            elseif y == C1; controls[2] += 1
            elseif y == C2; controls[3] += 1
            end
        end
        tot_cases = cases[1] + cases[2] + cases[3]
        tot_controls = controls[1] + controls[2] + controls[3]
        total = tot_cases + tot_controls
        chisquare = 0.0f0
        for p in 1:3
            e = Float32(cases[p]) + Float32(controls[p])
            Cexpected = Float32(tot_cases) * e / Float32(total)
            Conexpected = Float32(tot_controls) * e / Float32(total)
            numerator1 = Float32(cases[p]) - Cexpected
            numerator2 = Float32(controls[p]) - Conexpected
            chisquare += numerator1 * numerator1 / Cexpected + numerator2 * numerator2 / Conexpected
        end
        results[tid] = chisquare
    end
end

function main(args)
    if length(args) != 6
        println("Usage: main.jl <rows> <cols> <cases> <controls> <threads> <repeat>")
        exit(1)
    end
    rows, cols, ncases, ncontrols, nthreads, repeat = parse.(Int, args)

    @printf("Individuals=%d SNPs=%d cases=%d controls=%d nthreads=%d\n",
            rows, cols, ncases, ncontrols, nthreads)

    size = rows * cols
    @printf("Size of the data = %d\n", size)

    dataT = Vector{UInt8}(undef, size)
    cpu_results = Vector{Float32}(undef, cols)

    gen = MT19937(19937)
    for i in 1:size
        dataT[i] = UInt8(uniform_int(gen, 0, 2)) + C0
    end

    d_data = JACC.array(dataT)
    d_results = JACC.zeros(Float32, cols)

    # The thread_limit argument sets the block size, as in the original.
    launch() = JACC.parallel_for(range = cols, f = chi_kernel,
        args = (Int64(cols), Int32(ncases), Int32(ncontrols), d_data, d_results),
        threads = nthreads, shmem_size = 0, sync = false)

    launch()  # JIT warm-up
    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average chi_kernel execution time = %f (s)\n", t * 1.0f-9 / repeat)

    h_results = Array(d_results)

    start = time_ns()
    cpu_kernel!(cpu_results, rows, cols, ncases, ncontrols, dataT)
    @printf("Host execution time = %f (s)\n", (time_ns() - start) * 1.0f-9)

    # verify
    error = 0
    for k in 1:cols
        if abs(Float64(cpu_results[k]) - Float64(h_results[k])) > 1e-4
            error += 1
        end
    end
    println(error != 0 ? "FAIL" : "PASS")
end

main(ARGS)
