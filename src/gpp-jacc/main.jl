# gpp: General Plasmon Pole self-energy kernel (BerkeleyGW mini-app).
# Ported from gpp-cuda. Usage: julia --project=../jacc-common main.jl [test | benchmark |
#   <number_bands> <number_valence_bands> <number_plane_waves> <nodes_per_mpi_group>]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const dataType = Float64
const nstart = 0
const nend = 3

# CustomComplex<double> has the layout of ComplexF64; its operators are
# written out on (re, im) pairs. nvcc contracts a * b - c * d into an FMA.
@inline cmul(a, b) = (muladd(a[1], b[1], -(a[2] * b[2])), muladd(a[1], b[2], a[2] * b[1]))
@inline cscale(a, b) = (a[1] * b, a[2] * b)
@inline conj2(a) = (a[1], -1 * a[2])
@inline c2(z::Complex) = (real(z), imag(z))

# One work item per CUDA thread of the (number_bands, ngpown) grid of 32-thread
# blocks; each adds its three partial sums with atomics, as the original.
@inline function solver(k, number_bands::Int32, ngpown::Int32, ncouls::Int32,
                        inv_igp_index, indinv, wx_array, wtilde_array, aqsmtemp,
                        aqsntemp, I_eps_array, vcoul, achtemp_re, achtemp_im)
    rest, tx = divrem((k - 1) % Int32, Int32(32))
    my_igp, n1 = divrem(rest, number_bands)
    Base.Cartesian.@nexprs 3 iw -> (re_iw = 0.0; im_iw = 0.0)
    @inbounds begin
        indigp = inv_igp_index[my_igp + Int32(1)]
        igp = indinv[indigp + Int32(1)]
        sch_store1 = cscale(cscale(cmul(conj2(c2(aqsmtemp[n1 * ncouls + igp + Int32(1)])),
                                        c2(aqsntemp[n1 * ncouls + igp + Int32(1)])), 0.5),
                            vcoul[igp + Int32(1)])
        ig = tx
        while ig < ncouls
            wt = c2(wtilde_array[my_igp * ncouls + ig + Int32(1)])
            eps = c2(I_eps_array[my_igp * ncouls + ig + Int32(1)])
            Base.Cartesian.@nexprs 3 iw -> begin
                wdiff = (wx_array[iw] - wt[1], 0 - wt[2])
                delw = cscale(cmul(wt, conj2(wdiff)), 1 / cmul(wdiff, conj2(wdiff))[1])
                sch_array = cmul(cmul(delw, eps), sch_store1)
                re_iw += sch_array[1]
                im_iw += sch_array[2]
            end
            ig += Int32(32)
        end
    end
    Base.Cartesian.@nexprs 3 iw -> begin
        JACC.@atomic :monotonic achtemp_re[iw] += re_iw
        JACC.@atomic :monotonic achtemp_im[iw] += im_iw
    end
    return nothing
end

function correctness(problem_size, result)
    if problem_size == 0
        re_diff = real(result) - -24852.551547
        im_diff = imag(result) - 2957453.638101
        if re_diff < 0.00001 && im_diff < 0.00001
            println("\nBenchmark result: SUCCESS")
        else
            println("\nBenchmark result: FAILURE")
        end
    else
        re_diff = real(result) - -0.096066
        im_diff = imag(result) - 11.431852
        if re_diff < 0.00001 && im_diff < 0.00001
            println("\nTest result: SUCCESS")
        else
            println("\nTest result: FAILURE")
        end
    end
end

function main(args)
    if length(args) == 0
        number_bands, nvband, ncouls, nodes_per_group = 512, 2, 512, 20
    elseif length(args) == 1
        if args[1] == "benchmark"
            number_bands, nvband, ncouls, nodes_per_group = 512, 2, 32768, 20
        elseif args[1] == "test"
            number_bands, nvband, ncouls, nodes_per_group = 512, 2, 512, 20
        else
            println("Usage: ./main <test or benchmark>\nProblem unrecognized, use 'test' or 'benchmark'")
            exit(0)
        end
    elseif length(args) == 4
        number_bands, nvband, ncouls, nodes_per_group = parse.(Int, args)
    else
        println("The correct form of input is : ")
        println(" ./main <number_bands> <number_valence_bands> <number_plane_waves> <nodes_per_mpi_group> ")
        exit(0)
    end
    ngpown = ncouls ÷ nodes_per_group

    # Constants that will be used later
    e_lk = 10.0
    dw = 1.0
    to1 = 1e-6
    e_n1kq = 6.0

    println("Sizeof(CustomComplex<dataType> = ", sizeof(ComplexF64), " bytes")
    println("number_bands = ", number_bands, "\t nvband = ", nvband, "\t ncouls = ", ncouls,
            "\t nodes_per_group  = ", nodes_per_group, "\t ngpown = ", ngpown,
            "\t nend = ", nend, "\t nstart = ", nstart)

    expr = ComplexF64(0.025, 0.025)
    start = time_ns()

    memFootPrint = (nend - nstart) * 16
    memFootPrint += 2 * number_bands * ncouls * 16
    memFootPrint += 2 * ngpown * ncouls * 16
    memFootPrint += ncouls * 8
    memFootPrint += 3 * (nend - nstart) * 8
    @printf("Memory Foot Print = %g GBs\n", memFootPrint / 1024.0^3)

    aqsmtemp = fill(expr, number_bands * ncouls)
    aqsntemp = fill(expr, number_bands * ncouls)
    I_eps_array = fill(expr, ngpown * ncouls)
    wtilde_array = fill(expr, ngpown * ncouls)
    vcoul = [i * 0.025 for i in 0:(ncouls - 1)]
    inv_igp_index = Int32[(ig + 1) * ncouls ÷ ngpown for ig in 0:(ngpown - 1)]
    indinv = Int32[0:(ncouls - 1); ncouls - 1]
    achtemp_re = zeros(dataType, nend - nstart)
    achtemp_im = zeros(dataType, nend - nstart)
    wx_array = zeros(dataType, nend - nstart)
    for iw in nstart:(nend - 1)
        wx_array[iw + 1] = e_lk - e_n1kq + dw * ((iw + 1) - 2)
        wx_array[iw + 1] < to1 && (wx_array[iw + 1] = to1)
    end

    d_aqsmtemp = JACC.array(aqsmtemp)
    d_aqsntemp = JACC.array(aqsntemp)
    d_I_eps_array = JACC.array(I_eps_array)
    d_wtilde_array = JACC.array(wtilde_array)
    d_vcoul = JACC.array(vcoul)
    d_wx_array = JACC.array(wx_array)
    d_inv_igp_index = JACC.array(inv_igp_index)
    d_indinv = JACC.array(indinv)
    d_achtemp_re = JACC.zeros(dataType, nend - nstart)
    d_achtemp_im = JACC.zeros(dataType, nend - nstart)

    @printf("Launching a kernel with grid = (%d,%d,%d), and threads = (%d,%d,%d) \n",
            number_bands, ngpown, 1, 32, 1, 1)

    launch = (nb, ngp, ncl) -> JACC.parallel_for(
        range = nb * ngp * 32, f = solver,
        args = (Int32(nb), Int32(ngp), Int32(ncl), d_inv_igp_index, d_indinv, d_wx_array,
                d_wtilde_array, d_aqsmtemp, d_aqsntemp, d_I_eps_array, d_vcoul,
                d_achtemp_re, d_achtemp_im),
        sync = false, threads = 32, shmem_size = 0)
    launch(1, 1, 1)  # JIT warm-up on a tiny problem (the sums are reset below)

    total_ktime = 0
    for i in 1:10
        # Reset the atomic sums
        copyto!(d_achtemp_re, achtemp_re)
        copyto!(d_achtemp_im, achtemp_im)
        total_ktime += elapsed_ns(() -> launch(number_bands, ngpown, ncouls))
    end
    @printf("Average kernel execution time %f (s)\n", (total_ktime * 1e-9) / 10)

    achtemp_re = Array(d_achtemp_re)
    achtemp_im = Array(d_achtemp_im)
    achtemp = ComplexF64.(achtemp_re, achtemp_im)

    # Check for correctness
    if length(args) == 1
        correctness(args[1] == "benchmark" ? 0 : 1, achtemp[1])
    else
        correctness(1, achtemp[1])
    end

    print("\n Final achtemp\n")
    @printf("( %f, %f) \n", real(achtemp[1]), imag(achtemp[1]))

    t = time_ns() - start
    println("********** Total Time Taken **********= ", t * 1e-9, " secs")
end

main(ARGS)
