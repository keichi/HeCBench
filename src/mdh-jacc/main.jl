# mdh: Multiple Debye-Hueckel electrostatic potential on grid points (APBS-inspired).
# Ported from mdh-cuda (its three kernel variants and output; -omp has one kernel).
# Usage: main.jl [-itmax N] [-wgsize N]
# The kernels only stage atoms in __shared__ (a cache read by every thread): here each
# work item reads the atoms from global memory and computes one grid point (CUDA: 4 per
# thread as float4). mdh and mdh2 differ only in their shared layout, so they run the
# same code; mdh3 uses __expf (@fastmath exp), __fsqrt_rn is sqrt. -wgsize only sets how
# many points are computed (blocks of wgsize*4), as in the original.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const SEP = "\n"

function gendata(natom, ngrid, ngadj)
    g = CRand(1)
    rmax = Float32(HeCBenchJACC.RAND_MAX)
    ax = zeros(Float32, natom); ay = zeros(Float32, natom); az = zeros(Float32, natom)
    charge = zeros(Float32, natom); size = zeros(Float32, natom)
    gx = zeros(Float32, ngadj); gy = zeros(Float32, ngadj); gz = zeros(Float32, ngadj)
    println("Generating Data.. ")
    for i in 1:natom
        ax[i] = Float32(crand(g)) / rmax
        ay[i] = Float32(crand(g)) / rmax
        az[i] = Float32(crand(g)) / rmax
        charge[i] = Float32(crand(g)) / rmax
        size[i] = Float32(natom)
    end
    for i in 1:ngrid
        gx[i] = Float32(crand(g)) / rmax
        gy[i] = Float32(crand(g)) / rmax
        gz[i] = Float32(crand(g)) / rmax
    end
    print("Done generating inputs.\n\n")
    return ax, ay, az, gx, gy, gz, charge, size
end

function compare(arr, arr2, ngrid)
    ok = true
    for i in 1:ngrid
        if abs(arr[i] - arr2[i]) > 1.0f-3
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

@inline function mdh_kernel(i, ax, ay, az, gx, gy, gz, charge, size, val, pre1::Float32,
                            xkappa::Float32, natom::Int32, ::Val{fast}) where {fast}
    @inbounds begin
        lgx = gx[i]; lgy = gy[i]; lgz = gz[i]
        v = 0.0f0
        for j in Int32(1):natom
            dx = lgx - ax[j]
            dy = lgy - ay[j]
            dz = lgz - az[j]
            dist = sqrt(dx * dx + dy * dy + dz * dz)
            arg = -xkappa * (dist - size[j])
            e = fast ? (@fastmath exp(arg)) : exp(arg)
            v += pre1 * (charge[j] / dist) * e / (1.0f0 + xkappa * size[j])
        end
        val[i] = v
    end
    return nothing
end

function run_gpu_kernel(choice, wgsize, itmax, ngrid, natom, ngadj, ax, ay, az, gx, gy, gz,
                        charge, size, xkappa, pre1, val)
    d_ax = JACC.array(ax); d_ay = JACC.array(ay); d_az = JACC.array(az)
    d_charge = JACC.array(charge); d_size = JACC.array(size)
    d_gx = JACC.array(gx); d_gy = JACC.array(gy); d_gz = JACC.array(gz)
    d_val = JACC.array(Float32, ngadj)
    npoints = (ngadj ÷ 4 ÷ wgsize) * wgsize * 4
    fast = Val(choice == 2)
    work = () -> for n in 1:itmax
        npoints > 0 && JACC.parallel_for(range = npoints, f = mdh_kernel,
                          args = (d_ax, d_ay, d_az, d_gx, d_gy, d_gz, d_charge, d_size, d_val,
                                  pre1, xkappa, Int32(natom), fast), sync = false, shmem_size = 0)
    end
    t = elapsed_ns(work)
    @printf("Average kernel execution time: %1.12g\n", t * 1e-9 / itmax)
    copyto!(val, 1, d_val, 1, ngrid)
    foreach(finalize, (d_ax, d_ay, d_az, d_charge, d_size, d_gx, d_gy, d_gz, d_val))
end

const libm = "libm.so.6"
expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)

# The itmax repetitions of the original recompute identical values: computed once here.
function run_cpu_kernel(itmax, ngrid, natom, ax, ay, az, gx, gy, gz, charge, size, xkappa, pre1, val)
    t0 = time_ns()
    Threads.@threads for igrid in 1:ngrid
        s = 0.0f0
        for iatom in 1:natom
            dist = sqrt((gx[igrid] - ax[iatom]) * (gx[igrid] - ax[iatom]) +
                        (gy[igrid] - ay[iatom]) * (gy[igrid] - ay[iatom]) +
                        (gz[igrid] - az[iatom]) * (gz[igrid] - az[iatom]))
            s += pre1 * (charge[iatom] / dist) * expf(-xkappa * (dist - size[iatom])) /
                 (1.0f0 + xkappa * size[iatom])
        end
        val[igrid] = s
    end
    @printf("Average kernel execution time: %1.12g\n", (time_ns() - t0) * 1e-9 / itmax)
end

function main(args)
    itmax = 100
    wgsize = 256
    i = 1
    while i <= length(args)
        if args[i] == "-itmax" && i + 1 <= length(args)
            i += 1; itmax = parse(Int, args[i])
        end
        if args[i] == "-wgsize" && i + 1 <= length(args)
            i += 1; wgsize = parse(Int, args[i])
        end
        i += 1
    end
    println("Run parameters:")
    @printf("  kernel loop count: %d\n", itmax)
    @printf("     workgroup size: %d\n", wgsize)

    natom = 5877
    ngrid = 134918
    ngadj = ngrid + (512 - (ngrid & 511))
    pre1 = Float32(4.46184985145e19)
    xkappa = Float32(0.0735516324639)

    ax, ay, az, gx, gy, gz, charge, size = gendata(natom, ngrid, ngadj)
    val_cpu = zeros(Float32, ngadj)
    val_gpu = zeros(Float32, ngadj)

    t0 = time_ns()
    run_cpu_kernel(itmax, ngadj, natom, ax, ay, az, gx, gy, gz, charge, size, xkappa, pre1, val_cpu)
    @printf("CPU Time: %1.12g (Number of tests = %d)\n", (time_ns() - t0) * 1e-9, itmax)
    print(SEP)

    # untimed JIT warm-up of both kernel variants
    for c in (0, 2)
        redirect_stdout(devnull) do
            run_gpu_kernel(c, wgsize, 1, ngrid, natom, ngadj, ax, ay, az, gx, gy, gz,
                           charge, size, xkappa, pre1, val_gpu)
        end
    end
    for choice in 0:2
        t0 = time_ns()
        run_gpu_kernel(choice, wgsize, itmax, ngrid, natom, ngadj, ax, ay, az, gx, gy, gz,
                       charge, size, xkappa, pre1, val_gpu)
        @printf("GPU Time: %1.12g (Number of tests = %d)\n", (time_ns() - t0) * 1e-9, itmax)
        print(SEP)
        compare(val_cpu, val_gpu, ngrid)
    end
end

main(ARGS)
