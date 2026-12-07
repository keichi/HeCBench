# goulash: Hodgkin-Huxley style gate update (rational + polynomial evaluation per cell).
# Ported from goulash-omp. Usage: julia --project=../jacc-common main.jl <Iterations> <Kernel_GBs_used>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Mhu_l = 10
const Mhu_m = 5
const Mhu_a = (9.9632117206253790e-01, 4.0825738726469545e-02, 6.3401613233199589e-04, 4.4158436861700431e-06, 1.1622058324043520e-08,
               1.0000000000000000e+00, 4.0568375699663400e-02, 6.4216825832642788e-04, 4.2661664422410096e-06, 1.3559930396321903e-08,
               -1.3573468728873069e-11, -4.2594802366702580e-13, 7.6779952208246166e-15, 1.4260675804433780e-16, -2.6656212072499249e-18)
const Tau_m = 18
const Tau_a = (1.7765862602413648e+01 * 0.02, 5.0010202770602419e-02 * 0.02, -7.8002064070783474e-04 * 0.02, -6.9399661775931530e-05 * 0.02,
               1.6936588308244311e-06 * 0.02, 5.4629017090963798e-07 * 0.02, -1.3805420990037933e-08 * 0.02, -8.0678945216155694e-10 * 0.02,
               1.6209833004622630e-11 * 0.02, 6.5130101230170358e-13 * 0.02, -6.9931705949674988e-15 * 0.02, -3.1161210504114690e-16 * 0.02,
               5.0166191902609083e-19 * 0.02, 7.8608831661430381e-20 * 0.02, 4.3936315597226053e-22 * 0.02, -7.0535966258003289e-24 * 0.02,
               -9.0473475495087118e-26 * 0.02, -2.9878427692323621e-28 * 0.02)

# One cell; shared by the device kernel and the CPU reference (same loop order).
# `madd(x, s, a)` is one Horner step a + x * s: the kernel uses muladd (an FMA, as
# nvcc contracts it by default; plain a + x * s made the FP64-bound kernel 1.55x
# slower than CUDA), the reference the unfused C expression.
@inline function gate_point(m_gate, Vm, ii, madd)
    @inbounds x = Vm[ii]
    sum1 = 0.0
    for j in (Mhu_m - 1):-1:0
        sum1 = madd(x, sum1, Mhu_a[j + 1])
    end
    sum2 = 0.0
    k = Mhu_m + Mhu_l - 1
    for j in k:-1:Mhu_m
        sum2 = madd(x, sum2, Mhu_a[j + 1])
    end
    mhu = sum1 / sum2

    sum1 = 0.0
    for j in (Tau_m - 1):-1:0
        sum1 = madd(x, sum1, Tau_a[j + 1])
    end
    tauR = sum1
    @inbounds m_gate[ii] += (mhu - m_gate[ii]) * (1.0 - exp(-tauR))
    return nothing
end

@inline gate_kernel(i, m_gate, Vm) = gate_point(m_gate, Vm, i, muladd)
@inline c_madd(x, s, a) = a + x * s

function reference!(m_gate, nCells, Vm)
    Threads.@threads for ii in 1:nCells
        gate_point(m_gate, Vm, ii, c_madd)
    end
end

function main(args)
    if length(args) != 2
        @printf("Usage: main.jl <Iterations> <Kernel_GBs_used>\n\n")
        exit(1)
    end
    iterations = parse(Int, args[1])
    kernel_mem_used = parse(Float64, args[2])

    nCells = trunc(Int, (kernel_mem_used * 1024.0 * 1024.0 * 1024.0) / (sizeof(Float64) * 2))
    @printf("Number of cells: %ld\n", nCells)

    m_gate = zeros(Float64, nCells)
    m_gate_h = zeros(Float64, nCells)
    Vm = zeros(Float64, nCells)

    d_m_gate = JACC.array(m_gate)
    d_Vm = JACC.array(Vm)

    # Iteration 0 is the warm-up (and JIT); its result is the one verified, as in the original.
    JACC.parallel_for(range = nCells, f = gate_kernel, args = (d_m_gate, d_Vm), shmem_size = 0)
    copyto!(m_gate, Array(d_m_gate))
    t = elapsed_ns() do
        for _ in 1:iterations
            JACC.parallel_for(range = nCells, f = gate_kernel, args = (d_m_gate, d_Vm), sync = false, shmem_size = 0)
        end
    end
    @printf("total kernel time %lf(s) for %ld iterations\n", t * 1e-9, iterations - 1)

    reference!(m_gate_h, nCells, Vm)

    ok = true
    for ii in 1:nCells
        if abs(m_gate[ii] - m_gate_h[ii]) > 1e-6
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
