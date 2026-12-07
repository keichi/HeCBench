# ccsd-trpdrv: CCSD(T) triples energy kernel (NWChem ccsd_trpdrv/ccsd_tengy).
# Ported from ccsd-trpdrv-omp. Usage: julia --project=../jacc-common main.jl nocc nvir [maxiter] [nkpass]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_MEM = 4
const CB = 8  # c values summed per work item before its atomic adds
const NB = 64 # atomic bins per sum (less contention, shorter sequential chains)

# The four energy terms of element (b, c) (0-based); shared by the kernel and the reference.
@inline function tengy_terms(b, c, f, dintc1, dintx1, t1v1, dintc2, dintx2, t1v2, eorb, eaijk, ncor, nocc, nvir)
    f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t = f
    @inbounds begin
        denom = -1.0 / (eorb[ncor+nocc+b+1] + eorb[ncor+nocc+c+1] + eaijk)
        bc = b + c * nvir + 1
        cb = c + b * nvir + 1
        f1nbc = f1n[bc]; f1tbc = f1t[bc]; f1ncb = f1n[cb]; f1tcb = f1t[cb]
        f2nbc = f2n[bc]; f2tbc = f2t[bc]; f2ncb = f2n[cb]; f2tcb = f2t[cb]
        f3nbc = f3n[bc]; f3tbc = f3t[bc]; f3ncb = f3n[cb]; f3tcb = f3t[cb]
        f4nbc = f4n[bc]; f4tbc = f4t[bc]; f4ncb = f4n[cb]; f4tcb = f4t[cb]

        s1 = denom * (f1tbc+f1ncb+f2tcb+f3nbc+f4ncb) * (f1tbc-f2tbc*2-f3tbc*2+f4tbc) -
             denom * (f1nbc+f1tcb+f2ncb+f3ncb) * (f1tbc*2-f2tbc-f3tbc+f4tbc*2) +
             denom * 3 * (f1nbc*(f1nbc+f3ncb+f4tcb*2) + f2nbc*f2tcb + f3nbc*f4tbc)
        s2 = denom * (f1nbc+f1tcb+f2ncb+f3tbc+f4tcb) * (f1nbc-f2nbc*2-f3nbc*2+f4nbc) -
             denom * (f1tbc+f1ncb+f2tcb+f3tcb) * (f1nbc*2-f2nbc-f3nbc+f4nbc*2) +
             denom * 3 * (f1tbc*(f1tbc+f3tcb+f4ncb*2) + f2tbc*f2ncb + f3tbc*f4nbc)

        t1v1b = t1v1[b+1]; t1v2b = t1v2[b+1]
        dintx1c = dintx1[c+1]; dintx2c = dintx2[c+1]
        dintc1c = dintc1[c+1]; dintc2c = dintc2[c+1]

        s3 = denom * t1v1b * dintx1c * (f1tbc+f2nbc+f4ncb-(f3tbc+f4nbc+f2ncb+f1nbc+f2tbc+f3ncb)*2 +
                                        (f3nbc+f4tbc+f1ncb)*4) +
             denom * t1v1b * dintc1c * (f1nbc+f4nbc+f1tcb-(f2nbc+f3nbc+f2tcb)*2)
        s4 = denom * t1v2b * dintx2c * (f1nbc+f2tbc+f4tcb-(f3nbc+f4tbc+f2tcb+f1tbc+f2nbc+f3tcb)*2 +
                                        (f3tbc+f4nbc+f1tcb)*4) +
             denom * t1v2b * dintc2c * (f1tbc+f4tbc+f1ncb-(f2tbc+f3tbc+f2ncb)*2)
    end
    return s1, s2, s3, s4
end

# One work item per (b, chunk of CB c values); emp holds NB bins each of
# emp4i, emp4k, emp5i, emp5k, summed on the host. Replaces the CUDA kernel's
# cub::BlockReduce + one atomicAdd per block: a single atomic accumulator gave
# rounding differences close to the check's 1e-6 absolute tolerance.
@inline function ccsd_kernel(t, f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t,
                             dintc1, dintx1, t1v1, dintc2, dintx2, t1v2, eorb, eaijk, emp,
                             ncor::Int32, nocc::Int32, nvir::Int32)
    ch, b = divrem((t - 1) % Int32, nvir)
    c0 = ch * Int32(CB)
    c1 = min(c0 + Int32(CB), nvir)
    f = (f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t)
    s1 = s2 = s3 = s4 = 0.0
    for c in c0:c1-Int32(1)
        r1, r2, r3, r4 = tengy_terms(b, c, f, dintc1, dintx1, t1v1, dintc2, dintx2, t1v2, eorb, eaijk, ncor, nocc, nvir)
        s1 += r1; s2 += r2; s3 += r3; s4 += r4
    end
    bin = (t - 1) % Int32(NB) + Int32(1)
    JACC.@atomic :monotonic emp[bin] += s1
    JACC.@atomic :monotonic emp[bin+Int32(NB)] += s2
    JACC.@atomic :monotonic emp[bin+Int32(2 * NB)] += s3
    JACC.@atomic :monotonic emp[bin+Int32(3 * NB)] += s4
    return nothing
end

function ccsd_tengy_gpu(d, eaijk, ncor, nocc, nvir)
    fill!(d.emp, 0.0)
    nitems = nvir * cld(nvir, CB)
    args = (d.f1n, d.f1t, d.f2n, d.f2t, d.f3n, d.f3t, d.f4n, d.f4t,
            d.dintc1, d.dintx1, d.t1v1, d.dintc2, d.dintx2, d.t1v2, d.eorb, eaijk, d.emp,
            Int32(ncor), Int32(nocc), Int32(nvir))
    time = elapsed_ns(() -> JACC.parallel_for(range = nitems, f = ccsd_kernel, args = args,
                                              sync = false, threads = 256, shmem_size = 0))
    emp4i, emp4k, emp5i, emp5k = sum(reshape(Array(d.emp), NB, 4); dims = 1)
    return time, emp4i, emp5i, emp4k, emp5k
end

function ccsd_tengy_ref(h, eaijk, ncor, nocc, nvir)
    f = (h.f1n, h.f1t, h.f2n, h.f2t, h.f3n, h.f3t, h.f4n, h.f4t)
    emp4i = emp5i = emp4k = emp5k = 0.0
    for c in 0:nvir-1, b in 0:nvir-1
        r1, r2, r3, r4 = tengy_terms(b, c, f, h.dintc1, h.dintx1, h.t1v1, h.dintc2, h.dintx2, h.t1v2,
                                     h.eorb, eaijk, ncor, nocc, nvir)
        emp4i += r1; emp4k += r2; emp5i += r3; emp5k += r4
    end
    return emp4i, emp5i, emp4k, emp5k
end

# ccsd_trpdrv / ccsd_trpdrv_ref (1-based a, i, j, k as in the Fortran convention)
function trpdrv(tengy, data, eorb, ncor, nocc, nvir, emp4, emp5, a, i, j, k)
    eaijk = eorb[a] - (eorb[ncor+i] + eorb[ncor+j] + eorb[ncor+k])
    r = tengy(data, eaijk, ncor, nocc, nvir)
    emp4i, emp5i, emp4k, emp5k = r[end-3:end]
    emp4 += emp4i
    emp5 += emp5i
    if i != k
        emp4 += emp4k
        emp5 += emp5k
    end
    return (length(r) == 5 ? r[1] : 0), emp4, emp5
end

function main(args)
    maxiter = 100
    nkpass = 1
    if length(args) < 2
        @printf("Usage: ./%s nocc nvir [maxiter] [nkpass]\n", PROGRAM_FILE)
        exit(length(args) + 1)
    end
    ncor = 0
    nocc = parse(Int32, args[1])
    nvir = parse(Int32, args[2])
    if length(args) > 2
        maxiter = parse(Int32, args[3])
        maxiter < 0 && (maxiter = 1 << 30)
    end
    length(args) > 3 && (nkpass = parse(Int32, args[4]))
    if nocc < 1 || nvir < 1
        println("Arguments must be non-negative!")
        exit(1)
    end
    @printf("Test driver for cbody with nocc=%d, nvir=%d, maxiter=%d, nkpass=%d\n", nocc, nvir, maxiter, nkpass)

    nbf = ncor + nocc + nvir
    lnvv = nvir * nvir
    lnov = nocc * nvir
    kchunk = (nocc - 1) ÷ nkpass + 1

    memory = (nbf + 8.0 * lnvv +
              lnvv + kchunk * lnvv + lnov * nocc + kchunk * lnov + lnov * nocc + kchunk * lnov + lnvv +
              kchunk * lnvv + lnvv + kchunk * lnvv + lnov * nocc + kchunk * lnov + lnov * nocc +
              kchunk * lnov + lnov + nvir * kchunk + nvir * nocc +
              6.0 * lnvv) * 8
    @printf("This test requires %f GB of memory.\n", 1.0e-9 * memory)
    if 1.0e-9 * memory > MAX_MEM
        @printf("You need to increase MAX_MEM (%d)\n", MAX_MEM)
        @printf("or set nkpass (%d) to a larger number.\n", nkpass)
        exit(MAX_MEM)
    end

    # srand48/drand48 from libc, in the original's allocation order
    ccall(:srand48, Cvoid, (Clong,), 2)
    make_array(n) = [ccall(:drand48, Cdouble, ()) for _ in 1:n]
    eorb = make_array(nbf)
    f1n, f2n, f3n, f4n, f1t, f2t, f3t, f4t = (make_array(lnvv) for _ in 1:8)
    # Tij .. Djia: drawn for the same random sequence, unused by the kernel
    for n in (lnvv, kchunk*lnvv, lnov*nocc, kchunk*lnov, lnov*nocc, kchunk*lnov, lnvv, kchunk*lnvv,
              lnvv, kchunk*lnvv, lnov*nocc, kchunk*lnov, lnov*nocc, kchunk*lnov, lnov, nvir*kchunk, nvir*nocc)
        make_array(n)
    end
    dintc1, dintc2, dintx1, dintx2, t1v1, t1v2 = (make_array(lnvv) for _ in 1:6)

    h = (; f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t, dintc1, dintx1, t1v1, dintc2, dintx2, t1v2, eorb)
    # The original copies the (unchanging) inputs to the device in every call, untimed; once here.
    d = merge(map(JACC.array, h), (; emp = JACC.zeros(Float64, 4 * NB)))

    ntimers = min(maxiter, nocc^4)
    timers = zeros(Float64, ntimers)
    emp4 = emp5 = emp4_r = emp5_r = 0.0

    ccsd_tengy_gpu(d, 0.0, ncor, nocc, nvir)  # JIT warm-up (results discarded)

    iter = 0
    done = false
    klo = 1
    while klo <= nocc && !done
        khi = min(nocc, klo + kchunk - 1)
        a = 1
        for j in 1:nocc, i in 1:nocc, k in klo:min(khi, i)
            time, emp4, emp5 = trpdrv(ccsd_tengy_gpu, d, eorb, ncor, nocc, nvir, emp4, emp5, a, i, j, k)
            timers[iter+1] = Float32(time) * 1.0f-9
            _, emp4_r, emp5_r = trpdrv(ccsd_tengy_ref, h, eorb, ncor, nocc, nvir, emp4_r, emp5_r, a, i, j, k)
            iter += 1
            if iter == maxiter
                @printf("Stopping after %d iterations...\n", iter)
                done = true
                break
            end
            emp4 > 1000.0 && (emp4 -= 1000.0)
            emp4 < -1000.0 && (emp4 += 1000.0)
            emp5 > 1000.0 && (emp5 -= 1000.0)
            emp5 < -1000.0 && (emp5 += 1000.0)
            emp4_r > 1000.0 && (emp4_r -= 1000.0)
            emp4_r < -1000.0 && (emp4_r += 1000.0)
            emp5_r > 1000.0 && (emp5_r -= 1000.0)
            emp5_r < -1000.0 && (emp5_r += 1000.0)
        end
        klo += kchunk
    end

    tsum = 0.0
    tmax = -1.0e10
    tmin = 1.0e10
    for i in 1:iter
        tsum += timers[i]
        tmax = max(tmax, timers[i])
        tmin = min(tmin, timers[i])
    end
    tavg = tsum / iter
    @printf("Kernel timing: min=%f, max=%f, avg=%f\n", tmin, tmax, tavg)

    dgemm_flops = ((8.0 * nvir) * nvir) * (nvir + nocc)
    dgemm_mops = 8.0 * (4.0 * nvir * nvir + 2.0 * nvir * nocc)
    tengy_ops = ((1.0 * nvir) * nvir) * (86 + 8)
    @printf("OPS: dgemm_flops=%10.3e dgemm_mops=%10.3e tengy_ops=%10.3e\n", dgemm_flops, dgemm_mops, tengy_ops)
    @printf("PERF: GF/s=%10.3e GB/s=%10.3e\n",
            1.0e-9 * (dgemm_flops + tengy_ops) / tavg, 8.0e-9 * (dgemm_mops + tengy_ops) / tavg)
    println("These are meaningless but should not vary for a particular input:")
    @printf("emp4=%f emp5=%f\n", emp4, emp5)

    ok = abs(emp4_r - emp4) < 1e-6 && abs(emp5_r - emp5) < 1e-6
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
