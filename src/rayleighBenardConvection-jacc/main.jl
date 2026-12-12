import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# cuBLAS calls map to generic Julia calls on JACC arrays:
#   Scopy -> copyto! (contiguous: memcpy; strided: broadcast), Saxpy -> axpy!,
#   Sscal -> rmul!, Sdot -> dot, Sgemm -> mul!, Isamax -> maximum(abs, .)
# Offsets are 0-based as in the original; `inc` is the element stride.

const M = 500
const RA = 100000000.0f0
const XF = 2
const STARTSTEP = 0
const N = 1000
const DX = 1.0f0 / (M - 1.0f0)
const DX2 = DX * DX
const OMEGACOEFF = -((DX * DX) * (DX * DX)) * RA
const PI = 3.1415926535897932384626433832795028841968
const DT_START = 0.000000000000005
const FRAMESIZE = DX2 / 4.0f0

@inline vw(a, off, n, inc) = view(a, off+1:inc:off+(n-1)*inc+1)

function scopy!(n, x, xo, incx, y, yo, incy)
    if incx == 1 && incy == 1
        copyto!(y, yo + 1, x, xo + 1, n)
    else
        copyto!(vw(y, yo, n, incy), vw(x, xo, n, incx))
    end
end
saxpy!(n, a, x, xo, incx, y, yo, incy) = axpy!(a, vw(x, xo, n, incx), vw(y, yo, n, incy))
sscal!(n, a, x, xo, incx) = rmul!(vw(x, xo, n, incx), a)
mat(a, r, c) = reshape(view(a, 1:r*c), r, c)

@inline function addc_kernel(i, A, off, c)
    @inbounds A[off+i] = A[off+i] + c
end
@inline function elemmult_kernel(i, A, B)
    @inbounds A[i] = A[i] * B[i]
end
subone!(A, off) = JACC.parallel_for(range = N, f = addc_kernel, args = (A, off, -1.0f0), sync = false, shmem_size = 0)
addone!(A, off) = JACC.parallel_for(range = N, f = addc_kernel, args = (A, off, 1.0f0), sync = false, shmem_size = 0)
elemmult!(A, B, n) = JACC.parallel_for(range = n, f = elemmult_kernel, args = (A, B), sync = false, shmem_size = 0)

function nusselt(T, nutop, ztop, zbot, nubot, trnu)
    scopy!(N, T, (M-5)*N, 1, nutop, 0, 1)
    scopy!(N, T, (M-4)*N, 1, nutop, N, 1)
    scopy!(N, T, (M-3)*N, 1, nutop, 2*N, 1)
    sscal!(N, 0.0f0, nutop, 3*N, 1)
    saxpy!(4*N, 1.0f0, ztop, 0, 1, nutop, 0, 1)
    for r in 0:3
        subone!(nutop, r*N)
    end
    sscal!(N, -(2.0f0/3.0f0), nutop, 0, 1)
    saxpy!(N, 3.0f0, nutop, N, 1, nutop, 0, 1)
    saxpy!(N, -6.0f0, nutop, 2*N, 1, nutop, 0, 1)
    saxpy!(N, 11.0f0/3.0f0, nutop, 3*N, 1, nutop, 0, 1)
    sscal!(4*N, 1.0f0/(2.0f0*DX), nutop, 0, 1)
    elemmult!(nutop, trnu, N)
    sscal!(N, 0.0f0, nutop, N, 1)
    addone!(nutop, N)
    result = dot(vw(nutop, 0, N, 1), vw(nutop, N, N, 1))
    topsum = result / Float32(-XF)

    sscal!(N, 0.0f0, nubot, 0, 1)
    addone!(nubot, 0)
    scopy!(N, T, 0, 1, nubot, N, 1)
    scopy!(N, T, N, 1, nubot, 2*N, 1)
    scopy!(N, T, 2*N, 1, nubot, 3*N, 1)
    saxpy!(4*N, 1.0f0, zbot, 0, 1, nubot, 0, 1)
    for r in 0:3
        subone!(nubot, r*N)
    end
    sscal!(N, -(11.0f0/3.0f0), nubot, 0, 1)
    saxpy!(N, 6.0f0, nubot, N, 1, nubot, 0, 1)
    saxpy!(N, -3.0f0, nubot, 2*N, 1, nubot, 0, 1)
    saxpy!(N, 2.0f0/3.0f0, nubot, 3*N, 1, nubot, 0, 1)
    sscal!(4*N, 1.0f0/(2.0f0*DX), nubot, 0, 1)
    elemmult!(nubot, trnu, N)
    result = dot(vw(nubot, 0, N, 1), vw(nutop, N, N, 1))
    botsum = result / Float32(-XF)
    return topsum
end

function Dz!(f, is_it_psi, y)
    scopy!(N*(M-4), f, 2*N, 1, y, N, 1)
    alpha = -1.0f0
    alpha2 = 1.0f0/(2.0f0*DX)
    saxpy!(N*(M-4), alpha, f, 0, 1, y, N, 1)
    scopy!(N, f, N, 1, y, 0, 1)
    is_it_psi == 1 || subone!(y, 0)
    scopy!(N, f, (M-4)*N, 1, y, (M-3)*N, 1)
    sscal!(N, alpha, y, (M-3)*N, 1)
    sscal!(N*(M-2), alpha2, y, 0, 1)
end

function Dzz!(f, y)
    scopy!(N*(M-4), f, 0, 1, y, N, 1)
    alpha = -2.0f0
    alpha2 = 1.0f0
    alpha3 = 1.0f0/DX2
    saxpy!(N*(M-4), alpha, f, N, 1, y, N, 1)
    saxpy!(N*(M-4), alpha2, f, 2*N, 1, y, N, 1)
    scopy!(N, f, 0, 1, y, 0, 1)
    sscal!(N, alpha, y, 0, 1)
    saxpy!(N, alpha2, f, N, 1, y, 0, 1)
    addone!(y, 0)
    scopy!(N, f, (M-4)*N, 1, y, (M-3)*N, 1)
    saxpy!(N, alpha, f, (M-3)*N, 1, y, (M-3)*N, 1)
    sscal!((M-2)*N, alpha3, y, 0, 1)
end

function Dx!(f, is_it_psi, y)
    for i in 0:M-3
        scopy!(N-2, f, i*N + 2, 1, y, i*N + 1, 1)
    end
    for i in 0:M-3
        saxpy!(N-2, -1.0f0, f, i*N, 1, y, i*N + 1, 1)
    end
    if is_it_psi == 1
        a1, a2, a3 = 6.0f0, -3.0f0, 2.0f0/3.0f0
        scopy!(M-2, f, 1, N, y, 0, N)
        sscal!(M-2, a1, y, 0, N)
        saxpy!(M-2, a2, f, 2, N, y, 0, N)
        saxpy!(M-2, a3, f, 3, N, y, 0, N)
        a1, a2, a3 = -a1, -a2, -a3
        scopy!(M-2, f, N-2, N, y, N-1, N)
        sscal!(M-2, a1, y, N-1, N)
        saxpy!(M-2, a2, f, N-3, N, y, N-1, N)
        saxpy!(M-2, a3, f, N-4, N, y, N-1, N)
    else
        sscal!(M-2, 0.0f0, y, 0, N)
        sscal!(M-2, 0.0f0, y, N-1, N)
    end
    sscal!(N*(M-2), 1.0f0/(2.0f0*DX), y, 0, 1)
end

function Dxx!(f, y)
    alpha, alpha2, alpha3, alpha4 = -2.0f0, 2.0f0, 1.0f0, 1.0f0/DX2
    scopy!(N*(M-2), f, 0, 1, y, 0, 1)
    sscal!(N*(M-2), alpha, y, 0, 1)
    for i in 0:M-3
        saxpy!(N-2, alpha3, f, i*N, 1, y, i*N + 1, 1)
    end
    for i in 0:M-3
        saxpy!(N-2, alpha3, f, i*N + 2, 1, y, i*N + 1, 1)
    end
    scopy!(M-2, f, 0, N, y, 0, N)
    sscal!(M-2, alpha, y, 0, N)
    saxpy!(M-2, alpha2, f, 1, N, y, 0, N)
    scopy!(M-2, f, N-1, N, y, N-1, N)
    sscal!(M-2, alpha, y, N-1, N)
    saxpy!(M-2, alpha2, f, N-2, N, y, N-1, N)
    sscal!(N*(M-2), alpha4, y, 0, 1)
end

# Returns the new dt when compute_velocity == 1 (Isamax + Updatedt), else nothing.
function G(s, f, compute_velocity, output)
    (; Tbuff, DxT, y, u, v, psi, omega, dsc, dsr, ei) = s
    scopy!(N*(M-2), f, 0, 1, DxT, 0, 1)
    Dx!(f, 0, DxT)
    for i in 0:M-3
        scopy!(N-2, DxT, i*N + 1, 1, omega, i*(N-2), 1)
    end
    om = mat(omega, N-2, M-2)
    tb = mat(Tbuff, N-2, M-2)
    mdsc = mat(dsc, M-2, M-2)
    mdsr = mat(dsr, N-2, N-2)
    mul!(tb, om, mdsc)
    scopy!((N-2)*(M-2), Tbuff, 0, 1, omega, 0, 1)
    mul!(tb, mdsr, om)
    scopy!((N-2)*(M-2), Tbuff, 0, 1, omega, 0, 1)
    elemmult!(omega, ei, (M-2)*(N-2))
    mul!(tb, om, mdsc)
    scopy!((N-2)*(M-2), Tbuff, 0, 1, omega, 0, 1)
    mul!(tb, mdsr, om)
    scopy!((N-2)*(M-2), Tbuff, 0, 1, omega, 0, 1)
    sscal!((N-2)*(M-2), OMEGACOEFF, omega, 0, 1)
    for i in 0:M-3
        scopy!(N-2, omega, i*(N-2), 1, psi, i*N + 1, 1)
    end
    scopy!(N*(M-2), f, 0, 1, u, 0, 1)
    Dz!(psi, 1, u)
    scopy!(N*(M-2), f, 0, 1, v, 0, 1)
    Dx!(psi, 1, v)
    sscal!((M-2)*N, -1.0f0, v, 0, 1)
    newdt = nothing
    if compute_velocity == 1
        # Isamax only feeds |u[iu]|, |v[iv]| to Updatedt: the max |value| is the same.
        dtv = max(maximum(abs, u), maximum(abs, v))
        newdt = min(DX / dtv, DX2 / 4.0f0)
    end
    scopy!(N*(M-2), f, 0, 1, y, 0, 1)
    Dxx!(f, y)
    scopy!(N*(M-2), f, 0, 1, Tbuff, 0, 1)
    Dzz!(f, Tbuff)
    saxpy!(N*(M-2), 1.0f0, Tbuff, 0, 1, y, 0, 1)
    elemmult!(u, DxT, N*(M-2))
    saxpy!(N*(M-2), 1.0f0, u, 0, 1, y, 0, 1)
    scopy!(N*(M-2), f, 0, 1, u, 0, 1)
    Dz!(f, 0, u)
    elemmult!(u, v, N*(M-2))
    saxpy!(N*(M-2), 1.0f0, u, 0, 1, y, 0, 1)
    scopy!(N*(M-2), y, 0, 1, output, 0, 1)
    return newdt
end

function step!(s, T, temp, xrk3, yrk3, zrk3, dt::Float32)
    newdt = G(s, T, 1, xrk3)::Float32
    scopy!(N*(M-2), T, 0, 1, temp, 0, 1)
    saxpy!(N*(M-2), dt/3.0f0, xrk3, 0, 1, temp, 0, 1)
    G(s, temp, 0, yrk3)
    scopy!(N*(M-2), T, 0, 1, temp, 0, 1)
    saxpy!(N*(M-2), 2.0f0*(dt/3.0f0), yrk3, 0, 1, temp, 0, 1)
    G(s, temp, 0, zrk3)
    alpha = dt/4.0f0
    saxpy!(N*(M-2), alpha, xrk3, 0, 1, T, 0, 1)
    alpha = 3.0f0 * alpha
    saxpy!(N*(M-2), alpha, zrk3, 0, 1, T, 0, 1)
    JACC.synchronize()  # cublasGetVector of d_dt
    return newdt
end

function main(args)
    if length(args) != 1
        println("Usage: $(PROGRAM_FILE) <timesteps>")
        exit(1)
    end
    ENDSTEP = parse(Int, args[1])

    @printf("M = %d. ", M)
    @printf("N = %d. ", N)
    @printf("DX = %E. ", DX)
    @printf("Ra = %E.\n", RA)
    @printf("\nInitialization\n")
    @printf("Configuring host and device memory.\n")
    dt = Float32(DT_START)

    h_X = Float32[(i*XF + 0.0f0)/(N - 1.0f0) for i in 0:N-1]
    h_Z = Float32[(i + 0.0f0)/(M - 1.0f0) for i in 1:M-2]
    h_T = Vector{Float32}(undef, N*(M-2))
    for i in 0:M-3, j in 0:N-1
        h_T[i*N + j + 1] = 1 - h_Z[i+1] + 0.01*sin(PI*h_Z[i+1])*cos((PI/XF)*h_X[j+1])
    end
    h_ztop = zeros(Float32, 4*N)
    h_zbot = zeros(Float32, 4*N)
    for i in 1:N
        h_ztop[i] = 1 - 3*DX
        h_ztop[i + N] = 1 - 2*DX
        h_ztop[i + 2*N] = 1 - DX
        h_zbot[i + N] = h_Z[1]
        h_zbot[i + 2*N] = h_Z[2]
        h_zbot[i + 3*N] = h_Z[3]
    end
    h_ztop[3*N+1:4*N] .= 1.0f0

    h_dsc = Vector{Float32}(undef, (M-2)*(M-2))
    for i in 0:M-3, j in 0:M-3
        h_dsc[(M-2)*i + j + 1] = sqrt(2.0f0/(M-1.0f0)) * sin((i+1.0f0)*(j+1.0f0)*PI/(M-1.0f0))
    end
    h_dsr = Vector{Float32}(undef, (N-2)*(N-2))
    for i in 0:N-3, j in 0:N-3
        h_dsr[(N-2)*i + j + 1] = sqrt(2.0f0/(N-1.0f0)) * sin((i+1.0f0)*(j+1.0f0)*PI/(N-1.0f0))
    end
    h_lambda = Float32[2.0f0*cos((i + 1.0f0)*PI/(M - 1.0f0)) - 2.0f0 for i in 0:M-3]
    h_mu = Float32[2.0f0*cos((i + 1.0f0)*PI/(N - 1.0f0)) - 2.0f0 for i in 0:N-3]
    h_ei = Vector{Float32}(undef, (M-2)*(N-2))
    for i in 0:M-3, j in 0:N-3
        e = h_lambda[i+1] + h_mu[j+1]
        e = e * e
        h_ei[(N-2)*i + j + 1] = 1.0f0 / e
    end
    # h_tr/d_tr are built but never used by the original: skipped.
    h_trnu = fill(DX, N)
    h_trnu[1] = DX/2.0f0
    h_trnu[N] = DX/2.0f0

    T = JACC.array(h_T)
    nM = N*(M-2)
    s = (Tbuff = JACC.array(Float32, nM), DxT = JACC.array(Float32, nM), y = JACC.array(Float32, nM),
         u = JACC.array(Float32, nM), v = JACC.array(Float32, nM), psi = JACC.array(Float32, nM),
         omega = JACC.array(Float32, (M-2)*(N-2)), dsc = JACC.array(h_dsc), dsr = JACC.array(h_dsr),
         ei = JACC.array(h_ei))
    trnu = JACC.array(h_trnu)
    ztop = JACC.array(h_ztop); nutop = JACC.array(h_ztop)
    zbot = JACC.array(h_zbot); nubot = JACC.array(h_zbot)
    xrk3 = JACC.array(Float32, nM); yrk3 = JACC.array(Float32, nM); zrk3 = JACC.array(Float32, nM)
    temp = JACC.array(Float32, nM)

    scopy!(nM, T, 0, 1, s.psi, 0, 1)
    saxpy!(nM, -1.0f0, s.psi, 0, 1, s.psi, 0, 1)
    for a in (s.u, s.v, s.y)
        scopy!(nM, s.psi, 0, 1, a, 0, 1)
    end
    for a in (xrk3, yrk3, zrk3, s.Tbuff, s.DxT, temp)
        scopy!(nM, T, 0, 1, a, 0, 1)
    end

    # JIT warm-up on a scratch copy of T (every work buffer is rewritten before use).
    Tw = copy(T)
    step!(s, Tw, temp, xrk3, yrk3, zrk3, dt)
    nusselt(Tw, nutop, ztop, zbot, nubot, trnu)
    @sprintf("Nusselt number: %.1f\n", 0.0f0)
    finalize(Tw)

    @printf("Begin computation: \n")
    frames = 0.0f0
    tstep = 0
    JACC.synchronize()
    start = time_ns()
    for c in STARTSTEP:ENDSTEP-1
        newdt = step!(s, T, temp, xrk3, yrk3, zrk3, dt)
        dt = newdt
        frames += dt
        if frames > FRAMESIZE
            tstep += 1
            nunum = nusselt(T, nutop, ztop, zbot, nubot, trnu)
            @printf("Nusselt number: %.1f\n", nunum)
            frames = 0.0f0
        end
    end
    JACC.synchronize()
    time_sec = (time_ns() - start) * 1.0f-9
    @printf("Total compute time: %f (s)\n", time_sec)
    @printf("Average compute time per step: %f (s)\n", time_sec / ENDSTEP)
    @printf("Done.\n")
end

main(ARGS)
