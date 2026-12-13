# wlcpow: bond forces of the WLC-POW model with viscous and random terms.
# Ported from wlcpow-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
#
# The CUDA kernel stages the per-type tables in shared memory as a cache; here
# they are read from global memory directly. The grid-stride loop is one work
# item per atom.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const F4 = NTuple{4,Float32}

@inline function minimum_image(dr::Float32, p::Float32)
    p_half = p * 0.5f0
    return dr + (dr > -p_half ? (dr < p_half ? 0.0f0 : -p) : p)
end

const TEA_K0 = 0xA341316C
const TEA_K1 = 0xC8013EA4
const TEA_K2 = 0xAD90777D
const TEA_K3 = 0x7E95761E
const TEA_DT = 0x9E3779B9

@inline function tea4(v0::UInt32, v1::UInt32)
    sum = UInt32(0)
    for _ in 1:4
        sum += TEA_DT
        v0 += ((v1 << 4) + TEA_K0) ⊻ (v1 + sum) ⊻ ((v1 >> 5) + TEA_K1)
        v1 += ((v0 << 4) + TEA_K2) ⊻ (v0 + sum) ⊻ ((v0 >> 5) + TEA_K3)
    end
    return v0, v1
end

@inline function gaussian_TEA_fast(pred::Bool, u::Int32, v::Int32)
    v0 = reinterpret(UInt32, pred ? u : v)
    v1 = reinterpret(UInt32, !pred ? u : v)
    v0, v1 = tea4(v0, v1)
    f = sinpi(Float32(reinterpret(Int32, v0)) * Float32(4.6566128730773925781e-10))
    r = Base.Math.sqrt_llvm(-2.0f0 * Float32(6.9314718055994528623e-1) *
                            log2(Float32(v1) * Float32(2.3283064365386962891e-10)))
    return max(-4.0f0, min(r * f, 4.0f0))
end

@inline function bond_kernel(i, force_x, force_y, force_z, coord_merged, veloc, nbond, bonds,
                             bond_r0, temp, r0, mu_targ, qp, gamc, gamt, sigc, sigt,
                             period::NTuple{3,Float32}, padding::Int32)
    @inbounds begin
        i0 = (i - 1) % Int32
        n = nbond[i0 + 1]
        coord1 = coord_merged[i0 + 1]
        veloc1 = veloc[i0 + 1]
        fxi = 0.0f0; fyi = 0.0f0; fzi = 0.0f0
        for p in Int32(0):n - Int32(1)
            jt = bonds[i0 + p * padding + 1]
            j = jt[1]
            type = jt[2] + Int32(1)
            coord2 = coord_merged[j + 1]
            delx = minimum_image(coord1[1] - coord2[1], period[1])
            dely = minimum_image(coord1[2] - coord2[2], period[2])
            delz = minimum_image(coord1[3] - coord2[3], period[3])
            veloc2 = veloc[j + 1]
            dvx = veloc1[1] - veloc2[1]
            dvy = veloc1[2] - veloc2[2]
            dvz = veloc1[3] - veloc2[3]

            l0 = Float32(bond_r0[i0 + p * padding + 1])
            ra = Base.Math.sqrt_llvm(delx * delx + dely * dely + delz * delz)
            lmax = l0 * r0[type]
            rr = 1.0f0 / r0[type]
            sr = (1.0f0 - rr) * (1.0f0 - rr)
            kph = l0^qp[type] * temp[type] * (0.25f0 / sr - 0.25f0 + rr)
            mu = 0.433f0 * (temp[type] * (-0.25f0 / sr + 0.25f0 +
                 0.5f0 * rr / (sr * (1.0f0 - rr))) / (lmax * rr) +
                 kph * (qp[type] + 1.0f0) / l0^(qp[type] + 1.0f0))
            lambda = mu / mu_targ[type]
            kph = kph / lambda
            rr = ra / lmax
            rlogarg = ra^(qp[type] + 1.0f0)
            vv = (delx * dvx + dely * dvy + delz * dvz) / ra

            if rr >= 0.99  # float vs double compare, as in C
                rr = 0.99f0
            end
            if rlogarg < 0.01
                rlogarg = 0.01f0
            end

            v1 = reinterpret(Int32, veloc1[4])
            v2 = reinterpret(Int32, veloc2[4])
            pr = v1 > v2
            w00 = gaussian_TEA_fast(pr, v1, v2)
            w01 = gaussian_TEA_fast(pr, v1, v2 + Int32(1))
            w02 = gaussian_TEA_fast(pr, v1, v2 + Int32(2))
            w10 = gaussian_TEA_fast(pr, v1 + Int32(1), v2)
            w11 = gaussian_TEA_fast(pr, v1 + Int32(1), v2 + Int32(1))
            w12 = gaussian_TEA_fast(pr, v1 + Int32(1), v2 + Int32(2))
            w20 = gaussian_TEA_fast(pr, v1 + Int32(2), v2)
            w21 = gaussian_TEA_fast(pr, v1 + Int32(2), v2 + Int32(1))
            w22 = gaussian_TEA_fast(pr, v1 + Int32(2), v2 + Int32(2))

            ww = (w00 + w11 + w22) / 3.0f0
            wx = (w00 - ww) * delx + 0.5f0 * (w01 + w10) * dely + 0.5f0 * (w02 + w20) * delz
            wy = 0.5f0 * (w10 + w01) * delx + (w11 - ww) * dely + 0.5f0 * (w12 + w21) * delz
            wz = 0.5f0 * (w20 + w02) * delx + 0.5f0 * (w21 + w12) * dely + (w22 - ww) * delz

            fforce = -temp[type] * (0.25f0 / (1.0f0 - rr) / (1.0f0 - rr) - 0.25f0 + rr) / lambda / ra +
                     kph / rlogarg + (sigc[type] * ww - gamc[type] * vv) / ra
            fxij = delx * fforce - gamt[type] * dvx + sigt[type] * wx / ra
            fyij = dely * fforce - gamt[type] * dvy + sigt[type] * wy / ra
            fzij = delz * fforce - gamt[type] * dvz + sigt[type] * wz / ra

            fxi += fxij
            fyi += fyij
            fzi += fzij
        end
        force_x[i0 + 1] += fxi
        force_y[i0 + 1] += fyi
        force_z[i0 + 1] += fzi
    end
    return nothing
end

# std::uniform_real_distribution<double> with std::mt19937 (two draws), as in lci-jacc
function uniform_double(g::MT19937, a::Float64, b::Float64)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return (b - a) * u + a
end

function main(args)
    if length(args) != 1
        @printf("Usage: ./%s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    period = (0.5f0, 0.5f0, 0.5f0)
    padding = Int32(1)
    n_type = 32
    n = 1000000

    coord_merged = Vector{F4}(undef, n + 1)
    veloc = Vector{F4}(undef, n + 1)
    nbond = Vector{Int32}(undef, n + 1)
    bonds = Vector{NTuple{2,Int32}}(undef, n + n + 1)
    bond_r0 = Vector{Float64}(undef, n + n + 1)
    bond_l0 = Vector{Float32}(undef, n + 1)
    temp = Vector{Float32}(undef, n + 1)
    mu_targ = Vector{Float32}(undef, n + 1)
    qp = Vector{Float32}(undef, n + 1)
    gamc = Vector{Float32}(undef, n + 1)
    gamt = Vector{Float32}(undef, n + 1)
    sigc = Vector{Float32}(undef, n + 1)
    sigt = Vector{Float32}(undef, n + 1)

    g = MT19937(19937)
    d32() = uniform_float(g, 0.1f0, 0.9f0)
    di() = Int32(uniform_int(g, 0, n_type))
    for i in 0:(n + n)
        bond_r0[i + 1] = uniform_double(g, 0.1, 0.9) + 0.001
        bonds[i + 1] = (Int32((i + 1) % (n + 1)), di())
    end
    for i in 1:(n + 1)
        nbond[i] = di()
        cx = d32(); cy = d32(); cz = d32()
        coord_merged[i] = (cx, cy, cz, 0.0f0)
        vx = d32(); vy = d32(); vz = d32()
        veloc[i] = (vx, vy, vz, sqrt(vx * vx + vy * vy + vz * vz))
        bond_l0[i] = d32()
        gamt[i] = d32()
        gamc[i] = Float32((di() % Int32(4)) + Int32(4)) * gamt[i]
        temp[i] = d32()
        mu_targ[i] = d32()
        qp[i] = d32()
        sigc[i] = Float32(sqrt(2.0 * temp[i] * (3.0 * gamc[i] - gamt[i])))
        sigt[i] = Float32(2.0 * sqrt(gamt[i] * temp[i]))  # sqrt(float) overload
    end

    zero64 = zeros(Float64, n + 1)
    d_force_x = JACC.array(zero64)
    d_force_y = JACC.array(zero64)
    d_force_z = JACC.array(zero64)
    d_coord = JACC.array(coord_merged)
    d_veloc = JACC.array(veloc)
    d_nbond = JACC.array(nbond)
    d_bonds = JACC.array(bonds)
    d_bond_r0 = JACC.array(bond_r0)
    # bond_l0 is uploaded and passed as the kernel's r0 table, as in the original
    d_temp, d_bond_l0, d_mu_targ, d_qp = JACC.array(temp), JACC.array(bond_l0), JACC.array(mu_targ), JACC.array(qp)
    d_gamc, d_gamt, d_sigc, d_sigt = JACC.array(gamc), JACC.array(gamt), JACC.array(sigc), JACC.array(sigt)

    kargs = (d_force_x, d_force_y, d_force_z, d_coord, d_veloc, d_nbond, d_bonds, d_bond_r0,
             d_temp, d_bond_l0, d_mu_targ, d_qp, d_gamc, d_gamt, d_sigc, d_sigt, period, padding)
    launch() = JACC.parallel_for(range = n, f = bond_kernel, args = kargs, threads = 128,
                                 sync = false, shmem_size = 0)

    launch()  # JIT warm-up; the outputs accumulate, so reset them afterwards
    JACC.synchronize()
    copyto!(d_force_x, zero64); copyto!(d_force_y, zero64); copyto!(d_force_z, zero64)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (us)\n", Float32(t * 1.0f-3) / repeat)

    force_x = Array(d_force_x)
    force_y = Array(d_force_y)
    force_z = Array(d_force_z)

    for i in 1:(n + 1)
        if isnan(force_x[i]) || isnan(force_y[i]) || isnan(force_z[i])
            @printf("There are NaN numbers at index %d\n", i - 1)
        end
    end
    sx = 0.0; sy = 0.0; sz = 0.0
    for i in 1:(n + 1)
        sx += force_x[i]; sy += force_y[i]; sz += force_z[i]
    end
    @printf("checksum: forceX=%lf forceY=%lf forceZ=%lf\n", sx / (n + 1), sy / (n + 1), sz / (n + 1))
end

main(ARGS)
