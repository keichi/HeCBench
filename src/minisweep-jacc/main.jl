# minisweep: KBA radiation transport sweep mini-app (Denovo Sn sweep).
# Ported from minisweep-cuda. Usage: julia --project=../jacc-common main.jl
#   [--ncell_x n] [--ncell_y n] [--ncell_z n] [--ne n] [--na n] [--niterations n]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const P = Float64
const NOCTANT = Int32(8)
const DIR_UP = Int32(1)
const DIR_DN = Int32(-1)
const NU = Int32(4)
const NM = Int32(4)
const NDIM = 3

@inline Dir_x(octant) = octant & Int32(1) != 0 ? DIR_DN : DIR_UP
@inline Dir_y(octant) = octant & Int32(2) != 0 ? DIR_DN : DIR_UP
@inline Dir_z(octant) = octant & Int32(4) != 0 ? DIR_DN : DIR_UP

# The intermediate hashes of the original are overwritten (dead code there too).
@inline Quantities_scalefactor_space(ix_g, iy_g, iz_g) =
    Int32(1) << ((ix_g + Int32(3) * iy_g + Int32(7) * iz_g + Int32(2)) & Int32(3))

@inline function Quantities_init_face(ia::Int32, ie::Int32, iu::Int32, scalefactor_space::Int32, octant::Int32)
    return P(Int32(1) + ia) *
           P(Int32(1) << (ia & Int32(7))) *
           P(scalefactor_space) *
           P(Int32(1) << (((ie * Int32(1366) + Int32(150889)) % Int32(714025)) & Int32(3))) *
           P(Int32(1) << (((iu * Int32(741) + Int32(60037)) % Int32(312500)) & Int32(3))) *
           (P(1) + octant)
end

# The init_face* kernels: one work item per element (the original loops
# over ie, iu, ia inside a thread per (x, y, octant)); the 1D index is the
# FACE*_ADDR address, decoded into its components.
@inline function decode_face(k, na::Int32, ne::Int32, n1::Int32, n2::Int32)
    r = (k - 1) % Int32
    r, ia = divrem(r, na)
    r, iu = divrem(r, NU)
    r, ie = divrem(r, ne)
    r, i1 = divrem(r, n1)
    octant, i2 = divrem(r, n2)
    return ia, iu, ie, i1, i2, octant
end

@inline function init_facexy(k, ix_base::Int32, iy_base::Int32, ne::Int32, na::Int32,
                             ncell_x::Int32, ncell_y::Int32, b_ncell_z::Int32, ncell_z::Int32, facexy)
    ia, iu, ie, ix, iy, octant = decode_face(k, na, ne, ncell_x, ncell_y)
    dir_z = Dir_z(octant)
    iz = dir_z == DIR_UP ? Int32(-1) : b_ncell_z
    ix_g = ix + ix_base
    iy_g = iy + iy_base
    iz_g = iz + (dir_z == DIR_UP ? Int32(0) : ncell_z - b_ncell_z)
    sf = Quantities_scalefactor_space(ix_g, iy_g, iz_g)
    @inbounds facexy[k] = Quantities_init_face(ia, ie, iu, sf, octant)
    return nothing
end

@inline function init_facexz(k, ix_base::Int32, iy_base::Int32, ne::Int32, na::Int32,
                             ncell_x::Int32, ncell_y::Int32, ncell_z::Int32,
                             proc_y_min::Int32, proc_y_max::Int32, block_z, facexz)
    ia, iu, ie, ix, iz, octant = decode_face(k, na, ne, ncell_x, ncell_z)
    dir_y = Dir_y(octant)
    iy = dir_y == DIR_UP ? Int32(-1) : ncell_y
    ix_g = ix + ix_base
    iy_g = iy + iy_base
    iz_g = iz + @inbounds(block_z[octant + Int32(1)]) * ncell_z
    if (dir_y == DIR_UP && proc_y_min != 0) || (dir_y == DIR_DN && proc_y_max != 0)
        sf = Quantities_scalefactor_space(ix_g, iy_g, iz_g)
        @inbounds facexz[k] = Quantities_init_face(ia, ie, iu, sf, octant)
    end
    return nothing
end

@inline function init_faceyz(k, ix_base::Int32, iy_base::Int32, ne::Int32, na::Int32,
                             ncell_x::Int32, ncell_y::Int32, ncell_z::Int32,
                             proc_x_min::Int32, proc_x_max::Int32, block_z, faceyz)
    ia, iu, ie, iy, iz, octant = decode_face(k, na, ne, ncell_y, ncell_z)
    dir_x = Dir_x(octant)
    ix = dir_x == DIR_UP ? Int32(-1) : ncell_x
    ix_g = ix + ix_base
    iy_g = iy + iy_base
    iz_g = iz + @inbounds(block_z[octant + Int32(1)]) * ncell_z
    if (dir_x == DIR_UP && proc_x_min != 0) || (dir_x == DIR_DN && proc_x_max != 0)
        sf = Quantities_scalefactor_space(ix_g, iy_g, iz_g)
        @inbounds faceyz[k] = Quantities_init_face(ia, ie, iu, sf, octant)
    end
    return nothing
end

@inline function Quantities_solve(vs_local, d, facexy, facexz, faceyz, ix, iy, iz,
                                  ix_g, iy_g, iz_g, ie, ia, octant)
    (; ncell_x, ncell_y, ncell_z, ne, na) = d
    dir_x = Dir_x(octant)
    dir_y = Dir_y(octant)
    dir_z = Dir_z(octant)
    scalefactor_octant = P(Int32(1) + octant)
    scalefactor_octant_r = P(1) / scalefactor_octant
    scalefactor_space = P(Quantities_scalefactor_space(ix_g, iy_g, iz_g))
    scalefactor_space_r = P(1) / scalefactor_space
    scalefactor_space_x_r = P(1) / Quantities_scalefactor_space(ix_g - dir_x, iy_g, iz_g)
    scalefactor_space_y_r = P(1) / Quantities_scalefactor_space(ix_g, iy_g - dir_y, iz_g)
    scalefactor_space_z_r = P(1) / Quantities_scalefactor_space(ix_g, iy_g, iz_g - dir_z)
    zw = P(1) / P(4) - P(1) / P(Int32(1) << (ia & Int32(7)))
    @inbounds for iu in Int32(0):(NU - Int32(1))
        vsi = ia + na * (iu + NU * (ie + ne * (ix + ncell_x * (iy + ncell_y * octant)))) + Int32(1)
        xyi = ia + na * (iu + NU * (ie + ne * (ix + ncell_x * (iy + ncell_y * octant)))) + Int32(1)
        xzi = ia + na * (iu + NU * (ie + ne * (ix + ncell_x * (iz + ncell_z * octant)))) + Int32(1)
        yzi = ia + na * (iu + NU * (ie + ne * (iy + ncell_y * (iz + ncell_z * octant)))) + Int32(1)
        result = (vs_local[vsi] * scalefactor_space_r +
                  (facexy[xyi] * P(1 / P(2)) * scalefactor_space_z_r +
                   facexz[xzi] * P(1 / P(4)) * scalefactor_space_y_r +
                   faceyz[yzi] * zw * scalefactor_space_x_r) *
                  scalefactor_octant_r) * scalefactor_space
        vs_local[vsi] = result
        result_scaled = result * scalefactor_octant
        facexy[xyi] = result_scaled
        facexz[xzi] = result_scaled
        faceyz[yzi] = result_scaled
    end
end

@inline function sweep_cell(d, wavefront, octant, ix, iy, ix_g, iy_g, iz_g, dir_z,
                            facexy, facexz, faceyz, a_from_m, m_from_a, vi, vo, vs_local, ie)
    (; ncell_x, ncell_y, ncell_z, ne, na, nm) = d
    dir_x = Dir_x(octant)
    dir_y = Dir_y(octant)
    ixwav = dir_x == DIR_UP ? ix : (ncell_x - Int32(1)) - ix
    iywav = dir_y == DIR_UP ? iy : (ncell_y - Int32(1)) - iy
    izwav = wavefront - ixwav - iywav
    iz = dir_z == DIR_UP ? izwav : (ncell_z - Int32(1)) - izwav
    (iz >= Int32(0) && iz < ncell_z) || return nothing
    # Transform state vector from moments to angles
    @inbounds for iu in Int32(0):(NU - Int32(1)), ia in Int32(0):(na - Int32(1))
        result = P(0)
        for im in Int32(0):(nm - Int32(1))
            result += a_from_m[ia + na * (im + NM * octant) + Int32(1)] *
                      vi[im + nm * (iu + NU * (ix + ncell_x * (iy + ncell_y * (ie + ne * iz)))) + Int32(1)]
        end
        vs_local[ia + na * (iu + NU * (ie + ne * (ix + ncell_x * (iy + ncell_y * octant)))) + Int32(1)] = result
    end
    # Perform solve
    for ia in Int32(0):(na - Int32(1))
        Quantities_solve(vs_local, d, facexy, facexz, faceyz, ix, iy, iz, ix_g, iy_g, iz_g, ie, ia, octant)
    end
    # Transform state vector from angles to moments
    @inbounds for iu in Int32(0):(NU - Int32(1)), im in Int32(0):(nm - Int32(1))
        result = P(0)
        for ia in Int32(0):(na - Int32(1))
            result += m_from_a[im + NM * (ia + na * octant) + Int32(1)] *
                      vs_local[ia + na * (iu + NU * (ie + ne * (ix + ncell_x * (iy + ncell_y * octant)))) + Int32(1)]
        end
        JACC.@atomic :monotonic vo[im + nm * (iu + NU * (ix + ncell_x * (iy + ncell_y * (ie + ne * iz)))) + Int32(1)] += result
    end
    return nothing
end

# wavefronts kernel: one work item per (octant, ie), as the original's
# threads; each sweeps all cells in wavefront order (no cooperation between
# threads; the octants meet only in the atomicAdd on vo).
@inline function wavefronts(k, num_wavefronts::Int32, ix_base::Int32, iy_base::Int32,
                            d, block_z, is_active, facexy, facexz, faceyz,
                            a_from_m, m_from_a, vi, vo, vs_local)
    ie, octant = divrem((k - 1) % Int32, NOCTANT)
    ie >= d.ne && return nothing
    (; ncell_x, ncell_y, ncell_z) = d
    @inbounds bz = block_z[octant + Int32(1)]
    @inbounds active = is_active[octant + Int32(1)] != Int32(0)
    for wavefront in Int32(0):(num_wavefronts - Int32(1))
        for iywav in Int32(0):(ncell_y - Int32(1)), ixwav in Int32(0):(ncell_x - Int32(1))
            if active
                dir_x = Dir_x(octant)
                dir_y = Dir_y(octant)
                dir_z = Dir_z(octant)
                ix = dir_x == DIR_UP ? ixwav : ncell_x - Int32(1) - ixwav
                iy = dir_y == DIR_UP ? iywav : ncell_y - Int32(1) - iywav
                izwav = wavefront - ixwav - iywav
                iz = dir_z == DIR_UP ? izwav : (ncell_z - Int32(1)) - izwav
                ix_g = ix + ix_base
                iy_g = iy + iy_base
                iz_g = iz + bz * ncell_z
                # v_offset = block_z * v_b_size, as a view-free offset
                sweep_cell(d, wavefront, octant, ix, iy, ix_g, iy_g, iz_g, dir_z,
                           facexy, facexz, faceyz, a_from_m, m_from_a, vi, vo, vs_local, ie)
            end
        end
    end
    return nothing
end

# Arguments_consume_int_or_default: the value after the (last) occurrence, atoi'ed
function consume_int(args, name, default)
    result = default
    i = 1
    while i <= length(args)
        if args[i] == name
            @assert i < length(args)
            m = match(r"^\s*[-+]?\d+", args[i + 1])
            result = m === nothing ? 0 : parse(Int, m.match)
            i += 1
        end
        i += 1
    end
    return result
end

scalefactor_space_host(ix, iy, iz) = 1 << ((ix + 3 * iy + 7 * iz + 2) & 3)
scalefactor_energy_host(ie) = 1 << (((ie * 1366 + 150889) % 714025) & 3)
scalefactor_unknown_host(iu) = 1 << (((iu * 741 + 66037) % 312500) & 3)

function main(args)
    ncell_x = consume_int(args, "--ncell_x", 5)
    ncell_y = consume_int(args, "--ncell_y", 5)
    ncell_z = consume_int(args, "--ncell_z", 5)
    ne = consume_int(args, "--ne", 30)
    na = consume_int(args, "--na", 33)
    niterations = consume_int(args, "--niterations", 1)
    nm = Int(NM)

    ncell_x <= 0 && (print("Invalid ncell_x supplied."); exit(255))
    ncell_y <= 0 && (print("Invalid ncell_y supplied."); exit(255))
    ncell_z <= 0 && (print("Invalid ncell_z supplied."); exit(255))
    ne <= 0 && (print("Invalid ne supplied."); exit(255))
    na <= 0 && (print("Invalid na supplied."); exit(255))
    niterations < 1 && (print("Invalid iteration count supplied."); exit(255))

    A_FROM_M(im, ia, octant) = ia + na * (im + nm * octant) + 1
    M_FROM_A(im, ia, octant) = im + nm * (ia + na * octant) + 1

    n = nm * na * NOCTANT
    a_from_m = zeros(P, n)
    for octant in 0:(NOCTANT - 1), i in 0:(na - 1)
        quot = (i + 1) ÷ nm
        rem = (i + 1) % nm
        a_from_m[A_FROM_M(nm - 1, i, octant)] += quot
        if rem != 0
            a_from_m[A_FROM_M(0, i, octant)] += P(-1)
            a_from_m[A_FROM_M(rem, i, octant)] += P(1)
        end
    end
    for octant in 0:(NOCTANT - 1), im in 0:(nm - 3), ia in 0:(na - 1)
        randvalue = 21 + (im + nm * ia) % 17
        a_from_m[A_FROM_M(im, ia, octant)] += -randvalue
        a_from_m[A_FROM_M(im + 1, ia, octant)] += 2 * randvalue
        a_from_m[A_FROM_M(im + 2, ia, octant)] += -randvalue
    end
    d_a_from_m = JACC.array(a_from_m)

    m_from_a = zeros(P, n)
    for octant in 0:(NOCTANT - 1), i in 0:(nm - 1)
        quot = (i + 1) ÷ na
        rem = (i + 1) % na
        m_from_a[M_FROM_A(i, na - 1, octant)] += quot
        if rem != 0
            m_from_a[M_FROM_A(i, 0, octant)] += P(-1)
            m_from_a[M_FROM_A(i, rem, octant)] += P(1)
        end
    end
    for octant in 0:(NOCTANT - 1), im in 0:(nm - 1), ia in 0:(na - 3)
        randvalue = 37 + (im + nm * ia) % 19
        m_from_a[M_FROM_A(im, ia, octant)] += -randvalue
        m_from_a[M_FROM_A(im, ia + 1, octant)] += 2 * randvalue
        m_from_a[M_FROM_A(im, ia + 2, octant)] += -randvalue
    end
    # Scale matrix to compensate for 8 octants and also angle scale factor
    for octant in 0:(NOCTANT - 1), im in 0:(nm - 1), ia in 0:(na - 1)
        m_from_a[M_FROM_A(im, ia, octant)] /= NOCTANT
        m_from_a[M_FROM_A(im, ia, octant)] /= 1 << (ia & 7)
    end
    d_m_from_a = JACC.array(m_from_a)

    size_state = ncell_x * ncell_y * ncell_z * ne * nm * NU
    vi = Vector{P}(undef, size_state)
    for iz in 0:(ncell_z - 1), iy in 0:(ncell_y - 1), ix in 0:(ncell_x - 1),
        ie in 0:(ne - 1), im in 0:(nm - 1), iu in 0:(NU - 1)
        vi[im + nm * (iu + NU * (ix + ncell_x * (iy + ncell_y * (ie + ne * iz)))) + 1] =
            P(1 + im) * P(scalefactor_space_host(ix, iy, iz)) *
            P(scalefactor_energy_host(ie)) * P(scalefactor_unknown_host(iu))
    end
    d_vi = JACC.array(vi)
    vo = zeros(P, size_state)
    d_vo = JACC.zeros(P, size_state)

    # The step scheduler is fixed in the original (nblock_z = 1, one octant
    # block, one process): one step, in which every octant is active with block_z = 0.
    block_z = JACC.array(zeros(Int32, NOCTANT))
    is_active = JACC.array(ones(Int32, NOCTANT))
    noctant_per_block = NOCTANT

    d_facexy = JACC.zeros(P, ncell_x * ncell_y * ne * na * NU * noctant_per_block)
    d_facexz = JACC.zeros(P, ncell_x * ncell_z * ne * na * NU * noctant_per_block)
    d_faceyz = JACC.zeros(P, ncell_y * ncell_z * ne * na * NU * noctant_per_block)
    d_vslocal = JACC.zeros(P, na * NU * ne * NOCTANT * ncell_x * ncell_y)

    d = (ncell_x = Int32(ncell_x), ncell_y = Int32(ncell_y), ncell_z = Int32(ncell_z),
         ne = Int32(ne), na = Int32(na), nm = Int32(nm))
    num_wavefronts = Int32(ncell_z + ncell_y + ncell_x - 2)
    I = (x...) -> Int32.(x)

    # one iteration (its single step): memset vo, the face inits, the sweep
    function iteration!()
        fill!(d_vo, P(0))  # must reset output for each iteration
        JACC.parallel_for(range = length(d_facexy), f = init_facexy,
                          args = (I(0, 0, ne, na, ncell_x, ncell_y, ncell_z, ncell_z)..., d_facexy),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = length(d_facexz), f = init_facexz,
                          args = (I(0, 0, ne, na, ncell_x, ncell_y, ncell_z, 1, 1)..., block_z, d_facexz),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = length(d_faceyz), f = init_faceyz,
                          args = (I(0, 0, ne, na, ncell_x, ncell_y, ncell_z, 1, 1)..., block_z, d_faceyz),
                          sync = false, shmem_size = 0)
        # few long-running items: small blocks spread them over the SMs
        JACC.parallel_for(range = Int(NOCTANT) * ne, f = wavefronts,
                          args = (num_wavefronts, Int32(0), Int32(0), d, block_z, is_active,
                                  d_facexy, d_facexz, d_faceyz, d_a_from_m, d_m_from_a,
                                  d_vi, d_vo, d_vslocal),
                          sync = false, threads = 32, shmem_size = 0)
    end
    iteration!()  # JIT warm-up (every iteration recomputes vo from vi)

    ktime = 0
    t1 = time_ns()
    for iteration in 1:niterations
        ktime += elapsed_ns(iteration!)
        copyto!(vo, d_vo)
        vo, vi = vi, vo  # the original swaps only the host buffers
    end
    time = time_ns() - t1

    # Verification (input and output vectors are equal)
    normsq = P(0)
    normsqdiff = P(0)
    for i in 1:size_state
        normsq += vo[i] * vo[i]
        normsqdiff += (vi[i] - vo[i]) * (vi[i] - vo[i])
    end
    size_state_angles = ncell_x * ncell_y * ncell_z * ne * na * NU * NOCTANT
    flops = niterations * (size_state * NOCTANT * 2.0 * na +
                           size_state_angles * (3.0 + 3.0 * NDIM) +
                           size_state * NOCTANT * 2.0 * na)
    floprate_h = time <= 0 ? 0.0 : flops / time
    floprate_d = ktime <= 0 ? 0.0 : flops / ktime
    @printf("Normsq result: %.8e  diff: %.3e  verify: %s  host time: %.3f (s) kernel time: %.3f (s)\n",
            normsq, normsqdiff, normsqdiff == P(0) ? "PASS" : "FAIL", time * 1e-9, ktime * 1e-9)
    @printf("GF/s (host): %.3f\nGF/s (device): %.3f\n", floprate_h, floprate_d)
end

main(ARGS)
