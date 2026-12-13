# abacus: ABACUS real spherical harmonics (baseline and recurrence kernels)
# and uniform-grid neighbor counting (baseline, shared-memory tiled and
# streamed kernels). Ported from abacus-cuda (abacus-omp has no tiled kernel).
# Usage: julia --project=../jacc-common main.jl [iterations]
#        julia --project=../jacc-common main.jl <vectors> <lmax> <particles> <cutoff> <iterations>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const INT_MAX = Int64(typemax(Int32))

# ---------------------------------------------------------------- kernels.h

function ylm_launch_ok(count::Int64, lmax::Int64, iterations::Int64)
    (count <= 0 || lmax < 0 || lmax > 12 || iterations <= 0) && return false
    components = UInt64(lmax + 1) * UInt64(lmax + 1)
    per_vector = components > 3 ? components : UInt64(3)
    max_count = UInt64(INT_MAX) * 256 ÷ components
    max_bytes_count = typemax(UInt64) ÷ (per_vector * UInt64(8))
    max_bytes_count < max_count && (max_count = max_bytes_count)
    return UInt64(count) <= max_count
end

function neighbor_cells_per_axis(cutoff::Float64)
    inverse = 1.0 / cutoff
    cells = inverse >= Float64(INT_MAX) ? Int32(INT_MAX) : unsafe_trunc(Int32, inverse)
    cells < 1 && (cells = Int32(1))
    if cells < INT_MAX && Float64(cells + 1) * cutoff <= 1.0
        cells += Int32(1)
    end
    while cells > 1 && Float64(cells) * cutoff > 1.0
        cells -= Int32(1)
    end
    return cells
end

const kNeighborBlock = Int32(64)
const kNeighborSharedMin = Int32(16)

function neighborlist_launch_ok(particle_count::Int64, cutoff::Float64, iterations::Int64)
    (particle_count <= 0 || !(cutoff > 0.0) || cutoff > 1.0 || iterations <= 0) && return false
    cells = UInt64(neighbor_cells_per_axis(cutoff))
    return cells * cells * cells <= UInt64(INT_MAX)
end

# ------------------------------------------------------ spherical harmonics

const PI = 3.141592653589793238462643383279502884

@inline function factorial_d(n)
    result = 1.0
    for value in 2:n
        result *= value
    end
    return result
end

@inline function odd_double_factorial(n)
    result = 1.0
    value = n
    while value > 2
        result *= value
        value -= 2
    end
    return result
end

@inline function spherical_harmonics(i, vectors, legendre, harmonics, count::Int, lmax::Int32)
    index = i - 1
    offset = 3 * index
    @inbounds begin
        x = vectors[offset+1]
        y = vectors[offset+2]
        z = vectors[offset+3]
        magnitude = sqrt(x * x + y * y + z * z)
        cos_theta = magnitude < 1.0e-9 ? 0.0 : z / magnitude
        phi = x > 1.0e-9 ? atan(y / x) :
              x < -1.0e-9 ? atan(y / x) + PI :
              (y >= 0.0 ? PI / 2.0 : -PI / 2.0)
        p_dimension = Int(lmax) + 1
        stride = count
        output = 0
        for l in 0:Int(lmax)
            normalization = sqrt((2.0 * l + 1.0) / (4.0 * PI))
            if l == 0
                legendre[index+1] = 1.0
            elseif l == 1
                legendre[stride+index+1] = cos_theta
                sin_squared = max(0.0, 1.0 - cos_theta * cos_theta)
                legendre[(p_dimension + 1)*stride+index+1] = -sqrt(sin_squared)
            else
                for m in 0:l-2
                    legendre[(m*p_dimension+l)*stride+index+1] =
                        ((2 * l - 1) * cos_theta *
                         legendre[(m*p_dimension+l-1)*stride+index+1] -
                         (l - 1 + m) *
                         legendre[(m*p_dimension+l-2)*stride+index+1]) / (l - m)
                end
                legendre[((l-1)*p_dimension+l)*stride+index+1] =
                    (2 * l - 1) * cos_theta *
                    legendre[((l-1)*p_dimension+l-1)*stride+index+1]
                sin_squared = max(0.0, 1.0 - cos_theta * cos_theta)
                diagonal = odd_double_factorial(2 * l - 1) * sin_squared^(Float64(l) / 2.0)
                legendre[(l*p_dimension+l)*stride+index+1] = isodd(l) ? -diagonal : diagonal
            end

            harmonics[output*stride+index+1] = normalization * legendre[l*stride+index+1]
            output += 1
            for m in 1:l
                scale = normalization * sqrt(2.0) * sqrt(factorial_d(l - m) / factorial_d(l + m))
                p = legendre[(m*p_dimension+l)*stride+index+1]
                harmonics[output*stride+index+1] = scale * p * cos(m * phi)
                output += 1
                harmonics[output*stride+index+1] = scale * p * sin(m * phi)
                output += 1
            end
        end
    end
    return nothing
end

@inline function spherical_harmonics_optimized(i, vectors, harmonics, count::Int, lmax::Int32)
    inverse_sqrt_four_pi = 0.28209479177387814347
    sqrt_two = 1.41421356237309504880
    index = i - 1
    offset = 3 * index
    @inbounds begin
        x = vectors[offset+1]
        y = vectors[offset+2]
        z = vectors[offset+3]
        magnitude = sqrt(x * x + y * y + z * z)
        cos_theta = magnitude < 1.0e-9 ? 0.0 : z / magnitude
        sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        x_on_axis = abs(x) <= 1.0e-9
        xy_magnitude = sqrt(x * x + y * y)
        cos_phi = x_on_axis ? 0.0 : x / xy_magnitude
        sin_phi = x_on_axis ? (y >= 0.0 ? 1.0 : -1.0) : y / xy_magnitude
        stride = count

        p_mm = 1.0
        norm_mm = inverse_sqrt_four_pi
        cos_m_phi = 1.0
        sin_m_phi = 0.0
        L = Int(lmax)
        for m in 0:L
            if m > 0
                p_mm *= -(2 * m - 1) * sin_theta
                norm_mm *= sqrt(Float64(2 * m + 1) / (2.0 * m * (2 * m - 1) * (2 * m - 1)))
                next_cos = cos_m_phi * cos_phi - sin_m_phi * sin_phi
                sin_m_phi = sin_m_phi * cos_phi + cos_m_phi * sin_phi
                cos_m_phi = next_cos
            end
            p_lm_minus_two = 0.0
            p_lm_minus_one = 0.0
            norm_lm = norm_mm
            for l in m:L
                if l == m
                    p_lm = p_mm
                elseif l == m + 1
                    p_lm = (2 * m + 1) * cos_theta * p_mm
                else
                    p_lm = ((2 * l - 1) * cos_theta * p_lm_minus_one -
                            (l + m - 1) * p_lm_minus_two) / (l - m)
                end
                base = l * l
                if m == 0
                    harmonics[base*stride+index+1] = norm_lm * p_lm
                else
                    value = sqrt_two * norm_lm * p_lm
                    harmonics[(base+2*m-1)*stride+index+1] = value * cos_m_phi
                    harmonics[(base+2*m)*stride+index+1] = value * sin_m_phi
                end
                if l < L
                    norm_lm *= sqrt((Float64(2 * l + 3) / (2 * l + 1)) *
                                    (Float64(l + 1 - m) / (l + 1 + m)))
                end
                p_lm_minus_two = p_lm_minus_one
                p_lm_minus_one = p_lm
            end
        end
    end
    return nothing
end

@inline function compare_harmonics(i, reference, result, mismatches)
    @inbounds r = reference[i]
    @inbounds v = result[i]
    difference = abs(r - v)
    tolerance = 1.0e-11 + 1.0e-10 * abs(r)
    if !isfinite(r) || !isfinite(v) || difference > tolerance
        @inbounds JACC.@atomic :monotonic mismatches[1] += UInt32(1)
    end
    return nothing
end

# reference.cpp: explicit associated-Legendre polynomials, independent of
# both kernels' recurrences.
struct YlmReference
    lmax::Int
    order::Vector{Int}
    trig::Vector{Int}
    parity::Vector{Int}
    first::Vector{Int}
    terms::Vector{Int}
    coefficients::Vector{Float64}
end

function YlmReference(lmax::Int)
    order = Int[]; trig = Int[]; parity_v = Int[]; first_v = Int[]; terms_v = Int[]
    coefficients = Float64[]
    for l in 0:lmax
        normalization = sqrt((2.0 * l + 1.0) / (4.0 * PI))
        for m in 0:l
            scale = m == 0 ? normalization :
                normalization * sqrt(2.0) * sqrt(factorial_d(l - m) / factorial_d(l + m))
            phase = isodd(m) ? -1.0 : 1.0
            parity = (l - m) & 1
            terms = (l - m - parity) ÷ 2 + 1
            first = length(coefficients)
            resize!(coefficients, first + terms)
            k = 0
            while 2 * k <= l - m
                j = (l - m - 2 * k - parity) ÷ 2
                coefficients[first+j+1] =
                    phase * scale * (isodd(k) ? -1.0 : 1.0) * factorial_d(2 * l - 2 * k) /
                    (ldexp(1.0, l) * factorial_d(k) * factorial_d(l - k) * factorial_d(l - m - 2 * k))
                k += 1
            end
            for kind in 0:(m == 0 ? 0 : 1)
                push!(order, m)
                push!(trig, m == 0 ? 0 : kind + 1)
                push!(parity_v, parity)
                push!(first_v, first)
                push!(terms_v, terms)
            end
        end
    end
    return YlmReference(lmax, order, trig, parity_v, first_v, terms_v, coefficients)
end

azimuth(x, y) = abs(x) <= 1.0e-9 ? (y >= 0.0 ? PI / 2.0 : -PI / 2.0) : atan(y, x)

function evaluate(r::YlmReference, x, y, z, harmonics)
    magnitude = sqrt(x * x + y * y + z * z)
    cos_theta = magnitude < 1.0e-9 ? 0.0 : z / magnitude
    sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = azimuth(x, y)
    sin_power = zeros(r.lmax + 1); cos_m_phi = zeros(r.lmax + 1); sin_m_phi = zeros(r.lmax + 1)
    for m in 0:r.lmax
        sin_power[m+1] = m == 0 ? 1.0 : sin_power[m] * sin_theta
        cos_m_phi[m+1] = cos(m * phi)
        sin_m_phi[m+1] = sin(m * phi)
    end
    t = cos_theta * cos_theta
    resize!(harmonics, length(r.order))
    for c in eachindex(r.order)
        s = 0.0
        for j in r.terms[c]-1:-1:0
            s = s * t + r.coefficients[r.first[c]+j+1]
        end
        r.parity[c] != 0 && (s *= cos_theta)
        m = r.order[c]
        value = s * sin_power[m+1]
        r.trig[c] == 1 && (value *= cos_m_phi[m+1])
        r.trig[c] == 2 && (value *= sin_m_phi[m+1])
        harmonics[c] = value
    end
end

function positive_z_pole(r::YlmReference, column)
    component = 1
    for l in 0:r.lmax
        expected = sqrt((2.0 * l + 1.0) / (4.0 * PI))
        tolerance = 1.0e-11 + 1.0e-10 * expected
        (!isfinite(column[component]) || abs(column[component] - expected) > tolerance) && return false
        component += 1
        for m in 1:l
            if !isfinite(column[component]) || !isfinite(column[component+1]) ||
               abs(column[component]) > 1.0e-11 || abs(column[component+1]) > 1.0e-11
                return false
            end
            component += 2
        end
    end
    return true
end

function matches_vector(r::YlmReference, vector, x, y, z, baseline, optimized, reference)
    evaluate(r, x, y, z, reference)
    for c in eachindex(reference)
        tolerance = 1.0e-11 + 1.0e-10 * abs(reference[c])
        baseline_ok = isfinite(baseline[c]) && abs(baseline[c] - reference[c]) <= tolerance
        optimized_ok = isfinite(optimized[c]) && abs(optimized[c] - reference[c]) <= tolerance
        if !baseline_ok || !optimized_ok
            @printf(stderr, "reference mismatch vector=%d component=%d baseline=%.16g optimized=%.16g reference=%.16g\n",
                    vector, c - 1, baseline[c], optimized[c], reference[c])
            return false
        end
    end
    vector != 0 && return true
    if !positive_z_pole(r, baseline) || !positive_z_pole(r, optimized)
        println(stderr, "positive-z pole disagrees with the closed form")
        return false
    end
    y00 = 1.0 / sqrt(4.0 * PI)
    y10 = sqrt(3.0 / (4.0 * PI))
    within_analytic(value, expected) = isfinite(value) && abs(value - expected) < 1.0e-12
    if !within_analytic(baseline[1], y00) || !within_analytic(optimized[1], y00) ||
       (r.lmax > 0 && (!within_analytic(baseline[2], y10) || !within_analytic(optimized[2], y10)))
        println(stderr, "positive-z Y00/Y10 outside 1e-12 of the closed form")
        return false
    end
    return true
end

# The original copies 16384-vector chunks to the host; the whole result fits
# here, so both arrays are copied once and checked in the same vector order.
function matches_all(r::YlmReference, host_vectors, count, baseline, optimized)
    components = length(r.order)
    bcol = zeros(components); ocol = zeros(components); ref = Float64[]
    for v in 0:count-1
        for c in 1:components
            bcol[c] = baseline[(c-1)*count+v+1]
            ocol[c] = optimized[(c-1)*count+v+1]
        end
        matches_vector(r, v, host_vectors[3v+1], host_vectors[3v+2], host_vectors[3v+3],
                       bcol, ocol, ref) || return false
    end
    return true
end

function run_ylm(count::Int, lmax::Int, iterations::Int)
    if !ylm_launch_ok(Int64(count), Int64(lmax), Int64(iterations))
        println(stderr, "invalid spherical-harmonic size")
        return false
    end
    degree_terms = lmax + 1
    harmonic_count = degree_terms * degree_terms * count
    host_vectors = zeros(count * 3)
    for i in 0:count-1
        host_vectors[3i+1] = -0.75 + (i % 97) * 0.017
        host_vectors[3i+2] = -0.5 + (i % 71) * 0.017
        host_vectors[3i+3] = -0.6 + (i % 53) * 0.023
    end
    edge_vectors = ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, -0.5, 0.25), (0.0, 0.5, -0.25))
    for i in 0:min(4, count)-1, k in 0:2
        host_vectors[3i+k+1] = edge_vectors[i+1][k+1]
    end

    vectors = JACC.array(host_vectors)
    legendre = JACC.array(Float64, harmonic_count)
    harmonics = JACC.array(Float64, harmonic_count)
    optimized_harmonics = JACC.array(Float64, harmonic_count)
    L = Int32(lmax)
    baseline() = JACC.parallel_for(range = count, f = spherical_harmonics, threads = 256,
        args = (vectors, legendre, harmonics, count, L), sync = false, shmem_size = 0)
    optimized() = JACC.parallel_for(range = count, f = spherical_harmonics_optimized, threads = 256,
        args = (vectors, optimized_harmonics, count, L), sync = false, shmem_size = 0)

    # Untimed launches fill the buffers compared with the host reference.
    baseline()
    optimized()
    JACC.synchronize()

    reference = YlmReference(lmax)
    if !matches_all(reference, host_vectors, count, Array(harmonics), Array(optimized_harmonics))
        @printf("ABACUS YLM: FAIL  vectors=%d lmax=%d verification failed; timing skipped\n", count, lmax)
        return false
    end

    baseline_ns = elapsed_ns() do
        for _ in 1:iterations
            baseline()
        end
    end
    optimized_ns = elapsed_ns() do
        for _ in 1:iterations
            optimized()
        end
    end

    d_mismatches = JACC.zeros(UInt32, 1)
    JACC.parallel_for(range = harmonic_count, f = compare_harmonics,
        args = (harmonics, optimized_harmonics, d_mismatches), shmem_size = 0)
    mismatches = Array(d_mismatches)[1]

    valid = mismatches == 0
    baseline_time = Int(baseline_ns) * 1e-6 / iterations
    optimized_time = Int(optimized_ns) * 1e-6 / iterations
    @printf("ABACUS YLM: %s  vectors=%d lmax=%d baseline=%.4f ms optimized=%.4f ms speedup=%.2fx mismatches=%u\n",
            valid ? "PASS" : "FAIL", count, lmax, baseline_time, optimized_time,
            baseline_time / optimized_time, mismatches)
    return valid
end

# ------------------------------------------------------------ neighbor list

struct D3
    x::Float64
    y::Float64
    z::Float64
end

struct NeighborTask
    slot_begin::Int32
    slot_end::Int32
    cell::Int32
end

@inline axis_cell(c::Float64, cpa::Int32) = min(cpa - Int32(1), max(Int32(0), unsafe_trunc(Int32, c * cpa)))

@inline function cell_index(p::D3, cpa::Int32)
    x = axis_cell(p.x, cpa)
    y = axis_cell(p.y, cpa)
    z = axis_cell(p.z, cpa)
    return (x * cpa + y) * cpa + z
end

@inline function count_cells(i, positions, cpa::Int32, cell_counts)
    @inbounds c = cell_index(positions[i], cpa)
    @inbounds JACC.@atomic :monotonic cell_counts[c+1] += Int32(1)
    return nothing
end

@inline function fill_cells(i, positions, cpa::Int32, cell_cursor, cell_particles)
    @inbounds c = cell_index(positions[i], cpa)
    @inbounds slot = (JACC.@atomic :monotonic cell_cursor[c+1] += Int32(1)) - Int32(1)
    @inbounds cell_particles[slot+1] = (i - 1) % Int32
    return nothing
end

@inline function pack_cell_positions(i, positions, cell_particles, cell_positions)
    @inbounds cell_positions[i] = positions[cell_particles[i]+1]
    return nothing
end

# Walks the 27 neighbor cells of the particle's cell; `slot_pos` reads a
# neighbor's position by slot (gathered for the baseline, packed for the
# streamed kernel).
@inline function count_stencil(particle::Int32, center::D3, cpa::Int32, cutoff_squared::Float64,
                               offsets, cell_particles, pos, packed::Bool)
    x = axis_cell(center.x, cpa)
    y = axis_cell(center.y, cpa)
    z = axis_cell(center.z, cpa)
    count = Int32(0)
    for dx in Int32(-1):Int32(1), dy in Int32(-1):Int32(1), dz in Int32(-1):Int32(1)
        nx = x + dx; ny = y + dy; nz = z + dz
        if nx < 0 || nx >= cpa || ny < 0 || ny >= cpa || nz < 0 || nz >= cpa
            continue
        end
        cell = (nx * cpa + ny) * cpa + nz
        @inbounds for slot in offsets[cell+1]:offsets[cell+2]-Int32(1)
            other = cell_particles[slot+1]
            other == particle && continue
            point = packed ? pos[slot+1] : pos[other+1]
            rx = center.x - point.x
            ry = center.y - point.y
            rz = center.z - point.z
            count += rx * rx + ry * ry + rz * rz <= cutoff_squared
        end
    end
    return count
end

@inline function count_neighbors(i, positions, cpa::Int32, cutoff_squared::Float64,
                                 offsets, cell_particles, neighbor_counts)
    particle = (i - 1) % Int32
    @inbounds center = positions[i]
    @inbounds neighbor_counts[i] =
        count_stencil(particle, center, cpa, cutoff_squared, offsets, cell_particles, positions, false)
    return nothing
end

@inline function count_neighbors_streamed(i, home_slots, cell_positions, cpa::Int32,
                                          cutoff_squared::Float64, offsets, cell_particles,
                                          neighbor_counts)
    @inbounds home_slot = home_slots[i]
    @inbounds particle = cell_particles[home_slot+1]
    @inbounds center = cell_positions[home_slot+1]
    @inbounds neighbor_counts[particle+1] =
        count_stencil(particle, center, cpa, cutoff_squared, offsets, cell_particles, cell_positions, true)
    return nothing
end

# The shared tile: x, y, z and the particle id (exact as Float64) of
# kNeighborBlock staged neighbors, back to back in one array. Every entry is
# written before it is read, so the template is a constant zero.
struct ZeroTemplate <: AbstractVector{Float64} end
Base.size(::ZeroTemplate) = (4 * Int(kNeighborBlock),)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = 0.0
const TILE_BYTES = 4 * Int(kNeighborBlock) * sizeof(Float64)

# One work group of kNeighborBlock work items per task, as CUDA's blocks:
# the group stages each neighbor cell once and reuses it for its home particles.
@inline function count_neighbors_optimized(i, tasks, cell_positions, cpa::Int32,
                                           cutoff_squared::Float64, offsets, cell_particles,
                                           neighbor_counts, tmpl)
    B = kNeighborBlock
    tile = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    tid = i0 % B
    @inbounds task = tasks[i0÷B+1]
    plane = cpa * cpa
    x = task.cell ÷ plane
    remainder = task.cell - x * plane
    y = remainder ÷ cpa
    z = remainder - y * cpa
    home_slot = task.slot_begin + tid
    active = home_slot < task.slot_end
    particle = Int32(0)
    center = D3(0.0, 0.0, 0.0)
    count = Int32(0)
    if active
        @inbounds particle = cell_particles[home_slot+1]
        @inbounds center = cell_positions[home_slot+1]
    end
    pf = Float64(particle)

    for stencil in Int32(0):Int32(26)
        dx = stencil ÷ Int32(9) - Int32(1)
        dy = (stencil ÷ Int32(3)) % Int32(3) - Int32(1)
        dz = stencil % Int32(3) - Int32(1)
        nx = x + dx; ny = y + dy; nz = z + dz
        b0 = Int32(0)
        e0 = Int32(0)
        if nx >= 0 && nx < cpa && ny >= 0 && ny < cpa && nz >= 0 && nz < cpa
            neighbor = (nx * cpa + ny) * cpa + nz
            @inbounds b0 = offsets[neighbor+1]
            @inbounds e0 = offsets[neighbor+2]
        end
        tile_base = b0
        while tile_base < e0
            remaining = e0 - tile_base
            tile_count = remaining < B ? remaining : B
            if tid < tile_count
                @inbounds p = cell_positions[tile_base+tid+1]
                @inbounds begin
                    tile[tid+1] = p.x
                    tile[tid+1+B] = p.y
                    tile[tid+1+2B] = p.z
                    tile[tid+1+3B] = Float64(cell_particles[tile_base+tid+1])
                end
            end
            JACC.sync_workgroup()
            if active
                for k in Int32(1):tile_count
                    @inbounds tile[k+3B] == pf && continue
                    @inbounds rx = center.x - tile[k]
                    @inbounds ry = center.y - tile[k+B]
                    @inbounds rz = center.z - tile[k+2B]
                    count += rx * rx + ry * ry + rz * rz <= cutoff_squared
                end
            end
            JACC.sync_workgroup()
            tile_base += B
        end
    end
    active && (@inbounds neighbor_counts[particle+1] = count)
    return nothing
end

@inline function compare_counts(i, baseline, optimized, mismatches)
    @inbounds if baseline[i] != optimized[i]
        JACC.@atomic :monotonic mismatches[1] += UInt32(1)
    end
    return nothing
end

sample_axis(c, cells) = clamp(unsafe_trunc(Int32, c * Float64(cells)), Int32(0), cells - Int32(1))
sample_cell(p::D3, cells) = (sample_axis(p.x, cells) * cells + sample_axis(p.y, cells)) * cells + sample_axis(p.z, cells)

# reference.cpp: walks every cell that can hold a point inside the cutoff,
# then an all-pairs count for the first 512 particles.
function neighbor_reference_matches(positions::Vector{D3}, particle_count::Int, baseline, optimized,
                                    cutoff::Float64)
    (particle_count <= 0 || !(cutoff > 0.0) || cutoff > 1.0) && return false
    cells = neighbor_cells_per_axis(cutoff)
    grid = UInt64(cells)^3
    grid > UInt64(INT_MAX) && return false
    cell_count = Int(grid)
    cutoff_squared = cutoff * cutoff
    span = cutoff * Float64(cells)
    reach = unsafe_trunc(Int32, span)
    Float64(reach) < span && (reach += Int32(1))
    reach < 1 && (reach = Int32(1))

    cell_counts = zeros(Int32, cell_count)
    cell_of = zeros(Int32, particle_count)
    for p in 1:particle_count
        c = sample_cell(positions[p], cells)
        cell_of[p] = c
        cell_counts[c+1] += Int32(1)
    end
    offsets = zeros(Int32, cell_count + 1)
    for c in 1:cell_count
        offsets[c+1] = offsets[c] + cell_counts[c]
    end
    cursor = copy(offsets)
    slots = zeros(Int32, particle_count)
    for p in 1:particle_count
        c = cell_of[p]
        slots[cursor[c+1]+1] = p - 1
        cursor[c+1] += Int32(1)
    end

    plane = cells * cells
    for particle in 0:particle_count-1
        cell = cell_of[particle+1]
        x = cell ÷ plane
        remainder = cell - x * plane
        y = remainder ÷ cells
        z = remainder - y * cells
        pp = positions[particle+1]
        expected = Int32(0)
        for dx in -reach:reach
            nx = x + dx
            (nx < 0 || nx >= cells) && continue
            for dy in -reach:reach
                ny = y + dy
                (ny < 0 || ny >= cells) && continue
                for dz in -reach:reach
                    nz = z + dz
                    (nz < 0 || nz >= cells) && continue
                    neighbor = (nx * cells + ny) * cells + nz
                    for slot in offsets[neighbor+1]:offsets[neighbor+2]-1
                        other = slots[slot+1]
                        other == particle && continue
                        q = positions[other+1]
                        rx = pp.x - q.x
                        ry = pp.y - q.y
                        rz = pp.z - q.z
                        expected += rx * rx + ry * ry + rz * rz <= cutoff_squared
                    end
                end
            end
        end
        (baseline[particle+1] != expected || optimized[particle+1] != expected) && return false
    end

    for particle in 0:min(particle_count, 512)-1
        brute = Int32(0)
        pp = positions[particle+1]
        for other in 0:particle_count-1
            other == particle && continue
            q = positions[other+1]
            rx = pp.x - q.x
            ry = pp.y - q.y
            rz = pp.z - q.z
            brute += rx * rx + ry * ry + rz * rz <= cutoff_squared
        end
        (brute != baseline[particle+1] || brute != optimized[particle+1]) && return false
    end
    return true
end

function run_neighborlist(particle_count::Int, cutoff::Float64, iterations::Int)
    if !neighborlist_launch_ok(Int64(particle_count), cutoff, Int64(iterations))
        println(stderr, "invalid neighbor-list size")
        return false
    end
    cpa = neighbor_cells_per_axis(cutoff)
    cell_count = Int(cpa)^3
    host_positions = Vector{D3}(undef, particle_count)
    for i in 0:particle_count-1
        state = 0x0019660d * UInt32(i + 1) + 0x3c6ef35f  # 1664525u, 1013904223u
        host_positions[i+1] = D3((state & 0xffff) / 65536.0, ((state >> 8) & 0xffff) / 65536.0,
                                 ((state >> 16) & 0xffff) / 65536.0)
    end

    positions = JACC.array(host_positions)
    cell_positions = JACC.array(D3, particle_count)
    cell_counts = JACC.zeros(Int32, cell_count)
    cell_cursor = JACC.array(Int32, cell_count)
    offsets = JACC.array(Int32, cell_count + 1)
    cell_particles = JACC.array(Int32, particle_count)
    baseline_counts = JACC.zeros(Int32, particle_count)
    optimized_counts = JACC.zeros(Int32, particle_count)
    JACC.parallel_for(range = particle_count, f = count_cells,
        args = (positions, cpa, cell_counts), shmem_size = 0)

    host_counts = Array(cell_counts)
    host_offsets = zeros(Int32, cell_count + 1)
    for c in 1:cell_count
        host_offsets[c+1] = host_offsets[c] + host_counts[c]
    end
    host_tasks = NeighborTask[]
    host_slots = Int32[]
    for cell in 0:cell_count-1
        b0 = host_offsets[cell+1]
        e0 = host_offsets[cell+2]
        if e0 - b0 >= kNeighborSharedMin
            for slot in b0:kNeighborBlock:e0-Int32(1)
                slot_end = slot + kNeighborBlock < e0 ? slot + kNeighborBlock : e0
                if slot_end - slot >= kNeighborSharedMin
                    push!(host_tasks, NeighborTask(slot, slot_end, Int32(cell)))
                else
                    append!(host_slots, slot:slot_end-Int32(1))
                end
            end
        else
            append!(host_slots, b0:e0-Int32(1))
        end
    end
    shared_count = length(host_tasks)
    streamed_count = length(host_slots)
    tasks = JACC.array(shared_count > 0 ? host_tasks : [NeighborTask(0, 0, 0)])
    home_slots = JACC.array(streamed_count > 0 ? host_slots : Int32[0])
    copyto!(offsets, host_offsets)
    copyto!(cell_cursor, host_offsets[1:cell_count])
    JACC.parallel_for(range = particle_count, f = fill_cells,
        args = (positions, cpa, cell_cursor, cell_particles), shmem_size = 0)
    JACC.parallel_for(range = particle_count, f = pack_cell_positions,
        args = (positions, cell_particles, cell_positions), shmem_size = 0)

    cutoff_squared = cutoff * cutoff
    function launch_optimized()
        if shared_count > 0
            JACC.parallel_for(range = shared_count * Int(kNeighborBlock), f = count_neighbors_optimized,
                threads = Int(kNeighborBlock),
                args = (tasks, cell_positions, cpa, cutoff_squared, offsets, cell_particles,
                        optimized_counts, ZeroTemplate()), sync = false, shmem_size = TILE_BYTES)
        end
        if streamed_count > 0
            JACC.parallel_for(range = streamed_count, f = count_neighbors_streamed, threads = 256,
                args = (home_slots, cell_positions, cpa, cutoff_squared, offsets, cell_particles,
                        optimized_counts), sync = false, shmem_size = 0)
        end
    end
    launch_baseline() = JACC.parallel_for(range = particle_count, f = count_neighbors, threads = 256,
        args = (positions, cpa, cutoff_squared, offsets, cell_particles, baseline_counts),
        sync = false, shmem_size = 0)

    # Untimed launches fill the buffers compared with the host reference.
    launch_baseline()
    launch_optimized()
    JACC.synchronize()

    host_baseline = Array(baseline_counts)
    host_optimized = Array(optimized_counts)
    if !neighbor_reference_matches(host_positions, particle_count, host_baseline, host_optimized, cutoff)
        @printf("ABACUS NEIGHBORLIST: FAIL  particles=%d cells=%d verification failed; timing skipped\n",
                particle_count, cell_count)
        return false
    end

    baseline_ns = elapsed_ns() do
        for _ in 1:iterations
            launch_baseline()
        end
    end
    optimized_ns = elapsed_ns() do
        for _ in 1:iterations
            launch_optimized()
        end
    end

    d_mismatches = JACC.zeros(UInt32, 1)
    JACC.parallel_for(range = particle_count, f = compare_counts,
        args = (baseline_counts, optimized_counts, d_mismatches), shmem_size = 0)
    mismatches = Array(d_mismatches)[1]

    valid = mismatches == 0
    baseline_time = Int(baseline_ns) * 1e-6 / iterations
    optimized_time = Int(optimized_ns) * 1e-6 / iterations
    @printf("ABACUS NEIGHBORLIST: %s  particles=%d cells=%d baseline=%.4f ms optimized=%.4f ms speedup=%.2fx mismatches=%u\n",
            valid ? "PASS" : "FAIL", particle_count, cell_count, baseline_time, optimized_time,
            baseline_time / optimized_time, mismatches)
    return valid
end

# ------------------------------------------------------------------ main.cpp

const kDefaultYlm = ((16625, 1), (28191, 3), (5473, 4))
const kDefaultParticles = 1 << 18
const kDefaultCutoff = 0.04
const kDefaultIterations = 100

function print_usage(program)
    @printf(stderr, "usage: %s [iterations]\n       %s <vector-count> <0 <= maximum-l <= 12> <particle-count> <0 < cutoff <= 1, cell grid fits in 32 bits> <iterations>\nWith no size arguments, runs spherical harmonics for the Si16, Pt, and Fe example sizes, then the neighbor list (%d particles, cutoff %.2f).\n",
            program, program, kDefaultParticles, kDefaultCutoff)
end

# strtoll: optional leading minus and digits only
parse_integer(s) = (isempty(s) || !(s[1] == '-' || isdigit(s[1]))) ? nothing : tryparse(Int64, s)
parse_cutoff(s) = isempty(s) ? nothing : tryparse(Float64, s)

function run_suite(cases, particles, cutoff, iterations)
    ok = true
    for (vectors, lmax) in cases
        run_ylm(vectors, lmax, iterations) || (ok = false)
    end
    run_neighborlist(particles, cutoff, iterations) || (ok = false)
    @printf("ABACUS: %s\n", ok ? "PASS" : "FAIL")
    return ok
end

function main(args)
    program = PROGRAM_FILE
    if length(args) == 0
        ok = run_suite(kDefaultYlm, kDefaultParticles, kDefaultCutoff, kDefaultIterations)
    elseif length(args) == 1
        iterations = parse_integer(args[1])
        if iterations === nothing || iterations <= 0
            print_usage(program)
            exit(1)
        end
        ok = run_suite(kDefaultYlm, kDefaultParticles, kDefaultCutoff, Int(iterations))
    elseif length(args) == 5
        vectors = parse_integer(args[1]); lmax = parse_integer(args[2])
        particles = parse_integer(args[3]); cutoff = parse_cutoff(args[4])
        iterations = parse_integer(args[5])
        if any(isnothing, (vectors, lmax, particles, cutoff, iterations)) || vectors <= 0 ||
           lmax > 12 || particles <= 0 || particles > INT_MAX ||
           !ylm_launch_ok(vectors, lmax, iterations) ||
           !neighborlist_launch_ok(particles, cutoff, iterations)
            print_usage(program)
            exit(1)
        end
        ok = run_suite(((Int(vectors), Int(lmax)),), Int(particles), cutoff, Int(iterations))
    else
        print_usage(program)
        exit(1)
    end
    ok || exit(1)
end

main(ARGS)
