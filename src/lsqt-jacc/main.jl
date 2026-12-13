# Port of HeCBench lsqt (GPUQT, src/lsqt-cuda) to Julia + JACC.jl.
# Built with -DDEBUG (fixed mt19937 seed), real = double.
# Ported: lattice model with Anderson disorder and vacancies; DOS, VAC0, VAC,
# MSD, spin polarization, LDOS. Not ported (exit 1): the "general" model
# input format and charged impurities (host-only model setup).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = Int32(256)
const PI = 3.141592653589793

# glibc math for host values that reach the output files
cos_c(x::Float64) = ccall((:cos, "libm.so.6"), Float64, (Float64,), x)
sin_c(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)
tan_c(x::Float64) = ccall((:tan, "libm.so.6"), Float64, (Float64,), x)
j0_c(x::Float64) = ccall((:j0, "libm.so.6"), Float64, (Float64,), x)
j1_c(x::Float64) = ccall((:j1, "libm.so.6"), Float64, (Float64,), x)
jn_c(n::Integer, x::Float64) = ccall((:jn, "libm.so.6"), Float64, (Cint, Float64), n, x)
sqrt_c(x::Float64) = x < 0 ? NaN : sqrt(x)

# std::uniform_real_distribution<double> on mt19937 (two draws)
function uniform_double(g::MT19937, a::Float64, b::Float64)
    s = Float64(g())
    s += Float64(g()) * 4294967296.0
    u = s / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return (b - a) * u + a
end

# ---------------------------------------------------------------- Vector
mutable struct Vec{A}
    re::A
    im::A
end
Vec(n::Integer) = Vec(JACC.zeros(Float64, n), JACC.zeros(Float64, n))
function Vec(v::Vec)
    w = Vec(JACC.array(Float64, length(v.re)), JACC.array(Float64, length(v.re)))
    copy!(w, v)
    return w
end
Base.length(v::Vec) = length(v.re)
# free temporaries at once (cudaFree in the destructor); GC alone let the pool grow to ~7 GB
release(vs::Vec...) = foreach(v -> (finalize(v.re); finalize(v.im)), vs)
function vswap!(a::Vec, b::Vec)
    a.re, b.re = b.re, a.re
    a.im, b.im = b.im, a.im
    return nothing
end

@inline function k_copy(i, ir, ii, or, oi)
    @inbounds or[i] = ir[i]
    @inbounds oi[i] = ii[i]
end
Base.copy!(dst::Vec, src::Vec) = JACC.parallel_for(range = length(dst), f = k_copy,
    args = (src.re, src.im, dst.re, dst.im), sync = false, shmem_size = 0)

@inline function k_add(i, ir, ii, or, oi)
    @inbounds or[i] += ir[i]
    @inbounds oi[i] += ii[i]
end
vadd!(dst::Vec, src::Vec) = JACC.parallel_for(range = length(dst), f = k_add,
    args = (src.re, src.im, dst.re, dst.im), sync = false, shmem_size = 0)

@inline function k_sz(i, ir, ii, or, oi)
    @inbounds if (i - 1) % 2 == 0
        or[i] = ir[i]; oi[i] = ii[i]
    else
        or[i] = -ir[i]; oi[i] = -ii[i]
    end
end
apply_sz!(dst::Vec, src::Vec) = JACC.parallel_for(range = length(dst), f = k_sz,
    args = (src.re, src.im, dst.re, dst.im), sync = false, shmem_size = 0)

# the original's shared-memory tree: 128, 64, then 32 .. 1 with a barrier each
@inline function block_tree!(s, tid)
    @inbounds begin
        m = Int32(128)
        while m > Int32(0)
            if tid < m
                s[tid+1] += s[tid+m+1]
                s[tid+BLOCK_SIZE+1] += s[tid+BLOCK_SIZE+m+1]
            end
            JACC.sync_workgroup()
            m >>= Int32(1)
        end
    end
end

function k_ip1(i, n::Int32, ar, ai, cr, ci, outr, outi, offset::Int32)
    i0 = Int32(i) - Int32(1)
    tid = i0 % BLOCK_SIZE
    blk = i0 ÷ BLOCK_SIZE
    s = shared_inline(SharedZeros{Float64,512}())
    @inbounds begin
        if i0 < n
            a = ar[i0+1]; b = ai[i0+1]; c = cr[i0+1]; d = ci[i0+1]
            s[tid+1] = a * c + b * d
            s[tid+BLOCK_SIZE+1] = b * c - a * d
        end
        JACC.sync_workgroup()
        block_tree!(s, tid)
        if tid == Int32(0)
            outr[blk+offset+1] = s[1]
            outi[blk+offset+1] = s[BLOCK_SIZE+1]
        end
    end
    return nothing
end

# state.inner_product_1(n, other, target, offset)
inner_product_1!(state::Vec, n, other::Vec, target::Vec, offset) =
    JACC.parallel_for(range = (Int((n - 1) ÷ BLOCK_SIZE) + 1) * Int(BLOCK_SIZE), f = k_ip1,
        args = (Int32(n), state.re, state.im, other.re, other.im, target.re, target.im, Int32(offset)),
        threads = Int(BLOCK_SIZE), sync = false, shmem_size = 512 * 8)

function k_ip2(i, number_of_atoms::Int32, ir, ii, outr, outi)
    i0 = Int32(i) - Int32(1)
    tid = i0 % BLOCK_SIZE
    blk = i0 ÷ BLOCK_SIZE
    s = shared_inline(SharedZeros{Float64,512}())
    @inbounds begin
        number_of_blocks = (number_of_atoms - Int32(1)) ÷ BLOCK_SIZE + Int32(1)
        number_of_patches = (number_of_blocks - Int32(1)) ÷ BLOCK_SIZE + Int32(1)
        for patch in Int32(0):number_of_patches-Int32(1)
            nn = tid + patch * BLOCK_SIZE
            if nn < number_of_blocks
                m = blk * number_of_blocks + nn
                s[tid+1] += ir[m+1]
                s[tid+BLOCK_SIZE+1] += ii[m+1]
            end
        end
        JACC.sync_workgroup()
        block_tree!(s, tid)
        if tid == Int32(0)
            outr[blk+1] = s[1]
            outi[blk+1] = s[BLOCK_SIZE+1]
        end
    end
    return nothing
end

inner_product_2!(v::Vec, n, number_of_moments, target::Vec) =
    JACC.parallel_for(range = Int(number_of_moments) * Int(BLOCK_SIZE), f = k_ip2,
        args = (Int32(n), v.re, v.im, target.re, target.im),
        threads = Int(BLOCK_SIZE), sync = false, shmem_size = 512 * 8)

function copy_to_host!(r, im, v::Vec)
    copyto!(r, v.re)
    copyto!(im, v.im)
end

# ---------------------------------------------------------------- Model
Base.@kwdef mutable struct Model
    calculate_vac0::Bool = false
    calculate_vac::Bool = false
    calculate_msd::Bool = false
    calculate_spin::Bool = false
    calculate_ldos::Bool = false
    number_of_random_vectors::Int = 1
    number_of_atoms::Int = 0
    max_neighbor::Int = 0
    number_of_pairs::Int = 0
    number_of_energy_points::Int = 0
    number_of_moments::Int = 1000
    number_of_steps_correlation::Int = 0
    number_of_local_orbitals::Int = 0
    input_dir::String = ""
    out_dir::String = "."
    energy_max::Float64 = 10
    energy::Vector{Float64} = Float64[]
    time_step::Vector{Float64} = Float64[]
    local_orbitals::Vector{Int} = Int[]
    neighbor_number::Vector{Int32} = Int32[]
    neighbor_list::Vector{Int32} = Int32[]
    xx::Vector{Float64} = Float64[]
    potential::Vector{Float64} = Float64[]
    hopping_real::Vector{Float64} = Float64[]
    hopping_imag::Vector{Float64} = Float64[]
    volume::Float64 = 0
    requires_time::Bool = false
    use_lattice_model::Bool = false
    has_disorder::Bool = false
    disorder_strength::Float64 = 0
    has_charge::Bool = false
    has_vacancy_disorder::Bool = false
    number_of_vacancies::Int = 0
    generator::MT19937 = MT19937(12345678)  # -DDEBUG: the same seed for every run
end

const SEP = "==========================================================="

function print_started_reading(f)
    println(); println(SEP); println("Started reading " * f); println()
end
function print_finished_reading(f)
    println(); println("Finished reading " * f); println(SEP); println()
end

# whitespace token reader for `input >> x`
mutable struct Tokens
    t::Vector{SubString{String}}
    k::Int
end
Tokens(file::String) = Tokens(split(read(file, String)), 0)
next!(t::Tokens, ::Type{T}) where {T} = (t.k += 1; parse(T, t.t[t.k]))

function open_or_exit(filename, msg = "Error: cannot open ")
    isfile(filename) || (println(msg * filename); exit(1))
    return filename
end

function Model(input_dir::String, out_dir::String = ".")
    m = Model(input_dir = input_dir, out_dir = out_dir)
    initialize_parameters(m)
    if m.use_lattice_model
        initialize_lattice_model(m)
    else
        println(stderr, "lsqt-jacc: the general model input format is not ported")
        exit(1)
    end
    initialize_energy(m)
    m.requires_time && initialize_time(m)
    m.calculate_ldos && initialize_local_orbitals(m)
    return m
end

function initialize_parameters(m::Model)
    filename = open_or_exit(m.input_dir * "/para.in")
    print_started_reading(filename)
    for line in eachline(filename)
        ss = split(line)
        isempty(ss) && continue
        token = ss[1]
        if token == "model"
            m.use_lattice_model = parse(Int, ss[2]) != 0
        elseif token == "anderson_disorder"
            m.has_disorder = true
            m.disorder_strength = parse(Float64, ss[2])
        elseif token == "charged_impurity"
            m.has_charge = true
        elseif token == "vacancy_disorder"
            m.has_vacancy_disorder = true
            m.number_of_vacancies = parse(Int, ss[2])
        elseif token == "calculate_vac0"
            m.calculate_vac0 = true
        elseif token == "calculate_vac"
            m.calculate_vac = true
        elseif token == "calculate_msd"
            m.calculate_msd = true
        elseif token == "calculate_spin"
            m.calculate_spin = true
        elseif token == "calculate_ldos"
            m.calculate_ldos = true
        elseif token == "number_of_random_vectors"
            m.number_of_random_vectors = parse(Int, ss[2])
        elseif token == "number_of_moments"
            m.number_of_moments = parse(Int, ss[2])
        elseif token == "energy_max"
            m.energy_max = parse(Float64, ss[2])
        else
            println("Error: Unknown identifier in " * m.input_dir * "/para.in: " * line)
            exit(1)
        end
    end
    verify_parameters(m)
    print_finished_reading(filename)
end

function verify_parameters(m::Model)
    if m.calculate_vac || m.calculate_msd || m.calculate_spin
        m.requires_time = true
    end
    if m.use_lattice_model
        println("- Use lattice model")
        if m.calculate_spin
            println("Error: lattice model does not support spin calculations yet"); exit(1)
        end
        if m.has_disorder
            println("- Add Anderson disorder with strength W = ", fmt_g(m.disorder_strength))
        else
            println("- No Anderson disorder")
        end
        if m.has_charge
            println(stderr, "lsqt-jacc: charged impurities are not ported"); exit(1)
        else
            println("- No charged impurity")
        end
        if m.has_vacancy_disorder
            println("- Add ", m.number_of_vacancies, " vacancies")
            m.number_of_vacancies <= 0 && (println("Error: number of vacancies should > 0"); exit(1))
        else
            println("- No vacancy disorder")
        end
    else
        println("- Use general model")
    end
    println("- DOS will be calculated")
    println(m.calculate_vac0 ? "- VAC0 will be calculated" : "- VAC0 will not be calculated")
    println(m.calculate_vac ? "- VAC will be calculated" : "- VAC will not be calculated")
    println(m.calculate_msd ? "- MSD will be calculated" : "- MSD will not be calculated")
    println(m.calculate_spin ? "- spin polarization will be calculated" : "- spin polarization will not be calculated")
    m.calculate_spin && m.calculate_vac0 && (println("Error: spin and VAC0 cannot be calculated together"); exit(1))
    m.calculate_spin && m.calculate_vac && (println("Error: spin and VAC cannot be calculated together"); exit(1))
    m.calculate_spin && m.calculate_msd && (println("Error: spin and MSD cannot be calculated together"); exit(1))
    println("- Number of random vectors is ", m.number_of_random_vectors)
    m.number_of_random_vectors <= 0 && (println("Error: Number of random vectors should > 0"); exit(1))
    println("- Number of moments is ", m.number_of_moments)
    m.number_of_moments <= 0 && (println("Error: Number of moments should > 0"); exit(1))
    println("- Energy maximum is ", fmt_g(m.energy_max))
    m.energy_max <= 0 && (println("Error: Energy maximum should > 0"); exit(1))
end

fmt_g(x) = @sprintf("%g", x)

function initialize_energy(m::Model)
    filename = open_or_exit(m.input_dir * "/energy.in")
    print_started_reading(filename)
    t = Tokens(filename)
    m.number_of_energy_points = next!(t, Int)
    println("- number of energy points = ", m.number_of_energy_points)
    m.energy = [next!(t, Float64) for _ in 1:m.number_of_energy_points]
    print_finished_reading(filename)
end

function initialize_time(m::Model)
    filename = open_or_exit(m.input_dir * "/time_step.in")
    print_started_reading(filename)
    t = Tokens(filename)
    m.number_of_steps_correlation = next!(t, Int)
    println("- number of time steps = ", m.number_of_steps_correlation)
    m.time_step = [next!(t, Float64) for _ in 1:m.number_of_steps_correlation]
    print_finished_reading(filename)
end

function initialize_local_orbitals(m::Model)
    filename = open_or_exit(m.input_dir * "/local_orbitals.in")
    print_started_reading(filename)
    t = Tokens(filename)
    m.number_of_local_orbitals = next!(t, Int)
    println("- number of local orbitals = ", m.number_of_local_orbitals)
    m.local_orbitals = zeros(Int, m.number_of_local_orbitals)
    for n in 1:m.number_of_local_orbitals
        m.local_orbitals[n] = next!(t, Int)
        if m.local_orbitals[n] < 0 || m.local_orbitals[n] >= m.number_of_atoms
            println("Error: wrong local orbital index: ", m.local_orbitals[n]); exit(1)
        end
    end
    print_finished_reading(filename)
end

function find_index(nx, ny, nz, Nx, Ny, Nz, m, N_orbital)
    nx < 0 && (nx += Nx); nx >= Nx && (nx -= Nx)
    ny < 0 && (ny += Ny); ny >= Ny && (ny -= Ny)
    nz < 0 && (nz += Nz); nz >= Nz && (nz -= Nz)
    return ((nx * Ny + ny) * Nz + nz) * N_orbital + m
end

function initialize_lattice_model(m::Model)
    filename = open_or_exit(m.input_dir * "/lattice.in", "Could not open ")
    print_started_reading(filename)
    t = Tokens(filename)
    N_cell = [next!(t, Int) for _ in 1:3]
    for (d, name) in enumerate(("x", "y", "z"))
        println("- Number of cells in the $name direction = ", N_cell[d])
        N_cell[d] <= 0 && (println("Error: Number of cells in the $name direction should > 0"); exit(1))
    end
    pbc = [next!(t, Int) for _ in 1:3]
    transport_direction = next!(t, Int)
    for (d, name) in enumerate(("x", "y", "z"))
        if pbc[d] == 1
            println("- $name direction has periodic boundary")
        elseif pbc[d] == 0
            println("- $name direction has open boundary")
        else
            println("Error: $name direction has wrong boundary"); exit(1)
        end
    end
    0 <= transport_direction <= 2 || (println("Error: wrong transport direction"); exit(1))
    println("- transport in ", ("x", "y", "z")[transport_direction+1], " direction")
    pbc[transport_direction+1] != 1 && (println("Error: transport direction must be periodic"); exit(1))
    lattice_constant = [next!(t, Float64) for _ in 1:3]
    for (d, name) in enumerate(("x", "y", "z"))
        println("- lattice constant in $name direction = ", fmt_g(lattice_constant[d]))
        lattice_constant[d] <= 0 && (println("Error: lattice constant in $name direction < 0"); exit(1))
    end
    box_length = [lattice_constant[d] * N_cell[d] for d in 1:3]
    m.volume = box_length[1] * box_length[2] * box_length[3]
    N_orbital = next!(t, Int)
    m.max_neighbor = next!(t, Int)
    println("- number of orbitals per cell = ", N_orbital)
    N_orbital <= 0 && (print("Error: number of orbitals per cell should > 0"); exit(1))
    println("- maximum number of hoppings per orbital = ", m.max_neighbor)
    m.max_neighbor <= 0 && (print("Error: maximum number of hoppings per orbital should > 0"); exit(1))
    m.number_of_atoms = N_orbital * N_cell[1] * N_cell[2] * N_cell[3]
    println("- total number of orbitals = ", m.number_of_atoms)
    m.number_of_pairs = m.number_of_atoms * m.max_neighbor
    # new[] leaves unused slots uninitialised; they are never read
    m.neighbor_number = zeros(Int32, m.number_of_atoms)
    m.neighbor_list = zeros(Int32, m.number_of_pairs)
    m.hopping_real = zeros(m.number_of_pairs)
    m.hopping_imag = zeros(m.number_of_pairs)
    m.xx = zeros(m.number_of_pairs)
    m.potential = zeros(m.number_of_atoms)
    x_cell = zeros(N_orbital); y_cell = zeros(N_orbital); z_cell = zeros(N_orbital)
    hpc = N_orbital * m.max_neighbor
    hopping_index = [zeros(Int, hpc) for _ in 1:4]
    hopping_data = [zeros(hpc) for _ in 1:2]
    println(); println("\torbital\tx\ty\tz")
    for n in 1:N_orbital
        x_cell[n] = next!(t, Float64); y_cell[n] = next!(t, Float64); z_cell[n] = next!(t, Float64)
        println("\t", n - 1, "\t", fmt_g(x_cell[n]), "\t", fmt_g(y_cell[n]), "\t", fmt_g(z_cell[n]))
    end
    number_of_hoppings = zeros(Int, N_orbital)
    for mo in 0:N_orbital-1
        number_of_hoppings[mo+1] = next!(t, Int)
        println(); println("- number of hoppings for orbital ", mo, " = ", number_of_hoppings[mo+1])
        for n in 0:number_of_hoppings[mo+1]-1
            nx = next!(t, Int); ny = next!(t, Int); nz = next!(t, Int); mn = next!(t, Int)
            hr = next!(t, Float64); hi = next!(t, Float64)
            k = mo * m.max_neighbor + n + 1
            hopping_index[1][k] = nx; hopping_index[2][k] = ny; hopping_index[3][k] = nz
            hopping_index[4][k] = mn
            hopping_data[1][k] = hr; hopping_data[2][k] = hi
            println("\tH(0,0,0,", mo, "; ", nx, ",", ny, ",", nz, ",", mn, ") = ", fmt_g(hr), " + i ", fmt_g(hi))
        end
    end
    fill_lattice!(m, N_cell, pbc, transport_direction, lattice_constant, N_orbital,
                  number_of_hoppings, hopping_index, hopping_data, x_cell)
    m.has_vacancy_disorder && add_vacancies!(m)
    if m.has_disorder
        W2 = m.disorder_strength * 0.5
        g = m.generator
        for n in 1:m.number_of_atoms
            m.potential[n] = uniform_double(g, -W2, W2)
        end
    end
    print_finished_reading(filename)
end

function fill_lattice!(m, N_cell, pbc, td, lattice_constant, N_orbital, number_of_hoppings,
                       hopping_index, hopping_data, x_cell)
    mn = m.max_neighbor
    for nx1 in 0:N_cell[1]-1, ny1 in 0:N_cell[2]-1, nz1 in 0:N_cell[3]-1, mo in 0:N_orbital-1
        n1 = find_index(nx1, ny1, nz1, N_cell[1], N_cell[2], N_cell[3], mo, N_orbital)
        count = 0
        for i in 0:number_of_hoppings[mo+1]-1
            neighbor_index = n1 * mn + count + 1
            k = mo * mn + i + 1
            nx2 = hopping_index[1][k] + nx1
            ny2 = hopping_index[2][k] + ny1
            nz2 = hopping_index[3][k] + nz1
            skip_x = pbc[1] == 0 && (nx2 < 0 || nx2 >= N_cell[1])
            skip_y = pbc[2] == 0 && (ny2 < 0 || ny2 >= N_cell[2])
            skip_z = pbc[3] == 0 && (nz2 < 0 || nz2 >= N_cell[3])
            (skip_x || skip_y || skip_z) && continue
            m.neighbor_list[neighbor_index] = find_index(nx2, ny2, nz2, N_cell[1], N_cell[2], N_cell[3],
                                                         hopping_index[4][k], N_orbital)
            x12 = lattice_constant[td+1] * hopping_index[td+1][k]
            x12 += x_cell[hopping_index[4][k]+1] - x_cell[mo+1]
            m.xx[neighbor_index] = x12
            m.hopping_real[neighbor_index] = hopping_data[1][k]
            m.hopping_imag[neighbor_index] = hopping_data[2][k]
            count += 1
        end
        m.neighbor_number[n1+1] = count
    end
end

# std::uniform_int_distribution<int>(0, INT_MAX) on mt19937: one draw, top bit dropped
function create_random_numbers(m::Model, max_value, total_number)
    permuted = collect(0:max_value-1)
    for i in 0:max_value-1
        j = uniform_int(m.generator, 0, typemax(Int32)) % (max_value - i) + i
        permuted[i+1], permuted[j+1] = permuted[j+1], permuted[i+1]
    end
    return permuted[1:total_number]
end

function add_vacancies!(m::Model)
    nn_p = copy(m.neighbor_number); nl_p = copy(m.neighbor_list)
    hr_p = copy(m.hopping_real); hi_p = copy(m.hopping_imag); xx_p = copy(m.xx)
    N_p = m.number_of_atoms
    m.number_of_atoms = N_p - m.number_of_vacancies
    m.number_of_pairs = m.number_of_atoms * m.max_neighbor
    m.neighbor_number = zeros(Int32, m.number_of_atoms)
    m.neighbor_list = zeros(Int32, m.number_of_pairs)
    m.hopping_real = zeros(m.number_of_pairs); m.hopping_imag = zeros(m.number_of_pairs)
    m.xx = zeros(m.number_of_pairs)
    is_vacancy = zeros(Int, N_p)
    for v in create_random_numbers(m, N_p, m.number_of_vacancies)
        is_vacancy[v+1] = 1
    end
    new_atom_index = zeros(Int, N_p)
    count = 0
    for n in 1:N_p
        if is_vacancy[n] == 0
            new_atom_index[n] = count; count += 1
        end
    end
    count_atom = 0
    for n in 0:N_p-1
        is_vacancy[n+1] == 0 || continue
        count_neighbor = 0
        for mm in 0:nn_p[n+1]-1
            index_old = n * m.max_neighbor + mm + 1
            k = nl_p[index_old]
            if is_vacancy[k+1] == 0
                index_new = count_atom * m.max_neighbor + count_neighbor + 1
                m.neighbor_list[index_new] = new_atom_index[k+1]
                m.hopping_real[index_new] = hr_p[index_old]
                m.hopping_imag[index_new] = hi_p[index_old]
                m.xx[index_new] = xx_p[index_old]
                count_neighbor += 1
            end
        end
        m.neighbor_number[count_atom+1] = count_neighbor
        count_atom += 1
    end
    # the original keeps the pristine-size potential array; only its first N are used
end

function initialize_state(m::Model, random_state::Vec, orbital::Int)
    N = m.number_of_atoms
    rr = zeros(N); ri = zeros(N)
    if orbital >= 0
        rr[orbital+1] = sqrt(1.0 * N)
    elseif m.calculate_spin
        for n in 1:2:N
            ph = uniform_double(m.generator, 0.0, 2 * PI)
            rr[n] = cos_c(ph); ri[n] = sin_c(ph)
            rr[n+1] = 0.0; ri[n+1] = 0.0
        end
    else
        for n in 1:N
            ph = uniform_double(m.generator, 0.0, 2 * PI)
            rr[n] = cos_c(ph); ri[n] = sin_c(ph)
        end
    end
    copyto!(random_state.re, rr)
    copyto!(random_state.im, ri)
end

# ---------------------------------------------------------------- Hamiltonian
struct Hamiltonian{AI,AF}
    neighbor_number::AI
    neighbor_list::AI
    potential::AF
    hopping_real::AF
    hopping_imag::AF
    xx::AF
    n::Int32
    energy_max::Float64
end

function Hamiltonian(m::Model)
    n = m.number_of_atoms
    mn = m.max_neighbor
    tr(a) = [a[i*mn+k+1] for k in 0:mn-1 for i in 0:n-1]  # [m * n + i] = a[i * max_neighbor + m]
    Hamiltonian(JACC.array(m.neighbor_number[1:n]), JACC.array(tr(m.neighbor_list)),
                JACC.array(m.potential[1:n]), JACC.array(tr(m.hopping_real)),
                JACC.array(tr(m.hopping_imag)), JACC.array(tr(m.xx)), Int32(n), m.energy_max)
end

launch(H::Hamiltonian, f, args...) = JACC.parallel_for(range = Int(H.n), f = f,
    args = (H.n, H.energy_max, H.neighbor_number, H.neighbor_list, H.potential,
            H.hopping_real, H.hopping_imag, H.xx, args...), sync = false, shmem_size = 0)

# H * state_1 (on-site plus hopping) at atom i, scaled
@inline function hop(i, n, emax, nn, nl, pot, hr, hi, sr, si)
    @inbounds begin
        tr = pot[i] * sr[i]
        ti = pot[i] * si[i]
        for m in Int32(0):nn[i]-Int32(1)
            i1 = m * n + Int32(i)
            i2 = nl[i1] + Int32(1)
            a = hr[i1]; b = hi[i1]; c = sr[i2]; d = si[i2]
            tr += a * c - b * d
            ti += a * d + b * c
        end
    end
    return tr / emax, ti / emax
end

function k_apply(i, n, emax, nn, nl, pot, hr, hi, xx, sr, si, or, oi)
    tr, ti = hop(i, n, emax, nn, nl, pot, hr, hi, sr, si)
    @inbounds or[i] = tr
    @inbounds oi[i] = ti
    return nothing
end
apply!(H, input::Vec, output::Vec) = launch(H, k_apply, input.re, input.im, output.re, output.im)

function k_commutator(i, n, emax, nn, nl, pot, hr, hi, xx, sr, si, or, oi)
    @inbounds begin
        tr = 0.0; ti = 0.0
        for m in Int32(0):nn[i]-Int32(1)
            i1 = m * n + Int32(i)
            i2 = nl[i1] + Int32(1)
            a = hr[i1]; b = hi[i1]; c = sr[i2]; d = si[i2]
            x = xx[i1]
            tr -= (a * c - b * d) * x
            ti -= (a * d + b * c) * x
        end
        or[i] = tr / emax
        oi[i] = ti / emax
    end
    return nothing
end
apply_commutator!(H, input::Vec, output::Vec) = launch(H, k_commutator, input.re, input.im, output.re, output.im)

function k_current(i, n, emax, nn, nl, pot, hr, hi, xx, sr, si, or, oi)
    @inbounds begin
        tr = 0.0; ti = 0.0
        for m in Int32(0):nn[i]-Int32(1)
            i1 = m * n + Int32(i)
            i2 = nl[i1] + Int32(1)
            a = hr[i1]; b = hi[i1]; c = sr[i2]; d = si[i2]
            tr += (a * c - b * d) * xx[i1]
            ti += (a * d + b * c) * xx[i1]
        end
        or[i] = +ti
        oi[i] = -tr
    end
    return nothing
end
apply_current!(H, input::Vec, output::Vec) = launch(H, k_current, input.re, input.im, output.re, output.im)

function k_cheb01(i, s0r, s0i, s1r, s1i, sr, si, b0, b1, direction)
    @inbounds begin
        bessel_1 = b1 * direction
        sr[i] = b0 * s0r[i] + bessel_1 * s1i[i]
        si[i] = b0 * s0i[i] - bessel_1 * s1r[i]
    end
    return nothing
end
chebyshev_01!(H, s0::Vec, s1::Vec, s::Vec, b0, b1, direction) = JACC.parallel_for(range = Int(H.n),
    f = k_cheb01, args = (s0.re, s0.im, s1.re, s1.im, s.re, s.im, Float64(b0), Float64(b1), Float64(direction)),
    sync = false, shmem_size = 0)

@inline function apply_label!(sr, si, i, bessel_m, tr, ti, label)
    @inbounds if label == Int32(1)
        sr[i] += bessel_m * tr; si[i] += bessel_m * ti
    elseif label == Int32(2)
        sr[i] -= bessel_m * tr; si[i] -= bessel_m * ti
    elseif label == Int32(3)
        sr[i] += bessel_m * ti; si[i] -= bessel_m * tr
    elseif label == Int32(4)
        sr[i] -= bessel_m * ti; si[i] += bessel_m * tr
    end
end

function k_cheb2(i, n, emax, nn, nl, pot, hr, hi, xx, s0r, s0i, s1r, s1i, s2r, s2i, sr, si, bessel_m, label)
    tr, ti = hop(i, n, emax, nn, nl, pot, hr, hi, s1r, s1i)
    @inbounds begin
        tr = 2.0 * tr - s0r[i]
        ti = 2.0 * ti - s0i[i]
        apply_label!(sr, si, i, bessel_m, tr, ti, label)
        s2r[i] = tr
        s2i[i] = ti
    end
    return nothing
end
chebyshev_2!(H, s0::Vec, s1::Vec, s2::Vec, s::Vec, bessel_m, label) = launch(H, k_cheb2,
    s0.re, s0.im, s1.re, s1.im, s2.re, s2.im, s.re, s.im, Float64(bessel_m), Int32(label))

function k_cheb1x(i, s1xr, s1xi, sr, si, b1)
    @inbounds sr[i] = +b1 * s1xi[i]
    @inbounds si[i] = -b1 * s1xr[i]
    return nothing
end
chebyshev_1x!(H, input::Vec, output::Vec, b1) = JACC.parallel_for(range = Int(H.n), f = k_cheb1x,
    args = (input.re, input.im, output.re, output.im, Float64(b1)), sync = false, shmem_size = 0)

function k_cheb2x(i, n, emax, nn, nl, pot, hr, hi, xx, s0r, s0i, s0xr, s0xi, s1r, s1i, s1xr, s1xi,
                  s2r, s2i, s2xr, s2xi, sr, si, bessel_m, label)
    @inbounds begin
        tr = pot[i] * s1r[i]
        ti = pot[i] * s1i[i]
        txr = pot[i] * s1xr[i]
        txi = pot[i] * s1xi[i]
        for m in Int32(0):nn[i]-Int32(1)
            i1 = m * n + Int32(i)
            i2 = nl[i1] + Int32(1)
            a = hr[i1]; b = hi[i1]; c = s1r[i2]; d = s1i[i2]
            tr += a * c - b * d
            ti += a * d + b * c
            cx = s1xr[i2]; dx = s1xi[i2]
            txr += a * cx - b * dx
            txi += a * dx + b * cx
            x = xx[i1]
            txr -= (a * c - b * d) * x
            txi -= (a * d + b * c) * x
        end
        tr /= emax; ti /= emax
        tr = 2.0 * tr - s0r[i]
        ti = 2.0 * ti - s0i[i]
        s2r[i] = tr; s2i[i] = ti
        txr /= emax; txi /= emax
        txr = 2.0 * txr - s0xr[i]
        txi = 2.0 * txi - s0xi[i]
        s2xr[i] = txr; s2xi[i] = txi
        apply_label!(sr, si, i, bessel_m, txr, txi, label)
    end
    return nothing
end
chebyshev_2x!(H, s0, s0x, s1, s1x, s2, s2x, s, bessel_m, label) = launch(H, k_cheb2x,
    s0.re, s0.im, s0x.re, s0x.im, s1.re, s1.im, s1x.re, s1x.im, s2.re, s2.im, s2x.re, s2x.im,
    s.re, s.im, Float64(bessel_m), Int32(label))

function k_kpm(i, n, emax, nn, nl, pot, hr, hi, xx, s0r, s0i, s1r, s1i, s2r, s2i)
    tr, ti = hop(i, n, emax, nn, nl, pot, hr, hi, s1r, s1i)
    @inbounds s2r[i] = 2.0 * tr - s0r[i]
    @inbounds s2i[i] = 2.0 * ti - s0i[i]
    return nothing
end
kernel_polynomial!(H, s0::Vec, s1::Vec, s2::Vec) = launch(H, k_kpm, s0.re, s0.im, s1.re, s1.im, s2.re, s2.im)

# ---------------------------------------------------------------- sigma
function find_moments_chebyshev(m::Model, H, state_left::Vec, state_right::Vec, output::Vec)
    n = m.number_of_atoms
    grid_size = (n - 1) ÷ Int(BLOCK_SIZE) + 1
    state_0 = Vec(state_right); state_1 = Vec(n); state_2 = Vec(n)
    ip1 = Vec(grid_size * m.number_of_moments)
    inner_product_1!(state_0, n, state_left, ip1, 0)
    apply!(H, state_0, state_1)
    inner_product_1!(state_1, n, state_left, ip1, grid_size)
    for k in 2:m.number_of_moments-1
        kernel_polynomial!(H, state_0, state_1, state_2)
        inner_product_1!(state_2, n, state_left, ip1, k * grid_size)
        vswap!(state_0, state_1)
        vswap!(state_1, state_2)
    end
    inner_product_2!(ip1, n, m.number_of_moments, output)
    release(state_0, state_1, state_2, ip1)
end

function apply_damping!(m::Model, ipr, ipi)
    for k in 0:m.number_of_moments-1
        factor = 1.0 / (m.number_of_moments + 1)
        damping = (1 - k * factor) * cos_c(k * PI * factor) + sin_c(k * PI * factor) * factor / tan_c(PI * factor)
        ipr[k+1] *= damping
        ipi[k+1] *= damping
    end
end

function perform_chebyshev_summation!(m::Model, ipr, ipi, cf)
    for s1 in 1:m.number_of_energy_points
        energy_scaled = m.energy[s1] / m.energy_max
        c0 = 1.0
        c1 = energy_scaled
        temp = ipr[2] * c1
        for s2 in 3:m.number_of_moments
            c2 = 2.0 * energy_scaled * c1 - c0
            c0 = c1
            c1 = c2
            temp += ipr[s2] * c2
        end
        temp *= 2.0
        temp += ipr[1]
        temp *= 2.0 / (PI * m.volume)
        temp /= sqrt_c(1.0 - energy_scaled * energy_scaled)
        cf[s1] = temp / m.energy_max
    end
end

function evolve(m::Model, direction, time_step_scaled, H, state_in::Vec)
    n = m.number_of_atoms
    state_0 = Vec(state_in); state_1 = Vec(n); state_2 = Vec(n)
    apply!(H, state_in, state_1)
    bessel_0 = j0_c(time_step_scaled)
    bessel_1 = 2.0 * j1_c(time_step_scaled)
    chebyshev_01!(H, state_0, state_1, state_in, bessel_0, bessel_1, direction)
    for k in 2:999999
        bessel_m = jn_c(k, time_step_scaled)
        (bessel_m < 1.0e-15 && bessel_m > -1.0e-15) && break
        bessel_m *= 2.0
        mm4 = k % 4
        label = if mm4 == 0
            1
        elseif mm4 == 2
            2
        elseif (mm4 == 1 && direction == 1) || (mm4 == 3 && direction == -1)
            3
        else
            4
        end
        chebyshev_2!(H, state_0, state_1, state_2, state_in, bessel_m, label)
        vswap!(state_0, state_1)
        vswap!(state_1, state_2)
    end
    release(state_0, state_1, state_2)
end

function evolvex(m::Model, direction, time_step_scaled, H, state_in::Vec)
    n = m.number_of_atoms
    state_0 = Vec(state_in); state_0x = Vec(n)
    state_1 = Vec(n); state_1x = Vec(n)
    state_2 = Vec(n); state_2x = Vec(n)
    apply!(H, state_in, state_1)
    apply_commutator!(H, state_in, state_1x)
    bessel_1 = 2.0 * j1_c(time_step_scaled)
    chebyshev_1x!(H, state_1x, state_in, bessel_1)
    for k in 2:1000000
        bessel_m = jn_c(k, time_step_scaled)
        (bessel_m < 1.0e-15 && bessel_m > -1.0e-15) && break
        bessel_m *= 2.0
        mm4 = k % 4
        label = if mm4 == 1
            3
        elseif mm4 == 3
            4
        elseif (mm4 == 0 && direction == 1) || (mm4 == 2 && direction == -1)
            1
        else
            2
        end
        chebyshev_2x!(H, state_0, state_0x, state_1, state_1x, state_2, state_2x, state_in, bessel_m, label)
        vswap!(state_0, state_1)
        vswap!(state_1, state_2)
        vswap!(state_0x, state_1x)
        vswap!(state_1x, state_2x)
    end
    release(state_0, state_0x, state_1, state_1x, state_2, state_2x)
end

function open_out(m::Model, name)
    filename = "./" * name
    io = open(joinpath(m.out_dir, name), "a")
    println("Info: open " * filename * " for output ")
    return io
end

function write_row(io, v)
    for x in v
        @printf(io, "%g ", x)
    end
    println(io)
end

function moments_to_function!(m::Model, ip2, ipr, ipi, out)
    copy_to_host!(ipr, ipi, ip2)
    apply_damping!(m, ipr, ipi)
    perform_chebyshev_summation!(m, ipr, ipi, out)
end

function find_dos(m::Model, H, random_state::Vec, flag)
    ip2 = Vec(m.number_of_moments)
    dos = zeros(m.number_of_energy_points)
    ipr = zeros(m.number_of_moments); ipi = zeros(m.number_of_moments)
    find_moments_chebyshev(m, H, random_state, random_state, ip2)
    moments_to_function!(m, ip2, ipr, ipi, dos)
    io = open_out(m, flag == 0 ? "dos.out" : "ldos.out")
    write_row(io, dos)
    close(io)
end

function find_vac0(m::Model, H, random_state::Vec)
    ip2 = Vec(m.number_of_moments)
    ipr = zeros(m.number_of_moments); ipi = zeros(m.number_of_moments)
    vac0 = zeros(m.number_of_energy_points)
    state = Vec(m.number_of_atoms)
    apply_current!(H, random_state, state)
    find_moments_chebyshev(m, H, state, state, ip2)
    moments_to_function!(m, ip2, ipr, ipi, vac0)
    io = open_out(m, "vac0.out")
    write_row(io, vac0)
    close(io)
end

function find_vac(m::Model, H, random_state::Vec)
    state_left = Vec(random_state)
    state_left_copy = Vec(m.number_of_atoms)
    state_right = Vec(random_state)
    ip2 = Vec(m.number_of_moments)
    vac = zeros(m.number_of_energy_points)
    ipr = zeros(m.number_of_moments); ipi = zeros(m.number_of_moments)
    apply_current!(H, state_left, state_right)
    io = open_out(m, "vac.out")
    for k in 0:m.number_of_steps_correlation-1
        println("- calculating VAC step ", k)
        apply_current!(H, state_left, state_left_copy)
        find_moments_chebyshev(m, H, state_right, state_left_copy, ip2)
        moments_to_function!(m, ip2, ipr, ipi, vac)
        write_row(io, vac)
        if k < m.number_of_steps_correlation - 1
            tss = m.time_step[k+1] * m.energy_max
            evolve(m, -1, tss, H, state_left)
            evolve(m, -1, tss, H, state_right)
        end
    end
    close(io)
end

function find_msd(m::Model, H, random_state::Vec)
    state = Vec(random_state)
    state_x = Vec(random_state)
    state_copy = Vec(m.number_of_atoms)
    ip2 = Vec(m.number_of_moments)
    msd = zeros(m.number_of_energy_points)
    ipr = zeros(m.number_of_moments); ipi = zeros(m.number_of_moments)
    tss = m.time_step[1] * m.energy_max
    evolve(m, 1, tss, H, state)
    evolvex(m, 1, tss, H, state_x)
    io = open_out(m, "msd.out")
    for k in 0:m.number_of_steps_correlation-1
        println("- calculating MSD step ", k)
        find_moments_chebyshev(m, H, state_x, state_x, ip2)
        moments_to_function!(m, ip2, ipr, ipi, msd)
        write_row(io, msd)
        if k < m.number_of_steps_correlation - 1
            tss = m.time_step[k+2] * m.energy_max
            copy!(state_copy, state)
            evolvex(m, 1, tss, H, state_copy)
            evolve(m, 1, tss, H, state_x)
            vadd!(state_x, state_copy)
            evolve(m, 1, tss, H, state)
        end
    end
    close(io)
end

function find_spin_polarization(m::Model, H, random_state::Vec)
    state = Vec(random_state)
    state_sz = Vec(m.number_of_atoms)
    ip2 = Vec(m.number_of_moments)
    S = zeros(m.number_of_energy_points)
    ipr = zeros(m.number_of_moments); ipi = zeros(m.number_of_moments)
    io = open_out(m, "S.out")
    for k in 0:m.number_of_steps_correlation-1
        println("- calculating spin step ", k)
        apply_sz!(state_sz, state)
        find_moments_chebyshev(m, H, state, state_sz, ip2)
        moments_to_function!(m, ip2, ipr, ipi, S)
        write_row(io, S)
        if k < m.number_of_steps_correlation - 1
            evolve(m, 1, m.time_step[k+1] * m.energy_max, H, state)
        end
    end
    close(io)
end

# ---------------------------------------------------------------- driver
# the timed host sections end with a device-to-host copy, so wall time includes the kernels
function timed(label, f)
    t0 = time_ns()
    f()
    JACC.synchronize()
    println("- Time used for finding ", label, " = ", fmt_g((time_ns() - t0) * 1e-9), " s")
end

function lsqt(input_directory::String, out_dir::String = ".")
    m = Model(input_directory, out_dir)
    H = Hamiltonian(m)
    random_state = Vec(m.number_of_atoms)
    for i in 0:m.number_of_random_vectors-1
        println(); println(SEP); println("Started  simulation with random vector number ", i); println()
        initialize_state(m, random_state, -1)
        timed("DOS", () -> find_dos(m, H, random_state, 0))
        m.calculate_vac0 && timed("VAC0", () -> find_vac0(m, H, random_state))
        m.calculate_vac && timed("VAC", () -> find_vac(m, H, random_state))
        m.calculate_msd && timed("MSD", () -> find_msd(m, H, random_state))
        m.calculate_spin && timed("spin polarization", () -> find_spin_polarization(m, H, random_state))
        println(); println("Finished simulation with random vector number ", i); println(SEP); println()
    end
    if m.calculate_ldos
        println(); println(SEP); println("Started LDOS calculation"); println()
        timed("LDOS", () -> for orbital in m.local_orbitals
            initialize_state(m, random_state, orbital)
            find_dos(m, H, random_state, 1)
        end)
        println(); println("Finished LDOS calculation"); println(SEP); println()
    end
end

# JIT warm-up: run every path on a tiny lattice in a temporary directory
function warmup()
    dir = mktempdir()
    write(joinpath(dir, "para.in"), "model 1\nanderson_disorder 1.0\nvacancy_disorder 3\nnumber_of_moments 8\n" *
          "energy_max 5.0\ncalculate_vac0\ncalculate_vac\ncalculate_msd\ncalculate_ldos\n")
    write(joinpath(dir, "lattice.in"), "20 20 1\n1 1 0 0\n1 1 1\n1 4\n0 0 0\n4\n" *
          "-1 0 0 0 -1 0\n1 0 0 0 -1 0\n0 1 0 0 -1 0\n0 -1 0 0 -1 0\n")
    write(joinpath(dir, "energy.in"), "3\n-1.0\n0.0\n1.0\n")
    write(joinpath(dir, "time_step.in"), "2\n0.1\n0.1\n")
    write(joinpath(dir, "local_orbitals.in"), "1\n5\n")
    redirect_stdout(devnull) do
        lsqt(dir, dir)
    end
    rm(dir; recursive = true)
end

function main(args)
    println()
    println("***************************************************************")
    println("*                  Welcome to use LSQT                        *")
    println("*          (Linear Scaling Quantum Transport)                 *")
    println("*        (Author:  Zheyong Fan <brucenju@gmail.com>)          *")
    println("***************************************************************")
    println()
    if length(args) != 1
        println("Usage: src/gpuqt input.txt"); exit(1)
    end
    isfile(args[1]) || (println("Failed to open ", args[1]); exit(1))
    warmup()
    for directory in eachline(args[1])
        directory == "" && continue
        println(); println("==============================================================="); println("Run LSQT simulation for ", directory)
        println("===============================================================")
        t0 = time_ns()
        lsqt(directory)
        time_used = (time_ns() - t0) * 1e-9
        println(); println("===============================================================")
        println("Total time used for ", directory, " = ", fmt_g(time_used), " s")
        println("===============================================================")
    end
end

main(ARGS)
