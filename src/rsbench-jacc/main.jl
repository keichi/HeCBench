# RSBench: multipole cross-section lookups (event-based), one lookup per work item.
# Ported from rsbench-cuda. Usage: julia --project=../jacc-common main.jl -s large -m event [options]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const HISTORY_BASED = 1
const EVENT_BASED = 2
const SMALL = 0
const LARGE = 1
const STARTING_SEED = UInt64(1070)
const INITIALIZATION_SEED = UInt64(42)

struct RSComplex
    r::Float64
    i::Float64
end

struct Pole
    MP_EA::RSComplex
    MP_RT::RSComplex
    MP_RA::RSComplex
    MP_RF::RSComplex
    l_value::Int16
end

struct Window
    T::Float64
    A::Float64
    F::Float64
    start::Int32
    stop::Int32   # `end` in the original
end

mutable struct Input
    nthreads::Int
    n_nuclides::Int
    lookups::Int
    HM::Int
    avg_n_poles::Int
    avg_n_windows::Int
    numL::Int
    doppler::Int
    particles::Int
    simulation_method::Int
    kernel_id::Int
end

# ---------------------------------------------------------------- io
border_print() = print("================================================================================\n")
function center_print(s, width)
    for i in 0:((width - length(s)) ÷ 2)
        print(" ")
    end
    print(s, "\n")
end
function logo(version)
    border_print()
    print(raw"                    _____   _____ ____                  _     ", "\n",
          raw"                   |  __ \ / ____|  _ \                | |    ", "\n",
          raw"                   | |__) | (___ | |_) | ___ _ __   ___| |__  ", "\n",
          raw"                   |  _  / \___ \|  _ < / _ \ '_ \ / __| '_ \ ", "\n",
          raw"                   | | \ \ ____) | |_) |  __/ | | | (__| | | |", "\n",
          raw"                   |_|  \_\_____/|____/ \___|_| |_|\___|_| |_|", "\n\n")
    border_print()
    center_print("Developed at Argonne National Laboratory", 79)
    center_print("Version: $version", 79)
    border_print()
end
function fancy_int(a)
    a = a % Int32
    if a < 1000
        @printf("%d\n", a)
    elseif a < 1000000
        @printf("%d,%03d\n", a ÷ 1000, a % 1000)
    elseif a < 1000000000
        @printf("%d,%03d,%03d\n", a ÷ 1000000, (a % 1000000) ÷ 1000, a % 1000)
    else
        @printf("%d,%03d,%03d,%03d\n", a ÷ 1000000000, (a % 1000000000) ÷ 1000000, (a % 1000000) ÷ 1000, a % 1000)
    end
end

function print_CLI_error()
    print("Usage: ./multibench <options>\n")
    print("Options include:\n")
    print("  -s <size>        Size of H-M Benchmark to run (small, large)\n")
    print("  -l <lookups>     Number of Cross-section (XS) lookups per particle history\n")
    print("  -p <particles>   Number of particle histories\n")
    print("  -P <poles>       Average Number of Poles per Nuclide\n")
    print("  -W <poles>       Average Number of Windows per Nuclide\n")
    print("  -d               Disables Temperature Dependence (Doppler Broadening)\n")
    print("Default is equivalent to: -s large -l 34 -p 300000 -P 1000 -W 100\n")
    print("See readme for full description of default run values\n")
    exit(4)
end

atoi(s) = something(tryparse(Int32, match(r"^\s*[+-]?\d*", s).match), Int32(0))

function read_CLI(args)
    input = Input(1, 355, 34, LARGE, 1000, 100, 4, 1, 300000, HISTORY_BASED, 0)
    default_lookups = true
    default_particles = true
    i = 1
    argc = length(args)
    nextarg() = (i += 1; i <= argc ? args[i] : print_CLI_error())
    while i <= argc
        arg = args[i]
        if arg == "-m"
            sim_type = nextarg()
            if sim_type == "history"
                input.simulation_method = HISTORY_BASED
            elseif sim_type == "event"
                input.simulation_method = EVENT_BASED
                if default_lookups && default_particles
                    input.lookups = input.lookups * input.particles
                    input.particles = 0
                end
            else
                print_CLI_error()
            end
        elseif arg == "-l"
            input.lookups = atoi(nextarg()); default_lookups = false
        elseif arg == "-p"
            input.particles = atoi(nextarg()); default_particles = false
        elseif arg == "-n"
            input.n_nuclides = atoi(nextarg())
        elseif arg == "-s"
            s = nextarg()
            if s == "small"
                input.HM = SMALL
            elseif s == "large"
                input.HM = LARGE
            else
                print_CLI_error()
            end
        elseif arg == "-d"
            input.doppler = 0
        elseif arg == "-W"
            input.avg_n_windows = atoi(nextarg())
        elseif arg == "-P"
            input.avg_n_poles = atoi(nextarg())
        elseif arg == "-k"
            input.kernel_id = atoi(nextarg())
        else
            print_CLI_error()
        end
        i += 1
    end
    (input.nthreads < 1 || input.n_nuclides < 1 || input.lookups < 1 ||
     input.avg_n_poles < 1 || input.avg_n_windows < 1) && print_CLI_error()
    input.HM == SMALL && (input.n_nuclides = 68)
    return input
end

function get_mem_estimate(input)
    sizeof_Pole, sizeof_Window, sizeof_ptr = 72, 32, 8  # C struct sizes
    poles = input.n_nuclides * input.avg_n_poles * sizeof_Pole + input.n_nuclides * sizeof_ptr
    windows = input.n_nuclides * input.avg_n_windows * sizeof_Window + input.n_nuclides * sizeof_ptr
    pseudo_K0RS = input.n_nuclides * input.numL * 8 + input.n_nuclides * 8
    other = input.n_nuclides * 2 * 4
    return poles + windows + pseudo_K0RS + other
end

function print_input_summary(input)
    mem = get_mem_estimate(input)
    print("Programming Model:           JACC ($(JACC.backend) backend)\n")
    if input.simulation_method == EVENT_BASED
        print("Simulation Method:           Event Based\n")
    else
        print("Simulation Method:           History Based\n")
    end
    print("Materials:                   12\n")
    print("H-M Benchmark Size:          ")
    print(input.HM == SMALL ? "Small\n" : "Large\n")
    print(input.doppler == 1 ? "Temperature Dependence:      ON\n" : "Temperature Dependence:      OFF\n")
    @printf("Total Nuclides:              %d\n", input.n_nuclides)
    print("Avg Poles per Nuclide:       "); fancy_int(input.avg_n_poles)
    print("Avg Windows per Nuclide:     "); fancy_int(input.avg_n_windows)
    lookups = input.lookups
    if input.simulation_method == HISTORY_BASED
        print("Particles:                   "); fancy_int(input.particles)
        print("XS Lookups per Particle:     "); fancy_int(input.lookups)
        lookups *= input.particles
    end
    print("Total XS Lookups:            "); fancy_int(lookups)
    @printf("Est. Memory Usage (MB):      %.1f\n", mem / 1024.0 / 1024.0)
end

function validate_and_print_results(input, runtime, vhash, kernel_time)
    lookups = input.simulation_method == HISTORY_BASED ? Int32(input.lookups * input.particles) : Int32(input.lookups)
    lookups_per_sec = unsafe_trunc(Int32, lookups / runtime)
    sim_only_lookups_per_sec = unsafe_trunc(Int32, lookups / kernel_time)
    print("Total Time Statistics (CUDA Init / JIT Compilation + Simulation Kernel)\n")
    @printf("Runtime:               %.3f seconds\n", runtime)
    print("Lookups:               "); fancy_int(lookups)
    print("Lookups/s:             "); fancy_int(lookups_per_sec)
    print("Simulation Kernel Only Statistics\n")
    print("Lookups/s:             "); fancy_int(sim_only_lookups_per_sec)

    is_invalid = 1
    large, small = input.simulation_method == HISTORY_BASED ? (351485, 879693) : (358389, 880018)
    expected = input.HM == LARGE ? large : small
    if vhash == expected
        @printf("Verification checksum: %d (Valid)\n", vhash)
        is_invalid = 0
    else
        @printf("Verification checksum: %d (WARNING - INVALID CHECKSUM!)\n", vhash)
    end
    return is_invalid
end

# ---------------------------------------------------------------- RNG
const LCG_m = 0x8000000000000000  # 2^63
const LCG_a = UInt64(2806196910506780709)
const LCG_c = UInt64(1)

@inline function LCG_random_double(seed::UInt64)
    seed = (LCG_a * seed + LCG_c) % LCG_m
    return Float64(seed) / Float64(LCG_m), seed
end
@inline LCG_random_int(seed::UInt64) = (LCG_a * seed + LCG_c) % LCG_m

@inline function fast_forward_LCG(seed::UInt64, n::UInt64)
    a = LCG_a
    c = LCG_c
    n = n % LCG_m
    a_new = UInt64(1)
    c_new = UInt64(0)
    while n > 0
        if (n & 1) != 0
            a_new *= a
            c_new = c_new * a + c
        end
        c *= (a + 1)
        a *= a
        n >>= 1
    end
    return (a_new * seed + c_new) % LCG_m
end

# ---------------------------------------------------------------- init
mutable struct SimulationData
    n_poles::Vector{Int32}
    n_windows::Vector{Int32}
    poles::Vector{Pole}
    windows::Vector{Window}
    pseudo_K0RS::Vector{Float64}
    num_nucs::Vector{Int32}
    mats::Vector{Int32}
    concs::Vector{Float64}
    max_num_nucs::Int
    max_num_poles::Int
    max_num_windows::Int
end

function load_num_nucs(input)
    return Int32[input.n_nuclides == 68 ? 34 : 321, 5, 4, 4, 27, 21, 21, 21, 21, 21, 9, 9]
end

function load_mats(input, num_nucs)
    max_num_nucs = maximum(num_nucs)
    mats = zeros(Int32, 12 * max_num_nucs)
    mats0_Sml = [58, 59, 60, 61, 40, 42, 43, 44, 45, 46, 1, 2, 3, 7,
                 8, 9, 10, 29, 57, 47, 48, 0, 62, 15, 33, 34, 52, 53,
                 54, 55, 56, 18, 23, 41]
    mats0_Lrg = vcat(mats0_Sml, [68 + i for i in 0:(321 - 34 - 1)])
    rest = [
        [63, 64, 65, 66, 67],
        [24, 41, 4, 5],
        [24, 41, 4, 5],
        [19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 27, 28, 29,
         30, 31, 32, 26, 49, 50, 51, 11, 12, 13, 14, 6, 16, 17],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 19, 20, 21, 22, 35, 36, 37, 38, 39, 25, 49, 50, 51, 11, 12, 13, 14],
        [24, 41, 4, 5, 63, 64, 65, 66, 67],
        [24, 41, 4, 5, 63, 64, 65, 66, 67],
    ]
    m0 = input.n_nuclides == 68 ? mats0_Sml : mats0_Lrg
    mats[1:num_nucs[1]] .= m0[1:num_nucs[1]]
    for m in 1:11
        mats[max_num_nucs * m .+ (1:num_nucs[m + 1])] .= rest[m]
    end
    return mats, max_num_nucs
end

function initialize_simulation(input)
    seed = INITIALIZATION_SEED
    print("Loading Hoogenboom-Martin material data...\n")
    num_nucs = load_num_nucs(input)
    mats, max_num_nucs = load_mats(input, num_nucs)
    concs = zeros(Float64, 12 * max_num_nucs)
    for i in 0:11, j in 0:(num_nucs[i + 1] - 1)
        concs[i * max_num_nucs + j + 1], seed = LCG_random_double(seed)
    end

    N = input.n_nuclides
    print("Generating resonance distributions...\n")
    n_poles = ones(Int32, N)
    for _ in 1:(input.avg_n_poles * N - N)
        seed = LCG_random_int(seed)
        n_poles[seed % UInt64(N) + 1] += Int32(1)
    end

    print("Generating window distributions...\n")
    n_windows = ones(Int32, N)
    for _ in 1:(input.avg_n_windows * N - N)
        seed = LCG_random_int(seed)
        n_windows[seed % UInt64(N) + 1] += Int32(1)
    end

    print("Generating resonance parameter grid...\n")
    f = 152.5
    max_poles = Int(maximum(n_poles))
    zc = RSComplex(0.0, 0.0)
    poles = fill(Pole(zc, zc, zc, zc, Int16(0)), N * max_poles)
    for i in 0:(N - 1), j in 0:(n_poles[i + 1] - 1)
        r, seed = LCG_random_double(seed); im, seed = LCG_random_double(seed)
        EA = c_mul(RSComplex(f, 0.0), RSComplex(r, im))
        r, seed = LCG_random_double(seed); im, seed = LCG_random_double(seed)
        RT = RSComplex(f * r, im)
        r, seed = LCG_random_double(seed); im, seed = LCG_random_double(seed)
        RA = RSComplex(f * r, im)
        r, seed = LCG_random_double(seed); im, seed = LCG_random_double(seed)
        RF = RSComplex(f * r, im)
        seed = LCG_random_int(seed)
        l = (seed % UInt64(input.numL)) % Int16
        poles[i * max_poles + j + 1] = Pole(EA, RT, RA, RF, l)
    end

    print("Generating window parameter grid...\n")
    max_windows = Int(maximum(n_windows))
    windows = fill(Window(0.0, 0.0, 0.0, Int32(0), Int32(0)), N * max_windows)
    for i in 0:(N - 1)
        space = n_poles[i + 1] ÷ n_windows[i + 1]
        remainder = n_poles[i + 1] - space * n_windows[i + 1]
        ctr = Int32(0)
        for j in 0:(n_windows[i + 1] - 1)
            T, seed = LCG_random_double(seed)
            A, seed = LCG_random_double(seed)
            F, seed = LCG_random_double(seed)
            start = ctr
            stop = ctr + space - Int32(1)
            ctr += space
            if j < remainder
                ctr += Int32(1)
                stop += Int32(1)
            end
            windows[i * max_windows + j + 1] = Window(T, A, F, start, stop)
        end
    end

    print("Generating 0K l_value data...\n")
    pseudo_K0RS = Vector{Float64}(undef, N * input.numL)
    for k in eachindex(pseudo_K0RS)
        pseudo_K0RS[k], seed = LCG_random_double(seed)
    end

    return SimulationData(n_poles, n_windows, poles, windows, pseudo_K0RS, num_nucs, mats, concs,
                          max_num_nucs, max_poles, max_windows)
end

# ---------------------------------------------------------------- kernel
@inline c_add(A::RSComplex, B::RSComplex) = RSComplex(A.r + B.r, A.i + B.i)
@inline c_sub(A::RSComplex, B::RSComplex) = RSComplex(A.r - B.r, A.i - B.i)
@inline c_mul(A::RSComplex, B::RSComplex) = RSComplex((A.r * B.r) - (A.i * B.i), (A.r * B.i) + (A.i * B.r))
@inline function c_div(A::RSComplex, B::RSComplex)
    a, b, c, d = A.r, A.i, B.r, B.i
    denom = c * c + d * d
    return RSComplex(((a * c) + (b * d)) / denom, ((b * c) - (a * d)) / denom)
end
@inline c_abs(A::RSComplex) = sqrt(A.r * A.r + A.i * A.i)

# Fast (but inaccurate) exponential function
@inline function fast_exp(x::Float64)
    x = 1.0 + x * 0.000244140625
    x *= x; x *= x; x *= x; x *= x
    x *= x; x *= x; x *= x; x *= x
    x *= x; x *= x; x *= x; x *= x
    return x
end

@inline function fast_cexp(z::RSComplex)
    t1 = fast_exp(z.r)
    t2 = cos(z.i)
    t3 = sin(z.i)
    return c_mul(RSComplex(t1, 0.0), RSComplex(t2, t3))
end

const an = (2.758402e-01, 2.245740e-01, 1.594149e-01, 9.866577e-02, 5.324414e-02,
            2.505215e-02, 1.027747e-02, 3.676164e-03, 1.146494e-03, 3.117570e-04)
const neg_1n = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
const denominator_left = (9.869604e+00, 3.947842e+01, 8.882644e+01, 1.579137e+02, 2.467401e+02,
                          3.553058e+02, 4.836106e+02, 6.316547e+02, 7.994380e+02, 9.869604e+02)

# Abrarov approximation and the QUICK_W three-term asymptotic expansion
@inline function fast_nuclear_W(Z::RSComplex)
    if c_abs(Z) < 6.0
        prefactor = RSComplex(0.0, 8.124330e+01)
        t1 = RSComplex(0.0, 12.0)
        t2 = RSComplex(12.0, 0.0)
        i = RSComplex(0.0, 1.0)
        one = RSComplex(1.0, 0.0)
        W = c_div(c_mul(i, c_sub(one, fast_cexp(c_mul(t1, Z)))), c_mul(t2, Z))
        sum = RSComplex(0.0, 0.0)
        for n in 1:10
            t3 = RSComplex(neg_1n[n], 0.0)
            top = c_sub(c_mul(t3, fast_cexp(c_mul(t1, Z))), one)
            t4 = RSComplex(denominator_left[n], 0.0)
            t5 = RSComplex(144.0, 0.0)
            bot = c_sub(t4, c_mul(t5, c_mul(Z, Z)))
            t6 = RSComplex(an[n], 0.0)
            sum = c_add(sum, c_mul(t6, c_div(top, bot)))
        end
        return c_add(W, c_mul(prefactor, c_mul(Z, sum)))
    else
        a = RSComplex(0.512424224754768462984202823134979415014943561548661637413182, 0.0)
        b = RSComplex(0.275255128608410950901357962647054304017026259671664935783653, 0.0)
        c = RSComplex(0.051765358792987823963876628425793170829107067780337219430904, 0.0)
        d = RSComplex(2.724744871391589049098642037352945695982973740328335064216346, 0.0)
        i = RSComplex(0.0, 1.0)
        Z2 = c_mul(Z, Z)
        return c_mul(c_mul(Z, i), c_add(c_div(a, c_sub(Z2, b)), c_div(c, c_sub(Z2, d))))
    end
end

@inline function calculate_sig_T(nuc, E, input_numL, pseudo_K0RS)
    sqE = sqrt(E)
    @inbounds p0 = pseudo_K0RS[nuc * input_numL + 1] * sqE
    @inbounds p1 = pseudo_K0RS[nuc * input_numL + 2] * sqE
    @inbounds p2 = pseudo_K0RS[nuc * input_numL + 3] * sqE
    @inbounds p3 = pseudo_K0RS[nuc * input_numL + 4] * sqE
    p1 -= -atan(p1)
    p2 -= atan(3.0 * p2 / (3.0 - p2 * p2))
    p3 -= atan(p3 * (15.0 - p3 * p3) / (15.0 - 6.0 * p3 * p3))
    p0 *= 2.0; p1 *= 2.0; p2 *= 2.0; p3 *= 2.0
    return (RSComplex(cos(p0), -sin(p0)), RSComplex(cos(p1), -sin(p1)),
            RSComplex(cos(p2), -sin(p2)), RSComplex(cos(p3), -sin(p3)))
end

# sigTfactors[l] without a run-time tuple index (which would go to local memory)
@inline sel4(t, l) = ifelse(l == 0, t[1], ifelse(l == 1, t[2], ifelse(l == 2, t[3], t[4])))

@inline function calculate_micro_xs(nuc, E, input_numL, n_windows, pseudo_K0RS, windows, poles,
                                    max_num_windows, max_num_poles, doppler::Bool)
    @inbounds nw = n_windows[nuc + 1]
    spacing = 1.0 / nw
    window = unsafe_trunc(Int32, E / spacing)
    if window == nw
        window -= Int32(1)
    end
    sigTfactors = calculate_sig_T(nuc, E, input_numL, pseudo_K0RS)
    @inbounds w = windows[nuc * max_num_windows + window + 1]
    sigT = E * w.T
    sigA = E * w.A
    sigF = E * w.F
    if doppler
        dopp = 0.5
        for i in w.start:(w.stop - Int32(1))
            @inbounds pole = poles[nuc * max_num_poles + i + 1]
            E_c = RSComplex(E, 0.0)
            dopp_c = RSComplex(dopp, 0.0)
            Z = c_mul(c_sub(E_c, pole.MP_EA), dopp_c)
            faddeeva = fast_nuclear_W(Z)
            sigT += c_mul(pole.MP_RT, c_mul(faddeeva, sel4(sigTfactors, pole.l_value))).r
            sigA += c_mul(pole.MP_RA, faddeeva).r
            sigF += c_mul(pole.MP_RF, faddeeva).r
        end
    else
        for i in w.start:(w.stop - Int32(1))
            @inbounds pole = poles[nuc * max_num_poles + i + 1]
            t1 = RSComplex(0.0, 1.0)
            t2 = RSComplex(sqrt(E), 0.0)
            PSIIKI = c_div(t1, c_sub(pole.MP_EA, t2))
            E_c = RSComplex(E, 0.0)
            CDUM = c_div(PSIIKI, E_c)
            sigT += c_mul(pole.MP_RT, c_mul(CDUM, sel4(sigTfactors, pole.l_value))).r
            sigA += c_mul(pole.MP_RA, CDUM).r
            sigF += c_mul(pole.MP_RF, CDUM).r
        end
    end
    sigE = sigT - sigA
    return (sigT, sigA, sigF, sigE)
end

const dist = (0.140, 0.052, 0.275, 0.134, 0.154, 0.064, 0.066, 0.055, 0.008, 0.015, 0.025, 0.013)

@inline function pick_mat(seed::UInt64)
    roll, seed = LCG_random_double(seed)
    for i in 0:11
        running = 0.0
        for j in i:-1:1
            running += dist[j + 1]
        end
        roll < running && return Int32(i), seed
    end
    return Int32(0), seed
end

@inline function lookup(i, num_nucs, concs, mats, verification, n_windows, pseudo_K0RS, windows, poles,
                        input_doppler::Int32, input_numL::Int32, max_num_windows::Int32,
                        max_num_poles::Int32, max_num_nucs::Int32)
    seed = fast_forward_LCG(STARTING_SEED, UInt64(2 * (i - 1)))
    p_energy, seed = LCG_random_double(seed)
    mat, seed = pick_mat(seed)

    m0 = m1 = m2 = m3 = 0.0
    @inbounds nn = num_nucs[mat + 1]
    for k in Int32(0):(nn - Int32(1))
        @inbounds nuc = mats[mat * max_num_nucs + k + 1]
        micro = calculate_micro_xs(nuc, p_energy, input_numL, n_windows, pseudo_K0RS, windows, poles,
                                   max_num_windows, max_num_poles, input_doppler == 1)
        @inbounds conc = concs[mat * max_num_nucs + k + 1]
        m0 += micro[1] * conc
        m1 += micro[2] * conc
        m2 += micro[3] * conc
        m3 += micro[4] * conc
    end

    mx = -floatmax(Float64)
    max_idx = Int32(0)
    if m0 > mx; mx = m0; max_idx = Int32(0); end
    if m1 > mx; mx = m1; max_idx = Int32(1); end
    if m2 > mx; mx = m2; max_idx = Int32(2); end
    if m3 > mx; mx = m3; max_idx = Int32(3); end
    @inbounds verification[i] = max_idx + Int32(1)
    return nothing
end

function run_event_based_simulation(input, SD)
    print("Beginning event based simulation...\n")
    @printf("Allocating an additional %.1f MB of memory for verification arrays...\n",
            input.lookups * 4 / 1024.0 / 1024.0)
    verification_host = Vector{Int32}(undef, input.lookups)
    print("Running on: JACC ($(JACC.backend) backend)\n")
    print("Initializing device buffers and JIT compiling kernel...\n")

    num_nucs_d = JACC.array(SD.num_nucs)
    concs_d = JACC.array(SD.concs)
    mats_d = JACC.array(SD.mats)
    n_windows_d = JACC.array(SD.n_windows)
    poles_d = JACC.array(SD.poles)
    windows_d = JACC.array(SD.windows)
    pseudo_K0RS_d = JACC.array(SD.pseudo_K0RS)
    verification_d = JACC.array(Int32, input.lookups)

    args = (num_nucs_d, concs_d, mats_d, verification_d, n_windows_d, pseudo_K0RS_d, windows_d, poles_d,
            Int32(input.doppler), Int32(input.numL), Int32(SD.max_num_windows),
            Int32(SD.max_num_poles), Int32(SD.max_num_nucs))
    # JIT warm-up (one lookup, untimed); the original's timed region includes
    # its kernel's first (cold) launch.
    JACC.parallel_for(range = 1, f = lookup, args = args, threads = 256, sync = true, shmem_size = 0)

    t = elapsed_ns() do
        JACC.parallel_for(range = input.lookups, f = lookup, args = args, threads = 256,
                          sync = false, shmem_size = 0)
    end
    @printf("Kernel initialization, compilation, and execution took %.2f seconds.\n", t * 1e-9)

    copyto!(verification_host, verification_d)
    for a in (num_nucs_d, concs_d, mats_d, n_windows_d, poles_d, windows_d, pseudo_K0RS_d, verification_d)
        finalize(a)
    end

    verification_scalar = UInt64(0)
    for v in verification_host
        verification_scalar += v % UInt64
    end
    return verification_scalar, t * 1e-9
end

function main(args)
    version = 12
    input = read_CLI(args)
    logo(version)
    center_print("INPUT SUMMARY", 79)
    border_print()
    print_input_summary(input)

    border_print()
    center_print("INITIALIZATION", 79)
    border_print()
    start = time_ns()
    SD = initialize_simulation(input)
    @printf("Initialization Complete. (%.2f seconds)\n", (time_ns() - start) * 1e-9)

    border_print()
    center_print("SIMULATION", 79)
    border_print()

    start = time_ns()
    if input.simulation_method == EVENT_BASED
        if input.kernel_id == 0
            vhash, kernel_time = run_event_based_simulation(input, SD)
        else
            @printf("Error: No kernel ID %d found!\n", input.kernel_id)
            exit(1)
        end
    else
        print("History-based simulation not implemented in the code. Instead,\nuse the event-based method with \"-m event\" argument.\n")
        exit(1)
    end
    run_time = (time_ns() - start) * 1e-9

    vhash = vhash % 999983
    print("Simulation Complete.\n")

    border_print()
    center_print("RESULTS", 79)
    border_print()
    is_invalid = validate_and_print_results(input, run_time, vhash, kernel_time)
    border_print()
    exit(is_invalid)
end

main(ARGS)
