# sosfil: second-order-section (biquad cascade) filtering of digital signals, pipelined
# with one work item per section. Ported from sosfil-omp (checked against sosfil-cuda).
# Usage: main.jl <repeat>
# Section tx passes its output to section tx+1 through a per-block buffer between
# barriers, as the original's shared s_out: JACC.shared + JACC.sync_workgroup with
# 64-item workgroups (one per signal). Per-section state (zi, sos) is in registers.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_THREADS = 256
const THREADS = 64
const sos_width = 6  # https://www.mathworks.com/help/signal/ref/sosfilt.html

@inline function sosfilt_kernel(i, n_signals::Int32, n_samples::Int32, n_sections::Int32,
                                zi_width::Int32, sos, zi, x_in, s_out_init)
    s_out = shared_inline(s_out_init)  # zeros: "Reset shared memory", then a barrier
    t = (i - 1) % Int32
    tx = t % Int32(THREADS)
    ty = t ÷ Int32(THREADS)
    o = Int32(1)
    @inbounds begin
        zb = ty * n_sections * zi_width + tx * zi_width
        z0 = zi[zb + o]
        z1 = zi[zb + Int32(2)]
        sb = tx * Int32(sos_width)
        s0 = sos[sb + o]; s1 = sos[sb + Int32(2)]; s2 = sos[sb + Int32(3)]
        s4 = sos[sb + Int32(5)]; s5 = sos[sb + Int32(6)]
    end
    load_size = n_sections - o
    unload_size = n_samples - load_size
    xb = ty * n_samples + o
    temp = zero(z0)

    if ty < n_signals
        # Loading phase
        for n in Int32(0):load_size-o
            x_n = tx == 0 ? (@inbounds x_in[xb + n]) : (@inbounds s_out[tx])
            # Use direct II transposed structure
            temp = s0 * x_n + z0
            z0 = s1 * x_n - s4 * temp + z1
            z1 = s2 * x_n - s5 * temp
            JACC.sync_workgroup()
            @inbounds s_out[tx + o] = temp
            JACC.sync_workgroup()
        end

        # Processing phase
        for n in load_size:n_samples-o
            x_n = tx == 0 ? (@inbounds x_in[xb + n]) : (@inbounds s_out[tx])
            temp = s0 * x_n + z0
            z0 = s1 * x_n - s4 * temp + z1
            z1 = s2 * x_n - s5 * temp
            JACC.sync_workgroup()
            if tx < load_size
                @inbounds s_out[tx + o] = temp
            else
                @inbounds x_in[xb + n - load_size] = temp
            end
            JACC.sync_workgroup()
        end

        # Unloading phase
        for n in Int32(0):n_sections-o
            # retire threads that are less than n
            if tx > n
                x_n = @inbounds s_out[tx]
                temp = s0 * x_n + z0
                z0 = s1 * x_n - s4 * temp + z1
                z1 = s2 * x_n - s5 * temp
            end
            JACC.sync_workgroup()
            if tx > n
                if tx < load_size
                    @inbounds s_out[tx + o] = temp
                else
                    @inbounds x_in[xb + n + unload_size] = temp
                end
            end
            JACC.sync_workgroup()
        end
    end
    return nothing
end

# reference.h, serial per signal; signals are independent, so they run on threads
function reference!(n_signals, n_samples, n_sections, zi_width, sos::Vector{T}, zi, x_in) where {T}
    Threads.@threads for ty in 0:n_signals-1
        reference_signal!(ty, n_samples, n_sections, zi_width, sos, zi, x_in)
    end
end

function reference_signal!(ty, n_samples, n_sections, zi_width, sos::Vector{T}, zi, x_in) where {T}
    s_out = zeros(T, n_sections)
    s_zi = zeros(T, n_sections * zi_width)
    s_sos = zeros(T, n_sections * sos_width)
    for tx in 0:n_sections-1, i in 0:zi_width-1
        s_zi[tx * zi_width + i + 1] = zi[ty * n_sections * zi_width + tx * zi_width + i + 1]
    end
    for tx in 0:n_sections-1, i in 0:sos_width-1
        s_sos[tx * sos_width + i + 1] = sos[tx * sos_width + i + 1]
    end
    load_size = n_sections - 1
    unload_size = n_samples - load_size
    x_n = zeros(T, n_sections)

    @inline function step(tx)
        temp = s_sos[tx * sos_width + 1] * x_n[tx + 1] + s_zi[tx * zi_width + 1]
        s_zi[tx * zi_width + 1] = s_sos[tx * sos_width + 2] * x_n[tx + 1] -
                                  s_sos[tx * sos_width + 5] * temp + s_zi[tx * zi_width + 2]
        s_zi[tx * zi_width + 2] = s_sos[tx * sos_width + 3] * x_n[tx + 1] - s_sos[tx * sos_width + 6] * temp
        return temp
    end

    @inbounds begin
        # Loading phase
        for n in 0:load_size-1
            for tx in 0:n_sections-1
                x_n[tx + 1] = tx == 0 ? x_in[ty * n_samples + n + 1] : s_out[tx]
            end
            for tx in 0:n_sections-1
                s_out[tx + 1] = step(tx)
            end
        end
        # Processing phase
        for n in load_size:n_samples-1
            for tx in 0:n_sections-1
                x_n[tx + 1] = tx == 0 ? x_in[ty * n_samples + n + 1] : s_out[tx]
            end
            for tx in 0:n_sections-1
                temp = step(tx)
                if tx < load_size
                    s_out[tx + 1] = temp
                else
                    x_in[ty * n_samples + (n - load_size) + 1] = temp
                end
            end
        end
        # Unloading phase
        for n in 0:n_sections-1
            for tx in n+1:n_sections-1
                x_n[tx + 1] = s_out[tx]
            end
            for tx in n+1:n_sections-1
                temp = step(tx)
                if tx < load_size
                    s_out[tx + 1] = temp
                else
                    x_in[ty * n_samples + (n + unload_size) + 1] = temp
                end
            end
        end
    end
    return nothing
end

function compare_results(cpu::Vector{T}, gpu, size, atol::T, rtol::T) where {T}
    for i in 1:size
        diff = abs(cpu[i] - gpu[i])
        tol = atol + rtol * abs(cpu[i])
        if diff > tol
            @printf("Mismatch at index %d: CPU=%e GPU=%e diff=%e tol=%e\n", i - 1, cpu[i], gpu[i], diff, tol)
            return false
        end
    end
    return true
end

libm_sin(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)

function filtering(::Type{T}, repeat, n_signals, n_samples, n_sections, zi_width) where {T}
    # the number of second-order sections must be less than max threads per block
    @assert MAX_THREADS >= n_sections
    # The number of samples must be greater than or equal to the number of sections
    @assert n_samples >= n_sections
    # srand(2) in the original; rand() is never called

    sos_size = n_sections * sos_width
    sos = ones(T, sos_size)  # for test
    d_sos = JACC.array(sos)
    z_size = n_sections * n_signals * zi_width
    zi = ones(T, z_size)  # for test
    d_zi = JACC.array(zi)

    x_size = n_signals * n_samples
    x = Vector{T}(undef, x_size)
    for i in 0:n_signals-1, j in 0:n_samples-1
        x[i * n_samples + j + 1] = T(libm_sin(2 * 3.14 * (i + 1 + j)))
    end
    x_ref = copy(x)
    d_x = JACC.array(x)
    s_out_init = JACC.zeros(T, n_sections)

    launch() = JACC.parallel_for(range = n_signals * THREADS, f = sosfilt_kernel,
                                 args = (Int32(n_signals), Int32(n_samples), Int32(n_sections),
                                         Int32(zi_width), d_sos, d_zi, d_x, s_out_init),
                                 sync = false, threads = THREADS, shmem_size = n_sections * sizeof(T))

    # warmup and validate
    for n in 1:30
        launch()
        reference!(n_signals, n_samples, n_sections, zi_width, sos, zi, x_ref)
    end
    copyto!(x, d_x)
    ok = compare_results(x_ref, x, n_signals * n_samples, T(1e-4), T(1e-4))
    println(ok ? "PASS" : "FAIL")

    nrep = Ref(0)
    work = () -> for _ in 1:nrep[]
        launch()
    end
    elapsed_ns(work)  # compile the timed closure (no launches)
    nrep[] = repeat
    t = elapsed_ns(work)
    @printf("Average kernel execution time %f (s)\n", t * 1e-9 / repeat)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])
    numSections = THREADS
    # DEBUG build: numSignals = 2, numSamples = THREADS+1 (env DEBUG=yes)
    debug = get(ENV, "DEBUG", "") == "yes"
    numSignals = debug ? 2 : 8
    numSamples = debug ? THREADS + 1 : 1000000
    zi_width = 2

    println("Single-precision second-order-section filtering of digital signals")
    filtering(Float32, repeat, numSignals, numSamples, numSections, zi_width)
    println("Double-precision second-order-section filtering of digital signals")
    filtering(Float64, repeat, numSignals, numSamples, numSections, zi_width)
end

main(ARGS)
