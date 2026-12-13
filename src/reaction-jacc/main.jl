# reaction: Gray-Scott reaction-diffusion on a 128^3 grid (zero-flux boundaries).
# Ported from reaction-omp / reaction-cuda. Usage: main.jl <timesteps>
# The CUDA derivative kernels stage pencils in shared memory only as a cache:
# here each work item reads its neighbours from global memory.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# std::uniform_real_distribution<double>(0, 1) with std::mt19937 (two draws)
function uniform_double(g::MT19937)
    sum = Float64(g())
    sum += Float64(g()) * 4294967296.0
    u = sum / 18446744073709551616.0
    u >= 1.0 && (u = prevfloat(1.0))
    return u
end

function build_input_central_cube!(a, b, mx, my, mz, a0, b0, ca, cb, delta)
    rng = MT19937(123)
    ud() = Float32(uniform_double(rng))
    for i in eachindex(a)
        a[i] = a0 + ud() * delta
        b[i] = b0 + ud() * delta
    end
    cbsz = 5
    for z in mz÷2-cbsz:mz÷2+cbsz-1, y in my÷2-cbsz:my÷2+cbsz-1, x in mx÷2-cbsz:mx÷2+cbsz-1
        a[z*mx*my+y*mx+x+1] = ca + ud() * delta
        b[z*mx*my+y*mx+x+1] = cb + ud() * delta
    end
end

# second derivative along the axis with stride `s` and extent `m`;
# `c` is the cell's coordinate along that axis (0-based)
@inline function d2_zeroflux(g, f, c::Int32, s::Int32, m::Int32)
    @inbounds if c == Int32(0)
        return f[g+s] - f[g]
    elseif c == m - Int32(1)
        return f[g-s] - f[g]
    else
        return f[g+s] - 2.0f0 * f[g] + f[g-s]
    end
end

@inline function derivative_x2_zeroflux(i, f, df, mx::Int32)
    g = i % Int32
    x = (g - Int32(1)) % mx
    @inbounds df[g] = d2_zeroflux(g, f, x, Int32(1), mx)
    return nothing
end

@inline function derivative_y2_zeroflux(i, f, df, mx::Int32, my::Int32)
    g = i % Int32
    y = ((g - Int32(1)) ÷ mx) % my
    @inbounds df[g] = d2_zeroflux(g, f, y, mx, my)
    return nothing
end

@inline function derivative_z2_zeroflux(i, f, df, mx::Int32, my::Int32, mz::Int32)
    g = i % Int32
    z = (g - Int32(1)) ÷ (mx * my)
    @inbounds df[g] = d2_zeroflux(g, f, z, mx * my, mz)
    return nothing
end

@inline function construct_laplacian(i, df, dfx, dfy, dfz, d_diffcon)
    @inbounds df[i] = d_diffcon * (dfx[i] + dfy[i] + dfz[i])
    return nothing
end

@inline function reaction_gray_scott(i, fx, fy, drx, dry, d_c1, d_c2)
    @inbounds begin
        r = fx[i] * fy[i] * fy[i]
        drx[i] = -r + d_c1 * (1.0f0 - fx[i])
        dry[i] = r - (d_c1 + d_c2) * fy[i]
    end
    return nothing
end

@inline function update(i, x, y, ddx, ddy, drx, dry, d_dt)
    @inbounds begin
        x[i] += (ddx[i] + drx[i]) * d_dt
        y[i] += (ddy[i] + dry[i]) * d_dt
    end
    return nothing
end

function laplacian!(d, f, dx2, dy2, dz2, mx, my, mz, n, diffcon)
    JACC.parallel_for(range = n, f = derivative_x2_zeroflux, args = (f, dx2, mx), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = derivative_y2_zeroflux, args = (f, dy2, mx, my), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = derivative_z2_zeroflux, args = (f, dz2, mx, my, mz), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = construct_laplacian, args = (d, dx2, dy2, dz2, diffcon), sync = false, shmem_size = 0)
end

function step!(d_a, d_b, dx2, dy2, dz2, ra, rb, da, db, mx, my, mz, n, diffcon_a, diffcon_b, c1, c2, dt)
    laplacian!(da, d_a, dx2, dy2, dz2, mx, my, mz, n, diffcon_a)
    laplacian!(db, d_b, dx2, dy2, dz2, mx, my, mz, n, diffcon_b)
    JACC.parallel_for(range = n, f = reaction_gray_scott, args = (d_a, d_b, ra, rb, c1, c2), sync = false, shmem_size = 0)
    JACC.parallel_for(range = n, f = update, args = (d_a, d_b, da, db, ra, rb, dt), sync = false, shmem_size = 0)
end

function stats(a, b)
    minA = 100.0f0; minB = 100.0f0; maxA = 0.0f0; maxB = 0.0f0
    for i in eachindex(a)
        minA = a[i] < minA ? a[i] : minA  # std::min keeps the first on ties/NaN
        minB = b[i] < minB ? b[i] : minB
    end
    for i in eachindex(a)
        maxA = maxA < a[i] ? a[i] : maxA
        maxB = maxB < b[i] ? b[i] : maxB
    end
    @printf("  Components A | B \n")
    @printf("  Min = %12.6f | %12.6f\n", minA, minB)
    @printf("  Max = %12.6f | %12.6f\n", maxA, maxB)
end

function main(args)
    if length(args) != 1
        @printf("Usage: main.jl <timesteps>\n")
        exit(1)
    end
    timesteps = parse(Int, args[1])

    mx = my = mz = 128
    ncells = mx * my * mz

    # double literals assigned to float, as in the original
    Da = Float32(0.16); Db = Float32(0.08); dt = Float32(0.25); dx = Float32(0.5)
    c1 = Float32(0.0392); c2 = Float32(0.0649)

    @printf("Starting time-integration\n")
    @printf("Constructing initial concentrations...\n")
    a = Vector{Float32}(undef, ncells)
    b = Vector{Float32}(undef, ncells)
    build_input_central_cube!(a, b, mx, my, mz, 1.0f0, 0.0f0, 0.5f0, 0.25f0, 0.05f0)

    d_a = JACC.array(a)
    d_b = JACC.array(b)
    dx2, dy2, dz2, ra, rb, da, db = (JACC.zeros(Float32, ncells) for _ in 1:7)

    diffcon_a = Da / (dx * dx)
    diffcon_b = Db / (dx * dx)
    m = (Int32(mx), Int32(my), Int32(mz))

    # JIT warm-up of every kernel on scratch copies (the state is updated in place)
    w_a, w_b = copy(d_a), copy(d_b)
    step!(w_a, w_b, dx2, dy2, dz2, ra, rb, da, db, m..., ncells, diffcon_a, diffcon_b, c1, c2, dt)
    JACC.synchronize()

    t = elapsed_ns() do
        for _ in 1:timesteps
            step!(d_a, d_b, dx2, dy2, dz2, ra, rb, da, db, m..., ncells, diffcon_a, diffcon_b, c1, c2, dt)
        end
    end
    @printf("timesteps: %d\n", timesteps)
    @printf("Total kernel execution time:     %12.3f s\n\n", t * 1e-9)

    copyto!(a, d_a)
    copyto!(b, d_b)
    stats(a, b)
end

main(ARGS)
