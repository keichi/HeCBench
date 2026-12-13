# laghos-force: Laghos 3D partial-assembly force action (ForceMult3D).
# Ported from laghos-force-cuda (no -omp version).
# Usage: julia --project=../jacc-common main.jl [--points 8|64|216|512] [--elements N] [--iters N] [--warmup N]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernel runs one block of Q^3 threads per element and passes the
# sum-factorization stages (EQ, X, XY, output) through shared memory. Here:
# launch 1, one work item per (element, qy, qz) line, computes the line's EQ
# values and its X entries for all 9 (i, c) pairs into a global scratch array
# (same layout as CUDA's shared X); launch 2, one work item per (element, hx,
# hy, c), computes XY and the D outputs along hz. Summation orders as in CUDA.

const DIM = 3
const kEpsSquared = 4.9303806576313237838e-32

supported_points(p) = p in (8, 64, 216, 512)
default_elements(p) = p == 8 ? 524288 : p == 64 ? 65536 : p == 216 ? 19418 : p == 512 ? 8192 : 0

stress_index(q, e, i, c, ne, qqq) = q + qqq * (e + ne * (i + DIM * c))
output_index(d, c, e, ddd) = d + ddd * (c + DIM * e)

function flops_per_element(d1d, q1d, l1d)
    d = Float64(d1d); q = Float64(q1d); l = Float64(l1d)
    q3 = q * q * q
    return 4.0 * q3 * l * l * l + 27.0 * d * q3 + 18.0 * d * d * q * q + 18.0 * d * d * d * q
end

# ---- kernels ----
@inline function eq_value(b, energy, eoff::Int, qx::Int32, qy::Int32, qz::Int32, ::Val{L}) where {L}
    eq = 0.0
    for lz in Int32(0):Int32(L - 1), ly in Int32(0):Int32(L - 1), lx in Int32(0):Int32(L - 1)
        l = lx + Int32(L) * (ly + Int32(L) * lz)
        @inbounds eq += b[qx * Int32(L) + lx + 1] * b[qy * Int32(L) + ly + 1] *
                        b[qz * Int32(L) + lz + 1] * energy[eoff + l + 1]
    end
    return eq
end

@inline load_line(stress, off::Int, ::Val{Q}) where {Q} =
    ntuple(k -> @inbounds(stress[off + k]), Val(Q))

# launch 1: X[hx + D*(qy + Q*qz) + nx*pair] of element e
@inline function x_kernel(idx, ::Val{D}, ::Val{Q}, ::Val{L}, ne::Int32,
                          b, bt, gt, stress, energy, X) where {D, Q, L}
    t = (idx - 1) % Int32
    e = t ÷ Int32(Q * Q)
    r = t - e * Int32(Q * Q)
    qy = r % Int32(Q)
    qz = r ÷ Int32(Q)
    QQQ = Q * Q * Q
    nx = D * Q * Q
    eoff = Int(L * L * L) * e
    eqs = ntuple(k -> eq_value(b, energy, eoff, Int32(k - 1), qy, qz, Val(L)), Val(Q))
    xoff = Int(DIM * DIM * nx) * e
    for pair in Int32(0):Int32(DIM * DIM - 1)
        i = pair % Int32(DIM)
        c = pair ÷ Int32(DIM)
        s = load_line(stress, stress_index(Int(Q * Q) * Int(qz) + Int(Q) * Int(qy), Int(e),
                                           Int(i), Int(c), Int(ne), QQQ), Val(Q))
        m = i == 0 ? gt : bt
        for hx in Int32(0):Int32(D - 1)
            v = 0.0
            for qx in Int32(0):Int32(Q - 1)
                @inbounds v += m[hx * Int32(Q) + qx + 1] * eqs[qx + 1] * s[qx + 1]
            end
            @inbounds X[xoff + hx + D * (qy + Q * qz) + nx * pair + 1] = v
        end
    end
    return nothing
end

@inline add_column(v::NTuple{D, Float64}, xy, m, qz::Int32, ::Val{Q}) where {D, Q} =
    ntuple(hz -> v[hz] + xy * @inbounds(m[(hz - 1) * Q + qz + 1]), Val(D))

# launch 2: outputs (hx, hy, all hz, c) of element e
@inline function v_kernel(idx, ::Val{D}, ::Val{Q}, b, bt, gt, X, velocity) where {D, Q}
    t = (idx - 1) % Int32
    hx = t % Int32(D)
    hy = (t ÷ Int32(D)) % Int32(D)
    c = (t ÷ Int32(D * D)) % Int32(DIM)
    e = t ÷ Int32(D * D * DIM)
    nx = D * Q * Q
    xoff = Int(DIM * DIM * nx) * e
    v = ntuple(_ -> 0.0, Val(D))
    for qz in Int32(0):Int32(Q - 1)
        for i in Int32(0):Int32(DIM - 1)
            pair = i + Int32(DIM) * c
            my = i == 1 ? gt : bt
            xy = 0.0
            for qy in Int32(0):Int32(Q - 1)
                xi = hx + D * (qy + Q * qz) + nx * pair
                @inbounds xy += X[xoff + xi + 1] * my[hy * Int32(Q) + qy + 1]
            end
            v = add_column(v, xy, i == 2 ? gt : bt, qz, Val(Q))
        end
    end
    DDD = D * D * D
    for hz in 1:D
        d = hx + D * (hy + D * (hz - 1))
        w = v[hz]
        @inbounds velocity[output_index(Int(d), Int(c), Int(e), DDD) + 1] =
            (w > -kEpsSquared && w < kEpsSquared) ? 0.0 : w
    end
    return nothing
end

# ---- host (reference.hpp) ----
function bernstein(degree, index, x)
    t = 0.5 * (x + 1.0)
    u = 1.0 - t
    value = 1.0
    for i in 1:index; value *= t; end
    for i in 1:degree-index; value *= u; end
    for i in 1:index
        value *= Float64(degree - index + i) / Float64(i)
    end
    return value
end

gauss_nodes(q1d) =
    q1d == 2 ? [-0.57735026918962576451, 0.57735026918962576451] :
    q1d == 4 ? [-0.86113631159405257522, -0.33998104358485626480, 0.33998104358485626480, 0.86113631159405257522] :
    q1d == 6 ? [-0.93246951420315202781, -0.66120938646626451366, -0.23861918608319690863,
                0.23861918608319690863, 0.66120938646626451366, 0.93246951420315202781] :
    [-0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494, 0.52553240991632898582, 0.79666647741362673959, 0.96028985649753623168]

gll_nodes(d1d) =
    d1d == 2 ? [-1.0, 1.0] :
    d1d == 3 ? [-1.0, 0.0, 1.0] :
    d1d == 4 ? [-1.0, -0.44721359549995793928, 0.44721359549995793928, 1.0] :
    [-1.0, -0.65465367070797714380, 0.0, 0.65465367070797714380, 1.0]

function lagrange(n, nodes, i, x)
    value = 1.0
    for j in 1:n
        j != i && (value *= (x - nodes[j]) / (nodes[i] - nodes[j]))
    end
    return value
end

function lagrange_derivative(n, nodes, i, x)
    derivative = 0.0
    for m in 1:n
        m == i && continue
        term = 1.0 / (nodes[i] - nodes[m])
        for j in 1:n
            (j != i && j != m) && (term *= (x - nodes[j]) / (nodes[i] - nodes[j]))
        end
        derivative += term
    end
    return derivative
end

function make_basis(d1d, q1d, l1d)
    l2b = zeros(q1d * l1d); h1bt = zeros(d1d * q1d); h1gt = zeros(d1d * q1d)
    quadrature = gauss_nodes(q1d)
    nodes = gll_nodes(d1d)
    for q in 0:q1d-1
        for l in 0:l1d-1
            l2b[q * l1d + l + 1] = bernstein(l1d - 1, l, quadrature[q + 1])
        end
        for d in 0:d1d-1
            h1bt[d * q1d + q + 1] = lagrange(d1d, nodes, d + 1, quadrature[q + 1])
            h1gt[d * q1d + q + 1] = lagrange_derivative(d1d, nodes, d + 1, quadrature[q + 1])
        end
    end
    return l2b, h1bt, h1gt
end

function sample(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    x ⊻= x >> 31
    return Float64(x >> 11) * 0x1.0p-53
end

function initialize(ne, q1d, l1d)
    qqq = q1d^3
    lll = l1d^3
    energy = Vector{Float64}(undef, ne * lll)
    stress = Vector{Float64}(undef, ne * qqq * DIM * DIM)
    for e in 0:ne-1
        for l in 0:lll-1
            energy[l + lll * e + 1] = 0.5 + sample(UInt64(17) * e + l)
        end
        for c in 0:DIM-1, i in 0:DIM-1, q in 0:qqq-1
            perturb = 0.05 * (sample(UInt64(1009) * e + UInt64(97) * q + UInt64(11) * i + c) - 0.5)
            stress[stress_index(q, e, i, c, ne, qqq) + 1] = (i == c ? 1.0 : 0.15 * (i + c + 1)) + perturb
        end
    end
    return energy, stress
end

function reference_element!(velocity, e, ne, d1d, q1d, l1d, l2b, h1bt, h1gt, stress, energy)
    qqq = q1d^3; lll = l1d^3; ddd = d1d^3
    eq = zeros(qqq)
    for qz in 0:q1d-1, qy in 0:q1d-1, qx in 0:q1d-1
        v = 0.0
        for lz in 0:l1d-1, ly in 0:l1d-1, lx in 0:l1d-1
            l = lx + l1d * (ly + l1d * lz)
            v += l2b[qx * l1d + lx + 1] * l2b[qy * l1d + ly + 1] * l2b[qz * l1d + lz + 1] *
                 energy[l + lll * e + 1]
        end
        eq[qx + q1d * (qy + q1d * qz) + 1] = v
    end
    for c in 0:DIM-1, hz in 0:d1d-1, hy in 0:d1d-1, hx in 0:d1d-1
        v = 0.0
        for qz in 0:q1d-1, qy in 0:q1d-1, qx in 0:q1d-1
            q = qx + q1d * (qy + q1d * qz)
            sx = stress[stress_index(q, e, 0, c, ne, qqq) + 1]
            sy = stress[stress_index(q, e, 1, c, ne, qqq) + 1]
            sz = stress[stress_index(q, e, 2, c, ne, qqq) + 1]
            v += eq[q + 1] * (h1gt[hx * q1d + qx + 1] * h1bt[hy * q1d + qy + 1] * h1bt[hz * q1d + qz + 1] * sx +
                              h1bt[hx * q1d + qx + 1] * h1gt[hy * q1d + qy + 1] * h1bt[hz * q1d + qz + 1] * sy +
                              h1bt[hx * q1d + qx + 1] * h1bt[hy * q1d + qy + 1] * h1gt[hz * q1d + qz + 1] * sz)
        end
        d = hx + d1d * (hy + d1d * hz)
        velocity[output_index(d, c, e, ddd) + 1] = (v > -kEpsSquared && v < kEpsSquared) ? 0.0 : v
    end
end

function max_relative_error(ne, checked, d1d, q1d, l1d, l2b, h1bt, h1gt, stress, energy, velocity)
    ddd = d1d^3
    ref = zeros(checked * DIM * ddd)
    err_max = 0.0
    for e in 0:checked-1
        reference_element!(ref, e, ne, d1d, q1d, l1d, l2b, h1bt, h1gt, stress, energy)
        for c in 0:DIM-1, d in 0:ddd-1
            k = output_index(d, c, e, ddd) + 1
            scale = max(1.0, abs(ref[k]))
            err = abs(velocity[k] - ref[k]) / scale
            isfinite(err) || return err
            err_max = max(err_max, err)
        end
    end
    return err_max
end

function run_case(::Val{D}, ::Val{Q}, ::Val{L}, elements, iterations, warmup) where {D, Q, L}
    QQQ = Q^3; DDD = D^3
    b, bt, gt = make_basis(D, Q, L)
    energy, stress = initialize(elements, Q, L)
    velocity = Vector{Float64}(undef, elements * DIM * DDD)

    db, dbt, dgt = JACC.array(b), JACC.array(bt), JACC.array(gt)
    dstress, denergy = JACC.array(stress), JACC.array(energy)
    dvelocity = JACC.array(Float64, length(velocity))
    dX = JACC.array(Float64, elements * DIM * DIM * D * Q * Q)
    ne = Int32(elements)

    launch() = begin
        JACC.parallel_for(range = elements * Q * Q, f = x_kernel,
                          args = (Val(D), Val(Q), Val(L), ne, db, dbt, dgt, dstress, denergy, dX),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = elements * D * D * DIM, f = v_kernel,
                          args = (Val(D), Val(Q), db, dbt, dgt, dX, dvelocity),
                          sync = false, shmem_size = 0)
    end
    launch()   # JIT, in case warmup is 0
    for i in 1:warmup
        launch()
    end
    JACC.synchronize()

    reps = Ref(0)
    work = () -> for i in 1:reps[]
        launch()
    end
    elapsed_ns(work)
    reps[] = iterations
    t = elapsed_ns(work)
    copyto!(velocity, dvelocity)

    checked = min(elements, 8)
    err = max_relative_error(elements, checked, D, Q, L, b, bt, gt, stress, energy, velocity)
    ms = t * 1e-6 / iterations
    flops = flops_per_element(D, Q, L)
    @printf("device: %s\n", string(JACC.backend))   # JACC exposes no device name
    @printf("points: %d  D1D: %d  Q1D: %d  L1D: %d\n", QQQ, D, Q, L)
    @printf("elements: %d  iterations: %d  warmup: %d\n", elements, iterations, warmup)
    @printf("kernel: %.6f ms  throughput: %.3f GFLOP/s\n", ms, flops * elements / (ms * 1.0e6))
    @printf("max_relative_error: %.3e (%d elements checked)\n", err, checked)
    pass = isfinite(err) && err < 2.0e-12
    @printf("laghos-force: %s\n", pass ? "PASS" : "FAIL")
    if get(ENV, "CHECK_ALL", "") == "yes"   # scratch check: every element
        e_all = max_relative_error(elements, elements, D, Q, L, b, bt, gt, stress, energy, velocity)
        @printf("all elements: max_relative_error %.3e\n", e_all)
    end
    return pass
end

function integer_arg(text, name, minimum)
    v = tryparse(Int, text)
    if v === nothing || v < minimum || v > 100000000
        println(stderr, "invalid $name: $text")
        exit(1)
    end
    return v
end

function main(args)
    points = 64; elements = 0; iterations = 100; warmup = 100
    i = 1
    while i <= length(args)
        has_value = i + 1 <= length(args)
        a = args[i]
        if has_value && a == "--points"
            points = integer_arg(args[i += 1], "sample points", 1)
        elseif has_value && a == "--elements"
            elements = integer_arg(args[i += 1], "element count", 1)
        elseif has_value && a == "--iters"
            iterations = integer_arg(args[i += 1], "iteration count", 1)
        elseif has_value && a == "--warmup"
            warmup = integer_arg(args[i += 1], "warmup count", 0)
        else
            println(stderr, "usage: $PROGRAM_FILE [--points 8|64|216|512] [--elements N] [--iters N] [--warmup N]")
            exit(1)
        end
        i += 1
    end
    if !supported_points(points)
        println(stderr, "sample points must be 8, 64, 216, or 512")
        exit(1)
    end
    elements == 0 && (elements = default_elements(points))
    pass = points == 8 ? run_case(Val(2), Val(2), Val(1), elements, iterations, warmup) :
           points == 64 ? run_case(Val(3), Val(4), Val(2), elements, iterations, warmup) :
           points == 216 ? run_case(Val(4), Val(6), Val(3), elements, iterations, warmup) :
           run_case(Val(5), Val(8), Val(4), elements, iterations, warmup)
    exit(pass ? 0 : 1)
end

main(ARGS)
