# qrg: Niederreiter quasirandom generator and Moro's inverse cumulative normal distribution.
# Ported from qrg-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const QRNG_DIMENSIONS = 3
const QRNG_RESOLUTION = 31
const INT_SCALE = 1.0f0 / Float32(0x80000001)
const N = UInt32(1048576)

# ---------------- table generation (reference.cu) ----------------

function GeneratePolynomials!(buffer, primitive::Bool)
    buffer[1] = 0x2
    p2 = 0; l = 0
    for n in 1:QRNG_DIMENSIONS-1
        p1 = buffer[n] + 1
        while true
            e_p1 = 30
            while (p1 & (1 << e_p1)) == 0; e_p1 -= 1; end
            for i in 0:n-1
                bi = buffer[i+1]
                e_b = e_p1
                while (bi & (1 << e_b)) == 0; e_b -= 1; end
                e_p2 = e_p1
                p2 = (bi << (e_p2 - e_b)) ⊻ p1
                while p2 >= bi
                    while (p2 & (1 << e_p2)) == 0; e_p2 -= 1; end
                    p2 = (bi << (e_p2 - e_b)) ⊻ p2
                end
                p2 == 0 && break
            end
            if p2 != 0
                e_p2 = 0
                primitive && error("primitive polynomials are not used by this benchmark")
                if e_p2 == 0
                    buffer[n+1] = p1
                    l += e_p1
                    break
                end
            end
            p1 += 1
        end
    end
    return l + 1
end

function GenerateCJ()
    cjn = zeros(Int64, 63, QRNG_DIMENSIONS)  # cjn[bit+1, dim+1]
    buffer = zeros(Int, QRNG_DIMENSIONS)
    GeneratePolynomials!(buffer, false)

    polynomials = Int[]
    for n in 1:QRNG_DIMENSIONS
        p1 = buffer[n]
        e_p1 = 30
        while (p1 & (1 << e_p1)) == 0; e_p1 -= 1; end
        push!(polynomials, 1)
        for e in e_p1-1:-1:0
            push!(polynomials, (p1 >> e) & 1)
        end
        push!(polynomials, -1)
    end
    push!(polynomials, -1)

    # C pointers into the 1024-element arrays become 0-based offsets
    b_arr = zeros(Int, 1024); v_arr = zeros(Int, 1024); t_arr = zeros(Int, 1024)
    P(k) = polynomials[p + k + 1]
    B(k) = b_arr[b + k + 1]
    p = 0; d = 0; b = 0  # b is reassigned inside the loop; declared here for B
    while P(0) != -1
        e = 0
        while P(e + 1) != -1; e += 1; end
        b = 1023; m = 0; b_arr[b + 1] = 1
        v = 1023 - (63 + e - 2)
        u = e
        for j in 62:-1:0
            if u == e
                u = 0
                m1 = m; t = 1023 - m1
                for i in 0:m; t_arr[t + i + 1] = B(i); end
                m += e; b = 1023 - m
                for i in 0:m
                    b_arr[b + i + 1] = 0
                    ip = e - (m - i); it = m1
                    while ip <= e && it >= 0
                        if ip >= 0
                            b_arr[b + i + 1] ⊻= P(ip) & t_arr[t + it + 1]
                        end
                        ip += 1; it -= 1
                    end
                end
                i = 0
                while i < m1; v_arr[v + i + 1] = 0; i += 1; end
                while i < m; v_arr[v + i + 1] = 1; i += 1; end
                while i <= 63 + e - 2
                    v_arr[v + i + 1] = 0
                    for it in 1:m
                        v_arr[v + i + 1] ⊻= v_arr[v + i - it + 1] & B(it)
                    end
                    i += 1
                end
            end
            for i in 0:62
                cjn[i + 1, d + 1] |= Int64(v_arr[v + i + u + 1]) << j
            end
            u += 1
        end
        d += 1
        p += e + 2
    end
    return cjn
end

function initQuasirandomGenerator(cjn)
    table = zeros(UInt32, QRNG_DIMENSIONS * QRNG_RESOLUTION)
    for dim in 0:QRNG_DIMENSIONS-1, bit in 0:QRNG_RESOLUTION-1
        table[dim * QRNG_RESOLUTION + bit + 1] = UInt32((cjn[bit + 1, dim + 1] >> 32) & 0x7FFFFFFF)
    end
    return table
end

function getQuasirandomValue63(cjn, i::Int64, dim)
    INT63_SCALE = 1.0 / Float64(0x8000000000000001)
    result = Int64(0)
    for bit in 0:62
        if i & 1 != 0
            result ⊻= cjn[bit + 1, dim + 1]
        end
        i >>= 1
    end
    return Float64(result + 1) * INT63_SCALE
end

# ---------------- Moro's inverse CND ----------------

@inline function MoroInvCNDgpu(x::UInt32)
    a1 = 2.50662823884f0; a2 = -18.61500062529f0; a3 = 41.39119773534f0; a4 = -25.44106049637f0
    b1 = -8.4735109309f0; b2 = 23.08336743743f0; b3 = -21.06224101826f0; b4 = 3.13082909833f0
    c1 = 0.337475482272615f0; c2 = 0.976169019091719f0; c3 = 0.160797971491821f0
    c4 = 2.76438810333863f-2; c5 = 3.8405729373609f-3; c6 = 3.951896511919f-4
    c7 = 3.21767881768f-5; c8 = 2.888167364f-7; c9 = 3.960315187f-7

    negate = false
    if x >= 0x80000000
        x = 0xffffffff - x
        negate = true
    end
    x1 = 1.0f0 / Float32(0xffffffff)
    x2 = x1 / 2.0f0
    p1 = muladd(Float32(x), x1, x2)
    p2 = p1 - 0.5f0
    if p2 > -0.42f0
        z = p2 * p2
        z = p2 * muladd(muladd(muladd(a4, z, a3), z, a2), z, a1) /
            muladd(muladd(muladd(muladd(b4, z, b3), z, b2), z, b1), z, 1.0f0)
    else
        z = log(-log(p1))
        z = -muladd(z, muladd(z, muladd(z, muladd(z, muladd(z, muladd(z, muladd(z, muladd(z, c9, c8), c7), c6),
                                                           c5), c4), c3), c2), c1)
    end
    return negate ? -z : z
end

function MoroInvCNDcpu(x::UInt32)
    a1 = 2.50662823884; a2 = -18.61500062529; a3 = 41.39119773534; a4 = -25.44106049637
    b1 = -8.4735109309; b2 = 23.08336743743; b3 = -21.06224101826; b4 = 3.13082909833
    c1 = 0.337475482272615; c2 = 0.976169019091719; c3 = 0.160797971491821
    c4 = 2.76438810333863E-02; c5 = 3.8405729373609E-03; c6 = 3.951896511919E-04
    c7 = 3.21767881768E-05; c8 = 2.888167364E-07; c9 = 3.960315187E-07

    negate = false
    if x >= 0x80000000
        x = 0xffffffff - x
        negate = true
    end
    x1 = 1.0 / Float64(0xffffffff)
    x2 = x1 / 2.0
    p1 = x * x1 + x2
    p2 = p1 - 0.5
    if p2 > -0.42
        z = p2 * p2
        z = p2 * (((a4 * z + a3) * z + a2) * z + a1) / ((((b4 * z + b3) * z + b2) * z + b1) * z + 1.0)
    else
        z = log(-log(p1))
        z = -(c1 + z * (c2 + z * (c3 + z * (c4 + z * (c5 + z * (c6 + z * (c7 + z * (c8 + z * c9))))))))
    end
    return negate ? -z : z
end

# ---------------- kernels (grid-stride loops become one item per element) ----------------

@inline function qrng(i, output, table, seed, N)
    dim, pos = divrem((i - 1) % UInt32, N)
    result = UInt32(0)
    data = seed + pos
    base = dim * UInt32(QRNG_RESOLUTION)
    # the 31-step bit loop unrolled, as nvcc does
    Base.Cartesian.@nexprs 31 bit -> begin
        if data & 0x1 != 0
            @inbounds result ⊻= table[base + UInt32(bit)]
        end
        data >>= 1
    end
    @inbounds output[dim * N + pos + 1] = Float32(result + 0x1) * INT_SCALE
    return nothing
end

@inline function icnd(i, output, distance)
    pos = (i - 1) % UInt32
    d = (pos + 0x1) * distance
    @inbounds output[pos + 1] = MoroInvCNDgpu(d)
    return nothing
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    h_OutputGPU = Vector{Float32}(undef, QRNG_DIMENSIONS * N)

    println("Initializing QRNG tables...")
    cjn = GenerateCJ()
    tableCPU = initQuasirandomGenerator(cjn)

    d_Output = JACC.array(Float32, QRNG_DIMENSIONS * Int(N))
    d_Table = JACC.array(tableCPU)

    @printf(">>>Launch QuasirandomGenerator kernel...\n\n")
    seed = UInt32(0)
    nq = QRNG_DIMENSIONS * Int(N)
    launch_q() = JACC.parallel_for(range = nq, f = qrng, args = (d_Output, d_Table, seed, N),
                                   sync = false, shmem_size = 0)
    launch_q()  # untimed JIT warm-up; the original's timed loop starts cold
    t = elapsed_ns() do
        for _ in 1:repeat
            launch_q()
        end
    end
    @printf("Average kernel execution time (qrng): %f (us)\n", (t * 1.0f-3) / repeat)

    @printf("\nRead back results...\n")
    copyto!(h_OutputGPU, d_Output)

    @printf("Comparing to the CPU results...\n\n")
    sumDelta = 0.0
    sumRef = 0.0
    for dim in 0:QRNG_DIMENSIONS-1, pos in 0:Int(N)-1
        ref = getQuasirandomValue63(cjn, Int64(pos), dim)
        delta = Float64(h_OutputGPU[dim * Int(N) + pos + 1]) - ref
        sumDelta += abs(delta)
        sumRef += abs(ref)
    end
    L1norm = sumDelta / sumRef
    @printf("  L1 norm: %E\n", L1norm)
    @printf("  ckQuasirandomGenerator deviations %s Allowable Tolerance\n\n\n", L1norm < 1e-6 ? "WITHIN" : "ABOVE")
    bPassFlag = L1norm < 1e-6

    @printf(">>>Launch InverseCND kernel...\n\n")
    pathN = UInt32(QRNG_DIMENSIONS) * N
    distance = 0xffffffff ÷ (pathN + 0x1)
    launch_i() = JACC.parallel_for(range = Int(pathN), f = icnd, args = (d_Output, distance),
                                   sync = false, shmem_size = 0)
    launch_i()
    t = elapsed_ns() do
        for _ in 1:repeat
            launch_i()
        end
    end
    @printf("Average kernel execution time (icnd): %f (us)\n", (t * 1.0f-3) / repeat)

    @printf("\nRead back results...\n")
    copyto!(h_OutputGPU, d_Output)

    @printf("Comparing to the CPU results...\n\n")
    sumDelta = 0.0
    sumRef = 0.0
    for pos in UInt32(0):pathN-0x1
        d = (pos + 0x1) * distance
        ref = MoroInvCNDcpu(d)
        delta = Float64(h_OutputGPU[pos + 1]) - ref
        sumDelta += abs(delta)
        sumRef += abs(ref)
    end
    L1norm = sumDelta / sumRef
    @printf("  L1 norm: %E\n", L1norm)
    @printf("  ckInverseCNDGPU deviations %s Allowable Tolerance\n\n\n", L1norm < 1e-6 ? "WITHIN" : "ABOVE")
    bPassFlag &= L1norm < 1e-6

    println(bPassFlag ? "PASS" : "FAIL")
end

main(ARGS)
