# damage: per-node damage of a peridynamics neighbour list (count of unbroken bonds per group).
# Ported from damage-omp. Usage: julia --project=../jacc-common main.jl <number of points> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE = Int32(256)

function LCG_random_double(seed::Ref{UInt64})
    m = UInt64(9223372036854775808)  # 2^63
    a = UInt64(2806196910506780709)
    c = UInt64(1)
    seed[] = (a * seed[] + c) % m
    return Float64(seed[]) / Float64(m)
end

# Both CUDA kernels reduce one group of BLOCK_SIZE entries per block (a
# shared-memory tree and cub::BlockReduce). Without block cooperation, LANES
# work items share a group: lane l reads entries l, l + LANES, ... (consecutive
# work items read consecutive addresses), adds its count to n_neigh atomically,
# and a second launch computes damage. Kernel 1 reads ints, the optimized
# kernel 16-byte vectors (nlist4 views nlist in groups of 4).
const LANES1 = Int32(32)
const LANES2 = Int32(16)

@inline isbond(x) = x != Int32(-1) ? Int32(1) : Int32(0)

@inline function damage_of_node(w, n::Int32, nlist, n_neigh)
    g, l = divrem((w - 1) % Int32, LANES1)
    lb = g * BLOCK_SIZE
    ub = min(lb + BLOCK_SIZE, n)
    s = Int32(0)
    for i in (lb + l):LANES1:(ub - Int32(1))
        @inbounds s += isbond(nlist[i + Int32(1)])
    end
    JACC.@atomic :monotonic n_neigh[g + Int32(1)] += s
    return nothing
end

@inline function damage_of_node_optimized(w, n::Int32, nlist, nlist4, n_neigh)
    g, l = divrem((w - 1) % Int32, LANES2)
    lb = g * BLOCK_SIZE
    ub = min(lb + BLOCK_SIZE, n)
    s = Int32(0)
    if ub - lb == BLOCK_SIZE
        for k in ((lb >> 2) + l):LANES2:((ub >> 2) - Int32(1))
            @inbounds v = nlist4[k + Int32(1)]
            s += isbond(v[1].value) + isbond(v[2].value) + isbond(v[3].value) + isbond(v[4].value)
        end
    else  # partial last group: scalar loads
        for i in (lb + l):LANES2:(ub - Int32(1))
            @inbounds s += isbond(nlist[i + Int32(1)])
        end
    end
    JACC.@atomic :monotonic n_neigh[g + Int32(1)] += s
    return nothing
end

@inline zero_kernel(i, a) = (@inbounds a[i] = Int32(0); nothing)

@inline function damage_kernel(nid, family, n_neigh, damage)
    @inbounds damage[nid] = 1.0 - Float64(n_neigh[nid]) / Float64(family[nid])
    return nothing
end

function run!(kernel, lanes, kargs, m, family, n_neigh, damage)
    JACC.parallel_for(range = m, f = zero_kernel, args = (n_neigh,), sync = false, shmem_size = 0)
    JACC.parallel_for(range = m * Int(lanes), f = kernel, args = (kargs..., n_neigh), sync = false, threads = 256, shmem_size = 0)
    JACC.parallel_for(range = m, f = damage_kernel, args = (family, n_neigh, damage), sync = false, shmem_size = 0)
end

function validate(block_size, m, n, nlist, family, n_neigh, damage)
    damage_ref = zeros(Float64, m)
    n_neigh_ref = zeros(Int32, m)
    for i in 0:m-1
        lb = i * block_size
        ub = min(lb + block_size, n)
        s = 0
        for j in lb:ub-1
            s += nlist[j + 1] != -1 ? 1 : 0
        end
        n_neigh_ref[i + 1] = s
        damage_ref[i + 1] = 1.0 - Float64(s) / Float64(family[i + 1])
    end
    ok = true
    for i in 1:m
        if n_neigh[i] != n_neigh_ref[i] || abs(damage[i] - damage_ref[i]) > 1e-6
            ok = false
            break
        end
    end
    println(ok ? "PASS" : "FAIL")
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of points> <repeat>")
        exit(1)
    end
    n, repeat = parse.(Int, args)
    m = cld(n, Int(BLOCK_SIZE))

    # The original's family loop reads up to m*BLOCK_SIZE entries of nlist,
    # past its end when n is not a multiple of BLOCK_SIZE (undefined); here the
    # padding is 0 (counted as a bond). The kernels and the check use only n entries.
    nlist = zeros(Int32, m * BLOCK_SIZE)
    family = zeros(Int32, m)
    seed = Ref(UInt64(123))
    for i in 1:n
        nlist[i] = LCG_random_double(seed) > 0.5 ? 1 : -1
    end
    for i in 0:m-1
        s = 0
        for j in 0:BLOCK_SIZE-1
            s += nlist[i * BLOCK_SIZE + j + 1] != -1 ? 1 : 0
        end
        family[i + 1] = unsafe_trunc(Int32, s + 1 + s * LCG_random_double(seed))
    end

    d_nlist = JACC.array(nlist)
    d_nlist4 = reinterpret(NTuple{4, VecElement{Int32}}, d_nlist)
    d_family = JACC.array(family)
    d_n_neigh = JACC.zeros(Int32, m)
    d_damage = JACC.zeros(Float64, m)
    n32 = Int32(n)

    for (kernel, lanes, kargs) in ((damage_of_node, LANES1, (n32, d_nlist)),
                                   (damage_of_node_optimized, LANES2, (n32, d_nlist, d_nlist4)))
        run!(kernel, lanes, kargs, m, d_family, d_n_neigh, d_damage)  # warmup
        t = elapsed_ns() do
            for _ in 1:repeat
                run!(kernel, lanes, kargs, m, d_family, d_n_neigh, d_damage)
            end
        end
        @printf("Average kernel execution time %f (s)\n", (Float32(t) * 1.0f-9) / repeat)
        validate(BLOCK_SIZE, m, n, nlist, family, Array(d_n_neigh), Array(d_damage))
    end
end

main(ARGS)
