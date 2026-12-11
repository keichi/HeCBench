# contract: 18 tensor contraction cases (FP32 and FP64), one work item per output.
# Ported from contract-cuda. Usage: julia --project=../jacc-common main.jl <dimension> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const nContractions = Int32(18)  # the device kernel contains 18 cases

const sdiv = Core.Intrinsics.sdiv_int
const srem = Core.Intrinsics.srem_int

@inline function contraction(i, tensor::AbstractVector{T}, adj, value, N::Int32, nChanels::Int32) where {T}
    tid = (i - 1) % Int32
    C = nChanels
    B = N * C
    A = N * B
    Y = nChanels * nContractions

    f = srem(srem(tid, Y), nChanels)
    Case = sdiv(srem(tid, Y), nChanels) + Int32(1)
    y = srem(sdiv(tid, Y), N)
    x = sdiv(sdiv(tid, Y), N)

    @inline ten(a, b, c) = @inbounds tensor[a * A + b * B + c * C + f + 1]
    @inline adjv(d, e) = @inbounds adj[d * N + e + 1]
    r = Int32(0):N-Int32(1)
    z = zero(T)
    sum = z

    # +-----------+
    # | 1 + 1 + 1 |
    # +-----------+
    if Case == 1  # Fix a, b. Contract c, d, e.
        a = x; b = y
        for d in r, e in r
            av = adjv(d, e)
            if av > z
                for c in r
                    sum = muladd(ten(a, b, c), av, sum)
                end
            end
        end
    end
    if Case == 2  # Fix a, d. Contract b, c, e.
        a = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for b in r, c in r
                    sum = muladd(ten(a, b, c), av, sum)
                end
            end
        end
    end
    if Case == 3  # Fix b, c. Contract a, d, e.
        b = x; c = y
        for d in r, e in r
            av = adjv(d, e)
            if av > z
                for a in r
                    sum = muladd(ten(a, b, c), av, sum)
                end
            end
        end
    end
    if Case == 4  # Fix b, d. Contract a, c, e.
        b = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for a in r, c in r
                    sum = muladd(ten(a, b, c), av, sum)
                end
            end
        end
    end
    if Case == 5  # Fix d, e. Contract a, b, c.
        d = x; e = y
        av = adjv(d, e)
        if av > z
            for a in r, b in r, c in r
                sum = muladd(ten(a, b, c), av, sum)
            end
        end
    end

    # +-------+
    # | 1 + 2 |
    # +-------+
    if Case == 6  # (a, b). Contract (c, d). Singleton (e). (no adj > 0 test, as the original)
        a = x; b = y
        for d in r, e in r
            av = adjv(d, e)
            sum = muladd(ten(a, b, d), av, sum)
        end
    end
    if Case == 7  # (a, b). Contract (d, e). Singleton (c).
        a = x; b = y
        for d in r
            av = adjv(d, d)
            if av > z
                for c in r
                    sum = muladd(ten(a, b, c), av, sum)
                end
            end
        end
    end
    if Case == 8  # (a, d). Contract (b, c). Singleton (e).
        a = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for b in r
                    sum = muladd(ten(a, b, b), av, sum)
                end
            end
        end
    end
    if Case == 9  # (a, d). Contract (b, e). Singleton (c).
        a = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for c in r
                    sum = muladd(ten(a, e, c), av, sum)
                end
            end
        end
    end
    if Case == 10  # (b, c). Contract (a, d). Singleton (e).
        b = x; c = y
        for d in r, e in r
            av = adjv(d, e)
            if av > z
                sum = muladd(ten(d, b, c), av, sum)
            end
        end
    end
    if Case == 11  # (b, d). Contract (a, c). Singleton (e).
        b = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for a in r
                    sum = muladd(ten(a, b, a), av, sum)
                end
            end
        end
    end
    if Case == 12  # (b, d). Contract (a, e). Singleton (c).
        b = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for c in r
                    sum = muladd(ten(e, b, c), av, sum)
                end
            end
        end
    end
    if Case == 13  # (b, d). Contract (c, e). Singleton (a).
        b = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                for a in r
                    sum = muladd(ten(a, b, e), av, sum)
                end
            end
        end
    end
    if Case == 14  # (d, e). Contract (a, b). Singleton (c).
        d = x; e = y
        av = adjv(d, e)
        if av > z
            for a in r, c in r
                sum = muladd(ten(a, a, c), av, sum)
            end
        end
    end
    if Case == 15  # (d, e). Contract (b, c). Singleton (a).
        d = x; e = y
        av = adjv(d, e)
        if av > z
            for b in r, a in r
                sum = muladd(ten(a, b, b), av, sum)
            end
        end
    end

    # +---+
    # | 3 |
    # +---+
    if Case == 16  # (a, d). Contract (b, c, e).
        a = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                sum = muladd(ten(a, e, e), av, sum)
            end
        end
    end
    if Case == 17  # (b, d). Contract (a, c, e).
        b = x; d = y
        for e in r
            av = adjv(d, e)
            if av > z
                sum = muladd(ten(e, b, e), av, sum)
            end
        end
    end
    if Case == 18  # (d, e). Contract (a, b, c).
        d = x; e = y
        av = adjv(d, e)
        if av > z
            for a in r
                sum = muladd(ten(a, a, a), av, sum)
            end
        end
    end

    @inbounds value[i] = sum
    return nothing
end

function contract(::Type{T}, max_N, max_C, repeat) where {T}
    tensor_size = max_N * max_N * max_N * max_C
    tensor_value = ones(T, tensor_size)
    device_tensor_value = JACC.array(tensor_value)

    adj_size = max_N * max_N
    # longest kernel time occurs when all values in adj_value are positive
    adj_value = ones(T, adj_size)
    device_adj_value = JACC.array(adj_value)

    output_size = max_N * max_N * max_C * nContractions
    value = Vector{T}(undef, output_size)
    device_value = JACC.array(T, output_size)

    launch() = JACC.parallel_for(range = output_size, f = contraction,
        args = (device_tensor_value, device_adj_value, device_value, Int32(max_N), Int32(max_C)),
        threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time %f (s)\n", (t * 1.0f-9) / repeat)

    copyto!(value, device_value)

    checksum = 0.0
    for v in value
        checksum += v
    end
    @printf("Checksum: %lf min:%lf max:%lf\n", checksum, minimum(value), maximum(value))

    finalize(device_value); finalize(device_tensor_value); finalize(device_adj_value)
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <dimension> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    max_N = parse(Int, args[1])
    max_C = Int(nContractions)
    repeat = parse(Int, args[2])

    contract(Float32, max_N, max_C, repeat)
    contract(Float64, max_N, max_C, repeat)
end

main(ARGS)
