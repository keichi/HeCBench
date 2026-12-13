# randomAccess: HPCC RandomAccess (GUPS), XOR updates to a 2^26-word table.
# Ported from randomAccess-omp (same as -cuda). Usage: julia --project=../jacc-common main.jl REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const POLY = UInt64(0x0000000000000007)
const PERIOD = Int64(1317624576693539401)
const K1_BLOCKSIZE = 256
const K2_BLOCKSIZE = 128

@inline next_ran(r::UInt64) = (r << 1) ⊻ (reinterpret(Int64, r) < 0 ? POLY : UInt64(0))

# The original fills a local m2[64] table; m2[j] is `next_ran` applied 2j
# times to 1, so it is regenerated in the j loop instead of stored.
@inline function HPCC_starts(n::Int64)
    while n < 0
        n += PERIOD
    end
    while n > PERIOD
        n -= PERIOD
    end
    n == 0 && return UInt64(1)
    i = 62
    while i >= 0
        ((n >> i) & 1) != 0 && break
        i -= 1
    end
    ran = UInt64(2)
    while i > 0
        temp = UInt64(0)
        m = UInt64(1)
        for j in 0:63
            if ((ran >> j) & 1) != 0
                temp ⊻= m
            end
            m = next_ran(next_ran(m))
        end
        ran = temp
        i -= 1
        if ((n >> i) & 1) != 0
            ran = next_ran(ran)
        end
    end
    return ran
end

@inline function init_kernel(i, table)
    @inbounds table[i] = UInt64(i - 1)
    return nothing
end

@inline function update_kernel(i, table, mask::UInt64, nper::UInt64)
    j = Int64(i - 1)
    ran = HPCC_starts(reinterpret(Int64, nper) * j)
    for _ in UInt64(1):nper
        ran = next_ran(ran)
        idx = reinterpret(Int64, ran & mask) + 1  # mask < 2^63: no InexactError check
        @inbounds JACC.@atomic :monotonic table[idx] ⊻= ran
    end
    return nothing
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])

    totalMem = 1024.0 * 1024 * 512
    totalMem /= sizeof(UInt64)
    totalMem *= 0.5
    logTableSize = UInt64(0)
    TableSize = UInt64(1)
    while totalMem >= 1.0
        totalMem *= 0.5
        logTableSize += 1
        TableSize <<= 1
    end
    NUPDATE = 4 * TableSize

    @printf("Table size = %d\n", TableSize)
    @printf("Main table size   = 2^%d = %d words\n", logTableSize, TableSize)
    @printf("Number of updates = %d\n", NUPDATE)

    d_table = JACC.array(UInt64, Int(TableSize))
    mask = TableSize - 1
    nper = NUPDATE ÷ 128

    run_once() = begin
        JACC.parallel_for(range = Int(TableSize), f = init_kernel, args = (d_table,),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = K2_BLOCKSIZE, f = update_kernel, args = (d_table, mask, nper),
                          sync = false, shmem_size = 0, threads = K2_BLOCKSIZE)
    end
    run_once()  # JIT warm-up; every repetition re-initialises the table
    t = elapsed_ns() do
        for _ in 1:repeat
            run_once()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", Float32(t * 1.0f-9) / repeat)

    Table = Array(d_table)

    # validation: undo the updates serially on the host
    temp = UInt64(1)
    for _ in UInt64(1):NUPDATE
        temp = next_ran(temp)
        @inbounds Table[(temp & mask) + 1] ⊻= temp
    end
    errs = UInt64(0)
    for i in UInt64(0):(TableSize - 1)
        @inbounds Table[i + 1] != i && (errs += 1)
    end
    pass = errs <= 0.01 * TableSize
    @printf("Found %d errors in %d locations (%s).\n", errs, TableSize, pass ? "PASS" : "FAIL")
    exit(pass ? 0 : 1)
end

main(ARGS)
