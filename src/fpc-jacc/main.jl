# fpc: frequent pattern compression size of a buffer.
# Ported from fpc-cuda. Usage: julia --project=../jacc-common main.jl <work-group size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

function convertBuffer2Array(cbuffer, size, step)
    values = zeros(UInt64, size ÷ step)
    for i in 0:step:(size - 1), j in 0:(step - 1)
        values[i ÷ step + 1] += UInt64(cbuffer[i + j + 1]) << (8 * j)
    end
    return values
end

@inline function my_abs(x::Int32)
    t = x >> 31
    return reinterpret(UInt32, (x ⊻ t) - t)
end

function FPCCompress(values, size)
    compressable = UInt32(0)
    for i in 1:size
        v = values[i]
        if v == 0
            compressable += 1; continue
        end
        if my_abs(v % Int32) <= 0xFF
            compressable += 1; continue
        end
        if my_abs(v % Int32) <= 0xFFFF
            compressable += 2; continue
        end
        if (v & 0xFFFF) == 0
            compressable += 2; continue
        end
        if my_abs((v & 0xFFFF) % Int32) <= 0xFF && my_abs(((v >> 16) & 0xFFFF) % Int32) <= 0xFF
            compressable += 2; continue
        end
        byte0 = v & 0xFF; byte1 = (v >> 8) & 0xFF; byte2 = (v >> 16) & 0xFF; byte3 = (v >> 24) & 0xFF
        if byte0 == byte1 && byte0 == byte2 && byte0 == byte3
            compressable += 1; continue
        end
        compressable += 4
    end
    return compressable
end

@inline function fpc_inc(value::UInt64)
    if value == 0
        UInt32(1)
    elseif my_abs(value % Int32) <= 0xFF
        UInt32(1)
    elseif my_abs(value % Int32) <= 0xFFFF
        UInt32(2)
    elseif (value & 0xFFFF) == 0
        UInt32(2)
    elseif my_abs((value & 0xFFFF) % Int32) <= 0xFF && my_abs(((value >> 16) & 0xFFFF) % Int32) <= 0xFF
        UInt32(2)
    elseif ((value & 0xFF) == ((value >> 8) & 0xFF)) && ((value & 0xFF) == ((value >> 16) & 0xFF)) &&
           ((value & 0xFF) == ((value >> 24) & 0xFF))
        UInt32(1)
    else
        UInt32(4)
    end
end

# fpc2: every pattern test is evaluated, then the first match is taken.
@inline function fpc2_inc(value::UInt64)
    m1 = value == 0
    m2 = my_abs(value % Int32) <= 0xFF
    m3 = my_abs(value % Int32) <= 0xFFFF
    m4 = (value & 0xFFFF) == 0
    m5 = my_abs((value & 0xFFFF) % Int32) <= 0xFF && my_abs(((value >> 16) & 0xFFFF) % Int32) <= 0xFF
    byte0 = value & 0xFF; byte1 = (value >> 8) & 0xFF; byte2 = (value >> 16) & 0xFF; byte3 = (value >> 24) & 0xFF
    m6 = byte0 == byte1 && byte0 == byte2 && byte0 == byte3
    m1 ? UInt32(1) : m2 ? UInt32(1) : m3 ? UInt32(2) : m4 ? UInt32(2) : m5 ? UInt32(2) : m6 ? UInt32(1) : UInt32(4)
end

# The CUDA kernels sum each block's increments with a shared-memory atomic
# and add the block total to cmp_size with one global atomic. JACC has no
# block-shared memory: here each work item sums PER_ITEM values (strided by
# the item count, so loads stay coalesced) and adds its partial atomically.
const PER_ITEM = 32

@inline function fpc_kernel(t, values, cmp_size, n::Int32, nitems::Int32, incf::F) where {F}
    s = UInt32(0)
    j = (t - 1) % Int32
    while j < n
        @inbounds s += incf(values[j + Int32(1)])
        j += nitems
    end
    JACC.@atomic :monotonic cmp_size[1] += s
    return nothing
end

# Device offload of one call: allocation, copy in, kernel, copy out, free.
function fpc(values, values_size, wgs, incf)
    d_values = JACC.array(values)
    d_cmp_size = JACC.zeros(UInt32, 1)
    n = (values_size ÷ wgs) * wgs  # grid = values_size / wgs blocks
    nitems = cld(n, PER_ITEM)
    JACC.parallel_for(range = nitems, f = fpc_kernel,
                      args = (d_values, d_cmp_size, Int32(n), Int32(nitems), incf),
                      sync = false, threads = 256, shmem_size = 0)
    cmp_size_hw = Array(d_cmp_size)[1]
    finalize(d_values)
    finalize(d_cmp_size)
    return cmp_size_hw
end

function main(args)
    if length(args) != 2
        @printf("Usage: %s <work-group size> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    wgs = parse(Int, args[1])
    repeat = parse(Int, args[2])

    step = 4
    size = wgs * wgs * wgs
    g = CRand(2)
    cbuffer = Vector{UInt8}(undef, size * step)
    for i in 1:(size * step)
        # C's `0xFF << (rand() % 256)` shifts an int by up to 255 (undefined
        # behaviour); x86 masks the count to 5 bits, which is replicated here
        cbuffer[i] = (Int32(0xFF) << ((crand(g) % 256) & 31)) % UInt8
    end

    values = convertBuffer2Array(cbuffer, size, step)
    values_size = size ÷ step

    cmp_size = FPCCompress(values, values_size)
    ok = true

    for (name, incf) in (("fpc", fpc_inc), ("fpc2", fpc2_inc))
        fpc(values, values_size, wgs, incf)  # warmup
        t = elapsed_ns() do
            for i in 1:repeat
                cmp_size_hw = fpc(values, values_size, wgs, incf)
                if cmp_size_hw != cmp_size
                    @printf("%s failed %u != %u\n", name, cmp_size_hw, cmp_size)
                    ok = false
                    break
                end
            end
        end
        @printf("%s: average device offload time %f (s)\n", name, (t * 1.0f-9) / repeat)
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
