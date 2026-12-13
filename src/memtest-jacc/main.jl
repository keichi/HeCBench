# memtest: GPU memory tests (walking bits, own address, moving inversions, block move)
# on a 2 GB device buffer, with atomic error recording. Ported from memtest-omp/-cuda
# (CUDA's output text). Usage: main.jl <repeat>
# Grid-stride loops become one work item per element (per 1 MB chunk for the chunked
# kernels); kernel5_init's per-thread pattern 1 << (idx % 32) equals 1 << (i % 32)
# because CUDA's thread count (64K*64) is a multiple of 32. Addresses written or
# recorded are the device buffer's real addresses (base pointer passed in).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_ERR_RECORD_COUNT = 10
const BLOCKSIZE = 1024 * 1024

# RECORD_ERR: slot from an atomic counter, then the address, values and a second read
@inline function record_err(err, ea, ee, ec, es, addr, expect, current, second)
    @inbounds begin
        idx = (JACC.@atomic :monotonic err[1] + UInt32(1)).first
        idx = idx % UInt32(MAX_ERR_RECORD_COUNT)
        ea[idx + 1] = addr
        ee[idx + 1] = UInt64(expect)
        ec[idx + 1] = UInt64(current)
        es[idx + 1] = UInt64(second)
    end
end

# each work item handles one BLOCKSIZE chunk. The walk runs on offsets from the buffer
# start, as on CUDA's cudaMalloc'ed (2 MB aligned) buffer; this buffer can be suballocated
# at any 256-byte offset, and the real address is used only in the error record.
@inline function kernel0_write(i, mem)
    start_p = UInt64(i - 1) * BLOCKSIZE
    end_p = start_p + BLOCKSIZE
    p = start_p
    pattern = UInt32(1)
    mask = UInt32(8)
    @inbounds mem[(p >> 3) + 1] = pattern
    pattern = pattern << 1
    while p < end_p
        p = start_p | mask
        if p == start_p
            mask = mask << 1
            mask == 0 && break
            continue
        end
        p >= end_p && break
        @inbounds mem[(p >> 3) + 1] = pattern
        pattern = pattern << 1
        mask = mask << 1
        mask == 0 && break
    end
    return nothing
end

@inline function kernel0_read(i, mem, base::UInt64, err, ea, ee, ec, es)
    start_p = UInt64(i - 1) * BLOCKSIZE
    end_p = start_p + BLOCKSIZE
    p = start_p
    pattern = UInt32(1)
    mask = UInt32(8)
    k = (p >> 3) + 1
    @inbounds v = mem[k]
    v != pattern && record_err(err, ea, ee, ec, es, base + p, pattern, v, @inbounds mem[k])
    pattern = pattern << 1
    while p < end_p
        p = start_p | mask
        if p == start_p
            mask = mask << 1
            mask == 0 && break
            continue
        end
        p >= end_p && break
        k = (p >> 3) + 1
        @inbounds v = mem[k]
        v != pattern && record_err(err, ea, ee, ec, es, base + p, pattern, v, @inbounds mem[k])
        pattern = pattern << 1
        mask = mask << 1
        mask == 0 && break
    end
    return nothing
end

@inline kernel1_write(i, buf, base::UInt64) =
    (@inbounds buf[i] = base + UInt64(i - 1) * 8; nothing)

@inline function kernel1_read(i, buf, base::UInt64, err, ea, ee, ec, es)
    a = base + UInt64(i - 1) * 8
    @inbounds v = buf[i]
    v != a && record_err(err, ea, ee, ec, es, a, a, v, @inbounds buf[i])
    return nothing
end

@inline kernel_write(i, buf, p1::UInt64) = (@inbounds buf[i] = p1; nothing)

@inline function kernel_read_write(i, buf, base::UInt64, p1::UInt64, p2::UInt64, err, ea, ee, ec, es)
    @inbounds localp = buf[i]
    localp != p1 && record_err(err, ea, ee, ec, es, base + UInt64(i - 1) * 8, p1, localp, @inbounds buf[i])
    @inbounds buf[i] = p2
    return nothing
end

@inline function kernel_read(i, buf, base::UInt64, p1::UInt64, err, ea, ee, ec, es)
    @inbounds localp = buf[i]
    localp != p1 && record_err(err, ea, ee, ec, es, base + UInt64(i - 1) * 8, p1, localp, @inbounds buf[i])
    return nothing
end

@inline function kernel5_init(i, buf)
    idx = (i - 1) % Int32
    p1 = UInt32(1) << (idx & Int32(31))
    p2 = ~p1
    b = idx * Int32(16)
    @inbounds for k in Int32(0):Int32(3)
        buf[b + 4k + 1] = p1
        buf[b + 4k + 2] = p1
        buf[b + 4k + 3] = p2
        buf[b + 4k + 4] = p2
    end
    return nothing
end

@inline function kernel5_move(i, buf)
    half_count = Int32(BLOCKSIZE ÷ 4 ÷ 2)
    mybuf = (i - 1) % Int32 * Int32(BLOCKSIZE ÷ 4)  # 0-based word offsets
    mybuf_mid = mybuf + half_count
    @inbounds begin
        for j in Int32(0):half_count - Int32(1)
            buf[mybuf_mid + j + 1] = buf[mybuf + j + 1]
        end
        for j in Int32(0):half_count - Int32(9)
            buf[mybuf + j + 8 + 1] = buf[mybuf_mid + j + 1]
        end
        for j in Int32(0):Int32(7)
            buf[mybuf + j + 1] = buf[mybuf_mid + half_count - 8 + j + 1]
        end
    end
    return nothing
end

@inline function kernel5_check(i, buf, base::UInt64, err, ea, ee, ec, es)
    k = 2 * ((i - 1) % Int32)
    @inbounds a = buf[k + 1]
    @inbounds b = buf[k + 2]
    a != b && record_err(err, ea, ee, ec, es, base + UInt64(k) * 4, b, a, @inbounds buf[k + 1])
    return nothing
end

struct Errs{C, A}
    cnt::C
    addr::A
    expect::A
    current::A
    second::A
end
eargs(e::Errs) = (e.cnt, e.addr, e.expect, e.current, e.second)

function check(e::Errs)
    err = Array(e.cnt)[1]
    print(err != 0 ? "x" : ".")
    fill!(e.cnt, UInt32(0))
end

launch(n, f, args; threads = nothing) = threads === nothing ?
    JACC.parallel_for(range = n, f = f, args = args, sync = false, shmem_size = 0) :
    JACC.parallel_for(range = n, f = f, args = args, threads = threads, sync = false, shmem_size = 0)

function moving_inversion(e, mem, base, mem_size, p1::UInt64)
    p2 = ~p1
    n = mem_size ÷ 8
    launch(n, kernel_write, (mem, p1))
    for i in 1:10
        launch(n, kernel_read_write, (mem, base, p1, p2, eargs(e)...))
        p1 = p2
        p2 = ~p1
    end
    launch(n, kernel_read, (mem, base, p1, eargs(e)...))
    check(e)
end

function test5(e, mem32, base, mem_size)
    launch(mem_size ÷ 64, kernel5_init, (mem32,))
    launch(mem_size ÷ BLOCKSIZE, kernel5_move, (mem32,), threads = 64)
    launch(mem_size ÷ 8, kernel5_check, (mem32, base, eargs(e)...))
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        return 1
    end
    repeat = parse(Int, args[1])

    println("Note: x indicates an error and . indicates no error when running each test")

    e = Errs(JACC.zeros(UInt32, 1), JACC.array(UInt64, MAX_ERR_RECORD_COUNT),
             JACC.array(UInt64, MAX_ERR_RECORD_COUNT), JACC.array(UInt64, MAX_ERR_RECORD_COUNT),
             JACC.array(UInt64, MAX_ERR_RECORD_COUNT))

    # 2GB
    mem_size = 2 * 1024 * 1024 * 1024
    mem = JACC.array(UInt64, mem_size ÷ 8)
    mem32 = reinterpret(UInt32, mem)
    base = UInt64(UInt(pointer(mem)))
    nchunks = mem_size ÷ BLOCKSIZE

    print("\ntest0: ")
    for i in 1:repeat
        launch(nchunks, kernel0_write, (mem,), threads = 64)
        launch(nchunks, kernel0_read, (mem, base, eargs(e)...), threads = 64)
    end
    check(e)

    print("\ntest1: ")
    for i in 1:repeat
        launch(mem_size ÷ 8, kernel1_write, (mem, base))
        launch(mem_size ÷ 8, kernel1_read, (mem, base, eargs(e)...))
    end
    check(e)

    print("\ntest2: ")
    for i in 1:repeat
        p1 = UInt64(0)
        p2 = ~p1
        moving_inversion(e, mem, base, mem_size, p1)
        moving_inversion(e, mem, base, mem_size, p2)
    end

    print("\ntest3: ")
    for i in 1:repeat
        p1 = 0x8080808080808080
        p2 = ~p1
        moving_inversion(e, mem, base, mem_size, p1)
        moving_inversion(e, mem, base, mem_size, p2)
    end

    print("\ntest4: ")
    g = CRand(123)
    for i in 1:repeat
        p1 = UInt64(crand(g))
        p1 = (p1 << 32) | UInt64(crand(g))
        moving_inversion(e, mem, base, mem_size, p1)
    end

    print("\ntest5: ")
    # JIT warm-up of the test5 kernels on two chunks (errors, if any, are real)
    test5(e, mem32, base, 2 * BLOCKSIZE)
    time = elapsed_ns() do
        for i in 1:repeat
            test5(e, mem32, base, mem_size)
        end
    end
    check(e)

    @printf("\nAverage kernel execution time (test5): %f (s)\n", (Float32(time) * 1.0f-9) / Float32(repeat))
    return 0
end

exit(main(ARGS))
