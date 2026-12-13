# lfib4: Marsaglia's LFIB4 lagged Fibonacci generator x[k] = x[k-55] +
# x[k-119] + x[k-179] + x[k-256] (mod 2^32), computed on the host and on the
# device split into r columns of s entries. Ported from lfib4-cuda.
# Usage: julia --project=../jacc-common main.jl <n>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const P1 = Int32(55)
const P2 = Int32(119)
const P3 = Int32(179)
const P4 = Int32(256)
const LWDR = Int32(32)
const LKNB = Int32(8)

function LFIB4(n, x)
    @inbounds for k in P4+1:n
        x[k] = x[k-P1] + x[k-P2] + x[k-P3] + x[k-P4]
    end
end

# The kernels keep CUDA's shared-memory recurrence: JACC.shared buffers and a
# sync_workgroup at each __syncthreads. Only one warp (LWDR lanes) per column
# computes in CUDA, the other 224 threads of its 256-thread blocks only copy:
# here firstColGPU and colYGPU run one block of LWDR work items, each copying
# 8 positions (barriers of one warp), and colsGPU keeps LKNB columns per
# block, one warp each, with each warp copying its own column. Shared and
# global indices are 0-based + 1.
const NQ = P4 ÷ LWDR   # positions per work item in a P4 chunk

# firstColGPU: column 0
function firstcol_kernel(i, x, s::Int32)
    cx = shared_inline(SharedZeros{UInt32,2 * 256}())
    lane = (i - 1) % Int32
    for q in Int32(0):NQ-Int32(1)
        p = q * LWDR + lane
        @inbounds cx[p+1] = x[p+1]
    end
    JACC.sync_workgroup()
    for k in Int32(1):s÷P4-Int32(1)
        for q in Int32(0):NQ-Int32(1)
            j = P4 + q * LWDR + lane + Int32(1)
            @inbounds cx[j] = cx[j-P1] + cx[j-P2] + cx[j-P3] + cx[j-P4]
            JACC.sync_workgroup()
        end
        for q in Int32(0):NQ-Int32(1)
            p = q * LWDR + lane
            @inbounds v = cx[P4+p+1]
            @inbounds cx[p+1] = v
            @inbounds x[k*P4+p+1] = v
        end
        JACC.sync_workgroup()
    end
    return nothing
end

# colYGPU: impulse response of the recurrence (y starts as 0..0, 1, 0..0)
function coly_kernel(i, y, s::Int32)
    cy = shared_inline(SharedZeros{UInt32,3 * 256}())
    lane = (i - 1) % Int32
    A = Int32(2) * P4   # ay = cy + 2 P4
    for q in Int32(0):NQ-Int32(1)
        p = q * LWDR + lane
        @inbounds cy[A+p+1] = y[A+p+1]
    end
    JACC.sync_workgroup()
    for k in Int32(0):s÷P4-Int32(1)
        for q in Int32(0):NQ-Int32(1)
            p = q * LWDR + lane
            @inbounds cy[p+1] = cy[p+P4+1]
            @inbounds cy[p+P4+1] = cy[A+p+1]
        end
        JACC.sync_workgroup()
        for q in Int32(0):NQ-Int32(1)
            j = A + q * LWDR + lane + Int32(1)
            @inbounds cy[j] = cy[j-P1] + cy[j-P2] + cy[j-P3] + cy[j-P4]
            JACC.sync_workgroup()
        end
    end
    for q in Int32(0):NQ-Int32(1)
        p = q * LWDR + lane
        @inbounds y[A+p+1] = cy[A+p+1]
        @inbounds y[P4+p+1] = cy[P4+p+1]
        @inbounds y[p+1] = cy[p+1]
    end
    return nothing
end

# lastEntGPU: last P4 entries of every column from the previous column's last
# P4 entries; one block of 2 P4 work items. a0[3P4], b0, c0, d0[2P4] packed.
const A0 = Int32(0)
const B0 = Int32(3 * 256)
const C0 = Int32(5 * 256)
const D0 = Int32(7 * 256)

function lastent_kernel(i, x, y, s::Int32, r::Int32)
    sh = shared_inline(SharedZeros{UInt32,9 * 256}())
    myid = (i - 1) % Int32
    @inbounds sh[A0+myid+1] = y[myid+1]
    JACC.sync_workgroup()
    if myid < P4
        @inbounds sh[A0+myid+2P4+1] = y[myid+2P4+1]
    end
    JACC.sync_workgroup()
    @inbounds v = sh[A0+P4+myid+1]   # a[myid], a = a0 + P4
    @inbounds sh[B0+myid+1] = v
    @inbounds sh[C0+myid+1] = v
    @inbounds sh[D0+myid+1] = v
    JACC.sync_workgroup()
    @inbounds sh[B0+myid+1] += sh[A0+P4-(P4-P3)+myid+1]
    JACC.sync_workgroup()
    @inbounds sh[C0+myid+1] += sh[A0+P4-(P3-P2)+myid+1] + sh[A0+P4-(P4-P2)+myid+1]
    JACC.sync_workgroup()
    @inbounds sh[D0+myid+1] += sh[A0+P4-(P2-P1)+myid+1] + sh[A0+P4-(P3-P1)+myid+1] +
                               sh[A0+P4-(P4-P1)+myid+1]
    JACC.sync_workgroup()

    a = A0 + Int32(2) * P4   # a += P4
    b = B0 + P4
    c = C0 + P4
    d = D0 + P4
    for ii in Int32(1):r-Int32(1)
        xc = ii * s   # 0-based offset of column ii
        if myid < P4
            tmp = UInt32(0)
            @inbounds for k in Int32(0):P4-P3-Int32(1)
                tmp += x[xc-P4+k+1] * sh[a+myid-k+1]
            end
            @inbounds for k in Int32(0):P3-P2-Int32(1)
                tmp += x[xc-P3+k+1] * sh[b+myid-k+1]
            end
            @inbounds for k in Int32(0):P2-P1-Int32(1)
                tmp += x[xc-P2+k+1] * sh[c+myid-k+1]
            end
            @inbounds for k in Int32(0):P1-Int32(1)
                tmp += x[xc-P1+k+1] * sh[d+myid-k+1]
            end
            @inbounds x[xc+s-P4+myid+1] = tmp
        end
        JACC.sync_workgroup()
    end
    return nothing
end

# colsGPU: all but the last chunk of columns 1..r-1, from the previous
# column's last P4 entries; one warp of LWDR work items per column, CPB
# columns per block
function cols_kernel(i, x, s::Int32, r::Int32, ::Val{CPB}) where {CPB}
    cx = shared_inline(SharedZeros{UInt32,CPB * 2 * 256}())
    blk, t = divrem((i - 1) % Int32, Int32(CPB) * LWDR)
    w, lane = divrem(t, LWDR)
    col = blk * Int32(CPB) + w + Int32(1)
    active = col < r
    base = w * Int32(2) * P4
    if active
        for q in Int32(0):NQ-Int32(1)
            p = q * LWDR + lane
            @inbounds cx[base+p+1] = x[col*s-P4+p+1]
        end
    end
    JACC.sync_workgroup()
    for k in Int32(0):s÷P4-Int32(2)
        for q in Int32(0):NQ-Int32(1)
            if active
                j = base + P4 + q * LWDR + lane + Int32(1)
                @inbounds cx[j] = cx[j-P1] + cx[j-P2] + cx[j-P3] + cx[j-P4]
            end
            JACC.sync_workgroup()
        end
        if active
            for q in Int32(0):NQ-Int32(1)
                p = q * LWDR + lane
                @inbounds v = cx[base+P4+p+1]
                @inbounds cx[base+p+1] = v
                @inbounds x[col*s+k*P4+p+1] = v
            end
        end
        JACC.sync_workgroup()
    end
    return nothing
end

function gLFIB4(x, s::Int32, r::Int32, seed)
    copyto!(x, 1, seed, 1, Int(P4))

    y = JACC.array(UInt32, 3 * Int(P4))
    yinit = zeros(UInt32, P4)
    yinit[1] = 1
    copyto!(y, 2 * Int(P4) + 1, yinit, 1, Int(P4))
    # CUDA's legacy default stream orders these copies before the launches on
    # cstr1/cstr2; JACC's created streams do not wait for the default stream
    JACC.synchronize()

    cstr1 = JACC.create_stream()
    cstr2 = JACC.create_stream()

    JACC.parallel_for(range = Int(LWDR), f = firstcol_kernel, args = (x, s), sync = false,
                      threads = Int(LWDR), shmem_size = 2 * 256 * 4, stream = cstr1)
    JACC.parallel_for(range = Int(LWDR), f = coly_kernel, args = (y, s), sync = false,
                      threads = Int(LWDR), shmem_size = 3 * 256 * 4, stream = cstr2)

    JACC.synchronize(stream = cstr1)
    JACC.synchronize(stream = cstr2)

    JACC.parallel_for(range = 2 * Int(P4), f = lastent_kernel, args = (x, y, s, r), sync = false,
                      threads = 2 * Int(P4), shmem_size = 9 * 256 * 4)
    if r > 1
        CPB = Int(LKNB)
        nb = (Int(r) - 1 + CPB - 1) ÷ CPB
        JACC.parallel_for(range = nb * CPB * Int(LWDR), f = cols_kernel, args = (x, s, r, Val(CPB)),
                          sync = false, threads = CPB * Int(LWDR), shmem_size = CPB * 2 * 256 * 4)
    end

    finalize(cstr1)
    finalize(cstr2)
    JACC.synchronize()   # cudaFree(y) synchronizes the device
    finalize(y)
end

timed_gLFIB4(x, s, r, seed) = elapsed_ns(() -> gLFIB4(x, s, r, seed))

function main(args)
    if length(args) < 1
        @printf("Usage: ./main <n>\n")
        exit(1)
    end
    n = parse(UInt32, args[1])

    g = CRand(1234)

    # JIT warm-up of the device path on a small instance (not in the original)
    let s = Int32(4 * 256), r = Int32(16)
        xw = JACC.array(UInt32, Int(s) * Int(r))
        timed_gLFIB4(xw, s, r, UInt32.(collect(1:Int(P4))))
        finalize(xw)
    end

    x = Vector{UInt32}(undef, n)

    r = UInt32(16)
    while r <= 4096
        s = UInt32(0)
        if s == 0
            s = n ÷ r
            s -= (s % UInt32(256) == 0 ? UInt32(0) : s % UInt32(256))
            while s * r < n
                r += UInt32(1)
            end
        end

        @printf("n=%d r=%d s=%d\n", n % Int32, r % Int32, s % Int32)

        z = Vector{UInt32}(undef, Int(r) * Int(s))
        for k in 1:P4
            x[k] = z[k] = crand(g) % UInt32
        end

        start = time_ns()
        LFIB4(Int(n), x)
        host_time = Float32((time_ns() - start) * 1e-9)

        x_d = JACC.array(UInt32, Int(r) * Int(s))

        seed = z[1:P4]
        GC.gc()   # free the previous z now, not inside the timed region (~0.5 s)
        device_time = Float32(timed_gLFIB4(x_d, s % Int32, r % Int32, seed) * 1e-9)
        @printf("r = %d | host time = %f | device time = %f | speedup = %.1f ",
                r % Int32, host_time, device_time, host_time / device_time)

        copyto!(z, 1, x_d, 1, Int(n))

        ok = true
        for i in 1:Int(n)
            if x[i] != z[i]
                ok = false
                break
            end
        end
        @printf("check = %s\n", ok ? "PASS" : "FAIL")

        z = nothing
        finalize(x_d)
        r *= UInt32(2)
    end
end

main(ARGS)
