import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const latencyMemAccessCnt = UInt64(1000000) # 1M total read accesses to gauge latency
const _2MiB = UInt32(2 * 1024 * 1024)
const strideLen = UInt32(16) # cacheLine size 128 Bytes, 16 words

# JACC has no device pointers: a node holds the 0-based index of the next node
# (same 8-byte size, so the same stride and buffer footprint).
function initBuffer(buffer, buffer_size)
    n_ptrs = buffer_size ÷ sizeof(UInt64)
    host = Vector{UInt64}(undef, n_ptrs)
    for i in UInt64(0):n_ptrs-1
        host[i+1] = (i + strideLen) % n_ptrs
    end
    # The original copies node by node (cudaMemcpy per node); one copy here.
    copyto!(buffer, host)
end

@inline function ptrChasingKernel(b, data, accesses, targetBlock)
    if b - 1 != targetBlock
        return nothing
    end
    p = UInt64(0)
    for i in UInt32(1):accesses
        @inbounds p = data[p+1]
    end
    # Never true, but keeps the chase from being optimised away.
    if p == typemax(UInt64)
        @inbounds data[1] = UInt64(0)
    end
    return nothing
end

function latencyPtrChaseKernel(data, memAccessCnt, smCount)
    latencySum = 0.0
    # JIT warm-up (not in the original).
    JACC.parallel_for(range = smCount, f = ptrChasingKernel,
                      args = (data, UInt32(1), UInt32(0)), threads = 1, shmem_size = 0)
    JACC.synchronize()
    for targetBlock in UInt32(0):UInt32(smCount - 1)
        latencySum += elapsed_ns() do
            JACC.parallel_for(range = smCount, f = ptrChasingKernel,
                              args = (data, UInt32(memAccessCnt), targetBlock),
                              threads = 1, shmem_size = 0, sync = false)
        end
    end
    return latencySum / (memAccessCnt * smCount) # finalLatencyPerAccessNs
end

function main()
    buffer_size = _2MiB
    buffer = JACC.array(UInt64, buffer_size ÷ sizeof(UInt64))
    initBuffer(buffer, buffer_size)

    # JACC has no device attributes: multiProcessorCount of the RTX 3060
    # unless SM_COUNT is set.
    smCount = parse(Int, get(ENV, "SM_COUNT", "28"))
    lat = latencyPtrChaseKernel(buffer, latencyMemAccessCnt, smCount)

    @printf("Latency per access on device: %lf (ns)\n", lat)
end

main()
