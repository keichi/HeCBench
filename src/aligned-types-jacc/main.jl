# aligned-types: per-element copy throughput of aligned and misaligned structures.
# Ported from aligned-types-cuda. Usage: julia --project=../jacc-common main.jl
#
# Julia has no __align__: a plain struct gets the alignment of its widest field
# (the C "misaligned" types), and the aligned types are built from
# NTuple{N, VecElement} (LLVM vectors, aligned to their size), which gives the
# same wide loads/stores as the CUDA __align__ types.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# Misaligned types
const uchar_misaligned = UInt8
const ushort_misaligned = UInt16
struct uchar4_misaligned; r::UInt8; g::UInt8; b::UInt8; a::UInt8; end
struct uint2_misaligned; l::UInt32; a::UInt32; end
struct uint3_misaligned; r::UInt32; g::UInt32; b::UInt32; end
struct uint4_misaligned; r::UInt32; g::UInt32; b::UInt32; a::UInt32; end
struct uint8_misaligned; c1::uint4_misaligned; c2::uint4_misaligned; end

# Aligned types
const uchar4_aligned = NTuple{4, VecElement{UInt8}}    # __align__(4)
const uint_aligned = UInt32
const uint2_aligned = NTuple{2, VecElement{UInt32}}    # __align__(8)
const uint3_aligned = NTuple{4, VecElement{UInt32}}    # __align__(16): r, g, b + padding
const uint4_aligned = NTuple{4, VecElement{UInt32}}    # __align__(16)
struct uint8_aligned; c1::uint4_aligned; c2::uint4_aligned; end  # __align__(16)

const MEM_SIZE = 50000000
const NUM_ITERATIONS = 1000

# Load and store with the element type's own alignment, as C does. Plain
# indexing assumes the element size and merged the misaligned structs' fields
# into wide accesses (nvcc emits one access per field for them).
@inline function testKernel(pos, d_odata, d_idata)
    al = Val(Base.datatype_alignment(eltype(d_idata)))
    unsafe_store!(pointer(d_odata), unsafe_load(pointer(d_idata), pos, al), pos, al)
    return nothing
end

# Compare only the packed part of each element (padding bytes carry no data).
function testCPU(h_odata, h_idata, numElements, elemSize, packedElementSize)
    for pos in 0:(numElements - 1), i in 1:packedElementSize
        h_idata[pos * elemSize + i] != h_odata[pos * elemSize + i] && return 0
    end
    return 1
end

function runTest(::Type{TData}, d_idata, d_odata, h_idataCPU, h_odataGPU, packedElementSize,
                 memory_size) where {TData}
    totalMemSizeAligned = memory_size - memory_size % sizeof(TData)
    numElements = memory_size ÷ sizeof(TData)

    # Clean output buffer before current test
    fill!(d_odata, 0x00)
    src = reinterpret(TData, view(d_idata, 1:totalMemSizeAligned))
    dst = reinterpret(TData, view(d_odata, 1:totalMemSizeAligned))
    launch() = JACC.parallel_for(range = numElements, f = testKernel, args = (dst, src),
                                 threads = 256, sync = false, shmem_size = 0)
    launch()  # JIT warm-up (the original has none); it writes the same copy

    t = elapsed_ns() do
        for _ in 1:NUM_ITERATIONS
            launch()
        end
    end
    gpuTime = t * 1e-9 / NUM_ITERATIONS

    @printf("Avg. time: %f ms / Copy throughput: %f GB/s.\n", gpuTime * 1000,
            totalMemSizeAligned / (gpuTime * 1073741824.0))

    # Read back GPU results and run validation
    copyto!(h_odataGPU, d_odata)
    flag = testCPU(h_odataGPU, h_idataCPU, numElements, sizeof(TData), packedElementSize)

    @printf("\tTEST %s\n", flag != 0 ? "PASS" : "FAIL")
    return flag == 0 ? 1 : 0
end

function main()
    nTotalFailures = 0

    @printf("[%s] - Starting...\n", PROGRAM_FILE)

    @printf("Allocating memory...\n")
    MemorySize = MEM_SIZE & 0xffffff00  # force multiple of 256 bytes
    h_idataCPU = Vector{UInt8}(undef, MemorySize)
    h_odataGPU = Vector{UInt8}(undef, MemorySize)

    d_idata = JACC.array(UInt8, MemorySize)
    d_odata = JACC.array(UInt8, MemorySize)

    @printf("Generating host input data array...\n")
    for i in 0:(MemorySize - 1)
        h_idataCPU[i + 1] = ((i & 0xFF) + 1) % UInt8
    end

    @printf("Uploading input data to GPU memory...\n")
    copyto!(d_idata, h_idataCPU)

    run(T, packed) = runTest(T, d_idata, d_odata, h_idataCPU, h_odataGPU, packed, MemorySize)

    @printf("Testing misaligned types...\n")
    @printf("uchar_misaligned...\n");  nTotalFailures += run(uchar_misaligned, 1)
    @printf("uchar4_misaligned...\n"); nTotalFailures += run(uchar4_misaligned, 4)
    @printf("uchar4_aligned...\n");    nTotalFailures += run(uchar4_aligned, 4)
    @printf("ushort_misaligned...\n"); nTotalFailures += run(ushort_misaligned, 2)
    @printf("uint_aligned...\n");      nTotalFailures += run(uint_aligned, 4)
    @printf("uint2_misaligned...\n");  nTotalFailures += run(uint2_misaligned, 8)
    @printf("uint2_aligned...\n");     nTotalFailures += run(uint2_aligned, 8)
    @printf("uint3_misaligned...\n");  nTotalFailures += run(uint3_misaligned, 12)
    @printf("uint3_aligned...\n");     nTotalFailures += run(uint3_aligned, 12)
    @printf("uint4_misaligned...\n");  nTotalFailures += run(uint4_misaligned, 16)
    @printf("uint4_aligned...\n");     nTotalFailures += run(uint4_aligned, 16)
    @printf("uint8_misaligned...\n");  nTotalFailures += run(uint8_misaligned, 32)
    @printf("uint8_aligned...\n");     nTotalFailures += run(uint8_aligned, 32)

    @printf("\n[alignedTypes] -> Test Results: %d Failures\n", nTotalFailures)

    @printf("Shutting down...\n")
    if nTotalFailures != 0
        @printf("Test failed!\n")
        exit(1)
    end
    @printf("Test passed\n")
end

main()
