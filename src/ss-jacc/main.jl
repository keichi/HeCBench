# ss: case-insensitive string search (AMD APP StringSearch sample).
# Ported from ss-omp, output and checks as in ss-cuda.
# Usage: julia --project=../jacc-common main.jl <path to file> <substring> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# The CUDA kernels give each work-group SEARCH_BYTES_PER_WORKITEM * LOCAL_SIZE
# search positions; the load-balance kernel filters candidates through shared
# stacks (2 chars, then 8 more, then the rest) and both count matches with a
# shared atomic counter per work-group. Here every search position is one work
# item that compares the pattern (stopping at the first mismatch, which is what
# the filter levels amount to) and appends a match to its work-group's region of
# the result buffer with a global atomic counter per work-group, cleared before
# each launch. Same output layout (per-group counts + regions) as CUDA.

const LOCAL_SIZE = 256
const SEARCH_BYTES_PER_WORKITEM = 512

@inline tolower_c(x::UInt8) = (UInt8('A') <= x <= UInt8('Z')) ? x - UInt8('A') + UInt8('a') : x
toupper_c(x::UInt8) = (UInt8('a') <= x <= UInt8('z')) ? x - UInt8('a') + UInt8('A') : x

# pattern holds the lowered pattern (the kernels lower it into shared memory)
@inline function search_kernel(i, text, pattern, plen::UInt32, result, count, searchLenPerWG::UInt32)
    pos = (i - 1) % UInt32
    l = UInt32(0)
    @inbounds while l < plen
        tolower_c(text[pos + l + UInt32(1)]) != pattern[l + UInt32(1)] && return nothing
        l += UInt32(1)
    end
    wg = pos ÷ searchLenPerWG
    old = (@inbounds JACC.@atomic :monotonic count[wg + UInt32(1)] += UInt32(1)) - UInt32(1)
    @inbounds result[wg * searchLenPerWG + old + UInt32(1)] = pos
    return nothing
end

function verify(resultCount, workGroupCount, result, searchLenPerWG, cpuResults)
    cnt = Int(resultCount[1])
    for i in 2:workGroupCount
        found = Int(resultCount[i])
        if found > 0
            copyto!(result, cnt + 1, result, (i - 1) * searchLenPerWG + 1, found)
            cnt += found
        end
    end
    sort!(view(result, 1:cnt))
    print("Device: found $cnt times\n")
    if cnt == length(cpuResults) && view(result, 1:cnt) == cpuResults
        print("Passed!\n\n")
    else
        print("Failed\n\n")
    end
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <path to file> <substring> <repeat>\n", PROGRAM_FILE)
        exit(255)
    end
    file = args[1]
    subStr = Vector{UInt8}(codeunits(args[2]))
    iterations = something(tryparse(Int32, args[3]), Int32(0))
    if iterations < 1
        print("Error, iterations cannot be 0 or negative. Exiting..\n")
        exit(255)
    end
    if !isfile(file)
        print("\n Unable to open file: $file\n")
        exit(255)
    end
    text = read(file)
    textLength = length(text)
    subStrLength = length(subStr)
    if subStrLength == 0
        print("\nError: Sub-String not specified...\n")
        exit(255)
    end
    if textLength < subStrLength
        print("\nText size less than search pattern ($textLength < $subStrLength)\n")
        exit(255)
    end
    # ENABLE_2ND_LEVEL_FILTER
    if subStrLength != 1 && subStrLength <= 16
        print("\nSearch pattern size should be longer than 16\n")
        exit(255)
    end
    print("Search Pattern : ", args[2], "\n")

    # reference: Boyer-Moore-Horspool on the host
    cpuResults = UInt32[]
    last = subStrLength - 1
    badCharSkip = fill(subStrLength, 256)
    for scan in 0:last-1
        c = subStr[scan + 1]
        badCharSkip[toupper_c(c) + 1] = last - scan
        badCharSkip[tolower_c(c) + 1] = last - scan
    end
    curPos = 0
    while textLength - curPos > last
        p = last
        scan = last + curPos
        while toupper_c(text[scan + 1]) == toupper_c(subStr[p + 1])
            p -= 1
            if scan == curPos
                push!(cpuResults, curPos)
                break
            end
            scan -= 1
        end
        curPos += scan == curPos ? 1 : badCharSkip[text[last + curPos + 1] + 1]
    end
    print("CPU: found $(length(cpuResults)) times\n")

    textBuf = JACC.array(text)
    subStrBuf = JACC.array(tolower_c.(subStr))
    totalSearchPos = textLength - subStrLength + 1
    searchLenPerWG = SEARCH_BYTES_PER_WORKITEM * LOCAL_SIZE
    workGroupCount = (totalSearchPos + searchLenPerWG - 1) ÷ searchLenPerWG
    resultCount = Vector{UInt32}(undef, workGroupCount)
    result = Vector{UInt32}(undef, totalSearchPos)
    resultCountBuf = JACC.array(UInt32, workGroupCount)
    resultBuf = JACC.array(UInt32, totalSearchPos)

    launch() = begin
        fill!(resultCountBuf, UInt32(0))
        JACC.parallel_for(range = totalSearchPos, f = search_kernel,
                          args = (textBuf, subStrBuf, UInt32(subStrLength), resultBuf,
                                  resultCountBuf, UInt32(searchLenPerWG)),
                          sync = false, shmem_size = 0)
    end
    reps = Ref(1)
    work = () -> for i in 1:reps[]
        launch()
    end
    elapsed_ns(work)   # warm-up (JIT)
    reps[] = iterations

    if subStrLength == 1
        print("\nRun only Naive-Kernel version of String Search for pattern size = 1\n")
        print("\nExecuting String search naive for $iterations iterations\n")
    else
        print("\nExecuting String search with load balance for $iterations iterations\n")
    end
    time = Float64(elapsed_ns(work))
    copyto!(resultCount, resultCountBuf)
    copyto!(result, resultBuf)
    verify(resultCount, workGroupCount, result, searchLenPerWG, cpuResults)

    @printf("Average kernel execution time: %f (us)\n", (time * 1e-3) / iterations)
end

main(ARGS)
