# cm: connectivity map (sscMap) query processing with random-signature p-values.
# Ported from cm-cuda (cm-omp reads "query/" and prompts for input; -cuda is followed).
# Usage: julia --project=../jacc-common main.jl <absolute data directory>
# (as in the original, a relative directory fails: it is re-entered after each chdir)
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const U133AArrayLength = 22283
const subDirQueries = "queries/"
const subDirResults = "Results/"
const subDirFiles = "reffiles-tab/"
const separator = '_'
const threadsPerBlock = 128
const defaultRandomGenerations = 100000
const defaultENFP = 1
const defaultCompoundChoice = 1

# ---------------------------------------------------------------- directories and files

changeToDirectory(p) = try
    cd(p); 0
catch
    -1
end
changeToSubDirectory(base, sub) = changeToDirectory(base) == 0 ? changeToDirectory(sub) : -1

function getFilesInDirectory(dir, ext)
    files = String[]
    for f in readdir(dir)
        (sizeof(f) < sizeof(ext) || startswith(f, ".")) && continue
        endswith(f, ext) && push!(files, f)
    end
    return sort!(files)  # std::sort on std::string: byte order
end

# `ss >> str >> regulationNum` over each line
function parseQueryFile(fname)
    names = String[]; regs = Int32[]
    for line in eachline(fname)
        (startswith(line, "#") || startswith(line, "AffyProbeSetID") || startswith(line, "uniqueID")) && continue
        b = codeunits(line); p = 1; n = length(b)
        isws(c) = c == 0x20 || 0x09 <= c <= 0x0d
        while true
            while p <= n && isws(b[p]); p += 1; end
            p > n && break
            s = p
            while p <= n && !isws(b[p]); p += 1; end
            str = String(b[s:p-1])
            while p <= n && isws(b[p]); p += 1; end
            q = p
            (q <= n && (b[q] == UInt8('-') || b[q] == UInt8('+'))) && (q += 1)
            d = q
            while q <= n && UInt8('0') <= b[q] <= UInt8('9'); q += 1; end
            q == d && break
            push!(regs, parse(Int32, String(b[p:q-1])))
            push!(names, str)
            p = q
        end
    end
    return names, regs
end

function parseDrugInfoFromFilename(fname, compoundChoice)
    # getline with '_' three times, then up to '.'
    rest = fname
    function field(delim)
        k = findfirst(==(delim), rest)
        if k === nothing
            f = rest; rest = ""
        else
            f = rest[1:prevind(rest, k)]; rest = rest[nextind(rest, k):end]
        end
        return f
    end
    drug = field(separator); dose = field(separator); cellLine = field(separator); cellNo = field('.')
    compoundChoice == 2 && return drug * "_" * dose
    compoundChoice == 3 && return drug * "_" * dose * "_" * cellLine
    compoundChoice == 4 && return drug * "_" * dose * "_" * cellLine * "_" * cellNo
    return drug
end

# line starts (after the header line) of a .tab file
function tab_lines(bytes)
    p = something(findfirst(==(UInt8('\n')), bytes), length(bytes)) + 1
    return p
end

function populateRefGeneNameList(fname)
    bytes = read(fname)
    p = tab_lines(bytes)
    names = Vector{String}(undef, U133AArrayLength)
    for j in 1:U133AArrayLength
        e = p
        while e <= length(bytes) && bytes[e] != UInt8('\n'); e += 1; end
        t = p
        while t < e && bytes[t] != UInt8('\t'); t += 1; end
        names[j] = String(bytes[p:t-1])
        p = e + 1
    end
    return names
end

# atoi of everything from the first tab on
function populateRefRegulationValues!(refRegNum, fname, addToCurrent)
    bytes = read(fname)
    p = tab_lines(bytes)
    n = length(bytes)
    @inbounds for j in 1:U133AArrayLength
        while p <= n && bytes[p] != UInt8('\t') && bytes[p] != UInt8('\n'); p += 1; end
        p += 1
        while p <= n && (bytes[p] == 0x20 || bytes[p] == 0x09); p += 1; end
        neg = false
        if p <= n && (bytes[p] == UInt8('-') || bytes[p] == UInt8('+'))
            neg = bytes[p] == UInt8('-'); p += 1
        end
        v = Int32(0)
        while p <= n && UInt8('0') <= bytes[p] <= UInt8('9')
            v = v * Int32(10) + Int32(bytes[p] - UInt8('0')); p += 1
        end
        neg && (v = -v)
        refRegNum[j] = addToCurrent ? refRegNum[j] + v : v
        while p <= n && bytes[p] != UInt8('\n'); p += 1; end
        p += 1
    end
end

function writeOutputFileHeader(io, sigFilename, randomGenerations, names, regs)
    print(io, "This is the output file for signature: \t ", sigFilename, "\n")
    print(io, "The number of random generations to generate the P-value: \t ", randomGenerations, "\n")
    print(io, "The array size is for U133A :\t ", U133AArrayLength, "\n")
    print(io, "\n")
    print(io, "The signature input was: ", sigFilename, "\n")
    print(io, "The signature length was: ", length(names), "\n")
    for k in eachindex(names)
        print(io, names[k], "\t ", regs[k], "\n")
    end
    print(io, "\n")
end

# ---------------------------------------------------------------- kernels

struct ZeroTemplate <: AbstractVector{Int32} end
Base.size(::ZeroTemplate) = (threadsPerBlock,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

# shared-memory tree reduction of each block's per-thread values (CUDA's cache[])
@inline function block_reduce_store!(out, temp::Int32, i, tmpl)
    cache = shared_inline(tmpl)
    T = Int32(threadsPerBlock)
    ci = (i - 1) % Int32 % T + Int32(1)
    @inbounds cache[ci] = temp
    JACC.sync_workgroup()
    k = T ÷ Int32(2)
    while k != 0
        if ci <= k
            @inbounds cache[ci] += cache[ci+k]
        end
        JACC.sync_workgroup()
        k ÷= Int32(2)
    end
    ci == 1 && (@inbounds out[(i - 1) % Int32 ÷ T + Int32(1)] = cache[1])
    return nothing
end

@inline function computeDotProductHelper(i, result, v1, v2, vLength::Int32, nthreads::Int32, tmpl)
    tid = (i - 1) % Int32
    temp = Int32(0)
    while tid < vLength
        @inbounds temp += v1[tid+1] * v2[tid+1]
        tid += nthreads
    end
    block_reduce_store!(result, temp, i, tmpl)
end

@inline function countAboveThresholdHelper(i, counter, array, threshold::Float32, arrayLength::Int32,
                                           nthreads::Int32, tmpl)
    tid = (i - 1) % Int32
    ptemp = Int32(0)
    while tid < arrayLength
        @inbounds array[tid+1] > threshold && (ptemp += Int32(1))
        tid += nthreads
    end
    block_reduce_store!(counter, ptemp, i, tmpl)
end

@inline function computeRandomConnectionScores(i, random, reffile, output, M::Int32, UCmax::Float32,
                                               setSize::Int32, nRandomGenerations::Int32)
    temp = 0.0f0
    idx = (i - 1) % Int32
    idx < nRandomGenerations || return nothing
    col = idx
    while col < M
        @inbounds n = 1.0f0 - random[col+1]
        regulateFactor = 1.0f0 / Float32(setSize)
        if n >= 0.5f0
            regulateFactor = -regulateFactor
            n -= 0.5f0
        end
        # __float2int_rd(n * U133AArrayLength * 2): nvcc emits FMUL + FFMA, i.e. x + x with
        # one product fused (SASS); the plain product misplaced 18 rows of random10's p-values
        x = n * Float32(U133AArrayLength)
        rangeInArray = unsafe_trunc(Int32, floor(fma(n, Float32(U133AArrayLength), x)))
        @inbounds temp = muladd(Float32(reffile[rangeInArray+1]), regulateFactor, temp)  # nvcc fuses
        col += nRandomGenerations
    end
    @inbounds output[idx+1] = temp / UCmax
    return nothing
end

function computeDotProduct(d_temp, d_v1, d_v2, vLength, blockSize, h_temp)
    JACC.parallel_for(range = blockSize * threadsPerBlock, f = computeDotProductHelper,
                      threads = threadsPerBlock,
                      args = (d_temp, d_v1, d_v2, Int32(vLength), Int32(blockSize * threadsPerBlock),
                              ZeroTemplate()),
                      sync = false, shmem_size = threadsPerBlock * sizeof(Int32))
    copyto!(h_temp, 1, d_temp, 1, blockSize)
    dot = 0.0
    for z in 1:blockSize
        dot += h_temp[z]
    end
    return dot
end

function computePValueHelper(nAboveThreshold::Float64, nRandomGenerations)
    pValueR = 0.0; pValueL = 0.0; pValue = 0.0
    if nAboveThreshold < 1
        pValueL = 0.5 / nRandomGenerations
        pValueR = (nRandomGenerations - 0.5) / nRandomGenerations
    elseif nAboveThreshold > nRandomGenerations - 1
        pValueR = 0.5 / nRandomGenerations
        pValueL = (nRandomGenerations - 0.5) / nRandomGenerations
    else
        pValueL = nAboveThreshold / nRandomGenerations
        pValueR = (nRandomGenerations - nAboveThreshold) / nRandomGenerations
    end
    pValueR < pValueL && (pValue = pValueR * 2)
    pValueR > pValueL && (pValue = pValueL * 2)
    return pValue
end

function computePValue(nRandomGenerations, averageSetScore, setSize, signatureByRNGs, UCmax,
                       d_random, d_ref, d_added, d_acc, h_acc)
    blocksPerGrid = cld(nRandomGenerations, threadsPerBlock)
    JACC.parallel_for(range = blocksPerGrid * threadsPerBlock, f = computeRandomConnectionScores,
                      threads = threadsPerBlock,
                      args = (d_random, d_ref, d_added, Int32(signatureByRNGs), Float32(UCmax),
                              Int32(setSize), Int32(nRandomGenerations)),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = blocksPerGrid * threadsPerBlock, f = countAboveThresholdHelper,
                      threads = threadsPerBlock,
                      args = (d_acc, d_added, Float32(averageSetScore), Int32(nRandomGenerations),
                              Int32(blocksPerGrid * threadsPerBlock), ZeroTemplate()),
                      sync = false, shmem_size = threadsPerBlock * sizeof(Int32))
    copyto!(h_acc, 1, d_acc, 1, blocksPerGrid)
    s = Int32(0)
    for k in 1:blocksPerGrid
        s += h_acc[k]
    end
    return computePValueHelper(Float64(s), nRandomGenerations)
end

computeUCMax(sigNGenes, nGenesTotal) =
    Float64(Int32(sigNGenes) * Int32(nGenesTotal) - (Int32(sigNGenes) * (Int32(sigNGenes) + Int32(1))) ÷ Int32(2) + Int32(sigNGenes))

getNDrugs(c) = c == 1 ? 1309 : c == 2 ? 1409 : c == 3 ? 3738 : c == 4 ? 6100 : -1

function queryToIndex!(qIndex, sigNames, sigRegs, refNames)
    nMatches = 0
    nSigNames = length(sigNames)
    for r in eachindex(refNames)
        for g in eachindex(sigNames)
            if refNames[r] == sigNames[g]
                qIndex[r] = sigRegs[g]
                nMatches += 1
                nMatches == nSigNames && return 0
                break
            end
        end
    end
    println("nSigNames: ", nSigNames, ", nMatches: ", nMatches)
    return -1
end

function fill_random!(v, g)
    @inbounds for k in eachindex(v)
        v[k] = uniform_float(g, 0.0f0, 1.0f0)
    end
end

function processQuery(refFiles, sigNames, sigRegs, nRandomGenerations, compoundChoice, ENFPvalue, out)
    nGenesTotal = U133AArrayLength
    sigNGenes = length(sigNames)
    UCmax = computeUCMax(sigNGenes, nGenesTotal)
    refNames = populateRefGeneNameList(refFiles[1])
    qIndex = zeros(Int32, nGenesTotal)
    if queryToIndex!(qIndex, sigNames, sigRegs, refNames) != 0
        println("Error finding all required genes")
        return -1
    end
    signatureByRNGs = nRandomGenerations * sigNGenes
    generator = MinStdRand0(123)
    randomValues = Vector{Float32}(undef, signatureByRNGs)
    d_random = JACC.array(Float32, signatureByRNGs)
    d_added = JACC.array(Float32, nRandomGenerations)
    refRegValues = zeros(Int32, nGenesTotal)
    # A random value of exactly 0 gives rangeInArray == U133AArrayLength: CUDA reads one past
    # the end of device_refRegValues (cudaMalloc padding). Defined equivalent: a zero pad
    # element, which reproduces CUDA's p-values (random10 differed in 18 rows without it).
    d_ref = JACC.zeros(Int32, nGenesTotal + 1)
    d_query = JACC.array(qIndex)
    dotBlocks = Int(ceil(Float32(nGenesTotal) / Float32(threadsPerBlock)))
    d_dot = JACC.array(Int32, dotBlocks); h_dot = Vector{Int32}(undef, dotBlocks)
    accBlocks = cld(nRandomGenerations, threadsPerBlock)
    d_acc = JACC.array(Int32, accBlocks); h_acc = Vector{Int32}(undef, accBlocks)
    setSize = 0
    print(out, "The results against the reference profiles are listed below\n")
    print(out, "Compound\tsetSize\taverageSetScore\tP-value result\t ENFP\tSignificant\n")
    for refFileLoop in 0:length(refFiles)-1
        if refFileLoop % 1500 == 0
            println("Completed : ", unsafe_trunc(Int32, (Float32(refFileLoop) / Float32(length(refFiles))) * 100.0f0), "%")
        end
        populateRefRegulationValues!(refRegValues, refFiles[refFileLoop+1], setSize > 0)
        setSize += 1
        drug = parseDrugInfoFromFilename(refFiles[refFileLoop+1], compoundChoice)
        if refFileLoop < length(refFiles) - 1 &&
           drug == parseDrugInfoFromFilename(refFiles[refFileLoop+2], compoundChoice)
            continue
        end
        copyto!(d_ref, 1, refRegValues, 1, nGenesTotal)
        cumulativeSetScore = computeDotProduct(d_dot, d_ref, d_query, nGenesTotal, dotBlocks, h_dot) / UCmax
        averageSetScore = cumulativeSetScore / setSize
        fill_random!(randomValues, generator)
        copyto!(d_random, randomValues)
        pValue = computePValue(nRandomGenerations, averageSetScore, setSize, signatureByRNGs, UCmax,
                               d_random, d_ref, d_added, d_acc, h_acc)
        nDrugs = getNDrugs(compoundChoice)
        ENFP = pValue * nDrugs
        significant = ENFP < ENFPvalue ? 1 : 0
        @printf(out, "%s\t%d\t%g\t%g\t%g\t%d\n", drug, setSize, averageSetScore, pValue, ENFP, significant)
        setSize = 0
    end
    return 0
end

# compile the kernels and the formatted output before the clock starts
function warmup()
    n = 1000
    d_r = JACC.array(rand(Float32, n)); d_ref = JACC.zeros(Int32, U133AArrayLength + 1)
    d_add = JACC.array(Float32, n)
    d_acc = JACC.array(Int32, cld(n, threadsPerBlock)); h_acc = zeros(Int32, cld(n, threadsPerBlock))
    computePValue(n, 0.0, 1, n, 1.0, d_r, d_ref, d_add, d_acc, h_acc)
    nb = cld(U133AArrayLength, threadsPerBlock)
    computeDotProduct(JACC.array(Int32, nb), d_ref, d_ref, U133AArrayLength, nb, zeros(Int32, nb))
    @printf(devnull, "%s\t%d\t%g\t%g\t%g\t%d\n", "x", 1, 0.5, 0.5, 0.5, 1)
end

function main(args)
    if isempty(args)
        println("Changing to current directory ")
        basePath = pwd()
    else
        basePath = args[1]
        if changeToDirectory(basePath) != 0
            println("Could not open the directory ", basePath)
            exit(-1)
        end
    end
    println("The base directory is : ", basePath)
    nRandomGenerations = defaultRandomGenerations
    ENFPvalue = defaultENFP
    compoundChoice = defaultCompoundChoice
    warmup()

    startTime = time_ns()
    if changeToSubDirectory(basePath, subDirQueries) != 0
        println("Could not find a sub-directory with the name ", subDirQueries, " within ", basePath)
        exit(255)
    end
    filesQueries = getFilesInDirectory(".", ".sig")
    if isempty(filesQueries)
        println("No query files (extension .sig) found!")
        exit(0)
    end
    success = false
    for fNameQuery in filesQueries
        if changeToSubDirectory(basePath, subDirQueries) != 0
            println("Could not find a sub-directory with the name ", subDirQueries, " within ", basePath)
            exit(255)
        end
        println("Query filename : ", fNameQuery)
        sigNames, sigRegs = parseQueryFile(fNameQuery)
        if changeToSubDirectory(basePath, subDirResults) != 0
            println("Could not find a sub-directory with the name ", subDirResults, " within ", basePath)
            exit(255)
        end
        fileHeader = "sscMap_Result_[" * fNameQuery * "].tab"
        out = try open(fileHeader, "w") catch; nothing end
        if out === nothing
            println(stderr, "Error: ", fileHeader, " could not be opened.")
            exit(-1)
        end
        print(out, "Number of random generations: ", nRandomGenerations, "\n")
        print(out, "Expected number of false positives: ", ENFPvalue, "\n")
        print(out, "Compound choice: ", compoundChoice, "\n")
        writeOutputFileHeader(out, fNameQuery, nRandomGenerations, sigNames, sigRegs)
        if changeToSubDirectory(basePath, subDirFiles) != 0
            println("Could not find a sub-directory with the name ", subDirFiles, " within ", basePath)
            close(out)
            exit(255)
        end
        refFiles = getFilesInDirectory(".", ".tab")
        if processQuery(refFiles, sigNames, sigRegs, nRandomGenerations, compoundChoice, ENFPvalue, out) != 0
            println("*** Query processing failed with error code -1 ***")
            println("Lack of memory is a probable cause - you could try again with a lower number of random values.")
            println("Also, try closing some applications (e.g. web browsers) before trying again.")
        else
            success = true
        end
        close(out)
    end
    totalTime = time_ns() - startTime
    println("Time in taken in seconds :", @sprintf("%g", Float64(totalTime) * 1e-9))
    success && println("Program is finished, output files will be found in the results folder")
    return 0
end

main(ARGS)
