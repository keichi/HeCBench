# si: set intersection counts of all set pairs as a dense binary matrix
# product (cublasSgemm in the original, LinearAlgebra.mul! here).
# Ported from si-cuda. Usage: julia --project=../jacc-common main.jl --input <dataset.bin> [--output <file>] [--partition <n>]
import JACC
JACC.@init_backend
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---------------- fmt-style output ----------------
# fmt 7 "{}" of a float: shortest round-trip digits, no ".0" on integers
function fmtnum(x::AbstractFloat)
    if isinteger(x) && abs(x) < 1e16
        return string(Int64(x))
    end
    return string(x)
end
fmtnum(x::Integer) = string(x)
fmtnum(x::AbstractString) = x

# "{: ^{w}}" / "{:─^{w}}": centre, the odd pad character on the right
function center(s, w, fill = ' ')
    pad = max(w - length(s), 0)
    return string(fill^(pad ÷ 2), s, fill^(pad - pad ÷ 2))
end

function box(title, rows)
    println("┌", center(title, 51, '─'), "┐")
    for (k, v) in rows
        println("│", center(k, 25), "|", center(fmtnum(v), 25), "│")
    end
    println("└", center("", 51, '─'), "┘")
end

function formatBytes(bytes)
    gb = 1073741824; mb = 1048576; kb = 1024
    bytes >= gb && return @sprintf("%.3f GB", bytes / gb)
    bytes >= mb && return @sprintf("%.3f MB", bytes / mb)
    bytes >= kb && return @sprintf("%.3f KB", bytes / kb)
    return "$bytes bytes"
end

# ---------------- dataset and tiles (io.hpp, util.hpp) ----------------
mutable struct Dataset
    cardinality::UInt32
    universe::UInt32
    totalElements::UInt64
    sizes::Vector{UInt32}
    elements::Vector{UInt32}
    offsets::Vector{UInt32}
end

function readDataset(path)
    open(path, "r") do io
        k = read(io, UInt32)
        u = read(io, UInt32)
        t = read(io, UInt64)
        sizes = [read(io, UInt32) for _ in 1:k]
        elements = [read(io, UInt32) for _ in 1:t]
        return Dataset(k, u, t, sizes, elements, UInt32[])
    end
end

struct Tile
    id::Int
    start::Int
    stop::Int
    length::Int
end

function splitToTiles(cardinality, partition)
    num = ceil(Int, cardinality / partition)
    return [Tile(i, i * partition, min(i * partition + partition, cardinality),
                 min(i * partition + partition, cardinality) - i * partition) for i in 0:num-1]
end

function findTilePairs(cardinality, partition)
    tiles = splitToTiles(cardinality, partition)
    return [(tiles[i], tiles[j]) for i in eachindex(tiles) for j in i:length(tiles)]
end

function populateBinaryMatrix!(input, d, start, stop)
    idx = 0
    for i in start:stop-1
        for j in d.offsets[i+1]:d.offsets[i+1]+d.sizes[i+1]-1
            input[idx * d.universe + d.elements[j+1] + 1] = 1.0f0
        end
        idx += 1
    end
end

function populateBinaryTransposeMatrix!(input, d, partition, start, stop)
    idx = 0
    for i in start:stop-1
        for j in d.offsets[i+1]:d.offsets[i+1]+d.sizes[i+1]-1
            input[d.elements[j+1] * partition + idx + 1] = 1.0f0
        end
        idx += 1
    end
end

# The timed "Device offload" region: allocation, host fills, copies and one
# GEMM per tile pair (cublasSgemm NN on column-major views, as in the original)
function offload!(counts, d, partition, tiles)
    u = Int(d.universe)
    combinations = partition * partition
    hostInput = zeros(Float32, u * partition)
    hostInvInput = zeros(Float32, u * partition)
    devInput = JACC.array(Float32, u * partition)
    devInvInput = JACC.array(Float32, u * partition)
    devOutput = JACC.zeros(Float32, combinations)  # cudaMalloc: never read before written here
    iter = 0
    for i in eachindex(tiles)
        A = tiles[i]
        populateBinaryMatrix!(hostInput, d, A.start, A.stop)
        copyto!(devInput, hostInput)
        for j in i:length(tiles)
            B = tiles[j]
            populateBinaryTransposeMatrix!(hostInvInput, d, partition, B.start, B.stop)
            copyto!(devInvInput, hostInvInput)
            # lda = B.length although the fill uses stride `partition` (as in the original)
            Bm = reshape(view(devInvInput, 1:B.length*u), B.length, u)
            Am = reshape(view(devInput, 1:u*A.length), u, A.length)
            Cm = reshape(view(devOutput, 1:B.length*A.length), B.length, A.length)
            mul!(Cm, Bm, Am, 1.0f0, 0.0f0)
            copyto!(counts, iter * combinations + 1, devOutput, 1, combinations)
            fill!(hostInvInput, 0.0f0)
            iter += 1
        end
        fill!(hostInput, 0.0f0)
    end
    finalize(devInput); finalize(devInvInput); finalize(devOutput)
    JACC.synchronize()
end

function writeResult(runs, partition, counts, output)
    open(output, "w") do file
        for (iter, (A, B)) in enumerate(runs)
            selfJoin = A.id == B.id
            partitionOffset = (iter - 1) * partition * partition
            for i in A.start:A.stop-1
                for j in (selfJoin ? i + 1 : B.start):B.stop-1
                    pairOffset = (i - A.id * partition) * partition + (j - B.id * partition)  # quadratic_index
                    print(file, "(", i + 1, ",", j + 1, "): ", fmtnum(counts[partitionOffset + pairOffset + 1]), "\n")
                end
            end
        end
    end
end

# cxxopts subset: --name value or --name=value
function parse_options(args)
    known = ("input", "output", "partition", "help")
    opts = Dict{String,String}()
    k = 1
    while k <= length(args)
        a = args[k]
        startswith(a, "--") || (k += 1; continue)  # cxxopts ignores positional args here
        name, val = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], nothing)
        name in known || error("Option '$name' does not exist")
        if name == "help"
            opts[name] = ""
        elseif val === nothing
            k == length(args) && error("Option '$name' is missing an argument")
            k += 1
            opts[name] = args[k]
        else
            opts[name] = val
        end
        k += 1
    end
    return opts
end

function main(args)
    println("┌", center("", 51, '─'), "┐")
    println("│", center("GPU Matrix multiplication set intersection", 51), "|")
    println("└", center("", 51, '─'), "┘")
    opts = try
        parse_options(args)
    catch e
        println(e.msg)
        return 1
    end
    if haskey(opts, "help")
        println("Usage: main.jl --input <path> [--output <path>] [--partition <n>]")
        return 0
    end
    if !haskey(opts, "input")
        println("No input dataset given! Exiting...")
        return 1
    end
    input = opts["input"]
    output = get(opts, "output", "")
    partition = parse(UInt32, get(opts, "partition", "10000"))

    d = readDataset(input)
    box("Dataset characteristics", ["Cardinality" => d.cardinality, "Universe" => d.universe,
                                    "Total elements" => d.totalElements])
    d.universe += 1
    partition = Int(min(d.cardinality, partition))
    # thrust::exclusive_scan on host pointers runs on the host
    d.offsets = UInt32.(cumsum(vcat(UInt64(0), d.sizes[1:end-1])) .% UInt32)

    tiles = splitToTiles(Int(d.cardinality), partition)
    runs = findTilePairs(Int(d.cardinality), partition)
    combinations = partition * partition
    outputMemory = length(runs) * combinations * sizeof(Float32)
    deviceMemory = sizeof(Float32) * Int(d.universe) * partition * 2 + sizeof(Float32) * combinations
    box("Launch info", ["Partition" => partition, "GPU invocations" => length(runs),
                        "Required memory (Output)" => formatBytes(outputMemory),
                        "Required memory (GPU)" => formatBytes(deviceMemory)])
    # shortcut: no cudaMemGetInfo check (no free-memory query in JACC); allocation errors abort instead

    counts = zeros(Float32, length(runs) * combinations)

    # JIT warm-up on a two-set dataset (CUDA's timed region includes cuBLAS handle creation)
    w = Dataset(2, 3, 2, UInt32[1, 1], UInt32[1, 2], UInt32[0, 1])
    offload!(zeros(Float32, 4), w, 2, splitToTiles(2, 2))

    t0 = time_ns()
    offload!(counts, d, partition, tiles)
    t = (time_ns() - t0) ÷ 1000 / 1000.0  # whole microseconds, as duration_cast

    println("┌", center("Host Timings (in ms)", 51, '─'), "┐")
    println("│", center("Device offload", 25), "|", center(fmtnum(t), 25), "│")
    println("└", center("", 51, '─'), "┘")
    println("│", center("Total", 25), "|", center(fmtnum(t), 25), "│")
    println("└", center("", 51, '─'), "┘")

    if !isempty(output)
        println("Writing result to file $output")
        writeResult(runs, partition, counts, output)
        println("Finished")
    end
    return 0
end

exit(main(ARGS))
